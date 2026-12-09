"""Inventario congelado y preprocesamiento común para las CNN de Solar Aruba."""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

IMAGE_SIZE = (224, 224)
MEAN_RGB = np.array([.485, .456, .406], dtype=np.float32)
STD_RGB = np.array([.229, .224, .225], dtype=np.float32)
DATASET_REVISION = "adb5be58b27d58f3631496df187817380b0b75de"


def sha256_file(path):
    with Path(path).open("rb") as archivo:
        return hashlib.file_digest(archivo, "sha256").hexdigest()


def transform_base(image, mode):
    image = ImageOps.exif_transpose(image)
    if mode == "gray":
        return ImageOps.pad(image.convert("L"), IMAGE_SIZE, method=Image.Resampling.LANCZOS, color=128)
    if mode == "rgb":
        return ImageOps.pad(image.convert("RGB"), IMAGE_SIZE, method=Image.Resampling.BILINEAR, color=(0, 0, 0))
    raise ValueError(mode)


def prepare_images(root, force=False):
    """Audita, deduplica y congela una selección independiente de las métricas.

    Grupos de píxeles idénticos o candidatos cercanos (dHash<=8 y RGB<=15).
    Conserva un representante por grupo con etiqueta única. Si aparecen etiquetas
    contradictorias, pone todo el grupo en cuarentena: no decide cuál es correcta.
    Los splits originales se conservan; se prioriza train, después val y test.
    """
    root = Path(root)
    target = root / "data/processed/images_v1"
    if (target / "manifest.csv").exists() and not force:
        return load_images(root, verify=True)
    from .solar_dataset import build_solar_dataframe
    raw = build_solar_dataframe(root_dir=root)
    records, previews, hashes = [], {}, {}
    for row in raw.itertuples(index=False):
        path = root / row.ruta_imagen
        record = {"ruta_imagen": row.ruta_imagen, "split": row.split,
                  "es_sucio": int(row.es_sucio), "source": row.source,
                  "sha256_archivo": sha256_file(path)}
        try:
            with Image.open(path) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
            record.update(width=image.width, height=image.height,
                          sha256_pixeles=hashlib.sha256(f"{image.size}:".encode()+image.tobytes()).hexdigest())
            gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            hashes[row.ruta_imagen] = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")
            previews[row.ruta_imagen] = np.asarray(image.resize((24, 24), Image.Resampling.LANCZOS), dtype=np.int16)
            record["lectura_correcta"] = True
        except Exception as exc:
            record.update(lectura_correcta=False, error=str(exc))
        records.append(record)
    audit = pd.DataFrame(records)
    valid = audit.loc[audit.lectura_correcta].copy()
    valid["prioridad"] = valid["split"].map({"train": 0, "val": 1, "test": 2})
    valid = valid.sort_values(["prioridad", "ruta_imagen"], kind="stable").reset_index(drop=True)
    parent = list(range(len(valid)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs = []
    for (i, a), (j, b) in combinations(enumerate(valid.itertuples(index=False)), 2):
        exact = a.sha256_pixeles == b.sha256_pixeles
        bits = (hashes[a.ruta_imagen] ^ hashes[b.ruta_imagen]).bit_count()
        if not exact and bits > 8:
            continue
        difference = float(np.abs(previews[a.ruta_imagen]-previews[b.ruta_imagen]).mean())
        if exact or difference <= 15:
            parent[find(j)] = find(i)
            pairs.append({"ruta_a": a.ruta_imagen, "ruta_b": b.ruta_imagen,
                          "tipo": "exacto" if exact else "candidato_cercano",
                          "bits_dhash": bits, "diferencia_rgb": difference,
                          "etiquetas_distintas": a.es_sucio != b.es_sucio,
                          "cruza_splits": a.split != b.split})
    valid["grupo_duplicados"] = [find(i) for i in range(len(valid))]
    keep, discarded = [], []
    for group, rows in valid.groupby("grupo_duplicados", sort=False):
        conflict = rows.es_sucio.nunique() > 1
        representative = None if conflict else rows.index[0]
        for i, row in rows.iterrows():
            if i == representative:
                keep.append(i)
            else:
                discarded.append({"ruta_imagen": row.ruta_imagen, "split": row.split,
                                  "grupo": int(group), "motivo": "cuarentena_etiquetas" if conflict else "grupo_duplicado",
                                  "representante": "" if conflict else rows.iloc[0].ruta_imagen})
    manifest = valid.loc[keep].drop(columns="prioridad").reset_index(drop=True)
    target.mkdir(parents=True, exist_ok=True)
    audit.to_csv(target / "inventario_original.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    pd.DataFrame(pairs, columns=["ruta_a", "ruta_b", "tipo", "bits_dhash", "diferencia_rgb", "etiquetas_distintas", "cruza_splits"]).to_csv(target / "pares_revisados.csv", index=False, lineterminator="\n")
    pd.DataFrame(discarded, columns=["ruta_imagen", "split", "grupo", "motivo", "representante"]).to_csv(target / "exclusiones.csv", index=False, lineterminator="\n")
    manifest.to_csv(target / "manifest.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    # Estadísticas únicamente de train; el resto reutiliza los mismos valores.
    values = []
    for route in manifest.loc[manifest.split.eq("train"), "ruta_imagen"]:
        with Image.open(root / route) as im:
            values.append(np.asarray(transform_base(im, "gray"), dtype=np.float32)/255.)
    pixels = np.stack(values)
    preprocessing = {"gray_mean": float(pixels.mean(dtype=np.float64)),
                     "gray_std": float(pixels.std(dtype=np.float64)),
                     "image_size": list(IMAGE_SIZE), "rgb_mean": MEAN_RGB.tolist(), "rgb_std": STD_RGB.tolist(),
                     "gray_padding": 128, "rgb_padding": [0, 0, 0],
                     "gray_resampling": "LANCZOS", "rgb_resampling": "BILINEAR", "exif_transpose": True}
    summary = {"dataset": "asdmd/PVSDL_DATASET", "revision": DATASET_REVISION,
               "registros_originales": len(audit), "registros_finales": len(manifest),
               "errores_lectura": int((~audit.lectura_correcta).sum()), "pares": len(pairs),
               "exclusiones": len(discarded), "politica": "componentes; conservar primero train/val/test; cuarentena si etiquetas contradictorias",
               "umbral_dhash": 8, "umbral_rgb": 15, "sha256_manifest": sha256_file(target / "manifest.csv"),
               "preprocesamiento": preprocessing,
               "limitacion": "Los candidatos cercanos son heurísticos; no acreditan independencia por instalación o sesión fotográfica."}
    (target / "contrato_imagenes.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest, summary


def load_images(root, verify=False):
    root = Path(root)
    target = root / "data/processed/images_v1"
    contract = json.loads((target / "contrato_imagenes.json").read_text(encoding="utf-8"))
    if sha256_file(target / "manifest.csv") != contract["sha256_manifest"]:
        raise ValueError("El inventario de imágenes ha cambiado")
    manifest = pd.read_csv(target / "manifest.csv", encoding="utf-8-sig")
    if verify:
        for row in manifest.itertuples(index=False):
            if sha256_file(root / row.ruta_imagen) != row.sha256_archivo:
                raise ValueError(f"Imagen modificada: {row.ruta_imagen}")
    return manifest, contract


def prepare_cache(root):
    root = Path(root)
    manifest, contract = load_images(root)
    target = root / "data/cache" / contract["sha256_manifest"][:12]
    target.mkdir(parents=True, exist_ok=True)
    for mode in ("gray", "rgb"):
        output = target / f"{mode}.npy"
        if not output.exists():
            values = []
            for route in manifest.ruta_imagen:
                with Image.open(root / route) as im:
                    values.append(np.asarray(transform_base(im, mode), dtype=np.uint8))
            np.save(output, np.stack(values))
    return target
