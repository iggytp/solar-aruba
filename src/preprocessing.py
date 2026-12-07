import hashlib
from itertools import combinations
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _resize_with_mode(
    img: Image.Image,
    image_size: tuple[int, int] = (224, 224),
    resize_mode: str = "pad",
) -> Image.Image:
    """Redimensiona manteniendo proporciones ('pad') o estirando ('stretch')."""
    if resize_mode == "pad":
        # Relleno negro centrado para evitar deformar paneles con aspect ratio extremo.
        return ImageOps.pad(
            img,
            image_size,
            method=Image.Resampling.BILINEAR,
            color=(0, 0, 0),
        )
    if resize_mode == "stretch":
        return img.resize(image_size, Image.Resampling.BILINEAR)
    raise ValueError(f"resize_mode no soportado: {resize_mode!r}. Usa 'pad' o 'stretch'.")


def transform_image(
    img: Image.Image,
    is_train: bool = True,
    image_size: tuple[int, int] = (224, 224),
    resize_mode: str = "pad",
) -> torch.Tensor:
    """Corrige EXIF, redimensiona, aplica augmentación en train y normaliza (ImageNet)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = _resize_with_mode(img, image_size=image_size, resize_mode=resize_mode)

    if is_train:
        if random.random() > 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() > 0.8:
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        angle = random.uniform(-15, 15)
        img = img.rotate(angle, resample=Image.Resampling.BILINEAR)
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.9, 1.1))
        img = ImageEnhance.Color(img).enhance(random.uniform(0.92, 1.08))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD

    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor


class SolarImageDataset(Dataset):
    """Dataset que carga imágenes RGB desde rutas relativas y devuelve tensor + etiqueta."""

    def __init__(
        self,
        df_split: pd.DataFrame,
        root_dir: str | Path = PROJECT_ROOT,
        is_train: bool = False,
        image_size: tuple[int, int] = (224, 224),
        resize_mode: str = "pad",
    ):
        self.df = df_split.reset_index(drop=True)
        self.root = Path(root_dir).resolve()
        self.is_train = is_train
        self.image_size = image_size
        self.resize_mode = resize_mode

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rel_path = self.df.loc[idx, "ruta_imagen"]
        label = int(self.df.loc[idx, "es_sucio"])

        full_path = self.root / rel_path
        with Image.open(full_path) as img:
            tensor_img = transform_image(
                img,
                is_train=self.is_train,
                image_size=self.image_size,
                resize_mode=self.resize_mode,
            )

        return tensor_img, torch.tensor(label, dtype=torch.long)


def build_dataloaders(
    df: pd.DataFrame,
    root_dir: str | Path = PROJECT_ROOT,
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    num_workers: int = 0,
    resize_mode: str = "pad",
    incluir_extra_clean: bool = True,
    seed: int = 42,
) -> dict:
    """Construye DataLoaders para train, validation y test y calcula pesos de clase."""
    datos = df.copy()
    if not incluir_extra_clean and "source" in datos.columns:
        datos = datos[datos["source"] != "extra_clean"].copy()

    df_train = datos[datos["split"] == "train"]
    df_val = datos[datos["split"] == "val"]
    df_test = datos[datos["split"] == "test"]

    train_ds = SolarImageDataset(
        df_train, root_dir=root_dir, is_train=True, image_size=image_size, resize_mode=resize_mode
    )
    val_ds = SolarImageDataset(
        df_val, root_dir=root_dir, is_train=False, image_size=image_size, resize_mode=resize_mode
    )
    test_ds = SolarImageDataset(
        df_test, root_dir=root_dir, is_train=False, image_size=image_size, resize_mode=resize_mode
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    y_train = df_train["es_sucio"].to_numpy()
    unique_labels = np.unique(y_train)
    if len(unique_labels) < 2:
        weights = np.ones(2, dtype=np.float32)
        pos_weight = 1.0
    else:
        weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        pos_weight = float(n_neg / max(n_pos, 1))
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32)
    pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32)

    print(f"=== DATALOADERS LISTOS (Resolución: {image_size}, Modo: {resize_mode}, Batch: {batch_size}) ===")
    print(f" - Train: {len(train_ds)} muestras ({len(train_loader)} batches) | pos_weight={pos_weight:.3f}")
    print(f" - Val:   {len(val_ds)} muestras ({len(val_loader)} batches)")
    print(f" - Test:  {len(test_ds)} muestras ({len(test_loader)} batches)")

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "class_weights": class_weights_tensor,
        "pos_weight": pos_weight_tensor,
    }


def buscar_mejor_umbral(
    etiquetas: np.ndarray,
    probabilidades: np.ndarray,
    criterio: str = "balanced_accuracy",
    umbrales: np.ndarray | None = None,
) -> tuple[float, float]:
    """Busca en validación el umbral de probabilidad que maximiza la métrica indicada."""
    if umbrales is None:
        umbrales = np.linspace(0.20, 0.80, 61)

    metrica_fn = balanced_accuracy_score if criterio == "balanced_accuracy" else f1_score
    mejor_umbral = 0.5
    mejor_valor = -1.0

    for u in umbrales:
        preds = (probabilidades >= u).astype(int)
        valor = float(metrica_fn(etiquetas, preds))
        if valor > mejor_valor:
            mejor_valor = valor
            mejor_umbral = float(u)

    return mejor_umbral, mejor_valor


def filtrar_duplicados_imagenes(
    df: pd.DataFrame,
    root_dir: str | Path = PROJECT_ROOT,
    max_bits_dhash: int = 8,
    max_diferencia_rgb: float = 15.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detecta duplicados exactos (SHA-256 de píxeles) y casi duplicados (dHash + RGB).

    Mantiene el mismo criterio exploratorio que el notebook ETL/EDA: conserva la primera
    aparición y excluye las rutas repetidas o casi idénticas sin borrar archivos en disco.
    """
    root = Path(root_dir).resolve()
    filtro = Image.Resampling.LANCZOS
    registros = []
    miniaturas = {}

    for idx, fila in df.iterrows():
        ruta = root / fila["ruta_imagen"]
        with Image.open(ruta) as original:
            imagen = ImageOps.exif_transpose(original).convert("RGB")

        ancho, alto = imagen.size
        sha_pixeles = hashlib.sha256(
            f"{ancho}x{alto}:".encode("ascii") + imagen.tobytes()
        ).hexdigest()
        gris_pequeno = np.asarray(imagen.convert("L").resize((9, 8), filtro), dtype=np.uint8)
        bits_dhash = gris_pequeno[:, 1:] > gris_pequeno[:, :-1]
        dhash_int = int.from_bytes(np.packbits(bits_dhash).tobytes(), "big")

        registros.append({
            "idx": idx,
            "ruta_imagen": fila["ruta_imagen"],
            "split": fila["split"],
            "es_sucio": int(fila["es_sucio"]),
            "sha_pixeles": sha_pixeles,
            "dhash_int": dhash_int,
        })
        miniaturas[fila["ruta_imagen"]] = np.asarray(
            imagen.resize((24, 24), filtro), dtype=np.int16
        )

    info = pd.DataFrame(registros)
    rutas_excluir: set[str] = set()
    pares = []

    # 1. Duplicados exactos de píxeles (tras corregir EXIF)
    dup_exactos = info[info.duplicated("sha_pixeles", keep="first")]
    for fila in dup_exactos.itertuples(index=False):
        rutas_excluir.add(fila.ruta_imagen)

    # 2. Casi duplicados por dHash y diferencia RGB media en miniatura 24x24
    for a, b in combinations(info.itertuples(index=False), 2):
        if a.ruta_imagen in rutas_excluir or b.ruta_imagen in rutas_excluir:
            continue
        bits_distintos = (a.dhash_int ^ b.dhash_int).bit_count()
        if bits_distintos > max_bits_dhash:
            continue
        if a.sha_pixeles == b.sha_pixeles:
            continue
        dif_rgb = float(np.abs(miniaturas[a.ruta_imagen] - miniaturas[b.ruta_imagen]).mean())
        if dif_rgb <= max_diferencia_rgb:
            rutas_excluir.add(b.ruta_imagen)
            pares.append({
                "ruta_a": a.ruta_imagen,
                "ruta_b": b.ruta_imagen,
                "split_a": a.split,
                "split_b": b.split,
                "etiqueta_a": a.es_sucio,
                "etiqueta_b": b.es_sucio,
                "bits_distintos": bits_distintos,
                "diferencia_rgb": dif_rgb,
            })

    df_limpio = df.loc[~df["ruta_imagen"].isin(rutas_excluir)].reset_index(drop=True)
    df_pares = pd.DataFrame(pares)
    return df_limpio, df_pares


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Deshace la normalización para visualizar la imagen con Matplotlib."""
    img = tensor.permute(1, 2, 0).numpy()
    img = IMAGENET_STD * img + IMAGENET_MEAN
    return np.clip(img, 0, 1)


__all__ = [
    "transform_image",
    "SolarImageDataset",
    "build_dataloaders",
    "denormalize_image",
]
