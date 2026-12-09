"""Evaluación de las CNN elegidas, con train determinista y exportación completa."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

from .image_data import load_images
from .image_data import transform_base
from .image_models import load_cnn, loader, predict, metrics, CONFIGS, seed_all
from .inference import predict_image, image_tensor
from PIL import Image


def freeze_cnn_selection(root):
    root = Path(root)
    selections = {mode: json.loads((root / f"resultados/cnn_{mode}/seleccion_validacion.json").read_text())
                  for mode in ("gray", "rgb")}
    for mode, selection in selections.items():
        _, artifact = load_cnn(root / f"models/cnn_{mode}.pkl")
        assert artifact["manifest_sha256"] == selection["manifest_sha256"]
        assert artifact["validation_metrics"]["balanced_accuracy"] == selection["validation_metrics"]["balanced_accuracy"]
    winner = max(selections, key=lambda mode: selections[mode]["validation_metrics"]["balanced_accuracy"])
    result = {"family": winner, "criterion": "balanced_accuracy en validacion", "selections": selections,
              "test_used_for_selection": False, "historical_test_previously_evaluated": True}
    folder = root / "resultados/comparacion"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "seleccion_cnn.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def complete_image_evaluation(root, modes=("gray", "rgb")):
    seed_all()
    root = Path(root)
    choice = json.loads((root / "resultados/comparacion/seleccion_cnn.json").read_text())
    assert not choice["test_used_for_selection"]
    manifest, contract = load_images(root, verify=True)
    all_rows = []
    for mode in modes:
        folder = root / f"resultados/cnn_{mode}"
        model_path = root / f"models/cnn_{mode}.pkl"
        model, artifact = load_cnn(model_path)
        assert artifact["manifest_sha256"] == contract["sha256_manifest"]
        threshold = artifact["threshold"]
        rows, predictions = [], {}
        for split in ("train", "val", "test"):
            # En train, sin augmentación y con dropout/BatchNorm en evaluación.
            y, probabilities = predict(model, loader(root, mode, split, training=False))
            row = {"familia": mode, "modelo": artifact["selected_candidate"], "conjunto": split,
                   "umbral": threshold, **metrics(y, probabilities, threshold)}
            rows.append(row)
            subset = manifest.loc[manifest.split.eq(split), ["ruta_imagen", "es_sucio"]].copy()
            subset["probabilidad_sucio"] = probabilities
            subset["prediccion"] = (probabilities >= threshold).astype(int)
            subset.to_csv(folder / f"predicciones_{split}.csv", index=False, lineterminator="\n")
            predictions[split] = subset
            if split == "val":
                np.testing.assert_allclose(row["balanced_accuracy"], artifact["validation_metrics"]["balanced_accuracy"], rtol=0, atol=1e-12)
        # La carga desde una imagen original reproduce la predicción del Dataset.
        first = predictions["test"].iloc[0]
        independent = predict_image(model_path, root / first.ruta_imagen)
        np.testing.assert_allclose(independent["probabilidad_sucio"], first.probabilidad_sucio, rtol=0, atol=3e-6)
        artifact["final_metrics"] = rows
        artifact["classes"] = {0: "Limpio", 1: "Sucio"}
        artifact["data_contract"] = contract
        artifact["reload_raw_image_verified"] = True
        torch.save(artifact, model_path)
        pd.DataFrame(rows).to_csv(folder / "metricas_train_validacion_test.csv", index=False, lineterminator="\n")
        (folder / "verificacion_recarga.json").write_text(json.dumps({"carga_y_prediccion_desde_imagen": True,
            "probabilidad_dataset": float(first.probabilidad_sucio), "probabilidad_archivo": independent["probabilidad_sucio"],
            "manifest_sha256": contract["sha256_manifest"]}, indent=2), encoding="utf-8")
        test = predictions["test"]
        errors = test.loc[test.es_sucio.ne(test.prediccion)].copy()
        errors["confianza_error"] = np.abs(errors.probabilidad_sucio-threshold)
        errors.sort_values("confianza_error", ascending=False).to_csv(folder / "errores_test.csv", index=False, lineterminator="\n")
        examples = errors.nlargest(4, "confianza_error")
        fig, axes = plt.subplots(2, max(1,len(examples)), figsize=(3*max(1,len(examples)),6), squeeze=False)
        for ax in axes.flat: ax.axis("off")
        for column, example in enumerate(examples.itertuples(index=False)):
            path = root / example.ruta_imagen
            with Image.open(path) as image: visual = np.asarray(transform_base(image, mode))
            x = image_tensor(path, artifact).requires_grad_(True)
            model.zero_grad(set_to_none=True)
            model(x).sum().backward()
            sensitivity = x.grad.detach().abs().max(dim=1)[0].squeeze().numpy()
            axes[0,column].imshow(visual,cmap="gray" if mode == "gray" else None)
            axes[0,column].set_title(f"Etiqueta {example.es_sucio}; pred. {example.prediccion}\np(sucio)={example.probabilidad_sucio:.3f}")
            axes[1,column].imshow(visual,cmap="gray" if mode == "gray" else None)
            axes[1,column].imshow(sensitivity,cmap="hot",alpha=.5)
            axes[1,column].set_title("Sensibilidad local del logit")
        fig.suptitle("Errores de test: diagnóstico; no estima superficie sucia")
        fig.tight_layout(); fig.savefig(folder / "errores_visuales.png",dpi=140); plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        ConfusionMatrixDisplay.from_predictions(test.es_sucio, test.prediccion, display_labels=["Limpio", "Sucio"], ax=axes[0], colorbar=False)
        RocCurveDisplay.from_predictions(test.es_sucio, test.probabilidad_sucio, ax=axes[1])
        PrecisionRecallDisplay.from_predictions(test.es_sucio, test.probabilidad_sucio, ax=axes[2])
        fig.suptitle(f"CNN {mode}: evaluación final, umbral fijado en validación")
        fig.tight_layout(); fig.savefig(folder / "diagnostico_test.png", dpi=140); plt.close(fig)
        history = pd.read_csv(folder / f"history_{artifact['selected_candidate']}.csv")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        history.plot(x="epoch", y=["train_loss", "val_loss"], ax=axes[0])
        history.plot(x="epoch", y=["train_accuracy_augmented", "val_accuracy_050"], ax=axes[1])
        axes[0].set_ylabel("BCE ponderada"); axes[1].set_ylabel("Accuracy con umbral 0,50 durante entrenamiento")
        fig.tight_layout(); fig.savefig(folder / "curvas_aprendizaje.png", dpi=140); plt.close(fig)
        all_rows.extend(rows)
        print(f"CNN {mode}: carga, inferencia y métricas train/val/test verificadas", flush=True)
    result = pd.concat([pd.read_csv(root / f"resultados/cnn_{mode}/metricas_train_validacion_test.csv")
                        for mode in ("gray", "rgb")
                        if (root / f"resultados/cnn_{mode}/metricas_train_validacion_test.csv").exists()], ignore_index=True)
    result.to_csv(root / "resultados/comparacion/clasificacion_final.csv", index=False, lineterminator="\n")
    return result
