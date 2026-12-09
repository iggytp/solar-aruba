"""Inferencia desde imágenes nuevas y escenarios explícitos de suciedad."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from .image_data import transform_base
from .image_models import load_cnn


def image_tensor(path, artifact):
    mode = artifact["configuration"]["mode"]
    with Image.open(path) as image:
        value = np.asarray(transform_base(image, mode), dtype=np.float32)/255.
    p = artifact["preprocessing"]
    if mode == "gray":
        value = ((value-p["gray_mean"])/p["gray_std"])[None, ...]
    else:
        value = ((value-np.asarray(p["rgb_mean"], dtype=np.float32))/np.asarray(p["rgb_std"], dtype=np.float32)).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(value)).unsqueeze(0)


def predict_image(model_path, image_path):
    model, artifact = load_cnn(model_path)
    with torch.inference_mode():
        probability = float(torch.sigmoid(model(image_tensor(image_path, artifact)))[0])
    return {"imagen": str(image_path), "probabilidad_sucio": probability,
            "es_sucio": int(probability >= artifact["threshold"]), "umbral": artifact["threshold"]}


def soiling_scenario(clean_energy_kwh, clean_fraction, dirty_loss_fraction):
    """Hipótesis, no pérdida aprendida o medida: f = 1-(1-limpias)*pérdida_sucias."""
    if not 0 <= clean_fraction <= 1 or not 0 <= dirty_loss_fraction <= 1:
        raise ValueError("Las fracciones deben estar entre 0 y 1")
    energy = np.asarray(clean_energy_kwh, dtype=float)
    if not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("La energía limpia debe ser finita y no negativa")
    factor = 1-(1-clean_fraction)*dirty_loss_fraction
    return {"energia_escenario_kwh": (energy*factor).tolist(), "factor_escenario": factor,
            "fraccion_limpia_supuesta": clean_fraction, "perdida_sucia_supuesta": dirty_loss_fraction,
            "perdida_calibrada_con_mediciones": False}


def scenario_from_images(model_path, image_paths, clean_energy_kwh, dirty_loss_fraction,
                         *, assume_one_panel_per_image):
    if not assume_one_panel_per_image:
        raise ValueError("Se necesita asumir una imagen por panel; este clasificador no cuenta ni segmenta paneles")
    paths = list(image_paths)
    if not paths:
        raise ValueError("Se necesita al menos una imagen")
    predictions = [predict_image(model_path, path) for path in paths]
    clean_fraction = sum(p["es_sucio"] == 0 for p in predictions)/len(predictions)
    return {"clasificaciones": predictions, "supuesto_una_imagen_por_panel": True,
            "imagenes_vinculadas_a_mediciones_aruba": False,
            **soiling_scenario(clean_energy_kwh, clean_fraction, dirty_loss_fraction)}
