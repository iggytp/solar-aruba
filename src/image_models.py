"""CNN propias, entrenamiento desde cero y evaluación de modelos congelados."""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                            recall_score, f1_score, roc_auc_score, average_precision_score)
from torch import nn
from torch.utils.data import Dataset, DataLoader

from .image_data import load_images, prepare_cache, sha256_file

SEED = 42
CONFIGS = {
    "gray_2": {"mode": "gray", "channels": [16, 32], "batchnorm": False, "dropout": 0., "hidden": 32},
    "gray_3": {"mode": "gray", "channels": [16, 32, 64], "batchnorm": False, "dropout": 0., "hidden": 32},
    "gray_3_bn": {"mode": "gray", "channels": [16, 32, 64], "batchnorm": True, "dropout": .25, "hidden": 32},
    "rgb_3_bn": {"mode": "rgb", "channels": [16, 32, 64], "batchnorm": True, "dropout": .30, "hidden": 64},
    "rgb_4_bn": {"mode": "rgb", "channels": [16, 32, 64, 128], "batchnorm": True, "dropout": .35, "hidden": 64},
}
PROTOCOL = {"seed": SEED, "batch_size": 32, "max_epochs": 25, "patience": 4,
            "learning_rate": 1e-3, "weight_decay": 1e-4, "scheduler_factor": .5,
            "scheduler_patience": 2, "checkpoint_metric": "val_loss",
            "selection_metric": "balanced_accuracy_val", "thresholds": [.20, .80, 61],
            "torch_threads": 8, "pretrained": False,
            "test_status": "Particion historica ya evaluada antes; no se usa para decisiones de este protocolo fijo"}


def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(PROTOCOL["torch_threads"])


class SolarCNN(nn.Module):
    def __init__(self, mode, channels, batchnorm, dropout, hidden):
        super().__init__()
        layers, incoming = [], 1 if mode == "gray" else 3
        for outgoing in channels:
            layers.append(nn.Conv2d(incoming, outgoing, 3, padding=1, bias=not batchnorm))
            if batchnorm:
                layers.append(nn.BatchNorm2d(outgoing))
            layers.extend([nn.ReLU(inplace=True), nn.MaxPool2d(2)])
            incoming = outgoing
        self.features = nn.Sequential(*layers)
        head = [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels[-1], hidden), nn.ReLU(inplace=True)]
        if dropout:
            head.append(nn.Dropout(dropout))
        self.head = nn.Sequential(*head, nn.Linear(hidden, 1))

    def forward(self, x):
        return self.head(self.features(x)).flatten()


class CachedImages(Dataset):
    def __init__(self, root, mode, split, augment=False):
        root = Path(root)
        manifest, contract = load_images(root)
        self.indices = np.flatnonzero(manifest.split.eq(split).to_numpy())
        self.labels = manifest.es_sucio.to_numpy(dtype=np.float32)
        self.arrays = np.load(prepare_cache(root) / f"{mode}.npy", mmap_mode="r", allow_pickle=False)
        self.mode, self.augment = mode, augment
        self.preprocessing = contract["preprocesamiento"]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.indices[i]
        value = np.array(self.arrays[row], copy=True)
        if self.mode == "rgb" and self.augment:
            image = Image.fromarray(value)
            if random.random() < .5: image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < .2: image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            image = image.rotate(random.uniform(-15, 15), resample=Image.Resampling.BILINEAR)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(.9, 1.1))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(.9, 1.1))
            image = ImageEnhance.Color(image).enhance(random.uniform(.92, 1.08))
            value = np.asarray(image)
        value = value.astype(np.float32)/255.
        p = self.preprocessing
        if self.mode == "gray":
            value = ((value-p["gray_mean"])/p["gray_std"])[None, ...]
        else:
            value = ((value-np.array(p["rgb_mean"], dtype=np.float32))/np.array(p["rgb_std"], dtype=np.float32)).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(value)), torch.tensor(self.labels[row])


def loader(root, mode, split, training=False):
    return DataLoader(CachedImages(root, mode, split, augment=training), batch_size=32,
                      shuffle=training, generator=torch.Generator().manual_seed(SEED), num_workers=0)


def epoch(model, data, criterion, optimizer=None):
    model.train(optimizer is not None)
    total, loss_sum, correct = 0, 0., 0
    for x, y in data:
        if optimizer is not None: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(x)
            loss = criterion(logits, y)
            if optimizer is not None:
                loss.backward(); optimizer.step()
        total += len(y); loss_sum += float(loss.detach())*len(y)
        correct += int(((logits.detach() >= 0) == (y >= .5)).sum())
    return {"loss": loss_sum/total, "accuracy": correct/total}


def predict(model, data):
    model.eval()
    labels, probabilities = [], []
    with torch.inference_mode():
        for x, y in data:
            labels.extend(y.numpy().astype(int).tolist())
            probabilities.extend(torch.sigmoid(model(x)).numpy().tolist())
    return np.asarray(labels), np.asarray(probabilities)


def metrics(y, probability, threshold):
    pred = probability >= threshold
    return {"muestras": len(y), "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision_sucio": float(precision_score(y, pred, zero_division=0)),
            "recall_sucio": float(recall_score(y, pred, zero_division=0)),
            "f1_sucio": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, probability)),
            "pr_auc": float(average_precision_score(y, probability))}


def train_family(root, mode):
    seed_all()
    root = Path(root)
    manifest, contract = load_images(root)
    out = root / "resultados" / f"cnn_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    specification = {"protocol": PROTOCOL, "configurations": {k:v for k,v in CONFIGS.items() if v["mode"] == mode},
                     "manifest_sha256": contract["sha256_manifest"], "code_sha256": sha256_file(__file__)}
    (out / "plan_previo.json").write_text(json.dumps(specification, indent=2), encoding="utf-8")
    train_data, val_data = loader(root, mode, "train", True), loader(root, mode, "val")
    labels = manifest.loc[manifest.split.eq("train"), "es_sucio"]
    weight = float(labels.eq(0).sum()/labels.eq(1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight]))
    candidates, best_artifacts = [], {}
    for name, cfg in specification["configurations"].items():
        seed_all()
        model = SolarCNN(**cfg)
        opt_type = torch.optim.AdamW if mode == "rgb" else torch.optim.Adam
        optimizer = opt_type(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=2)
        best, best_weights, best_epoch, stale, history = math.inf, None, 0, 0, []
        start = time.perf_counter()
        for number in range(1, PROTOCOL["max_epochs"]+1):
            tr = epoch(model, train_data, criterion, optimizer)
            va = epoch(model, val_data, criterion)
            if not math.isfinite(va["loss"]): raise FloatingPointError("val_loss no finita")
            history.append({"epoch": number, "train_loss": tr["loss"], "val_loss": va["loss"],
                            "train_accuracy_augmented": tr["accuracy"], "val_accuracy_050": va["accuracy"],
                            "learning_rate": optimizer.param_groups[0]["lr"]})
            print(f"{name} epoca {number}: train_loss={tr['loss']:.4f}, val_loss={va['loss']:.4f}", flush=True)
            scheduler.step(va["loss"])
            if va["loss"] < best:
                best, best_epoch, stale = va["loss"], number, 0
                best_weights = copy.deepcopy(model.state_dict())
            else: stale += 1
            if stale >= 4: break
        model.load_state_dict(best_weights)
        y, p = predict(model, val_data)
        thresholds = [(float(balanced_accuracy_score(y, p >= t)), float(t)) for t in np.linspace(.2, .8, 61)]
        score, threshold = max(thresholds, key=lambda x: (x[0], -abs(x[1]-.5)))
        row = {"candidate": name, "best_epoch": best_epoch, "epochs": len(history),
               "parameters": sum(x.numel() for x in model.parameters()), "threshold": threshold,
               "training_seconds": time.perf_counter()-start, **metrics(y, p, threshold)}
        candidates.append(row)
        pd.DataFrame(history).to_csv(out / f"history_{name}.csv", index=False)
        best_artifacts[name] = {"model_state_dict": best_weights, "configuration": cfg, "threshold": threshold,
                                "preprocessing": contract["preprocesamiento"], "manifest_sha256": contract["sha256_manifest"],
                                "protocol": PROTOCOL, "validation_metrics": row, "pos_weight": weight,
                                "versions": {p:version(p) for p in ("torch", "numpy", "pandas", "Pillow", "scikit-learn")}}
    ranking = pd.DataFrame(candidates).sort_values(["balanced_accuracy", "parameters"], ascending=[False, True], kind="stable")
    ranking.to_csv(out / "candidatos_validacion.csv", index=False)
    selected = str(ranking.iloc[0].candidate)
    artifact = best_artifacts[selected]
    artifact["selected_candidate"] = selected
    (out / "seleccion_validacion.json").write_text(json.dumps({"candidate": selected, "threshold": artifact["threshold"],
         "manifest_sha256": contract["sha256_manifest"], "validation_metrics": artifact["validation_metrics"],
         "test_used_for_selection": False}, indent=2), encoding="utf-8")
    target = root / "models" / f"cnn_{mode}.pkl"
    torch.save(artifact, target)
    print(f"SELECCION {mode}: {selected}; balanced_accuracy_val={ranking.iloc[0].balanced_accuracy:.6f}", flush=True)
    return ranking


def load_cnn(path):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    model = SolarCNN(**artifact["configuration"])
    model.load_state_dict(artifact["model_state_dict"], strict=True)
    model.eval()
    return model, artifact
