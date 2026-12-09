"""Entrena las dos familias con el protocolo fijado, sin consultar test."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.image_models import train_family


def main():
    for mode in ("gray", "rgb"):
        train_family(ROOT, mode)
    # La elección entre color/gris también queda fijada con validación.
    selections = {mode: json.loads((ROOT / f"resultados/cnn_{mode}/seleccion_validacion.json").read_text())
                  for mode in ("gray", "rgb")}
    winner = max(selections, key=lambda mode: selections[mode]["validation_metrics"]["balanced_accuracy"])
    folder = ROOT / "resultados/comparacion"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "seleccion_cnn.json").write_text(json.dumps({
        "family": winner, "criterion": "balanced_accuracy en validacion",
        "selections": selections, "test_used_for_selection": False}, indent=2), encoding="utf-8")
    print("CNN seleccionada con validacion:", winner, flush=True)


if __name__ == "__main__":
    main()
