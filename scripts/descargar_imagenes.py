"""Descarga exclusivamente la revisión fijada del dataset de imágenes."""
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.image_data import DATASET_REVISION, load_images

if __name__ == "__main__":
    snapshot_download(repo_id="asdmd/PVSDL_DATASET", repo_type="dataset",
                      revision=DATASET_REVISION,
                      local_dir=ROOT / "solar_panel_images/PVSDL_DATASET")
    manifest, contract = load_images(ROOT, verify=True)
    print("Descarga e integridad verificadas:", len(manifest), "imágenes finales")
