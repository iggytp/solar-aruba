"""Ejecuta pruebas y registra evidencia verificable para la entrega."""
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    folder = ROOT / "resultados/comparacion"
    folder.mkdir(parents=True, exist_ok=True)
    evidence = {"pruebas": result.testsRun, "fallos": len(result.failures), "errores": len(result.errors),
                "omitidas": len(result.skipped), "correcto": result.wasSuccessful()}
    (folder / "verificacion_pruebas.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    if not result.wasSuccessful(): raise SystemExit(1)
