"""Comprueba la integridad del paquete terminado, sin entrenar modelos."""
from pathlib import Path
import ast
import json
import re

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    notebooks = ["forecasting_energia.ipynb", "arima_forecasting_h15.ipynb", "sarimax_forecasting_h15.ipynb",
                 "etl_eda_preprocesamiento_imagenes.ipynb", "cnn_imagenes_grayscale.ipynb", "cnn_imagenes_rgb.ipynb", "demo_integracion.ipynb"]
    evidence = []
    for name in notebooks:
        nb = nbformat.read(ROOT / "notebooks" / name, as_version=4)
        nbformat.validate(nb)
        codes = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
        for cell in codes:
            ast.parse(cell.source)
            assert cell.execution_count is not None, f"Celda no ejecutada: {name}"
            assert not any(o.output_type == "error" for o in cell.get("outputs", [])), f"Error guardado: {name}"
        evidence.append({"notebook": name, "celdas_codigo_ejecutadas": len(codes), "errores": 0})
    for model in ("models/arima_aeropuerto_h15.pkl", "models/sarimax_h15/sarimax_final.pkl", "models/cnn_gray.pkl", "models/cnn_rgb.pkl"):
        path = ROOT / model
        assert path.stat().st_size > 1000
        assert not path.read_bytes()[:100].startswith(b"version https://git-lfs"), model
    verification = json.loads((ROOT / "resultados/comparacion/verificacion_pruebas.json").read_text())
    assert verification["correcto"] and not verification["omitidas"]
    metrics = pd.read_csv(ROOT / "resultados/comparacion/forecasting_final.csv")
    assert np.isfinite(metrics[["MAE_kWh","RMSE_kWh"]]).all().all()
    for stage, count in (("validacion",19974),("test",22005)):
        assert metrics.loc[metrics.conjunto.eq(stage),"pronosticos"].eq(count).all()
    classification = pd.read_csv(ROOT / "resultados/comparacion/clasificacion_final.csv")
    assert len(classification) == 6
    assert classification.loc[classification.conjunto.eq("test"),"muestras"].eq(249).all()
    for name in ("README.md", "docs/INFORME_MODELOS.md", "docs/REQUISITOS_ENTREGA.md"):
        path = ROOT / name
        for link in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)",path.read_text(encoding="utf-8")):
            if link.startswith(("http://","https://","mailto:","#")): continue
            assert (path.parent / link.split("#")[0]).exists(), f"Enlace roto: {name}: {link}"
    assert (ROOT / "output/pdf/Informe_Modelos_Solar_Aruba.pdf").stat().st_size > 10000
    result = {"correcto":True, "notebooks": evidence,"pruebas":verification,"modelos_finales_pkl":4,
              "pdf_presente":True,"enlaces_comprobados":True}
    (ROOT / "resultados/comparacion/verificacion_paquete.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
