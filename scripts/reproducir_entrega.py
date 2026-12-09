"""Verifica los cuadernos entregados; --entrenar-cnn repite las CNN desde cero."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*arguments):
    subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrenar-cnn", action="store_true")
    args = parser.parse_args()
    if args.entrenar_cnn:
        run("scripts/entrenar_cnn.py")
    run("scripts/ejecutar_cuaderno.py", "etl_eda_preprocesamiento_imagenes.ipynb")
    run("scripts/ejecutar_cuaderno.py", "cnn_imagenes_grayscale.ipynb")
    run("scripts/ejecutar_cuaderno.py", "cnn_imagenes_rgb.ipynb")
    run("scripts/ejecutar_cuaderno.py", "sarimax_forecasting_h15.ipynb", "--tag", "cierre_entrega_sarimax")
    run("scripts/ejecutar_cuaderno.py", "demo_integracion.ipynb")
    run("scripts/verificar_modelos.py")
    run("scripts/generar_informe.py")
    print("Entrega reproducida y verificada. El PDF se regenera con exportar_informe_pdf.py si está instalado reportlab.")
