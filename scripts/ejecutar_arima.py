"""Ejecuta y guarda el notebook ARIMA completo en el intérprete actual."""
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


class KernelDelEntorno(KernelManager):
    def format_kernel_cmd(self, extra_arguments=None):
        comando = super().format_kernel_cmd(extra_arguments)
        comando[0] = sys.executable
        return comando


def main():
    raiz = Path(__file__).resolve().parents[1]
    ruta = raiz / "notebooks" / "arima_forecasting_h15.ipynb"
    notebook = nbformat.read(ruta, as_version=4)

    def guardar_avance(cell, cell_index, **kwargs):
        nbformat.write(notebook, ruta)
        print(f"Celda {cell_index + 1}/{len(notebook.cells)} ejecutada", flush=True)
        for salida in cell.get("outputs", []):
            if salida.get("output_type") == "stream":
                print(salida.get("text", "")[:2200], flush=True)

    cliente = NotebookClient(
        notebook, timeout=1200, kernel_name="python3",
        kernel_manager_class=KernelDelEntorno,
        resources={"metadata": {"path": str(raiz / "notebooks")}},
        on_cell_executed=guardar_avance,
    )
    try:
        cliente.execute()
    finally:
        nbformat.write(notebook, ruta)
    print("NOTEBOOK COMPLETO: entrenamiento, validación, test y exportación verificados.", flush=True)


if __name__ == "__main__":
    main()
