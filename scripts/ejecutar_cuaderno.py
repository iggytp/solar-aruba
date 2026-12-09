"""Ejecuta un cuaderno completo o las celdas con una etiqueta, guardando salidas."""
from pathlib import Path
import argparse
import copy
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


class KernelDelEntorno(KernelManager):
    def format_kernel_cmd(self, extra_arguments=None):
        command = super().format_kernel_cmd(extra_arguments)
        command[0] = sys.executable
        return command


def execute(name, tag=None):
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks" / name
    original = nbformat.read(path, as_version=4)
    indices = [i for i,c in enumerate(original.cells) if tag is None or tag in c.metadata.get("tags", [])]
    if not indices:
        raise ValueError(f"No hay celdas con etiqueta {tag}")
    selected = nbformat.v4.new_notebook(cells=[copy.deepcopy(original.cells[i]) for i in indices], metadata=copy.deepcopy(original.metadata))
    def save(cell, cell_index, **kwargs):
        original.cells[indices[cell_index]] = copy.deepcopy(cell)
        nbformat.write(original, path)
        print(f"{name}: celda {indices[cell_index]+1} completada", flush=True)
        for output in cell.get("outputs", []):
            if output.output_type == "stream":
                print(output.get("text", "")[:1400], flush=True)
    client = NotebookClient(selected, timeout=None, kernel_name="python3",
                            kernel_manager_class=KernelDelEntorno,
                            resources={"metadata":{"path": str(root / "notebooks")}}, on_cell_executed=save)
    try:
        client.execute()
    finally:
        for i,j in enumerate(indices): original.cells[j] = selected.cells[i]
        nbformat.write(original, path)
    print(f"CUADERNO VERIFICADO: {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook")
    parser.add_argument("--tag")
    args = parser.parse_args()
    execute(args.notebook, args.tag)
