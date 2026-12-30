"""Selector nativo de carpetas del sistema operativo para Streamlit."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


_PICKER_SCRIPT = """
import sys
import tkinter as tk
from tkinter import filedialog

title = sys.argv[1] if len(sys.argv) > 1 else "Seleccionar carpeta"
initial_dir = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.lift()
root.focus_force()
selected = filedialog.askdirectory(title=title, initialdir=initial_dir, mustexist=True)
root.destroy()
if selected:
    print(selected, end="")
"""


def pick_folder_dialog(
    title: str = "Seleccionar carpeta",
    initial_dir: str | Path | None = None,
) -> str | None:
    """Abre el diálogo nativo de carpetas del SO en un subproceso aislado."""
    init_str = str(Path(initial_dir)) if initial_dir and Path(initial_dir).is_dir() else ""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PICKER_SCRIPT, title, init_str],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    selected = proc.stdout.strip()
    return selected if selected and Path(selected).is_dir() else None
