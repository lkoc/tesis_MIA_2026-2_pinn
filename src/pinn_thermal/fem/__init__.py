"""Subsistema de referencia por elementos finitos (FEniCSx P2 o alternativo en puro Python).

Importa :mod:`pinn_thermal.fem.runner` y :mod:`pinn_thermal.fem.python_solver` de forma
diferida (PEP 562) para garantizar que el trabajador :mod:`pinn_thermal.fem.worker` pueda
ejecutarse en entornos sin PyTorch.
"""

from __future__ import annotations

from pinn_thermal.fem.mesh_resolution import MeshSizingPlan, build_mesh_plan

__all__ = [
    "MeshSizingPlan",
    "build_mesh_plan",
    "FEniCSxAdapter",
    "FEMAdapter",
    "detect_runtime_environment",
    "windows_to_wsl_path",
    "PythonP2FEMSolver",
    "solve_fem_python",
]


def __getattr__(name: str):
    if name in ("FEniCSxAdapter", "FEMAdapter", "detect_runtime_environment", "windows_to_wsl_path"):
        from pinn_thermal.fem import runner

        return getattr(runner, name)
    if name in ("PythonP2FEMSolver", "solve_fem_python"):
        from pinn_thermal.fem import python_solver

        return getattr(python_solver, name)
    raise AttributeError(f"El módulo 'pinn_thermal.fem' no expone {name!r}.")
