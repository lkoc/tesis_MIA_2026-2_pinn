"""Pruebas unitarias del solver FEM P2 en puro Python y detección multiplataforma."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pinn_thermal.fem import FEMAdapter, FEniCSxAdapter, detect_runtime_environment, solve_fem_python
from pinn_thermal.visualization.grids import GridSampler


def test_runtime_detection_and_python_backend() -> None:
    env = detect_runtime_environment()
    assert env["os"] in ("windows", "wsl", "linux", "macos")
    assert env["has_python_fem"] is True

    adapter = FEMAdapter(mode="python")
    status = adapter.is_available()
    assert status["available"] is True
    assert status["backend"] == "python"
    assert isinstance(FEniCSxAdapter().is_available(), dict)


def test_python_fem_mms_and_annulus(tmp_path: Path, catalog) -> None:
    adapter = FEMAdapter(mode="python")

    mms = catalog.load("mms_constant")
    art_mms = adapter.solve(mms, output_dir=tmp_path / "py_mms", level=1)
    assert art_mms.kind == "fem"
    assert art_mms.result["backend"] == "python"
    assert art_mms.result["balance_pct"] < 1.0
    pts, _, _ = mms.evaluation(per_region=120)
    rmse_mms = float(np.sqrt(np.mean((art_mms.predict(pts)["T"] - mms.reference(pts)) ** 2)))
    assert rmse_mms < 0.05

    annulus = catalog.load("annulus")
    art_ann = adapter.solve(annulus, output_dir=tmp_path / "py_ann", level=2)
    assert art_ann.result["balance_pct"] < 1.0
    assert abs(art_ann.result["Tmin_C"] - 20.0) < 1e-3
    assert abs(art_ann.result["Tmax_C"] - 49.585722305155578) < 0.1
    pts_a, _, _ = annulus.evaluation(per_region=150)
    rmse_ann = float(np.sqrt(np.mean((art_ann.predict(pts_a)["T"] - annulus.reference(pts_a)) ** 2)))
    assert rmse_ann < 0.05

    grid = GridSampler.sample_artifact_grid(art_ann, nx=32, ny=32)
    assert grid.valid_mask is not None
    assert np.all(np.isfinite(grid.T[grid.valid_mask]))


def test_python_fem_heterogeneous_xlpe(tmp_path: Path, catalog) -> None:
    for cid in ("xlpe_single", "xlpe_discrete_layers", "tabla_heterogenea_demo"):
        prob = catalog.load(cid)
        rec = solve_fem_python(prob, tmp_path / cid, level=1, adaptive_steps=1)
        assert rec["balance_pct"] < 2.0
        assert np.isfinite(rec["Tmax_C"])
