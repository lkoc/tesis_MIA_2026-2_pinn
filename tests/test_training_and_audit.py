"""Pruebas de entrenamiento extremo a extremo, auditoría física, RBF-FD y ampacidad."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pinn_thermal.core.ampacity import AmpacitySolver
from pinn_thermal.core.artifact import SolutionArtifact
from pinn_thermal.core.problem import ThermalProblem2D
from pinn_thermal.core.trainer import PINNTrainer, TrainConfig


@pytest.mark.parametrize("arch", ["M1", "M2", "CUSPR", "FBPINN", "M1_EXACT"])
def test_short_training_and_audit(tmp_path: Path, mms_problem: ThermalProblem2D, arch: str) -> None:
    out_dir = tmp_path / f"run_{arch}"
    cfg = TrainConfig(
        adam_steps=40,
        lbfgs_steps=5,
        log_every=20,
        width=16,
        depth=2,
        device="cpu",
        dtype="float32",
        points={"n_interior": 64, "n_layer": 48, "n_face": 24, "n_boundary": 24},
    )
    art = PINNTrainer(cfg).train(mms_problem, arch, out_dir, overwrite=True)
    assert art.result["status"] == "completed"
    assert (out_dir / "model.pt").is_file()
    assert (out_dir / "result.json").is_file()
    assert (out_dir / "manifest.json").is_file()
    ev = art.result["evaluation"]
    assert ev["rmse_K"] >= 0.0
    assert "balance" in ev

    loaded = SolutionArtifact.load(out_dir)
    pts, _, _ = mms_problem.evaluation(per_region=20)
    diff = abs(art.predict(pts)["T"] - loaded.predict(pts)["T"]).max()
    assert diff < 1e-5


def test_rbffd_initializer_and_attention_rba(tmp_path: Path, heterogeneous_problem: ThermalProblem2D) -> None:
    out_dir = tmp_path / "run_rbf_rba"
    cfg = TrainConfig(
        adam_steps=30,
        lbfgs_steps=0,  # RBA requiere lbfgs_steps=0
        width=16,
        depth=2,
        device="cpu",
        attention="rba",
        initializer="rbf_readout",
        initializer_settings={"n_per_region": 80, "stencil_size": 15},
        points={"n_interior": 64, "n_layer": 48, "n_face": 24, "n_boundary": 24},
    )
    art = PINNTrainer(cfg).train(heterogeneous_problem, "CUSPR", out_dir, overwrite=True)
    assert art.result["status"] == "completed"
    assert art.result["initializer_report"]["initializer"] == "rbf"
    assert "attention_weights" in art.result


def test_ampacity_coupled_electrothermal_math() -> None:
    """Verifica el punto fijo R(T) y la bisección acotada con un modelo térmico lineal exacto."""
    solver = AmpacitySolver(R20_ohm_m=3.0e-5, T_limit_C=90.0, T_ref_C=20.0)
    res = solver.find_ampacity(initial_upper_A=500.0, field_solver=lambda q: (20.0 + 1.25 * q, 18.0 + 1.15 * q))
    assert res.converged is True
    assert abs(res.Tmax_at_mid_C - 90.0) <= 0.05
    assert 1000.0 < res.I_mid_A < 1500.0


def test_ampacity_solver_pinn(tmp_path: Path, cable_problem: ThermalProblem2D) -> None:
    cfg = TrainConfig(
        adam_steps=0,
        lbfgs_steps=5,
        lbfgs_iterations=5,
        width=16,
        depth=2,
        device="cpu",
        initializer="rbf_readout",
        initializer_settings={"n_per_region": 80, "stencil_size": 15},
        points={"n_interior": 48, "n_layer": 32, "n_face": 16, "n_boundary": 16},
    )
    res = AmpacitySolver(
        R20_ohm_m=1.0e-4,
        target_temp_C=55.0,
        relaxation=0.8,
        max_iters=2,
        coupling_tol_K=1.0,
        source_tol_rel=0.05,
        max_coupling_iters=25,
    ).solve_with_pinn(
        cable_problem, architecture="CUSPR", config=cfg, work_dir=tmp_path / "amp", initial_upper_A=700.0
    )
    assert res.I_mid_A > 0.0
    assert res.power_W_m > 0.0
    assert math.isfinite(res.Tmax_at_mid_C)
    assert len(res.trace) >= 1


def test_ampacity_newton_fd_math_and_pinn(tmp_path: Path, cable_problem: ThermalProblem2D) -> None:
    """Verifica Newton-Raphson con diferencias finitas de 1.er orden vs bisección y con PINN real."""
    lin_solver = lambda q: (20.0 + 1.25 * q, 18.0 + 1.15 * q)
    res_bis = AmpacitySolver(R20_ohm_m=3.0e-5, T_limit_C=90.0, T_ref_C=20.0, method="bisection").find_ampacity(
        initial_upper_A=500.0, field_solver=lin_solver
    )
    res_new = AmpacitySolver(
        R20_ohm_m=3.0e-5,
        T_limit_C=90.0,
        T_ref_C=20.0,
        method="newton",
        fd_rel_step=0.02,
        max_iters=8,
        temp_tol_K=0.05,
    ).find_ampacity(initial_upper_A=900.0, field_solver=lin_solver)
    assert res_new.converged is True
    assert res_new.method == "newton"
    assert res_new.bisection_steps <= 6
    assert abs(res_new.Tmax_at_mid_C - 90.0) <= 0.05
    assert res_bis.I_lower_A <= res_new.I_mid_A <= res_bis.I_upper_A
    assert any(math.isfinite(tr.get("dT_dI_K_A", float("nan"))) and tr["dT_dI_K_A"] > 0.0 for tr in res_new.trace)

    cfg = TrainConfig(
        adam_steps=0,
        lbfgs_steps=5,
        lbfgs_iterations=5,
        width=16,
        depth=2,
        device="cpu",
        initializer="rbf_readout",
        initializer_settings={"n_per_region": 80, "stencil_size": 15},
        points={"n_interior": 48, "n_layer": 32, "n_face": 16, "n_boundary": 16},
    )
    res_pinn = AmpacitySolver(
        R20_ohm_m=1.0e-4,
        target_temp_C=55.0,
        relaxation=0.8,
        max_iters=6,
        coupling_tol_K=1.0,
        source_tol_rel=0.05,
        max_coupling_iters=25,
        method="newton",
        fd_rel_step=0.02,
        temp_tol_K=0.5,
    ).solve_with_pinn(
        cable_problem, architecture="M1", config=cfg, work_dir=tmp_path / "amp_newton", initial_upper_A=350.0
    )
    assert res_pinn.converged is True
    assert res_pinn.method == "newton"
    assert abs(res_pinn.Tmax_at_mid_C - 55.0) <= 0.5


def test_interface_flux_continuity_enforced_in_objective(cable_problem: ThermalProblem2D) -> None:
    """Verifica que interface_flux está activo por defecto (incluso en M1_EXACT) y penaliza saltos [q·n]."""
    import torch
    import pinn_thermal.models  # noqa: F401
    from pinn_thermal.core.base_model import ModelRegistry
    from pinn_thermal.core.objective import DEFAULT_WEIGHTS, PhysicsObjective

    assert DEFAULT_WEIGHTS["interface_flux"] > 0.0
    torch.manual_seed(42)
    points = {"n_interior": 64, "n_layer": 32, "n_face": 24, "n_boundary": 24}

    for arch in ("M1", "M1_EXACT"):
        model = ModelRegistry.build(cable_problem, arch, width=16, depth=2).to(dtype=torch.float32)
        obj_flux = PhysicsObjective(model, **points, exact_energy=False)
        obj_no_flux = PhysicsObjective(model, **points, weights={"interface_flux": 0.0}, exact_energy=False)
        assert obj_flux.weights["interface_flux"] == pytest.approx(DEFAULT_WEIGHTS["interface_flux"])
        assert obj_no_flux.weights["interface_flux"] == 0.0

        total_with, parts_with, _ = obj_flux()
        total_without, parts_without, _ = obj_no_flux()
        flux_term = float(parts_with["interface_flux"].item())
        assert math.isfinite(flux_term) and flux_term > 0.0
        assert float(parts_without["interface_flux"].item()) == pytest.approx(flux_term, rel=1e-5)
        diff = float((total_with - total_without).item())
        assert diff == pytest.approx(DEFAULT_WEIGHTS["interface_flux"] * flux_term, rel=1e-4)

    model_exact = ModelRegistry.build(cable_problem, "M1_EXACT", width=16, depth=2).to(dtype=torch.float32)
    obj_exact_energy = PhysicsObjective(
        model_exact, **points, weights={"energy": 100.0}, exact_energy=True
    )
    assert obj_exact_energy.weights["interface_flux"] == pytest.approx(DEFAULT_WEIGHTS["interface_flux"])
    assert obj_exact_energy.weights["energy"] == pytest.approx(100.0)


def test_lbfgs_log_every_override(tmp_path: Path, mms_problem: ThermalProblem2D) -> None:
    """Verifica que lbfgs_log_every parametriza la cadencia de registro/avance en L-BFGS."""
    default_cfg = TrainConfig(log_every=50)
    assert default_cfg.lbfgs_log_every is None

    cfg = TrainConfig(
        adam_steps=2,
        lbfgs_steps=25,
        lbfgs_iterations=2,
        log_every=50,
        lbfgs_log_every=10,
        width=12,
        depth=2,
        device="cpu",
        dtype="float32",
        points={"n_interior": 32, "n_layer": 16, "n_face": 12, "n_boundary": 12},
        full_audit=False,
    )
    logged_lbfgs: list[int] = []
    art = PINNTrainer(cfg).train(
        mms_problem,
        "M0",
        tmp_path / "run_lbfgs_log",
        on_log=lambda row, _m: logged_lbfgs.append(int(row["step"])) if row.get("phase") == "lbfgs" else None,
        overwrite=True,
    )
    lbfgs_steps = [int(r["step"]) for r in art.result["history"] if r.get("phase") == "lbfgs"]
    assert lbfgs_steps == [2, 12, 22, 26]
    assert logged_lbfgs == [2, 12, 22, 26]


def test_ampacity_warm_start_clears_initializer_and_survives_nan(tmp_path: Path) -> None:
    """Evita conflicto warm_start + rbf_readout y reintenta si una evaluación de ampacidad diverge."""
    from pinn_thermal.core.problem import load_problem

    prob = load_problem(Path(__file__).resolve().parents[1] / "cases" / "thesis_curated" / "xlpe_discrete_layers" / "problem.json")
    solver = AmpacitySolver(
        R20_ohm_m=2.0e-4,
        target_temp_C=90.0,
        relaxation=0.8,
        max_iters=2,
        coupling_tol_K=2.0,
        source_tol_rel=0.1,
        max_coupling_iters=15,
        method="newton",
        fd_rel_step=0.02,
        bisection_temp_tol_K=1.0,
    )
    pts_small = {"n_interior": 64, "n_layer": 32, "n_face": 24, "n_boundary": 24}

    # Caso 1: reproduce initializer="rbf_readout" + adam_steps=0 con warm_start en eval_002+
    cfg_rbf = TrainConfig(
        adam_steps=0,
        lbfgs_steps=3,
        lbfgs_iterations=3,
        width=16,
        depth=2,
        device="cpu",
        points=pts_small,
        initializer="rbf_readout",
        initializer_settings={"n_per_region": 48, "stencil_size": 12},
        divergence_stop={"patience": 3, "max_loss": 1e5, "check_every_adam": 50},
        full_audit=False,
    )
    res_rbf = solver.solve_with_pinn(
        prob, architecture="M1_EXACT", config=cfg_rbf, work_dir=tmp_path / "amp_rbf", initial_upper_A=480.0
    )
    assert np.isfinite(res_rbf.I_mid_A) and np.isfinite(res_rbf.Tmax_at_mid_C)
    # En eval_002 debe desactivarse initializer al haber warm_start_from
    eval2_cfg = json.loads((tmp_path / "amp_rbf" / "eval_002" / "result.json").read_text(encoding="utf-8-sig"))["config"]
    assert eval2_cfg.get("warm_start_from") is not None
    assert eval2_cfg.get("initializer") is None

    # Caso 2: configuración limpia por defecto de NB04 (initializer=None, adam_steps=20)
    cfg_clean = TrainConfig(
        adam_steps=20,
        lbfgs_steps=3,
        lbfgs_iterations=3,
        width=16,
        depth=2,
        device="cpu",
        points=pts_small,
        initializer=None,
        divergence_stop={"patience": 3, "max_loss": 1e5, "check_every_adam": 50},
        full_audit=False,
    )
    res_clean = solver.solve_with_pinn(
        prob, architecture="M1_EXACT", config=cfg_clean, work_dir=tmp_path / "amp_clean", initial_upper_A=480.0
    )
    assert np.isfinite(res_clean.I_mid_A) and np.isfinite(res_clean.Tmax_at_mid_C)


def test_ampacity_inverse_pinn_converges(tmp_path: Path) -> None:
    """Verifica optimización conjunta (theta, I) en AmpacitySolver.solve_inverse_pinn."""
    from pinn_thermal.core.problem import load_problem

    prob = load_problem(Path(__file__).resolve().parents[1] / "cases" / "thesis_curated" / "xlpe_discrete_layers" / "problem.json")
    solver = AmpacitySolver(
        R20_ohm_m=2.0e-4,
        target_temp_C=90.0,
        bisection_temp_tol_K=1.0,
    )
    cfg = TrainConfig(
        adam_steps=80,
        lbfgs_steps=15,
        lbfgs_iterations=8,
        width=20,
        depth=2,
        dtype="float32",
        device="cpu",
        focus_surfaces=False,
        weights={"energy": 100.0},
        exact_energy=True,
        points={"n_interior": 96, "n_layer": 48, "n_face": 24, "n_boundary": 24},
    )
    out_inv = tmp_path / "inv_amp"
    res = solver.solve_inverse_pinn(
        prob,
        architecture="M1_EXACT",
        config=cfg,
        initial_current_A=480.0,
        target_weight=100.0,
        work_dir=out_inv,
    )
    assert res.method == "inverse_pinn"
    assert len(res.trace) > 0
    assert np.isfinite(res.I_mid_A) and 420.0 <= res.I_mid_A <= 560.0
    assert np.isfinite(res.Tmax_at_mid_C) and abs(res.Tmax_at_mid_C - 90.0) < 2.0
    assert (out_inv / "inverse_ampacity_result.json").is_file()


def test_parametric_trainer_post_adam_snapshot_and_lbfgs_restart(tmp_path: Path, mms_problem: ThermalProblem2D) -> None:
    """Verifica el snapshot model_post_adam.pt y la calibración/reinicio de L-BFGS sin repetir NAdam."""
    import torch
    import pinn_thermal.models  # noqa: F401
    from pinn_thermal.core.base_model import ModelRegistry
    from pinn_thermal.core.parametric_trainer import ParametricPINNTrainer, ParametricTrainConfig

    ckpt_dir = tmp_path / "param_ckpt"
    arch_sig = {"width": 16, "depth": 2, "activation": "tanh"}
    pts = {"n_interior": 32, "n_layer": 16, "n_face": 8, "n_boundary": 16}

    m1 = ModelRegistry.build(problem=mms_problem, architecture="M0R", width=16, depth=2, activation="tanh")
    cfg1 = ParametricTrainConfig(
        adam_steps=8, lbfgs_steps=4, lbfgs_max_iter=2, points=pts,
        intra_case_workers=1, save_every_adam=0, save_every_lbfgs=0,
    )
    _, h1, _, meta1 = ParametricPINNTrainer(cfg1).train("M0R_snap", m1, [m1], ckpt_dir=ckpt_dir, arch_sig=arch_sig)
    assert meta1["adam_done"] == 8 and meta1["lbfgs_done"] == 4
    assert len(h1) == 12
    assert (ckpt_dir / "model.pt").is_file()
    assert (ckpt_dir / "model_post_adam.pt").is_file()
    assert (ckpt_dir / "meta_post_adam.json").is_file()
    meta_pa = json.loads((ckpt_dir / "meta_post_adam.json").read_text(encoding="utf-8"))
    assert meta_pa["adam_done"] == 8 and meta_pa["lbfgs_done"] == 0

    m2 = ModelRegistry.build(problem=mms_problem, architecture="M0R", width=16, depth=2, activation="tanh")
    cfg2 = ParametricTrainConfig(
        adam_steps=8, lbfgs_steps=2, lbfgs_max_iter=2, points=pts,
        intra_case_workers=1, save_every_adam=0, save_every_lbfgs=0,
    )
    _, h2, _, meta2 = ParametricPINNTrainer(cfg2).train("M0R_snap", m2, [m2], ckpt_dir=ckpt_dir, arch_sig=arch_sig)
    assert meta2["adam_done"] == 8 and meta2["lbfgs_done"] == 2
    assert len(h2) == 10

    m3 = ModelRegistry.build(problem=mms_problem, architecture="M0R", width=16, depth=2, activation="tanh")
    cfg3 = ParametricTrainConfig(
        adam_steps=8, lbfgs_steps=0, lbfgs_max_iter=2, points=pts,
        intra_case_workers=1, save_every_adam=0, save_every_lbfgs=0,
    )
    m3, _, _, meta3 = ParametricPINNTrainer(cfg3).train("M0R_snap", m3, [m3], ckpt_dir=ckpt_dir, arch_sig=arch_sig)
    assert meta3["adam_done"] == 8 and meta3["lbfgs_done"] == 0
    pa_sd = torch.load(ckpt_dir / "model_post_adam.pt", map_location="cpu", weights_only=False)["model"]
    max_diff = max(float((v - pa_sd[k]).abs().max()) for k, v in m3.state_dict().items())
    assert max_diff < 1e-7





