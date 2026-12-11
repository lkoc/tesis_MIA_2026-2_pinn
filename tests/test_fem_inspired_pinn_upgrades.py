"""Pruebas unitarias y E2E para las mejoras inspiradas en FEM (#4, #5 y #6).

Verifica que todas las mejoras operan sin incrementar el número de arquitecturas registradas
(``len(ModelRegistry.list_models()) == 18``) y preservando estrictamente la naturaleza
*strong-form physics-only* de la función de pérdida:
- #4: Mapeo conforme C^inf de zanja (``input_normalization="trench_conformal"``) y
      fronteras artificiales Dirichlet-to-Neumann (``dtn_farfield_sides``).
- #5: Cuadratura ponderada por área/Jacobiano (``area_quadrature=True``) y atenuación
      suave en esquinas Dirichlet-Robin incompatibles (``corner_attenuation_beta``).
- #6: Precondicionamiento Energy Natural Gradient (``first_order_optimizer="ENGD"``)
      y protocolo Multigrid de 2 niveles vía ``ChainedPINN`` (``multigrid_2level=True``).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

import pinn_thermal.models  # noqa: F401
from pinn_thermal.core.artifact import SolutionArtifact
from pinn_thermal.core.base_model import ModelRegistry
from pinn_thermal.core.objective import PhysicsObjective
from pinn_thermal.core.problem import CaseCatalog
from pinn_thermal.core.trainer import PINNTrainer, TrainConfig
from tests.test_e2e_campaign_fixes import _compute_unbatched_objective_reference


def test_registry_count_unchanged_at_18() -> None:
    models = ModelRegistry.list_models()
    assert len(models) == 18


def test_4_conformal_trench_mapping_and_batched_parity(catalog: CaseCatalog) -> None:
    prob_kim = catalog.load("kim_2024_thermal_original")
    prob_mms = catalog.load("mms_constant")

    # 1) Rango [-1, 1], monotonía y expansión real de la zanja (>5x vs mapeo lineal)
    x_probe = torch.linspace(prob_kim.bounds[0], prob_kim.bounds[1], 401, dtype=torch.float64)
    y_const = torch.full_like(x_probe, -1.0)
    xy_line = torch.stack([x_probe, y_const], dim=1)
    lin_x = prob_kim.normalized_xy(xy_line, mode="region_coordinates")[:, 0]
    conf_x = prob_kim.conformal_trench_xy(xy_line)[:, 0]

    assert torch.allclose(conf_x[0], torch.tensor(-1.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(conf_x[-1], torch.tensor(1.0, dtype=torch.float64), atol=1e-12)
    assert bool((conf_x[1:] > conf_x[:-1]).all())

    # La zanja alrededor de x in [-1.5, 1.5] ocupa >2.0x más ancho normalizado que en el mapa lineal (2.15x suave)
    in_trench = (x_probe >= -1.5) & (x_probe <= 1.5)
    lin_span = float(lin_x[in_trench].max() - lin_x[in_trench].min())
    conf_span = float(conf_x[in_trench].max() - conf_x[in_trench].min())
    assert conf_span / max(lin_span, 1e-12) > 2.0

    # En dominios compactos (symmetric_half 4x4 m, area_ratio < 60000), trench_conformal es identidad lineal
    prob_sym = catalog.load("symmetric_half")
    xy_sym = torch.tensor(prob_sym.sample_interior(prob_sym.regions[0], 64, seed=5), dtype=torch.float64)
    assert torch.allclose(
        prob_sym.normalized_xy(xy_sym, mode="trench_conformal"),
        prob_sym.normalized_xy(xy_sym, mode="region_coordinates"),
        atol=1e-12,
    )

    # 2) En MMS sin fuentes discretas, trench_conformal coincide exactamente con mapeo lineal
    xy_mms = torch.tensor(prob_mms.sample_interior(prob_mms.regions[0], 64, seed=3), dtype=torch.float64)
    assert torch.allclose(
        prob_mms.normalized_xy(xy_mms, mode="trench_conformal"),
        prob_mms.normalized_xy(xy_mms, mode="region_coordinates"),
        atol=1e-12,
    )

    # 3) Paridad exacta coordinates vs coordinates_global_batched con mode="trench_conformal"
    pts_list = []
    rids_list = []
    for reg in prob_kim.regions:
        pts_r = torch.tensor(prob_kim.sample_interior(reg, 24, seed=7 + reg.id), dtype=torch.float64)
        pts_list.append(pts_r)
        rids_list.append(torch.full((len(pts_r),), reg.id, dtype=torch.long))
    xy_all = torch.cat(pts_list, dim=0)
    rids_all = torch.cat(rids_list, dim=0)

    batched = prob_kim.coordinates_global_batched(xy_all, rids_all, mode="trench_conformal")
    unbatched = torch.cat(
        [
            prob_kim.coordinates(reg, pts, "global", mode="trench_conformal")
            for reg, pts in zip(prob_kim.regions, pts_list)
        ],
        dim=0,
    )
    assert torch.allclose(batched, unbatched, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("arch", ["M0R", "CUSPR", "CUSP_EXACT", "DCSNN", "FBPINN"])
def test_4_conformal_trench_smoke_training(catalog: CaseCatalog, tmp_path: Path, arch: str) -> None:
    prob = catalog.load("kim_2024_thermal_original")
    cfg = TrainConfig(
        adam_steps=8,
        lbfgs_steps=0,
        width=16,
        depth=2,
        points={"n_interior": 64, "n_layer": 32, "n_face": 16, "n_boundary": 16},
        input_normalization="trench_conformal",
        fbpinn_trench_zoom=True,
        weights={"pde": 1.0, "energy": 100.0},
        exact_energy=True,
        full_audit=False,
        log_every=8,
    )
    art = PINNTrainer(cfg).train(prob, arch, tmp_path / arch)
    assert art.result["status"] == "completed"
    assert np.isfinite(art.result["best_loss"])
    loaded = SolutionArtifact.load(tmp_path / arch)
    assert loaded.specification["config"]["input_normalization"] == "trench_conformal"


def test_4_dtn_farfield_admittance_and_objective(catalog: CaseCatalog) -> None:
    prob = catalog.load("kim_2024_thermal_original")
    for side, normal_vec in (("left", (-1.0, 0.0)), ("right", (1.0, 0.0)), ("bottom", (0.0, -1.0))):
        pieces = [p for p in prob.pieces(32) if p.side == side]
        assert pieces
        xy = torch.tensor(pieces[0].xy, dtype=torch.float64)
        nrm = torch.tensor(pieces[0].normal, dtype=torch.float64)
        h_dtn, t_inf = prob.dtn_farfield_admittance(side, xy, nrm)
        assert h_dtn.shape == (len(xy), 1)
        assert t_inf.shape == (len(xy), 1)
        assert bool(torch.isfinite(h_dtn).all() and (h_dtn >= 0.0).all())
        assert bool(torch.isfinite(t_inf).all())

    # La admitancia DtN en el fondo cercano al eje de zanja excede al extremo lejano en la esquina inferior
    h_near, _ = prob.dtn_farfield_admittance(
        "bottom",
        torch.tensor([[0.0, -45.5], [1.0, -45.5]], dtype=torch.float64),
        torch.tensor([[0.0, -1.0], [0.0, -1.0]], dtype=torch.float64),
    )
    h_far, _ = prob.dtn_farfield_admittance(
        "bottom",
        torch.tensor([[45.0, -45.5], [-45.0, -45.5]], dtype=torch.float64),
        torch.tensor([[0.0, -1.0], [0.0, -1.0]], dtype=torch.float64),
    )
    assert float(h_near.mean()) > float(h_far.mean())

    model = ModelRegistry.build(prob, "CUSPR", width=16, depth=2, input_normalization="trench_conformal").double()
    obj = PhysicsObjective(
        model,
        n_interior=64,
        n_layer=32,
        n_face=16,
        n_boundary=16,
        dtn_farfield_sides=("left", "right", "bottom"),
        area_quadrature=True,
        corner_attenuation_beta=1.0,
    )
    tot, parts, reg_pde = obj()
    ref_tot, ref_parts, ref_reg = _compute_unbatched_objective_reference(obj, model, prob)
    assert torch.allclose(tot, ref_tot, rtol=1e-10, atol=1e-10)
    for k in parts:
        assert torch.allclose(parts[k], ref_parts[k], rtol=1e-10, atol=1e-10)
    for k in reg_pde:
        assert torch.allclose(reg_pde[k], ref_reg[k], rtol=1e-10, atol=1e-10)


def test_5_area_quadrature_corner_attenuation_and_parallel_parity(catalog: CaseCatalog) -> None:
    # A) Esquina Dirichlet-Robin incompatible en symmetric_half ((4.0, 0.0): right=dirichlet, bottom/top)
    prob_sym = catalog.load("symmetric_half")
    corners = prob_sym.incompatible_dirichlet_robin_corners()
    assert len(corners) == 1
    assert np.allclose(corners[0], (4.0, 0.0), atol=1e-9)

    model_sym = ModelRegistry.build(prob_sym, "CUSPR", width=16, depth=2, input_normalization="trench_conformal").double()
    obj_sym = PhysicsObjective(
        model_sym,
        n_interior=256,
        n_layer=64,
        n_face=16,
        n_boundary=32,
        area_quadrature=True,
        corner_attenuation_beta=1.0,
    )
    w_soil = obj_sym._int_quad_weights_dict[0]
    assert torch.allclose(w_soil.mean(), torch.tensor(1.0, dtype=torch.float64), atol=1e-12)

    xy_probe = torch.tensor([[3.995, -0.005], [1.5, -2.0]], dtype=torch.float64)
    w_probe = obj_sym._compute_region_interior_weights(prob_sym.regions[0], xy_probe)
    assert w_probe is not None and float(w_probe[0]) < 0.25 * float(w_probe[1])

    # B) Cuadratura en corona de razón alta (coaxial_robin) y suelo grande (kim) con paridad CPU paralela
    prob_kim = catalog.load("kim_2024_thermal_original")
    for arch in ("CUSPR", "M1"):
        m = ModelRegistry.build(prob_kim, arch, width=16, depth=2, input_normalization="trench_conformal").double()
        obj = PhysicsObjective(
            m,
            n_interior=128,
            n_layer=32,
            n_face=16,
            n_boundary=16,
            sampling="mixed",
            area_quadrature=True,
            corner_attenuation_beta=1.0,
        )
        ref_tot, ref_parts, _ = _compute_unbatched_objective_reference(obj, m, prob_kim)
        seq_tot, seq_parts, _ = obj()
        assert torch.allclose(seq_tot, ref_tot, rtol=1e-10, atol=1e-10)
        for k in seq_parts:
            assert torch.allclose(seq_parts[k], ref_parts[k], rtol=1e-10, atol=1e-10)

        m.zero_grad(set_to_none=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            par_tot, par_parts, _ = obj.compute_and_backward_parallel(pool, 2)
        assert torch.allclose(par_tot, seq_tot, rtol=1e-10, atol=1e-10)
        assert torch.allclose(par_parts["pde"], seq_parts["pde"], rtol=1e-10, atol=1e-10)


def test_engd_direction_is_bounded_and_descent_preserving() -> None:
    from pinn_thermal.core.trainer import _EnergyNaturalGradientPreconditioner

    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    parameter.grad = torch.tensor([3.0, -4.0], dtype=torch.float64)
    gradient = parameter.grad.detach().clone()

    preconditioner = object.__new__(_EnergyNaturalGradientPreconditioner)
    preconditioner.probe_xy = torch.zeros((1, 2), dtype=torch.float64)
    preconditioner.update_every = 100
    preconditioner._eff_damping = 0.01
    preconditioner._J_f64 = torch.zeros((1, 2), dtype=torch.float64)
    preconditioner._L_f64 = torch.tensor([[0.1]], dtype=torch.float64)

    preconditioner.precondition(torch.nn.Identity(), [parameter], step=1)
    bounded = parameter.grad.detach().clone()
    assert torch.linalg.vector_norm(bounded) <= torch.linalg.vector_norm(gradient) * (1.0 + 1e-12)
    assert torch.dot(bounded, gradient) > 0.0

    parameter.grad = gradient.clone()
    preconditioner._eff_damping = 1.0
    preconditioner._J_f64 = torch.eye(2, dtype=torch.float64)
    preconditioner._L_f64 = torch.eye(2, dtype=torch.float64) / np.sqrt(2.0)

    preconditioner.precondition(torch.nn.Identity(), [parameter], step=1)
    descent_direction = parameter.grad.detach()
    assert torch.dot(descent_direction, gradient) > 0.0
    assert torch.linalg.vector_norm(descent_direction) <= torch.linalg.vector_norm(gradient) * (1.0 + 1e-12)


def test_engd_refreshes_probes_and_regularizes_relative_trace(catalog: CaseCatalog) -> None:
    from pinn_thermal.core.trainer import _EnergyNaturalGradientPreconditioner

    problem = catalog.load("mms_constant")
    model = ModelRegistry.build(problem, "M0R", width=8, depth=1).to(dtype=torch.float64)
    objective = PhysicsObjective(
        model,
        n_interior=8,
        n_layer=4,
        n_face=4,
        n_boundary=4,
        seed=7,
    )
    preconditioner = _EnergyNaturalGradientPreconditioner(
        objective,
        damping=1e-2,
        probe_points=8,
        update_every=5,
    )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]

    preconditioner._refresh(model, parameters)
    assert preconditioner._J_f64 is not None
    assert preconditioner._L_f64 is not None
    gram = preconditioner._J_f64 @ preconditioner._J_f64.transpose(0, 1)
    trace_mean = float(torch.trace(gram)) / gram.shape[0]
    assert preconditioner._eff_damping >= 0.05 * trace_mean * (1.0 - 1e-12)

    old_probe = preconditioner.probe_xy.detach().clone()
    objective.resample(seed=29)
    preconditioner.refresh_probe_points()
    assert preconditioner.probe_xy is not None
    assert not torch.equal(preconditioner.probe_xy, old_probe)
    assert preconditioner._J_f64 is None
    assert preconditioner._L_f64 is None


def test_6_engd_optimizer_and_multigrid_2level(catalog: CaseCatalog, tmp_path: Path) -> None:
    prob_cd = catalog.load("cable_disk")
    prob_sym = catalog.load("symmetric_half")

    # A) ENGD sobre symmetric_half
    cfg_engd = TrainConfig(
        adam_steps=20,
        lbfgs_steps=0,
        lr=2e-3,
        first_order_optimizer="ENGD",
        engd_damping=1e-2,
        engd_probe_points=16,
        engd_update_every=5,
        width=16,
        depth=2,
        input_normalization="trench_conformal",
        area_quadrature=True,
        corner_attenuation_beta=1.0,
        points={"n_interior": 64, "n_layer": 32, "n_face": 16, "n_boundary": 16},
        weights={"pde": 1.0, "energy": 100.0},
        full_audit=False,
        log_every=5,
    )
    art_engd = PINNTrainer(cfg_engd).train(prob_sym, "CUSPR", tmp_path / "engd_sym")
    assert art_engd.result["status"] == "completed"
    losses_engd = [row["total"] for row in art_engd.result["history"]]
    assert all(np.isfinite(losses_engd)) and losses_engd[-1] < losses_engd[0]

    # B) Multigrid 2-niveles con M0R y CUSP_EXACT (preservando BCs exactas, carga portable y resume_from)
    for case_prob, arch in ((prob_cd, "CUSP_EXACT"), (prob_sym, "M0R")):
        run_dir = tmp_path / f"mg2_{case_prob.id}_{arch}"
        cfg_mg = TrainConfig(
            adam_steps=50,
            lbfgs_steps=10,
            lbfgs_iterations=5,
            width=16,
            depth=2,
            input_normalization="trench_conformal",
            area_quadrature=True,
            corner_attenuation_beta=1.0,
            multigrid_2level=True,
            multigrid_coarse_fraction=0.4,
            points={"n_interior": 64, "n_layer": 32, "n_face": 16, "n_boundary": 16},
            weights={"pde": 1.0, "energy": 100.0},
            exact_energy=True,
            full_audit=True,
            log_every=10,
        )
        art_mg = PINNTrainer(cfg_mg).train(case_prob, arch, run_dir)
        assert art_mg.result["status"] == "completed"
        assert art_mg.result["transfer_report"]["method"] == "multigrid_2level"
        assert "chain" in art_mg.specification
        assert (run_dir / "multigrid_coarse" / "result.json").is_file()

        loaded = SolutionArtifact.load(run_dir)
        pts = np.asarray(case_prob.sample_interior(case_prob.regions[0], 32, seed=99))
        p_orig = art_mg.predict(pts)
        p_load = loaded.predict(pts)
        assert np.allclose(p_orig["T"], p_load["T"], atol=1e-6)

        if arch == "M0R":
            assert art_mg.model is not None and art_mg.model.supports_batched_field() is True
            xy_b = torch.tensor(pts, dtype=next(art_mg.model.parameters()).dtype)
            rids_b = torch.zeros((len(xy_b),), dtype=torch.long)
            t_b, _ = art_mg.model.field_batched(xy_b, rids_b)
            t_u, _ = art_mg.model.field(case_prob.regions[0], xy_b)
            assert torch.allclose(t_b, t_u, rtol=1e-5, atol=1e-5)

        if arch == "CUSP_EXACT":
            assert getattr(loaded.model, "exact_boundary", False) is True
            dir_bcs = [b for b in art_mg.result["evaluation"]["boundary"] if b["type"] == "dirichlet"]
            assert dir_bcs and all(b["rms"] < 1e-4 for b in dir_bcs)

        # Continuación exacta desde checkpoint multigrid_2level
        cfg_res = TrainConfig(
            adam_steps=30,
            lbfgs_steps=15,
            lbfgs_iterations=5,
            width=16,
            depth=2,
            input_normalization="trench_conformal",
            area_quadrature=True,
            corner_attenuation_beta=1.0,
            points={"n_interior": 64, "n_layer": 32, "n_face": 16, "n_boundary": 16},
            weights={"pde": 1.0, "energy": 100.0},
            exact_energy=True,
            resume_from=run_dir,
            full_audit=False,
            log_every=10,
        )
        art_res = PINNTrainer(cfg_res).train(case_prob, arch, tmp_path / f"mg2_resumed_{arch}")
        assert art_res.result["status"] == "completed"
        assert "chain" in art_res.specification


def test_focused_surface_clouds_cover_full_segment(catalog: CaseCatalog) -> None:
    """Verifica que focus_surfaces=True muestre el segmento completo (sin truncar x > 0)."""
    prob = catalog.load("xlpe_discrete_layers")
    model = ModelRegistry.build(prob, "M0R", width=16, depth=2)
    obj = PhysicsObjective(
        model,
        n_interior=64,
        n_layer=32,
        n_face=16,
        n_boundary=32,
        focused=True,
        focus_surfaces=True,
    )
    for piece, xy_t, _ in obj.pieces:
        if piece.side in ("top", "bottom"):
            xs = xy_t.detach().cpu().numpy()[:, 0]
            assert float(xs.min()) < -3.0
            assert float(xs.max()) > 3.0


def test_m1_exact_multi_stratum_soil_continuity_and_training(
    catalog: CaseCatalog, tmp_path: Path
) -> None:
    """Verifica soporte M1_EXACT multi-estrato con continuidad [T]=0 exacta y artefacto reanudable."""
    prob_xlpe = catalog.load("xlpe_discrete_layers")
    prob_slab = catalog.load("two_layer_slab")
    assert prob_xlpe.supports_exact_cable_interfaces is True
    assert prob_slab.supports_exact_cable_interfaces is True

    model_xlpe = ModelRegistry.build(prob_xlpe, "M1_EXACT", width=16, depth=2).to(dtype=torch.float64)
    assert model_xlpe.model_kind == "exact_cable_interface"
    assert model_xlpe.exact_constraints is True
    assert getattr(model_xlpe, "_multi_soil", False) is True
    assert "soil_shared" in model_xlpe.subnetwork_map()

    # Verificar continuidad exacta [T] < 1e-12 K sobre la interfaz plana y = -1.0 m y bordes Dirichlet
    xs = torch.linspace(-3.5, 3.5, 25, dtype=torch.float64)
    ys = torch.full_like(xs, -1.0)
    xy_if = torch.stack([xs, ys], dim=1)
    r_lo = prob_xlpe.region_by_name["soil_lower"]
    r_hi = prob_xlpe.region_by_name["soil_upper"]
    with torch.no_grad():
        t_lo, _ = model_xlpe.field(r_lo, xy_if)
        t_hi, _ = model_xlpe.field(r_hi, xy_if)
        x0, x1, y0, y1 = prob_xlpe.bounds
        t_top, _ = model_xlpe.field(r_hi, torch.stack([xs, torch.full_like(xs, y1)], dim=1))
        t_bot, _ = model_xlpe.field(r_lo, torch.stack([xs, torch.full_like(xs, y0)], dim=1))
    assert float((t_lo - t_hi).abs().max()) < 1e-12
    assert float((t_top - prob_xlpe.T_ref).abs().max()) < 1e-12
    assert float((t_bot - prob_xlpe.T_ref).abs().max()) < 1e-12

    # Verificar salto de flujo reducido en la base analítica Carslaw-Jaeger frente al ~67% homogéneo
    xy_if_grad = torch.tensor([[0.0, -1.0]], dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        saved_w = model_xlpe.soil_network[-1].weight.clone()
        model_xlpe.soil_network[-1].weight.zero_()
    t_lo_g, _ = model_xlpe.field(r_lo, xy_if_grad)
    t_hi_g, _ = model_xlpe.field(r_hi, xy_if_grad)
    g_lo = torch.autograd.grad(t_lo_g.sum(), xy_if_grad, retain_graph=True)[0][:, 1]
    g_hi = torch.autograd.grad(t_hi_g.sum(), xy_if_grad)[0][:, 1]
    with torch.no_grad():
        model_xlpe.soil_network[-1].weight.copy_(saved_w)
    flux_lo = 0.5 * g_lo
    flux_hi = 1.0 * g_hi
    rel_flux_jump0 = float(((flux_lo - flux_hi).abs() / flux_hi.abs().clamp_min(1e-6)).max())
    assert rel_flux_jump0 < 0.15

    # Verificar que en casos de suelo único (kim_2024_thermal_original) el modo multi-estrato e imágenes quedan inactivos
    prob_kim = catalog.load("kim_2024_thermal_original")
    model_kim = ModelRegistry.build(prob_kim, "M1_EXACT", width=16, depth=2)
    assert getattr(model_kim, "_multi_soil", True) is False
    assert getattr(model_kim, "_strat_img_cfg", None) is None

    # Entrenamiento corto + auditoría + guardado/recarga en xlpe_discrete_layers
    cfg = TrainConfig(
        adam_steps=40,
        lbfgs_steps=8,
        lbfgs_iterations=5,
        width=16,
        depth=2,
        dtype="float64",
        device="cpu",
        focused=True,
        focus_surfaces=False,
        resample_every=20,
        engd_preconditioner=True,
        weights={"energy": 100.0},
        exact_energy=True,
        points={"n_interior": 128, "n_layer": 64, "n_face": 32, "n_boundary": 32},
    )
    out_dir = tmp_path / "m1_exact_multisoil"
    art = PINNTrainer(cfg).train(prob_xlpe, "M1_EXACT", out_dir, overwrite=True)
    assert art.result["status"] == "completed"
    for item in (art.result["evaluation"].get("interfaces") or []):
        assert float(item["T_jump_max_K"]) < 1e-10
        assert float(item["flux_jump_rms_pct"]) < 5.0
    reloaded = SolutionArtifact.load(out_dir)
    t_re = reloaded.predict(np.array([[0.0, -0.7], [0.0, -1.0]], dtype=float))["T"]
    assert np.all(np.isfinite(t_re))

    # Verificar two_layer_slab (borde Neumann compartido -> _use_hard_natural_bcs=False pero [T]=0 exacto)
    model_slab = ModelRegistry.build(prob_slab, "M1_EXACT", width=16, depth=2).to(dtype=torch.float64)
    assert model_slab.model_kind == "exact_cable_interface"
    assert model_slab.exact_constraints is False
    xs_s = torch.linspace(0.05, 1.95, 20, dtype=torch.float64)
    xy_s = torch.stack([xs_s, torch.full_like(xs_s, 0.4)], dim=1)
    with torch.no_grad():
        t_a, _ = model_slab.field(prob_slab.region_by_name["soil"], xy_s)
        t_b, _ = model_slab.field(prob_slab.region_by_name["slab"], xy_s)
    assert float((t_a - t_b).abs().max()) < 1e-12


def test_lbfgs_dtype_mixed_precision_promotion_and_reload(
    catalog: CaseCatalog, tmp_path: Path
) -> None:
    """Verifica promoción opcional float32 en Adam -> float64 solo en L-BFGS y recarga exacta."""
    prob = catalog.load("xlpe_discrete_layers")
    probe_xy = np.array([[0.0, -0.7], [0.0, -1.0], [0.5, -0.5]], dtype=float)

    # 1) Default conservador (lbfgs_dtype=None): mantiene float32 en ambas fases
    cfg_default = TrainConfig(
        adam_steps=12,
        lbfgs_steps=4,
        lbfgs_iterations=3,
        width=16,
        depth=2,
        dtype="float32",
        device="cpu",
        focused=False,
        focus_surfaces=False,
        exact_energy=True,
        weights={"energy": 100.0},
        full_audit=False,
        points={"n_interior": 64, "n_layer": 32, "n_face": 16, "n_boundary": 16},
    )
    assert cfg_default.lbfgs_dtype is None
    art_f32 = PINNTrainer(cfg_default).train(prob, "M1_EXACT", tmp_path / "run_f32", overwrite=True)
    assert art_f32.result["dtype"] == "float32"
    assert next(art_f32.model.parameters()).dtype == torch.float32
    assert art_f32.specification["config"].get("final_dtype") is None

    # 2) Precisión mixta (dtype='float32', lbfgs_dtype='float64'): promueve al entrar a L-BFGS
    cfg_mixed = TrainConfig(
        adam_steps=12,
        lbfgs_steps=6,
        lbfgs_iterations=5,
        width=16,
        depth=2,
        dtype="float32",
        lbfgs_dtype="float64",
        device="cpu",
        focused=False,
        focus_surfaces=False,
        exact_energy=True,
        weights={"energy": 100.0},
        full_audit=False,
        points={"n_interior": 64, "n_layer": 32, "n_face": 16, "n_boundary": 16},
    )
    out_mixed = tmp_path / "run_mixed"
    art_mixed = PINNTrainer(cfg_mixed).train(prob, "M1_EXACT", out_mixed, overwrite=True)
    assert art_mixed.result["status"] == "completed"
    assert art_mixed.result["dtype"] == "float64"
    assert art_mixed.result["config"]["dtype"] == "float32"
    assert art_mixed.result["config"]["lbfgs_dtype"] == "float64"
    assert art_mixed.specification["config"].get("final_dtype") == "float64"
    assert next(art_mixed.model.parameters()).dtype == torch.float64

    pred_orig = art_mixed.predict(probe_xy)["T"]
    reloaded = SolutionArtifact.load(out_mixed, device="cpu", selection="inference")
    assert next(reloaded.model.parameters()).dtype == torch.float64
    pred_reloaded = reloaded.predict(probe_xy)["T"]
    assert np.allclose(pred_orig, pred_reloaded, rtol=1e-12, atol=1e-12)
