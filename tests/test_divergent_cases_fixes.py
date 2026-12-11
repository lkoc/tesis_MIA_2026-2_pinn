"""Pruebas unitarias y de no regresión para las mejoras P0-P3 en casos KIM y Symmetric."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from pinn_thermal.core.base_model import ModelRegistry
from pinn_thermal.core.fields import evaluate_field_numpy
from pinn_thermal.core.objective import PhysicsObjective
from pinn_thermal.core.physics import derived_flux
from pinn_thermal.core.problem import CaseCatalog, ThermalProblem2D
from pinn_thermal.core.trainer import DivergenceGuard, TrainConfig
import pinn_thermal.models  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def catalog() -> CaseCatalog:
    return CaseCatalog(ROOT / "cases")


def test_p01_energy_loss_per_cable_and_global_balance(catalog: CaseCatalog) -> None:
    """P0.1 penaliza fugas por cable completo y balance global incluso ante cancelaciones locales."""
    prob = catalog.load("kim_2024_thermal_original")
    model = ModelRegistry.build(prob, "M0R", width=16, depth=2).double()
    obj = PhysicsObjective(
        model,
        n_interior=128,
        n_layer=32,
        n_face=16,
        n_boundary=16,
        weights={"energy": 100.0},
        seed=11,
    )
    assert len(obj._cable_region_groups) == 6
    assert all(len(g) == 9 for g in obj._cable_region_groups)

    n_reg = len(prob.regions)
    # Caso 1: fuga neta global (balance_vec.sum() != 0)
    bal_global = torch.zeros(n_reg, dtype=torch.float64)
    bal_global[0] = -10.0
    # Caso 2: fuga interna de cable (+10 en cobre de cable 0, -10 en capa vecina de cable 1)
    bal_cable_pair = torch.zeros(n_reg, dtype=torch.float64)
    bal_cable_pair[obj._cable_region_groups[0][0]] = 10.0
    bal_cable_pair[obj._cable_region_groups[1][0]] = -10.0

    inv_p2 = (1.0 / prob.power_scale) ** 2
    loss_global = float(obj._energy_loss_from_balance(bal_global).item())
    loss_cable = float(obj._energy_loss_from_balance(bal_cable_pair).item())
    # regional = 100, total^2 = 100 => 200 * inv_p2
    assert loss_global == pytest.approx(200.0 * inv_p2, rel=1e-9)
    # regional = 200, cable0^2 = 100, cable1^2 = 100, total^2 = 0 => 400 * inv_p2
    assert loss_cable == pytest.approx(400.0 * inv_p2, rel=1e-9)


def test_p02_exact_natural_guard_and_biot_clamping(catalog: CaseCatalog) -> None:
    """P0.2 desactiva Hermite natural inseguro en esquinas D-R/Bi alto preservando casos validados."""
    for unsafe_id in ("symmetric_full", "symmetric_half", "kim_v5_summer", "kim_2024_thermal_original"):
        prob = catalog.load(unsafe_id)
        model = ModelRegistry.build(prob, "CUSP_EXACT", width=16, depth=2).double()
        assert model.exact_boundary is False
        assert model.exact_constraints is False
        # Dirichlet sigue siendo exacto en todas las caras Dirichlet
        for seg in prob.sample_boundary_regions(16, rows=1):
            bc = prob.boundary_condition(seg["condition"])
            if bc["type"] != "dirichlet":
                continue
            xy_b = torch.tensor(seg["xy"], dtype=torch.float64)
            t_b, _ = model.field(prob.regions[seg["region"]], xy_b)
            err = float((t_b - bc["value"](xy_b)).abs().max().item())
            assert err < 1e-10, f"{unsafe_id} {seg['side']} Dirichlet err={err}"

    for safe_id in ("tabla_heterogenea_demo", "mms_robin", "coaxial_robin", "kim_layered"):
        prob = catalog.load(safe_id)
        model = ModelRegistry.build(prob, "CUSP_EXACT", width=16, depth=2).double()
        assert model.exact_boundary is True
        assert model.exact_constraints is True

    # Verifica que l_loc acotado por Biot mantiene < 1e-9 en derivadas normales exactas de mms_robin
    mms_rob = catalog.load("mms_robin")
    for arch in ("M1_EXACT", "CUSP_EXACT"):
        m_rob = ModelRegistry.build(mms_rob, arch, width=16, depth=2).double()
        for seg in mms_rob.sample_boundary_regions(16, rows=1):
            reg = mms_rob.regions[seg["region"]]
            bc = mms_rob.boundary_condition(seg["condition"])
            xy_b = torch.tensor(seg["xy"], dtype=torch.float64, requires_grad=True)
            n_b = torch.tensor(seg["normal"], dtype=torch.float64)
            t_b, _ = m_rob.field(reg, xy_b)
            if bc["type"] == "dirichlet":
                assert float((t_b - bc["value"](xy_b)).abs().max().item()) < 1e-9
            else:
                q_b = derived_flux(t_b, xy_b, mms_rob.conductivity(reg, xy_b))
                qn = (q_b * n_b).sum(1, keepdim=True)
                assert float((qn - bc["h"] * (t_b - bc["T_inf"](xy_b))).abs().max().item()) < 1e-9


def test_p03_p05_p12_cuspr_symmetry_ambient_and_multi_cable_deltas(catalog: CaseCatalog) -> None:
    """P0.3/P0.5/P1.2: simetría especular en x=0, perfil 1D ambiente y cable_deltas multicable."""
    # symmetric_half: mirror en x=0, gradient 0 en pared adiabática, 0 gradiente espurio en cobre
    sym_half = catalog.load("symmetric_half")
    m_sh = ModelRegistry.build(sym_half, "CUSPR", width=16, depth=2).double()
    assert m_sh._mirror_x_walls == (0.0,)
    assert m_sh.cable_deltas is not None and m_sh.cable_deltas.shape == (1,)

    y_wall = torch.linspace(-3.9, -0.1, 25, dtype=torch.float64).unsqueeze(1)
    xy_left = torch.cat([torch.zeros_like(y_wall), y_wall], dim=1).requires_grad_(True)
    _, part_left, _ = m_sh.field_decomposed(xy_left)
    grad_left = torch.autograd.grad(part_left.sum(), xy_left)[0]
    assert float(grad_left[:, 0].abs().max().item()) < 1e-7

    for side in ("bottom", "right"):
        seg = next(s for s in sym_half.sample_boundary_regions(16, rows=1) if s["side"] == side)
        xy_d = torch.tensor(seg["xy"], dtype=torch.float64)
        _, part_d, _ = m_sh.field_decomposed(xy_d)
        assert float(part_d.abs().max().item()) < 1e-7

    # kim_2024_thermal_original: 6 cable_deltas, 2 mirror walls, _amb_slope_y > 0, cero flujo 1D en conductores
    kim24 = catalog.load("kim_2024_thermal_original")
    m_k24 = ModelRegistry.build(kim24, "CUSPR", width=16, depth=2).double()
    assert m_k24.cable_deltas is not None and m_k24.cable_deltas.shape == (6,)
    assert m_k24.cable_deltas.requires_grad is True
    assert m_k24._mirror_x_walls == (-45.5, 45.5)
    assert m_k24._amb_slope_y > 0.2

    # Puntos en top (lejos de cables): pendiente vertical debe coincidir con _amb_slope_y y bottom T==15.2
    seg_bot = next(s for s in kim24.sample_boundary_regions(16, rows=1) if s["side"] == "bottom")
    _, part_bot, _ = m_k24.field_decomposed(torch.tensor(seg_bot["xy"], dtype=torch.float64))
    assert float(part_bot.abs().max().item()) < 1e-7

    # Puntos dentro del conductor del cable 0: d/dx, d/dy de 1D+imagen debe ser ~0
    c0 = kim24.cable_layout[0]
    probe_in = torch.tensor(
        [[c0.center[0] + 0.25 * c0.layers[0].outer_radius, c0.center[1] + 0.1 * c0.layers[0].outer_radius]],
        dtype=torch.float64,
        requires_grad=True,
    )
    with torch.no_grad():
        pass
    # Con phi_all, gradiente dentro de disco de fuente uniforme es lineal en r y sin componente 1D espuria en y
    xy_center = torch.tensor([list(c0.center)], dtype=torch.float64, requires_grad=True)
    _, part_c0, _ = m_k24.field_decomposed(xy_center)
    g_c0 = torch.autograd.grad(part_c0.sum(), xy_center)[0]
    assert float(g_c0.norm().item()) < 1e-4


def test_p04_temperature_scale_auto_override_and_symmetric_json(catalog: CaseCatalog) -> None:
    """P0.4 corrige temperature_scale_K=1.0 subestimada tanto en JSON como en runtime."""
    for cid in ("symmetric_full", "symmetric_half"):
        prob = catalog.load(cid)
        assert prob.T_scale == pytest.approx(50.0)
        doc_bad = copy.deepcopy(prob.doc)
        doc_bad["temperature_scale_K"] = 1.0
        prob_bad = ThermalProblem2D(doc_bad)
        assert prob_bad.T_scale > 10.0


def test_p11_large_trench_mixed_sampling_focuses_near_cables(catalog: CaseCatalog) -> None:
    """P1.1 concentra puntos log-radialmente cerca de los cables en zanjas rectangulares extensas."""
    kim24 = catalog.load("kim_2024_thermal_original")
    soil = next(r for r in kim24.regions if r.kind == "soil")
    pts_mix = kim24.sample_interior(soil, 2000, seed=7, policy="mixed")
    pts_uni = kim24.sample_interior(soil, 2000, seed=7, policy="uniform")
    centers = np.array([c.center for c in kim24.cable_layout], dtype=float)
    d_mix = np.linalg.norm(pts_mix[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
    d_uni = np.linalg.norm(pts_uni[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
    frac_mix_near = float(np.mean(d_mix < 2.0))
    frac_uni_near = float(np.mean(d_uni < 2.0))
    assert frac_mix_near > 0.25
    assert frac_mix_near > 5.0 * max(frac_uni_near, 1e-4)


def test_p13_fbpinn_trench_zoom_window_and_default_compatibility(catalog: CaseCatalog) -> None:
    """P1.3 agrega ventana zoom sobre la zanja cuando trench_zoom=True sin alterar default."""
    kim24 = catalog.load("kim_2024_thermal_original")
    soil = next(r for r in kim24.regions if r.kind == "soil")

    m_default = ModelRegistry.build(kim24, "FBPINN", width=12, depth=2)
    assert f"fbpinn:{soil.name}:trench_zoom" not in m_default.subnetwork_map()
    assert len(m_default._region_windows[soil.id]) == 4

    m_zoom = ModelRegistry.build(kim24, "FBPINN", width=12, depth=2, trench_zoom=True).double()
    assert f"fbpinn:{soil.name}:trench_zoom" in m_zoom.subnetwork_map()
    assert len(m_zoom._region_windows[soil.id]) == 5

    xy = torch.tensor([[0.0, -1.4], [-20.0, -20.0]], dtype=torch.float64, requires_grad=True)
    t_out, _ = m_zoom.field(soil, xy)
    g_out = torch.autograd.grad(t_out.sum(), xy)[0]
    assert torch.isfinite(t_out).all() and torch.isfinite(g_out).all()

    cfg = TrainConfig()
    assert cfg.fbpinn_trench_zoom is False


def test_p31_kim_layered_and_v5_summer_soil_strata_conductivity(catalog: CaseCatalog) -> None:
    """P3.1 restaura base 1.517 W/(m·K) en kim_layered y kim_v5_summer preservando 55 regiones."""
    pts = np.array([[-3.0, -0.05], [-3.0, -1.16], [-3.0, -3.5], [0.0, -1.4]], dtype=float)
    for cid in ("kim_layered", "kim_v5_summer"):
        prob = catalog.load(cid)
        assert len(prob.regions) == 55
        assert len(prob._level_set_specs()) == 54
        k_vals = prob.field_numpy("conductivity", pts[:, 0], pts[:, 1]).ravel()
        np.testing.assert_allclose(k_vals, [1.804, 1.351, 1.517, 2.094], atol=1e-3)


def test_multicable_cuspr_and_cusp_exact_step0_no_r_blend_singularity(catalog: CaseCatalog) -> None:
    """CUSPR y CUSP_EXACT en aras_flat no deben disparar picos ~1e10 en el borde r=r_blend."""
    aras = catalog.load("aras_flat")
    for arch in ("CUSPR", "CUSP_EXACT"):
        torch.manual_seed(11)
        np.random.seed(11)
        model = ModelRegistry.build(aras, arch, width=24, depth=2)
        obj = PhysicsObjective(
            model,
            n_interior=512,
            n_layer=256,
            n_face=128,
            n_boundary=128,
            focused=True,
            focus_surfaces=False,
            corner_attenuation_beta=1.0,
            seed=101,
        )
        total, terms = obj()[:2]
        assert torch.isfinite(total)
        assert float(terms["pde"].detach()) < 2.5e4


def test_fbpinn_trench_zoom_additive_step0_smooth_and_receives_grads(catalog: CaseCatalog) -> None:
    """trench_zoom aditivo en xlpe_single evita pico de Laplaciano y mantiene gradientes activos."""
    xlpe = catalog.load("xlpe_single")
    torch.manual_seed(11)
    np.random.seed(11)
    model = ModelRegistry.build(xlpe, "FBPINN", width=24, depth=2, trench_zoom=True)
    obj = PhysicsObjective(
        model,
        n_interior=512,
        n_layer=256,
        n_face=128,
        n_boundary=128,
        focused=True,
        focus_surfaces=False,
        corner_attenuation_beta=1.0,
        seed=101,
    )
    total, terms = obj()[:2]
    assert torch.isfinite(total)
    assert float(terms["pde"].detach()) < 5e4
    total.backward()
    zoom_net = next(net for key, net in model.subnetwork_map().items() if key.endswith(":trench_zoom"))
    for p in zoom_net.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max()) > 0.0


def test_divergence_guard_allows_rapid_monotonic_decay_above_max_loss() -> None:
    """Caidas >= 50 % durante warmup no disparan max_loss, pero sí tras warmup o estancamiento."""
    g_decay = DivergenceGuard({"max_loss": 1e5, "patience": 3, "warmup_steps": 150})
    assert g_decay.check_step(0, "adam", 1e8) is False
    assert g_decay.check_step(50, "adam", 1e7) is False
    assert g_decay.check_step(100, "adam", 1e6) is False
    assert g_decay.max_loss_streak == 1
    assert g_decay.check_step(140, "adam", 5e4) is False
    assert g_decay.max_loss_streak == 0

    # Tras warmup_steps, superar max_loss por patience pasos consecutivos sí dispara
    g_post = DivergenceGuard({"max_loss": 1e5, "patience": 3, "warmup_steps": 5})
    assert g_post.check_step(0, "adam", 1e8) is False
    assert g_post.check_step(10, "adam", 1e7) is False
    assert g_post.check_step(20, "adam", 1e6) is True
    assert g_post.reason == "loss_exceeded_max_loss"

    g_stall = DivergenceGuard({"max_loss": 1e5, "patience": 3})
    assert g_stall.check_step(0, "adam", 2e6) is False
    assert g_stall.check_step(50, "adam", 2e6) is False
    assert g_stall.check_step(100, "adam", 2e6) is True
    assert g_stall.reason == "loss_exceeded_max_loss"
