"""Pruebas adversarias Tier 5 para regresiones de esquinas, polígonos, BCs naturales compartidas y casos borde."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import pinn_thermal.models  # noqa: F401
from pinn_thermal.core.attention import ResidualBasedAttention
from pinn_thermal.core.base_model import ModelRegistry
from pinn_thermal.core.evaluation import ErrorMetrics
from pinn_thermal.core.objective import PhysicsObjective
from pinn_thermal.core.physics import derived_flux
from pinn_thermal.core.problem import CaseCatalog, ThermalProblem2D
from pinn_thermal.core.schema import SCHEMA_V4
from pinn_thermal.core.trainer import PINNTrainer, TrainConfig

EXACT_ARCHITECTURES = (
    "M1_EXACT",
    "CUSP_EXACT",
    "M0_EXACT",
    "DCSNN_EXACT",
    "FBPINN_EXACT",
    "M0_EXACT_BC",
    "M1_EXACT_BC",
    "DCSNN_EXACT_BC",
)


@pytest.mark.parametrize("arch", EXACT_ARCHITECTURES)
def test_exact_models_preserve_boundary_values_and_bounded_grad_at_corners(catalog: CaseCatalog, arch: str) -> None:
    # 1) Dirichlet-Dirichlet corners (cable_disk, mms_sine)
    cd = catalog.load("cable_disk")
    m_cd = ModelRegistry.build(cd, arch, width=8, depth=2).double()
    x0, x1, y0, y1 = cd.bounds
    corners = torch.tensor([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=torch.float64)
    t_cd, _ = m_cd.field(cd.regions[0], corners)
    assert torch.allclose(t_cd, torch.full_like(t_cd, 20.0), atol=1e-6)

    near = torch.tensor([[x0 + 1e-10, y0 + 1e-10]], dtype=torch.float64, requires_grad=True)
    t_near, _ = m_cd.field(cd.regions[0], near)
    g_near = torch.autograd.grad(t_near.sum(), near)[0]
    assert float((t_near - 20.0).abs().item()) < 1e-4
    assert float(g_near.norm().item()) < 1e4

    # 2) Dirichlet-Natural corners (two_layer_slab, tabla_heterogenea_demo, mms_robin)
    tls = catalog.load("two_layer_slab")
    m_tls = ModelRegistry.build(tls, arch, width=8, depth=2).double()
    t_bl, _ = m_tls.field(tls.regions[0], torch.tensor([[0.0, 0.0]], dtype=torch.float64))
    assert abs(float(t_bl.item()) - 20.0) < 1e-6

    tabla = catalog.load("tabla_heterogenea_demo")
    m_tab = ModelRegistry.build(tabla, arch, width=8, depth=2).double()
    tx0, tx1, ty0, ty1 = tabla.bounds
    t_tab_c, _ = m_tab.field(tabla.regions[0], torch.tensor([[tx0, ty0], [tx1, ty0]], dtype=torch.float64))
    assert torch.allclose(t_tab_c, torch.full_like(t_tab_c, float(tabla.T_ref)), atol=1e-6)

    mms_rob = catalog.load("mms_robin")
    m_rob = ModelRegistry.build(mms_rob, arch, width=8, depth=2).double()
    rx0, rx1, ry0, ry1 = mms_rob.bounds
    t_rob_c, _ = m_rob.field(
        mms_rob.regions[0],
        torch.tensor([[rx0, ry0], [rx1, ry0], [rx0, ry1], [rx1, ry1]], dtype=torch.float64),
    )
    assert torch.allclose(t_rob_c, torch.full_like(t_rob_c, 20.0), atol=1e-6)

    # 3) Robin-Robin corners (coaxial_robin): sin colapso a 0.0, continuidad con t_near y gradiente acotado
    torch.manual_seed(0)
    coax = catalog.load("coaxial_robin")
    m_coax = ModelRegistry.build(coax, arch, width=8, depth=2).double()
    cx0, cx1, cy0, cy1 = coax.bounds
    corners_coax = torch.tensor([[cx0, cy0], [cx1, cy1]], dtype=torch.float64)
    t_rc, _ = m_coax.field(coax.regions[0], corners_coax)
    assert torch.isfinite(t_rc).all()
    assert float(t_rc.abs().min().item()) > 1.0
    if arch in ("M1_EXACT", "CUSP_EXACT"):
        assert float(t_rc.min().item()) > 10.0
    if hasattr(m_coax, "base_model"):
        t_base_c, _ = m_coax.base_model.field(coax.regions[0], corners_coax)
        assert torch.allclose(t_rc, t_base_c, atol=1e-12)

    near_coax = torch.tensor([[cx0 + 1e-10, cy0 + 1e-10]], dtype=torch.float64, requires_grad=True)
    t_near_c, _ = m_coax.field(coax.regions[0], near_coax)
    g_near_c = torch.autograd.grad(t_near_c.sum(), near_coax)[0]
    assert float((t_near_c - t_rc[0:1]).abs().item()) < 1e-4
    assert torch.isfinite(t_near_c).all() and float(g_near_c.norm().item()) < 1e4


@pytest.mark.parametrize("arch", ["M1_EXACT", "CUSP_EXACT", "M0_EXACT", "DCSNN_EXACT", "FBPINN_EXACT"])
def test_exact_natural_normal_derivatives_and_batched_parity(catalog: CaseCatalog, arch: str) -> None:
    """Verifica derivadas normales exactas (<1e-9) en lados naturales y paridad field_batched (<1e-12)."""
    for case_id in ("mms_robin", "coaxial_robin", "annulus"):
        prob = catalog.load(case_id)
        torch.manual_seed(0)
        model = ModelRegistry.build(prob, arch, width=16, depth=2).double()
        all_xy = []
        all_rids = []
        ref_t = []
        for seg in prob.sample_boundary_regions(16, rows=1):
            reg = prob.regions[seg["region"]]
            bc = prob.boundary_condition(seg["condition"])
            xy_b = torch.tensor(seg["xy"], dtype=torch.float64, requires_grad=True)
            n_b = torch.tensor(seg["normal"], dtype=torch.float64)
            t_b, _ = model.field(reg, xy_b)
            all_xy.append(xy_b.detach())
            all_rids.append(torch.full((len(xy_b),), reg.id, dtype=torch.long))
            ref_t.append(t_b.detach())
            if bc["type"] == "dirichlet":
                err = float((t_b - bc["value"](xy_b)).abs().max().item())
            else:
                q_b = derived_flux(t_b, xy_b, prob.conductivity(reg, xy_b))
                qn = (q_b * n_b).sum(1, keepdim=True)
                if bc["type"] == "neumann":
                    err = float((qn - bc["value"](xy_b)).abs().max().item())
                else:
                    err = float((qn - bc["h"] * (t_b - bc["T_inf"](xy_b))).abs().max().item())
            assert err < 1e-9, f"{arch} en {case_id} ({seg['side']}): err={err}"

        t_batched, _ = model.field_batched(torch.cat(all_xy, dim=0), torch.cat(all_rids, dim=0))
        assert float((t_batched - torch.cat(ref_t, dim=0)).abs().max().item()) < 1e-12


def test_incompatible_dirichlet_corners_fallback_preserves_side_interiors() -> None:
    """Si dos bordes Dirichlet adyacentes tienen salto en esquina, Shepard seguro preserva el interior."""
    doc = {
        "schema": SCHEMA_V4,
        "id": "incompatible_corner",
        "domain": {"shape": "rectangle", "bounds": [0.0, 1.0, 0.0, 1.0]},
        "boundaries": {
            "bottom": {"type": "dirichlet", "value": 20.0},
            "top": {"type": "dirichlet", "value": 20.0},
            "left": {"type": "dirichlet", "value": 30.0},
            "right": {"type": "dirichlet", "value": 30.0},
        },
        "regions": [
            {"id": "domain", "priority": 0, "shape": {"type": "rectangle", "bounds": [0.0, 1.0, 0.0, 1.0]}, "conductivity": 1.0, "source": 0.0},
        ],
    }
    prob = ThermalProblem2D(doc)
    model = ModelRegistry.build(prob, "M0_EXACT_BC", width=8, depth=2).double()
    pts = torch.tensor([[0.5, 0.0], [0.0, 0.5], [0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    t_vals, _ = model.field(prob.regions[0], pts)
    assert abs(float(t_vals[0].item()) - 20.0) < 1e-12
    assert abs(float(t_vals[1].item()) - 30.0) < 1e-12
    assert abs(float(t_vals[2].item()) - 25.0) < 1e-12
    g = torch.autograd.grad(t_vals.sum(), pts)[0]
    assert torch.isfinite(g).all()


def test_sample_boundary_regions_splits_polygon_touching_domain_edge() -> None:
    doc = {
        "schema": SCHEMA_V4,
        "id": "poly_trench_top",
        "domain": {"shape": "rectangle", "bounds": [-2.0, 2.0, -2.0, 0.0]},
        "boundaries": {
            "bottom": {"type": "dirichlet", "value": 20.0},
            "top": {"type": "robin", "h_W_m2K": 10.0, "T_inf_C": 25.0},
            "left": {"type": "neumann", "q_n_W_m2": 0.0},
            "right": {"type": "neumann", "q_n_W_m2": 0.0},
        },
        "regions": [
            {"id": "soil", "priority": 0, "shape": {"type": "rectangle", "bounds": [-2.0, 2.0, -2.0, 0.0]}, "conductivity": 1.0, "source": 0.0},
            {"id": "trench", "kind": "material", "priority": 1, "shape": {"type": "polygon", "vertices": [[-0.5, -0.5], [0.5, -0.5], [0.8, 0.0], [-0.8, 0.0]]}, "conductivity": 3.0, "source": 100.0},
        ],
    }
    prob = ThermalProblem2D(doc)
    top_segs = [s for s in prob.sample_boundary_regions(16) if s["side"] == "top"]
    assert len(top_segs) == 3
    for seg in top_segs:
        assert np.all(prob.owner(seg["xy"][:, 0], seg["xy"][:, 1]) == seg["region"])


def test_m0_exact_bc_shared_natural_boundary_preserves_continuity(catalog: CaseCatalog) -> None:
    tls = catalog.load("two_layer_slab")
    doc_qn = copy.deepcopy(tls.doc)
    doc_qn["boundaries"]["left"] = {"type": "neumann", "q_n_W_m2": 50.0}
    prob = ThermalProblem2D(doc_qn)
    m = ModelRegistry.build(prob, "M0_EXACT_BC", width=12, depth=2).double()
    assert m.exact_boundary is False
    assert m.exact_constraints is False

    pts = torch.tensor([[0.05, 0.4], [0.5, 0.4]], dtype=torch.float64)
    t0, _ = m.field(prob.regions[0], pts)
    t1, _ = m.field(prob.regions[1], pts)
    assert float((t0 - t1).abs().max().item()) < 1e-10

    # Verificar BCs Dirichlet externas exactas y pérdida débil Neumann activa
    for seg in prob.sample_boundary_regions(12, rows=1):
        bc = prob.boundary_condition(seg["condition"])
        if bc["type"] == "dirichlet":
            xy_b = torch.tensor(seg["xy"], dtype=torch.float64)
            t_b, _ = m.field(prob.regions[seg["region"]], xy_b)
            assert float((t_b - bc["value"](xy_b)).abs().max().item()) < 1e-9

    _, parts, _ = PhysicsObjective(m, n_interior=32, n_face=16, n_boundary=16, seed=7)()
    assert float(parts["interface_temperature"].item()) < 1e-6
    assert float(parts["neumann"].item()) > 0.0

    # Sin regresión en casos de dueño único ni en M1_EXACT_BC / DCSNN_EXACT_BC
    for unique_case in ("mms_robin", "annulus", "coaxial_robin"):
        up = catalog.load(unique_case)
        um = ModelRegistry.build(up, "M0_EXACT_BC", width=8, depth=2)
        assert um.exact_boundary is True
    for non_global_arch in ("M1_EXACT_BC", "DCSNN_EXACT_BC"):
        ngm = ModelRegistry.build(prob, non_global_arch, width=8, depth=2)
        assert ngm.exact_boundary is True


@pytest.mark.parametrize("arch", ["M0", "M1", "M2", "CUSPR", "M1_EXACT", "CUSP_EXACT", "FBPINN"])
def test_physics_objective_zero_interior_count_is_finite_or_rejected(catalog: CaseCatalog, arch: str) -> None:
    prob = catalog.load("cable_disk")
    model = ModelRegistry.build(prob, arch, width=8, depth=2)
    for counts in ({"n_interior": 0, "n_layer": 4}, {"n_interior": 4, "n_layer": 0}):
        obj = PhysicsObjective(model, **counts, n_face=4, n_boundary=4, seed=7)
        total, parts, reg_pde = obj()
        assert torch.isfinite(total)
        assert all(torch.isfinite(v) for v in parts.values())
        assert all(torch.isfinite(v) for v in reg_pde.values())


def test_error_metrics_handles_absent_conductor_labels() -> None:
    xy = np.array([[0.0, 0.0], [1.0, 1.0]])
    T = np.array([21.0, 22.0])
    ref = np.array([20.0, 21.0])
    labels = np.array([0, 0])
    weights = np.array([0.5, 0.5])
    rep = ErrorMetrics.compute(T, ref, xy, labels, weights, ["soil", "cond"], 20.0, [1], temperature_scale=10.0)
    assert math.isfinite(rep["rmse_K"])


@pytest.mark.parametrize("attention_kind", ["rba", "sa"])
@pytest.mark.parametrize("arch", ["M0", "M1", "M2"])
def test_attention_zero_point_regions_update_and_summary(
    catalog: CaseCatalog,
    attention_kind: str,
    arch: str,
) -> None:
    prob = catalog.load("cable_disk")
    for counts in (
        {"n_interior": 0, "n_layer": 4},
        {"n_interior": 4, "n_layer": 0},
        {"n_interior": 0, "n_layer": 0},
    ):
        model = ModelRegistry.build(prob, arch, width=8, depth=2)
        obj = PhysicsObjective(model, **counts, n_face=4, n_boundary=4, seed=7, attention=attention_kind)
        assert obj.attention is not None

        total, parts, reg_pde = obj()
        assert torch.isfinite(total)
        assert all(torch.isfinite(v) for v in parts.values())
        assert all(torch.isfinite(v) for v in reg_pde.values())

        obj.update_attention()
        summary = obj.attention.summary()
        assert set(summary) == {r.name for r in prob.regions}
        for region in prob.regions:
            w = obj.attention.weight(region.name)
            assert torch.isfinite(w).all()
            stats = summary[region.name]
            assert all(math.isfinite(stats[k]) for k in ("min", "max", "mean"))
            if obj.counts[region.id] == 0:
                assert stats == {"min": 1.0, "max": 1.0, "mean": 1.0}

        model.zero_grad(set_to_none=True)
        total_next, _, _ = obj()
        assert torch.isfinite(total_next)
        total_next.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("attention_kind", ["rba", "sa"])
@pytest.mark.parametrize(
    "points",
    [
        {"n_interior": 0, "n_layer": 8, "n_face": 4, "n_boundary": 4},
        {"n_interior": 8, "n_layer": 0, "n_face": 4, "n_boundary": 4},
    ],
)
def test_trainer_with_attention_and_zero_point_regions_completes(
    catalog: CaseCatalog,
    tmp_path: Path,
    attention_kind: str,
    points: dict[str, int],
) -> None:
    prob = catalog.load("cable_disk")
    cfg = TrainConfig(
        adam_steps=2,
        lbfgs_steps=0,
        width=8,
        depth=2,
        points=points,
        attention=attention_kind,
        device="cpu",
        full_audit=False,
        log_every=1,
        validation_every=10**9,
    )
    out_dir = tmp_path / f"{attention_kind}_{points['n_interior']}_{points['n_layer']}"
    art = PINNTrainer(cfg).train(prob, "M1", out_dir, overwrite=True)
    assert art.result["status"] == "completed"
    assert math.isfinite(float(art.result["best_loss"]))
    att_summary = art.result["attention_weights"]
    assert set(att_summary) == {r.name for r in prob.regions}
    for stats in att_summary.values():
        assert all(math.isfinite(stats[k]) for k in ("min", "max", "mean"))


def test_trainer_records_failure_cleanly_even_if_attention_summary_raises(
    catalog: CaseCatalog,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prob = catalog.load("cable_disk")

    def boom_fit(*args, **kwargs):
        raise RuntimeError("fallo simulado en _fit_loop")

    def boom_summary(self):
        raise RuntimeError("fallo simulado en attention.summary()")

    monkeypatch.setattr(PINNTrainer, "_fit_loop", boom_fit)
    monkeypatch.setattr(ResidualBasedAttention, "summary", boom_summary)

    cfg = TrainConfig(
        adam_steps=2,
        lbfgs_steps=0,
        width=8,
        depth=2,
        points={"n_interior": 4, "n_layer": 4, "n_face": 4, "n_boundary": 4},
        attention="rba",
        device="cpu",
        full_audit=False,
    )
    art = PINNTrainer(cfg).train(prob, "M1", tmp_path / "failed_att", overwrite=True)
    assert art.result["status"] == "failed"
    assert art.result["error"]["type"] == "RuntimeError"
    assert "attention_weights_error" in art.result
