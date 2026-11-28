"""Pruebas E2E y de regresión para la campaña PINN_V4 (F1–F7, Niveles 1–4).

Cubre de forma determinista y en caja opaca las interfaces públicas de ``pinn_thermal``:
- F1: Auditoría de flujo en interfaz sin artefacto ``phi=0`` en ``evaluation.py``.
- F2: Corrección integral de ``annulus`` (``rows=1``, muestreo denso, compuerta ``ro/ri > 4.0`` y entrenamiento).
- F3: Cuadratura de punto medio en ``_scale_grid()`` sobre ``mms_sine`` (balance exacto ``< 0.1%``).
- F4: Consistencia física de ``scales()``, ``interface_flux_scale()`` y ``_temperature_scale()``.
- F5: Continuidad exacta $C^0$ en ``CUSPR`` y no colapso de ``M1_EXACT`` en ``cable_disk``.
- F6: Deduplicación/vectorización de ``level_sets()`` en ``kim_layered`` y equivalencia de batching en ``PhysicsObjective``.
- F7: Trazabilidad académica R4 en registro, código, documentación y archivos ``.bib``.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

import pinn_thermal.models  # noqa: F401
from pinn_thermal.core.base_model import BasePINNModel, ModelRegistry
from pinn_thermal.core.evaluation import PhysicsAuditor, evaluate_model
from pinn_thermal.core.fields import FieldSpec
from pinn_thermal.core.objective import LOSS_TERMS, PhysicsObjective, flux_fields
from pinn_thermal.core.physics import heat_residual, mixed_residual
from pinn_thermal.core.problem import CaseCatalog, RegionSpec, ThermalProblem2D
from pinn_thermal.core.trainer import PINNTrainer, TrainConfig

ROOT_DIR = Path(__file__).resolve().parents[1]


class _ExactReferenceModel(BasePINNModel):
    """Envoltorio analítico de ``reference.exact`` compatible con ``PhysicsAuditor`` y ``evaluate_model``."""

    def __init__(self, problem: ThermalProblem2D) -> None:
        super().__init__(
            problem,
            architecture="EXACT_REF",
            width=1,
            depth=1,
            activation="tanh",
            partition="region",
            formulation="strong",
        )
        self._dummy = nn.Parameter(torch.zeros(()))
        exact_spec = problem.doc.get("reference", {}).get("exact")
        if not exact_spec:
            raise ValueError(f"El caso {problem.id!r} no declara reference.exact.")
        self._field_spec = FieldSpec.from_dict(exact_spec, where=f"{problem.id}.reference.exact")

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        del region
        values = self._field_spec.evaluate_torch(xy[:, 0:1], xy[:, 1:2], torch)
        return values.to(dtype=xy.dtype, device=xy.device).reshape(len(xy), 1), None


def _compute_unbatched_objective_reference(
    obj: PhysicsObjective,
    model: BasePINNModel,
    problem: ThermalProblem2D,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Referencia matemática independiente de ``PhysicsObjective.__call__`` sin batching global."""
    ref = next(model.parameters())
    zero = ref.new_zeros(())
    parts: dict[str, torch.Tensor] = {name: zero for name in LOSS_TERMS}
    region_pde: dict[str, torch.Tensor] = {}
    balance: dict[int, torch.Tensor | float] = {r.id: -problem.region_power[r.id] for r in problem.regions}
    constitutive = zero

    for region in problem.regions:
        xy = obj.interior[region.id].detach().clone().requires_grad_(True)
        src = obj.sources[region.id].detach().clone()
        T, predicted = model.field(region, xy)
        k = problem.conductivity(region, xy)
        scales = problem.scales(region)
        if model.mixed:
            assert predicted is not None
            residual, law = mixed_residual(T, predicted, xy, k, src)
            constitutive = constitutive + torch.mean((law / scales["flux"]) ** 2)
        else:
            residual = heat_residual(T, xy, k, src)
        r2 = (residual / scales["divergence"]) ** 2
        region_pde[region.name] = torch.mean(r2)
        parts["pde"] = parts["pde"] + region_pde[region.name]

    skip_pieces = obj.exact_constraints and not obj.exact_energy
    for face, xy_b, normal_b, xy_right_b in obj.faces:
        xy = xy_b.detach().clone().requires_grad_(True)
        xy_right = xy_right_b.detach().clone().requires_grad_(True)
        normal = normal_b.detach().clone()
        left, right = problem.regions[face.left], problem.regions[face.right]
        tl, ql, dl, _ = flux_fields(model, left, xy)
        tr, qr, dr, _ = flux_fields(model, right, xy_right)
        if model.mixed:
            constitutive = constitutive + torch.mean(((ql - dl) / problem.scales(left)["flux"]) ** 2)
            constitutive = constitutive + torch.mean(((qr - dr) / problem.scales(right)["flux"]) ** 2)
        qln = (ql * normal).sum(1, keepdim=True)
        qrn = (qr * normal).sum(1, keepdim=True)
        f_scale = problem.interface_flux_scale(face)
        parts["interface_temperature"] = parts["interface_temperature"] + torch.mean(((tl - tr) / problem.T_scale) ** 2)
        parts["interface_flux"] = parts["interface_flux"] + torch.mean(((qln - qrn) / f_scale) ** 2)
        balance[left.id] = balance[left.id] + face.weight * qln.sum()
        balance[right.id] = balance[right.id] - face.weight * qrn.sum()

    for piece, xy_b, normal_b in (() if skip_pieces else obj.pieces):
        xy = xy_b.detach().clone().requires_grad_(True)
        normal = normal_b.detach().clone()
        region = problem.regions[piece.region]
        t_pred, q_pred, derived, _ = flux_fields(model, region, xy)
        scale = problem.scales(region)["flux"]
        if model.mixed:
            constitutive = constitutive + torch.mean(((q_pred - derived) / scale) ** 2)
        qn = (q_pred * normal).sum(1, keepdim=True)
        bc = piece.bc
        if getattr(model, "exact_boundary", False):
            pass
        elif bc["type"] == "dirichlet":
            parts["dirichlet"] = parts["dirichlet"] + torch.mean(((t_pred - bc["value"](xy)) / problem.T_scale) ** 2)
        elif bc["type"] == "neumann":
            parts["neumann"] = parts["neumann"] + torch.mean(((qn - bc["value"](xy)) / scale) ** 2)
        else:
            parts["robin"] = parts["robin"] + torch.mean(((qn - bc["h"] * (t_pred - bc["T_inf"](xy))) / scale) ** 2)
        balance[region.id] = balance[region.id] + piece.weight * qn.sum()

    parts["constitutive"] = constitutive
    if obj.exact_constraints and not obj.exact_energy:
        parts["energy"] = zero
        total = sum(
            obj.weights[name] * parts[name]
            for name in ("pde", "constitutive", "interface_temperature", "interface_flux")
        )
    else:
        parts["energy"] = sum((value / problem.power_scale) ** 2 for value in balance.values())
        if obj.exact_constraints:
            total = sum(
                obj.weights[name] * parts[name]
                for name in ("pde", "energy", "constitutive", "interface_temperature", "interface_flux")
            )
        else:
            total = sum(obj.weights[name] * value for name, value in parts.items())
    return total, parts, region_pde


def _parse_bibtex_entries(path: Path) -> list[tuple[str, str, str]]:
    """Extrae entradas ``@tipo{clave, ...}`` validando balance de llaves."""
    text = path.read_text(encoding="utf-8")
    entries: list[tuple[str, str, str]] = []
    idx = 0
    n = len(text)
    while idx < n:
        at = text.find("@", idx)
        if at == -1:
            break
        brace = text.find("{", at)
        if brace == -1:
            raise AssertionError(f"Entrada BibTeX sin '{{' de apertura en {path} cerca de offset {at}.")
        entry_type = text[at + 1 : brace].strip().lower()
        if not entry_type or not entry_type.isalpha():
            idx = at + 1
            continue
        depth = 0
        end = -1
        for pos in range(brace, n):
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = pos
                    break
        if end == -1:
            raise AssertionError(f"Llaves desbalanceadas en {path} iniciando en @{entry_type}{{.")
        body = text[brace + 1 : end]
        if entry_type not in ("comment", "preamble", "string"):
            comma = body.find(",")
            if comma == -1:
                raise AssertionError(f"Entrada @{entry_type} sin clave/coma en {path}.")
            key = body[:comma].strip()
            if not key:
                raise AssertionError(f"Clave BibTeX vacía en @{entry_type} de {path}.")
            entries.append((entry_type, key, body))
        idx = end + 1
    return entries


# ======================================================================
# F1 — Corrección de auditoría phi=0 en evaluation.py
# ======================================================================


def test_f1_mms_interface_exact_and_cusp_one_sided_audit(catalog: CaseCatalog) -> None:
    prob = catalog.load("mms_interface")

    exact_model = _ExactReferenceModel(prob).double()
    rep_exact = PhysicsAuditor.audit(exact_model, n_interior=256, n_layer=128, n_face=64, n_boundary=64)
    assert len(rep_exact["interfaces"]) == 1
    iface_exact = rep_exact["interfaces"][0]
    assert iface_exact["T_jump_max_K"] < 1e-10
    assert iface_exact["derived_flux_jump_rms_pct"] < 0.5

    for arch in ("CUSP", "CUSPR", "CUSP_EXACT"):
        torch.manual_seed(0)
        model = ModelRegistry.build(prob, arch, width=16, depth=2)
        rep = PhysicsAuditor.audit(model, n_interior=64, n_layer=32, n_face=64, n_boundary=32)
        assert len(rep["interfaces"]) == 1
        iface = rep["interfaces"][0]
        for key in (
            "T_jump_rms_K",
            "T_jump_max_K",
            "flux_jump_rms_pct",
            "flux_jump_max_pct",
            "derived_flux_jump_rms_pct",
            "flux_scale_W_m2",
        ):
            assert math.isfinite(float(iface[key])), f"{arch} devolvió {key} no finito"
        if arch in ("CUSP", "CUSP_EXACT"):
            assert iface["T_jump_max_K"] < 1e-5
            assert iface["derived_flux_jump_rms_pct"] > 1.0


@pytest.mark.parametrize("arch", ["CUSP", "CUSPR", "CUSP_EXACT"])
def test_f1_cable_disk_cusp_one_sided_flux_audit(catalog: CaseCatalog, arch: str) -> None:
    prob = catalog.load("cable_disk")
    torch.manual_seed(0)
    model = ModelRegistry.build(prob, arch, width=16, depth=2)
    rep = PhysicsAuditor.audit(model, n_interior=64, n_layer=32, n_face=64, n_boundary=32)
    assert len(rep["interfaces"]) == 1
    iface = rep["interfaces"][0]
    for key in (
        "T_jump_rms_K",
        "T_jump_max_K",
        "flux_jump_rms_pct",
        "flux_jump_max_pct",
        "derived_flux_jump_rms_pct",
        "flux_scale_W_m2",
    ):
        assert math.isfinite(float(iface[key]))

    face = prob.faces(64)[0]
    assert face.xy_right is not None
    left, right = prob.regions[face.left], prob.regions[face.right]
    normal = torch.tensor(face.normal, dtype=torch.float32)

    xy_l = torch.tensor(face.xy, dtype=torch.float32, requires_grad=True)
    xy_r = torch.tensor(face.xy_right, dtype=torch.float32, requires_grad=True)
    _, _, dl_one, _ = flux_fields(model, left, xy_l)
    _, _, dr_one, _ = flux_fields(model, right, xy_r)
    onesided_rms = float(torch.sqrt(torch.mean((((dl_one - dr_one) * normal).sum(1, keepdim=True)) ** 2)).item())

    curve = 0.5 * (face.xy + face.xy_right)
    xy_c = torch.tensor(curve, dtype=torch.float32, requires_grad=True)
    _, _, dl_phi0, _ = flux_fields(model, left, xy_c)
    _, _, dr_phi0, _ = flux_fields(model, right, xy_c)
    phi0_rms = float(torch.sqrt(torch.mean((((dl_phi0 - dr_phi0) * normal).sum(1, keepdim=True)) ** 2)).item())

    audit_rms = float(iface["derived_flux_jump_rms_pct"]) * float(iface["flux_scale_W_m2"]) / 100.0
    assert audit_rms == pytest.approx(onesided_rms, rel=1e-3, abs=1e-2)
    assert abs(audit_rms - phi0_rms) > 1e-3 * max(onesided_rms, 1.0)

    if arch in ("CUSP", "CUSP_EXACT"):
        assert iface["T_jump_max_K"] < 1e-5


# ======================================================================
# F2 — Corrección integral de annulus (ri=0.06, ro=20.0) y no degradación
# ======================================================================


def test_f2_annulus_exact_solution_and_rows1(catalog: CaseCatalog) -> None:
    prob = catalog.load("annulus")
    segs = prob.sample_boundary_regions(128)
    assert len(segs) == 2
    for seg in segs:
        assert len(seg["xy"]) == 128

    pieces = prob.pieces(128)
    assert len(pieces) == 2
    for piece in pieces:
        assert len(piece.xy) == 128

    rep = PhysicsAuditor.audit(_ExactReferenceModel(prob).double(), n_interior=1024, n_boundary=256)
    assert rep["balance"]["global_derived_pct"] < 1.0
    assert rep["pde_rms"]["annulus"] < 1e-10
    inner_bcs = [b for b in rep["boundary"] if b["side"] == "inner" and b["type"] == "neumann"]
    assert len(inner_bcs) == 1
    assert inner_bcs[0]["rms"] < 1e-4


def test_f2_annulus_sampling_density_and_ro_ri_gating(catalog: CaseCatalog) -> None:
    annulus = catalog.load("annulus")
    reg = annulus.regions[0]
    ri = float(reg.shape.inner_radius_m)  # type: ignore[attr-defined]
    ro = float(reg.shape.outer_radius_m)  # type: ignore[attr-defined]
    assert ro / ri > 4.0

    pts_mixed = annulus.sample_interior(reg, 1024, seed=101, policy="mixed")
    assert np.count_nonzero(np.hypot(pts_mixed[:, 0], pts_mixed[:, 1]) < 0.5) >= 100

    pts_pool = annulus.focused_interior_pool(reg, 1024, seed=101, policy="mixed")
    assert np.count_nonzero(np.hypot(pts_pool[:, 0], pts_pool[:, 1]) < 0.5) >= 100

    ev_xy, _, _ = annulus.evaluation(per_region=2000)
    r_ev = np.hypot(ev_xy[:, 0], ev_xy[:, 1])
    assert float(np.mean(r_ev < 0.5)) < 0.01
    assert float(np.mean(r_ev ** 2)) == pytest.approx(0.5 * (ri ** 2 + ro ** 2), rel=0.10)

    r_geo = math.sqrt(ri * ro)
    xy_geo = torch.tensor([[r_geo, 0.0], [0.0, r_geo]], dtype=torch.float64)
    local_ann = annulus._local_tensor_coordinates(reg, xy_geo)
    assert float(local_ann[:, 0].abs().max().item()) < 1e-5

    for case_id in ("xlpe_discrete_layers", "kim_layered"):
        cable_prob = catalog.load(case_id)
        ann_layers = [r for r in cable_prob.regions if r.shape.shape_type == "annulus"]
        assert len(ann_layers) > 0
        for layer in ann_layers:
            l_ri = float(layer.shape.inner_radius_m)  # type: ignore[attr-defined]
            l_ro = float(layer.shape.outer_radius_m)  # type: ignore[attr-defined]
            assert l_ro / l_ri <= 3.0
            cx, cy = layer.shape.center  # type: ignore[attr-defined]
            r_mid = 0.5 * (l_ri + l_ro)
            xy_mid = torch.tensor([[cx + r_mid, cy], [cx, cy + r_mid]], dtype=torch.float64)
            local_layer = cable_prob._local_tensor_coordinates(layer, xy_mid)
            assert float(local_layer[:, 0].abs().max().item()) < 1e-5


@pytest.mark.parametrize("arch", ["M1", "M0R", "FBPINN"])
def test_f2_annulus_trained_accuracy_and_log_probe(
    tmp_path: Path,
    catalog: CaseCatalog,
    arch: str,
) -> None:
    prob = catalog.load("annulus")
    cfg = TrainConfig(
        adam_steps=150,
        lbfgs_steps=15,
        lbfgs_iterations=15,
        width=24,
        depth=3,
        points={"n_interior": 256, "n_layer": 128, "n_face": 64, "n_boundary": 64},
        init_seed=11,
        sampling_seed=101,
        device="cpu",
        dtype="float32",
        log_every=75,
        validation_every=10**9,
    )
    art = PINNTrainer(cfg).train(prob, arch, tmp_path / f"annulus_{arch}", overwrite=True)
    assert art.result["status"] == "completed"
    ev = art.result["evaluation"]
    assert ev["nrmse_pct"] < 5.0
    assert ev["error_Tmax_abs_K"] < 5.0
    assert ev["balance"]["global_derived_pct"] < 5.0

    r_probe = np.geomspace(0.06, 20.0, 256)
    xy_probe = np.c_[r_probe, np.zeros_like(r_probe)]
    t_pred = art.predict(xy_probe)["T"]
    t_ref = prob.reference(xy_probe)
    assert t_ref is not None
    log_probe_nrmse_pct = 100.0 * float(np.sqrt(np.mean((t_pred - t_ref) ** 2))) / 29.585722
    assert log_probe_nrmse_pct < 8.0
    assert float(t_pred[0]) > 40.0


# ======================================================================
# F3 — Cuadratura de punto medio en _scale_grid() sobre mms_sine
# ======================================================================


def test_f3_mms_sine_midpoint_quadrature_and_balance(catalog: CaseCatalog) -> None:
    prob = catalog.load("mms_sine")
    assert abs(prob.region_power[0] - 240.0) < 0.05

    rep = PhysicsAuditor.audit(_ExactReferenceModel(prob).double(), n_interior=1024, n_boundary=256)
    assert rep["balance"]["global_derived_pct"] < 0.1


# ======================================================================
# F4 — Consistencia física de scales(), interface_flux_scale() y _temperature_scale()
# ======================================================================


def test_f4_kim_multicable_scales_and_interface_flux_scales(catalog: CaseCatalog) -> None:
    for case_id in ("kim_layered", "kim_pac", "kim_sand"):
        prob = catalog.load(case_id)
        assert len(prob.cable_layout) == 6
        for group in prob.cable_layout:
            group_power = sum(prob.region_power[layer.region_id] for layer in group.layers)
            assert group_power == pytest.approx(15.8954076, rel=0.02)

    kim = catalog.load("kim_layered")
    passive_layers = [r for r in kim.regions if r.kind != "soil" and kim.source_abs[r.id] == 0.0]
    assert len(passive_layers) > 0
    for layer in passive_layers:
        sc = kim.scales(layer)
        assert sc["local_temperature"] < 5.0
        assert sc["flux"] < 300.0

    passive_faces = [
        face
        for face in kim.faces(32)
        if face.left != 0
        and face.right != 0
        and kim.source_abs[face.left] == 0.0
        and kim.source_abs[face.right] == 0.0
    ]
    assert len(passive_faces) > 0
    for face in passive_faces:
        expected_flux = 15.8954076 / (face.weight * len(face.xy))
        f_scale = kim.interface_flux_scale(face)
        assert 0.5 * expected_flux <= f_scale <= 2.0 * expected_flux
        assert f_scale < 500.0


def test_f4_tabla_heterogenea_demo_temperature_scale(catalog: CaseCatalog) -> None:
    prob = catalog.load("tabla_heterogenea_demo")
    assert prob.T_scale > 15.0
    aislamiento = prob.region_by_name["aislamiento_xlpe"]
    assert prob.scales(aislamiento)["local_temperature"] < 30.0


# ======================================================================
# F5 — Continuidad C0 exacta en CUSPR y no colapso de M1_EXACT en cable_disk
# ======================================================================


@pytest.mark.parametrize(
    "arch",
    ["CUSP", "CUSPR", "CUSP_EXACT", "M1_EXACT", "M1", "M0R", "FBPINN", "DCSNN"],
)
def test_f5_model_public_field_and_predict_contracts(catalog: CaseCatalog, arch: str) -> None:
    prob = catalog.load("cable_disk")
    torch.manual_seed(7)
    model = ModelRegistry.build(prob, arch, width=16, depth=2)

    for reg in prob.regions:
        pts_np = prob.sample_interior(reg, 16, seed=7 + reg.id)
        xy_t = torch.tensor(pts_np, dtype=torch.float32)
        t_out, q_out = model.field(reg, xy_t)
        assert t_out.shape == (16, 1)
        assert q_out is None
        assert torch.isfinite(t_out).all()

        pred = model.predict(pts_np, with_flux=True)
        assert pred["T"].shape == (16,)
        assert pred["region_ids"].shape == (16,)
        assert pred["q"].shape == (16, 2)
        assert np.all(np.isfinite(pred["T"]))
        assert np.all(np.isfinite(pred["q"]))


def test_f5_cuspr_exact_c0_continuity_init_and_trained_cable_disk(
    tmp_path: Path,
    catalog: CaseCatalog,
) -> None:
    prob = catalog.load("cable_disk")
    torch.manual_seed(11)
    model = ModelRegistry.build(prob, "CUSPR", width=24, depth=3)
    face = prob.faces(64)[0]
    assert face.xy_right is not None
    curve = 0.5 * (face.xy + face.xy_right)
    xy_c = torch.tensor(curve, dtype=torch.float32)
    tl, _ = model.field(prob.regions[face.left], xy_c)
    tr, _ = model.field(prob.regions[face.right], xy_c)
    assert float((tl - tr).abs().max().item()) < 1e-4

    cfg = TrainConfig(
        adam_steps=100,
        lbfgs_steps=10,
        lbfgs_iterations=15,
        width=24,
        depth=3,
        points={"n_interior": 256, "n_layer": 128, "n_face": 64, "n_boundary": 64},
        init_seed=11,
        sampling_seed=101,
        device="cpu",
        dtype="float32",
        log_every=50,
        validation_every=10**9,
    )
    art = PINNTrainer(cfg).train(prob, "CUSPR", tmp_path / "cable_disk_cuspr", overwrite=True)
    assert art.result["status"] == "completed"
    ev = art.result["evaluation"]
    assert ev["interfaces"][0]["T_jump_max_K"] < 1e-4
    assert ev["Tmax_pred_C"] > 40.0


def test_f5_m1_exact_non_collapse_cable_disk(tmp_path: Path, catalog: CaseCatalog) -> None:
    prob = catalog.load("cable_disk")
    cfg = TrainConfig(
        adam_steps=100,
        lbfgs_steps=10,
        lbfgs_iterations=15,
        width=24,
        depth=3,
        points={"n_interior": 256, "n_layer": 128, "n_face": 64, "n_boundary": 64},
        init_seed=11,
        sampling_seed=101,
        device="cpu",
        dtype="float32",
        log_every=50,
        validation_every=10**9,
    )
    art = PINNTrainer(cfg).train(prob, "M1_EXACT", tmp_path / "cable_disk_m1_exact", overwrite=True)
    assert art.result["status"] == "completed"
    ev = art.result["evaluation"]
    assert ev["Tmax_pred_C"] - prob.T_ref > 30.0
    assert ev["balance"]["global_derived_pct"] < 35.0
    assert ev["interfaces"][0]["T_jump_max_K"] < 1e-4

    fem_path = ROOT_DIR / "notebooks_campaign" / "campaign_workspace" / "fem_references" / "cable_disk" / "eval_ref_T.npz"
    if fem_path.is_file():
        assert art.model is not None
        fem_ref = np.load(fem_path)["T"]
        rep_fem, _ = evaluate_model(art.model, reference=fem_ref, reference_label="fem_p2", include_audit=False)
        assert rep_fem["nrmse_pct"] < 15.0


# ======================================================================
# F6 — Deduplicación/vectorización de level_sets y equivalencia de batching
# ======================================================================


def test_f6_level_sets_deduplication_and_autograd(catalog: CaseCatalog) -> None:
    kim = catalog.load("kim_layered")
    xlpe = catalog.load("xlpe_discrete_layers")

    kim_specs = kim._level_set_specs()
    assert len(kim_specs) == 54
    assert len(xlpe._level_set_specs()) == 5

    centers = [list(g.center) for g in kim.cable_layout]
    extra_pts = [[-0.4, -1.55], [0.0, -1.1], [0.5, -1.0], [-1.0, -2.5]]
    xy = torch.tensor(centers + extra_pts, dtype=torch.float64, requires_grad=True)

    ls = kim.level_sets(xy)
    assert ls.shape == (len(centers) + len(extra_pts), 54)

    ref_cols: list[torch.Tensor] = []
    for spec in kim_specs:
        kind = spec[0]
        if kind == "circle":
            c = xy.new_tensor(spec[1])
            r_val = float(spec[2])
            eps_r = max(0.1 * r_val, 1e-6)
            r_reg = torch.sqrt(((xy[:, :2] - c) ** 2).sum(dim=1, keepdim=True) + eps_r * eps_r)
            ref_cols.append(r_reg - math.hypot(r_val, eps_r))
        elif kind == "x_left":
            ref_cols.append(xy[:, 0:1] - spec[1])
        elif kind == "x_right":
            ref_cols.append(spec[1] - xy[:, 0:1])
        elif kind == "y_bottom":
            ref_cols.append(xy[:, 1:2] - spec[1])
        elif kind == "plane":
            ref_cols.append(xy[:, spec[1] : spec[1] + 1] - spec[2])
        else:
            ref_cols.append(spec[1] - xy[:, 1:2])
    ref_ls = torch.cat(ref_cols, dim=1)
    assert torch.allclose(ls, ref_ls, rtol=1e-12, atol=1e-12)

    grad1 = torch.autograd.grad(ls.sum(), xy, create_graph=True)[0]
    assert torch.isfinite(grad1).all()
    grad2_x = torch.autograd.grad(grad1[:, 0].sum(), xy, retain_graph=True)[0]
    grad2_y = torch.autograd.grad(grad1[:, 1].sum(), xy)[0]
    assert torch.isfinite(grad2_x).all()
    assert torch.isfinite(grad2_y).all()


@pytest.mark.parametrize(
    ("case_id", "arch", "dtype", "rtol", "atol"),
    [
        ("xlpe_discrete_layers", "M0", torch.float32, 1e-4, 1e-3),
        ("xlpe_discrete_layers", "M0R", torch.float32, 1e-4, 1e-3),
        ("xlpe_discrete_layers", "DCSNN", torch.float32, 1e-4, 1e-3),
        ("xlpe_discrete_layers", "CUSP", torch.float32, 1e-4, 1e-3),
        ("xlpe_discrete_layers", "CUSPR", torch.float32, 1e-4, 1e-3),
        ("xlpe_discrete_layers", "M0R", torch.float64, 1e-9, 1e-9),
        ("xlpe_discrete_layers", "DCSNN", torch.float64, 1e-9, 1e-9),
        ("xlpe_discrete_layers", "CUSPR", torch.float64, 1e-9, 1e-9),
        ("kim_layered", "M0R", torch.float32, 1e-4, 1e-3),
        ("kim_layered", "DCSNN", torch.float32, 1e-4, 1e-3),
    ],
)
def test_f6_physics_objective_batched_vs_unbatched_equivalence(
    catalog: CaseCatalog,
    case_id: str,
    arch: str,
    dtype: torch.dtype,
    rtol: float,
    atol: float,
) -> None:
    prob = catalog.load(case_id)
    torch.manual_seed(7)
    model = ModelRegistry.build(prob, arch, width=16, depth=2).to(dtype=dtype)
    obj = PhysicsObjective(
        model,
        n_interior=48,
        n_layer=24,
        n_face=16,
        n_boundary=16,
        seed=11,
        weights={"energy": 100.0},
    )

    model.zero_grad(set_to_none=True)
    total_b, parts_b, reg_b = obj()
    total_b.backward()
    grads_b = {
        name: (None if p.grad is None else p.grad.detach().clone())
        for name, p in model.named_parameters()
    }

    model.zero_grad(set_to_none=True)
    total_u, parts_u, reg_u = _compute_unbatched_objective_reference(obj, model, prob)
    total_u.backward()
    grads_u = {
        name: (None if p.grad is None else p.grad.detach().clone())
        for name, p in model.named_parameters()
    }

    assert torch.allclose(total_b.detach(), total_u.detach(), rtol=rtol, atol=atol)
    assert set(parts_b) == set(parts_u)
    for term in LOSS_TERMS:
        assert torch.allclose(parts_b[term].detach(), parts_u[term].detach(), rtol=rtol, atol=atol), (
            f"Discrepancia en parts[{term!r}] para {case_id}/{arch}: "
            f"batched={parts_b[term].item()} vs unbatched={parts_u[term].item()}"
        )
    assert set(reg_b) == set(reg_u)
    for rname in reg_b:
        assert torch.allclose(reg_b[rname].detach(), reg_u[rname].detach(), rtol=rtol, atol=atol), (
            f"Discrepancia en region_pde[{rname!r}] para {case_id}/{arch}"
        )

    for name in grads_b:
        gb, gu = grads_b[name], grads_u[name]
        if gb is None or gu is None:
            assert gb is gu, f"Gradiente None inconsistente en {name}"
        else:
            assert torch.allclose(gb, gu, rtol=rtol, atol=atol), (
                f"Discrepancia en gradiente {name} para {case_id}/{arch}"
            )


# ======================================================================
# F7 — Trazabilidad académica R4 y bibliografía
# ======================================================================


def test_f7_registry_metadata_and_rbf_init_citations() -> None:
    models = ModelRegistry.list_models()
    assert len(models) == 18
    for name in models:
        meta = ModelRegistry.get_metadata(name)
        assert meta.authors and meta.authors.strip(), f"{name}: authors vacío"
        assert isinstance(meta.year, int) and meta.year >= 2000, f"{name}: year inválido"
        assert meta.summary and meta.summary.strip(), f"{name}: summary vacío"
        assert meta.modifications and meta.modifications.strip(), f"{name}: modifications vacío"
        assert meta.doi and meta.doi.strip(), f"{name}: doi vacío"
        assert ("10." in meta.doi) or ("arxiv" in meta.doi.lower()), f"{name}: doi sin formato DOI/arXiv"

    rbf_text = (ROOT_DIR / "src" / "pinn_thermal" / "models" / "rbf_init.py").read_text(encoding="utf-8")
    assert "10." in rbf_text
    assert ("Flyer" in rbf_text) or ("Fornberg" in rbf_text)


def test_f7_docs_and_bibtex_completeness() -> None:
    teoria_text = (ROOT_DIR / "docs" / "teoria_modelos_pinn.md").read_text(encoding="utf-8")
    detalle_text = (ROOT_DIR / "docs" / "detalle_tecnico_implementaciones_pinn.md").read_text(encoding="utf-8")
    combined_docs = f"{teoria_text}\n{detalle_text}"

    core_model_ids = [
        ("Raissi 2019", ("10.1016/j.jcp.2018.10.045",)),
        ("cPINN 2020", ("10.1016/j.cma.2020.113028",)),
        ("XPINN 2020", ("10.4208/cicp.OA-2020-0164",)),
        ("FO-PINN 2022", ("2211.09321",)),
        ("CUSP 2023", ("10.1016/j.jcp.2023.112359",)),
        ("DCSNN 2022", ("10.1016/j.jcp.2022.111576",)),
        ("FBPINN 2023", ("10.1007/s10444-023-10065-9",)),
        ("McFall & Mahan 2009", ("10.1109/TNN.2009.2020735",)),
        ("PFNN 2021", ("10.1016/j.jcp.2020.110085",)),
        ("Sukumar & Srivastava 2022", ("10.1016/j.cma.2021.114333",)),
        ("DeepXDE 2021", ("10.1137/19M1274067",)),
    ]
    attention_ids = [
        ("RBA 2024", ("10.1016/j.cma.2024.116805",)),
        ("SA-PINN 2023", ("2009.04544", "10.1016/j.jcp.2022.111722")),
    ]

    for label, candidates in core_model_ids + attention_ids:
        assert any(cid in teoria_text for cid in candidates), f"Falta {label} en docs/teoria_modelos_pinn.md"
        assert any(cid in combined_docs for cid in candidates), f"Falta {label} en docs/*.md"
    for label, candidates in core_model_ids:
        assert any(cid in detalle_text for cid in candidates), f"Falta {label} en docs/detalle_tecnico_implementaciones_pinn.md"
    assert ("Flyer" in combined_docs) or ("Fornberg" in combined_docs)

    foundational_bib_ids = core_model_ids + attention_ids + [
        ("RBF-FD Flyer/Fornberg", ("10.1016/j.jcp.2016.05.026", "10.1016/j.camwa.", "10.1137/140998693")),
    ]

    for bib_rel in (
        Path("documento_tesis_borrador") / "referencias.bib",
        Path("plan_tesis_final") / "referencias_plan_tesis.bib",
    ):
        bib_path = ROOT_DIR / bib_rel
        entries = _parse_bibtex_entries(bib_path)
        assert len(entries) >= 12
        keys_lower = [k.lower() for _, k, _ in entries]
        assert len(keys_lower) == len(set(keys_lower)), f"Claves BibTeX duplicadas en {bib_rel}"

        bib_norm = re.sub(r"\s+", "", bib_path.read_text(encoding="utf-8")).lower()
        matched = sum(
            1
            for _, candidates in foundational_bib_ids
            if any(cid.lower() in bib_norm for cid in candidates)
        )
        assert matched >= 12, f"{bib_rel} solo contiene {matched} de {len(foundational_bib_ids)} referencias PINN/RBF-FD"
