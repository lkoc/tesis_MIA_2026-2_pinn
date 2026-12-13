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
    weighted_pde = zero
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
        wq = obj._int_quad_weights_dict.get(region.id)
        if wq is not None:
            r2 = r2 * wq
        region_pde[region.name] = torch.mean(r2)
        parts["pde"] = parts["pde"] + region_pde[region.name]
        if obj.attention is not None:
            weighted_pde = weighted_pde + torch.mean(obj.attention.weight(region.name).detach() * r2)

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
        corner_w = obj._surface_corner_weights(xy)
        if getattr(model, "exact_boundary", False):
            pass
        elif piece.side in obj.dtn_farfield_sides and problem.domain_shape == "rectangle":
            h_dtn, t_inf_dtn = problem.dtn_farfield_admittance(piece.side, xy, normal)
            term = ((qn - h_dtn * (t_pred - t_inf_dtn)) / scale) ** 2
            parts["robin"] = parts["robin"] + torch.mean(term if corner_w is None else term * corner_w)
        elif bc["type"] == "dirichlet":
            term = ((t_pred - bc["value"](xy)) / problem.T_scale) ** 2
            parts["dirichlet"] = parts["dirichlet"] + torch.mean(term if corner_w is None else term * corner_w)
        elif bc["type"] == "neumann":
            parts["neumann"] = parts["neumann"] + torch.mean(((qn - bc["value"](xy)) / scale) ** 2)
        else:
            term = ((qn - bc["h"] * (t_pred - bc["T_inf"](xy))) / scale) ** 2
            parts["robin"] = parts["robin"] + torch.mean(term if corner_w is None else term * corner_w)
        balance[region.id] = balance[region.id] + piece.weight * qn.sum()

    parts["constitutive"] = constitutive
    if obj.exact_constraints and not obj.exact_energy:
        parts["energy"] = zero
        total = sum(
            obj.weights[name] * parts[name]
            for name in ("pde", "constitutive", "interface_temperature", "interface_flux")
        )
    else:
        inv_p = 1.0 / max(float(problem.power_scale), 1e-12)
        energy_loss = sum((value * inv_p) ** 2 for value in balance.values())
        total_bal = sum(balance.values(), zero)
        energy_loss = energy_loss + (total_bal * inv_p) ** 2
        for cable in problem.cable_layout:
            if cable.layers:
                cable_bal = sum((balance[layer.region_id] for layer in cable.layers), zero)
                energy_loss = energy_loss + (cable_bal * inv_p) ** 2
        parts["energy"] = energy_loss
        if obj.exact_constraints:
            total = sum(
                obj.weights[name] * parts[name]
                for name in ("pde", "energy", "constitutive", "interface_temperature", "interface_flux")
            )
        else:
            total = sum(obj.weights[name] * value for name, value in parts.items())

    if obj.attention is not None:
        total = total + obj.weights["pde"] * (
            (weighted_pde - weighted_pde.detach()) - (parts["pde"] - parts["pde"].detach())
        )
    return total, parts, region_pde


def _parse_bibtex_text(text: str, source: str | Path = "<memory>") -> list[tuple[str, str, str]]:
    """Extrae entradas ``@tipo{clave, ...}`` o ``@tipo(clave, ...)`` ignorando comentarios ``%``."""
    entries: list[tuple[str, str, str]] = []
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch.isspace():
            idx += 1
            continue
        if ch == "%":
            newline = text.find("\n", idx)
            idx = n if newline == -1 else newline + 1
            continue
        if ch != "@":
            idx += 1
            continue

        pos = idx + 1
        while pos < n and text[pos].isalpha():
            pos += 1
        entry_type = text[idx + 1 : pos].lower()
        if not entry_type:
            raise AssertionError(f"Entrada BibTeX sin tipo válido en {source} cerca de offset {idx}.")
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n or text[pos] not in "{(":
            raise AssertionError(
                f"Entrada BibTeX @{entry_type} sin '{{' o '(' de apertura en {source} cerca de offset {idx}."
            )
        open_ch = text[pos]
        field_brace_depth = 0
        in_quote = False
        body_chars: list[str] = []
        end = -1
        scan = pos + 1
        while scan < n:
            cur = text[scan]
            if cur == "\\" and scan + 1 < n:
                body_chars.append(cur)
                body_chars.append(text[scan + 1])
                scan += 2
                continue
            if cur == '"' and field_brace_depth == 0:
                in_quote = not in_quote
                body_chars.append(cur)
                scan += 1
                continue
            if cur == "%" and field_brace_depth == 0 and not in_quote:
                newline = text.find("\n", scan)
                scan = n if newline == -1 else newline + 1
                continue
            if cur == "{":
                field_brace_depth += 1
                body_chars.append(cur)
                scan += 1
                continue
            if cur == "}":
                if open_ch == "{" and field_brace_depth == 0:
                    end = scan
                    break
                if field_brace_depth == 0:
                    raise AssertionError(f"Llave '}}' inesperada en {source} iniciando en @{entry_type}{open_ch}.")
                field_brace_depth -= 1
                body_chars.append(cur)
                scan += 1
                continue
            if cur == ")" and open_ch == "(" and field_brace_depth == 0 and not in_quote:
                end = scan
                break
            body_chars.append(cur)
            scan += 1

        if end == -1:
            raise AssertionError(f"Delimitadores desbalanceados en {source} iniciando en @{entry_type}{open_ch}.")

        body = "".join(body_chars)
        if entry_type not in ("comment", "preamble", "string"):
            comma = body.find(",")
            if comma == -1:
                raise AssertionError(f"Entrada @{entry_type} sin clave/coma en {source}.")
            key = body[:comma].strip()
            if not key:
                raise AssertionError(f"Clave BibTeX vacía en @{entry_type} de {source}.")
            entries.append((entry_type, key, body))
        idx = end + 1
    return entries


def _parse_bibtex_entries(path: Path) -> list[tuple[str, str, str]]:
    """Extrae entradas ``@tipo{clave, ...}`` o ``@tipo(clave, ...)`` validando balance de delimitadores."""
    return _parse_bibtex_text(path.read_text(encoding="utf-8"), source=path)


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

        face = prob.faces(64)[0]
        assert face.xy_right is not None
        left, right = prob.regions[face.left], prob.regions[face.right]
        normal = torch.tensor(face.normal, dtype=torch.float32)
        xy_l = torch.tensor(face.xy, dtype=torch.float32, requires_grad=True)
        xy_r = torch.tensor(face.xy_right, dtype=torch.float32, requires_grad=True)
        _, _, dl_one, _ = flux_fields(model, left, xy_l)
        _, _, dr_one, _ = flux_fields(model, right, xy_r)
        onesided_rms = float(torch.sqrt(torch.mean((((dl_one - dr_one) * normal).sum(1, keepdim=True)) ** 2)).item())
        audit_rms = float(iface["derived_flux_jump_rms_pct"]) * float(iface["flux_scale_W_m2"]) / 100.0
        assert audit_rms == pytest.approx(onesided_rms, rel=1e-3, abs=1e-2)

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
    r_mid = 0.5 * (ri + ro)
    xy_ann = torch.tensor(
        [[ri, 0.0], [r_geo, 0.0], [r_mid, 0.0], [ro, 0.0], [0.0, r_geo]],
        dtype=torch.float64,
    )
    coords_ann = annulus.coordinates(reg, xy_ann, "region")
    radial_ann = coords_ann[:, 0]
    assert float(radial_ann[0].item()) == pytest.approx(-1.0, abs=1e-5)
    assert float(radial_ann[3].item()) == pytest.approx(1.0, abs=1e-5)
    assert float(radial_ann[1].abs().item()) < 1e-4
    assert float(radial_ann[4].abs().item()) < 1e-4
    assert float(radial_ann[2].item()) > 0.5
    assert float(radial_ann[0]) < float(radial_ann[1]) < float(radial_ann[2]) < float(radial_ann[3])

    for case_id in ("xlpe_discrete_layers", "kim_layered"):
        cable_prob = catalog.load(case_id)
        ann_layers = [r for r in cable_prob.regions if r.shape.shape_type == "annulus"]
        assert len(ann_layers) > 0
        for layer in ann_layers:
            l_ri = float(layer.shape.inner_radius_m)  # type: ignore[attr-defined]
            l_ro = float(layer.shape.outer_radius_m)  # type: ignore[attr-defined]
            assert l_ro / l_ri <= 3.0
            cx, cy = layer.shape.center  # type: ignore[attr-defined]
            l_mid = 0.5 * (l_ri + l_ro)
            xy_layer = torch.tensor(
                [[cx + l_ri, cy], [cx + l_mid, cy], [cx + l_ro, cy], [cx, cy + l_mid]],
                dtype=torch.float64,
            )
            coords_layer = cable_prob.coordinates(layer, xy_layer, "region")
            assert float(coords_layer[0, 0].item()) == pytest.approx(-1.0, abs=1e-5)
            assert float(coords_layer[2, 0].item()) == pytest.approx(1.0, abs=1e-5)
            assert float(coords_layer[1, 0].abs().item()) < 1e-5
            assert float(coords_layer[3, 0].abs().item()) < 1e-5
            if case_id == "xlpe_discrete_layers":
                pts_layer = cable_prob.sample_interior(layer, 1024, seed=101, policy="mixed")
                r_layer = np.hypot(pts_layer[:, 0] - cx, pts_layer[:, 1] - cy)
                assert float(np.mean(r_layer ** 2)) == pytest.approx(0.5 * (l_ri ** 2 + l_ro ** 2), rel=0.10)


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
        weights={"energy": 100.0},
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

    radii = np.geomspace(0.06, 20.0, 64)
    thetas = (0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0)
    xy_probe = np.vstack(
        [np.c_[radii * np.cos(theta), radii * np.sin(theta)] for theta in thetas]
    )
    assert len(xy_probe) == 256
    t_pred = art.predict(xy_probe)["T"]
    t_ref = prob.reference(xy_probe)
    assert t_ref is not None
    log_probe_nrmse_pct = 100.0 * float(np.sqrt(np.mean((t_pred - t_ref) ** 2))) / 29.585722
    assert log_probe_nrmse_pct < 8.0
    assert float(np.min(t_pred[0::64])) > 40.0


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

        passive_layers = [r for r in prob.regions if r.kind != "soil" and prob.source_abs[r.id] == 0.0]
        assert len(passive_layers) > 0
        for layer in passive_layers:
            sc = prob.scales(layer)
            assert sc["local_temperature"] < 7.5
            assert sc["flux"] < 300.0

        passive_faces = [
            face
            for face in prob.faces(32)
            if face.left != 0
            and face.right != 0
            and prob.source_abs[face.left] == 0.0
            and prob.source_abs[face.right] == 0.0
        ]
        assert len(passive_faces) > 0
        for face in passive_faces:
            expected_flux = 15.8954076 / (face.weight * len(face.xy))
            f_scale = prob.interface_flux_scale(face)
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
    assert ev["Tmax_pred_C"] - prob.T_ref > 60.0
    assert ev["balance"]["global_derived_pct"] < 25.0

    fem_path = ROOT_DIR / "notebooks_campaign" / "campaign_workspace" / "fem_references" / "cable_disk" / "eval_ref_T.npz"
    if fem_path.is_file():
        assert art.model is not None
        fem_ref = np.load(fem_path)["T"]
        rep_fem, _ = evaluate_model(art.model, reference=fem_ref, reference_label="fem_p2", include_audit=False)
        assert rep_fem["nrmse_pct"] < 15.0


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


def _circle_level_set(xy: torch.Tensor, center: tuple[float, float], radius: float) -> torch.Tensor:
    c = xy.new_tensor(center)
    eps_r = max(0.1 * float(radius), 1e-6)
    r_reg = torch.sqrt(((xy[:, :2] - c) ** 2).sum(dim=1, keepdim=True) + eps_r * eps_r)
    return r_reg - math.hypot(float(radius), eps_r)


def _assert_level_sets_match_unwrapped(actual: torch.Tensor, expected_cols: list[torch.Tensor]) -> None:
    assert actual.shape == (expected_cols[0].shape[0], len(expected_cols))
    used: set[int] = set()
    for idx, exp_col in enumerate(expected_cols):
        match = next(
            (
                j
                for j in range(actual.shape[1])
                if j not in used and torch.allclose(actual[:, j : j + 1], exp_col, rtol=1e-12, atol=1e-12)
            ),
            None,
        )
        assert match is not None, f"Columna esperada #{idx} no encontrada en level_sets()."
        used.add(match)


def test_f6_level_sets_deduplication_and_autograd(catalog: CaseCatalog) -> None:
    kim = catalog.load("kim_layered")
    xlpe = catalog.load("xlpe_discrete_layers")
    tabla = catalog.load("tabla_heterogenea_demo")
    mms = catalog.load("mms_interface")

    centers = [list(g.center) for g in kim.cable_layout]
    extra_pts = [[-0.4, -1.55], [0.0, -1.1], [0.5, -1.0], [-1.0, -2.5]]
    xy = torch.tensor(centers + extra_pts, dtype=torch.float64, requires_grad=True)

    ls = kim.level_sets(xy)
    assert ls.shape == (len(centers) + len(extra_pts), 54)
    assert xlpe.level_sets(xy[:2]).shape == (2, 5)

    kim_expected = [
        _circle_level_set(xy, group.center, float(layer.outer_radius))
        for group in kim.cable_layout
        for layer in group.layers
    ]
    _assert_level_sets_match_unwrapped(ls, kim_expected)

    grad1 = torch.autograd.grad(ls.sum(), xy, create_graph=True)[0]
    assert torch.isfinite(grad1).all()
    grad2_x = torch.autograd.grad(grad1[:, 0].sum(), xy, retain_graph=True)[0]
    grad2_y = torch.autograd.grad(grad1[:, 1].sum(), xy)[0]
    assert torch.isfinite(grad2_x).all()
    assert torch.isfinite(grad2_y).all()

    # Cobertura independiente sobre rectangle + disk + annulus (tabla_heterogenea_demo) sin APIs privadas
    zanja = tabla.region_by_name["zanja_logica"]
    a0, a1, b0, b1 = zanja.shape.bounds  # type: ignore[attr-defined]
    conductor = tabla.region_by_name["conductor_expresion"]
    aislamiento = tabla.region_by_name["aislamiento_xlpe"]
    c_xy = tuple(float(v) for v in conductor.shape.center)  # type: ignore[attr-defined]
    r_cond = float(conductor.shape.radius_m)  # type: ignore[attr-defined]
    r_ins_out = float(aislamiento.shape.outer_radius_m)  # type: ignore[attr-defined]

    xy_tabla = torch.tensor(
        [
            [c_xy[0], c_xy[1]],
            [0.12, -1.0],
            [-0.4, -1.35],
            [0.45, -0.65],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    ls_tabla = tabla.level_sets(xy_tabla)
    tabla_expected = [
        xy_tabla[:, 0:1] - float(a0),
        float(a1) - xy_tabla[:, 0:1],
        xy_tabla[:, 1:2] - float(b0),
        float(b1) - xy_tabla[:, 1:2],
        _circle_level_set(xy_tabla, c_xy, r_cond),
        _circle_level_set(xy_tabla, c_xy, r_ins_out),
    ]
    _assert_level_sets_match_unwrapped(ls_tabla, tabla_expected)

    g1_t = torch.autograd.grad(ls_tabla.sum(), xy_tabla, create_graph=True)[0]
    assert torch.isfinite(g1_t).all()
    assert torch.isfinite(torch.autograd.grad(g1_t[:, 0].sum(), xy_tabla, retain_graph=True)[0]).all()
    assert torch.isfinite(torch.autograd.grad(g1_t[:, 1].sum(), xy_tabla)[0]).all()

    # Cobertura independiente sobre interfaz plana (mms_interface, x=0.5)
    iface_pos = float(mms.doc["interfaces"][0]["position"])
    xy_mms = torch.tensor([[0.2, 0.3], [iface_pos, 0.5], [0.85, 0.7]], dtype=torch.float64, requires_grad=True)
    ls_mms = mms.level_sets(xy_mms)
    _assert_level_sets_match_unwrapped(ls_mms, [xy_mms[:, 0:1] - iface_pos])
    g1_m = torch.autograd.grad(ls_mms.sum(), xy_mms, create_graph=True)[0]
    assert torch.allclose(g1_m, torch.tensor([[1.0, 0.0]] * len(xy_mms), dtype=torch.float64))


_F6_DEFAULT_POINTS = {"n_interior": 48, "n_layer": 24, "n_face": 16, "n_boundary": 16}
_F6_COMPACT_POINTS = {"n_interior": 32, "n_layer": 16, "n_face": 12, "n_boundary": 12}


@pytest.mark.parametrize(
    ("case_id", "arch", "dtype", "rtol", "atol", "points", "attention"),
    [
        ("xlpe_discrete_layers", "M0", torch.float32, 1e-4, 1e-4, _F6_DEFAULT_POINTS, None),
        ("xlpe_discrete_layers", "M0R", torch.float32, 1e-4, 1e-4, _F6_DEFAULT_POINTS, None),
        ("xlpe_discrete_layers", "DCSNN", torch.float32, 1e-4, 1e-4, _F6_DEFAULT_POINTS, None),
        ("xlpe_discrete_layers", "CUSP", torch.float32, 1e-4, 1e-4, _F6_DEFAULT_POINTS, None),
        ("xlpe_discrete_layers", "CUSPR", torch.float32, 1e-4, 1e-4, _F6_DEFAULT_POINTS, None),
        ("xlpe_discrete_layers", "CUSP_EXACT", torch.float32, 1e-4, 1e-4, _F6_DEFAULT_POINTS, None),
        ("xlpe_discrete_layers", "M0R", torch.float64, 1e-9, 1e-9, _F6_DEFAULT_POINTS, None),
        ("xlpe_discrete_layers", "DCSNN", torch.float64, 1e-9, 1e-9, _F6_DEFAULT_POINTS, None),
        ("xlpe_discrete_layers", "CUSPR", torch.float64, 1e-9, 1e-9, _F6_DEFAULT_POINTS, None),
        ("kim_layered", "M0R", torch.float32, 1e-4, 1e-4, _F6_DEFAULT_POINTS, None),
        ("kim_layered", "DCSNN", torch.float32, 1e-4, 1e-4, _F6_DEFAULT_POINTS, None),
        ("tabla_heterogenea_demo", "M0R", torch.float32, 1e-4, 1e-4, _F6_COMPACT_POINTS, None),
        ("tabla_heterogenea_demo", "CUSPR", torch.float32, 1e-4, 1e-4, _F6_COMPACT_POINTS, None),
        ("tabla_heterogenea_demo", "M0R", torch.float32, 1e-4, 1e-4, _F6_COMPACT_POINTS, "rba"),
    ],
)
def test_f6_physics_objective_batched_vs_unbatched_equivalence(
    catalog: CaseCatalog,
    case_id: str,
    arch: str,
    dtype: torch.dtype,
    rtol: float,
    atol: float,
    points: dict[str, int],
    attention: str | None,
) -> None:
    prob = catalog.load(case_id)
    torch.manual_seed(7)
    model = ModelRegistry.build(prob, arch, width=16, depth=2).to(dtype=dtype)
    obj = PhysicsObjective(
        model,
        n_interior=points["n_interior"],
        n_layer=points["n_layer"],
        n_face=points["n_face"],
        n_boundary=points["n_boundary"],
        seed=11,
        weights={"energy": 100.0},
        attention=attention,
    )
    if attention is not None:
        # Ejercita pesos de atención RBA no triviales (!= 1.0) antes de comparar batching
        obj()
        obj.update_attention()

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

    if case_id == "tabla_heterogenea_demo":
        for bc_term in ("dirichlet", "neumann", "robin"):
            assert float(parts_b[bc_term].detach().item()) > 0.0
    if arch == "CUSP_EXACT":
        assert obj.exact_constraints is True
        assert float(parts_b["energy"].detach().item()) == 0.0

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
        (
            "RBF-FD Flyer/Fornberg",
            (
                "10.1016/j.jcp.2016.05.026",
                "10.1016/j.jcp.2016.12.008",
                "10.1016/j.camwa.2015.01.009",
                "10.1017/s0962492914000130",
                "10.1137/1.9781611974041",
                "10.1137/140998693",
            ),
        ),
    ]

    for bib_rel in (
        Path("documento_tesis_borrador") / "referencias.bib",
        Path("plan_tesis_final") / "referencias_plan_tesis.bib",
    ):
        bib_path = ROOT_DIR / bib_rel
        entries = _parse_bibtex_entries(bib_path)
        assert len(entries) >= len(foundational_bib_ids)
        keys_lower = [k.lower() for _, k, _ in entries]
        assert len(keys_lower) == len(set(keys_lower)), f"Claves BibTeX duplicadas en {bib_rel}"

        bib_norm = re.sub(r"\s+", "", "\n".join(body for _, _, body in entries)).lower()
        missing = [
            label
            for label, candidates in foundational_bib_ids
            if not any(cid.lower() in bib_norm for cid in candidates)
        ]
        assert not missing, f"{bib_rel} omite referencias PINN/RBF-FD obligatorias: {missing}"


def test_f7_bibtex_parser_handles_comments_and_parentheses(tmp_path: Path) -> None:
    bib_file = tmp_path / "edge_cases.bib"
    bib_file.write_text(
        "\n".join(
            [
                "% Encabezado con correo user@example.com",
                "% @article{commented_out, doi = {10.1016/j.jcp.2099.999999}}",
                "@comment{ignored_block, doi = {10.1016/j.jcp.2088.888888}}",
                "@article{brace_entry,",
                "  title = {Cable (2024) 50\\% test},",
                "  url = {https://example.org/path%2Ffile},",
                "  % doi = {10.1016/j.fake.000},",
                "  doi = {10.1016/j.jcp.2018.10.045}",
                "}",
                "@article(paren_entry,",
                "  title = {RBF-FD (PHS + poly)},",
                "  doi = {10.1016/j.jcp.2016.05.026}",
                ")",
                "% Pie con contacto admin@example.org",
            ]
        ),
        encoding="utf-8",
    )
    entries = _parse_bibtex_entries(bib_file)
    assert [key for _, key, _ in entries] == ["brace_entry", "paren_entry"]
    body_norm = re.sub(r"\s+", "", "\n".join(body for _, _, body in entries)).lower()
    assert "10.1016/j.jcp.2018.10.045" in body_norm
    assert "10.1016/j.jcp.2016.05.026" in body_norm
    assert "path%2ffile" in body_norm
    assert "2099.999999" not in body_norm
    assert "2088.888888" not in body_norm
    assert "j.fake.000" not in body_norm

    bad_bib = tmp_path / "unbalanced.bib"
    bad_bib.write_text("@article{broken, title = {unclosed}", encoding="utf-8")
    with pytest.raises(AssertionError):
        _parse_bibtex_entries(bad_bib)


def test_integrated_funnel_ranking_excludes_stale_4a_and_aggregates(tmp_path: Path) -> None:
    import json
    from pinn_thermal.core.ranking import aggregate_integrated_funnel_ranking

    ws = tmp_path / "ws"
    (ws / "stage3_multicase_smoke").mkdir(parents=True)
    (ws / "stage4_adaptive_campaign").mkdir(parents=True)

    archs = ["A", "B", "C", "D"]
    cat_entries = {
        "cable_disk": {"id": "cable_disk", "family": "cable", "category": "thesis_curated"},
        "mms_sine": {"id": "mms_sine", "family": "mms", "category": "benchmark"},
    }

    def _rec(case_id: str, arch: str, dt: float, nr: float, bal: float, status: str = "completed", **extra) -> dict:
        return {
            "case": case_id,
            "architecture": arch,
            "status": status,
            "error_Tmax_abs_K": dt,
            "nrmse_pct": nr,
            "balance_pct": bal,
            "elapsed_s": 10.0,
            **extra,
        }

    # Etapa 1 y 2: A, B, C, D completos
    s1 = {f"{c}:{a}": _rec(c, a, 0.02 if a != "D" else 1.5, 0.1 if a != "D" else 3.0, 0.2) for c in cat_entries for a in archs}
    (ws / "stage1_smoke_summary.json").write_text(json.dumps(s1), encoding="utf-8")
    s2 = {f"{c}:{a}:with_energy": _rec(c, a, 0.02 if a != "D" else 1.5, 0.1 if a != "D" else 3.0, 0.2) for c in cat_entries for a in archs}
    (ws / "stage2_selection_summary.json").write_text(json.dumps(s2), encoding="utf-8")

    # Etapa 3: cerrada para 2 casos x 2 semillas
    s3 = {}
    for c in cat_entries:
        for a in archs:
            for sd in (0, 1):
                s3[f"{c}:{a}:seed{sd}"] = _rec(c, a, 0.03 if a != "D" else 2.0, 0.15 if a != "D" else 4.0, 0.2, seed=sd)
    (ws / "stage3_multicase_smoke" / "summary.json").write_text(json.dumps(s3), encoding="utf-8")

    # Etapa 4A: mezcla de registros viejos sin tag (solo para D) y registros nuevos con tag/sig (solo 1 caso cerrado)
    s4a = {
        "cable_disk:D:seed0": _rec("cable_disk", "D", 0.001, 0.01, 0.01, seed=0),  # obsoleto sin tag
    }
    sigs = {a: f"sig_{a}" for a in archs}
    for a in archs:
        for sd in (0, 1):
            s4a[f"cable_disk:{a}:seed{sd}"] = _rec(
                "cable_disk", a, 0.01 if a == "C" else (0.04 if a in ("A", "B") else 3.0),
                0.05 if a == "C" else 0.2, 0.1,
                seed=sd, campaign_tag="tag_new", config_sig=sigs[a],
            )
        # mms_sine aún en adam_completed (no debe cerrar ni penalizar)
        s4a[f"mms_sine:{a}:seed0"] = _rec("mms_sine", a, 0.5, 1.0, 1.0, status="adam_completed", seed=0, campaign_tag="tag_new", config_sig=sigs[a])
    (ws / "stage4_adaptive_campaign" / "summary.json").write_text(json.dumps(s4a), encoding="utf-8")

    res = aggregate_integrated_funnel_ranking(
        ws, archs, cat_entries,
        include_stage4a=True,
        stage4a_campaign_tag="tag_new",
        stage4a_expected_sigs=sigs,
        stage4a_cases=("cable_disk", "mms_sine"),
        stage4a_seeds=(0, 1),
        finalist_count=3,
    )
    assert res["stages_included"] == ["Etapa 1", "Etapa 2", "Etapa 3", "Etapa 4A"]
    assert res["stage4a_closed_cases"] == 1
    assert res["stage4a_total_cases"] == 2
    assert res["stage4a_complete"] is False
    assert set(res["finalists"]) == {"A", "B", "C"}
    assert "D" not in res["finalists"]
