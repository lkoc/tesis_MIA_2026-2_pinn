"""Arquitecturas PINN con imposición analítica exacta de fronteras e interfaces.

Incluye tres familias complementarias inspiradas en formulaciones por funciones de
distancia (McFall & Mahan, 2009; Sheng & Yang PFNN, 2021), extensión de Hermite-Shepard
(Sukumar & Srivastava, 2022) y parametrización armónica de trazas de interfaz:
1. ``M1_EXACT`` (``ExactInterfaceCablePINN`` / ``ExactBoundaryPINN``): continuidad C^0
   analítica sobre cada capa concéntrica del cable, mezcla Shepard log-radial armónica
   en el suelo (Carslaw & Jaeger, 1959; Neher & McGrath, 1957), precondicionamiento
   Sobolev 1/(1+k)^2 (Boyd, 2001) y Dirichlet exacto en fronteras externas.
2. ``M0_EXACT_BC``, ``M1_EXACT_BC``, ``DCSNN_EXACT_BC``: imposición exacta de condiciones
   Dirichlet conservando entrenamiento débil sobre interfaces internas y bordes Neumann/Robin.
3. ``M0_EXACT``, ``CUSP_EXACT``, ``DCSNN_EXACT``, ``FBPINN_EXACT``: envoltorio exacto de
   frontera aplicado sobre arquitecturas continuas o enriquecidas existentes.

Referencias académicas (trazabilidad R4):
- McFall, K. S., & Mahan, J. R. (2009). Artificial neural network method for solution of
  boundary value problems with exact satisfaction of arbitrary boundary conditions.
  *IEEE Trans. Neural Netw.*, 20(8), 1221-1233. DOI: 10.1109/TNN.2009.2020735.
- Sheng, H., & Yang, C. (2021). PFNN: A penalty-free neural network method for solving a
  class of second-order boundary-value problems on complex geometries. *J. Comput. Phys.*,
  428, 110085. DOI: 10.1016/j.jcp.2020.110085.
- Sukumar, N., & Srivastava, A. (2022). Exact imposition of boundary conditions with distance
  functions in physics-informed deep neural networks. *CMAME*, 389, 114333.
  DOI: 10.1016/j.cma.2021.114333.
- Carslaw, H. S., & Jaeger, J. C. (1959). *Conduction of Heat in Solids* (2nd ed.).
  Oxford University Press, ISBN 978-0198533689.
- Neher, J. H., & McGrath, M. H. (1957). *Trans. AIEE Part III*, 76(3), 752-764.
  DOI: 10.1109/AIEEPAS.1957.4499653.
- Boyd, J. P. (2001). *Chebyshev and Fourier Spectral Methods* (2nd ed.). Dover,
  ISBN 978-0486411835.
- Gordon, W. J., & Hall, C. A. (1973). Transfinite element methods: Blending-function
  interpolation over arbitrary curved element domains. *Numer. Math.*, 21, 109-129.
  DOI: 10.1007/BF01436298 (interpolación transfinita de Coons para pesos armónicos).
- Perlin, K. (2002). Improving noise. *ACM Trans. Graph.*, 21(3), 681-682.
  DOI: 10.1145/566654.566636 (``_smootherstep`` para suavizado entre capas y suelo).
- Paszke, A. et al. (2019). PyTorch. *NeurIPS* 32 (operaciones tensoriales vectorizadas,
  licencia BSD-3-Clause).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from pinn_thermal.core.base_model import BasePINNModel, ModelMetadata, ModelRegistry, build_mlp
from pinn_thermal.core.fields import evaluate_field_numpy, evaluate_field_torch
from pinn_thermal.core.problem import CableLayer, RegionSpec, ThermalProblem2D
from pinn_thermal.models.baseline import M0GlobalPINN, M1SubdomainPINN
from pinn_thermal.models.cusp import CuspRegionScaledPINN, _smootherstep
from pinn_thermal.models.dcsnn import DCSNNPINN
from pinn_thermal.models.fbpinn import FBPINNPINN


def _dirichlet_sides(problem: ThermalProblem2D) -> list[str]:
    return [side for side, cond in problem.doc["boundaries"].items() if cond["type"] == "dirichlet"]


def _all_boundaries_dirichlet(problem: ThermalProblem2D) -> bool:
    bounds = problem.doc["boundaries"]
    return all(cond["type"] == "dirichlet" for cond in bounds.values())


def _boundary_lift_and_distance(problem: ThermalProblem2D, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula ``(g_D(x, y), d_D(x, y))`` donde ``d_D = 0`` exactamente sobre bordes Dirichlet.

    Soporta dominios rectangulares y anulares con cualquier combinación de bordes Dirichlet
    totales o parciales (p. ej. con otros lados Neumann o Robin).
    """
    d_sides = _dirichlet_sides(problem)
    if not d_sides:
        return xy.new_full((len(xy), 1), float(problem.T_ref)), xy.new_ones((len(xy), 1))

    bounds = problem.doc["boundaries"]
    if problem.domain_shape == "annulus":
        dom = problem.doc["domain"]
        center = xy.new_tensor(dom["center"])
        ri = float(dom["inner_radius_m"])
        ro = float(dom["outer_radius_m"])
        ri_safe = max(ri, 1e-12)
        log_ratio = max(math.log(max(ro, ri_safe * 1.000001) / ri_safe), 1e-12)
        r = torch.linalg.vector_norm(xy[:, :2] - center, dim=1, keepdim=True).clamp_min(1e-12)
        frac = torch.log(r / ri_safe) / log_ratio
        has_in = "inner" in d_sides
        has_out = "outer" in d_sides
        if has_in and has_out:
            t_in = evaluate_field_torch(bounds["inner"]["value"], xy[:, 0:1], xy[:, 1:2])
            t_out = evaluate_field_torch(bounds["outer"]["value"], xy[:, 0:1], xy[:, 1:2])
            g_d = (1.0 - frac) * t_in + frac * t_out
            d_d = 4.0 * frac * (1.0 - frac)
            return g_d, d_d
        if has_in:
            t_in = evaluate_field_torch(bounds["inner"]["value"], xy[:, 0:1], xy[:, 1:2])
            return t_in, frac
        t_out = evaluate_field_torch(bounds["outer"]["value"], xy[:, 0:1], xy[:, 1:2])
        return t_out, 1.0 - frac

    # Dominio rectangular: distancia normalizada respecto a cada borde Dirichlet activo
    x0, x1, y0, y1 = problem.bounds
    dx = max(x1 - x0, 1e-12)
    dy = max(y1 - y0, 1e-12)
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    phi: dict[str, torch.Tensor] = {
        "left": (x - x0) / dx,
        "right": (x1 - x) / dx,
        "bottom": (y - y0) / dy,
        "top": (y1 - y) / dy,
    }
    vals: dict[str, torch.Tensor] = {
        side: evaluate_field_torch(
            bounds[side]["value"],
            xy.new_full((len(xy), 1), x0) if side == "left" else (xy.new_full((len(xy), 1), x1) if side == "right" else x),
            xy.new_full((len(xy), 1), y0) if side == "bottom" else (xy.new_full((len(xy), 1), y1) if side == "top" else y),
        )
        for side in d_sides
    }

    if len(d_sides) == 1:
        s0 = d_sides[0]
        return vals[s0], phi[s0]

    # Interpolación transfinita de Coons (Gordon & Hall, 1973) cuando las esquinas son compatibles;
    # evita colapso 0/eps y picos O(1/sqrt(eps)) en esquinas, con respaldo Shepard seguro si hay salto en esquina.
    d_set = set(d_sides)
    phis = torch.cat([phi[s] for s in d_sides], dim=1)
    d_d = phis.prod(dim=1, keepdim=True)
    scale = (4.0 if ("left" in d_set and "right" in d_set) else 1.0) * (
        4.0 if ("bottom" in d_set and "top" in d_set) else 1.0
    )

    def _eval_side(side: str, px: float, py: float) -> torch.Tensor:
        return evaluate_field_torch(
            bounds[side]["value"],
            xy.new_full((1, 1), px),
            xy.new_full((1, 1), py),
        )

    corner_pairs = (
        ("left", "bottom", x0, y0),
        ("right", "bottom", x1, y0),
        ("left", "top", x0, y1),
        ("right", "top", x1, y1),
    )
    compatible = True
    corner_vals: dict[tuple[str, str], torch.Tensor] = {}
    for sx, sy, cx, cy in corner_pairs:
        if sx in d_set and sy in d_set:
            vx = _eval_side(sx, cx, cy)
            vy = _eval_side(sy, cx, cy)
            tol_c = 1e-9 * torch.maximum(
                torch.maximum(vx.abs(), vy.abs()),
                xy.new_ones((1, 1)),
            )
            if bool(((vx - vy).abs() > tol_c).any()):
                compatible = False
                break
            corner_vals[(sx, sy)] = 0.5 * (vx + vy)

    if compatible:
        if d_set == {"left", "right"}:
            g_d = phi["right"] * vals["left"] + phi["left"] * vals["right"]
        elif d_set == {"bottom", "top"}:
            g_d = phi["top"] * vals["bottom"] + phi["bottom"] * vals["top"]
        elif len(d_set) == 2:
            sx, sy = next(iter(corner_vals))
            g_d = vals[sx] + vals[sy] - corner_vals[(sx, sy)]
        else:
            v_lb = corner_vals.get(
                ("left", "bottom"),
                _eval_side("left", x0, y0) if "left" in d_set else _eval_side("bottom", x0, y0),
            )
            v_rb = corner_vals.get(
                ("right", "bottom"),
                _eval_side("right", x1, y0) if "right" in d_set else _eval_side("bottom", x1, y0),
            )
            v_lt = corner_vals.get(
                ("left", "top"),
                _eval_side("left", x0, y1) if "left" in d_set else _eval_side("top", x0, y1),
            )
            v_rt = corner_vals.get(
                ("right", "top"),
                _eval_side("right", x1, y1) if "right" in d_set else _eval_side("top", x1, y1),
            )
            v_l = vals["left"] if "left" in d_set else (phi["top"] * v_lb + phi["bottom"] * v_lt)
            v_r = vals["right"] if "right" in d_set else (phi["top"] * v_rb + phi["bottom"] * v_rt)
            v_b = vals["bottom"] if "bottom" in d_set else (phi["right"] * v_lb + phi["left"] * v_rb)
            v_t = vals["top"] if "top" in d_set else (phi["right"] * v_lt + phi["left"] * v_rt)
            bilin = (
                phi["right"] * phi["top"] * v_lb
                + phi["left"] * phi["top"] * v_rb
                + phi["right"] * phi["bottom"] * v_lt
                + phi["left"] * phi["bottom"] * v_rt
            )
            g_d = phi["right"] * v_l + phi["left"] * v_r + phi["top"] * v_b + phi["bottom"] * v_t - bilin
        return g_d, d_d * scale

    vals_t = torch.cat([vals[s] for s in d_sides], dim=1)
    phi2 = phis * phis
    n_d = len(d_sides)
    prefix = [xy.new_ones((len(xy), 1))]
    for k in range(n_d - 1):
        prefix.append(prefix[-1] * phi2[:, k:k + 1])
    suffix = xy.new_ones((len(xy), 1))
    others_cols: list[torch.Tensor] = [suffix] * n_d
    for k in range(n_d - 1, -1, -1):
        others_cols[k] = prefix[k] * suffix
        suffix = suffix * phi2[:, k:k + 1]
    inv_weights = torch.cat(others_cols, dim=1)
    sum_w = inv_weights.sum(dim=1, keepdim=True)
    tiny_floor = torch.finfo(xy.dtype).tiny * 1e4
    has_w = sum_w > tiny_floor
    safe_sum = torch.where(has_w, sum_w, torch.ones_like(sum_w))
    g_shep = (inv_weights * vals_t).sum(dim=1, keepdim=True) / safe_sum
    is_zero_side = (phis.abs() <= 1e-12).to(dtype=phis.dtype)
    zero_count = is_zero_side.sum(dim=1, keepdim=True)
    corner_avg = torch.where(
        zero_count > 0.0,
        (is_zero_side * vals_t).sum(dim=1, keepdim=True) / zero_count.clamp_min(1.0),
        vals_t.mean(dim=1, keepdim=True),
    )
    g_d = torch.where(has_w, g_shep, corner_avg)
    return g_d, d_d * scale


def _side_owner_regions(problem: ThermalProblem2D) -> dict[str, tuple[int, ...]]:
    """Mapea cada frontera declarada del dominio a los IDs de las regiones en contacto."""
    owners: dict[str, list[int]] = {}
    for seg in problem.sample_boundary_regions(4, rows=1):
        side = str(seg["side"])
        reg_id = int(seg["region"])
        lst = owners.setdefault(side, [])
        if reg_id not in lst:
            lst.append(reg_id)
    return {side: tuple(ids) for side, ids in owners.items()}


def _boundary_conductivity(
    problem: ThermalProblem2D,
    region: RegionSpec,
    side: str,
    xy_p: torch.Tensor,
    side_owners: dict[str, tuple[int, ...]],
) -> torch.Tensor:
    """Conductividad de la región propietaria del borde (preserva [T]=0 en modelos funcionales globales)."""
    ids = side_owners.get(side, ())
    if not ids or region.id in ids:
        return problem.conductivity(region, xy_p)
    return problem.conductivity(problem.regions[ids[0]], xy_p)


def _apply_exact_natural_bcs(
    problem: ThermalProblem2D,
    region: RegionSpec,
    xy: torch.Tensor,
    t0_fn,
    side_owners: dict[str, tuple[int, ...]],
    interior_zero_factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Impone analíticamente condiciones Neumann y Robin sobre un campo base ``t0_fn`` Dirichlet-exacto.

    Aplica extensión de Hermite de primer orden localizado con distancia acotada
    ``psi = l_s * tanh(phi_s / l_s)`` y ponderación racional tipo Shepard
    (Sukumar & Srivastava, 2022), asegurando exactitud simultánea en bordes Dirichlet,
    Neumann y Robin sin requerir términos de penalización en la pérdida.
    """
    bounds = problem.doc["boundaries"]
    d_sides = [s for s, c in bounds.items() if c["type"] == "dirichlet"]
    m_sides = [s for s, c in bounds.items() if c["type"] in ("neumann", "robin")]
    t0 = t0_fn(xy)
    if not m_sides:
        return t0

    is_annulus = problem.domain_shape == "annulus"
    if is_annulus:
        dom = problem.doc["domain"]
        center = xy.new_tensor(dom["center"])
        ri, ro = float(dom["inner_radius_m"]), float(dom["outer_radius_m"])
        ri_safe = max(ri, 1e-12)
        ro_safe = max(ro, ri_safe * 1.000001)
        span = max(ro_safe - ri_safe, 1e-12)
        log_ratio = max(math.log(ro_safe / ri_safe), 1e-12)
        delta = xy[:, :2] - center
        r = torch.linalg.vector_norm(delta, dim=1, keepdim=True).clamp_min(1e-12)
        unit = delta / r
        eta = torch.log(r / ri_safe) / log_ratio
        phi_norm = {"inner": eta, "outer": 1.0 - eta}
        scale_out = max(min(ro_safe, 0.25 * span), 1e-12)
        psi_map = {
            "inner": ri_safe * torch.log(r / ri_safe),
            "outer": scale_out * torch.tanh((ro_safe * torch.log(ro_safe / r)) / scale_out),
        }
        w_loc_map: dict[str, torch.Tensor] | None = None
        proj = {"inner": center + ri * unit, "outer": center + ro * unit}
    else:
        x0, x1, y0, y1 = problem.bounds
        dx, dy = max(x1 - x0, 1e-12), max(y1 - y0, 1e-12)
        x, y = xy[:, 0:1], xy[:, 1:2]
        phi_phys = {"left": x - x0, "right": x1 - x, "bottom": y - y0, "top": y1 - y}
        phi_norm = {"left": (x - x0) / dx, "right": (x1 - x) / dx, "bottom": (y - y0) / dy, "top": (y1 - y) / dy}
        l_loc: dict[str, float] = {"left": 0.25 * dx, "right": 0.25 * dx, "bottom": 0.25 * dy, "top": 0.25 * dy}
        for s in m_sides:
            bc_s = bounds[s]
            if bc_s["type"] == "robin":
                span_s = dx if s in ("left", "right") else dy
                owners = side_owners.get(s, ())
                k_s_ref = min(problem.k_ref[rid] for rid in owners) if owners else min(problem.k_ref.values())
                h_val = float(bc_s.get("h_W_m2K", 0.0))
                if h_val > 0.0:
                    l_loc[s] = min(0.25 * span_s, max(0.05 * span_s, 0.25 * float(k_s_ref) / max(h_val, 1e-12)))
        psi_map = {
            s: max(l_loc[s], 1e-12) * torch.tanh(phi_phys[s] / max(l_loc[s], 1e-12))
            for s in m_sides
        }
        w_loc_map = {
            s: torch.exp(-((phi_phys[s] / max(l_loc[s], 1e-12)) ** 2))
            for s in m_sides
        }
        proj = {
            "left": torch.cat([xy.new_full((len(xy), 1), x0), y], dim=1),
            "right": torch.cat([xy.new_full((len(xy), 1), x1), y], dim=1),
            "bottom": torch.cat([x, xy.new_full((len(xy), 1), y0)], dim=1),
            "top": torch.cat([x, xy.new_full((len(xy), 1), y1)], dim=1),
        }

    n_pts = len(xy)
    if d_sides:
        d_d2 = (torch.cat([phi_norm[s] for s in d_sides], dim=1) ** 2).prod(dim=1, keepdim=True)
    else:
        d_d2 = xy.new_ones((n_pts, 1))
    if interior_zero_factor is not None:
        d_d2 = d_d2 * interior_zero_factor

    proj_cat = torch.cat([proj[s] for s in m_sides], dim=0)
    t_s_cat = t0_fn(proj_cat)

    jets: list[torch.Tensor] = []
    for idx, s in enumerate(m_sides):
        bc = bounds[s]
        xy_p = proj[s]
        t_s = t_s_cat[idx * n_pts:(idx + 1) * n_pts]
        k_s = _boundary_conductivity(problem, region, s, xy_p, side_owners).clamp_min(1e-12)
        if bc["type"] == "neumann":
            qn = evaluate_field_torch(bc["q_n_W_m2"], xy_p[:, 0:1], xy_p[:, 1:2])
            slope = qn / k_s
        else:
            h = float(bc["h_W_m2K"])
            t_inf = evaluate_field_torch(bc["T_inf_C"], xy_p[:, 0:1], xy_p[:, 1:2])
            slope = (h / k_s) * (t_s - t_inf)
        jets.append(t_s + psi_map[s] * slope)

    m_phi2 = torch.cat([phi_norm[s] ** 2 for s in m_sides], dim=1)
    p_int = m_phi2.prod(dim=1, keepdim=True)
    n_m = len(m_sides)
    prefix_m = [xy.new_ones((n_pts, 1))]
    for k in range(n_m - 1):
        prefix_m.append(prefix_m[-1] * m_phi2[:, k:k + 1])
    suffix_m = xy.new_ones((n_pts, 1))
    other_cols: list[torch.Tensor] = [suffix_m] * n_m
    for k in range(n_m - 1, -1, -1):
        other_cols[k] = prefix_m[k] * suffix_m
        suffix_m = suffix_m * m_phi2[:, k:k + 1]
    other_m = torch.cat(other_cols, dim=1)
    loc_w = torch.cat([w_loc_map[s] for s in m_sides], dim=1) if w_loc_map is not None else xy.new_ones((n_pts, n_m))
    p_mat = d_d2 * loc_w * other_m
    jets_mat = torch.cat(jets, dim=1)

    raw_denom = p_int + p_mat.sum(dim=1, keepdim=True)
    tiny_floor = torch.finfo(xy.dtype).tiny * 1e4
    has_support = raw_denom > tiny_floor
    safe_denom = torch.where(has_support, raw_denom, torch.ones_like(raw_denom))
    corr = torch.where(
        has_support,
        (p_mat * (jets_mat - t0)).sum(dim=1, keepdim=True) / safe_denom,
        torch.zeros_like(t0),
    )
    return t0 + corr


def _harmonic_trace_basis(
    xy: torch.Tensor,
    center: tuple[float, float],
    outer_radius: float,
    harmonics: int,
) -> torch.Tensor:
    """Base armónica polinomial ``(r/R)^k cos(k theta), (r/R)^k sin(k theta)`` no singular en ``r = 0``."""
    dx = (xy[:, 0:1] - float(center[0])) / max(float(outer_radius), 1e-12)
    dy = (xy[:, 1:2] - float(center[1])) / max(float(outer_radius), 1e-12)
    cols = [xy.new_ones((len(xy), 1))]
    # Recurrencia compleja z^k = (dx + i dy) * z^{k-1}: C^inf en el origen sin división por r
    c_k = xy.new_ones((len(xy), 1))
    s_k = xy.new_zeros((len(xy), 1))
    for _ in range(harmonics):
        c_next = c_k * dx - s_k * dy
        s_next = c_k * dy + s_k * dx
        c_k, s_k = c_next, s_next
        cols.extend([c_k, s_k])
    return torch.cat(cols, dim=1)


def _angular_trace_basis(xy: torch.Tensor, center: tuple[float, float], harmonics: int) -> torch.Tensor:
    """Base trigonométrica en la superficie ``theta = atan2(y - cy, x - cx)`` para trazas exteriores."""
    dx = xy[:, 0:1] - float(center[0])
    dy = xy[:, 1:2] - float(center[1])
    radius = torch.linalg.vector_norm(torch.cat([dx, dy], dim=1), dim=1, keepdim=True).clamp_min(1e-12)
    cos_t = dx / radius
    sin_t = dy / radius
    cols = [xy.new_ones((len(xy), 1))]
    c_k = xy.new_ones((len(xy), 1))
    s_k = xy.new_zeros((len(xy), 1))
    for _ in range(harmonics):
        c_next = c_k * cos_t - s_k * sin_t
        s_next = c_k * sin_t + s_k * cos_t
        c_k, s_k = c_next, s_next
        cols.extend([c_k, s_k])
    return torch.cat(cols, dim=1)


def _angular_trace_basis_batched(diff: torch.Tensor, radii: torch.Tensor, harmonics: int) -> torch.Tensor:
    """Base trigonométrica vectorizada ``(N, C, 1 + 2*H)`` sobre múltiples cables simultáneamente."""
    r_safe = radii.clamp_min(1e-12)
    cos_t = diff[..., 0] / r_safe
    sin_t = diff[..., 1] / r_safe
    cols = [torch.ones_like(cos_t)]
    c_k = torch.ones_like(cos_t)
    s_k = torch.zeros_like(cos_t)
    for _ in range(harmonics):
        c_next = c_k * cos_t - s_k * sin_t
        s_next = c_k * sin_t + s_k * cos_t
        c_k, s_k = c_next, s_next
        cols.extend([c_k, s_k])
    return torch.stack(cols, dim=-1)


def _coons_boundary(
    u: torch.Tensor,
    v: torch.Tensor,
    f_l: torch.Tensor,
    f_r: torch.Tensor,
    f_b: torch.Tensor,
    f_t: torch.Tensor,
    fc: torch.Tensor,
) -> torch.Tensor:
    """Interpolación transfinita de Coons (Gordon & Hall, 1973) sobre los 4 bordes del rectángulo."""
    bilin = (
        (1.0 - u) * (1.0 - v) * fc[0:1]
        + u * (1.0 - v) * fc[1:2]
        + (1.0 - u) * v * fc[2:3]
        + u * v * fc[3:4]
    )
    return (1.0 - u) * f_l + u * f_r + (1.0 - v) * f_b + v * f_t - bilin


def _stratified_image_h(
    px: torch.Tensor,
    py: torch.Tensor,
    dist_plane: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    bounds: tuple[float, float, float, float],
    img_axis: int,
    img_pos: float,
    perp_c: torch.Tensor,
    d_if: torch.Tensor,
    r_effs: torch.Tensor,
    fc_img: torch.Tensor,
) -> torch.Tensor:
    """Potencial armónico de imagen Carslaw–Jaeger (1959) con anulación Coons en bordes externos."""
    x0, x1, y0, y1 = bounds
    perp_pts = py if img_axis == 0 else px
    r_img = torch.sqrt((perp_pts - perp_c) ** 2 + (dist_plane + d_if) ** 2).clamp_min(1e-12)
    f_img = torch.log(r_effs / r_img)
    if img_axis == 1:
        b_low = abs(y0 - img_pos)
        b_high = abs(y1 - img_pos)
        f_l = torch.log(r_effs / torch.sqrt((x0 - perp_c) ** 2 + (dist_plane + d_if) ** 2).clamp_min(1e-12))
        f_r = torch.log(r_effs / torch.sqrt((x1 - perp_c) ** 2 + (dist_plane + d_if) ** 2).clamp_min(1e-12))
        f_b = torch.log(r_effs / torch.sqrt((px - perp_c) ** 2 + (b_low + d_if) ** 2).clamp_min(1e-12))
        f_t = torch.log(r_effs / torch.sqrt((px - perp_c) ** 2 + (b_high + d_if) ** 2).clamp_min(1e-12))
    else:
        b_low = abs(x0 - img_pos)
        b_high = abs(x1 - img_pos)
        f_l = torch.log(r_effs / torch.sqrt((py - perp_c) ** 2 + (b_low + d_if) ** 2).clamp_min(1e-12))
        f_r = torch.log(r_effs / torch.sqrt((py - perp_c) ** 2 + (b_high + d_if) ** 2).clamp_min(1e-12))
        f_b = torch.log(r_effs / torch.sqrt((y0 - perp_c) ** 2 + (dist_plane + d_if) ** 2).clamp_min(1e-12))
        f_t = torch.log(r_effs / torch.sqrt((y1 - perp_c) ** 2 + (dist_plane + d_if) ** 2).clamp_min(1e-12))
    return f_img - _coons_boundary(u, v, f_l, f_r, f_b, f_t, fc_img)


class ExactInterfaceCablePINN(BasePINNModel):
    """PINN exacta para cables subterráneos concéntricos (``M1_EXACT`` cuando aplica).

    Garantiza analíticamente:
    1. Continuidad de temperatura :math:`[T] = 0` en todas las interfaces circulares
       mediante expansión armónica precondicionada en norma Sobolev ``1/(1+k)^2``.
    2. Mezcla Shepard log-radial armónica en suelo y condición Dirichlet exacta en fronteras.
    """

    model_kind = "exact_cable_interface"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str = "M1_EXACT",
        width: int = 32,
        depth: int = 3,
        activation: str = "tanh",
        input_normalization: str | None = None,
        trace_parameterization: str = "standard",
        soil_envelope_gain: float = 1.0,
        harmonics: int = 8,
        **_extra: object,
    ) -> None:
        if not problem.supports_exact_cable_interfaces:
            raise ValueError("ExactInterfaceCablePINN requiere un problema de cables con dominio rectangular único.")
        super().__init__(
            problem=problem,
            architecture=architecture,
            width=width,
            depth=depth,
            activation=activation,
            partition="region",
            formulation="strong",
            input_normalization=input_normalization or "region_coordinates",
        )
        self.trace_parameterization = str(trace_parameterization)
        self.soil_envelope_gain = float(soil_envelope_gain)
        self.harmonics = int(harmonics)
        self._side_owners = _side_owner_regions(problem)
        shell_ids = {layer.region_id for cable in problem.cable_layout for layer in cable.layers}
        self._soil_region_ids: tuple[int, ...] = tuple(r.id for r in problem.regions if r.id not in shell_ids)
        self._multi_soil: bool = len(self._soil_region_ids) > 1
        self._has_natural_bcs: bool = any(
            cond["type"] in ("neumann", "robin") for cond in problem.doc["boundaries"].values()
        )
        self._all_unique_natural_owners: bool = all(
            len(self._side_owners.get(s, ())) == 1
            for s, cond in problem.doc["boundaries"].items()
            if cond["type"] in ("neumann", "robin")
        )
        self._use_hard_natural_bcs: bool = not (
            self._multi_soil and self._has_natural_bcs and not self._all_unique_natural_owners
        )
        self.exact_boundary = bool(self._use_hard_natural_bcs)
        self.exact_constraints = bool(self._use_hard_natural_bcs)
        self.power_scale_factor: torch.Tensor | float = 1.0

        x0, x1, y0, y1 = problem.bounds
        dx_dom = max(x1 - x0, 1e-12)
        dy_dom = max(y1 - y0, 1e-12)
        self._soil_cusp_planes: tuple[tuple[int, float, float], ...] = tuple(
            (int(ax), float(pos), 1.0 / (dx_dom if int(ax) == 0 else dy_dom))
            for ax, pos in zip(problem._ls_plane_axes, problem._ls_plane_pos)
        )
        self._region_plane_signs: dict[tuple[int, int], float] = {}
        if self._multi_soil:
            for rid in self._soil_region_ids:
                r_bounds = getattr(problem.regions[rid].shape, "bounds", problem.bounds)
                for p_idx, (ax, pos, _) in enumerate(self._soil_cusp_planes):
                    r_min, r_max = (
                        (float(r_bounds[0]), float(r_bounds[1]))
                        if ax == 0
                        else (float(r_bounds[2]), float(r_bounds[3]))
                    )
                    if r_min >= pos - 1e-9:
                        self._region_plane_signs[(rid, p_idx)] = 1.0
                    elif r_max <= pos + 1e-9:
                        self._region_plane_signs[(rid, p_idx)] = -1.0
                    else:
                        self._region_plane_signs[(rid, p_idx)] = 0.0
        self._soil_amplitude: float = (
            max(float(problem.amplitude(problem.regions[rid], "region")) for rid in self._soil_region_ids)
            if self._soil_region_ids
            else float(problem.T_scale)
        )

        self.networks = nn.ModuleList()
        for region in problem.regions:
            if self._multi_soil and region.id not in shell_ids:
                self.networks.append(nn.Identity())
            else:
                in_features = problem.input_size(region, "region")
                self.networks.append(build_mlp(in_features, self.width, self.depth, 1, self.activation))
        if self._multi_soil:
            soil_in = 2 + len(problem.source_disks) + len(self._soil_cusp_planes) * (1 + len(problem.cable_layout))
            self.soil_network: nn.Module | None = build_mlp(soil_in, self.width, self.depth, 1, self.activation)
            last_soil = self.soil_network[-1]
            if isinstance(last_soil, nn.Linear):
                with torch.no_grad():
                    last_soil.weight.mul_(0.05)
                    last_soil.bias.zero_()
        else:
            self.soil_network = None

        # Precomputar metadatos geométricos y de trazas por capa y cable
        self._layer_by_region: dict[int, CableLayer] = {}
        self._layer_meta: dict[int, tuple[tuple[float, float], float, float, int, int, float]] = {}
        self._trace_index_by_key: dict[tuple[int, int], int] = {}
        n_traces = 0
        for cable in problem.cable_layout:
            for l_idx, layer in enumerate(cable.layers):
                self._layer_by_region[layer.region_id] = layer
                t_out_idx = n_traces
                self._trace_index_by_key[(cable.index, l_idx)] = t_out_idx
                t_in_idx = -1 if l_idx == 0 else self._trace_index_by_key[(cable.index, l_idx - 1)]
                r_in = float(layer.inner_radius)
                r_out = max(float(layer.outer_radius), 1e-12)
                log_ratio = math.log(max(r_out / max(r_in, 1e-12), 1.000001)) if r_in > 0.0 else 0.0
                self._layer_meta[layer.region_id] = (
                    (float(layer.center[0]), float(layer.center[1])),
                    r_in,
                    r_out,
                    t_in_idx,
                    t_out_idx,
                    log_ratio,
                )
                n_traces += 1

        n_coeffs = 1 + 2 * self.harmonics
        self.trace_scale = max(
            [problem.T_scale, *(problem.amplitude(r, "region") for r in problem.regions if r.kind != "soil")]
        )

        # Precondicionamiento Sobolev 1/(1+k)^2 para modos angulares m >= 1
        ang_mode_w: list[float] = []
        for k in range(1, self.harmonics + 1):
            wk = 1.0 / ((1 + k) ** 2)
            ang_mode_w.extend([wk, wk])
        self._ang_mode_weights_tuple: tuple[float, ...] = tuple(ang_mode_w)
        self._n_traces = n_traces
        self._geom_cache: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}

        x0, x1, y0, y1 = problem.bounds
        self._dom_span = max(x1 - x0, y1 - y0, 1e-12)
        cab_centers: list[tuple[float, float]] = []
        cab_radii: list[float] = []
        cab_r_blends: list[float] = []
        cab_log_span: list[float] = []
        cab_outer_idx: list[int] = []
        cab_powers: list[float] = []
        cab_k_soils: list[float] = []
        cable_trace_seqs: list[tuple[int, ...]] = []

        t_scales = [self.trace_scale] * n_traces
        cj_deltas = [0.0] * n_traces
        ang_scales = [self.trace_scale] * n_traces

        for cable in problem.cable_layout:
            cx, cy = float(cable.center[0]), float(cable.center[1])
            r_cab = max(float(cable.radius), 1e-12)
            edge_d = min(cx - x0, x1 - cx, cy - y0, y1 - cy)
            other_surf = [
                math.hypot(cx - oc.center[0], cy - oc.center[1]) - float(oc.radius)
                for oc in problem.cable_layout
                if oc.index != cable.index
            ]
            min_other = min(other_surf) if other_surf else float("inf")
            r_blend = max(min(0.9 * edge_d, 0.9 * min_other), 1.05 * r_cab)
            max_corner = max(math.hypot(px - cx, py - cy) for px in (x0, x1) for py in (y0, y1))
            eff_ro = max(max_corner, 2.0 * r_cab)

            p_c = float(problem._cable_power_abs.get(cable.index, 0.0))
            probe_y = cy + 1.05 * r_cab
            if probe_y > y1 - 1e-9:
                probe_y = max(y0 + 1e-9, cy - 1.05 * r_cab)
            probe = np.array([[min(max(cx, x0 + 1e-9), x1 - 1e-9), probe_y]], dtype=float)
            owner_id = int(problem.owner_index(probe)[0])
            if owner_id < 0 or owner_id >= len(problem.regions) or problem.regions[owner_id].kind != "soil":
                soil_fallback = next(
                    (
                        (px, py, int(oid))
                        for px, py in (
                            (cx, cy - 1.05 * r_cab),
                            (cx + 1.05 * r_cab, cy),
                            (cx - 1.05 * r_cab, cy),
                        )
                        if x0 < px < x1 and y0 < py < y1
                        for oid in (int(problem.owner_index(np.array([[px, py]], dtype=float))[0]),)
                        if 0 <= oid < len(problem.regions) and problem.regions[oid].kind == "soil"
                    ),
                    None,
                )
                if soil_fallback is not None:
                    probe = np.array([[soil_fallback[0], soil_fallback[1]]], dtype=float)
                    owner_id = soil_fallback[2]
                elif owner_id < 0 or owner_id >= len(problem.regions):
                    owner_id = 0
            soil_reg = problem.regions[owner_id]
            k_soil = max(float(soil_reg.conductivity_spec.evaluate_numpy(probe[:, 0], probe[:, 1])[0]), 1e-12)

            cab_centers.append((cx, cy))
            cab_radii.append(r_cab)
            cab_r_blends.append(r_blend)
            cab_log_span.append(max(math.log(eff_ro / r_cab), 1e-6))
            cab_outer_idx.append(self._trace_index_by_key[(cable.index, len(cable.layers) - 1)])
            cab_powers.append(p_c)
            cab_k_soils.append(k_soil)
            cable_trace_seqs.append(
                tuple(self._trace_index_by_key[(cable.index, l_i)] for l_i in range(len(cable.layers)))
            )

            enclosed_p = [0.0] * len(cable.layers)
            acc_p = 0.0
            for l_i, layer in enumerate(cable.layers):
                acc_p += abs(float(problem.region_power[layer.region_id]))
                enclosed_p[l_i] = acc_p

            n_layers = len(cable.layers)
            for l_i in range(n_layers - 1, -1, -1):
                layer = cable.layers[l_i]
                t_idx = self._trace_index_by_key[(cable.index, l_i)]
                k_l = max(float(problem.k_ref[layer.region_id]), 1e-12)
                r_in_l = float(layer.inner_radius)
                r_out_l = max(float(layer.outer_radius), 1e-12)
                dr_l = max(r_out_l - r_in_l, 1e-12)
                flux_scale = p_c / (2.0 * math.pi * r_out_l)
                if l_i == n_layers - 1:
                    t_scales[t_idx] = self.trace_scale
                    ang_scales[t_idx] = min(
                        self.trace_scale,
                        max(flux_scale * dr_l / max(k_l, 1.0), 1e-3 * self.trace_scale),
                    )
                else:
                    next_layer = cable.layers[l_i + 1]
                    dr_next = max(float(next_layer.outer_radius) - float(next_layer.inner_radius), 1e-12)
                    k_next = max(float(problem.k_ref[next_layer.region_id]), 1e-12)
                    ang_scales[t_idx] = min(
                        self.trace_scale,
                        max(flux_scale * min(dr_l, dr_next) / max(k_l, k_next), 1e-5 * self.trace_scale),
                    )
                if l_i > 0 and r_in_l > 0.0:
                    dt_l = (enclosed_p[l_i] / (2.0 * math.pi * k_l)) * math.log(r_out_l / max(r_in_l, 1e-12))
                    t_in_idx = self._trace_index_by_key[(cable.index, l_i - 1)]
                    cj_deltas[t_in_idx] = dt_l
                    t_scales[t_in_idx] = max(dt_l, 1e-4 * self.trace_scale)

                last = self.networks[layer.region_id][-1]
                if isinstance(last, nn.Linear):
                    with torch.no_grad():
                        last.weight.mul_(0.05)
                        if layer.inner_radius == 0.0:
                            amp_l = max(float(problem.amplitude(problem.regions[layer.region_id], "region")), 1e-12)
                            dt_parab = enclosed_p[l_i] / (4.0 * math.pi * k_l)
                            last.bias.fill_(float(dt_parab / amp_l))

        for region in problem.regions:
            if region.id not in self._layer_by_region:
                net = self.networks[region.id]
                if isinstance(net, nn.Sequential) and len(net) > 0:
                    last = net[-1]
                    if isinstance(last, nn.Linear):
                        with torch.no_grad():
                            last.weight.mul_(0.05)

        n_cab = len(cab_centers)
        dx_dom = max(x1 - x0, 1e-12)
        dy_dom = max(y1 - y0, 1e-12)
        c_arr = torch.tensor(cab_centers, dtype=torch.float64)
        r_arr = torch.tensor(cab_radii, dtype=torch.float64).unsqueeze(0)
        ls_arr = torch.tensor(cab_log_span, dtype=torch.float64).unsqueeze(0)
        r_effs_arr = r_arr * torch.exp(ls_arr)
        corners_arr = torch.tensor([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=torch.float64)
        fc_arr = torch.log(
            r_effs_arr / torch.linalg.vector_norm(corners_arr[:, None, :] - c_arr.unsqueeze(0), dim=2).clamp_min(1e-12)
        )
        px_c = c_arr[:, 0:1]
        py_c = c_arr[:, 1:2]
        u_c = (px_c - x0) / dx_dom
        v_c = (py_c - y0) / dy_dom
        f_l_c = torch.log(
            r_effs_arr
            / torch.linalg.vector_norm(
                torch.cat([torch.full_like(px_c, x0), py_c], dim=1)[:, None, :] - c_arr.unsqueeze(0), dim=2
            ).clamp_min(1e-12)
        )
        f_r_c = torch.log(
            r_effs_arr
            / torch.linalg.vector_norm(
                torch.cat([torch.full_like(px_c, x1), py_c], dim=1)[:, None, :] - c_arr.unsqueeze(0), dim=2
            ).clamp_min(1e-12)
        )
        f_b_c = torch.log(
            r_effs_arr
            / torch.linalg.vector_norm(
                torch.cat([px_c, torch.full_like(py_c, y0)], dim=1)[:, None, :] - c_arr.unsqueeze(0), dim=2
            ).clamp_min(1e-12)
        )
        f_t_c = torch.log(
            r_effs_arr
            / torch.linalg.vector_norm(
                torch.cat([px_c, torch.full_like(py_c, y1)], dim=1)[:, None, :] - c_arr.unsqueeze(0), dim=2
            ).clamp_min(1e-12)
        )
        b_coons_cc = _coons_boundary(u_c, v_c, f_l_c, f_r_c, f_b_c, f_t_c, fc_arr)
        r_cc = torch.linalg.vector_norm(c_arr[:, None, :] - c_arr.unsqueeze(0), dim=2).clamp_min(r_arr)
        f_cc = torch.log(r_effs_arr / r_cc)
        w_cc = (f_cc - b_coons_cc) / (ls_arr - b_coons_cc).clamp_min(1e-6)
        w_cc.fill_diagonal_(1.0)
        diag_b = torch.diagonal(b_coons_cc)
        alphas = [
            (cab_powers[c] / (2.0 * math.pi * cab_k_soils[c]))
            * max(float(cab_log_span[c] - diag_b[c].item()), 1e-6)
            for c in range(n_cab)
        ]
        cj_outer = (w_cc @ torch.tensor(alphas, dtype=torch.float64)).tolist()
        cj_outer_init = list(cj_outer)

        self._strat_img_cfg: tuple[int, float, tuple[float, ...], tuple[float, ...]] | None = None
        if self._multi_soil and len(self._soil_region_ids) == 2 and len(self._soil_cusp_planes) == 1 and n_cab > 0:
            img_axis, img_pos, _ = self._soil_cusp_planes[0]
            rid_pos = next((rid for rid in self._soil_region_ids if self._region_plane_signs.get((rid, 0), 0.0) > 0.0), None)
            rid_neg = next((rid for rid in self._soil_region_ids if self._region_plane_signs.get((rid, 0), 0.0) < 0.0), None)
            if rid_pos is not None and rid_neg is not None:
                strat_amps: list[float] = []
                strat_d_ifs: list[float] = []
                for c_idx in range(n_cab):
                    cx_c, cy_c = cab_centers[c_idx]
                    c_coord = cx_c if img_axis == 0 else cy_c
                    cab_side = 1.0 if c_coord >= img_pos else -1.0
                    other_rid = rid_neg if cab_side > 0.0 else rid_pos
                    other_reg = problem.regions[other_rid]
                    ob0, ob1, ob2, ob3 = getattr(other_reg.shape, "bounds", problem.bounds)
                    eps_p = min(0.05 * ((ob1 - ob0) if img_axis == 0 else (ob3 - ob2)), max(cab_radii[c_idx], 1e-3))
                    px_o = (img_pos - cab_side * eps_p) if img_axis == 0 else min(max(cx_c, ob0 + 1e-6), ob1 - 1e-6)
                    py_o = min(max(cy_c, ob2 + 1e-6), ob3 - 1e-6) if img_axis == 0 else (img_pos - cab_side * eps_p)
                    if img_axis == 0:
                        px_o = min(max(px_o, ob0 + 1e-9), ob1 - 1e-9)
                    else:
                        py_o = min(max(py_o, ob2 + 1e-9), ob3 - 1e-9)
                    k2 = max(
                        float(other_reg.conductivity_spec.evaluate_numpy(np.array([px_o]), np.array([py_o]))[0]),
                        1e-12,
                    )
                    k1 = cab_k_soils[c_idx]
                    gamma = (k1 - k2) / max(k1 + k2, 1e-12)
                    strat_amps.append((cab_powers[c_idx] / (2.0 * math.pi * k1)) * gamma)
                    strat_d_ifs.append(abs(c_coord - img_pos))

                perp_c = (c_arr[:, 1] if img_axis == 0 else c_arr[:, 0]).unsqueeze(0)
                d_if_arr = torch.tensor(strat_d_ifs, dtype=torch.float64).unsqueeze(0)
                c_perp = corners_arr[:, 1:2] if img_axis == 0 else corners_arr[:, 0:1]
                c_dist = (corners_arr[:, 0:1] if img_axis == 0 else corners_arr[:, 1:2]).sub(img_pos).abs()
                fc_img_arr = torch.log(
                    r_effs_arr / torch.sqrt((c_perp - perp_c) ** 2 + (c_dist + d_if_arr) ** 2).clamp_min(1e-12)
                )
                dist_cc = (px_c if img_axis == 0 else py_c).sub(img_pos).abs()
                h_img_cc = _stratified_image_h(
                    px_c,
                    py_c,
                    dist_cc,
                    u_c,
                    v_c,
                    problem.bounds,
                    img_axis,
                    img_pos,
                    perp_c,
                    d_if_arr,
                    r_effs_arr,
                    fc_img_arr,
                )
                delta_strat = (h_img_cc @ torch.tensor(strat_amps, dtype=torch.float64)).tolist()
                for c_idx in range(n_cab):
                    cj_outer_init[c_idx] += float(delta_strat[c_idx])
                self._strat_img_cfg = (img_axis, img_pos, tuple(strat_amps), tuple(strat_d_ifs))

        for c_idx, t_outer_idx in enumerate(cab_outer_idx):
            cj_deltas[t_outer_idx] = float(cj_outer_init[c_idx])

        self.trace_coefficients = nn.Parameter(torch.zeros((n_traces, n_coeffs), dtype=torch.float32))
        self._cable_centers: tuple[tuple[float, float], ...] = tuple(cab_centers)
        self._cable_radii: tuple[float, ...] = tuple(cab_radii)
        self._cable_r_blends: tuple[float, ...] = tuple(cab_r_blends)
        self._cable_log_span: tuple[float, ...] = tuple(cab_log_span)
        self._cable_outer_idx: tuple[int, ...] = tuple(cab_outer_idx)
        self._cable_trace_seqs: tuple[tuple[int, ...], ...] = tuple(cable_trace_seqs)
        self._w_cc_list: list[list[float]] = w_cc.tolist()
        self._alphas_tuple: tuple[float, ...] = tuple(alphas)
        self._cj_outer_tuple: tuple[float, ...] = tuple(float(v) for v in cj_outer)
        self._t_scales_tuple: tuple[float, ...] = tuple(t_scales)
        self._cj_deltas_tuple: tuple[float, ...] = tuple(cj_deltas)
        self._ang_scales_tuple: tuple[float, ...] = tuple(ang_scales)

    def _get_geom_cache(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (device, dtype)
        cached = self._geom_cache.get(key)
        if cached is not None:
            return cached
        x0, x1, y0, y1 = self.problem.bounds
        centers = torch.tensor(self._cable_centers, device=device, dtype=dtype).unsqueeze(0)
        radii = torch.tensor(self._cable_radii, device=device, dtype=dtype).unsqueeze(0)
        r_blends = torch.tensor(self._cable_r_blends, device=device, dtype=dtype).unsqueeze(0)
        log_span = torch.tensor(self._cable_log_span, device=device, dtype=dtype).unsqueeze(0)
        r_effs = radii * torch.exp(log_span)
        corners_xy = torch.tensor([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], device=device, dtype=dtype)
        fc = torch.log(
            r_effs / torch.linalg.vector_norm(corners_xy[:, None, :] - centers, dim=2).clamp_min(1e-12)
        )
        cached = {
            "centers": centers,
            "radii": radii,
            "log_span": log_span,
            "r_effs": r_effs,
            "inv_log_blend": 1.0 / torch.log(r_blends / radii).clamp_min(1e-6),
            "fc": fc,
            "outer_idx": torch.as_tensor(self._cable_outer_idx, dtype=torch.long, device=device),
            "w_cc": torch.tensor(self._w_cc_list, device=device, dtype=dtype),
            "alphas": torch.tensor(self._alphas_tuple, device=device, dtype=dtype).unsqueeze(0),
            "cj_outer_t": torch.tensor(self._cj_outer_tuple, device=device, dtype=dtype).unsqueeze(0),
            "t_scales": torch.tensor(self._t_scales_tuple, device=device, dtype=dtype).unsqueeze(1),
            "cj_deltas": torch.tensor(self._cj_deltas_tuple, device=device, dtype=dtype).unsqueeze(1),
            "ang_scales": torch.tensor(self._ang_scales_tuple, device=device, dtype=dtype).unsqueeze(1),
            "ang_mode_w": torch.tensor(self._ang_mode_weights_tuple, device=device, dtype=dtype).unsqueeze(0),
        }
        if self._strat_img_cfg is not None:
            img_axis, img_pos, strat_amps, strat_d_ifs = self._strat_img_cfg
            perp_c = (centers[:, :, 1] if img_axis == 0 else centers[:, :, 0])
            d_if_t = torch.tensor(strat_d_ifs, device=device, dtype=dtype).unsqueeze(0)
            c_perp = corners_xy[:, 1:2] if img_axis == 0 else corners_xy[:, 0:1]
            c_dist = (corners_xy[:, 0:1] if img_axis == 0 else corners_xy[:, 1:2]).sub(img_pos).abs()
            fc_img = torch.log(
                r_effs / torch.sqrt((c_perp - perp_c) ** 2 + (c_dist + d_if_t) ** 2).clamp_min(1e-12)
            )
            cached["strat_A"] = torch.tensor(strat_amps, device=device, dtype=dtype).unsqueeze(0)
            cached["strat_d_if"] = d_if_t
            cached["strat_perp_c"] = perp_c
            cached["strat_fc_img"] = fc_img
        self._geom_cache[key] = cached
        return cached

    def _scale_power_term(self, tensor: torch.Tensor) -> torch.Tensor:
        pf = self.power_scale_factor
        if isinstance(pf, (int, float)) and pf == 1.0:
            return tensor
        if isinstance(pf, torch.Tensor):
            return tensor * pf.to(device=tensor.device, dtype=tensor.dtype)
        return tensor * float(pf)

    def _effective_traces(self, c: dict[str, torch.Tensor]) -> torch.Tensor:
        tc = self.trace_coefficients.to(dtype=c["t_scales"].dtype, device=c["t_scales"].device)
        iso_raw = tc[:, 0:1] * c["t_scales"] + self._scale_power_term(c["cj_deltas"])
        iso_rows: list[torch.Tensor | None] = [None] * self._n_traces
        for trace_seq in self._cable_trace_seqs:
            cur = iso_raw[trace_seq[-1]:trace_seq[-1] + 1]
            iso_rows[trace_seq[-1]] = cur
            for t_idx in range(len(trace_seq) - 2, -1, -1):
                idx = trace_seq[t_idx]
                cur = cur + iso_raw[idx:idx + 1]
                iso_rows[idx] = cur
        iso_eff = torch.cat([row for row in iso_rows if row is not None], dim=0)
        ang_eff = tc[:, 1:] * c["ang_scales"] * c["ang_mode_w"]
        return torch.cat([iso_eff, ang_eff], dim=1)

    def _trace_temperature_eff(
        self,
        eff_coeff: torch.Tensor,
        xy: torch.Tensor,
        center: tuple[float, float],
        radius: float,
        polynomial: bool,
    ) -> torch.Tensor:
        if polynomial:
            basis = _harmonic_trace_basis(xy, center, radius, self.harmonics)
        else:
            basis = _angular_trace_basis(xy, center, self.harmonics)
        return self.problem.T_ref + (basis @ eff_coeff.reshape(-1, 1))

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        amplitude = self.problem.amplitude(region, "region")
        c = self._get_geom_cache(xy.device, xy.dtype)
        eff_all = self._effective_traces(c)

        if region.id in self._layer_meta:
            features = self.input_coordinates(region, xy)
            raw = self.networks[region.id](features)
            center_tup, r_in, r_out, inner_trace_idx, outer_trace_idx, log_ratio = self._layer_meta[region.id]
            center = xy.new_tensor(center_tup)

            t_out = self._trace_temperature_eff(
                eff_all[outer_trace_idx], xy, center_tup, r_out, polynomial=(r_in == 0.0)
            )
            if r_in == 0.0:
                r2 = ((xy[:, :2] - center) ** 2).sum(dim=1, keepdim=True)
                bubble = 1.0 - r2 / (r_out * r_out)
                return t_out + amplitude * bubble * raw, None

            r = torch.linalg.vector_norm(xy[:, :2] - center, dim=1, keepdim=True).clamp_min(1e-12)
            t_in = self._trace_temperature_eff(
                eff_all[inner_trace_idx],
                xy,
                center_tup,
                r_in if self.trace_parameterization == "fourier" else r_out,
                polynomial=False,
            )
            frac = torch.log(r / r_in) / log_ratio
            base = (1.0 - frac) * t_in + frac * t_out
            bubble = 4.0 * frac * (1.0 - frac)
            return base + amplitude * bubble * raw, None

        centers = c["centers"]
        radii = c["radii"]
        log_span = c["log_span"]
        r_effs = c["r_effs"]
        fc = c["fc"]
        eff_outer = eff_all.index_select(0, c["outer_idx"])

        # Región de suelo circundante: acopla exacto a cada superficie externa de cable y bordes externos
        x0, x1, y0, y1 = self.problem.bounds
        dx_dom = max(x1 - x0, 1e-12)
        dy_dom = max(y1 - y0, 1e-12)

        def _soil_dirichlet_base(pts: torch.Tensor) -> torch.Tensor:
            if self._multi_soil and self.soil_network is not None:
                raw_pts = self.soil_network(self._soil_features(pts, region))
            else:
                feats = self.input_coordinates(region, pts)
                raw_pts = self.networks[region.id](feats)
            g_d, d_d = _boundary_lift_and_distance(self.problem, pts)
            diff = pts[:, None, :2] - centers
            r_all = torch.linalg.vector_norm(diff, dim=2).clamp_min(1e-12)
            f_xy = torch.log(r_effs / r_all)
            eta = (1.0 - f_xy / log_span).clamp_min(0.0)
            basis = _angular_trace_basis_batched(diff, r_all, self.harmonics)
            cable_temps = self.problem.T_ref + torch.einsum("nch,ch->nc", basis, eff_outer)

            # Interpolación transfinita de Coons (Gordon & Hall, 1973) del potencial log-radial:
            # anula exactamente en bordes externos manteniendo suavidad armónica en el interior
            n_pts = len(pts)
            px = pts[:, 0:1]
            py = pts[:, 1:2]
            u = (px - x0) / dx_dom
            v = (py - y0) / dy_dom
            edges_xy = torch.cat(
                [
                    torch.cat([torch.full_like(px, x0), py], dim=1),
                    torch.cat([torch.full_like(px, x1), py], dim=1),
                    torch.cat([px, torch.full_like(py, y0)], dim=1),
                    torch.cat([px, torch.full_like(py, y1)], dim=1),
                ],
                dim=0,
            )
            f_edges = torch.log(
                r_effs / torch.linalg.vector_norm(edges_xy[:, None, :] - centers, dim=2).clamp_min(1e-12)
            )
            f_l = f_edges[0:n_pts]
            f_r = f_edges[n_pts:2 * n_pts]
            f_b = f_edges[2 * n_pts:3 * n_pts]
            f_t = f_edges[3 * n_pts:4 * n_pts]
            b_coons = _coons_boundary(u, v, f_l, f_r, f_b, f_t, fc)
            w_coons = (f_xy - b_coons) / (log_span - b_coons).clamp_min(1e-6)

            n_cab = eta.shape[1]
            g_other: torch.Tensor | None = None
            if n_cab == 1:
                base_pts = (1.0 - w_coons) * g_d + (w_coons * cable_temps).sum(dim=1, keepdim=True)
            else:
                s_env = _smootherstep(torch.log((r_all / radii).clamp_min(1.0)) * c["inv_log_blend"])
                prefix_s = [pts.new_ones((n_pts, 1))]
                for k in range(n_cab - 1):
                    prefix_s.append(prefix_s[-1] * s_env[:, k:k + 1])
                suffix_s = pts.new_ones((n_pts, 1))
                other_cols_s: list[torch.Tensor] = [suffix_s] * n_cab
                for k in range(n_cab - 1, -1, -1):
                    other_cols_s[k] = prefix_s[k] * suffix_s
                    suffix_s = suffix_s * s_env[:, k:k + 1]
                g_other = torch.cat(other_cols_s, dim=1)

                p_d = 1.0 - s_env
                p_other = (p_d.sum(dim=1, keepdim=True) - p_d).clamp_min(1e-6)
                diag_w = torch.diagonal(c["w_cc"]).unsqueeze(0)
                w_const = ((p_d @ c["w_cc"]) - p_d * diag_w) / p_other
                alphas_eff = self._scale_power_term(c["alphas"])
                cj_outer_eff = self._scale_power_term(c["cj_outer_t"])
                phi_soil = (alphas_eff * (g_other * w_coons + (1.0 - g_other) * w_const)).sum(dim=1, keepdim=True)
                delta_trace = cable_temps - (self.problem.T_ref + cj_outer_eff)
                base_pts = g_d + phi_soil + (
                    w_coons * g_other * (delta_trace + (self.problem.T_ref - g_d))
                ).sum(dim=1, keepdim=True)

            if self._strat_img_cfg is not None:
                img_axis, img_pos, _, _ = self._strat_img_cfg
                dist_plane = self._plane_distance(pts, region.id, 0, img_axis, img_pos)
                h_img = _stratified_image_h(
                    px,
                    py,
                    dist_plane,
                    u,
                    v,
                    self.problem.bounds,
                    img_axis,
                    img_pos,
                    c["strat_perp_c"],
                    c["strat_d_if"],
                    r_effs,
                    c["strat_fc_img"],
                )
                x_on_cab = centers + radii.unsqueeze(2) * (diff / r_all.unsqueeze(2))
                cab_x = x_on_cab[..., 0]
                cab_y = x_on_cab[..., 1]
                cab_dist = (cab_x if img_axis == 0 else cab_y).sub(img_pos).abs()
                h_img_cab = _stratified_image_h(
                    cab_x,
                    cab_y,
                    cab_dist,
                    (cab_x - x0) / dx_dom,
                    (cab_y - y0) / dy_dom,
                    self.problem.bounds,
                    img_axis,
                    img_pos,
                    c["strat_perp_c"],
                    c["strat_d_if"],
                    r_effs,
                    c["strat_fc_img"],
                )
                strat_a_eff = self._scale_power_term(c["strat_A"])
                img_corr = strat_a_eff * (h_img - w_coons * h_img_cab)
                if g_other is not None:
                    img_corr = img_corr * g_other
                base_pts = base_pts + img_corr.sum(dim=1, keepdim=True)

            cable_bubble = torch.tanh(eta).prod(dim=1, keepdim=True)
            amp_soil = self._soil_amplitude if self._multi_soil else amplitude
            return base_pts + amp_soil * d_d * cable_bubble * raw_pts

        if not self._use_hard_natural_bcs:
            return _soil_dirichlet_base(xy), None

        r_xy = torch.linalg.vector_norm(xy[:, None, :2] - centers, dim=2)
        cable_zero = (((r_xy - radii) / self._dom_span) ** 2).prod(dim=1, keepdim=True)

        temp = _apply_exact_natural_bcs(
            self.problem,
            region,
            xy,
            _soil_dirichlet_base,
            self._side_owners,
            interior_zero_factor=cable_zero,
        )
        return temp, None

    def _plane_distance(
        self,
        pts: torch.Tensor,
        region_id: int,
        plane_idx: int,
        axis: int,
        pos: float,
    ) -> torch.Tensor:
        raw = pts[:, axis:axis + 1] - pos
        side_sign = self._region_plane_signs.get((region_id, plane_idx), 0.0)
        if side_sign == 0.0:
            return torch.abs(raw)
        signed = side_sign * raw
        # Vecindad de la región y plano: lineal unilateral sin ambigüedad de subgradiente;
        # proyecciones externas ocasionales (p. ej. Hermite en bordes) conservan |raw| positivo.
        return torch.where(signed >= -1e-4, signed, torch.abs(raw))

    def _soil_features(self, pts: torch.Tensor, region: RegionSpec) -> torch.Tensor:
        parts = [
            self.problem.normalized_xy(pts, mode=self.input_normalization),
            *self.problem._source_distance_features(pts, self.problem.bounds),
        ]
        for p_idx, (axis, pos, inv_span) in enumerate(self._soil_cusp_planes):
            dist_plane = self._plane_distance(pts, region.id, p_idx, axis, pos)
            parts.append(dist_plane * inv_span)
            for (cx, cy), r_c in zip(self._cable_centers, self._cable_radii):
                d_if = max(abs((cx if axis == 0 else cy) - pos), r_c)
                proj_x, proj_y = (pos, cy) if axis == 0 else (cx, pos)
                r_loc = torch.sqrt((pts[:, 0:1] - proj_x) ** 2 + (pts[:, 1:2] - proj_y) ** 2 + d_if * d_if)
                parts.append(dist_plane / r_loc)
        return torch.cat(parts, dim=1)

    def subnetwork_map(self) -> dict[str, nn.Module]:
        if not self._multi_soil or self.soil_network is None:
            return super().subnetwork_map()
        mapping: dict[str, nn.Module] = {
            f"region:{self.problem.regions[rid].name}": self.networks[rid]
            for rid in sorted(self._layer_meta)
        }
        mapping["soil_shared"] = self.soil_network
        return mapping


class ExactBoundaryPINN(BasePINNModel):
    """Envoltorio exacto de fronteras Dirichlet sobre cualquier arquitectura base."""

    model_kind = "exact_boundary"
    exact_boundary = True

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str,
        base_model: BasePINNModel,
    ) -> None:
        super().__init__(
            problem=problem,
            architecture=architecture,
            width=base_model.width,
            depth=base_model.depth,
            activation=base_model.activation,
            partition=base_model.partition,
            formulation=base_model.formulation,
            input_normalization=base_model.input_normalization,
        )
        self.base_model = base_model
        self._side_owners = _side_owner_regions(problem)
        self._boundary_regions: set[int] = {rid for ids in self._side_owners.values() for rid in ids}
        self._has_natural_bcs = any(
            cond["type"] in ("neumann", "robin") for cond in problem.doc["boundaries"].values()
        )
        self._all_unique_natural_owners = all(
            len(self._side_owners.get(s, ())) == 1
            for s, cond in problem.doc["boundaries"].items()
            if cond["type"] in ("neumann", "robin")
        )
        is_globally_continuous = isinstance(base_model, (M0GlobalPINN, CuspRegionScaledPINN))
        self._use_hard_natural_bcs = not (
            is_globally_continuous
            and self._has_natural_bcs
            and (
                not self._all_unique_natural_owners
                or _has_unsafe_hard_natural_bcs(problem, base_model, self._side_owners)
            )
        )
        self.exact_boundary = bool(self._use_hard_natural_bcs)
        # Solo elimina pérdidas de interfaz cuando es dominio de región única (sin interfaces)
        self.exact_constraints = len(problem.regions) == 1 and bool(self._use_hard_natural_bcs)

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.exact_constraints and self.partition == "region" and region.id not in self._boundary_regions:
            return self.base_model.field(region, xy)
        q_out: list[torch.Tensor | None] = [None]

        def _dirichlet_exact(pts: torch.Tensor) -> torch.Tensor:
            g_d, d_d = _boundary_lift_and_distance(self.problem, pts)
            t_raw, q_raw = self.base_model.field(region, pts)
            if pts is xy:
                q_out[0] = q_raw
            return g_d + d_d * (t_raw - self.problem.T_ref)

        if not self._use_hard_natural_bcs:
            return _dirichlet_exact(xy), q_out[0]
        temp = _apply_exact_natural_bcs(self.problem, region, xy, _dirichlet_exact, self._side_owners)
        return temp, q_out[0]

    def subnetwork_map(self) -> dict[str, nn.Module]:
        return self.base_model.subnetwork_map()

    @property
    def offsets(self) -> nn.ParameterList | None:
        return getattr(self.base_model, "offsets", None)


def _has_unsafe_hard_natural_bcs(
    problem: ThermalProblem2D,
    base_model: BasePINNModel,
    side_owners: dict[str, tuple[int, ...]],
) -> bool:
    """Detecta esquinas Dirichlet-Robin incompatibles o zanjas multiescala extremas."""
    if problem.domain_shape != "rectangle":
        return False
    bounds = problem.doc["boundaries"]
    x0, x1, y0, y1 = problem.bounds
    corners = (
        ("bottom", "left", float(x0), float(y0)),
        ("bottom", "right", float(x1), float(y0)),
        ("top", "left", float(x0), float(y1)),
        ("top", "right", float(x1), float(y1)),
    )
    for s1, s2, cx_c, cy_c in corners:
        b1, b2 = bounds[s1], bounds[s2]
        if {b1["type"], b2["type"]} == {"dirichlet", "robin"}:
            d_bc = b1 if b1["type"] == "dirichlet" else b2
            r_bc = b1 if b1["type"] == "robin" else b2
            px = np.array([cx_c], dtype=float)
            py = np.array([cy_c], dtype=float)
            t_dir = float(evaluate_field_numpy(d_bc["value"], px, py)[0])
            t_inf = float(evaluate_field_numpy(r_bc["T_inf_C"], px, py)[0])
            if abs(t_dir - t_inf) > 0.5:
                return True
    if isinstance(base_model, CuspRegionScaledPINN) and problem.cable_layout:
        span = max(float(x1 - x0), float(y1 - y0), 1e-12)
        min_ed = min(
            min(
                float(c.center[0] - x0),
                float(x1 - c.center[0]),
                float(c.center[1] - y0),
                float(y1 - c.center[1]),
            )
            for c in problem.cable_layout
        )
        max_bi = 0.0
        for side, cond in bounds.items():
            if cond["type"] == "robin":
                owners = side_owners.get(side, ())
                k_side = min(problem.k_ref[rid] for rid in owners) if owners else min(problem.k_ref.values())
                max_bi = max(max_bi, float(cond.get("h_W_m2K", 0.0)) * span / max(float(k_side), 1e-12))
        if (span / max(min_ed, 1e-12)) > 8.0 and max_bi > 50.0:
            return True
    return False


class ExactCorrectorPINN(ExactBoundaryPINN):
    """Variante exacta orientada a familias continuas globales (``M0_EXACT``, ``CUSP_EXACT``, etc.)."""

    model_kind = "exact_corrector"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str,
        base_model: BasePINNModel,
    ) -> None:
        super().__init__(problem=problem, architecture=architecture, base_model=base_model)
        # Cuando base_model es global continuo escalar único (CUSP, CUSPR, M0), [T]=0 se satisface globalmente
        is_globally_continuous = architecture in ("CUSP_EXACT", "M0_EXACT")
        self._has_natural_bcs = any(
            cond["type"] in ("neumann", "robin") for cond in problem.doc["boundaries"].values()
        )
        self._all_unique_natural_owners = all(
            len(self._side_owners.get(s, ())) == 1
            for s, cond in problem.doc["boundaries"].items()
            if cond["type"] in ("neumann", "robin")
        )
        # Si un borde natural (Neumann/Robin) es compartido por regiones con distinta k,
        # la extensión de Hermite por región induciría [T] != 0 no entrenable; para familias
        # globalmente continuas se delega la imposición natural a PhysicsObjective (manteniendo
        # Dirichlet externo y [T]=0 exactos en el modelo funcional).
        self._use_hard_natural_bcs = not (
            is_globally_continuous
            and self._has_natural_bcs
            and (
                not self._all_unique_natural_owners
                or _has_unsafe_hard_natural_bcs(problem, base_model, self._side_owners)
            )
        )
        self.exact_boundary = bool(self._use_hard_natural_bcs)
        self.exact_constraints = bool(is_globally_continuous and self._use_hard_natural_bcs)
        if isinstance(base_model, CuspRegionScaledPINN) and getattr(base_model, "_is_single_annulus", False):
            last = base_model.networks[0][-1]
            if isinstance(last, nn.Linear):
                with torch.no_grad():
                    last.weight.mul_(0.05)

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(self.base_model, CuspRegionScaledPINN):
            def _dirichlet_exact_cuspr(pts: torch.Tensor) -> torch.Tensor:
                # Precondición geométrica compartida con CuspRegionScaledPINN: los cables deben
                # respetar edge_dist >= r_blend (= 1.05 * r_out) respecto a bordes Dirichlet (psi == 1 allí).
                g_d, d_d = _boundary_lift_and_distance(self.problem, pts)
                res, part, psi_pts = self.base_model.field_decomposed(pts)
                if psi_pts is not None:
                    return (
                        self.base_model.problem.T_ref
                        + (g_d - self.base_model.problem.T_ref) * psi_pts
                        + part
                        + d_d * res
                    )
                return g_d + part + d_d * res

            if not self._use_hard_natural_bcs:
                return _dirichlet_exact_cuspr(xy), None
            psi = self.base_model._cable_psi(xy) if self._has_natural_bcs else None
            temp = _apply_exact_natural_bcs(
                self.problem,
                region,
                xy,
                _dirichlet_exact_cuspr,
                self._side_owners,
                interior_zero_factor=psi,
            )
            return temp, None
        if not self._use_hard_natural_bcs:
            g_d, d_d = _boundary_lift_and_distance(self.problem, xy)
            t_raw, q_raw = self.base_model.field(region, xy)
            return g_d + d_d * (t_raw - self.problem.T_ref), q_raw
        return super().field(region, xy)

    def supports_batched_field(self) -> bool:
        return (
            isinstance(self.base_model, CuspRegionScaledPINN)
            and self.base_model.supports_batched_field()
            and self.base_model.partition == "global"
            and (self._all_unique_natural_owners or not self._use_hard_natural_bcs)
        )

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: tuple[tuple[RegionSpec, int, int], ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.supports_batched_field():
            return super().field_batched(xy, region_ids, region_slices=region_slices)
        del region_ids, region_slices
        if len(xy) == 0:
            return xy.new_zeros((0, 1)), None
        return self.field(self.problem.regions[0], xy)


def _build_m1_exact(
    problem: ThermalProblem2D,
    architecture: str = "M1_EXACT",
    width: int = 32,
    depth: int = 3,
    activation: str = "tanh",
    input_normalization: str | None = None,
    trace_parameterization: str = "standard",
    soil_envelope_gain: float = 1.0,
    **_extra: object,
) -> BasePINNModel:
    if problem.supports_exact_cable_interfaces:
        return ExactInterfaceCablePINN(
            problem=problem,
            architecture=architecture,
            width=width,
            depth=depth,
            activation=activation,
            input_normalization=input_normalization,
            trace_parameterization=trace_parameterization,
            soil_envelope_gain=soil_envelope_gain,
        )
    base = M1SubdomainPINN(
        problem=problem,
        architecture="M1",
        width=width,
        depth=depth,
        activation=activation,
        input_normalization=input_normalization,
    )
    return ExactBoundaryPINN(problem=problem, architecture=architecture, base_model=base)


ModelRegistry.register_entry(
    "M1_EXACT",
    ModelMetadata(
        name="M1_EXACT",
        family="exact_constraints",
        partition="region",
        formulation="strong",
        authors="Sheng & Yang (PFNN) + Carslaw & Jaeger / Boyd / Gordon & Hall / Sukumar & Srivastava",
        year=2025,
        doi="10.1016/j.jcp.2020.110085",
        summary=(
            "Imposición analítica exacta tanto de fronteras externas Dirichlet como de la "
            "continuidad de temperatura [T]=0 sobre cada interfaz circular concéntrica."
        ),
        modifications=(
            "Emplea trazas armónicas no singulares (z^k) precondicionadas en norma Sobolev "
            "1/(1+k)^2 (Boyd, 2001) en el núcleo conductor, interpolación log-radial armónica "
            "en coronas aislantes, interpolación transfinita de Coons (Gordon & Hall, 1973) y "
            "desacople Shepard log-radial en el suelo con inicialización Carslaw-Jaeger (1959) "
            "y evaluación vectorizada de cables y fronteras."
        ),
        supports_exact_constraints=True,
        supports_mixed_flux=False,
        tags=("exact-bc", "exact-interface", "subdomain"),
    ),
    _build_m1_exact,
)

for _arch, _cls, _authors, _doi, _desc in (
    ("M0_EXACT_BC", M0GlobalPINN, "McFall & Mahan / PFNN sobre M0", "10.1016/j.jcp.2020.110085", "M0 con fronteras Dirichlet impuestas exactamente por distancia normalizada."),
    ("M1_EXACT_BC", M1SubdomainPINN, "McFall & Mahan / PFNN sobre M1", "10.1016/j.jcp.2020.110085", "M1 con fronteras Dirichlet externas exactas y continuidad débil en interfaces."),
    ("DCSNN_EXACT_BC", DCSNNPINN, "Hu et al. + PFNN sobre DCSNN", "10.1016/j.jcp.2022.111576", "DCSNN con fronteras Dirichlet exactas."),
):
    ModelRegistry.register_entry(
        _arch,
        ModelMetadata(
            name=_arch,
            family="exact_boundary",
            partition="global" if _cls in (M0GlobalPINN, DCSNNPINN) else "region",
            formulation="strong",
            authors=_authors,
            year=2025,
            doi=_doi,
            summary=_desc,
            modifications="Envuelve la arquitectura base con elevación algebraica Dirichlet exact_boundary.",
            supports_exact_constraints=False,
            supports_mixed_flux=False,
            tags=("exact-bc",),
        ),
        lambda problem, architecture=_arch, width=32, depth=3, activation="tanh", input_normalization=None, _base_cls=_cls, **_kw: ExactBoundaryPINN(
            problem=problem,
            architecture=architecture,
            base_model=_base_cls(
                problem=problem,
                architecture=_base_cls.__name__,
                width=width,
                depth=depth,
                activation=activation,
                input_normalization=input_normalization,
            ),
        ),
    )

for _arch, _cls, _authors, _doi, _desc in (
    ("M0_EXACT", M0GlobalPINN, "Raissi / PFNN + Hermite-Shepard sobre M0", "10.1016/j.jcp.2020.110085", "M0 con fronteras Dirichlet, Neumann y Robin impuestas analíticamente."),
    (
        "CUSP_EXACT",
        CuspRegionScaledPINN,
        "Tseng et al. (CUSPR) + PFNN + Hermite-Shepard + Carslaw & Jaeger / Gordon & Hall",
        "10.1016/j.jcp.2023.112359",
        "CUSPR con continuidad global exacta [T]=0, base analítica particular y fronteras Dirichlet/Neumann/Robin exactas.",
    ),
    ("DCSNN_EXACT", DCSNNPINN, "Hu et al. + PFNN + Hermite-Shepard sobre DCSNN", "10.1016/j.jcp.2022.111576", "DCSNN con imposición exacta de fronteras Dirichlet, Neumann y Robin."),
    ("FBPINN_EXACT", FBPINNPINN, "Moseley et al. + PFNN + Hermite-Shepard sobre FBPINN", "10.1007/s10444-023-10065-9", "FBPINN envuelto con imposición exacta de bordes Dirichlet, Neumann y Robin."),
):
    _mods = (
        "Preserva la base particular analítica Carslaw-Jaeger/Coons sin multiplicarla por d_D, "
        "aplica la envolvente multiescala continua y atenúa las fronteras naturales dentro de cables "
        "vía interior_zero_factor=psi (Sheng & Yang, 2021; Sukumar & Srivastava, 2022; Tseng et al., 2023)."
        if _arch == "CUSP_EXACT"
        else "Combina la función trial exacta Dirichlet/Neumann/Robin con los bloques base de la arquitectura."
    )
    ModelRegistry.register_entry(
        _arch,
        ModelMetadata(
            name=_arch,
            family="exact_corrector",
            partition="region" if _cls is FBPINNPINN else "global",
            formulation="strong",
            authors=_authors,
            year=2025,
            doi=_doi,
            summary=_desc,
            modifications=_mods,
            supports_exact_constraints=_arch in ("CUSP_EXACT", "M0_EXACT"),
            supports_mixed_flux=False,
            tags=("exact-bc", "exact-corrector"),
        ),
        lambda problem, architecture=_arch, width=32, depth=3, activation="tanh", input_normalization=None, _base_cls=_cls, **_kw: ExactCorrectorPINN(
            problem=problem,
            architecture=architecture,
            base_model=_base_cls(
                problem=problem,
                architecture=_base_cls.__name__,
                width=width,
                depth=depth,
                activation=activation,
                input_normalization=input_normalization,
            ),
        ),
    )
