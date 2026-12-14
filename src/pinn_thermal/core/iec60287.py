"""Cálculo térmico analítico según IEC 60287-1-1 / IEC 60287-2-1 y homogeneización pareada.

Implementa las ecuaciones normativas de resistencia térmica interna por capas concéntricas,
resistencia térmica externa de Kennelly (imagen especular respecto del plano isotermo o
convectivo), calentamiento mutuo entre cables vecinos y corrección opcional por envolvente
rectangular de relleno/ducto, junto con la determinación acoplada de ampacidad con
``R(T) = R_20 * (1 + alpha_20 * (T_media - T_ref))``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from pinn_thermal.core.problem import ThermalProblem2D, load_problem


@dataclass(frozen=True)
class EquivalentSoilMetrics:
    """Conductividades equivalentes integradas sobre la región externa de zanja."""

    k_eq_arithmetic: float
    k_eq_harmonic: float
    k_native: float
    k_domain_arithmetic: float
    trench_bounds: tuple[float, float, float, float]
    sample_count: int


@dataclass(frozen=True)
class IEC60287ThermalResistances:
    """Desglose de resistencias térmicas [K·m/W] para el cable más solicitado."""

    cable_index: int
    T_core_peak_K_m_W: float
    T_core_mean_K_m_W: float
    T_internal_layers_K_m_W: float
    T4_self_K_m_W: float
    T4_mutual_K_m_W: float
    T4_backfill_K_m_W: float
    T_total_peak_K_m_W: float
    T_total_mean_K_m_W: float


@dataclass(frozen=True)
class IEC60287Result:
    """Resultado completo y trazable de una evaluación normativa IEC 60287."""

    mode: str
    k_soil_W_mK: float
    T_ambient_C: float
    Tmax_C: float
    Tmean_conductor_C: float
    current_A: float
    power_W_m: float
    T_limit_C: float | None
    resistances: IEC60287ThermalResistances
    converged: bool = True


def _default_trench_bounds(problem: ThermalProblem2D, margin_m: float = 1.0) -> tuple[float, float, float, float]:
    """Ventana física de influencia térmica alrededor del arreglo de cables."""
    x0, x1, y0, y1 = problem.bounds
    if not problem.cable_layout:
        return (x0, x1, y0, y1)
    xs = [c.center[0] for c in problem.cable_layout]
    ys = [c.center[1] for c in problem.cable_layout]
    tx0 = max(x0, min(xs) - margin_m)
    tx1 = min(x1, max(xs) + margin_m)
    ty0 = max(y0, min(ys) - margin_m)
    ty1 = min(y1, max(ys) + margin_m)
    return (tx0, tx1, ty0, ty1)


def compute_equivalent_soil_conductivity(
    problem: ThermalProblem2D | str,
    trench_bounds: tuple[float, float, float, float] | None = None,
    grid_n: int = 401,
) -> EquivalentSoilMetrics:
    """Calcula $k_{eq}$ (media aritmética por área) y $k_{harm}$ en $\\Omega_{\\text{zanja}}$."""
    prob = load_problem(problem)
    x0, x1, y0, y1 = prob.bounds
    tx0, tx1, ty0, ty1 = _default_trench_bounds(prob) if trench_bounds is None else trench_bounds

    # Malla centrada uniforme sobre la ventana de zanja excluyendo el interior de cables
    nx = max(int(grid_n), 51)
    ny = max(int(round(nx * (ty1 - ty0) / max(tx1 - tx0, 1e-12))), 51)
    xs = np.linspace(tx0 + 0.5 * (tx1 - tx0) / nx, tx1 - 0.5 * (tx1 - tx0) / nx, nx)
    ys = np.linspace(ty0 + 0.5 * (ty1 - ty0) / ny, ty1 - 0.5 * (ty1 - ty0) / ny, ny)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])

    shell_ids = {layer.region_id for c in prob.cable_layout for layer in c.layers}
    owners = prob.owner_index(pts)
    soil_mask = np.isin(owners, list(shell_ids), invert=True)
    soil_pts = pts[soil_mask]
    soil_owners = owners[soil_mask]

    k_vals = np.empty(len(soil_pts), dtype=np.float64)
    for reg in prob.regions:
        if reg.id in shell_ids:
            continue
        m = soil_owners == reg.id
        if np.any(m):
            k_vals[m] = reg.conductivity_spec.evaluate_numpy(soil_pts[m, 0], soil_pts[m, 1])

    k_arith = float(np.mean(k_vals))
    k_harm = float(1.0 / np.mean(1.0 / np.maximum(k_vals, 1e-12)))

    # Promedio del dominio completo como referencia secundaria
    dx_d, dy_d = (x1 - x0) / 161, (y1 - y0) / 161
    dxs = np.linspace(x0 + 0.5 * dx_d, x1 - 0.5 * dx_d, 161)
    dys = np.linspace(y0 + 0.5 * dy_d, y1 - 0.5 * dy_d, 161)
    dgx, dgy = np.meshgrid(dxs, dys)
    dpts = np.column_stack([dgx.ravel(), dgy.ravel()])
    downers = prob.owner_index(dpts)
    dmask = np.isin(downers, list(shell_ids), invert=True)
    dk_vals = np.empty(int(np.count_nonzero(dmask)), dtype=np.float64)
    dpts_s, downers_s = dpts[dmask], downers[dmask]
    for reg in prob.regions:
        if reg.id in shell_ids:
            continue
        m = downers_s == reg.id
        if np.any(m):
            dk_vals[m] = reg.conductivity_spec.evaluate_numpy(dpts_s[m, 0], dpts_s[m, 1])
    k_dom = float(np.mean(dk_vals))

    # Conductividad nativa de borde (esquina inferior izquierda)
    corner_owner = int(prob.owner_index(np.array([[x0 + 1e-3, y0 + 1e-3]]))[0])
    k_native = float(
        prob.regions[corner_owner].conductivity_spec.evaluate_numpy(
            np.array([x0 + 1e-3]), np.array([y0 + 1e-3])
        )[0]
    )

    return EquivalentSoilMetrics(
        k_eq_arithmetic=k_arith,
        k_eq_harmonic=k_harm,
        k_native=k_native,
        k_domain_arithmetic=k_dom,
        trench_bounds=(tx0, tx1, ty0, ty1),
        sample_count=int(len(soil_pts)),
    )


def homogenize_problem_2d(
    problem: ThermalProblem2D | str,
    k_hom_W_mK: float,
    new_id: str | None = None,
) -> ThermalProblem2D:
    """Construye una copia 2D del problema reemplazando todas las regiones de suelo por ``k_hom_W_mK``."""
    prob = load_problem(problem)
    doc = copy.deepcopy(prob.doc)
    doc["id"] = new_id or f"{prob.id}_hom_{k_hom_W_mK:.4f}"
    shell_ids = {layer.region_id for c in prob.cable_layout for layer in c.layers}
    soil_names = {prob.regions[idx].name for idx in range(len(prob.regions)) if idx not in shell_ids}
    for reg in doc["regions"]:
        if reg["id"] in soil_names:
            reg["conductivity"] = float(k_hom_W_mK)
    return ThermalProblem2D.from_json(doc)


def compute_exact_linear_2d_ampacity(
    Tmax_base_C: float,
    Tmean_base_C: float,
    power_base_W_m: float,
    T_amb_C: float = 20.0,
    T_limit_C: float = 90.0,
    R20_ohm_m: float = 1.93e-4,
    alpha20_1_K: float = 0.00393,
    T_ref_C: float = 20.0,
) -> tuple[float, float]:
    """Calcula la ampacidad exacta de un campo 2D lineal con frontera uniforme ``T_amb_C``."""
    r_th_max = (float(Tmax_base_C) - float(T_amb_C)) / float(power_base_W_m)
    r_th_mean = (float(Tmean_base_C) - float(T_amb_C)) / float(power_base_W_m)
    w_star = (float(T_limit_C) - float(T_amb_C)) / max(r_th_max, 1e-12)
    t_mean_star = float(T_amb_C) + w_star * r_th_mean
    r_elec_star = float(R20_ohm_m) * (1.0 + float(alpha20_1_K) * (t_mean_star - float(T_ref_C)))
    i_star = math.sqrt(max(w_star / max(r_elec_star, 1e-18), 0.0))
    return i_star, w_star


class IEC60287Solver:
    """Solucionador térmico analítico conforme a IEC 60287-1-1 e IEC 60287-2-1."""

    @staticmethod
    def _top_boundary_params(problem: ThermalProblem2D, k_soil: float) -> tuple[float, float]:
        """Devuelve ``(T_amb_C, conv_offset_m)`` desde el borde superior del dominio."""
        top = problem.doc["boundaries"]["top"]
        btype = top["type"]
        if btype == "dirichlet":
            return float(top["value"]), 0.0
        if btype == "robin":
            h = max(float(top["h_W_m2K"]), 1e-12)
            t_inf = float(top["T_inf_C"])
            return t_inf, float(k_soil) / h
        return float(problem.T_ref), 0.0

    def compute_resistances(
        self,
        problem: ThermalProblem2D | str,
        k_soil_W_mK: float | None = None,
        backfill_box: tuple[float, float, float, float] | None = None,
    ) -> tuple[IEC60287ThermalResistances, float, float]:
        """Calcula resistencias térmicas internas, de Kennelly y mutuas para todos los cables.

        ``backfill_box`` opcional: ``(width_m, height_m, k_backfill_W_mK, L_center_m)``.
        Devuelve ``(resistencias_peor_cable, T_amb_C, power_cable_W_m)``.
        """
        prob = load_problem(problem)
        if not prob.cable_layout:
            raise ValueError(f"El problema {prob.id!r} no contiene cables cilíndricos.")

        k_soil = float(k_soil_W_mK) if k_soil_W_mK is not None else compute_equivalent_soil_conductivity(prob).k_eq_arithmetic
        rho_soil = 1.0 / max(k_soil, 1e-12)
        t_amb, conv_off = self._top_boundary_params(prob, k_soil)
        _, _, _, y_top = prob.bounds

        # Potencia por cable en el JSON base
        cable_powers = [max(prob._cable_power_abs.get(c.index, 0.0), 1e-12) for c in prob.cable_layout]

        best_res: IEC60287ThermalResistances | None = None
        best_power = cable_powers[0]

        for c in prob.cable_layout:
            k_core = float(prob.k_ref[c.layers[0].region_id])
            t_core_peak = 1.0 / (4.0 * math.pi * k_core)
            t_core_mean = 1.0 / (8.0 * math.pi * k_core)

            t_layers = 0.0
            for layer in c.layers[1:]:
                k_l = float(prob.k_ref[layer.region_id])
                if layer.inner_radius > 0.0 and layer.outer_radius > layer.inner_radius:
                    t_layers += math.log(layer.outer_radius / layer.inner_radius) / (2.0 * math.pi * k_l)

            depth = max(y_top - c.center[1], c.radius * 1.001) + conv_off
            d_ext = 2.0 * c.radius
            u = max((2.0 * depth) / max(d_ext, 1e-12), 1.000001)
            t4_self = (rho_soil / (2.0 * math.pi)) * math.log(u + math.sqrt(max(u * u - 1.0, 0.0)))

            w_c = cable_powers[c.index]
            t4_mut = 0.0
            for q in prob.cable_layout:
                if q.index == c.index:
                    continue
                dx = c.center[0] - q.center[0]
                dy = c.center[1] - q.center[1]
                d_cq = max(math.hypot(dx, dy), 1e-12)
                y_q_img = 2.0 * (y_top + conv_off) - q.center[1]
                d_cq_img = math.hypot(dx, c.center[1] - y_q_img)
                t4_mut += (rho_soil / (2.0 * math.pi)) * (cable_powers[q.index] / w_c) * math.log(d_cq_img / d_cq)

            t4_bf = 0.0
            if backfill_box is not None:
                wb, hb, k_bf, l_b = backfill_box
                x_b, y_b = min(wb, hb), max(wb, hb)
                r_b = math.exp(
                    0.5 * (x_b / y_b) * (4.0 / math.pi - x_b / y_b) * math.log(1.0 + (y_b / x_b) ** 2)
                    + math.log(0.5 * x_b)
                )
                u_b = max((l_b + conv_off) / max(r_b, 1e-12), 1.000001)
                g_b = math.log(u_b + math.sqrt(max(u_b * u_b - 1.0, 0.0)))
                n_cables = len(prob.cable_layout)
                t4_bf = (n_cables * (rho_soil - 1.0 / max(k_bf, 1e-12)) / (2.0 * math.pi)) * g_b

            t_tot_peak = t_core_peak + t_layers + t4_self + t4_mut + t4_bf
            t_tot_mean = t_core_mean + t_layers + t4_self + t4_mut + t4_bf
            cand = IEC60287ThermalResistances(
                cable_index=c.index,
                T_core_peak_K_m_W=t_core_peak,
                T_core_mean_K_m_W=t_core_mean,
                T_internal_layers_K_m_W=t_layers,
                T4_self_K_m_W=t4_self,
                T4_mutual_K_m_W=t4_mut,
                T4_backfill_K_m_W=t4_bf,
                T_total_peak_K_m_W=t_tot_peak,
                T_total_mean_K_m_W=t_tot_mean,
            )
            if best_res is None or (cand.T_total_peak_K_m_W * w_c) > (best_res.T_total_peak_K_m_W * best_power):
                best_res = cand
                best_power = w_c

        assert best_res is not None
        return best_res, t_amb, best_power

    def solve_temperature_fixed_power(
        self,
        problem: ThermalProblem2D | str,
        k_soil_W_mK: float | None = None,
        backfill_box: tuple[float, float, float, float] | None = None,
    ) -> IEC60287Result:
        """Calcula ``Tmax`` según IEC 60287 a pérdidas prescritas iguales al JSON base."""
        prob = load_problem(problem)
        k_soil = float(k_soil_W_mK) if k_soil_W_mK is not None else compute_equivalent_soil_conductivity(prob).k_eq_arithmetic
        res, t_amb, w_c = self.compute_resistances(prob, k_soil_W_mK=k_soil, backfill_box=backfill_box)
        elec = prob.doc.get("metadata", {}).get("electrical", {})
        curr = float(elec.get("current_A", 0.0))
        t_max = t_amb + w_c * res.T_total_peak_K_m_W
        t_mean = t_amb + w_c * res.T_total_mean_K_m_W
        return IEC60287Result(
            mode="iec60287_fixed_power",
            k_soil_W_mK=k_soil,
            T_ambient_C=t_amb,
            Tmax_C=t_max,
            Tmean_conductor_C=t_mean,
            current_A=curr,
            power_W_m=w_c,
            T_limit_C=None,
            resistances=res,
        )

    def solve_ampacity(
        self,
        problem: ThermalProblem2D | str,
        T_limit_C: float = 90.0,
        k_soil_W_mK: float | None = None,
        R20_ohm_m: float | None = None,
        alpha20_1_K: float | None = None,
        T_ref_C: float = 20.0,
        W_d_W_m: float = 0.0,
        lambda1: float = 0.0,
        lambda2: float = 0.0,
        Y_s: float = 0.0,
        Y_p: float = 0.0,
        backfill_box: tuple[float, float, float, float] | None = None,
    ) -> IEC60287Result:
        """Determina la ampacidad analítica acoplada según IEC 60287-1-1 §4.1."""
        prob = load_problem(problem)
        k_soil = float(k_soil_W_mK) if k_soil_W_mK is not None else compute_equivalent_soil_conductivity(prob).k_eq_arithmetic
        res, t_amb, _ = self.compute_resistances(prob, k_soil_W_mK=k_soil, backfill_box=backfill_box)

        elec = prob.doc.get("metadata", {}).get("electrical", {})
        r20 = float(R20_ohm_m if R20_ohm_m is not None else elec.get("R20_ohm_m", 1.93e-4))
        alpha = float(alpha20_1_K if alpha20_1_K is not None else elec.get("alpha_1_K", 0.00393))

        # Resistencia externa total equivalente para pérdidas dieléctricas y de pantallas
        t_ext_equiv = res.T_total_peak_K_m_W
        w_allowed = (float(T_limit_C) - t_amb - float(W_d_W_m) * (0.5 * res.T_internal_layers_K_m_W + res.T4_self_K_m_W)) / max(
            t_ext_equiv, 1e-12
        )
        t_mean_cond = t_amb + w_allowed * res.T_total_mean_K_m_W
        r_dc_t = r20 * (1.0 + alpha * (t_mean_cond - float(T_ref_C)))
        r_ac_t = r_dc_t * (1.0 + float(Y_s) + float(Y_p))
        loss_factor = 1.0 + float(lambda1) + float(lambda2)
        i_max = math.sqrt(max(w_allowed / max(r_ac_t * loss_factor, 1e-18), 0.0))

        return IEC60287Result(
            mode="iec60287_ampacity",
            k_soil_W_mK=k_soil,
            T_ambient_C=t_amb,
            Tmax_C=float(T_limit_C),
            Tmean_conductor_C=t_mean_cond,
            current_A=i_max,
            power_W_m=w_allowed,
            T_limit_C=float(T_limit_C),
            resistances=res,
        )
