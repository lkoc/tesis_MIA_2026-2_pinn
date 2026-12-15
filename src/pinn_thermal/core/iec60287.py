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
        active_cables: int | None = None,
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
        cables_use = (
            sorted(prob.cable_layout, key=lambda c: c.center[0])[:active_cables]
            if (active_cables is not None and active_cables < len(prob.cable_layout))
            else list(prob.cable_layout)
        )
        cable_powers = {c.index: max(prob._cable_power_abs.get(c.index, 0.0), 1e-12) for c in cables_use}

        best_res: IEC60287ThermalResistances | None = None
        best_power = cable_powers[cables_use[0].index]

        for c in cables_use:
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
            for q in cables_use:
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
                n_cables = len(cables_use)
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

    def solve_coupled_temperature(
        self,
        problem: ThermalProblem2D | str,
        current_A: float,
        k_soil_W_mK: float | None = None,
        R20_ohm_m: float | None = None,
        alpha20_1_K: float | None = None,
        T_ref_C: float = 20.0,
        backfill_box: tuple[float, float, float, float] | None = None,
    ) -> IEC60287Result:
        """Calcula ``Tmax`` y ``Tmean`` en punto fijo acoplado ``R(T)`` para una corriente ``current_A``."""
        prob = load_problem(problem)
        k_soil = float(k_soil_W_mK) if k_soil_W_mK is not None else compute_equivalent_soil_conductivity(prob).k_eq_arithmetic
        res, t_amb, _ = self.compute_resistances(prob, k_soil_W_mK=k_soil, backfill_box=backfill_box)
        elec = prob.doc.get("metadata", {}).get("electrical", {})
        r20 = float(R20_ohm_m if R20_ohm_m is not None else elec.get("R20_ohm_m", 1.93e-4))
        alpha = float(alpha20_1_K if alpha20_1_K is not None else elec.get("alpha_1_K", 0.00393))

        i_sq = float(current_A) ** 2
        # Punto fijo analitico: T_mean - T_amb = i_sq * R20 * (1 + alpha*(T_mean - T_ref)) * T_tot_mean
        c_lin = i_sq * r20 * res.T_total_mean_K_m_W
        denom = max(1.0 - alpha * c_lin, 1e-9)
        t_mean = (t_amb + c_lin * (1.0 - alpha * float(T_ref_C))) / denom
        r_eff = r20 * (1.0 + alpha * (t_mean - float(T_ref_C)))
        w_eff = i_sq * r_eff
        t_max = t_amb + w_eff * res.T_total_peak_K_m_W
        return IEC60287Result(
            mode="iec60287_coupled_temperature",
            k_soil_W_mK=k_soil,
            T_ambient_C=t_amb,
            Tmax_C=t_max,
            Tmean_conductor_C=t_mean,
            current_A=float(current_A),
            power_W_m=w_eff,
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
        active_cables: int | None = None,
    ) -> IEC60287Result:
        """Determina la ampacidad analítica acoplada según IEC 60287-1-1 §4.1."""
        prob = load_problem(problem)
        k_soil = float(k_soil_W_mK) if k_soil_W_mK is not None else compute_equivalent_soil_conductivity(prob).k_eq_arithmetic
        res, t_amb, _ = self.compute_resistances(prob, k_soil_W_mK=k_soil, backfill_box=backfill_box, active_cables=active_cables)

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


# ---------------------------------------------------------------------------
# Método tabular de factores de corrección: IEC 60502-2:2014 (Anexo B)
# ---------------------------------------------------------------------------

# Tabla B.2 (p. 59): Corrientes admisibles [A] para cables unipolares XLPE Cu,
# 6/10 kV (aplicable 3,6/6 kV a 18/30 kV), T_cond=90 C, T_suelo=20 C, L=0,8 m, rho=1,5 K·m/W.
TABLE_B2_CU_XLPE_A: dict[int, dict[str, float]] = {
    16:  {"trefoil": 109.0, "flat_spaced": 113.0, "trefoil_ducts": 103.0, "flat_ducts": 104.0},
    25:  {"trefoil": 140.0, "flat_spaced": 144.0, "trefoil_ducts": 132.0, "flat_ducts": 133.0},
    35:  {"trefoil": 166.0, "flat_spaced": 172.0, "trefoil_ducts": 157.0, "flat_ducts": 159.0},
    50:  {"trefoil": 196.0, "flat_spaced": 203.0, "trefoil_ducts": 186.0, "flat_ducts": 188.0},
    70:  {"trefoil": 239.0, "flat_spaced": 246.0, "trefoil_ducts": 227.0, "flat_ducts": 229.0},
    95:  {"trefoil": 285.0, "flat_spaced": 293.0, "trefoil_ducts": 271.0, "flat_ducts": 274.0},
    120: {"trefoil": 323.0, "flat_spaced": 332.0, "trefoil_ducts": 308.0, "flat_ducts": 311.0},
    150: {"trefoil": 361.0, "flat_spaced": 366.0, "trefoil_ducts": 343.0, "flat_ducts": 347.0},
    185: {"trefoil": 406.0, "flat_spaced": 410.0, "trefoil_ducts": 387.0, "flat_ducts": 391.0},
    240: {"trefoil": 469.0, "flat_spaced": 470.0, "trefoil_ducts": 447.0, "flat_ducts": 453.0},
    300: {"trefoil": 526.0, "flat_spaced": 524.0, "trefoil_ducts": 504.0, "flat_ducts": 510.0},
    400: {"trefoil": 590.0, "flat_spaced": 572.0, "trefoil_ducts": 564.0, "flat_ducts": 571.0},
}

# Tabla B.3 (p. 60): Corrientes admisibles [A] para cables unipolares XLPE Al,
# 6/10 kV (aplicable 3,6/6 kV a 18/30 kV), T_cond=90 C, T_suelo=20 C, L=0,8 m, rho=1,5 K·m/W.
TABLE_B3_AL_XLPE_A: dict[int, dict[str, float]] = {
    16:  {"trefoil": 84.0,  "flat_spaced": 88.0,  "trefoil_ducts": 80.0,  "flat_ducts": 81.0},
    25:  {"trefoil": 108.0, "flat_spaced": 112.0, "trefoil_ducts": 102.0, "flat_ducts": 103.0},
    35:  {"trefoil": 129.0, "flat_spaced": 134.0, "trefoil_ducts": 122.0, "flat_ducts": 123.0},
    50:  {"trefoil": 152.0, "flat_spaced": 157.0, "trefoil_ducts": 144.0, "flat_ducts": 146.0},
    70:  {"trefoil": 186.0, "flat_spaced": 192.0, "trefoil_ducts": 176.0, "flat_ducts": 178.0},
    95:  {"trefoil": 221.0, "flat_spaced": 229.0, "trefoil_ducts": 210.0, "flat_ducts": 213.0},
    120: {"trefoil": 252.0, "flat_spaced": 260.0, "trefoil_ducts": 240.0, "flat_ducts": 242.0},
    150: {"trefoil": 281.0, "flat_spaced": 288.0, "trefoil_ducts": 267.0, "flat_ducts": 271.0},
    185: {"trefoil": 317.0, "flat_spaced": 324.0, "trefoil_ducts": 303.0, "flat_ducts": 307.0},
    240: {"trefoil": 367.0, "flat_spaced": 373.0, "trefoil_ducts": 351.0, "flat_ducts": 356.0},
    300: {"trefoil": 414.0, "flat_spaced": 419.0, "trefoil_ducts": 397.0, "flat_ducts": 402.0},
    400: {"trefoil": 470.0, "flat_spaced": 466.0, "trefoil_ducts": 451.0, "flat_ducts": 457.0},
}

# Tabla B.11 (p. 67): Factor f_T por temperatura ambiente del suelo (T_cond = 90 C, ref 20 C).
TABLE_B11_GROUND_TEMP_90C: dict[float, float] = {
    10.0: 1.07, 15.0: 1.04, 20.0: 1.00, 25.0: 0.96, 30.0: 0.93,
    35.0: 0.89, 40.0: 0.85, 45.0: 0.80, 50.0: 0.76,
}

# Tabla B.12 (p. 67): Factor f_L por profundidad de tendido (enterrado directo, ref 0,8 m).
TABLE_B12_DEPTH_DIRECT: dict[float, tuple[float, float]] = {
    0.50: (1.04, 1.06),
    0.60: (1.02, 1.04),
    0.80: (1.00, 1.00),
    1.00: (0.98, 0.97),
    1.25: (0.96, 0.95),
    1.50: (0.95, 0.93),
    1.75: (0.94, 0.91),
    2.00: (0.93, 0.90),
    2.50: (0.91, 0.88),
    3.00: (0.90, 0.86),
}

# Tabla B.13 (p. 67): Factor f_L por profundidad de tendido (en ductos, ref 0,8 m).
TABLE_B13_DEPTH_DUCTS: dict[float, tuple[float, float]] = {
    0.50: (1.04, 1.05),
    0.60: (1.02, 1.03),
    0.80: (1.00, 1.00),
    1.00: (0.98, 0.97),
    1.25: (0.96, 0.95),
    1.50: (0.95, 0.93),
    1.75: (0.94, 0.92),
    2.00: (0.93, 0.91),
    2.50: (0.91, 0.89),
    3.00: (0.90, 0.88),
}

# Tabla B.14 (p. 68): Factor f_rho por resistividad térmica del suelo (enterrado directo unipolar, ref 1,5 K·m/W).
_RHO_GRID = [0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 2.5, 3.0]
TABLE_B14_SOIL_RHO_DIRECT_SINGLE: dict[int, list[float]] = {
    16:  [1.29, 1.24, 1.19, 1.15, 1.00, 0.89, 0.82, 0.75],
    25:  [1.30, 1.25, 1.20, 1.16, 1.00, 0.89, 0.81, 0.75],
    35:  [1.30, 1.25, 1.21, 1.16, 1.00, 0.89, 0.81, 0.75],
    50:  [1.32, 1.26, 1.21, 1.16, 1.00, 0.89, 0.81, 0.74],
    70:  [1.33, 1.27, 1.22, 1.17, 1.00, 0.89, 0.81, 0.74],
    95:  [1.34, 1.28, 1.22, 1.18, 1.00, 0.89, 0.80, 0.74],
    120: [1.34, 1.28, 1.22, 1.18, 1.00, 0.88, 0.80, 0.74],
    150: [1.35, 1.28, 1.23, 1.18, 1.00, 0.88, 0.80, 0.74],
    185: [1.35, 1.29, 1.23, 1.18, 1.00, 0.88, 0.80, 0.74],
    240: [1.36, 1.29, 1.23, 1.18, 1.00, 0.88, 0.80, 0.73],
    300: [1.36, 1.30, 1.24, 1.19, 1.00, 0.88, 0.80, 0.73],
    400: [1.37, 1.30, 1.24, 1.19, 1.00, 0.88, 0.79, 0.73],
}

# Tabla B.19 (p. 70): Factor f_g de agrupamiento para circuitos trifásicos unipolares enterrados directo.
_SPACING_MM_GRID = [0.0, 200.0, 400.0, 600.0, 800.0]
TABLE_B19_GROUP_DIRECT_SINGLE: dict[int, list[float]] = {
    1:  [1.00, 1.00, 1.00, 1.00, 1.00],
    2:  [0.73, 0.83, 0.88, 0.90, 0.92],
    3:  [0.60, 0.73, 0.79, 0.83, 0.86],
    4:  [0.54, 0.68, 0.75, 0.80, 0.84],
    5:  [0.49, 0.63, 0.72, 0.78, 0.82],
    6:  [0.46, 0.61, 0.70, 0.76, 0.81],
}


@dataclass(frozen=True)
class IEC60502CorrectionFactors:
    """Factores multiplicativos de corrección según IEC 60502-2:2014 Anexo B."""

    f_temp: float
    f_depth: float
    f_soil: float
    f_group: float
    f_total: float
    S_nominal_mm2: int
    depth_m: float
    rho_soil_K_m_W: float
    T_ambient_C: float
    n_circuits: int
    spacing_mm: float
    installation: str
    extrapolated_rho: bool = False


@dataclass(frozen=True)
class IEC60502Result:
    """Resultado trazable de ampacidad y temperatura equivalente vía IEC 60502-2 Anexo B."""

    base_mode: str
    I_base_ref_A: float
    I_rated_A: float
    Tmax_at_nominal_C: float
    current_nominal_A: float
    T_limit_C: float
    factors: IEC60502CorrectionFactors


def _interp_1d(x: float, xs: list[float], ys: list[float]) -> float:
    return float(np.interp(float(x), xs, ys))


class IEC60502CorrectionFactorSolver:
    """Solucionador normativo por factores de corrección (IEC 60502-2:2014, Anexo B)."""

    @staticmethod
    def _nearest_iec_section_mm2(radius_m: float) -> int:
        area_mm2 = math.pi * (float(radius_m) * 1000.0) ** 2
        sizes = sorted(TABLE_B2_CU_XLPE_A.keys())
        return min(sizes, key=lambda s: abs(s - area_mm2))

    @staticmethod
    def _factor_temp(T_amb_C: float) -> float:
        xs = sorted(TABLE_B11_GROUND_TEMP_90C.keys())
        ys = [TABLE_B11_GROUND_TEMP_90C[k] for k in xs]
        return _interp_1d(T_amb_C, xs, ys)

    @staticmethod
    def _factor_depth(depth_m: float, s_nom: int, installation: str) -> float:
        tbl = TABLE_B13_DEPTH_DUCTS if "duct" in installation else TABLE_B12_DEPTH_DIRECT
        xs = sorted(tbl.keys())
        col = 0 if s_nom <= 185 else 1
        ys = [tbl[k][col] for k in xs]
        return _interp_1d(depth_m, xs, ys)

    @staticmethod
    def _factor_soil_rho(rho_K_m_W: float, s_nom: int) -> tuple[float, bool]:
        sizes = sorted(TABLE_B14_SOIL_RHO_DIRECT_SINGLE.keys())
        s_key = min(sizes, key=lambda s: abs(s - s_nom))
        row = TABLE_B14_SOIL_RHO_DIRECT_SINGLE[s_key]
        rho = float(rho_K_m_W)
        if rho < _RHO_GRID[0]:
            # Extrapolación física suave proporcional a 1/sqrt(rho)
            return float(row[0] * math.sqrt(_RHO_GRID[0] / max(rho, 1e-6))), True
        if rho > _RHO_GRID[-1]:
            return float(row[-1] * math.sqrt(_RHO_GRID[-1] / rho)), True
        return _interp_1d(rho, _RHO_GRID, row), False

    @staticmethod
    def _factor_group(n_circuits: int, spacing_mm: float) -> float:
        n_c = max(1, min(int(n_circuits), 6))
        if n_c == 1:
            return 1.0
        row = TABLE_B19_GROUP_DIRECT_SINGLE[n_c]
        return _interp_1d(spacing_mm, _SPACING_MM_GRID, row)

    def compute_factors(
        self,
        problem: ThermalProblem2D | str,
        k_soil_W_mK: float | None = None,
        installation: str = "flat_spaced",
    ) -> IEC60502CorrectionFactors:
        prob = load_problem(problem)
        k_soil = float(k_soil_W_mK) if k_soil_W_mK is not None else compute_equivalent_soil_conductivity(prob).k_eq_arithmetic
        rho = 1.0 / max(k_soil, 1e-12)
        _, _, _, y_top = prob.bounds
        t_amb, _ = IEC60287Solver._top_boundary_params(prob, k_soil)

        c0 = prob.cable_layout[0]
        r_cond = float(prob.regions[c0.layers[0].region_id].shape.radius_m)  # type: ignore[attr-defined]
        s_nom = self._nearest_iec_section_mm2(r_cond)
        depth_m = float(np.mean([y_top - c.center[1] for c in prob.cable_layout]))

        n_cables = len(prob.cable_layout)
        n_circuits = 1 if n_cables <= 3 else max(1, round(n_cables / 3))
        spacing_mm = 400.0
        if n_circuits > 1:
            xs_sorted = sorted(c.center[0] for c in prob.cable_layout)
            group_centers = [
                float(np.mean(xs_sorted[3 * g : 3 * (g + 1)]))
                for g in range(n_circuits)
                if xs_sorted[3 * g : 3 * (g + 1)]
            ]
            if len(group_centers) >= 2:
                spacing_mm = max(0.0, (group_centers[1] - group_centers[0]) * 1000.0)

        f_t = self._factor_temp(t_amb)
        f_l = self._factor_depth(depth_m, s_nom, installation)
        f_r, extrap = self._factor_soil_rho(rho, s_nom)
        f_g = self._factor_group(n_circuits, spacing_mm)
        f_tot = f_t * f_l * f_r * f_g

        return IEC60502CorrectionFactors(
            f_temp=f_t,
            f_depth=f_l,
            f_soil=f_r,
            f_group=f_g,
            f_total=f_tot,
            S_nominal_mm2=s_nom,
            depth_m=depth_m,
            rho_soil_K_m_W=rho,
            T_ambient_C=t_amb,
            n_circuits=n_circuits,
            spacing_mm=spacing_mm,
            installation=installation,
            extrapolated_rho=extrap,
        )

    def solve(
        self,
        problem: ThermalProblem2D | str,
        k_soil_W_mK: float | None = None,
        T_limit_C: float = 90.0,
        base_mode: str = "matched_reference",
        installation: str = "flat_spaced",
    ) -> IEC60502Result:
        """Evalúa ampacidad y temperatura equivalente mediante factores de corrección."""
        prob = load_problem(problem)
        factors = self.compute_factors(prob, k_soil_W_mK=k_soil_W_mK, installation=installation)
        elec = prob.doc.get("metadata", {}).get("electrical", {})
        i_nom = float(elec.get("current_A", 270.0))

        if base_mode == "catalog_table_b2":
            mat = str(elec.get("material", "")).strip().lower()
            k_core = float(prob.k_ref[prob.cable_layout[0].layers[0].region_id])
            is_al = mat.startswith("al") or k_core < 300.0
            tbl = TABLE_B3_AL_XLPE_A if is_al else TABLE_B2_CU_XLPE_A
            i_base = float(tbl[factors.S_nominal_mm2].get(installation, 293.0))
        elif base_mode == "matched_reference":
            # Corriente base en condiciones estándar IEC 60502-2 (rho=1.5 -> k=2/3)
            r20 = float(elec.get("R20_ohm_m", 1.93e-4))
            alpha = float(elec.get("alpha_1_K", 0.00393))
            ref_res = IEC60287Solver().solve_ampacity(
                prob,
                T_limit_C=T_limit_C,
                k_soil_W_mK=1.0 / 1.5,
                R20_ohm_m=r20,
                alpha20_1_K=alpha,
                active_cables=3 if factors.n_circuits > 1 else None,
            )
            # Ajuste por diferencia de profundidad respecto de L_ref = 0.8 m
            f_l_self = self._factor_depth(factors.depth_m, factors.S_nominal_mm2, installation)
            f_t_self = self._factor_temp(factors.T_ambient_C)
            i_base = ref_res.current_A / max(f_l_self * f_t_self, 1e-6)
        else:
            raise ValueError(f"base_mode inválido: {base_mode!r}")

        i_rated = i_base * factors.f_total
        # Temperatura equivalente estimada a corriente nominal I_nom
        t_max_nom = factors.T_ambient_C + (float(T_limit_C) - factors.T_ambient_C) * (i_nom / max(i_rated, 1e-9)) ** 2

        return IEC60502Result(
            base_mode=base_mode,
            I_base_ref_A=i_base,
            I_rated_A=i_rated,
            Tmax_at_nominal_C=t_max_nom,
            current_nominal_A=i_nom,
            T_limit_C=float(T_limit_C),
            factors=factors,
        )

    @staticmethod
    def estimate_temperature_curve(
        result: IEC60502Result,
        currents_A: np.ndarray,
        alpha20_1_K: float = 0.00403,
        T_ref_C: float = 20.0,
    ) -> dict[str, np.ndarray]:
        """Invierte la ampacidad IEC 60502-2 para estimar ``Tmax(I)`` (cuadrática simple y corregida por ``alpha20``)."""
        i_arr = np.asarray(currents_A, dtype=float)
        t_amb = float(result.factors.T_ambient_C)
        t_lim = float(result.T_limit_C)
        i_adm = max(float(result.I_rated_A), 1e-9)
        ratio_sq = (i_arr / i_adm) ** 2
        t_quad = t_amb + (t_lim - t_amb) * ratio_sq
        r_lim = 1.0 + float(alpha20_1_K) * (t_lim - float(T_ref_C))
        r_amb_factor = 1.0 + float(alpha20_1_K) * (t_amb - float(T_ref_C))
        denom = np.maximum(1.0 - (t_lim - t_amb) * ratio_sq * float(alpha20_1_K) / max(r_lim, 1e-9), 1e-9)
        t_alpha = t_amb + (t_lim - t_amb) * ratio_sq * (r_amb_factor / max(r_lim, 1e-9)) / denom
        t_fixed_w = t_amb + (t_lim - t_amb) * ratio_sq / max(r_lim, 1e-9)
        return {"T_quad_C": t_quad, "T_alpha_corr_C": t_alpha, "T_fixed_W_C": t_fixed_w}


def compare_iec_formulations(
    problem: ThermalProblem2D | str,
    k_soil_W_mK: float | None = None,
    T_limit_C: float = 90.0,
) -> dict[str, Any]:
    """Compara ambas formulaciones IEC (60287 resistencias térmicas vs. 60502-2 factores)."""
    prob = load_problem(problem)
    eq = compute_equivalent_soil_conductivity(prob)
    k_use = float(k_soil_W_mK) if k_soil_W_mK is not None else eq.k_eq_arithmetic

    rt_solver = IEC60287Solver()
    fc_solver = IEC60502CorrectionFactorSolver()

    rt_temp = rt_solver.solve_temperature_fixed_power(prob, k_soil_W_mK=k_use)
    rt_amp = rt_solver.solve_ampacity(prob, T_limit_C=T_limit_C, k_soil_W_mK=k_use)
    fc_matched = fc_solver.solve(prob, k_soil_W_mK=k_use, T_limit_C=T_limit_C, base_mode="matched_reference")
    fc_catalog = fc_solver.solve(prob, k_soil_W_mK=k_use, T_limit_C=T_limit_C, base_mode="catalog_table_b2")

    return {
        "case": prob.id,
        "k_soil_W_mK": k_use,
        "k_eq_arithmetic": eq.k_eq_arithmetic,
        "k_eq_harmonic": eq.k_eq_harmonic,
        "iec60287_Tmax_C": rt_temp.Tmax_C,
        "iec60287_I_A": rt_amp.current_A,
        "iec60502_matched_Tmax_C": fc_matched.Tmax_at_nominal_C,
        "iec60502_matched_I_A": fc_matched.I_rated_A,
        "iec60502_catalog_I_A": fc_catalog.I_rated_A,
        "factors": fc_matched.factors,
    }
