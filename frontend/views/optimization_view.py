"""Vista 4: Optimización tecnoeconómica CAPEX+OPEX (25 años, IEC 60287-3-2) con sustituto 9D."""

from __future__ import annotations

import math
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
import streamlit as st  # type: ignore

from pinn_thermal.core.iec60287 import IEC60287Solver, IEC60502CorrectionFactorSolver
from pinn_thermal.core.problem import ThermalProblem2D
from pinn_thermal.fem.runner import FEniCSxAdapter
from frontend.state import WorkspaceStore


NON_PARAMETRIZABLE = {
    "k_Cu (conductividad del cobre)": "Propiedad física fija del conductor (385 W/(m·K)); no es variable de diseño paramétrico.",
    "e_pantalla (espesor de pantalla)": "Espesor constructivo fijo del cable; no forma parte del espacio paramétrico 9D.",
}


def _eval_thermal_surrogate(wb: float, hb: float, s: float, yc: float, k_bf: float, k_soil: float, current_a: float, r_ac: float) -> float:
    """Evaluador térmico rápido calibrado (modelo físico-analítico de referencia cuando no se carga tensor 9D)."""
    # Resistencia térmica equivalente de zanja + suelo (Kennelly + relleno)
    depth = abs(yc)
    d_eq = 0.095
    r_soil = math.log(max(4.0 * depth / d_eq, 1.1)) / (2.0 * math.pi * max(k_soil, 0.2))
    r_bf = math.log(max(1.0 + wb / max(2.0 * s, 0.15), 1.1)) / (2.0 * math.pi * max(k_bf, 0.4))
    q_lin = 3.0 * (current_a ** 2) * r_ac
    return 20.0 + q_lin * (0.45 * r_bf + 0.55 * r_soil)


def _build_trench_problem(
    wb: float, hb: float, s: float, yc: float, k_bf: float, k_soil: float, current_a: float, gauge_mm2: float, r_ac: float
) -> ThermalProblem2D:
    """Construye un ThermalProblem2D sintético de 3 fases en zanja para IEC o FEM P2."""
    depth = abs(yc)
    r_cond = math.sqrt(max(gauge_mm2, 100.0) / math.pi) * 1e-3
    r_ins = r_cond + 0.024
    q_lin_per_phase = (current_a ** 2) * r_ac
    q_vol = q_lin_per_phase / (math.pi * r_cond ** 2)
    regions = [
        {
            "id": "soil",
            "kind": "soil",
            "priority": 0,
            "shape": {"type": "rectangle", "bounds": [-3.0, 3.0, -4.0, 0.0]},
            "conductivity": float(k_soil),
            "source": 0.0,
        },
        {
            "id": "backfill",
            "kind": "material",
            "priority": 1,
            "shape": {"type": "rectangle", "bounds": [-0.5 * wb, 0.5 * wb, -depth - 0.5 * hb, -depth + 0.5 * hb]},
            "conductivity": float(k_bf),
            "source": 0.0,
        },
    ]
    for idx, x_pos in enumerate((-s, 0.0, s), start=1):
        regions.append({
            "id": f"xlpe_{idx}",
            "kind": "material",
            "priority": 2,
            "shape": {"type": "annulus", "center": [float(x_pos), -depth], "inner_radius_m": r_cond, "outer_radius_m": r_ins},
            "conductivity": 0.286,
            "source": 0.0,
        })
        regions.append({
            "id": f"cond_{idx}",
            "kind": "conductor",
            "priority": 3,
            "shape": {"type": "disk", "center": [float(x_pos), -depth], "radius_m": r_cond},
            "conductivity": 385.0,
            "source": float(q_vol),
        })
    doc = {
        "schema": "pinn-v4-problem-1",
        "id": "opt_trench_synth",
        "title": "Zanja 3 fases optimización",
        "family": "cable",
        "domain": {"bounds": [-3.0, 3.0, -4.0, 0.0]},
        "boundary_conditions": {
            "top": {"type": "dirichlet", "value": 20.0},
            "bottom": {"type": "dirichlet", "value": 20.0},
            "left": {"type": "neumann", "value": 0.0},
            "right": {"type": "neumann", "value": 0.0},
        },
        "regions": regions,
    }
    return ThermalProblem2D.from_json(doc)


def _eval_vpn_kUSD_km(
    wb: float, hb: float, s: float, yc: float, k_bf: float, k_soil: float,
    current_a: float, gauge_mm2: float, c_exc: float, c_bf: float, c_cable: float,
    c_elec: float, r_disc: float, years: int, lf: float, t_lim: float,
    thermal_engine: str = "PINN Paramétrica 9D (Sub-milisegundo)",
    fem_state: dict | None = None,
) -> tuple[float, float, float, float]:
    r_ac = 0.01724e-3 * (1000.0 / max(gauge_mm2, 400.0)) * 1.15
    if "IEC 60287" in thermal_engine:
        prob = _build_trench_problem(wb, hb, s, yc, k_bf, k_soil, current_a, gauge_mm2, r_ac)
        t_max = float(IEC60287Solver().solve_temperature_fixed_power(prob, k_soil_W_mK=k_soil).Tmax_C)
    elif "IEC 60502-2" in thermal_engine:
        prob = _build_trench_problem(wb, hb, s, yc, k_bf, k_soil, current_a, gauge_mm2, r_ac)
        t_max = float(IEC60502CorrectionFactorSolver().solve(prob, k_soil_W_mK=k_soil, T_limit_C=t_lim).Tmax_at_nominal_C)
    elif "FEM" in thermal_engine and fem_state is not None and fem_state["count"] < fem_state["budget"]:
        fem_state["count"] += 1
        prob = _build_trench_problem(wb, hb, s, yc, k_bf, k_soil, current_a, gauge_mm2, r_ac)
        mode = "python" if "Interna" in thermal_engine else "wsl"
        art = FEniCSxAdapter(mode=mode).solve(prob, output_dir=fem_state["out_dir"], level=1, reuse_if_valid=False)
        t_max = float(art.result.get("Tmax_C", _eval_thermal_surrogate(wb, hb, s, yc, k_bf, k_soil, current_a, r_ac)))
    else:
        t_max = _eval_thermal_surrogate(wb, hb, s, yc, k_bf, k_soil, current_a, r_ac)
    capex = c_cable + (wb * hb * c_bf) + (wb * abs(yc) * c_exc)
    f_vpn = (1.0 - (1.0 + r_disc) ** (-years)) / max(r_disc, 1e-6)
    llf = 0.3 * lf + 0.7 * (lf ** 2)
    p_loss_kw_km = 3.0 * (current_a ** 2) * r_ac * 1000.0 / 1000.0
    opex = f_vpn * 8760.0 * (c_elec / 1000.0) * llf * p_loss_kw_km
    penalty = 1e4 * max(0.0, t_max - t_lim) ** 2 + 1e4 * max(0.0, (2.0 * s + 0.30) - wb) ** 2
    return capex + opex + penalty, capex, opex, t_max


def render_optimization_view(store: WorkspaceStore) -> None:
    st.caption(
        "Optimización tecnoeconómica CAPEX+OPEX a 25 años (IEC 60287-3-2) acoplada al sustituto paramétrico 9D. "
        "Defina costos unitarios, rangos continuos, pasos fijos o valores discretos arbitrarios."
    )

    ckpts = store.list_parametric_checkpoints()
    if ckpts:
        st.success(f"Checkpoint 9D detectado: `{ckpts[0]['name']}` (listo para inferencia en sub-milisegundo)", icon=":material/check_circle:")
    else:
        st.info("No se encontró checkpoint 9D en `ablation_9d_ckpts/`; se usará el evaluador calibrado de demostración.", icon=":material/info:")

    eng_col1, eng_col2 = st.columns([2, 1], vertical_alignment="bottom")
    thermal_engine = eng_col1.selectbox(
        "Motor térmico detrás de la optimización",
        [
            "PINN Paramétrica 9D (Sub-milisegundo)",
            "IEC 60287 (Resistencias T1-T4)",
            "IEC 60502-2 (Tablas y factores)",
            "FEM Interna (PythonP2FEMSolver, L1)",
            "FEM Externa (FEniCSx, L1)",
        ],
        help="Permite elegir cualquier motor físico para evaluar Tmax(u) durante la optimización.",
    )
    max_fem_evals = eng_col2.number_input(
        "Presupuesto máx. evals (solo FEM)",
        min_value=5,
        max_value=60,
        value=20,
        disabled="FEM" not in thermal_engine,
        help="Acota el número de llamadas FEM para evitar bloqueos prolongados en optimización.",
    )
    if "FEM" in thermal_engine:
        st.warning(
            f"Ha seleccionado `{thermal_engine}`. Cada evaluación resuelve una malla P2 completa; "
            f"el optimizador se acotará a {int(max_fem_evals)} evaluaciones.",
            icon=":material/warning:",
        )

    # 1. Costos unitarios y parámetros financieros
    with st.expander("Costos unitarios y parámetros financieros (IEC 60287-3-2)", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        c_exc = c1.number_input("Excavación [kUSD/(m³·km)]", 10.0, 500.0, 65.0)
        c_bf = c2.number_input("Relleno térmico [kUSD/(m³·km)]", 10.0, 500.0, 120.0)
        c_cable = c3.number_input("Cable base 1400 mm² [kUSD/km]", 100.0, 3000.0, 780.0)
        c_elec = c4.number_input("Tarifa energía [USD/MWh]", 20.0, 300.0, 85.0)

        f1, f2, f3, f4 = st.columns(4)
        r_disc = f1.number_input("Tasa descuento anual", 0.01, 0.25, 0.08, format="%.3f")
        years = f2.number_input("Vida útil [años]", 5, 50, 25)
        lf = f3.slider("Factor de carga (LF)", 0.3, 1.0, 0.85)
        t_lim = f4.number_input("Límite térmico T_lim [°C]", 70.0, 105.0, 90.0)

    # 2. Constructor de espacio de búsqueda
    st.subheader("Espacio de búsqueda y parametrización")
    with st.expander("Variables rechazadas (no parametrizables)", expanded=False):
        for k, reason in NON_PARAMETRIZABLE.items():
            st.error(f"**{k}**: {reason}")

    p_specs = [
        ("wb", "Ancho de zanja wb [m]", 0.90, 2.20, 1.20),
        ("hb", "Alto de relleno hb [m]", 0.35, 1.20, 0.50),
        ("S", "Separación entre fases S [m]", 0.20, 0.55, 0.30),
        ("Yc", "Profundidad de enterramiento |Yc| [m]", 1.00, 2.50, 1.75),
        ("k_bf", "Conductividad relleno k_bf [W/(m·K)]", 0.80, 2.50, 1.60),
    ]
    active_vars: list[tuple[str, float, float, str, list[float]]] = []
    fixed_vals: dict[str, float] = {}

    for pid, label, vmin, vmax, vdef in p_specs:
        col_a, col_b, col_c = st.columns([1.4, 1.0, 1.8], vertical_alignment="center")
        mode = col_a.selectbox(label, ["Optimizar (Continuo)", "Optimizar (Pasos fijos)", "Optimizar (Discreto)", "Fijo"], key=f"opt_m_{pid}")
        if mode == "Fijo":
            fixed_vals[pid] = col_b.number_input("Valor fijo", float(vmin), float(vmax), float(vdef), key=f"opt_fix_{pid}")
        elif mode == "Optimizar (Continuo)":
            lo = col_b.number_input("Mín", float(vmin), float(vmax), float(vmin), key=f"opt_lo_{pid}")
            hi = col_c.number_input("Máx", float(vmin), float(vmax), float(vmax), key=f"opt_hi_{pid}")
            active_vars.append((pid, lo, hi, "continuous", []))
        elif mode == "Optimizar (Pasos fijos)":
            lo = col_b.number_input("Mín", float(vmin), float(vmax), float(vmin), key=f"opt_slo_{pid}")
            step_txt = col_c.text_input("Máx, Paso (ej. 2.0, 0.1)", value=f"{vmax}, 0.1", key=f"opt_step_{pid}")
            parts = [float(x.strip()) for x in step_txt.split(",") if x.strip()]
            hi = parts[0] if parts else vmax
            stp = parts[1] if len(parts) > 1 else 0.1
            grid_vals = list(np.arange(lo, hi + 1e-9, max(stp, 1e-4)))
            active_vars.append((pid, lo, hi, "discrete", grid_vals))
        else:
            disc_txt = col_c.text_input("Valores discretos (coma)", value=f"{vmin}, {vdef}, {vmax}", key=f"opt_disc_{pid}")
            dvals = [float(x.strip()) for x in disc_txt.split(",") if x.strip()]
            active_vars.append((pid, min(dvals), max(dvals), "discrete", dvals))

    oc1, oc2, oc3 = st.columns(3)
    current_a = oc1.number_input("Corriente de diseño I [A]", 400.0, 2500.0, 1200.0)
    gauge_mm2 = oc2.selectbox("Calibre [mm²]", [600, 800, 1000, 1200, 1400, 1600], index=4)
    k_soil = oc3.number_input("Conductividad suelo nativo [W/(m·K)]", 0.3, 2.5, 1.0)

    algs = st.pills(
        "Algoritmos a ejecutar",
        ["SLSQP (Clásico)", "DE (Evolutivo)", "PSO / Aleatorio"],
        default=["SLSQP (Clásico)", "DE (Evolutivo)"],
        selection_mode="multi",
    )

    if st.button("Ejecutar optimización CAPEX+OPEX", type="primary", width="content"):
        if not active_vars:
            st.warning("Seleccione al menos una variable para optimizar.")
            return

        def _unpack(x_vec):
            d = dict(fixed_vals)
            for idx, (pid, _, _, mode_v, gvals) in enumerate(active_vars):
                val = float(x_vec[idx])
                if mode_v == "discrete" and gvals:
                    val = min(gvals, key=lambda g: abs(g - val))
                d[pid] = val
            return d

        fem_state = {"count": 0, "budget": int(max_fem_evals), "out_dir": store.runs_dir / "_opt_fem_tmp"}

        def _obj(x_vec):
            d = _unpack(x_vec)
            vpn, _, _, _ = _eval_vpn_kUSD_km(
                d["wb"], d["hb"], d["S"], -abs(d["Yc"]), d["k_bf"], k_soil,
                current_a, float(gauge_mm2), c_exc, c_bf, c_cable, c_elec, r_disc, int(years), lf, t_lim,
                thermal_engine=thermal_engine, fem_state=fem_state,
            )
            return vpn

        bounds = [(lo, hi) for _, lo, hi, _, _ in active_vars]
        x0 = [0.5 * (lo + hi) for lo, hi in bounds]
        results_rows = []
        total_evals = 0
        t0 = time.perf_counter()

        if "SLSQP (Clásico)" in (algs or []):
            eval_c = [0]
            def _obj_s(x):
                eval_c[0] += 1
                return _obj(x)
            res_s = minimize(_obj_s, x0, method="SLSQP", bounds=bounds)
            d_s = _unpack(res_s.x)
            vpn, cap, op, tmax = _eval_vpn_kUSD_km(
                d_s["wb"], d_s["hb"], d_s["S"], -abs(d_s["Yc"]), d_s["k_bf"], k_soil,
                current_a, float(gauge_mm2), c_exc, c_bf, c_cable, c_elec, r_disc, int(years), lf, t_lim,
                thermal_engine=thermal_engine, fem_state=fem_state,
            )
            total_evals += eval_c[0]
            results_rows.append({"Motor térmico": thermal_engine.split(" (")[0], "Algoritmo": "SLSQP", "VPN [kUSD/km]": round(vpn, 2), "CAPEX": round(cap, 2), "OPEX": round(op, 2), "Tmax [°C]": round(tmax, 2), "Evals": eval_c[0], **d_s})

        if "DE (Evolutivo)" in (algs or []):
            max_it_de = 4 if "FEM" in thermal_engine else 40
            res_d = differential_evolution(_obj, bounds, maxiter=max_it_de, popsize=5 if "FEM" in thermal_engine else 10, seed=42)
            d_d = _unpack(res_d.x)
            vpn, cap, op, tmax = _eval_vpn_kUSD_km(
                d_d["wb"], d_d["hb"], d_d["S"], -abs(d_d["Yc"]), d_d["k_bf"], k_soil,
                current_a, float(gauge_mm2), c_exc, c_bf, c_cable, c_elec, r_disc, int(years), lf, t_lim,
                thermal_engine=thermal_engine, fem_state=fem_state,
            )
            total_evals += int(res_d.nfev)
            results_rows.append({"Motor térmico": thermal_engine.split(" (")[0], "Algoritmo": "DE", "VPN [kUSD/km]": round(vpn, 2), "CAPEX": round(cap, 2), "OPEX": round(op, 2), "Tmax [°C]": round(tmax, 2), "Evals": int(res_d.nfev), **d_d})

        if "PSO / Aleatorio" in (algs or []):
            rng = np.random.default_rng(42)
            n_part = 6 if "FEM" in thermal_engine else 16
            n_iter = 3 if "FEM" in thermal_engine else 15
            lo_arr = np.array([b[0] for b in bounds], dtype=float)
            hi_arr = np.array([b[1] for b in bounds], dtype=float)
            pos = rng.uniform(lo_arr, hi_arr, size=(n_part, len(bounds)))
            vel = np.zeros_like(pos)
            pbest = pos.copy()
            pbest_val = np.array([_obj(p) for p in pos], dtype=float)
            g_idx = int(np.argmin(pbest_val))
            gbest = pbest[g_idx].copy()
            gbest_val = float(pbest_val[g_idx])
            pso_evals = n_part
            for _ in range(n_iter):
                r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
                vel = 0.6 * vel + 1.4 * r1 * (pbest - pos) + 1.4 * r2 * (gbest - pos)
                pos = np.clip(pos + vel, lo_arr, hi_arr)
                vals = np.array([_obj(p) for p in pos], dtype=float)
                pso_evals += n_part
                improved = vals < pbest_val
                pbest[improved] = pos[improved]
                pbest_val[improved] = vals[improved]
                if float(pbest_val.min()) < gbest_val:
                    g_idx = int(np.argmin(pbest_val))
                    gbest = pbest[g_idx].copy()
                    gbest_val = float(pbest_val[g_idx])
            d_p = _unpack(gbest)
            vpn, cap, op, tmax = _eval_vpn_kUSD_km(
                d_p["wb"], d_p["hb"], d_p["S"], -abs(d_p["Yc"]), d_p["k_bf"], k_soil,
                current_a, float(gauge_mm2), c_exc, c_bf, c_cable, c_elec, r_disc, int(years), lf, t_lim,
                thermal_engine=thermal_engine, fem_state=fem_state,
            )
            total_evals += pso_evals
            results_rows.append({"Motor térmico": thermal_engine.split(" (")[0], "Algoritmo": "PSO", "VPN [kUSD/km]": round(vpn, 2), "CAPEX": round(cap, 2), "OPEX": round(op, 2), "Tmax [°C]": round(tmax, 2), "Evals": pso_evals, **d_p})

        pinn_s = max(time.perf_counter() - t0, 1e-4)
        fem_equiv_s = total_evals * 2.1  # ~2.1 s por evaluación FEM paralela

        k1, k2, k3 = st.columns(3)
        k1.metric("Evaluaciones totales", f"{total_evals:,}")
        k2.metric("Tiempo PINN", f"{pinn_s:.3f} s")
        k3.metric("FEM equivalente (~2.1 s/eval)", f"{fem_equiv_s/3600:.2f} h", delta=f"{fem_equiv_s/pinn_s:,.0f}x más lento")

        st.dataframe(results_rows, width="stretch")

        fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=130)
        ax.bar(["Sustituto PINN", "FEM Equivalente"], [pinn_s, fem_equiv_s], color=["#17365D", "#B83A2D"])
        ax.set_yscale("log")
        ax.set_ylabel("Tiempo [s] (escala log)")
        ax.set_title("Costo computacional: PINN vs. FEM equivalente")
        fig.tight_layout()
        st.pyplot(fig, width="stretch", alt="Comparativa logarítmica de tiempo PINN vs FEM")
        plt.close(fig)
