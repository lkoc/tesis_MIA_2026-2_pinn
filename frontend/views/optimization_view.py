"""Vista 4: Suite de optimización tecnoeconómica CAPEX+OPEX (25 años, IEC 60287-3-2) con PINN 9D."""

from __future__ import annotations

import io
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import qmc
import streamlit as st  # type: ignore

from frontend.parametric_engine import (
    CABLE_CATALOG,
    CONFIGS_CASE_B,
    OPT_COLS,
    PHYS_COLS,
    EconConfig,
    eval_alt_engine_batch,
    eval_pinn_9d_batch,
    filter_true_9d_checkpoints,
    load_9d_checkpoint_model,
    load_cymcap_9d_context,
    optimize_cobyla,
    optimize_de,
    optimize_ga,
    optimize_pso,
    optimize_slsqp,
    repair_x,
    verify_design_with_fem_p2,
)
from frontend.state import WorkspaceStore


NON_PARAMETRIZABLE = {
    "k_Cu (conductividad del cobre)": "Propiedad física fija del conductor (385 W/(m·K)); no es variable de diseño paramétrico.",
    "e_pantalla (espesor de pantalla)": "Espesor constructivo fijo del cable; no forma parte del espacio paramétrico 9D.",
}

OPT_METHODS = {
    "SLSQP (Clásico)": optimize_slsqp,
    "COBYLA (Clásico)": optimize_cobyla,
    "GA (Evolutivo)": optimize_ga,
    "DE (Evolutivo)": optimize_de,
    "PSO (Enjambre)": optimize_pso,
}


def render_optimization_view(store: WorkspaceStore) -> None:
    st.caption(
        "Suite tecnoeconómica CAPEX+OPEX a 25 años (IEC 60287-3-2) acoplada a la red PINN Paramétrica 9D real "
        "(o motores IEC / FEM P2). Incluye los 4 estudios OE5: (a) Zanja/Backfill, (b) Calibres/Circuitos/Disposición, "
        "(c) Ley de Kelvin 2D y (d) Frontera de Pareto + Robustez Monte Carlo."
    )

    ckpts_9d = filter_true_9d_checkpoints(
        store.list_parametric_checkpoints(extra_dirs=st.session_state.get("custom_run_dirs", []))
    )
    if not ckpts_9d:
        st.error("No se detectaron checkpoints 9D reales en `ablation_9d_ckpts/`.")
        return

    ctx = load_cymcap_9d_context(store.repo_root)

    top_c1, top_c2, top_c3 = st.columns([1.6, 1.4, 1.0], vertical_alignment="bottom")
    thermal_engine = top_c1.selectbox(
        "Motor térmico detrás de la optimización",
        [
            "PINN Paramétrica 9D (Checkpoint real)",
            "IEC 60287 (Resistencias T1-T4)",
            "IEC 60502-2 (Tablas y factores)",
            "FEM Interna (PythonP2FEMSolver, L1)",
            "FEM Externa (FEniCSx, L1)",
        ],
        key="opt_thermal_engine",
    )
    ckpt_idx = top_c2.selectbox(
        "Checkpoint PINN 9D",
        range(len(ckpts_9d)),
        format_func=lambda i: ckpts_9d[i]["name"],
        key="opt_ckpt_sel",
    )
    max_fem_evals = top_c3.number_input(
        "Presupuesto máx. FEM",
        min_value=5,
        max_value=60,
        value=15,
        disabled="FEM" not in thermal_engine,
        key="opt_fem_budget",
    )

    model_9d, _ = load_9d_checkpoint_model(ctx, ckpts_9d[ckpt_idx]["path"])
    engine_key = (
        "pinn_9d"
        if "PINN" in thermal_engine
        else ("iec_60287" if "60287" in thermal_engine else ("iec_60502" if "60502" in thermal_engine else ("fem_python" if "Interna" in thermal_engine else "fem_wsl")))
    )

    with st.expander("Costos unitarios, parámetros financieros (IEC 60287-3-2) y rangos 9D", expanded=False):
        c1, c2, c3, c4, c5 = st.columns(5)
        c_exc = c1.number_input("Excavación [USD/m³]", 5.0, 300.0, 45.0, key="ec_exc")
        c_bf_base = c2.number_input("Backfill base [USD/m³]", 10.0, 300.0, 75.0, key="ec_bfb")
        c_bf_prem = c3.number_input("Prima k_bf [USD/m³]", 0.0, 300.0, 95.0, key="ec_bfp")
        c_conc_base = c4.number_input("Concreto base [USD/m³]", 20.0, 500.0, 180.0, key="ec_cb")
        c_conc_prem = c5.number_input("Prima k_conc [USD/m³]", 0.0, 300.0, 120.0, key="ec_cp")

        f1, f2, f3, f4, f5 = st.columns(5)
        c_energy = f1.number_input("Energía [USD/kWh]", 0.02, 0.40, 0.08, format="%.3f", key="ec_en")
        r_disc = f2.number_input("Tasa descuento", 0.01, 0.25, 0.08, format="%.3f", key="ec_rd")
        years = f3.number_input("Vida útil [años]", 5, 50, 25, key="ec_yr")
        lf = f4.slider("Factor de carga", 0.3, 1.0, 0.85, key="ec_lf")
        t_lim = f5.number_input("T_lim [°C]", 70.0, 105.0, 90.0, key="ec_tlim")

        econ = EconConfig(
            n_years=int(years),
            discount_rate=float(r_disc),
            c_energy_usd_kwh=float(c_energy),
            daily_lf=float(lf),
            t_limit=float(t_lim),
            c_exc_usd_m3=float(c_exc),
            c_bf_base_usd_m3=float(c_bf_base),
            c_bf_k_prem_usd_m3=float(c_bf_prem),
            c_conc_base_usd_m3=float(c_conc_base),
            c_conc_k_prem_usd_m3=float(c_conc_prem),
        )

        st.markdown("**Rangos de validez 9D del sustituto CYMCAP:**")
        st.dataframe(
            [
                {"Parámetro": c, "Mín": round(float(ctx.p_min[j]), 3), "Máx": round(float(ctx.p_max[j]), 3)}
                for j, c in enumerate(PHYS_COLS)
            ],
            width="stretch",
        )
        for k, reason in NON_PARAMETRIZABLE.items():
            st.caption(f"Rechazado ({k}): {reason}")

    with st.expander("Presupuesto de optimizadores (clásicos y evolutivos)", expanded=False):
        b1, b2, b3, b4 = st.columns(4)
        slsqp_starts = b1.number_input("Multi-starts (SLSQP/COBYLA)", 1, 10, 3, key="opt_nstarts")
        slsqp_iter = b2.number_input("Max iter (SLSQP/COBYLA)", 10, 200, 50, key="opt_maxiter")
        pop_size = b3.number_input("Población (GA/DE/PSO)", 10, 120, 36, key="opt_pop")
        n_gen = b4.number_input("Generaciones (GA/DE/PSO)", 10, 150, 45, key="opt_gen")

    tab_a, tab_b, tab_c, tab_d = st.tabs(
        [
            "Caso (a): Zanja y Backfill Óptimo",
            "Caso (b): Calibres, Circuitos y Disposición",
            "Caso (c): Carga Óptima (Ley de Kelvin 2D)",
            "Caso (d): Pareto y Robustez Monte Carlo",
        ]
    )

    # ------------------------------------------------------------------
    # CASO (a): Zanja y Backfill Óptimo
    # ------------------------------------------------------------------
    with tab_a:
        p_specs = [
            ("wb", "Ancho de zanja wb [m]", float(ctx.opt_bounds[0, 0]), float(ctx.opt_bounds[0, 1]), float(ctx.base_row["wb"])),
            ("hb", "Alto banco concreto hb [m]", float(ctx.opt_bounds[1, 0]), float(ctx.opt_bounds[1, 1]), float(ctx.base_row["hb"])),
            ("Y_c", "Profundidad Yc [m]", float(ctx.opt_bounds[2, 0]), float(ctx.opt_bounds[2, 1]), float(ctx.base_row["Y_c"])),
            ("S", "Separación entre fases S [m]", float(ctx.opt_bounds[3, 0]), float(ctx.opt_bounds[3, 1]), float(ctx.base_row["S"])),
            ("rho_bf", "Resistividad relleno ρ_bf [K·m/W]", float(ctx.opt_bounds[4, 0]), float(ctx.opt_bounds[4, 1]), float(ctx.base_row["rho_bf"])),
            ("rho_conc", "Resistividad concreto ρ_conc [K·m/W]", float(ctx.opt_bounds[5, 0]), float(ctx.opt_bounds[5, 1]), float(ctx.base_row["rho_conc"])),
        ]
        bounds_a = np.zeros((6, 2), dtype=float)
        discrete_grids: dict[int, list[float]] = {}
        for idx, (pid, label, vmin, vmax, vdef) in enumerate(p_specs):
            ca, cb, cc = st.columns([1.4, 1.0, 1.8], vertical_alignment="center")
            if vmax <= vmin:
                ca.selectbox(label, ["Fijo"], key=f"oa_m_{pid}", disabled=True)
                vf = cb.number_input("Valor", value=float(vmin), disabled=True, key=f"oa_f_{pid}")
                bounds_a[idx] = [vf, vf]
                continue
            mode = ca.selectbox(label, ["Continuo", "Pasos fijos", "Discreto", "Fijo"], key=f"oa_m_{pid}")
            if mode == "Fijo":
                vf = cb.number_input("Valor", vmin, vmax, float(np.clip(vdef, vmin, vmax)), key=f"oa_f_{pid}")
                bounds_a[idx] = [vf, vf]
            elif mode == "Continuo":
                lo = cb.number_input("Mín", vmin, vmax, vmin, key=f"oa_lo_{pid}")
                hi = cc.number_input("Máx", vmin, vmax, vmax, key=f"oa_hi_{pid}")
                bounds_a[idx] = [lo, max(lo, hi)]
            elif mode == "Pasos fijos":
                lo = cb.number_input("Mín", vmin, vmax, vmin, key=f"oa_slo_{pid}")
                txt = cc.text_input("Máx, Paso", value=f"{vmax:.2f}, 0.05", key=f"oa_st_{pid}")
                parts = [float(x.strip()) for x in txt.split(",") if x.strip()]
                hi = parts[0] if parts else vmax
                stp = parts[1] if len(parts) > 1 else 0.05
                bounds_a[idx] = [lo, max(lo, hi)]
                discrete_grids[idx] = list(np.arange(lo, max(lo, hi) + 1e-9, max(stp, 1e-4)))
            else:
                txt = cc.text_input("Valores (coma)", value=f"{vmin:.2f}, {vdef:.2f}, {vmax:.2f}", key=f"oa_dc_{pid}")
                dvals = sorted(float(x.strip()) for x in txt.split(",") if x.strip())
                bounds_a[idx] = [dvals[0], dvals[-1]]
                discrete_grids[idx] = dvals

        oc1, oc2, oc3 = st.columns(3)
        ia_a = oc1.number_input("Corriente objetivo I [A]", 400.0, 2000.0, 1200.0, key="oa_i")
        cal_a = oc2.selectbox("Calibre [mm²]", sorted(CABLE_CATALOG.keys()), index=5, key="oa_cal")
        rho_s_a = oc3.number_input("ρ_soil diseño [K·m/W]", float(ctx.p_min[0]), float(ctx.p_max[0]), 1.2, key="oa_rs")

        algs_a = st.pills(
            "Optimizadores a comparar",
            list(OPT_METHODS.keys()),
            default=["SLSQP (Clásico)", "COBYLA (Clásico)", "GA (Evolutivo)", "DE (Evolutivo)", "PSO (Enjambre)"],
            selection_mode="multi",
            key="oa_algs",
        )

        if st.button("Ejecutar optimización Caso (a)", type="primary", key="btn_opt_a"):
            fem_state = {"count": 0, "budget": int(max_fem_evals), "out_dir": store.runs_dir / "_opt_fem_tmp"}

            def _eval_a(X: np.ndarray) -> dict[str, np.ndarray]:
                r = eval_alt_engine_batch(
                    engine_key, ctx, model_9d, X, float(ia_a), caliber_mm2=int(cal_a), rho_soil=float(rho_s_a), econ=econ, fem_state=fem_state
                )
                return {"obj": r["npv_total"], "viol": np.maximum(r["T_max"] - float(t_lim), 0.0), **r}

            res_a = {}
            rows_a = []
            for name in (algs_a or []):
                fn = OPT_METHODS[name]
                if "SLSQP" in name or "COBYLA" in name:
                    out = fn(_eval_a, bounds_a, n_starts=int(slsqp_starts), maxiter=int(slsqp_iter), discrete_grids=discrete_grids)
                else:
                    out = fn(_eval_a, bounds_a, pop_size=int(pop_size), n_gen=int(n_gen), discrete_grids=discrete_grids)
                res_a[name] = out
                b = out["best"]
                rows_a.append({
                    "Algoritmo": name,
                    "VPN Total [kUSD/km]": round(b["npv_total"] / 1e3, 2),
                    "CAPEX [kUSD/km]": round(b["capex_total"] / 1e3, 2),
                    "OPEX 25a [kUSD/km]": round(b["opex_npv"] / 1e3, 2),
                    "Tmax [°C]": round(b["T_max"], 2),
                    "wb [m]": round(b["x"][0], 3),
                    "hb [m]": round(b["x"][1], 3),
                    "Yc [m]": round(b["x"][2], 3),
                    "S [m]": round(b["x"][3], 3),
                    "ρ_bf": round(b["x"][4], 3),
                    "Evals": out["n_evals"],
                    "Tiempo [s]": round(out["wall_s"], 3),
                })
            st.session_state["opt_a_results"] = {"res": res_a, "rows": rows_a, "ia": float(ia_a), "cal": int(cal_a), "rs": float(rho_s_a)}

        if st.session_state.get("opt_a_results"):
            oa = st.session_state["opt_a_results"]
            df_a = pd.DataFrame(oa["rows"])
            tot_ev = int(df_a["Evals"].sum())
            tot_s = max(float(df_a["Tiempo [s]"].sum()), 1e-4)
            fem_1w_h = tot_ev * 2.5 / 3600.0
            fem_6w_h = fem_1w_h / 3.83
            k1, k2, k3 = st.columns(3)
            k1.metric("Evaluaciones totales", f"{tot_ev:,}")
            k2.metric("Tiempo PINN", f"{tot_s:.2f} s")
            k3.metric("FEM Equiv. 6w", f"{fem_6w_h:.2f} h", delta=f"{(fem_6w_h * 3600.0) / tot_s:,.0f}× speedup")
            st.dataframe(df_a, width="stretch")

            fig_a, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 3.8), dpi=130)
            for name, out in oa["res"].items():
                if out["hist_xy"]:
                    xs, ys = zip(*out["hist_xy"])
                    ax1.plot(xs, np.array(ys) / 1e3, lw=1.6, label=name.split()[0])
            ax1.set_title("Convergencia VPN"); ax1.set_xlabel("Evaluaciones"); ax1.set_ylabel("VPN [kUSD/km]"); ax1.grid(True, alpha=0.3); ax1.legend(fontsize=7.5)

            names_s = [r["Algoritmo"].split()[0] for r in oa["rows"]]
            cap_v = [r["CAPEX [kUSD/km]"] for r in oa["rows"]]
            opx_v = [r["OPEX 25a [kUSD/km]"] for r in oa["rows"]]
            ax2.bar(names_s, cap_v, color="#17365D", label="CAPEX")
            ax2.bar(names_s, opx_v, bottom=cap_v, color="#d97706", label="OPEX 25a")
            ax2.set_title("Desglose CAPEX + OPEX"); ax2.set_ylabel("kUSD/km"); ax2.legend(fontsize=7.5)

            ax3.bar(["PINN 9D", "FEM 6w", "FEM 1w"], [tot_s, fem_6w_h * 3600.0, fem_1w_h * 3600.0], color=["#059669", "#0284c7", "#b83a2d"])
            ax3.set_yscale("log"); ax3.set_title("Tiempo (escala log)"); ax3.set_ylabel("Segundos")
            fig_a.tight_layout()
            st.pyplot(fig_a, width="stretch", alt="Resultados Caso (a) optimización")
            plt.close(fig_a)

            if st.button("Verificar diseño ganador con FEM P2", key="btn_opt_a_fem"):
                best_alg = min(oa["res"], key=lambda k: oa["res"][k]["best"]["npv_total"])
                bx = oa["res"][best_alg]["best"]["x"]
                with st.spinner("Resolviendo FEM P2 sobre diseño ganador..."):
                    fv = verify_design_with_fem_p2(ctx, bx, oa["ia"], oa["cal"], oa["rs"], store.runs_dir / "_opt_a_fem_verify", level=2)
                st.success(f"Ganador `{best_alg}`: Tmax_PINN = {oa['res'][best_alg]['best']['T_max']:.2f} °C vs Tmax_FEM = {fv['T_max_FEM']:.2f} °C (t={fv['elapsed_s']:.2f} s)")

    # ------------------------------------------------------------------
    # CASO (b): Calibres, Circuitos y Disposición
    # ------------------------------------------------------------------
    with tab_b:
        st.markdown("Evalúa calibres `600–1600 mm²`, `1 vs. 2 circuitos` por fase y disposición `plana vs. trifoliada`.")
        all_lbls = [c[0] for c in CONFIGS_CASE_B]
        sel_cfgs = st.multiselect("Configuraciones a comparar", all_lbls, default=all_lbls, key="ob_cfgs")
        alg_b = st.selectbox("Algoritmo de optimización", list(OPT_METHODS.keys()), index=3, key="ob_alg")
        if st.button("Ejecutar estudio Caso (b)", type="primary", key="btn_opt_b"):
            rows_b = []
            fn_b = OPT_METHODS[alg_b]
            for lbl, cal_mm2, n_circ, lay in CONFIGS_CASE_B:
                if lbl not in sel_cfgs:
                    continue

                def _ev_b(X: np.ndarray, _c=cal_mm2, _nc=n_circ, _ly=lay):
                    r = eval_pinn_9d_batch(ctx, model_9d, X, 1200.0, caliber_mm2=_c, rho_soil=econ.rho_soil, n_circuits=_nc, layout=_ly, econ=econ)
                    return {"obj": r["npv_total"], "viol": np.maximum(r["T_max"] - econ.t_limit, 0.0), **r}

                if "SLSQP" in alg_b or "COBYLA" in alg_b:
                    out = fn_b(_ev_b, ctx.opt_bounds, n_starts=2, maxiter=40)
                else:
                    out = fn_b(_ev_b, ctx.opt_bounds, pop_size=28, n_gen=35)
                b = out["best"]
                rows_b.append({
                    "Configuración": lbl,
                    "Calibre [mm²]": cal_mm2,
                    "Circuitos": n_circ,
                    "Disposición": lay,
                    "Factible": bool(b["T_max"] <= econ.t_limit + 0.05),
                    "Ancho zanja [m]": round(b["w_trench_m"], 2),
                    "CAPEX Cable [kUSD/km]": round(b["capex_cable"] / 1e3, 2),
                    "CAPEX Zanja [kUSD/km]": round(b["capex_trench"] / 1e3, 2),
                    "OPEX 25a [kUSD/km]": round(b["opex_npv"] / 1e3, 2),
                    "VPN Total [kUSD/km]": round(b["npv_total"] / 1e3, 2),
                    "Tmax [°C]": round(b["T_max"], 2),
                })
            df_b = pd.DataFrame(rows_b)
            st.session_state["opt_b_df"] = df_b

        if st.session_state.get("opt_b_df") is not None:
            df_b = st.session_state["opt_b_df"]
            feas_b = df_b[df_b["Factible"]]
            if not feas_b.empty:
                win_b = feas_b.sort_values("VPN Total [kUSD/km]").iloc[0]
                st.success(f"Configuración óptima factible: **{win_b['Configuración']}** | VPN = **{win_b['VPN Total [kUSD/km]']:,.2f} kUSD/km** | Tmax = {win_b['Tmax [°C]']} °C")
            st.dataframe(df_b, width="stretch")

            fig_b, (axb1, axb2) = plt.subplots(1, 2, figsize=(13.5, 4.2), dpi=130)
            y_pos = np.arange(len(df_b))
            c1_v = df_b["CAPEX Cable [kUSD/km]"].values
            c2_v = df_b["CAPEX Zanja [kUSD/km]"].values
            op_v = df_b["OPEX 25a [kUSD/km]"].values
            axb1.barh(y_pos, c1_v, color="#1e3a5f", label="CAPEX Cable")
            axb1.barh(y_pos, c2_v, left=c1_v, color="#475569", label="CAPEX Zanja")
            axb1.barh(y_pos, op_v, left=c1_v + c2_v, color="#d97706", label="OPEX 25a")
            axb1.set_yticks(y_pos); axb1.set_yticklabels(df_b["Configuración"], fontsize=7.5)
            axb1.set_xlabel("kUSD/km"); axb1.set_title("Estructura de costos"); axb1.legend(fontsize=7.5)

            cols_t = ["#059669" if f else "#dc2626" for f in df_b["Factible"]]
            axb2.barh(y_pos, df_b["Tmax [°C]"], color=cols_t)
            axb2.axvline(econ.t_limit, color="k", ls="--", label=f"Límite {econ.t_limit:.0f} °C")
            axb2.set_yticks(y_pos); axb2.set_yticklabels([])
            axb2.set_xlabel("Tmax [°C]"); axb2.set_title("Verificación térmica"); axb2.legend(fontsize=8)
            fig_b.tight_layout()
            st.pyplot(fig_b, width="stretch", alt="Comparativa de calibres Caso (b)")
            plt.close(fig_b)

    # ------------------------------------------------------------------
    # CASO (c): Carga Óptima (Ley de Kelvin 2D)
    # ------------------------------------------------------------------
    with tab_c:
        st.markdown("Minimiza el VPN unitario `[USD / (MVA·km)]` optimizando conjuntamente geometría y corriente $I$.")
        kc1, kc2, kc3 = st.columns(3)
        ik_min = kc1.number_input("I_min [A]", 200.0, 1000.0, 400.0, key="oc_imin")
        ik_max = kc2.number_input("I_max [A]", 800.0, 2000.0, 1500.0, key="oc_imax")
        cal_c = kc3.selectbox("Calibre [mm²]", sorted(CABLE_CATALOG.keys()), index=5, key="oc_cal")

        if st.button("Ejecutar estudio Kelvin 2D Caso (c)", type="primary", key="btn_opt_c"):
            bounds_c = np.vstack([ctx.opt_bounds, np.array([[float(ik_min), float(ik_max)]])])

            def _eval_c(Z: np.ndarray) -> dict[str, np.ndarray]:
                X, Iv = Z[:, :6], Z[:, 6]
                r = eval_pinn_9d_batch(ctx, model_9d, X, Iv, caliber_mm2=int(cal_c), rho_soil=econ.rho_soil, econ=econ)
                mva_eff = np.sqrt(3.0) * econ.v_ll_kv * (Iv / 1000.0) * econ.pf_sys * econ.daily_lf
                vpn_u = r["npv_total"] / np.maximum(mva_eff, 1.0)
                return {"obj": vpn_u, "viol": np.maximum(r["T_max"] - econ.t_limit, 0.0), "mva_eff": mva_eff, "I_A": Iv, **r}

            res_c = {
                "SLSQP (Clásico)": optimize_slsqp(_eval_c, bounds_c, n_starts=3, maxiter=45),
                "DE (Evolutivo)": optimize_de(_eval_c, bounds_c, pop_size=32, n_gen=40),
            }
            st.session_state["opt_c_res"] = {"res": res_c, "imin": float(ik_min), "imax": float(ik_max), "cal": int(cal_c)}

        if st.session_state.get("opt_c_res"):
            oc = st.session_state["opt_c_res"]
            rows_c = [
                {
                    "Algoritmo": n,
                    "I* óptima [A]": round(r["best"]["I_A"], 1),
                    "MVA ef. [MVA]": round(r["best"]["mva_eff"], 1),
                    "Tmax [°C]": round(r["best"]["T_max"], 2),
                    "VPN Unit. [USD/MVA·km]": round(r["best"]["obj"], 1),
                    "Evals": r["n_evals"],
                    "Tiempo [s]": round(r["wall_s"], 2),
                }
                for n, r in oc["res"].items()
            ]
            st.dataframe(rows_c, width="stretch")

            best_k = min(oc["res"], key=lambda k: oc["res"][k]["best"]["obj"])
            x_opt_c = oc["res"][best_k]["best"]["x"][:6]
            I_grid = np.linspace(oc["imin"], oc["imax"], 100)
            rk = eval_pinn_9d_batch(ctx, model_9d, np.repeat(x_opt_c[None, :], len(I_grid), axis=0), I_grid, caliber_mm2=oc["cal"], rho_soil=econ.rho_soil, econ=econ)
            mva_g = np.sqrt(3.0) * econ.v_ll_kv * (I_grid / 1000.0) * econ.pf_sys * econ.daily_lf
            feas_k = rk["T_max"] <= econ.t_limit
            fig_c, axc = plt.subplots(figsize=(8.8, 3.8), dpi=130)
            axc.plot(I_grid, rk["capex_total"] / mva_g, "--", color="#334155", label="CAPEX / MVA·km")
            axc.plot(I_grid, rk["opex_npv"] / mva_g, ":", color="#d97706", label="OPEX / MVA·km")
            axc.plot(I_grid[feas_k], (rk["npv_total"] / mva_g)[feas_k], "-", color="#059669", lw=2.2, label="Total factible")
            axc.set_xlabel("Corriente I [A]"); axc.set_ylabel("USD / (MVA·km)"); axc.set_title("Curva de Kelvin 2D"); axc.grid(True, alpha=0.3); axc.legend()
            fig_c.tight_layout()
            st.pyplot(fig_c, width="stretch", alt="Curva de Kelvin 2D")
            plt.close(fig_c)

    # ------------------------------------------------------------------
    # CASO (d): Pareto y Robustez Monte Carlo
    # ------------------------------------------------------------------
    with tab_d:
        st.markdown("Explora la frontera de Pareto CAPEX vs. OPEX mediante LHS y cuantifica la probabilidad de falla bajo incertidumbre en $\\rho_{\\text{soil}}$.")
        dc1, dc2, dc3, dc4 = st.columns(4)
        n_par = dc1.number_input("Muestras Pareto LHS", 500, 10000, 3000, step=500, key="od_npar")
        n_mc = dc2.number_input("Escenarios Monte Carlo", 1000, 20000, 5000, step=1000, key="od_nmc")
        rs_mu = dc3.number_input("Media ρ_soil [K·m/W]", 0.8, 3.0, 1.2, key="od_mu")
        rs_sd = dc4.number_input("Desv. std ρ_soil", 0.05, 0.8, 0.25, key="od_sd")

        if st.button("Ejecutar Pareto + Robustez Monte Carlo", type="primary", key="btn_opt_d"):
            t0_d = time.perf_counter()
            u_p = qmc.LatinHypercube(d=6, seed=123).random(int(n_par))
            X_p = repair_x(ctx.opt_bounds[:, 0] + u_p * (ctx.opt_bounds[:, 1] - ctx.opt_bounds[:, 0]), ctx.opt_bounds)
            r_p = eval_pinn_9d_batch(ctx, model_9d, X_p, 1200.0, caliber_mm2=1600, rho_soil=float(rs_mu), econ=econ)

            rng_mc = np.random.default_rng(2026)
            rs_mc = np.clip(rng_mc.normal(float(rs_mu), float(rs_sd), size=int(n_mc)), 0.6, 2.5)
            # Determinista vs Robusto P99
            res_det = optimize_de(
                lambda X: {"obj": eval_pinn_9d_batch(ctx, model_9d, X, 1200.0, 1600, float(rs_mu), econ=econ)["npv_total"], "viol": np.maximum(eval_pinn_9d_batch(ctx, model_9d, X, 1200.0, 1600, float(rs_mu), econ=econ)["T_max"] - econ.t_limit, 0.0)},
                ctx.opt_bounds, pop_size=28, n_gen=30, seed=11,
            )
            rho_p99 = float(np.percentile(rs_mc, 99))
            res_rob = optimize_de(
                lambda X: {"obj": eval_pinn_9d_batch(ctx, model_9d, X, 1200.0, 1600, rho_p99, econ=econ)["npv_total"], "viol": np.maximum(eval_pinn_9d_batch(ctx, model_9d, X, 1200.0, 1600, rho_p99, econ=econ)["T_max"] - econ.t_limit, 0.0)},
                ctx.opt_bounds, pop_size=28, n_gen=30, seed=17,
            )
            T_det_mc = eval_pinn_9d_batch(ctx, model_9d, np.repeat(res_det["best"]["x"][None, :], int(n_mc), axis=0), 1200.0, 1600, rs_mc, econ=econ)["T_max"]
            T_rob_mc = eval_pinn_9d_batch(ctx, model_9d, np.repeat(res_rob["best"]["x"][None, :], int(n_mc), axis=0), 1200.0, 1600, rs_mc, econ=econ)["T_max"]
            st.session_state["opt_d_res"] = {
                "r_p": r_p, "T_det": T_det_mc, "T_rob": T_rob_mc,
                "p_fail_det": 100.0 * float(np.mean(T_det_mc > econ.t_limit)),
                "p_fail_rob": 100.0 * float(np.mean(T_rob_mc > econ.t_limit)),
                "elapsed_s": time.perf_counter() - t0_d,
            }

        if st.session_state.get("opt_d_res"):
            od = st.session_state["opt_d_res"]
            k1, k2, k3 = st.columns(3)
            k1.metric("P(falla) diseño determinista", f"{od['p_fail_det']:.2f} %")
            k2.metric("P(falla) diseño robusto P99", f"{od['p_fail_rob']:.2f} %")
            k3.metric("Tiempo total PINN 9D", f"{od['elapsed_s']:.2f} s")

            rp = od["r_p"]
            feas_p = rp["T_max"] <= econ.t_limit
            fig_d, (axd1, axd2) = plt.subplots(1, 2, figsize=(12.5, 4.0), dpi=130)
            sc = axd1.scatter(rp["capex_total"][feas_p] / 1e3, rp["opex_npv"][feas_p] / 1e3, c=rp["T_max"][feas_p], cmap="viridis", s=10, alpha=0.6)
            plt.colorbar(sc, ax=axd1, label="Tmax [°C]")
            axd1.set_title("Frontera de Pareto factible (CAPEX vs OPEX)"); axd1.set_xlabel("CAPEX [kUSD/km]"); axd1.set_ylabel("OPEX 25a [kUSD/km]"); axd1.grid(True, alpha=0.3)

            axd2.hist(od["T_det"], bins=35, alpha=0.55, color="#dc2626", label=f"Determinista (falla={od['p_fail_det']:.1f}%)")
            axd2.hist(od["T_rob"], bins=35, alpha=0.55, color="#059669", label=f"Robusto P99 (falla={od['p_fail_rob']:.1f}%)")
            axd2.axvline(econ.t_limit, color="k", ls="--", label=f"Límite {econ.t_limit:.0f} °C")
            axd2.set_title("Distribución Monte Carlo de Tmax"); axd2.set_xlabel("Tmax [°C]"); axd2.set_ylabel("Escenarios"); axd2.legend(fontsize=8)
            fig_d.tight_layout()
            st.pyplot(fig_d, width="stretch", alt="Pareto y Monte Carlo Caso (d)")
            plt.close(fig_d)
