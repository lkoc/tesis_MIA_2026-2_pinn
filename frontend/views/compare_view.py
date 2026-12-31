"""Vista 3: Comparación interactiva de artefactos, mapas 2D, cortes 1D y comparativa multi-método."""

from __future__ import annotations

import io
import time
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st  # type: ignore

from pinn_thermal.core.evaluation import evaluate_model
from pinn_thermal.core.iec60287 import (
    IEC60287Solver,
    IEC60502CorrectionFactorSolver,
    compute_equivalent_soil_conductivity,
)
from pinn_thermal.fem.runner import FEniCSxAdapter
from pinn_thermal.visualization.grids import GridSampler
from pinn_thermal.visualization.plots import InteractivePlotter, StaticPlotter
from frontend.state import WorkspaceStore


def _render_multimethod_tab(store: WorkspaceStore, runs: list[dict]) -> None:
    st.subheader("Comparativa Multi-Método: FEM (Externa / Interna) + IEC (60287 / 60502-2) + PINNs")
    problems = store.list_all_problems(extra_dirs=st.session_state.get("custom_case_dirs", []))
    if not problems:
        st.warning("No hay casos disponibles.")
        return

    p_labels = [f"[{p['category']}] {p['id']} — {p['title']}" for p in problems]
    p_idx = st.selectbox("Caso físico a comparar", range(len(problems)), format_func=lambda i: p_labels[i], key="mm_prob")
    problem = store.load_problem(problems[p_idx]["path"])
    has_cond = any(r.kind == "conductor" for r in problem.regions)

    methods = st.pills(
        "Métodos a incluir en la comparativa",
        [
            "FEM Externa (FEniCSx)",
            "FEM Interna (PythonP2FEMSolver)",
            "IEC 60287 (Resistencias: k_eq, k_harm, k_nativo)",
            "IEC 60502-2 (Tablas y factores)",
            "PINNs (corridas seleccionadas)",
        ],
        default=["FEM Interna (PythonP2FEMSolver)", "IEC 60287 (Resistencias: k_eq, k_harm, k_nativo)", "IEC 60502-2 (Tablas y factores)"],
        selection_mode="multi",
    )

    matching_pinn_runs = [r for r in runs if r["kind"] == "pinn" and r["case"] == problem.id]
    pinn_sel: list[str] = []
    if "PINNs (corridas seleccionadas)" in (methods or []):
        if matching_pinn_runs:
            pinn_opts = {f"[{r['source']}] {r['run_id']} ({r['architecture']})": r for r in matching_pinn_runs}
            pinn_sel = st.multiselect("Corridas PINN para este caso", list(pinn_opts.keys()), default=list(pinn_opts.keys())[:3])
        else:
            pinn_opts = {}
            st.info(f"No hay corridas PINN registradas para `{problem.id}` en las fuentes activas.")
    else:
        pinn_opts = {}

    mc1, mc2 = st.columns(2)
    t_lim = mc1.number_input("T_lim para ampacidad [°C]", 60.0, 110.0, 90.0, key="mm_tlim")
    fem_lvl = mc2.slider("Nivel FEM (si se ejecuta bajo demanda)", 1, 3, 2, key="mm_fem_lvl")

    if st.button("Ejecutar comparativa multi-método", type="primary", width="content"):
        rows: list[dict] = []
        if not has_cond and any("IEC" in m for m in (methods or [])):
            st.warning(f"El caso `{problem.id}` no tiene regiones `conductor`; los métodos IEC fueron omitidos.")

        if "FEM Externa (FEniCSx)" in (methods or []):
            t0 = time.perf_counter()
            try:
                art_fe = FEniCSxAdapter(mode="wsl").solve(problem, output_dir=store.runs_dir / f"_mm_fen_{problem.id}_L{fem_lvl}", level=fem_lvl)
                rows.append({
                    "Método / Arquitectura": f"FEM Externa (FEniCSx L{fem_lvl})",
                    "Tipo": "FEM Externa",
                    "Tmax [°C]": round(float(art_fe.result.get("Tmax_C", float("nan"))), 3),
                    "Ampacidad I* [A]": None,
                    "Balance [%]": round(float(art_fe.result.get("balance_pct", float("nan"))), 4),
                    "Tiempo [s]": round(time.perf_counter() - t0, 3),
                })
            except Exception as exc:
                st.error(f"FEM Externa no disponible: {exc}")

        if "FEM Interna (PythonP2FEMSolver)" in (methods or []):
            t0 = time.perf_counter()
            art_py = FEniCSxAdapter(mode="python").solve(problem, output_dir=store.runs_dir / f"_mm_py_{problem.id}_L{fem_lvl}", level=fem_lvl)
            rows.append({
                "Método / Arquitectura": f"FEM Interna (Python P2 L{fem_lvl})",
                "Tipo": "FEM Interna",
                "Tmax [°C]": round(float(art_py.result.get("Tmax_C", float("nan"))), 3),
                "Ampacidad I* [A]": None,
                "Balance [%]": round(float(art_py.result.get("balance_pct", float("nan"))), 4),
                "Tiempo [s]": round(time.perf_counter() - t0, 3),
            })

        if has_cond and "IEC 60287 (Resistencias: k_eq, k_harm, k_nativo)" in (methods or []):
            eq = compute_equivalent_soil_conductivity(problem)
            solver_60287 = IEC60287Solver()
            for lbl, kv in (("k_eq aritm.", eq.k_eq_arithmetic), ("k_harm", eq.k_eq_harmonic), ("k_nativo", eq.k_native)):
                t0 = time.perf_counter()
                res_t = solver_60287.solve_temperature_fixed_power(problem, k_soil_W_mK=kv)
                res_i = solver_60287.solve_ampacity(problem, T_limit_C=t_lim, k_soil_W_mK=kv)
                rows.append({
                    "Método / Arquitectura": f"IEC 60287 ({lbl}, k={kv:.3f})",
                    "Tipo": "IEC Resistencias",
                    "Tmax [°C]": round(float(res_t.Tmax_C), 3),
                    "Ampacidad I* [A]": round(float(res_i.current_A), 2),
                    "Balance [%]": 0.0,
                    "Tiempo [s]": round(time.perf_counter() - t0, 4),
                })

        if has_cond and "IEC 60502-2 (Tablas y factores)" in (methods or []):
            eq = compute_equivalent_soil_conductivity(problem)
            t0 = time.perf_counter()
            res_502 = IEC60502CorrectionFactorSolver().solve(problem, k_soil_W_mK=eq.k_eq_arithmetic, T_limit_C=t_lim)
            rows.append({
                "Método / Arquitectura": "IEC 60502-2 (Tablas + factores)",
                "Tipo": "IEC Tablas",
                "Tmax [°C]": round(float(res_502.Tmax_at_nominal_C), 3),
                "Ampacidad I* [A]": round(float(res_502.I_rated_A), 2),
                "Balance [%]": None,
                "Tiempo [s]": round(time.perf_counter() - t0, 4),
            })

        for pk in pinn_sel:
            r = pinn_opts[pk]
            rows.append({
                "Método / Arquitectura": f"PINN {r['architecture']} ({r['run_id'][:18]})",
                "Tipo": "PINN",
                "Tmax [°C]": round(float(r["Tmax_C"]), 3) if r["Tmax_C"] is not None else None,
                "Ampacidad I* [A]": None,
                "Balance [%]": round(float(r["balance_pct"]), 4) if r["balance_pct"] is not None else None,
                "Tiempo [s]": round(float(r["elapsed_s"]), 2) if r["elapsed_s"] is not None else None,
            })

        if rows:
            df = pd.DataFrame(rows)
            ref_tmax = df["Tmax [°C]"].dropna().iloc[0] if not df["Tmax [°C]"].dropna().empty else None
            if ref_tmax is not None:
                df["ΔTmax vs 1.º [K]"] = (df["Tmax [°C]"] - ref_tmax).round(3)
            st.dataframe(df, width="stretch")

            fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=130)
            valid_t = df.dropna(subset=["Tmax [°C]"])
            if not valid_t.empty:
                ax.barh(valid_t["Método / Arquitectura"], valid_t["Tmax [°C]"], color="#17365D")
                ax.set_xlabel("Tmax [°C]")
                ax.set_title(f"Comparativa de Tmax por método — {problem.id}")
                fig.tight_layout()
                st.pyplot(fig, width="stretch", alt=f"Comparativa Tmax multi-método en {problem.id}")
                plt.close(fig)

            csv_buf = io.StringIO()
            df.to_csv(csv_buf, index=False)
            st.download_button("Descargar tabla comparativa CSV", data=csv_buf.getvalue(), file_name=f"comparativa_{problem.id}.csv", mime="text/csv")


def render_compare_view(store: WorkspaceStore) -> None:
    st.caption("Compare corridas del workspace, campañas experimentales (Etapas 1-4), referencias FEM y métodos IEC.")

    sources = st.pills(
        "Fuentes de corridas",
        ["workspace", "campaign", "tutorial", "cymcap", "fem_cache"],
        default=["workspace"],
        selection_mode="multi",
        help="Seleccione una o más fuentes para listar sus corridas.",
    )
    runs = store.list_runs(
        sources=tuple(sources or ["workspace"]),
        extra_dirs=st.session_state.get("custom_run_dirs", []),
    )

    tab_campos, tab_multi = st.tabs(
        [
            "Campos 2D, Cortes 1D y Convergencia",
            "Comparativa Multi-Método (FEM + IEC + PINNs)",
        ]
    )

    with tab_multi:
        _render_multimethod_tab(store, runs)

    with tab_campos:
        if not runs:
            st.info("No existen corridas en las fuentes seleccionadas. Ejecute un modelo o active `campaign` / `fem_cache`.")
            return

        st.subheader("Tabla resumen de corridas")
        st.dataframe(
            [
                {
                    "run_id": r["run_id"],
                    "fuente": r["source"],
                    "tipo": r["kind"],
                    "caso": r["case"],
                    "modelo": r["architecture"],
                    "Tmax [°C]": r["Tmax_C"],
                    "Balance [%]": r["balance_pct"],
                    "NRMSE [%]": r["nrmse_pct"],
                    "Tiempo [s]": r["elapsed_s"],
                    "Dispositivo": r["device"],
                }
                for r in runs
            ],
            width="stretch",
        )

        run_map = {f"[{r['source']}] {r['run_id']}": r for r in runs}
        run_keys = list(run_map.keys())
        selected_keys = st.multiselect("Seleccionar soluciones para visualizar/comparar", run_keys, default=run_keys[: min(3, len(run_keys))])
        if not selected_keys:
            return

        primary_key = st.selectbox("Solución principal para mapa 2D", selected_keys)
        ref_choices = ["(Ninguna — usar exacta analítica si existe)"] + [k for k in run_keys if k != primary_key]
        ref_key = st.selectbox("Referencia de contraste (p. ej. FEM FEniCSx)", ref_choices)

        primary_art = store.load_run(run_map[primary_key]["path"])
        ref_art = store.load_run(run_map[ref_key]["path"]) if ref_key != ref_choices[0] else None

        c1, c2, c3 = st.columns(3)
        res_nx = c1.slider("Resolución X/Y de grilla", 80, 300, 150)
        show_flux = c2.checkbox("Mostrar vectores de flujo q", value=False)
        show_err = c3.checkbox("Mostrar mapa de error T - T_ref", value=ref_art is not None)

        grid = GridSampler.sample_artifact_grid(
            primary_art,
            nx=res_nx,
            ny=res_nx,
            with_flux=show_flux,
            reference_predictor=ref_art,
        )
        fig2d = InteractivePlotter.temperature_figure(
            grid,
            primary_art.problem,
            title=f"{primary_key} ({primary_art.architecture})",
            show_flux_quiver=show_flux,
            show_error=show_err,
        )
        st.plotly_chart(fig2d, width="stretch", config={"scrollZoom": True, "displaylogo": False})

        if ref_art is not None and primary_art.kind == "pinn" and primary_art.model is not None and primary_art.problem.physics_sha256 == ref_art.problem.physics_sha256:
            pts, _, _ = primary_art.problem.evaluation()
            ref_vals = ref_art.predict(pts)["T"]
            cross_rep, _ = evaluate_model(primary_art.model, reference=ref_vals, reference_label=ref_key, include_audit=False)
            st.json({"comparacion_contra_referencia": cross_rep})

        st.subheader("Perfil 1D a lo largo de una recta (Start -> End)")
        x0, x1, y0, y1 = primary_art.problem.bounds
        lc1, lc2, lc3, lc4 = st.columns(4)
        sx = lc1.number_input("x inicio [m]", value=float(x0))
        sy = lc2.number_input("y inicio [m]", value=float(0.5 * (y0 + y1)))
        ex = lc3.number_input("x fin [m]", value=float(x1))
        ey = lc4.number_input("y fin [m]", value=float(0.5 * (y0 + y1)))

        predictors = {}
        for k in selected_keys:
            art = store.load_run(run_map[k]["path"])
            if art.problem.bounds == primary_art.problem.bounds:
                predictors[f"{k} ({art.architecture})"] = art
        if predictors:
            cut = GridSampler.sample_line_cut(predictors, primary_art.problem, (sx, sy), (ex, ey))
            st.plotly_chart(InteractivePlotter.line_cut_figure(cut), width="stretch")

        histories = {}
        for k in selected_keys:
            art = store.load_run(run_map[k]["path"])
            if art.result.get("history"):
                histories[f"{k} ({art.architecture})"] = art.result["history"]
        if histories:
            loss_metric = st.segmented_control("Métrica de convergencia", ["total", "pde", "bc", "interface", "energy"], default="total")
            st.plotly_chart(InteractivePlotter.convergence_figure(histories, metric=loss_metric or "total"), width="stretch")

        if st.button("Exportar lámina PNG estática de publicación", width="content"):
            out_png = run_map[primary_key]["path"] / "publicacion_2d.png"
            StaticPlotter.plot_temperature_field(grid, primary_art.problem, title=f"{primary_art.problem.title} ({primary_art.architecture})", output_path=out_png)
            st.success(f"Exportado: `{out_png}`")
