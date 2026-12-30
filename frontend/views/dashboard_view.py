"""Vista principal: Dashboard de estado, campaña experimental y rutas externas."""

from __future__ import annotations

import json
from pathlib import Path
import streamlit as st  # type: ignore

import pinn_thermal.models  # noqa: F401
from pinn_thermal.core.base_model import ModelRegistry
from pinn_thermal.core.device import DeviceManager
from pinn_thermal.fem.runner import FEniCSxAdapter
from frontend.folder_picker import pick_folder_dialog
from frontend.state import WorkspaceStore


@st.cache_data(ttl=30)
def _load_campaign_summary(campaign_dir_str: str) -> dict | None:
    p = Path(campaign_dir_str) / "CAMPAIGN_UNIFIED_RANKING.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def render_dashboard_view(store: WorkspaceStore) -> None:
    st.caption(
        "Plataforma unificada para diseño de casos 2D, entrenamiento e inferencia PINN "
        "(directo, inverso y paramétrico 9D), verificación FEM P2 y optimización CAPEX+OPEX."
    )

    extra_case_dirs = st.session_state.get("custom_case_dirs", [])
    extra_run_dirs = st.session_state.get("custom_run_dirs", [])

    problems = store.list_all_problems(extra_dirs=extra_case_dirs)
    models = ModelRegistry.list_models()
    runs_ws = store.list_runs(sources=("workspace",), extra_dirs=extra_run_dirs)
    ckpts_9d = store.list_parametric_checkpoints()
    hw = DeviceManager.describe()
    fem_info = FEniCSxAdapter().is_available()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Casos JSON disponibles", len(problems), help="Catálogo oficial (29) + user_cases + carpetas personalizadas.")
    c2.metric("Arquitecturas PINN", len(models), help="Modelos registrados en ModelRegistry.")
    c3.metric("Corridas en workspace", len(runs_ws), help="Artefactos PINN y FEM en frontend/workspace/runs.")
    c4.metric("Checkpoints 9D", len(ckpts_9d), help="Modelos paramétricos 9D (V1..V4) detectados.")

    col_env1, col_env2 = st.columns(2)
    with col_env1:
        with st.container(border=True):
            st.subheader("Hardware y aceleración")
            avail = [k for k, v in hw["backends"].items() if v.get("available")]
            st.markdown(f"- **Dispositivo recomendado:** `{hw['recommended_device']}`")
            st.markdown(f"- **Backends PyTorch:** `{', '.join(avail)}`")
    with col_env2:
        with st.container(border=True):
            st.subheader("Motores FEM P2 disponibles")
            if fem_info.get("available"):
                st.success(f"FEniCSx activo ({fem_info.get('backend')}) + respaldo PythonP2FEMSolver", icon=":material/check_circle:")
            else:
                st.info("FEniCSx no detectado; respaldo activo: PythonP2FEMSolver (NumPy + SciPy SuperLU)", icon=":material/info:")

    with st.container(border=True):
        st.subheader("Carpetas externas de casos y corridas")
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("**Carpetas adicionales de casos JSON**")
            if st.button("Seleccionar carpeta de casos...", icon=":material/folder_open:", key="btn_pick_case_dir", width="content"):
                picked = pick_folder_dialog("Seleccionar carpeta de casos JSON", initial_dir=store.repo_root)
                if picked and picked not in extra_case_dirs:
                    st.session_state["custom_case_dirs"] = [*extra_case_dirs, picked]
                    st.rerun()
            if extra_case_dirs:
                for idx, folder in enumerate(extra_case_dirs):
                    fc_a, fc_b = st.columns([5, 1], vertical_alignment="center")
                    fc_a.code(folder, language=None)
                    if fc_b.button("", icon=":material/close:", key=f"rm_case_dir_{idx}", help="Quitar carpeta"):
                        st.session_state["custom_case_dirs"] = [d for i, d in enumerate(extra_case_dirs) if i != idx]
                        st.rerun()
            else:
                st.caption("Ninguna carpeta externa agregada.")
        with cc2:
            st.markdown("**Carpetas adicionales de corridas**")
            if st.button("Seleccionar carpeta de corridas...", icon=":material/folder_open:", key="btn_pick_run_dir", width="content"):
                picked = pick_folder_dialog("Seleccionar carpeta de corridas", initial_dir=store.repo_root)
                if picked and picked not in extra_run_dirs:
                    st.session_state["custom_run_dirs"] = [*extra_run_dirs, picked]
                    st.rerun()
            if extra_run_dirs:
                for idx, folder in enumerate(extra_run_dirs):
                    fr_a, fr_b = st.columns([5, 1], vertical_alignment="center")
                    fr_a.code(folder, language=None)
                    if fr_b.button("", icon=":material/close:", key=f"rm_run_dir_{idx}", help="Quitar carpeta"):
                        st.session_state["custom_run_dirs"] = [d for i, d in enumerate(extra_run_dirs) if i != idx]
                        st.rerun()
            else:
                st.caption("Ninguna carpeta externa agregada.")

    camp = _load_campaign_summary(str(store.campaign_dir))
    if camp and isinstance(camp, dict):
        st.subheader("Ranking unificado de la campaña experimental (OE2)")
        rows = camp.get("final_table") or camp.get("ranking") or camp.get("rows") or []
        if rows:
            st.dataframe(rows, width="stretch")
        with st.expander("Figuras de síntesis de campaña y benchmark FEM interno", expanded=False):
            fig_col1, fig_col2 = st.columns(2)
            p_rank = store.campaign_dir / "campaign_unified_ranking_progression.png"
            p_fem = store.campaign_dir / "stage0b_same_level_timing_breakdown.png"
            if p_rank.is_file():
                fig_col1.image(str(p_rank), caption="Progresión del ranking unificado (Etapas 1-4)", width="stretch")
            if p_fem.is_file():
                fig_col2.image(str(p_fem), caption="Desglose de tiempos FEM interno vs FEniCSx", width="stretch")
    else:
        st.info(
            "No se encontró `CAMPAIGN_UNIFIED_RANKING.json` en `notebooks_campaign/campaign_workspace/`. "
            "Puede explorar igualmente las corridas individuales desde la pestaña de Comparación."
        )
