"""Vista de mantenimiento para inspeccionar y limpiar ``frontend/workspace/``."""

from __future__ import annotations

import streamlit as st  # type: ignore

from frontend.state import WorkspaceStore


def render_workspace_view(store: WorkspaceStore) -> None:
    st.caption(
        "Administra únicamente `frontend/workspace/runs/` y `frontend/workspace/user_cases/`. "
        "El catálogo oficial (`cases/`) y los resultados de cuadernos "
        "(`notebooks_campaign/campaign_workspace/`, `notebooks/tutorial_workspace/`, `notebooks_CYME/cymcap_workspace/`) "
        "son de solo lectura y permanecen fuera del alcance de este gestor."
    )

    pending_msg = st.session_state.pop("ws_cleanup_msg", None)
    if pending_msg:
        st.success(pending_msg, icon=":material/check_circle:")

    inv = store.list_workspace_inventory()
    user_cases = inv["user_cases"]
    runs = inv["runs"]

    total_bytes = sum(c["size_bytes"] for c in user_cases) + sum(r["size_bytes"] for r in runs)
    total_mb = total_bytes / (1024.0 * 1024.0)

    temps = [r for r in runs if r["category"] == "temporal"]
    temps_mb = sum(r["size_bytes"] for r in temps) / (1024.0 * 1024.0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Casos en user_cases/", len(user_cases))
    c2.metric("Corridas en runs/", len(runs))
    c3.metric("Espacio en workspace", f"{total_mb:.1f} MB")
    c4.metric("Temporales limpiables", len(temps), delta=f"{temps_mb:.1f} MB", delta_color="off")

    with st.container(border=True):
        st.subheader("Limpieza rápida")
        if st.button(
            f"Limpiar temporales (_mm, _tmp, _opt) ({len(temps)} · {temps_mb:.1f} MB)",
            icon=":material/mop:",
            disabled=(len(temps) == 0),
            width="content",
            key="ws_btn_clean_temps",
        ):
            deleted = sum(1 for r in temps if store.delete_run(r["name"]))
            st.session_state["ws_cleanup_msg"] = f"Se eliminaron {deleted} carpetas temporales ({temps_mb:.1f} MB liberados)."
            st.rerun()

    tab_runs, tab_cases = st.tabs(["Corridas en runs/", "Casos en user_cases/"])

    with tab_runs:
        all_cats = sorted({r["category"] for r in runs})
        if all_cats:
            selected_cats = st.pills(
                "Filtrar por categoría",
                options=all_cats,
                default=all_cats,
                selection_mode="multi",
                key="ws_run_cat_filter",
            )
            filtered_runs = [r for r in runs if r["category"] in (selected_cats or [])]
        else:
            filtered_runs = []

        if filtered_runs:
            table_runs = [
                {
                    "Corrida": r["name"],
                    "Categoría": r["category"],
                    "Tamaño (MB)": r["size_mb"],
                    "Modificado": r["modified"],
                    "Descripción": r["reason"],
                }
                for r in filtered_runs
            ]
            st.dataframe(
                table_runs,
                width="stretch",
                hide_index=True,
                alt="Inventario de corridas en workspace",
            )
        else:
            st.info("No hay corridas en `frontend/workspace/runs/` para los filtros seleccionados.", icon=":material/info:")

        with st.container(border=True):
            st.subheader("Eliminación selectiva de corridas")
            selectable_runs = [r["name"] for r in filtered_runs]
            selected_runs = st.multiselect(
                "Corridas a eliminar",
                options=selectable_runs,
                key="ws_sel_runs",
            )
            confirm_runs = st.checkbox(
                "Confirmar eliminación permanente de las corridas seleccionadas",
                key="ws_confirm_runs",
            )
            if st.button(
                "Eliminar corridas seleccionadas",
                type="primary",
                icon=":material/delete:",
                disabled=not (selected_runs and confirm_runs),
                key="ws_btn_del_runs",
            ):
                deleted = sum(1 for name in selected_runs if store.delete_run(name))
                st.session_state["ws_sel_runs"] = []
                st.session_state["ws_confirm_runs"] = False
                st.session_state["ws_cleanup_msg"] = f"Se eliminaron {deleted} corridas de `frontend/workspace/runs/`."
                st.rerun()

    with tab_cases:
        if user_cases:
            table_cases = [
                {
                    "Archivo": c["name"],
                    "Tamaño (KB)": c["size_kb"],
                    "Modificado": c["modified"],
                }
                for c in user_cases
            ]
            st.dataframe(
                table_cases,
                width="stretch",
                hide_index=True,
                alt="Casos de usuario en workspace",
            )
        else:
            st.info("No hay casos en `frontend/workspace/user_cases/`.", icon=":material/info:")

        with st.container(border=True):
            st.subheader("Eliminación selectiva de casos de usuario")
            selected_cases = st.multiselect(
                "Casos de usuario a eliminar",
                options=[c["name"] for c in user_cases],
                key="ws_sel_cases",
            )
            confirm_cases = st.checkbox(
                "Confirmar eliminación permanente de los casos seleccionados",
                key="ws_confirm_cases",
            )
            if st.button(
                "Eliminar casos seleccionados",
                type="primary",
                icon=":material/delete:",
                disabled=not (selected_cases and confirm_cases),
                key="ws_btn_del_cases",
            ):
                deleted = sum(1 for name in selected_cases if store.delete_user_case(name))
                st.session_state["ws_sel_cases"] = []
                st.session_state["ws_confirm_cases"] = False
                st.session_state["ws_cleanup_msg"] = f"Se eliminaron {deleted} casos de `frontend/workspace/user_cases/`."
                st.rerun()

        st.caption("Los 29 casos oficiales en `cases/` y los de cuadernos no aparecen aquí y permanecen siempre protegidos.")
