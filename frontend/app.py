"""Aplicación web interactiva Streamlit para ``PINN_V4`` (``pinn-thermal``).

Ejecutar con::

    streamlit run frontend/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

# Garantiza que ``PINN_V4/src`` y ``PINN_V4/frontend`` sean importables aun sin pip install
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for candidate in (SRC_DIR, ROOT_DIR):
    text = str(candidate)
    if text not in sys.path:
        sys.path.insert(0, text)

import streamlit as st  # type: ignore

from frontend.state import WorkspaceStore
from frontend.views.case_studio import render_case_studio
from frontend.views.compare_view import render_compare_view
from frontend.views.dashboard_view import render_dashboard_view
from frontend.views.docs_view import render_docs_view
from frontend.views.optimization_view import render_optimization_view
from frontend.views.runner_view import render_runner_view
from frontend.views.workspace_view import render_workspace_view


def main() -> None:
    st.set_page_config(
        page_title="PINN_V4 — Laboratorio Térmico 2D",
        page_icon=":material/electric_bolt:",
        layout="wide",
    )

    if "custom_case_dirs" not in st.session_state:
        st.session_state["custom_case_dirs"] = []
    if "custom_run_dirs" not in st.session_state:
        st.session_state["custom_run_dirs"] = []

    store = WorkspaceStore(ROOT_DIR / "frontend" / "workspace", ROOT_DIR / "cases")

    page = st.navigation(
        {
            "Inicio": [
                st.Page(
                    lambda: render_dashboard_view(store),
                    title="Resumen y campaña",
                    icon=":material/dashboard:",
                    url_path="dashboard",
                    help="Estado del entorno, métricas globales, carpetas externas y ranking de campaña.",
                ),
            ],
            "Flujo de trabajo": [
                st.Page(
                    lambda: render_case_studio(store),
                    title="1. Editor de casos y geometría",
                    icon=":material/architecture:",
                    url_path="case_studio",
                    help="Crear, clonar o editar casos JSON 2D de forma gráfica o textual con asesor de configuración.",
                ),
                st.Page(
                    lambda: render_runner_view(store),
                    title="2. Entrenamiento, inferencia y FEM",
                    icon=":material/model_training:",
                    url_path="runner",
                    help="Entrenar o inferir en modo (x,y), inverso y paramétrico; ejecutar FEM y visualizar mallas y colocación.",
                ),
                st.Page(
                    lambda: render_compare_view(store),
                    title="3. Visor y comparación",
                    icon=":material/compare:",
                    url_path="compare",
                    help="Comparar campos 2D, errores frente a FEM, cortes 1D, convergencia e IEC 60287.",
                ),
                st.Page(
                    lambda: render_optimization_view(store),
                    title="4. Optimización CAPEX+OPEX (9D)",
                    icon=":material/tune:",
                    url_path="optimization",
                    help="Optimización tecnoeconómica a 25 años con sustituto 9D, costos unitarios y rangos editables.",
                ),
            ],
            "Mantenimiento": [
                st.Page(
                    lambda: render_workspace_view(store),
                    title="Gestión de workspace",
                    icon=":material/cleaning_services:",
                    url_path="workspace",
                    help="Inspeccionar y limpiar casos en user_cases/ y corridas acumuladas en frontend/workspace/runs/.",
                ),
            ],
            "Documentación": [
                st.Page(
                    lambda: render_docs_view(ROOT_DIR),
                    title="5. Ayuda, metodología y referencias",
                    icon=":material/menu_book:",
                    url_path="docs",
                    help="Guía de uso, catálogo de 18 arquitecturas, metodología OE1-OE5 y referencias.",
                ),
            ],
        },
        position="sidebar",
    )

    st.title(page.title, icon=page.icon)
    page.run()


if __name__ == "__main__":
    main()
