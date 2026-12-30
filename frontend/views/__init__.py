"""Vistas modulares de la aplicación Streamlit de ``PINN_V4``."""

from frontend.views.case_studio import render_case_studio
from frontend.views.compare_view import render_compare_view
from frontend.views.dashboard_view import render_dashboard_view
from frontend.views.docs_view import render_docs_view
from frontend.views.optimization_view import render_optimization_view
from frontend.views.runner_view import render_runner_view

__all__ = [
    "render_case_studio",
    "render_compare_view",
    "render_dashboard_view",
    "render_docs_view",
    "render_optimization_view",
    "render_runner_view",
]
