"""Pruebas automatizadas de arranque y navegación del frontend Streamlit."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_streamlit_frontend_boots_all_four_pages(root_dir: Path) -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")
    app_file = root_dir / "frontend" / "app.py"
    at = st_testing.AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    assert not at.exception, f"Excepción inicializando vista 1: {at.exception}"

    options = list(at.sidebar.radio[0].options)
    for option in [*options[1:], options[0]]:
        at.sidebar.radio[0].set_value(option).run()
        assert not at.exception, f"Excepción en página {option!r}: {at.exception}"


def test_workspace_inventory_and_safe_deletion(tmp_path: Path) -> None:
    from frontend.state import WorkspaceStore

    ws_root = tmp_path / "workspace"
    cases_root = tmp_path / "cases"
    cases_root.mkdir()
    store = WorkspaceStore(ws_root, cases_root)

    (store.user_cases_dir / "mi_caso.json").write_text("{}", encoding="utf-8")
    (store.runs_dir / "_mm_fen_test").mkdir()
    (store.runs_dir / "annulus__M0R__demo").mkdir()

    inv = store.list_workspace_inventory()
    assert len(inv["user_cases"]) == 1
    by_name = {r["name"]: r for r in inv["runs"]}
    assert by_name["_mm_fen_test"]["category"] == "temporal"
    assert by_name["annulus__M0R__demo"]["category"] == "corrida_usuario"

    with pytest.raises(ValueError):
        store.delete_run("../outside")

    assert store.delete_run("_mm_fen_test") is True
    assert not (store.runs_dir / "_mm_fen_test").exists()
    assert store.delete_user_case("mi_caso.json") is True
    assert not (store.user_cases_dir / "mi_caso.json").exists()

    # Verificar que los casos de cuadernos son solo lectura y no se pueden sobreescribir
    from pinn_thermal.visualization.geometry_editor import CaseEditorHelper

    assert store.is_notebook_case(store.tutorial_dir / "user_cases" / "demo.json") is True
    assert store.is_notebook_case(store.cymcap_dataset_dir / "problem.json") is True
    assert store.is_notebook_case(store.campaign_dir / "cases" / "demo.json") is True
    with pytest.raises(PermissionError):
        store.save_case(
            CaseEditorHelper.template_buried_single_cable(),
            target_dir=store.tutorial_dir / "user_cases",
        )
    with pytest.raises(PermissionError):
        store.save_case(
            CaseEditorHelper.template_buried_single_cable(),
            target_dir=store.campaign_dir / "cases",
        )


def test_real_cymcap_9d_and_notebook_sources(root_dir: Path) -> None:
    from frontend.parametric_engine import load_cymcap_9d_context
    from frontend.state import WorkspaceStore

    store = WorkspaceStore(root_dir / "frontend" / "workspace", root_dir / "cases")
    problems = store.list_all_problems()
    cats = {p["category"] for p in problems}
    assert "tutorial" in cats
    assert "cymcap" in cats
    assert all(p["is_readonly"] for p in problems if p["category"] in ("tutorial", "cymcap"))
    assert any(p["id"] == "doble_trifolio_al150_33kv" and p["category"] == "tutorial" and p["is_readonly"] for p in problems)

    cym_runs = store.list_runs(sources=("cymcap",))
    assert isinstance(cym_runs, list)

    camp_runs = store.list_runs(sources=("campaign", "fem_cache"))
    assert len(camp_runs) > 0

    ckpts = store.list_parametric_checkpoints()
    assert isinstance(ckpts, list)
    assert (root_dir / "notebooks_CYME" / "cymcap_workspace" / "runs").is_dir()


def test_workspace_view_renders_without_error(tmp_path: Path) -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")

    def _app() -> None:
        from frontend.state import WorkspaceStore
        from frontend.views.workspace_view import render_workspace_view

        st = __import__("streamlit")
        ws = WorkspaceStore(st.session_state["ws_root"], st.session_state["cases_root"])
        render_workspace_view(ws)

    ws_root = tmp_path / "workspace"
    cases_root = tmp_path / "cases"
    cases_root.mkdir()
    (ws_root / "runs" / "_tmp_demo").mkdir(parents=True)
    (ws_root / "user_cases").mkdir(parents=True)
    (ws_root / "user_cases" / "demo.json").write_text("{}", encoding="utf-8")

    at = st_testing.AppTest.from_function(_app, default_timeout=20)
    at.session_state["ws_root"] = str(ws_root)
    at.session_state["cases_root"] = str(cases_root)
    at.run()
    assert not at.exception, f"Excepción en workspace_view: {at.exception}"
