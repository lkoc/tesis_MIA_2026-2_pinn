"""Vista 1: Estudio visual, gráfico y textual para diseñar o modificar casos JSON 2D."""

from __future__ import annotations

import json
from pathlib import Path
import streamlit as st  # type: ignore

from pinn_thermal.visualization.geometry_editor import CaseEditorHelper, load_material_presets
from pinn_thermal.visualization.plots import InteractivePlotter
from frontend.folder_picker import pick_folder_dialog
from frontend.state import WorkspaceStore


def _heterogeneity_widget(prefix: str, field_name: str, default_val: float = 1.0):
    mode = st.selectbox(
        f"Modo de definición para {field_name}",
        ["Constante", "Expresión f(x, y)", "Lógica condicional (piecewise)", "Tabla 1D", "Tabla 2D"],
        key=f"{prefix}_mode",
        help="Define cómo varía la propiedad física en el espacio 2D.",
    )
    if mode == "Constante":
        val = st.number_input(f"Valor constante de {field_name}", value=float(default_val), format="%.6g", key=f"{prefix}_cval")
        return CaseEditorHelper.field_constant(val)
    if mode == "Expresión f(x, y)":
        expr = st.text_input(
            f"Expresión segura en (x, y) para {field_name}",
            value="1.0 + 0.3 * exp(-((x)**2 + (y + 1.0)**2))",
            key=f"{prefix}_expr",
        )
        return CaseEditorHelper.field_expression(expr)
    if mode == "Lógica condicional (piecewise)":
        cond = st.text_input("Condición lógica `when`", value="y <= -1.0 and abs(x) < 0.5", key=f"{prefix}_cond")
        v1 = st.number_input("Valor si se cumple", value=0.5, key=f"{prefix}_pv1")
        v2 = st.number_input("Valor por defecto (`default`)", value=1.2, key=f"{prefix}_pv2")
        return CaseEditorHelper.field_piecewise([(cond, v1)], v2)
    if mode == "Tabla 1D":
        axis = st.selectbox("Eje", ["y", "x"], key=f"{prefix}_t1_axis")
        coords_txt = st.text_input("Coordenadas (separadas por coma)", value="-2.0, -1.0, 0.0", key=f"{prefix}_t1_coords")
        vals_txt = st.text_input("Valores correspondientes", value="0.7, 1.1, 1.5", key=f"{prefix}_t1_vals")
        interp = st.selectbox("Interpolación", ["linear", "nearest", "step"], key=f"{prefix}_t1_int")
        coords = [float(v.strip()) for v in coords_txt.split(",") if v.strip()]
        vals = [float(v.strip()) for v in vals_txt.split(",") if v.strip()]
        return CaseEditorHelper.field_table_1d(axis, coords, vals, interpolation=interp)
    xs_txt = st.text_input("Eje x (coma)", value="-1.5, 0.0, 1.5", key=f"{prefix}_t2_x")
    ys_txt = st.text_input("Eje y (coma)", value="-2.0, -1.0, 0.0", key=f"{prefix}_t2_y")
    mat_txt = st.text_area("Matriz values[iy][ix] (filas JSON)", value="[[0.8, 0.9, 0.8],\n [1.1, 1.3, 1.1],\n [1.5, 1.7, 1.5]]", key=f"{prefix}_t2_m")
    xs = [float(v.strip()) for v in xs_txt.split(",") if v.strip()]
    ys = [float(v.strip()) for v in ys_txt.split(",") if v.strip()]
    return CaseEditorHelper.field_table_2d(xs, ys, json.loads(mat_txt))


def render_case_studio(store: WorkspaceStore) -> None:
    st.caption("Diseñe casos desde cero, edite regiones de forma gráfica o textual y valide la física antes de entrenar.")

    if "editor_doc" not in st.session_state:
        st.session_state["editor_doc"] = CaseEditorHelper.template_buried_single_cable()
    if "editor_source_path" not in st.session_state:
        st.session_state["editor_source_path"] = None

    extra_dirs = st.session_state.get("custom_case_dirs", [])
    problems = store.list_all_problems(extra_dirs=extra_dirs)
    labels = [f"[{p['category']}] {p['id']} — {p['title']}" for p in problems]

    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1], vertical_alignment="bottom")
    with c1:
        sel = st.selectbox("Cargar caso existente", range(len(problems)), format_func=lambda i: labels[i]) if problems else 0
    with c2:
        if problems and st.button("Cargar seleccionado", width="stretch"):
            src_path = Path(problems[sel]["path"])
            st.session_state["editor_doc"] = store.load_problem(src_path).doc
            st.session_state["editor_source_path"] = str(src_path)
            st.rerun()
    with c3:
        if st.button("Plantilla: Cable XLPE", width="stretch"):
            st.session_state["editor_doc"] = CaseEditorHelper.template_buried_single_cable()
            st.session_state["editor_source_path"] = None
            st.rerun()
    with c4:
        if st.button("Plantilla: Suelo 2 estratos", width="stretch"):
            st.session_state["editor_doc"] = CaseEditorHelper.template_two_layer_soil()
            st.session_state["editor_source_path"] = None
            st.rerun()

    helper = CaseEditorHelper(st.session_state["editor_doc"])
    src_path_str = st.session_state.get("editor_source_path")
    is_official = bool(src_path_str and store.is_thesis_case(src_path_str))
    is_nb_readonly = bool(src_path_str and store.is_notebook_case(src_path_str))

    allow_overwrite = False
    if is_official:
        st.warning(
            f"Está editando un caso oficial de la tesis (`{Path(src_path_str).name}`). "
            "Se sugiere clonar a `user_cases` para preservar la trazabilidad del catálogo.",
            title="Caso oficial de tesis",
            icon=":material/warning:",
        )
        wc1, wc2 = st.columns([1, 2], vertical_alignment="center")
        if wc1.button("Clonar a user_cases", width="stretch"):
            cloned = dict(helper.doc)
            cloned["id"] = f"{cloned.get('id', 'caso')}_copia"
            saved_p = store.save_user_case(cloned)
            st.session_state["editor_doc"] = cloned
            st.session_state["editor_source_path"] = str(saved_p)
            st.success(f"Clonado en `{saved_p.name}`.")
            st.rerun()
        allow_overwrite = wc2.checkbox(
            "Permitir sobreescribir el caso oficial en su ruta original",
            value=False,
            help="Desactivado por defecto para proteger los 29 casos auditados de la tesis.",
        )
    elif is_nb_readonly:
        st.info(
            f"Está visualizando un caso de cuaderno en modo solo lectura (`{Path(src_path_str).name}`). "
            "Clónelo a `user_cases` para editarlo y guardarlo en el workspace de Streamlit.",
            title="Caso de cuaderno (solo lectura)",
            icon=":material/lock:",
        )
        if st.button("Clonar a user_cases", key="btn_clone_nb_case", width="content"):
            cloned = dict(helper.doc)
            cloned["id"] = f"{cloned.get('id', 'caso')}_copia"
            saved_p = store.save_user_case(cloned)
            st.session_state["editor_doc"] = cloned
            st.session_state["editor_source_path"] = str(saved_p)
            st.success(f"Clonado en `{saved_p.name}`.")
            st.rerun()

    # Asesor inteligente de configuración
    diag = store.diagnose_case(helper.doc)
    with st.expander("Asesor de configuración y detección de errores", expanded=bool(diag["errors"] or diag["warnings"])):
        if diag["errors"]:
            for err in diag["errors"]:
                st.error(err)
        else:
            st.success(f"Esquema JSON válido | Contraste térmico k_max/k_min = {diag['contrast']:.1f}x")
        for w in diag["warnings"]:
            st.warning(w)
        for s in diag["suggestions"]:
            st.markdown(f"- {s}")
        st.caption(
            f"Arquitectura sugerida: `{diag['recommended_arch']}` | "
            f"`adam_steps={diag['recommended_cfg']['adam_steps']}`, `lbfgs_steps={diag['recommended_cfg']['lbfgs_steps']}`, "
            f"`lbfgs_dtype='float64'`, `focus_surfaces=False`"
        )

    materials = {
        f"{grp['title']} — {item['name']}": item
        for grp in load_material_presets().get("groups", [])
        for item in grp.get("items", [])
    }

    tab_vis, tab_edit, tab_json = st.tabs(
        [
            "Visor interactivo y selección gráfica",
            "Constructor gráfico de regiones y cables",
            "Editor JSON directo",
        ]
    )

    with tab_vis:
        if diag["errors"]:
            st.error("Corrija los errores de validación para visualizar el dominio.")
        else:
            prob = helper.build_problem()
            layer_mode = st.segmented_control(
                "Capa de mapa",
                ["conductivity", "source", "regions"],
                default="conductivity",
            )
            fig = InteractivePlotter.geometry_figure(prob, background=layer_mode or "conductivity", editable=True)
            st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})

            # Edición rápida desde tabla de regiones
            st.subheader("Tabla editable de regiones")
            reg_rows = [
                {
                    "id": r.get("id"),
                    "kind": r.get("kind"),
                    "priority": int(r.get("priority", 0)),
                    "shape": (r.get("shape") or {}).get("type"),
                    "k": r.get("conductivity") if isinstance(r.get("conductivity"), (int, float)) else "campo/tabla",
                    "Q": r.get("source", 0.0) if isinstance(r.get("source", 0.0), (int, float)) else "campo",
                }
                for r in helper.doc.get("regions", [])
            ]
            edited_rows = st.data_editor(reg_rows, width="stretch", num_rows="fixed", key="regions_table_editor")
            if st.button("Aplicar prioridades y valores constantes de la tabla", width="content"):
                for idx, row in enumerate(edited_rows):
                    reg = helper.doc["regions"][idx]
                    reg["priority"] = int(row["priority"])
                    if isinstance(row["k"], (int, float)):
                        reg["conductivity"] = float(row["k"])
                    if isinstance(row["Q"], (int, float)):
                        reg["source"] = float(row["Q"])
                st.session_state["editor_doc"] = helper.doc
                st.success("Regiones actualizadas desde la tabla.")
                st.rerun()

    with tab_edit:
        col_a, col_b = st.columns(2)
        with col_a:
            new_id = st.text_input("Identificador (`id`)", value=helper.doc.get("id", "nuevo_caso"))
            new_title = st.text_input("Título descriptivo", value=helper.doc.get("title", ""))
            families = ["cable", "mms", "annulus", "generic"]
            cur_family = helper.doc.get("family") or "cable"
            fam_idx = families.index(cur_family) if cur_family in families else families.index("generic")
            new_family = st.selectbox("Familia", families, index=fam_idx)
            if st.button("Aplicar metadatos", width="content"):
                helper.set_metadata(new_id, new_title, new_family)
                st.session_state["editor_doc"] = helper.doc
                st.success("Metadatos actualizados.")

            st.subheader("Agregar o modificar región")
            existing_reg_ids = ["(nueva región)"] + [r.get("id", f"reg_{i}") for i, r in enumerate(helper.doc.get("regions", []))]
            pick_reg = st.selectbox("Seleccionar región existente o nueva", existing_reg_ids)
            default_rid = "zona_heterogenea" if pick_reg == "(nueva región)" else pick_reg
            reg_id = st.text_input("ID de región", value=default_rid)
            reg_kind = st.selectbox("Tipo de región", ["soil", "conductor", "material"])
            reg_prio = st.number_input("Prioridad (mayor cubre menor)", min_value=0, max_value=999, value=1)
            shape_type = st.selectbox("Geometría", ["rectangle", "disk", "annulus"])
            if shape_type == "rectangle":
                bx = st.text_input("Límites [x0, x1, y0, y1]", value="-0.4, 0.4, -1.3, -0.7")
                shape = {"type": "rectangle", "bounds": [float(v) for v in bx.split(",")]}
            elif shape_type == "disk":
                cx = st.number_input("Centro cx [m]", value=0.25)
                cy = st.number_input("Centro cy [m]", value=-1.0)
                rm = st.number_input("Radio r [m]", value=0.02, format="%.5f")
                shape = {"type": "disk", "center": [cx, cy], "radius_m": rm}
            else:
                cx = st.number_input("Centro cx [m]", value=0.0, key="ann_cx")
                cy = st.number_input("Centro cy [m]", value=-1.0, key="ann_cy")
                ri = st.number_input("Radio interior ri [m]", value=0.018, format="%.5f")
                ro = st.number_input("Radio exterior ro [m]", value=0.036, format="%.5f")
                shape = {"type": "annulus", "center": [cx, cy], "inner_radius_m": ri, "outer_radius_m": ro}

        with col_b:
            mat_keys = ["(personalizado)"] + list(materials.keys())
            mat_pick = st.selectbox("Preset de material térmico", mat_keys)
            default_k = float(materials[mat_pick]["k"]) if mat_pick in materials else 1.5
            k_spec = _heterogeneity_widget(f"k_ed_{mat_pick}", "conductividad k [W/(m·K)]", default_k)
            q_spec = _heterogeneity_widget("q_ed", "fuente Q [W/m³]", 0.0)
            if st.button("Insertar / actualizar región en JSON", type="primary", width="stretch"):
                mat_name = materials[mat_pick]["name"] if mat_pick in materials else ""
                helper.upsert_region(reg_id, reg_kind, int(reg_prio), shape, k_spec, q_spec, material=mat_name)
                st.session_state["editor_doc"] = helper.doc
                st.rerun()

            st.subheader("Anotaciones interactivas")
            ax = st.number_input("Coordenada x anotación [m]", value=0.0, key="note_x")
            ay = st.number_input("Coordenada y anotación [m]", value=-1.0, key="note_y")
            atxt = st.text_input("Texto de anotación", value="Punto de control térmico", key="note_txt")
            n1, n2 = st.columns(2)
            with n1:
                if st.button("Añadir anotación", width="stretch"):
                    helper.add_annotation(ax, ay, atxt)
                    st.session_state["editor_doc"] = helper.doc
                    st.rerun()
            with n2:
                if st.button("Limpiar anotaciones", width="stretch"):
                    helper.clear_annotations()
                    st.session_state["editor_doc"] = helper.doc
                    st.rerun()

    with tab_json:
        edited_text = st.text_area("Documento JSON (`pinn-v4-problem-1`)", value=helper.to_json_text(), height=480)
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Aplicar JSON desde texto", width="stretch"):
                try:
                    updated = CaseEditorHelper.from_json_text(edited_text)
                    st.session_state["editor_doc"] = updated.doc
                    st.success("JSON válido cargado en el visor.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error de formato o validación: {exc}")
        with b2:
            st.download_button(
                "Descargar problem.json",
                data=edited_text,
                file_name=f"{helper.doc.get('id', 'caso')}.json",
                mime="application/json",
                width="stretch",
            )

    if not diag["errors"]:
        st.divider()
        default_save_dir = str(Path(src_path_str).parent if (is_official and allow_overwrite) else store.user_cases_dir)
        if "case_save_dir" not in st.session_state or (is_official and allow_overwrite) or is_nb_readonly:
            st.session_state["case_save_dir"] = default_save_dir
        sc1, sc2, sc3 = st.columns([2.2, 0.9, 1.0], vertical_alignment="bottom")
        sc1.text_input(
            "Carpeta de destino para guardar",
            key="case_save_dir",
            help="Por defecto guarda en frontend/workspace/user_cases. Use Examinar para elegir otra carpeta.",
        )
        if sc2.button("Examinar...", icon=":material/folder_open:", key="btn_pick_save_dir", width="stretch"):
            picked = pick_folder_dialog("Seleccionar carpeta de destino", initial_dir=st.session_state["case_save_dir"])
            if picked:
                st.session_state["case_save_dir"] = picked
                st.rerun()
        if sc3.button("Guardar caso JSON", type="primary", width="stretch"):
            try:
                saved = store.save_case(
                    helper,
                    target_dir=st.session_state["case_save_dir"],
                    filename=Path(src_path_str).name if (is_official and allow_overwrite) else None,
                    allow_overwrite_thesis=allow_overwrite,
                )
                st.success(f"Guardado en: `{saved}`")
            except PermissionError as exc:
                st.error(str(exc))
