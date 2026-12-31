"""Vista 2: Entrenamiento, Inferencia, Modos (x,y)/Inverso/Paramétrico, FEM y Mallas."""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st  # type: ignore

import pinn_thermal.models  # noqa: F401
from pinn_thermal.core.ampacity import AmpacitySolver
from pinn_thermal.core.base_model import ModelRegistry
from pinn_thermal.core.device import DeviceManager
from pinn_thermal.core.evaluation import PhysicsAuditor, evaluate_model
from pinn_thermal.core.iec60287 import (
    IEC60287Solver,
    IEC60502CorrectionFactorSolver,
    compare_iec_formulations,
    compute_equivalent_soil_conductivity,
)
from pinn_thermal.core.parametric_trainer import ParametricTrainConfig
from pinn_thermal.core.trainer import PINNTrainer, TrainConfig
from pinn_thermal.core.transfer import CompatibilityChecker
from pinn_thermal.fem.mesh_resolution import build_mesh_plan
from pinn_thermal.fem.python_solver import PythonP2FEMSolver
from pinn_thermal.fem.runner import FEniCSxAdapter
from pinn_thermal.visualization.grids import GridSampler
from pinn_thermal.visualization.plots import InteractivePlotter
from frontend.parametric_engine import (
    CABLE_CATALOG,
    PHYS_COLS,
    benchmark_9d_on_cymcap_420,
    eval_pinn_9d_single_field,
    filter_true_9d_checkpoints,
    load_9d_checkpoint_model,
    load_cymcap_9d_context,
    sweep_9d_1d,
    train_or_resume_9d_pinn,
    train_parametric_current_3d,
    verify_design_with_fem_p2,
)
from frontend.state import WorkspaceStore


def _find_fem_reference_for_case(store: WorkspaceStore, case_id: str) -> Path | None:
    """Busca una referencia FEM P2 existente para el caso (campaña, solver interno o workspace)."""
    candidates = [
        store.campaign_dir / "fem_references" / case_id,
        store.campaign_dir / "fem_python_internal" / case_id,
    ]
    for cand in candidates:
        if cand.is_dir():
            fem_files = sorted(cand.glob("fem_l*.json"))
            if fem_files:
                return fem_files[-1]
            if (cand / "result.json").exists():
                return cand
    for r in store.list_runs(sources=("workspace",)):
        if r.get("kind") == "fem" and r.get("case") == case_id:
            return Path(r["path"])
    return None


def _optimal_campaign_preset(problem, selected_arch: str | None = None) -> dict:
    """Devuelve la configuración óptima validada en campaña por tipo de problema y arquitectura."""
    cid = str(getattr(problem, "id", "")).lower()
    fam = str(getattr(problem, "family", "generic")).lower()
    has_layers = any(
        isinstance(getattr(r, "conductivity", None), dict)
        and r.conductivity.get("type") in ("layers", "table_1d", "table_2d")
        for r in getattr(problem, "regions", [])
    )

    if cid.startswith("mms_") or cid == "two_layer_slab" or fam == "mms":
        scenario = "MMS / Analítico"
        winner_arch = "M0R"
        adam_steps, lbfgs_steps, lbfgs_iter = 800, 100, 20
        n_int, n_bnd, n_iface = 1200, 200, 200
        focused, exact_energy, engd, mg2 = False, False, False, False
        beta = 1.0
        note = "Compuerta MMS: muestreo mixto sin focalización, precisión mixta FP32->FP64."
    elif cid == "annulus" or getattr(problem, "domain_shape", "") == "annulus":
        scenario = "Corona anular (annulus)"
        winner_arch = "CUSPR"
        adam_steps, lbfgs_steps, lbfgs_iter = 1000, 150, 20
        n_int, n_bnd, n_iface = 1500, 256, 256
        focused, exact_energy, engd, mg2 = True, True, False, False
        beta = 1.0
        note = "Escala log-radial (ro/ri=333): CUSPR/M1 alcanzan NRMSE ~0.023%."
    elif cid.startswith("symmetric_") or cid == "kim_v5_summer":
        scenario = "Esquinas Dirichlet-Robin incompatibles"
        winner_arch = "CUSP_EXACT"
        adam_steps, lbfgs_steps, lbfgs_iter = 1500, 150, 15
        n_int, n_bnd, n_iface = 2500, 320, 320
        focused, exact_energy, engd, mg2 = True, True, True, False
        beta = 1.0
        note = "Atenuación de esquinas beta=1.0 + ENGD (16,25) + precisión mixta FP32->FP64."
    elif cid.startswith("kim_"):
        scenario = "Dominio multiescala extenso (kim_*)"
        winner_arch = "M0R"
        adam_steps, lbfgs_steps, lbfgs_iter = 2000, 150, 15
        n_int, n_bnd, n_iface = 3000, 400, 400
        focused, exact_energy, engd, mg2 = True, True, False, True
        beta = 1.0
        note = "M0R con Multigrid 2 niveles + exact_energy=True + focus_surfaces=False."
    elif has_layers or cid == "xlpe_discrete_layers":
        scenario = "Cable en suelo estratificado / tablas"
        winner_arch = "M1_EXACT"
        adam_steps, lbfgs_steps, lbfgs_iter = 1500, 150, 10
        n_int, n_bnd, n_iface = 2500, 320, 320
        focused, exact_energy, engd, mg2 = True, True, False, False
        beta = 1.0
        note = "M1_EXACT multi-estrato (imágenes Carslaw-Jaeger) con initializer=None."
    else:
        scenario = "Cable subterráneo estándar"
        winner_arch = "M0R"
        adam_steps, lbfgs_steps, lbfgs_iter = 1500, 150, 15
        n_int, n_bnd, n_iface = 2000, 300, 300
        focused, exact_energy, engd, mg2 = True, True, False, False
        beta = 1.0
        note = "Protocolo ganador de campaña: NAdam cosenoidal FP32 -> L-BFGS FP64."

    arch_use = selected_arch or winner_arch
    fbpinn_zoom = arch_use.startswith("FBPINN")
    if arch_use != "M0R":
        mg2 = False

    return {
        "scenario": scenario,
        "winner_arch": winner_arch,
        "arch": arch_use,
        "device": "cpu",
        "first_order_optimizer": "NAdam",
        "lr_scheduler": "cosine",
        "activation": "tanh",
        "dtype": "float32",
        "lbfgs_dtype": "float64",
        "adam_steps": adam_steps,
        "lbfgs_steps": lbfgs_steps,
        "lbfgs_iterations": lbfgs_iter,
        "lr": 0.002,
        "width": 32,
        "depth": 3,
        "sampling": "mixed",
        "focused": focused,
        "focus_surfaces": False,
        "exact_energy": exact_energy,
        "area_quadrature": False,
        "corner_attenuation_beta": beta,
        "engd_preconditioner": engd,
        "multigrid_2level": mg2,
        "fbpinn_trench_zoom": fbpinn_zoom,
        "attention": None,
        "initializer": None,
        "input_normalization": "region_coordinates",
        "intra_case_workers": "auto",
        "n_interior": n_int,
        "n_boundary": n_bnd,
        "n_interface": n_iface,
        "note": note,
    }


def _apply_preset_to_state(preset: dict) -> None:
    mapping = {
        "pinn_arch": preset["arch"],
        "pinn_device": preset["device"],
        "pinn_opt1": preset["first_order_optimizer"],
        "pinn_sched": preset["lr_scheduler"],
        "pinn_act": preset["activation"],
        "pinn_dtype": preset["dtype"],
        "pinn_lbfgs_dtype": preset["lbfgs_dtype"],
        "pinn_adam_steps": preset["adam_steps"],
        "pinn_lbfgs_steps": preset["lbfgs_steps"],
        "pinn_lbfgs_iter": preset["lbfgs_iterations"],
        "pinn_lr": preset["lr"],
        "pinn_width": preset["width"],
        "pinn_depth": preset["depth"],
        "pinn_sampling": preset["sampling"],
        "pinn_focused": preset["focused"],
        "pinn_focus_surfaces": preset["focus_surfaces"],
        "pinn_exact_energy": preset["exact_energy"],
        "pinn_area_quad": preset["area_quadrature"],
        "pinn_beta": preset["corner_attenuation_beta"],
        "pinn_engd": preset["engd_preconditioner"],
        "pinn_mg2": preset["multigrid_2level"],
        "pinn_fbpinn_zoom": preset["fbpinn_trench_zoom"],
        "pinn_attention": preset["attention"],
        "pinn_initializer": preset["initializer"],
        "pinn_input_norm": preset["input_normalization"],
        "pinn_intra_workers": preset["intra_case_workers"],
        "pinn_n_int": preset["n_interior"],
        "pinn_n_bnd": preset["n_boundary"],
        "pinn_n_iface": preset["n_interface"],
    }
    for k, v in mapping.items():
        st.session_state[k] = v
    st.session_state["pinn_preset_banner"] = (
        f"Perfil óptimo aplicado ({preset['scenario']} | arquitectura `{preset['arch']}`): {preset['note']}"
    )


def _plot_collocation_preview(problem, n_interior: int, n_boundary: int, focused: bool, focus_surfaces: bool) -> None:
    n_reg = max(len(problem.regions), 1)
    n_per_reg = max(int(n_interior // n_reg), 50)
    int_pts_list = []
    for reg in problem.regions:
        if focused:
            arr = problem.focused_interior_pool(reg, n_per_reg, seed=101, policy="mixed")
        else:
            arr = problem.sample_interior(reg, n_per_reg, seed=101, policy="mixed")
        if arr is not None and len(arr) > 0:
            int_pts_list.append(np.asarray(arr))

    bnd_pts_list = [np.asarray(b["xy"]) for b in problem.sample_boundary_regions(max(int(n_boundary // 4), 20)) if len(b.get("xy", [])) > 0]
    if_pts_list = [np.asarray(iface["xy"]) for iface in problem.sample_interfaces(max(int(n_boundary // 4), 20)) if len(iface.get("xy", [])) > 0]

    pts = {
        "interior": np.vstack(int_pts_list) if int_pts_list else np.empty((0, 2)),
        "boundary": np.vstack(bnd_pts_list) if bnd_pts_list else np.empty((0, 2)),
        "interface": np.vstack(if_pts_list) if if_pts_list else np.empty((0, 2)),
    }
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=130)
    for key, color, label, sz in (
        ("interior", "#2b5c8f", "Interior", 4),
        ("boundary", "#1f6f4a", "Contorno", 8),
        ("interface", "#d95f02", "Interfaz", 10),
    ):
        arr = pts.get(key)
        if arr is not None and len(arr) > 0:
            ax.scatter(arr[:, 0], arr[:, 1], s=sz, c=color, alpha=0.65, label=f"{label} ({len(arr)})")
    ax.set_aspect("equal")
    ax.set_title(f"Nube de colocación — {problem.id}", fontsize=10, fontweight="bold")
    ax.set_xlabel("x [m]", fontsize=8)
    ax.set_ylabel("y [m]", fontsize=8)
    ax.legend(loc="best", fontsize=7, framealpha=0.85)
    fig.tight_layout()
    st.pyplot(fig, width="stretch", alt=f"Puntos de colocación para {problem.id}")
    plt.close(fig)


def _plot_fem_mesh_preview(problem, level: int, adaptive_steps: int, adaptive_fraction: float, fem_cache_dir: Path) -> None:
    solver = PythonP2FEMSolver(level=level, adaptive_steps=adaptive_steps, adaptive_fraction=adaptive_fraction)
    plan = build_mesh_plan(problem, level=level)
    pts0, tris0, _ = solver.build_mesh(problem, plan)
    dof_xy0, tris_p2_0, bnd0, _ = solver.promote_p1_to_p2(pts0, tris0, problem)
    dof_t0, _, tri_owners0, abs_det0, _, _, _ = solver.assemble_and_solve(problem, dof_xy0, tris_p2_0, bnd0)
    if problem.domain_shape == "rectangle" and adaptive_steps > 0:
        pts1, tris1 = solver.refine_mesh(problem, pts0, tris0, dof_xy0, tris_p2_0, dof_t0, tri_owners0, abs_det0)
    else:
        pts1, tris1 = pts0, tris0

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)
    axes[0].triplot(pts0[:, 0], pts0[:, 1], tris0, color="#2b5c8f", lw=0.35)
    axes[0].set_aspect("equal")
    axes[0].set_title(f"Inicial L{level} (V={len(pts0)}, T={len(tris0)})", fontsize=9, fontweight="bold")

    axes[1].triplot(pts1[:, 0], pts1[:, 1], tris1, color="#1f6f4a", lw=0.35)
    if len(pts1) > len(pts0):
        axes[1].scatter(pts1[len(pts0):, 0], pts1[len(pts0):, 1], s=5, color="#d95f02", label=f"+{len(pts1)-len(pts0)} nodos")
        axes[1].legend(loc="lower right", fontsize=7)
    axes[1].set_aspect("equal")
    axes[1].set_title(f"Adaptativa (V={len(pts1)}, T={len(tris1)})", fontsize=9, fontweight="bold")

    if problem.domain_shape == "rectangle":
        cables = [r.shape.center for r in problem.regions if r.kind == "conductor" and hasattr(r.shape, "center")]
        cxy = np.array(cables, dtype=float) if cables else np.array([[0.0, -1.0]])
        cx_m, cy_m = float(np.mean(cxy[:, 0])), float(np.mean(cxy[:, 1]))
        sx = max(0.75, float(np.ptp(cxy[:, 0])) * 1.1 + 0.55)
        sy = max(0.65, float(np.ptp(cxy[:, 1])) * 1.1 + 0.55)
        xlim, ylim = (cx_m - sx, cx_m + sx), (cy_m - sy, min(0.0, cy_m + sy))
    else:
        r_ext = float(max(abs(problem.bounds[0]), abs(problem.bounds[1])))
        rz = min(r_ext * 1.05, 2.0)
        xlim, ylim = (-rz, rz), (-rz, rz)

    gx = np.linspace(xlim[0], xlim[1], 140)
    gy = np.linspace(ylim[0], ylim[1], 140)
    gxx, gyy = np.meshgrid(gx, gy)
    owners = problem.owner_index(np.column_stack([gxx.ravel(), gyy.ravel()])).reshape(gxx.shape)
    axes[2].pcolormesh(gxx, gyy, owners, cmap="Pastel2", shading="auto", alpha=0.55)
    axes[2].triplot(pts1[:, 0], pts1[:, 1], tris1, color="#222222", lw=0.4, alpha=0.65)
    gmsh_npz = fem_cache_dir / problem.id / f"fem_l{level}.npz"
    if gmsh_npz.is_file():
        g_xy = np.load(gmsh_npz)["dof_xy"]
        in_b = (g_xy[:, 0] >= xlim[0]) & (g_xy[:, 0] <= xlim[1]) & (g_xy[:, 1] >= ylim[0]) & (g_xy[:, 1] <= ylim[1])
        if np.any(in_b):
            axes[2].scatter(g_xy[in_b, 0], g_xy[in_b, 1], s=4, color="#d62728", alpha=0.5, label="Gmsh OCC")
            axes[2].legend(loc="lower right", fontsize=7)
    axes[2].set_xlim(xlim)
    axes[2].set_ylim(ylim)
    axes[2].set_aspect("equal")
    axes[2].set_title("Zoom material + Gmsh OCC", fontsize=9, fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig, width="stretch", alt=f"Mallas FEM para {problem.id}")
    plt.close(fig)


def render_runner_view(store: WorkspaceStore) -> None:
    st.caption("Separa explícitamente la fase de entrenamiento, la inferencia sobre modelos resueltos y la verificación FEM.")

    problems = store.list_all_problems(extra_dirs=st.session_state.get("custom_case_dirs", []))
    if not problems:
        st.warning("No se encontraron casos disponibles.")
        return

    labels = [f"[{p['category']}] {p['id']} — {p['title']}" for p in problems]
    p_idx = st.selectbox("Problema físico activo", range(len(problems)), format_func=lambda i: labels[i])
    problem = store.load_problem(problems[p_idx]["path"])
    diag = store.diagnose_case(problem.doc)

    tab_pinn, tab_inv, tab_param, tab_fem, tab_inf = st.tabs(
        [
            "Entrenamiento PINN 2D (x, y)",
            "Modo Inverso (theta, I) y Ampacidad",
            "PINN Paramétrica (3D / 9D)",
            "FEM P2 y Visualizador de Mallas",
            "Inferencia Rápida (Modelos Resueltos)",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Entrenamiento PINN 2D (x, y)
    # ------------------------------------------------------------------
    with tab_pinn:
        models = ModelRegistry.list_models()
        rec_arch = diag["recommended_arch"]

        pb1, pb2 = st.columns(2)
        if pb1.button("Usar óptimos ganadores (problema + arquitectura)", type="secondary", width="stretch"):
            _apply_preset_to_state(_optimal_campaign_preset(problem, selected_arch=None))
            st.rerun()
        if pb2.button("Usar óptimos para la arquitectura actual", type="secondary", width="stretch"):
            cur_arch = st.session_state.get("pinn_arch", rec_arch)
            _apply_preset_to_state(_optimal_campaign_preset(problem, selected_arch=cur_arch))
            st.rerun()

        if st.session_state.get("pinn_preset_banner"):
            st.info(st.session_state["pinn_preset_banner"], icon=":material/auto_awesome:")

        col1, col2, col3 = st.columns(3)
        with col1:
            if "pinn_arch" not in st.session_state or st.session_state["pinn_arch"] not in models:
                st.session_state["pinn_arch"] = rec_arch if rec_arch in models else models[0]
            arch = st.selectbox(
                "Arquitectura PINN",
                models,
                key="pinn_arch",
                help="Las 18 arquitecturas registradas en ModelRegistry.",
            )
            meta = ModelRegistry.get_metadata(arch)
            st.caption(f"{meta.authors} ({meta.year}) — {meta.doi or 'tesis'}")
        with col2:
            hw = DeviceManager.describe()
            dev_opts = ["auto", *[name for name, info in hw["backends"].items() if info.get("available")]]
            device = st.selectbox("Dispositivo", dev_opts, key="pinn_device")
            opt1 = st.selectbox("Optimizador 1.er orden", ["NAdam", "Adam"], key="pinn_opt1", help="NAdam con decaimiento cosenoidal es el protocolo recomendado.")
            lr_sched = st.selectbox("Scheduler LR", ["cosine", "none"], key="pinn_sched")
        with col3:
            activation = st.selectbox("Activación", ["tanh", "silu", "gelu", "sin"], key="pinn_act")
            dtype = st.selectbox("Precisión fase 1", ["float32", "float64"], key="pinn_dtype")
            lbfgs_dtype = st.selectbox("Precisión L-BFGS", ["float64", "float32", None], key="pinn_lbfgs_dtype", help="float64 evita estancamiento Strong Wolfe.")

        with st.expander("Hiperparámetros completos (`TrainConfig`) y puntos de colocación"):
            h1, h2, h3, h4 = st.columns(4)
            adam_steps = h1.number_input("Pasos 1.er orden", 0, 50000, int(diag["recommended_cfg"]["adam_steps"]), key="pinn_adam_steps")
            lbfgs_steps = h2.number_input("Pasos L-BFGS", 0, 3000, int(diag["recommended_cfg"]["lbfgs_steps"]), key="pinn_lbfgs_steps")
            lbfgs_iter = h3.number_input("Iteraciones/paso L-BFGS", 1, 50, 20, key="pinn_lbfgs_iter")
            lr = h4.number_input("Learning rate", 1e-5, 1e-1, 0.002, format="%.5f", key="pinn_lr")

            r1, r2, r3, r4 = st.columns(4)
            width = r1.number_input("Ancho (`width`)", 8, 256, 32, key="pinn_width")
            depth = r2.number_input("Capas (`depth`)", 1, 10, 3, key="pinn_depth")
            init_seed = r3.number_input("Semilla init", 0, 99999, 11, key="pinn_init_seed")
            samp_seed = r4.number_input("Semilla muestreo", 0, 99999, 101, key="pinn_samp_seed")

            c_pts1, c_pts2, c_pts3 = st.columns(3)
            n_interior_pts = c_pts1.number_input("Puntos interior", 100, 20000, 2000, step=100, key="pinn_n_int")
            n_boundary_pts = c_pts2.number_input("Puntos contorno", 32, 5000, 300, step=32, key="pinn_n_bnd")
            n_interface_pts = c_pts3.number_input("Puntos interfaz", 32, 5000, 300, step=32, key="pinn_n_iface")

            s1, s2, s3, s4 = st.columns(4)
            sampling = s1.selectbox("Muestreo", ["mixed", "uniform", "lhs"], key="pinn_sampling")
            focused = s2.checkbox("Muestreo focalizado", value=True, key="pinn_focused")
            focus_surfaces = s3.checkbox("focus_surfaces", value=False, key="pinn_focus_surfaces", help="Mantener False cuando exact_energy=True.")
            exact_energy = s4.checkbox("exact_energy", value=bool(diag["recommended_cfg"]["exact_energy"]), key="pinn_exact_energy")

            f1, f2, f3, f4 = st.columns(4)
            area_quad = f1.checkbox("area_quadrature", value=bool(diag["recommended_cfg"]["area_quadrature"]), key="pinn_area_quad")
            engd = f2.checkbox("engd_preconditioner", value=False, key="pinn_engd")
            mg2 = f3.checkbox("multigrid_2level", value=False, key="pinn_mg2")
            attention = f4.selectbox("Atención adaptativa", [None, "rba", "sa"], key="pinn_attention")

            p1, p2, p3, p4, p5 = st.columns(5)
            initializer = p1.selectbox("Inicializador", [None, "rbf_readout", "rbf_pretrain", "fem_readout", "fem_pretrain"], key="pinn_initializer")
            input_norm = p2.selectbox("Normalización", ["region_coordinates", None, "unit_box_v1", "trench_conformal"], key="pinn_input_norm")
            intra_workers = p3.selectbox("intra_case_workers", ["auto", 1, 2, 4, 6], key="pinn_intra_workers")
            corner_beta = p4.number_input("corner_beta", 0.0, 2.0, 1.0, step=0.25, key="pinn_beta")
            fbpinn_zoom = p5.checkbox("fbpinn_trench_zoom", value=False, key="pinn_fbpinn_zoom")

        with st.expander("Visualizar puntos de colocación antes de entrenar", expanded=False):
            n_int_prev = st.slider("Puntos interiores (vista previa)", 200, 4000, 1000, step=200)
            if st.button("Previsualizar nube de colocación", width="content"):
                _plot_collocation_preview(problem, n_int_prev, 200, focused, focus_surfaces)

        existing_runs = store.list_runs(sources=("workspace",), extra_dirs=st.session_state.get("custom_run_dirs", []))
        run_path_map = {r["run_id"]: Path(r["path"]) for r in existing_runs}
        run_choices = ["(Inicialización fresca)"] + list(run_path_map.keys())
        cont_pick = st.selectbox("Reutilizar / Continuar desde solución anterior", run_choices)
        cont_kind, transfer_mode, chain_mode = "fresh", "auto", "residual"
        if cont_pick != run_choices[0]:
            cc1, cc2 = st.columns(2)
            cont_kind = cc1.selectbox("Estrategia", ["warm_start", "chain", "exact_resume"])
            if cont_kind == "warm_start":
                transfer_mode = cc2.selectbox("Modo de transferencia", ["auto", "weights", "functional_readout", "functional_readout_gls", "functional_pretrain"])
            elif cont_kind == "chain":
                chain_mode = cc2.selectbox("Modo encadenamiento", ["residual", "feature"])
            if st.button("Verificar compatibilidad", width="content"):
                src_art = store.load_run(run_path_map[cont_pick])
                tgt_tmp = ModelRegistry.build(problem, arch, width=int(width), depth=int(depth), activation=activation)
                st.json(CompatibilityChecker.check(src_art, tgt_tmp).to_dict())

        if st.button("Iniciar entrenamiento PINN 2D", type="primary", width="content"):
            run_dir = store.make_run_dir(problem.id, arch)
            cfg = TrainConfig(
                adam_steps=int(adam_steps),
                lbfgs_steps=0 if attention else int(lbfgs_steps),
                lbfgs_iterations=int(lbfgs_iter),
                lr=float(lr),
                first_order_optimizer=opt1,
                lr_scheduler=lr_sched,
                width=int(width),
                depth=int(depth),
                activation=activation,
                device=device,
                dtype=dtype,
                lbfgs_dtype=lbfgs_dtype,
                sampling=sampling,
                focused=focused,
                focus_surfaces=focus_surfaces,
                exact_energy=exact_energy,
                area_quadrature=area_quad,
                corner_attenuation_beta=float(corner_beta),
                fbpinn_trench_zoom=bool(fbpinn_zoom),
                engd_preconditioner=engd,
                multigrid_2level=mg2,
                resample_every=100 if focused else 0,
                attention=attention,
                initializer=initializer,
                input_normalization=input_norm,
                points={"n_interior": int(n_interior_pts), "n_layer": max(int(n_interior_pts) // 2, 128), "n_boundary": int(n_boundary_pts), "n_face": int(n_interface_pts)},
                weights={"pde": 1.0, "energy": 100.0 if exact_energy else 0.0, "interface_flux": 100.0},
                init_seed=int(init_seed),
                sampling_seed=int(samp_seed),
                intra_case_workers=intra_workers,
                resume_from=run_path_map[cont_pick] if cont_kind == "exact_resume" else None,
                warm_start_from=run_path_map[cont_pick] if cont_kind == "warm_start" else None,
                transfer_mode=transfer_mode,
                chain_from=run_path_map[cont_pick] if cont_kind == "chain" else None,
                chain_mode=chain_mode,
            )
            bar = st.progress(0.0, text="Preparando modelo y nube física...")
            total_steps = max(cfg.adam_steps + cfg.lbfgs_steps, 1)

            def on_log(row, _model):
                frac = min((row["step"] + 1) / total_steps, 1.0)
                bar.progress(frac, text=f"{row['phase'].upper()} paso {row['step']} — pérdida={row['total']:.3e}")

            art = PINNTrainer(cfg).train(problem, arch, output_dir=run_dir, on_log=on_log, overwrite=True)
            bar.progress(1.0, text="Entrenamiento completado")
            ev = art.result.get("evaluation", {})
            st.session_state["last_pinn_run_dir"] = str(run_dir)
            st.session_state["last_pinn_case_id"] = problem.id
            st.success(f"Guardado en `{run_dir.name}` | Tmax = {ev.get('Tmax_pred_C', float('nan')):.3f} °C")

        last_dir_str = st.session_state.get("last_pinn_run_dir")
        if last_dir_str and st.session_state.get("last_pinn_case_id") == problem.id:
            last_dir = Path(last_dir_str)
            if (last_dir / "result.json").exists():
                with st.container(border=True):
                    st.markdown("#### Resumen post-entrenamiento y comparación con referencia FEM")
                    pinn_art = store.load_run(last_dir)
                    res = pinn_art.result
                    ev = res.get("evaluation", {})
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Tmax PINN [°C]", f"{ev.get('Tmax_pred_C', float('nan')):.3f}")
                    m2.metric("Mejor pérdida", f"{res.get('best_loss', float('nan')):.3e}")
                    m3.metric("Balance térmico [%]", f"{ev.get('balance', {}).get('global_derived_pct', float('nan')):.2f}")
                    m4.metric("Tiempo [s]", f"{res.get('elapsed_s', float('nan')):.2f}")

                    fem_path = _find_fem_reference_for_case(store, problem.id)
                    if fem_path is not None:
                        fem_art = store.load_run(fem_path)
                        pts, _, _ = problem.evaluation()
                        ref_vals = fem_art.predict(pts)["T"]
                        cmp_ev, _ = evaluate_model(
                            pinn_art.model,
                            reference=ref_vals,
                            reference_label=fem_path.name,
                            include_audit=False,
                        )
                        dt_max = float(cmp_ev.get("error_Tmax_abs_K", abs(cmp_ev.get("Tmax_pred_C", float("nan")) - cmp_ev.get("Tmax_ref_C", float("nan")))))
                        nrmse_pct = float(cmp_ev.get("nrmse_pct", float("nan")))
                        gate = "STRICT" if (dt_max <= 0.5 and nrmse_pct <= 2.0) else ("RELAXED" if (dt_max <= 1.5 and nrmse_pct <= 5.0) else "FUERA DE UMBRAL")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Tmax FEM [°C]", f"{cmp_ev.get('Tmax_ref_C', float('nan')):.3f}")
                        c2.metric("|ΔTmax| [K]", f"{dt_max:.3f}")
                        c3.metric("NRMSE [%]", f"{nrmse_pct:.3f}")
                        c4.metric("Estado", gate)
                        st.caption(f"Referencia FEM usada: `{fem_path}`")
                    else:
                        st.info("No hay una referencia FEM P2 guardada para este caso. Puedes ejecutarla ahora para validar la precisión de la PINN.")
                        fc1, fc2 = st.columns([1, 2])
                        fem_mode_cmp = fc1.selectbox("Backend FEM", ["auto", "python", "wsl"], key="post_train_fem_mode")
                        if fc2.button("Ejecutar referencia FEM P2 ahora y comparar", key="btn_post_train_fem", width="stretch"):
                            fem_dir = store.make_run_dir(problem.id, f"FEM_{fem_mode_cmp}_L2")
                            with st.spinner("Resolviendo referencia FEM P2..."):
                                FEniCSxAdapter(mode=fem_mode_cmp).solve(problem, output_dir=fem_dir, level=2)
                            st.rerun()

    # ------------------------------------------------------------------
    # TAB 2: Modo Inverso (theta, I) y Ampacidad
    # ------------------------------------------------------------------
    with tab_inv:
        ic1, ic2, ic3 = st.columns(3)
        t_limit = ic1.number_input("T_lim [°C]", 50.0, 120.0, 90.0)
        r20 = ic2.number_input("R_20 [Ohm/m]", 1e-6, 1e-2, 1.93e-4, format="%.6e")
        alpha20 = ic3.number_input("alpha_20 [1/K]", 1e-4, 1e-2, 3.93e-3, format="%.6e")

        amp_mode = st.segmented_control(
            "Estrategia de ampacidad / norma IEC",
            [
                "Inverso conjunto (theta, I)",
                "Directo Newton-FD / Bisección (PINN)",
                "Referencia FEM P2",
                "IEC 60287 (Resistencias T1-T4)",
                "IEC 60502-2 (Tablas y factores)",
                "Comparativa IEC 60287 vs 60502-2",
            ],
            default="Inverso conjunto (theta, I)",
        )
        if amp_mode in ("IEC 60287 (Resistencias T1-T4)", "IEC 60502-2 (Tablas y factores)", "Comparativa IEC 60287 vs 60502-2"):
            has_cond = any(r.kind == "conductor" for r in problem.regions)
            if not has_cond:
                st.warning("El caso seleccionado no contiene regiones `conductor`; los métodos IEC aplican a casos de cables.")
            else:
                eq_soil = compute_equivalent_soil_conductivity(problem)
                k_rule = st.selectbox(
                    "Regla de conductividad de suelo equivalente",
                    [
                        f"k_eq aritmético ({eq_soil.k_eq_arithmetic:.3f} W/(m·K))",
                        f"k_eq armónico ({eq_soil.k_eq_harmonic:.3f} W/(m·K))",
                        f"k_nativo ({eq_soil.k_native:.3f} W/(m·K))",
                        "Manual",
                    ],
                )
                if k_rule == "Manual":
                    k_soil_use = st.number_input("k_soil manual [W/(m·K)]", 0.1, 5.0, float(eq_soil.k_eq_arithmetic))
                elif "aritmético" in k_rule:
                    k_soil_use = eq_soil.k_eq_arithmetic
                elif "armónico" in k_rule:
                    k_soil_use = eq_soil.k_eq_harmonic
                else:
                    k_soil_use = eq_soil.k_native

                if amp_mode == "IEC 60287 (Resistencias T1-T4)":
                    if st.button("Calcular IEC 60287 (Resistencias)", type="primary"):
                        res_iec = IEC60287Solver().solve_ampacity(
                            problem, T_limit_C=t_limit, k_soil_W_mK=k_soil_use, R20_ohm_m=r20, alpha20_1_K=alpha20
                        )
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Ampacidad IEC 60287", f"{res_iec.current_A:.2f} A")
                        m2.metric("Tmax / T_limit", f"{res_iec.Tmax_C:.2f} °C")
                        m3.metric("Potencia lineal", f"{res_iec.power_W_m:.2f} W/m")
                        r_t = res_iec.resistances
                        st.dataframe(
                            [{
                                "T_core_peak [K·m/W]": round(r_t.T_core_peak_K_m_W, 4),
                                "T_internal_layers": round(r_t.T_internal_layers_K_m_W, 4),
                                "T4_self": round(r_t.T4_self_K_m_W, 4),
                                "T4_mutual": round(r_t.T4_mutual_K_m_W, 4),
                                "T4_backfill": round(r_t.T4_backfill_K_m_W, 4),
                                "T_total_peak": round(r_t.T_total_peak_K_m_W, 4),
                            }],
                            width="stretch",
                        )
                elif amp_mode == "IEC 60502-2 (Tablas y factores)":
                    ic_a, ic_b = st.columns(2)
                    inst = ic_a.selectbox("Disposición", ["flat_spaced", "flat_touching", "trefoil"])
                    bmode = ic_b.selectbox("Tabla base", ["matched_reference", "iec_table"])
                    if st.button("Calcular IEC 60502-2 (Tablas)", type="primary"):
                        res_502 = IEC60502CorrectionFactorSolver().solve(
                            problem, k_soil_W_mK=k_soil_use, T_limit_C=t_limit, base_mode=bmode, installation=inst
                        )
                        m1, m2, m3 = st.columns(3)
                        m1.metric("I_base ref", f"{res_502.I_base_ref_A:.2f} A")
                        m2.metric("I_rated (corregida)", f"{res_502.I_rated_A:.2f} A")
                        m3.metric("Factor total f_total", f"{res_502.factors.f_total:.4f}")
                        f_c = res_502.factors
                        st.dataframe(
                            [{
                                "f_temp": round(f_c.f_temp, 4),
                                "f_depth": round(f_c.f_depth, 4),
                                "f_soil": round(f_c.f_soil, 4),
                                "f_group": round(f_c.f_group, 4),
                                "f_total": round(f_c.f_total, 4),
                                "S_mm2": f_c.S_nominal_mm2,
                            }],
                            width="stretch",
                        )
                else:
                    if st.button("Comparar IEC 60287 vs IEC 60502-2", type="primary"):
                        comp = compare_iec_formulations(problem, k_soil_W_mK=k_soil_use, T_limit_C=t_limit)
                        st.json(comp)
        else:
            ac1, ac2, ac3, ac4 = st.columns(4)
            arch_amp = ac1.selectbox("Arquitectura", models, index=models.index("M1_EXACT") if "M1_EXACT" in models else 0, key="amp_arch")
            amp_adam = ac2.number_input("Pasos Adam/NAdam", 20, 5000, 400, step=50, key="amp_adam")
            amp_lbfgs = ac3.number_input("Pasos L-BFGS", 0, 500, 50, step=10, key="amp_lbfgs")
            amp_init_i = ac4.number_input("Corriente inicial I0 [A]", 50.0, 2500.0, 450.0, step=25.0, key="amp_init_i")
            if st.button("Ejecutar cálculo de ampacidad", type="primary"):
                solver = AmpacitySolver(R20_ohm_m=r20, alpha20_1_K=alpha20, T_limit_C=t_limit)
                with st.spinner("Resolviendo ampacidad acoplada..."):
                    if amp_mode == "Referencia FEM P2":
                        res = solver.solve_with_fem(problem, work_dir=store.runs_dir / "_tmp_ampacity", level=1)
                    elif amp_mode == "Inverso conjunto (theta, I)":
                        cfg = TrainConfig(adam_steps=int(amp_adam), lbfgs_steps=int(amp_lbfgs), width=32, depth=3, lbfgs_dtype="float64", focus_surfaces=False)
                        res = solver.solve_inverse_pinn(problem, architecture=arch_amp, config=cfg, initial_current_A=float(amp_init_i))
                    else:
                        cfg = TrainConfig(adam_steps=int(amp_adam), lbfgs_steps=int(amp_lbfgs), width=32, depth=3, lbfgs_dtype="float64", focus_surfaces=False)
                        res = solver.solve_with_pinn(problem, architecture=arch_amp, config=cfg, work_dir=store.runs_dir / "_tmp_ampacity")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Ampacidad I* [A]", f"{res.I_mid_A:.2f}")
                k2.metric("Tmax(I*) [°C]", f"{res.Tmax_at_mid_C:.2f}")
                k3.metric("Potencia [W/m]", f"{res.power_W_m:.2f}")
                k4.metric("Convergencia", "Sí" if res.converged else "No")
                if getattr(res, "trace", None):
                    steps_tr = [r.get("step", i) for i, r in enumerate(res.trace)]
                    is_tr = [r.get("current_A", float("nan")) for r in res.trace]
                    ts_tr = [r.get("Tmax_C", float("nan")) for r in res.trace]
                    fig_tr, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.4), dpi=130)
                    ax1.plot(steps_tr, is_tr, "b-o", ms=3.5)
                    ax1.set_title("Trayectoria de corriente I(paso)")
                    ax1.set_xlabel("Paso"); ax1.set_ylabel("I [A]"); ax1.grid(True, alpha=0.3)
                    ax2.plot(steps_tr, ts_tr, "r-o", ms=3.5)
                    ax2.axhline(t_limit, color="g", ls="--", label=f"T_lim={t_limit:.1f} °C")
                    ax2.set_title("Convergencia térmica Tmax(paso)")
                    ax2.set_xlabel("Paso"); ax2.set_ylabel("Tmax [°C]"); ax2.grid(True, alpha=0.3); ax2.legend()
                    fig_tr.tight_layout()
                    st.pyplot(fig_tr, width="stretch", alt="Traza de convergencia de ampacidad")
                    plt.close(fig_tr)

    # ------------------------------------------------------------------
    # TAB 3: PINN Paramétrica (3D / 9D)
    # ------------------------------------------------------------------
    with tab_param:
        sub_9d, sub_3d, sub_train9d = st.tabs(
            [
                "Inferencia y Sensibilidad 9D (CYMCAP 231 kV)",
                "Entrenar PINN Paramétrica 3D T(x, y; I)",
                "Entrenar / Reanudar PINN 9D (ParametricPINNTrainer)",
            ]
        )

        with sub_9d:
            ckpts_all = store.list_parametric_checkpoints(extra_dirs=st.session_state.get("custom_run_dirs", []))
            ckpts_9d = filter_true_9d_checkpoints(ckpts_all)
            if not ckpts_9d:
                st.warning("No se detectaron checkpoints 9D (`V1`..`V4`) en `ablation_9d_ckpts/`.")
            else:
                ckpt_names = [c["name"] for c in ckpts_9d]
                sel_idx = st.selectbox("Modelo paramétrico 9D", range(len(ckpts_9d)), format_func=lambda i: ckpt_names[i], key="p9d_ckpt_sel")
                sel_ckpt = ckpts_9d[sel_idx]
                ctx_9d = load_cymcap_9d_context(store.repo_root)
                model_9d, meta_9d = load_9d_checkpoint_model(ctx_9d, sel_ckpt["path"])

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Pasos NAdam", f"{meta_9d.get('adam_done', 0):,}")
                m2.metric("Pasos L-BFGS", f"{meta_9d.get('lbfgs_done', 0):,}")
                m3.metric("Tiempo entreno [s]", f"{float(meta_9d.get('elapsed_s', 0.0)):.1f}")
                m4.metric("Arquitectura", f"{model_9d.width}×{model_9d.depth} ({model_9d.activation})")

                if meta_9d.get("history"):
                    with st.expander("Curva de convergencia del entrenamiento 9D", expanded=False):
                        fig_h, ax_h = plt.subplots(figsize=(7.5, 2.8), dpi=120)
                        ax_h.semilogy(meta_9d["history"], color="#059669", lw=1.4)
                        ax_h.set_xlabel("Paso registrado"); ax_h.set_ylabel("Loss (log)"); ax_h.grid(True, alpha=0.3)
                        fig_h.tight_layout()
                        st.pyplot(fig_h, width="stretch", alt="Curva de pérdida 9D")
                        plt.close(fig_h)

                st.markdown("#### Explorador interactivo $T(x, y; \\xi)$")
                s1, s2, s3, s4 = st.columns(4)
                p_wb = s1.slider("Ancho zanja wb [m]", float(ctx_9d.p_min[5]), float(ctx_9d.p_max[5]), float(ctx_9d.base_row["wb"]), key="p9d_wb")
                if float(ctx_9d.p_max[6]) > float(ctx_9d.p_min[6]):
                    p_hb = s2.slider("Alto banco hb [m]", float(ctx_9d.p_min[6]), float(ctx_9d.p_max[6]), float(ctx_9d.base_row["hb"]), key="p9d_hb")
                else:
                    p_hb = s2.number_input("Alto banco hb [m] (fijo)", value=float(ctx_9d.p_min[6]), disabled=True, key="p9d_hb")
                p_yc = s3.slider("Profundidad Yc [m]", float(ctx_9d.p_min[4]), float(ctx_9d.p_max[4]), float(ctx_9d.base_row["Y_c"]), key="p9d_yc")
                p_s = s4.slider("Separación S [m]", float(ctx_9d.p_min[3]), float(ctx_9d.p_max[3]), float(ctx_9d.base_row["S"]), key="p9d_s")

                s5, s6, s7, s8, s9 = st.columns(5)
                p_rbf = s5.slider("ρ_bf [K·m/W]", float(ctx_9d.p_min[1]), float(ctx_9d.p_max[1]), float(ctx_9d.base_row["rho_bf"]), key="p9d_rbf")
                p_rc = s6.slider("ρ_conc [K·m/W]", float(ctx_9d.p_min[2]), float(ctx_9d.p_max[2]), float(ctx_9d.base_row["rho_conc"]), key="p9d_rc")
                p_rs = s7.slider("ρ_soil [K·m/W]", float(ctx_9d.p_min[0]), float(ctx_9d.p_max[0]), float(ctx_9d.base_row["rho_soil"]), key="p9d_rs")
                p_ia = s8.number_input("Corriente I [A]", 400.0, 2000.0, 1200.0, step=50.0, key="p9d_ia")
                p_cal = s9.selectbox("Calibre [mm²]", sorted(CABLE_CATALOG.keys()), index=5, key="p9d_cal")

                b_ev1, b_ev2 = st.columns(2)
                if b_ev1.button("Evaluar Campo 2D T(x, y; ξ) y Ampacidad", type="primary", key="btn_p9d_field", width="stretch"):
                    res_f = eval_pinn_9d_single_field(
                        ctx_9d, model_9d, p_wb, p_hb, p_yc, p_s, p_rbf, p_rc, rho_soil=p_rs, I_A=float(p_ia), caliber_mm2=int(p_cal)
                    )
                    st.session_state["last_p9d_field"] = res_f
                    st.session_state["last_p9d_params"] = (p_wb, p_hb, p_yc, p_s, p_rbf, p_rc, p_rs, float(p_ia), int(p_cal))

                if st.session_state.get("last_p9d_field"):
                    rf = st.session_state["last_p9d_field"]
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Tmax(I) [°C]", f"{rf['T_max_C']:.2f}")
                    k2.metric("Ampacidad cíclica I* [A]", f"{rf['I_star_cyc_A']:.1f}")
                    k3.metric("R_th,2D [K·m/W]", f"{rf['R_th_2d']:.4f}")
                    k4.metric("Inferencia 2D [ms]", f"{rf['inf_ms']:.1f}")

                    fig_f, ax_f = plt.subplots(figsize=(8.2, 4.0), dpi=130)
                    im = ax_f.contourf(rf["x"], rf["y"], rf["T_grid"], levels=36, cmap="inferno")
                    plt.colorbar(im, ax=ax_f, label="T [°C]")
                    ax_f.set_aspect("equal")
                    ax_f.set_title(f"Campo Térmico 2D — {sel_ckpt['name']} (Tmax={rf['T_max_C']:.2f} °C)")
                    ax_f.set_xlabel("x [m]"); ax_f.set_ylabel("y [m]")
                    fig_f.tight_layout()
                    st.pyplot(fig_f, width="stretch", alt="Campo térmico 2D PINN 9D")
                    plt.close(fig_f)

                    if b_ev2.button("Contrastar este diseño ξ contra FEM P2", key="btn_p9d_fem_cmp", width="stretch"):
                        par = st.session_state["last_p9d_params"]
                        with st.spinner("Resolviendo referencia FEM P2..."):
                            fem_v = verify_design_with_fem_p2(
                                ctx_9d, np.array(par[:6]), par[7], par[8], par[6], store.runs_dir / "_tmp_p9d_fem_verify", backend="auto", level=2
                            )
                        st.success(f"FEM P2: Tmax = {fem_v['T_max_FEM']:.2f} °C vs PINN 9D: {rf['T_max_C']:.2f} °C (|ΔT| = {abs(fem_v['T_max_FEM'] - rf['T_max_C']):.2f} K) en {fem_v['elapsed_s']:.2f} s")

                st.divider()
                st.markdown("#### Sensibilidad 1D y Benchmark en 420 Casos CYMCAP")
                sc_a, sc_b = st.columns([1.2, 1.8], vertical_alignment="bottom")
                sw_col = sc_a.selectbox("Parámetro de barrido 1D", PHYS_COLS, key="p9d_sw_col")
                if sc_b.button("Barrido de Sensibilidad 1D y Benchmark 420 Casos", key="btn_p9d_bench", width="stretch"):
                    models_map = {}
                    for c in ckpts_9d:
                        m_c, _ = load_9d_checkpoint_model(ctx_9d, c["path"])
                        models_map[c["name"]] = m_c
                    base_v = {"wb": p_wb, "hb": p_hb, "Y_c": p_yc, "S": p_s, "rho_bf": p_rbf, "rho_conc": p_rc, "rho_soil": p_rs}
                    sw_res = sweep_9d_1d(ctx_9d, models_map, sw_col, base_v, I_A=float(p_ia), caliber_mm2=int(p_cal))
                    bench_res = benchmark_9d_on_cymcap_420(ctx_9d, model_9d)

                    st.dataframe(
                        [
                            {"Split": "Train (374 casos)", **bench_res["train"]},
                            {"Split": "Validación (46 casos no vistos)", **bench_res["val"]},
                            {"Split": "Global (420 casos)", **bench_res["all"], "Inferencia [ms]": round(bench_res["inf_ms"], 2)},
                        ],
                        width="stretch",
                    )

                    fig_b, (ax_sw, ax_pa) = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=130)
                    for m_name, crv in sw_res["curves"].items():
                        ax_sw.plot(sw_res["grid"], crv["I_star_cyc"], lw=1.7, label=m_name)
                    ax_sw.set_title(f"Sensibilidad 1D: Ampacidad I* vs {sw_col}")
                    ax_sw.set_xlabel(sw_col); ax_sw.set_ylabel("I* cíclica [A]"); ax_sw.grid(True, alpha=0.3); ax_sw.legend(fontsize=7.5)

                    yt, yp, mv = bench_res["I_true"], bench_res["I_pred"], bench_res["is_val"]
                    ax_pa.scatter(yt[~mv], yp[~mv], s=14, alpha=0.55, color="#1d6fa5", label="Train (374)")
                    ax_pa.scatter(yt[mv], yp[mv], s=26, alpha=0.85, color="#d97706", marker="^", label="Val (46)")
                    lims = [min(yt.min(), yp.min()) * 0.95, max(yt.max(), yp.max()) * 1.05]
                    ax_pa.plot(lims, lims, "k--", lw=1.2)
                    ax_pa.set_title(f"Paridad 420 casos — {sel_ckpt['name']} (R²_val={bench_res['val']['R2']:.3f})")
                    ax_pa.set_xlabel("I_CYM [A]"); ax_pa.set_ylabel("I_PINN_9D [A]"); ax_pa.grid(True, alpha=0.3); ax_pa.legend(fontsize=8)
                    fig_b.tight_layout()
                    st.pyplot(fig_b, width="stretch", alt="Sensibilidad 1D y paridad 420 casos")
                    plt.close(fig_b)

        with sub_3d:
            st.markdown("Entrena `ParametricCurrentWrapper` $T(x, y; I)$ sobre el caso activo para barrer corrientes instantáneamente.")
            c3a, c3b, c3c, c3d = st.columns(4)
            p3_arch = c3a.selectbox("Arquitectura base", models, index=models.index("M1_EXACT") if "M1_EXACT" in models else 0, key="p3_arch")
            p3_imin = c3b.number_input("I_min [A]", 50.0, 2000.0, 200.0, key="p3_imin")
            p3_imax = c3c.number_input("I_max [A]", 100.0, 3000.0, 600.0, key="p3_imax")
            p3_tlim = c3d.number_input("T_lim [°C]", 50.0, 120.0, 90.0, key="p3_tlim")

            c3e, c3f, c3g, c3h = st.columns(4)
            p3_r20 = c3e.number_input("R_20 [Ohm/m]", 1e-6, 1e-2, 2.0e-4, format="%.5e", key="p3_r20")
            p3_a20 = c3f.number_input("alpha_20 [1/K]", 1e-4, 1e-2, 3.93e-3, format="%.5e", key="p3_a20")
            p3_adam = c3g.number_input("Pasos NAdam", 10, 2000, 80, key="p3_adam")
            p3_lbfgs = c3h.number_input("Pasos L-BFGS", 0, 200, 8, key="p3_lbfgs")
            p3_lift = st.checkbox("Exact BC lift", value=False, key="p3_lift")

            if st.button("Entrenar T(x, y; I) y calcular curva de ampacidad", type="primary", key="btn_p3_train"):
                bar3 = st.progress(0.0, text="Iniciando entrenamiento 3D...")
                out3 = store.make_run_dir(problem.id, f"{p3_arch}_PARAM_I")
                res3 = train_parametric_current_3d(
                    problem, p3_arch, float(p3_imin), float(p3_imax), float(p3_r20), float(p3_a20), float(p3_tlim),
                    int(p3_adam), int(p3_lbfgs), 24, 2, bool(p3_lift), out3,
                    on_progress=lambda frac, txt: bar3.progress(frac, text=txt),
                )
                bar3.progress(1.0, text="Completado")
                k1, k2, k3 = st.columns(3)
                k1.metric("Ampacidad I* [A]", f"{res3['I_star_A']:.2f}")
                k2.metric("Tiempo entreno [s]", f"{res3['elapsed_s']:.1f}")
                k3.metric("Consulta [ms/corriente]", f"{res3['query_ms']:.2f}")

                fig3, ax3 = plt.subplots(figsize=(7.5, 3.6), dpi=130)
                ax3.plot(res3["Is_curve"], res3["Tmax_curve"], "m-", lw=2.0, label="PINN Paramétrica T(x,y;I)")
                ax3.axhline(float(p3_tlim), color="g", ls="--", label=f"T_lim = {p3_tlim:.1f} °C")
                ax3.axvline(res3["I_star_A"], color="b", ls=":", label=f"I* = {res3['I_star_A']:.1f} A")
                ax3.set_xlabel("Corriente I [A]"); ax3.set_ylabel("Tmax [°C]"); ax3.grid(True, alpha=0.3); ax3.legend()
                fig3.tight_layout()
                st.pyplot(fig3, width="stretch", alt="Curva Tmax(I) PINN Paramétrica 3D")
                plt.close(fig3)

        with sub_train9d:
            st.markdown("Entrena o reanuda un modelo `ParametricDirectPINN` 9D mediante `ParametricPINNTrainer` sobre muestras LHS.")
            t9_a, t9_b, t9_c, t9_d = st.columns(4)
            t9_name = t9_a.text_input("Nombre del checkpoint", value="V_Custom_9D", key="t9_name")
            t9_w = t9_b.number_input("Width", 16, 128, 24, key="t9_w")
            t9_d_val = t9_c.number_input("Depth", 1, 6, 2, key="t9_d")
            t9_lhs = t9_d.number_input("Muestras LHS", 4, 64, 16, key="t9_lhs")

            t9_e, t9_f, t9_g, t9_h = st.columns(4)
            t9_adam = t9_e.number_input("adam_steps", 0, 20000, 200, key="t9_adam")
            t9_lbfgs = t9_f.number_input("lbfgs_steps", 0, 2000, 20, key="t9_lbfgs")
            t9_batch = t9_g.number_input("lhs_batch_size", 1, 16, 4, key="t9_batch")
            t9_opt = t9_h.selectbox("Optimizador", ["NAdam", "Adam"], key="t9_opt")

            c9_1, c9_2, c9_3, c9_4 = st.columns(4)
            t9_warm = c9_1.checkbox("Sobolev Warm-Start 2D->9D", value=True, key="t9_warm")
            t9_cont = c9_2.checkbox("continue_from_cache", value=True, key="t9_cont")
            t9_rew = c9_3.checkbox("rewrite", value=False, key="t9_rew")
            t9_rst = c9_4.checkbox("reset_lbfgs", value=False, key="t9_rst")

            if st.button("Ejecutar / Reanudar Entrenamiento 9D", type="primary", key="btn_t9_run"):
                ctx_9d = load_cymcap_9d_context(store.repo_root)
                ckpt_out = ctx_9d.work_dir / "ablation_9d_ckpts" / t9_name.strip()
                with st.spinner(f"Entrenando {t9_name} con ParametricPINNTrainer..."):
                    out_t9 = train_or_resume_9d_pinn(
                        ctx_9d, t9_name.strip(), ckpt_out, width=int(t9_w), depth=int(t9_d_val),
                        n_lhs=int(t9_lhs), lhs_batch_size=int(t9_batch), adam_steps=int(t9_adam),
                        lbfgs_steps=int(t9_lbfgs), first_order_optimizer=t9_opt,
                        warm_start=t9_warm, continue_from_cache=t9_cont, rewrite=t9_rew, reset_lbfgs=t9_rst,
                    )
                st.success(f"Guardado en `{out_t9['ckpt_dir']}` | t = {out_t9['elapsed_s']:.1f} s")
                if out_t9["history"]:
                    fig9, ax9 = plt.subplots(figsize=(7.5, 3.0), dpi=120)
                    ax9.semilogy(out_t9["history"], lw=1.4)
                    ax9.set_xlabel("Paso"); ax9.set_ylabel("Loss (log)"); ax9.grid(True, alpha=0.3)
                    fig9.tight_layout()
                    st.pyplot(fig9, width="stretch", alt="Convergencia entrenamiento 9D")
                    plt.close(fig9)

    # ------------------------------------------------------------------
    # TAB 4: Solucionador FEM P2 y Visualizador de Mallas
    # ------------------------------------------------------------------
    with tab_fem:
        fc1, fc2, fc3, fc4 = st.columns(4)
        fem_backend = fc1.selectbox("Backend FEM", ["auto", "python", "wsl", "native", "docker"])
        fem_level = fc2.slider("Nivel de malla", 1, 4, 2)
        ad_steps = fc3.number_input("adaptive_steps (Python P2)", 0, 3, 1)
        ad_frac = fc4.number_input("adaptive_fraction", 0.05, 0.6, 0.25, step=0.05)

        b_run, b_viz = st.columns(2)
        if b_run.button("Ejecutar FEM P2", type="primary", width="stretch"):
            run_dir = store.make_run_dir(problem.id, f"FEM_{fem_backend}_L{fem_level}")
            with st.spinner(f"Resolviendo FEM P2 ({fem_backend}, L{fem_level})..."):
                art = FEniCSxAdapter(mode=fem_backend).solve(problem, output_dir=run_dir, level=fem_level)
            st.success(f"Completado en `{run_dir.name}` | Tmax = {art.result.get('Tmax_C', float('nan')):.3f} °C")

        if b_viz.button("Visualizar mallas (Inicial, Adaptativa y Zoom Gmsh OCC)", width="stretch"):
            with st.spinner("Generando mallas P2..."):
                _plot_fem_mesh_preview(problem, fem_level, int(ad_steps), float(ad_frac), store.campaign_dir / "fem_references")

    # ------------------------------------------------------------------
    # TAB 5: Inferencia Rápida (Modelos Resueltos)
    # ------------------------------------------------------------------
    with tab_inf:
        st.subheader("Consulta instantánea sobre modelos resueltos (sin reentrenar)")
        all_runs = store.list_runs(sources=("workspace", "campaign", "tutorial", "cymcap", "fem_cache"), extra_dirs=st.session_state.get("custom_run_dirs", []))
        if not all_runs:
            st.info("No hay corridas disponibles para inferencia.")
        else:
            run_labels = [f"[{r['source']}] {r['run_id']} ({r['architecture']})" for r in all_runs]
            r_sel = st.selectbox("Seleccionar modelo resuelto", range(len(all_runs)), format_func=lambda i: run_labels[i])
            art_inf = store.load_run(all_runs[r_sel]["path"])

            qc1, qc2 = st.columns(2)
            qx = qc1.number_input("Coordenada x [m]", value=0.0, format="%.4f", key="inf_x")
            qy = qc2.number_input("Coordenada y [m]", value=-1.0, format="%.4f", key="inf_y")
            ib1, ib2 = st.columns(2)
            if ib1.button("Evaluar T(x, y) y auditar física", type="primary", width="stretch"):
                pred = art_inf.predict(np.array([[qx, qy]], dtype=float))
                t_val = float(pred["T"][0])
                st.metric("Temperatura predicha T(x, y)", f"{t_val:.4f} °C")
                if art_inf.model is not None:
                    audit = PhysicsAuditor.audit(art_inf.model)
                    st.json(audit)
            if ib2.button("Graficar mapa 2D completo del artefacto", width="stretch"):
                grid = GridSampler.sample_artifact_grid(art_inf, nx=120, ny=120)
                fig2d = InteractivePlotter.temperature_figure(grid, art_inf.problem, title=f"{all_runs[r_sel]['run_id']}")
                st.plotly_chart(fig2d, width="stretch", config={"scrollZoom": True, "displaylogo": False})
