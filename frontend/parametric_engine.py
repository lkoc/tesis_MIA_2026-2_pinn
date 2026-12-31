"""Motor paramétrico 3D/9D y de optimización tecnoeconómica CAPEX+OPEX para el frontend."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc
import torch

import pinn_thermal.models  # noqa: F401
from pinn_thermal.core.artifact import SolutionArtifact
from pinn_thermal.core.base_model import ModelRegistry
from pinn_thermal.core.device import DeviceManager
from pinn_thermal.core.iec60287 import IEC60287Solver, IEC60502CorrectionFactorSolver
from pinn_thermal.core.objective import PhysicsObjective
from pinn_thermal.core.parametric_trainer import ParametricPINNTrainer, ParametricTrainConfig
from pinn_thermal.core.problem import ThermalProblem2D
from pinn_thermal.core.trainer import (
    PINNTrainer,
    TrainConfig,
    _build_first_order_optimizer,
    _build_lr_scheduler,
    _cpu_thread_scope,
)
from pinn_thermal.fem.runner import FEniCSxAdapter
from pinn_thermal.models.parametric import (
    ParametricCurrentWrapper,
    ParametricDirectPINN,
    ParametricProblemBridge,
)


PHYS_COLS = ["rho_soil", "rho_bf", "rho_conc", "S", "Y_c", "wb", "hb"]
OPT_COLS = ["wb", "hb", "Y_c", "S", "rho_bf", "rho_conc"]

DEFAULT_P_MIN = np.array([0.8, 0.5, 0.5, 0.30, 0.85, 0.90, 0.35], dtype=float)
DEFAULT_P_MAX = np.array([6.0, 1.5, 1.5, 0.45, 3.80, 1.30, 1.10], dtype=float)

R0_20_EQ = 1.7973e-5
CS_20_EQ = 3.7560e-7
T_INT_PHYS = 0.6769
LF_CYCLIC_FACTOR = 0.808

CABLE_CATALOG: dict[int, dict[str, float]] = {
    600: {"R20_ohm_m": 4.5500e-5, "r_cond_m": 0.0155, "T_int_K_m_W": 0.768, "capex_usd_km": 380_000.0},
    800: {"R20_ohm_m": 3.4500e-5, "r_cond_m": 0.0178, "T_int_K_m_W": 0.740, "capex_usd_km": 450_000.0},
    1000: {"R20_ohm_m": 2.8000e-5, "r_cond_m": 0.0195, "T_int_K_m_W": 0.718, "capex_usd_km": 520_000.0},
    1200: {"R20_ohm_m": 2.4200e-5, "r_cond_m": 0.0214, "T_int_K_m_W": 0.703, "capex_usd_km": 600_000.0},
    1400: {"R20_ohm_m": 2.1200e-5, "r_cond_m": 0.0231, "T_int_K_m_W": 0.690, "capex_usd_km": 680_000.0},
    1600: {"R20_ohm_m": 1.9046e-5, "r_cond_m": 0.0247, "T_int_K_m_W": 0.677, "capex_usd_km": 760_000.0},
}

CONFIGS_CASE_B: list[tuple[str, int, int, str]] = [
    ("600 mm² (1c, plana)", 600, 1, "flat"),
    ("800 mm² (1c, plana)", 800, 1, "flat"),
    ("1000 mm² (1c, plana)", 1000, 1, "flat"),
    ("1400 mm² (1c, plana)", 1400, 1, "flat"),
    ("1600 mm² (1c, plana)", 1600, 1, "flat"),
    ("600 mm² (2c, plana)", 600, 2, "flat"),
    ("800 mm² (2c, plana)", 800, 2, "flat"),
    ("1000 mm² (2c, plana)", 1000, 2, "flat"),
    ("1400 mm² (1c, trifol.)", 1400, 1, "trefoil"),
    ("1600 mm² (1c, trifol.)", 1600, 1, "trefoil"),
    ("800 mm² (2c, trifol.)", 800, 2, "trefoil"),
]


@dataclass
class EconConfig:
    n_years: int = 25
    discount_rate: float = 0.08
    c_energy_usd_kwh: float = 0.08
    daily_lf: float = 0.85
    lf_cyclic: float = LF_CYCLIC_FACTOR
    v_ll_kv: float = 231.0
    pf_sys: float = 0.95
    t_limit: float = 90.0
    t_amb: float = 20.0
    rho_soil: float = 1.2
    c_exc_usd_m3: float = 45.0
    c_bf_base_usd_m3: float = 75.0
    c_bf_k_prem_usd_m3: float = 95.0
    c_conc_base_usd_m3: float = 180.0
    c_conc_k_prem_usd_m3: float = 120.0
    cable_capex_scale: float = 1.0

    @property
    def pv_factor(self) -> float:
        return float(sum(1.0 / ((1.0 + self.discount_rate) ** t) for t in range(1, int(self.n_years) + 1)))

    @property
    def llf_loss(self) -> float:
        return 0.3 * self.daily_lf + 0.7 * (self.daily_lf ** 2)


@dataclass
class CYMCAP9DContext:
    repo_root: Path
    data_dir: Path
    work_dir: Path
    base_doc: dict[str, Any]
    prob_base: ThermalProblem2D
    base_model: Any
    p_min: np.ndarray
    p_max: np.ndarray
    opt_bounds: np.ndarray
    base_row: dict[str, float]
    df_train: pd.DataFrame | None
    df_val: pd.DataFrame | None
    xy_mid_unit: torch.Tensor
    rids_mid_1: torch.Tensor
    base_feats_mid: torch.Tensor
    mid_region_id: int
    n_cond_pts: int = 12


def load_cymcap_9d_context(repo_root: str | Path) -> CYMCAP9DContext:
    root = Path(repo_root).resolve()
    data_dir = root / "notebooks_CYME" / "Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP"
    work_dir = root / "notebooks_CYME" / "cymcap_workspace" / "runs" / "nb07_cymcap_231kv_v2"
    base_json = data_dir / "problem.json"
    if not base_json.is_file():
        raise FileNotFoundError(f"No se encontró problem.json CYMCAP en {base_json}.")
    base_doc = json.loads(base_json.read_text(encoding="utf-8-sig"))

    base_art_dir = work_dir / "base_M0R_w64"
    if (base_art_dir / "model.pt").is_file():
        art_base = SolutionArtifact.load(base_art_dir, device="cpu", selection="inference")
        prob_base = art_base.problem
        base_model = art_base.model
    else:
        prob_base = ThermalProblem2D.from_json(base_doc)
        base_model = ModelRegistry.build(prob_base, "M0R", width=64, depth=3, activation="tanh")

    col_names = ["rho_soil", "rho_bf", "rho_conc", "n_cables", "S", "Y_c", "wb", "hb", "I_CYM", "W_cym", "area"]
    df_tr: pd.DataFrame | None = None
    df_va: pd.DataFrame | None = None
    tr_xlsx = data_dir / "data_374_cases.xlsx"
    va_xlsx = data_dir / "data_46_cases.xlsx"
    if tr_xlsx.is_file() and va_xlsx.is_file():
        df_tr = pd.read_excel(tr_xlsx, header=None)
        df_va = pd.read_excel(va_xlsx, header=None)
        df_tr.columns = col_names[: df_tr.shape[1]]
        df_va.columns = col_names[: df_va.shape[1]]
        p_min = np.minimum(df_tr[PHYS_COLS].min().values, df_va[PHYS_COLS].min().values).astype(float)
        p_max = np.maximum(df_tr[PHYS_COLS].max().values, df_va[PHYS_COLS].max().values).astype(float)
        base_row = {k: float(v) for k, v in df_tr.iloc[1].to_dict().items()}
    else:
        p_min = DEFAULT_P_MIN.copy()
        p_max = DEFAULT_P_MAX.copy()
        base_row = {"rho_soil": 1.2, "rho_bf": 0.9, "rho_conc": 1.0, "S": 0.35, "Y_c": 1.75, "wb": 1.10, "hb": 0.50}

    opt_bounds = np.array(
        [
            [float(p_min[5]), float(p_max[5])],
            [float(p_min[6]), float(p_max[6])],
            [float(p_min[4]), float(p_max[4])],
            [float(p_min[3]), float(p_max[3])],
            [float(p_min[1]), float(p_max[1])],
            [float(p_min[2]), float(p_max[2])],
        ],
        dtype=float,
    )

    c_regs_base = [r for r in prob_base.regions if r.shape.shape_type == "disk"]
    c_mid_reg = c_regs_base[1] if len(c_regs_base) > 1 else c_regs_base[0]
    n_cond_pts = 12
    xy_mid = torch.as_tensor(prob_base.sample_region_interior(c_mid_reg, n_cond_pts, rng=17 + c_mid_reg.id), dtype=torch.float32)
    rids_mid = torch.full((n_cond_pts,), c_mid_reg.id, dtype=torch.long)
    base_feats = prob_base.coordinates_global_batched(xy_mid, rids_mid, unit_box=False, mode="region_coordinates")

    return CYMCAP9DContext(
        repo_root=root,
        data_dir=data_dir,
        work_dir=work_dir,
        base_doc=base_doc,
        prob_base=prob_base,
        base_model=base_model,
        p_min=p_min,
        p_max=p_max,
        opt_bounds=opt_bounds,
        base_row=base_row,
        df_train=df_tr,
        df_val=df_va,
        xy_mid_unit=xy_mid,
        rids_mid_1=rids_mid,
        base_feats_mid=base_feats,
        mid_region_id=int(c_mid_reg.id),
        n_cond_pts=n_cond_pts,
    )


def filter_true_9d_checkpoints(ckpts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filtra checkpoints 9D reales (excluyendo modelos 2D puros como V3_Stage1_M0R2D)."""
    valid: list[dict[str, Any]] = []
    for c in ckpts:
        name = str(c.get("name", ""))
        if "Stage1_M0R2D" in name:
            continue
        valid.append(c)
    valid.sort(key=lambda c: (0 if "V4_Warm9D_Hybrid_NoIEC" in str(c.get("name", "")) else 1, str(c.get("name", ""))))
    return valid


def load_9d_checkpoint_model(ctx: CYMCAP9DContext, ckpt_dir: str | Path) -> tuple[ParametricDirectPINN, dict[str, Any]]:
    cdir = Path(ckpt_dir)
    meta_p = cdir / "meta.json"
    pt_p = cdir / "model.pt"
    meta = json.loads(meta_p.read_text(encoding="utf-8-sig")) if meta_p.is_file() else {}
    payload = torch.load(pt_p, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload

    w0 = sd["networks.0.0.weight"]
    width = int(w0.shape[0])
    base_in = int(ctx.prob_base.input_size(ctx.prob_base.regions[0], "global"))
    n_params = int(w0.shape[1]) - base_in
    n_linears = sum(1 for k in sd if k.startswith("networks.0.") and k.endswith(".weight"))
    depth = max(1, n_linears - 1)
    activation = str(meta.get("arch_sig", {}).get("activation", "tanh"))

    model = ParametricDirectPINN(
        ctx.prob_base,
        ctx.base_model,
        n_params=n_params,
        width=width,
        depth=depth,
        activation=activation,
        architecture=f"M0R_9D_{cdir.name}",
    ).to("cpu", torch.float32)
    model.load_state_dict(sd)
    model.eval()
    return model, meta


def build_cymcap_doc_from_params(
    base_doc: dict[str, Any],
    wb: float,
    hb: float,
    Yc: float,
    S: float,
    rho_bf: float,
    rho_conc: float,
    rho_soil: float = 1.2,
    I_A: float = 1150.0,
    caliber_mm2: int = 1600,
    case_id: str = "opt_case",
) -> dict[str, Any]:
    cal = CABLE_CATALOG[int(caliber_mm2)]
    r20 = cal["R20_ohm_m"]
    w_i = (float(I_A) ** 2) * r20
    q_vol = w_i / (math.pi * (cal["r_cond_m"] ** 2))
    half_w = max(0.5 * float(wb), float(S) + 0.145)
    y_cc_bot = min(-(float(Yc) + 0.5 * float(hb)), -(float(Yc) + 0.145))
    y_cc_top = max(-(float(Yc) - 0.5 * float(hb)), -(float(Yc) - 0.145))
    doc = copy.deepcopy(base_doc)
    doc["id"] = case_id
    doc["metadata"]["electrical"]["R20_ohm_m"] = r20
    doc["metadata"]["electrical"]["power_W_m"] = w_i
    for reg in doc["regions"]:
        nm = reg["id"]
        if nm == "suelo_nativo":
            reg["conductivity"] = 1.0 / float(rho_soil)
        elif nm == "relleno_backfill":
            reg["conductivity"] = 1.0 / float(rho_bf)
            reg["shape"]["bounds"] = [-half_w, half_w, y_cc_top, 0.0]
        elif nm == "banco_concreto":
            reg["conductivity"] = 1.0 / float(rho_conc)
            reg["shape"]["bounds"] = [-half_w, half_w, y_cc_bot, y_cc_top]
        elif nm.startswith("cable_"):
            c_idx = int(nm.split("_")[1])
            reg["shape"]["center"] = [[-float(S), 0.0, float(S)][c_idx], -float(Yc)]
            if nm.endswith("_layer_0"):
                reg["shape"]["radius_m"] = cal["r_cond_m"]
                reg["source"] = q_vol
    return doc


def _norm_xi(ctx: CYMCAP9DContext, P: np.ndarray) -> np.ndarray:
    return (2.0 * (P - ctx.p_min[None, :]) / np.maximum(ctx.p_max - ctx.p_min, 1e-9)[None, :] - 1.0).astype(np.float32)


def eval_pinn_9d_single_field(
    ctx: CYMCAP9DContext,
    model_9d: ParametricDirectPINN,
    wb: float,
    hb: float,
    Yc: float,
    S: float,
    rho_bf: float,
    rho_conc: float,
    rho_soil: float = 1.2,
    I_A: float = 1200.0,
    caliber_mm2: int = 1600,
    nx: int = 120,
    ny: int = 90,
) -> dict[str, Any]:
    doc = build_cymcap_doc_from_params(
        ctx.base_doc, wb, hb, Yc, S, rho_bf, rho_conc, rho_soil=rho_soil, I_A=I_A, caliber_mm2=caliber_mm2, case_id="pinn9d_field"
    )
    prob = ThermalProblem2D.from_json(doc)
    P = np.array([[rho_soil, rho_bf, rho_conc, S, Yc, wb, hb]], dtype=float)
    xi = _norm_xi(ctx, P)[0]

    x_zoom = np.linspace(-1.6, 1.6, nx)
    y_zoom = np.linspace(-(float(Yc) + 0.5 * float(hb) + 0.7), 0.0, ny)
    xx, yy = np.meshgrid(x_zoom, y_zoom)
    xy_np = np.column_stack([xx.ravel(), yy.ravel()])
    rids_np = prob.owner_index(xy_np)

    t0 = time.perf_counter()
    model_9d.eval()
    orig_prob = model_9d.problem
    try:
        model_9d.problem = prob
        model_9d.set_xi(xi)
        with torch.no_grad():
            xy_t = torch.as_tensor(xy_np, dtype=torch.float32)
            rids_t = torch.as_tensor(rids_np, dtype=torch.long)
            T_grid = model_9d.field_batched(xy_t, rids_t)[0].numpy().reshape(ny, nx)
    finally:
        model_9d.problem = orig_prob

    batch_res = eval_pinn_9d_batch(
        ctx, model_9d, np.array([[wb, hb, Yc, S, rho_bf, rho_conc]], dtype=float), I_A, caliber_mm2=caliber_mm2, rho_soil=rho_soil
    )
    inf_ms = 1000.0 * (time.perf_counter() - t0)

    r_th_2d = float(batch_res["R_th_2d"][0])
    cal = CABLE_CATALOG[int(caliber_mm2)]
    r20 = cal["R20_ohm_m"]
    r90 = r20 * (1.0 + 0.00393 * 70.0)
    i_star_cont = math.sqrt(70.0 / max(r90 * (cal["T_int_K_m_W"] + r_th_2d), 1e-12))
    i_star_cyc = math.sqrt(70.0 / max(r90 * (cal["T_int_K_m_W"] + LF_CYCLIC_FACTOR * r_th_2d), 1e-12))

    return {
        "problem": prob,
        "x": x_zoom,
        "y": y_zoom,
        "T_grid": T_grid,
        "T_max_C": float(batch_res["T_max"][0]),
        "R_th_2d": r_th_2d,
        "I_star_cont_A": i_star_cont,
        "I_star_cyc_A": i_star_cyc,
        "inf_ms": inf_ms,
    }


def benchmark_9d_on_cymcap_420(ctx: CYMCAP9DContext, model_9d: ParametricDirectPINN) -> dict[str, Any]:
    if ctx.df_train is None or ctx.df_val is None:
        raise FileNotFoundError("No se encontraron data_374_cases.xlsx y data_46_cases.xlsx.")
    df_all = pd.concat([ctx.df_train.assign(split="train"), ctx.df_val.assign(split="val")], ignore_index=True)
    xi_all = _norm_xi(ctx, df_all[PHYS_COLS].values.astype(float))
    M = len(df_all)

    feats = ctx.base_feats_mid.unsqueeze(0).expand(M, -1, -1).reshape(M * ctx.n_cond_pts, -1)
    rids = ctx.rids_mid_1.unsqueeze(0).expand(M, -1).reshape(-1)
    xi_t = torch.from_numpy(xi_all).unsqueeze(1).expand(-1, ctx.n_cond_pts, -1).reshape(M * ctx.n_cond_pts, -1)

    t0 = time.perf_counter()
    model_9d.eval()
    with torch.no_grad():
        T_all = model_9d.forward_features_batched(feats, xi_t, rids).numpy().reshape(M, ctx.n_cond_pts)
    inf_ms = 1000.0 * (time.perf_counter() - t0)

    T_mean = T_all.mean(axis=1)
    S_vals = df_all["S"].values.astype(float)
    r20_vals = R0_20_EQ + CS_20_EQ / np.maximum(S_vals, 0.1)
    w_base = (1150.0 ** 2) * r20_vals
    r4_2d = np.maximum((T_mean - 20.0) / w_base - T_INT_PHYS, 0.05)
    r90_vals = r20_vals * (1.0 + 0.00393 * 70.0)
    I_pred = np.sqrt(70.0 / np.maximum(r90_vals * (T_INT_PHYS + LF_CYCLIC_FACTOR * r4_2d), 1e-12))
    I_true = df_all["I_CYM"].values.astype(float)

    def _metrics(mask: np.ndarray) -> dict[str, float]:
        yt, yp = I_true[mask], I_pred[mask]
        err = yp - yt
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        return {
            "MAPE [%]": round(float(100.0 * np.mean(np.abs(err) / yt)), 3),
            "MAE [A]": round(float(np.mean(np.abs(err))), 2),
            "RMSE [A]": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "R2": round(float(1.0 - ss_res / max(ss_tot, 1e-12)), 4),
        }

    m_tr = (df_all["split"].values == "train")
    m_va = (df_all["split"].values == "val")
    return {
        "train": _metrics(m_tr),
        "val": _metrics(m_va),
        "all": _metrics(np.ones(M, dtype=bool)),
        "I_true": I_true,
        "I_pred": I_pred,
        "is_val": m_va,
        "inf_ms": inf_ms,
    }


def sweep_9d_1d(
    ctx: CYMCAP9DContext,
    models_map: dict[str, ParametricDirectPINN],
    param_col: str,
    base_vals: dict[str, float],
    I_A: float = 1200.0,
    caliber_mm2: int = 1600,
    n_pts: int = 35,
) -> dict[str, Any]:
    p_idx = PHYS_COLS.index(param_col)
    grid = np.linspace(float(ctx.p_min[p_idx]), float(ctx.p_max[p_idx]), n_pts)
    rows = []
    for v in grid:
        d = dict(base_vals)
        d[param_col] = float(v)
        if param_col == "S":
            d["wb"] = max(float(d["wb"]), 2.0 * float(v) + 0.30)
        rows.append([d["wb"], d["hb"], d["Y_c"], d["S"], d["rho_bf"], d["rho_conc"]])
    X = np.array(rows, dtype=float)
    rs = np.full(n_pts, float(base_vals["rho_soil"]), dtype=float) if param_col != "rho_soil" else grid

    curves: dict[str, dict[str, np.ndarray]] = {}
    cal = CABLE_CATALOG[int(caliber_mm2)]
    r90 = cal["R20_ohm_m"] * (1.0 + 0.00393 * 70.0)
    for name, m in models_map.items():
        res = eval_pinn_9d_batch(ctx, m, X, I_A, caliber_mm2=caliber_mm2, rho_soil=rs)
        i_cyc = np.sqrt(70.0 / np.maximum(r90 * (cal["T_int_K_m_W"] + LF_CYCLIC_FACTOR * res["R_th_2d"]), 1e-12))
        curves[name] = {"T_max": res["T_max"], "I_star_cyc": i_cyc}
    return {"grid": grid, "param_col": param_col, "curves": curves}


def train_parametric_current_3d(
    problem: ThermalProblem2D,
    arch: str,
    i_min: float,
    i_max: float,
    r20: float,
    alpha20: float,
    t_limit: float,
    adam_steps: int,
    lbfgs_steps: int,
    width: int,
    depth: int,
    exact_bc_lift: bool,
    out_dir: Path,
    base_artifact: SolutionArtifact | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device_t = DeviceManager.resolve("cpu")
    dtype_t = torch.float32
    torch.manual_seed(11)
    rng_par = np.random.default_rng(101)

    if base_artifact is not None and base_artifact.model is not None:
        wrap_base = copy.deepcopy(base_artifact.model)
    else:
        if on_progress:
            on_progress(0.05, "Entrenando base 2D warm-start...")
        ws_cfg = TrainConfig(
            adam_steps=120,
            lbfgs_steps=20,
            lbfgs_iterations=10,
            width=max(int(width), 24),
            depth=max(int(depth), 2),
            dtype="float32",
            lbfgs_dtype="float64",
            device="cpu",
            focus_surfaces=False,
            weights={"energy": 100.0},
            exact_energy=True,
            full_audit=False,
        )
        wrap_base = PINNTrainer(ws_cfg).train(problem, arch, out_dir / "base_warmstart", overwrite=True).model

    t0 = time.perf_counter()
    param_model = ParametricCurrentWrapper(
        wrap_base, float(i_min), float(i_max), width=int(width), depth=int(depth), exact_bc_lift=bool(exact_bc_lift)
    ).to(device=device_t, dtype=dtype_t)

    cond_regs = [r for r in problem.regions if r.shape.shape_type == "disk"]
    if not cond_regs:
        cond_regs = [problem.regions[c] for c in problem.conductors()] or [problem.regions[0]]
    cond_groups = [
        (reg, torch.as_tensor(problem.sample_region_interior(reg, 64, rng=17 + reg.id), dtype=dtype_t, device=device_t))
        for reg in cond_regs
    ]
    w0_base = max(float(problem.power_total), 1e-12)

    def _coupled_w_ratio(curr_a: float) -> tuple[float, float]:
        t_m = float(problem.T_ref)
        for _ in range(3):
            r_eff = float(r20) * (1.0 + float(alpha20) * (t_m - float(problem.T_ref)))
            w_r = ((float(curr_a) ** 2) * r_eff) / w0_base
            param_model.set_current_state(float(curr_a), float(w_r))
            with torch.no_grad():
                t_c = torch.cat([param_model.field(reg, xy_c)[0].reshape(-1) for reg, xy_c in cond_groups], dim=0)
                t_m = float(t_c.mean())
        r_eff = float(r20) * (1.0 + float(alpha20) * (t_m - float(problem.T_ref)))
        return ((float(curr_a) ** 2) * r_eff) / w0_base, t_m

    param_obj = PhysicsObjective(
        model=param_model,
        seed=101,
        sampling="mixed",
        weights={"pde": 1.0, "energy": 100.0, "interface_flux": 100.0},
        exact_energy=bool(param_model.exact_constraints),
        focused=False,
        focus_surfaces=False,
        n_interior=512,
        n_layer=256,
        n_face=128,
        n_boundary=128,
    )

    best_par = {"loss": float("inf"), "corr": copy.deepcopy(param_model.corr_net.state_dict())}
    total_s = max(int(adam_steps) + int(lbfgs_steps), 1)
    with _cpu_thread_scope(device_t, 1, int(width), True):
        trainable = [p for p in param_model.corr_net.parameters() if p.requires_grad]
        opt_p = _build_first_order_optimizer("NAdam", trainable, lr=2e-3, weight_decay=0.0)
        sch_p = _build_lr_scheduler("cosine", opt_p, adam_steps=max(int(adam_steps), 1), lr=2e-3)
        for st_idx in range(int(adam_steps)):
            u_lo = float(st_idx) / max(int(adam_steps), 1)
            u_hi = float(st_idx + 1) / max(int(adam_steps), 1)
            curr_val = float(i_min) + (float(i_max) - float(i_min)) * float(
                rng_par.uniform(0.0, 1.0) if st_idx > 10 else rng_par.uniform(u_lo, u_hi)
            )
            w_ratio, _ = _coupled_w_ratio(curr_val)
            param_model.set_current_state(curr_val, w_ratio)
            param_obj.source_scale = w_ratio
            opt_p.zero_grad(set_to_none=True)
            phys_tot, _, _ = param_obj()
            loss_p = phys_tot / (max(w_ratio, 1e-3) ** 2)
            if torch.isfinite(loss_p):
                lv = float(loss_p.detach())
                if lv < best_par["loss"]:
                    best_par.update(loss=lv, corr=copy.deepcopy(param_model.corr_net.state_dict()))
                loss_p.backward()
                opt_p.step()
                sch_p.step()
            if on_progress and (st_idx % 10 == 0 or st_idx == int(adam_steps) - 1):
                on_progress(min(0.8 * (st_idx + 1) / max(int(adam_steps), 1), 0.8), f"NAdam paso {st_idx + 1}/{adam_steps}")

        if int(lbfgs_steps) > 0:
            param_model.corr_net.load_state_dict(best_par["corr"])
            param_model.to(device=device_t, dtype=torch.float64)
            param_obj.to_dtype(torch.float64)
            cond_groups = [(reg, xy_c.to(device=device_t, dtype=torch.float64)) for reg, xy_c in cond_groups]
            anchor_c = [float(c) for c in np.linspace(float(i_min), float(i_max), 4)]
            anchor_w = [_coupled_w_ratio(c)[0] for c in anchor_c]
            best_par["corr"] = copy.deepcopy(param_model.corr_net.state_dict())
            trainable = [p for p in param_model.corr_net.parameters() if p.requires_grad]
            lbfgs_p = torch.optim.LBFGS(trainable, lr=1.0, max_iter=5, history_size=20, line_search_fn="strong_wolfe")

            def _clos():
                lbfgs_p.zero_grad()
                tot = torch.zeros((), dtype=torch.float64, device=device_t)
                for ca, wa in zip(anchor_c, anchor_w):
                    param_model.set_current_state(ca, wa)
                    param_obj.source_scale = wa
                    pt, _, _ = param_obj()
                    tot = tot + pt / ((max(wa, 1e-3) ** 2) * len(anchor_c))
                tot.backward()
                return tot

            for l_idx in range(int(lbfgs_steps)):
                try:
                    ls = lbfgs_p.step(_clos)
                    if ls is not None and torch.isfinite(ls) and float(ls.detach()) < best_par["loss"]:
                        best_par.update(loss=float(ls.detach()), corr=copy.deepcopy(param_model.corr_net.state_dict()))
                except RuntimeError:
                    break
                if on_progress:
                    on_progress(0.8 + 0.2 * (l_idx + 1) / max(int(lbfgs_steps), 1), f"L-BFGS paso {l_idx + 1}/{lbfgs_steps}")
            param_model.corr_net.load_state_dict(best_par["corr"])

    elapsed_s = float(time.perf_counter() - t0)
    Is_curve = np.linspace(float(i_min), float(i_max), 81)
    t_inf0 = time.perf_counter()
    tmax_curve, tmean_curve = [], []
    param_model.eval()
    with torch.no_grad():
        for cv in Is_curve:
            wr, tm_p = _coupled_w_ratio(float(cv))
            param_model.set_current_state(float(cv), float(wr))
            tc = torch.cat([param_model.field(reg, xy_c)[0].reshape(-1) for reg, xy_c in cond_groups], dim=0).cpu().numpy()
            tmax_curve.append(float(np.max(tc)))
            tmean_curve.append(tm_p)
    query_ms = 1000.0 * (time.perf_counter() - t_inf0) / len(Is_curve)
    tmax_arr = np.asarray(tmax_curve, dtype=float)
    i_star = float(np.interp(float(t_limit), tmax_arr, Is_curve))

    torch.save({"corr_net": param_model.corr_net.state_dict()}, out_dir / "parametric_I_corr.pt")
    summary = {
        "case": problem.id,
        "architecture": param_model.architecture,
        "I_star_A": i_star,
        "elapsed_s": elapsed_s,
        "query_ms": query_ms,
        "Is_curve": Is_curve.tolist(),
        "Tmax_curve": tmax_arr.tolist(),
    }
    (out_dir / "parametric_I_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_or_resume_9d_pinn(
    ctx: CYMCAP9DContext,
    name: str,
    ckpt_dir: Path,
    width: int = 24,
    depth: int = 2,
    n_lhs: int = 16,
    lhs_batch_size: int = 4,
    adam_steps: int = 1000,
    lbfgs_steps: int = 150,
    first_order_optimizer: str = "NAdam",
    lr: float = 2e-3,
    lbfgs_dtype: str = "float64",
    warm_start: bool = True,
    continue_from_cache: bool = True,
    rewrite: bool = False,
    reset_lbfgs: bool = False,
) -> dict[str, Any]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model = ParametricDirectPINN(
        ctx.prob_base, ctx.base_model, n_params=len(PHYS_COLS), width=int(width), depth=int(depth), activation="tanh"
    ).to("cpu", torch.float32)

    if warm_start and (rewrite or not continue_from_cache or not (ckpt_dir / "model.pt").is_file()):
        model.init_from_base_2d(ctx.base_model, func_transfer_steps=200)

    lhs_u = qmc.LatinHypercube(d=len(PHYS_COLS), seed=19, optimization="random-cd").random(int(n_lhs))
    bridges: list[ParametricProblemBridge] = []
    for k, u in enumerate(lhs_u):
        vals = {c: float(ctx.p_min[j] + u[j] * (ctx.p_max[j] - ctx.p_min[j])) for j, c in enumerate(PHYS_COLS)}
        vals["wb"] = max(vals["wb"], 2.0 * vals["S"] + 0.30)
        doc_k = build_cymcap_doc_from_params(
            ctx.base_doc,
            vals["wb"],
            vals["hb"],
            vals["Y_c"],
            vals["S"],
            vals["rho_bf"],
            vals["rho_conc"],
            rho_soil=vals["rho_soil"],
            case_id=f"lhs9d_{k}",
        )
        prob_k = ThermalProblem2D.from_json(doc_k)
        xi_k = _norm_xi(ctx, np.array([[vals[c] for c in PHYS_COLS]], dtype=float))[0]
        bridges.append(ParametricProblemBridge(prob_k, model, xi_k))

    arch_sig = {"width": int(width), "depth": int(depth), "activation": "tanh", "n_lhs": int(n_lhs)}
    cfg = ParametricTrainConfig(
        adam_steps=int(adam_steps),
        lbfgs_steps=int(lbfgs_steps),
        first_order_optimizer=first_order_optimizer,
        lr=float(lr),
        lbfgs_dtype=lbfgs_dtype,
        lhs_batch_size=int(lhs_batch_size),
        rewrite=bool(rewrite),
        continue_from_cache=bool(continue_from_cache),
        reset_lbfgs=bool(reset_lbfgs),
    )
    trainer = ParametricPINNTrainer(cfg)
    _, history, elapsed_s, meta = trainer.train(
        name,
        model,
        bridges,
        ckpt_dir=ckpt_dir,
        arch_sig=arch_sig,
        extra_loss_fn=lambda dt: model.parametric_l2_penalty().to(dt),
    )
    return {"ckpt_dir": ckpt_dir, "history": history, "elapsed_s": elapsed_s, "meta": meta}


def _compute_capex_opex(
    X: np.ndarray,
    T_cond_mean: np.ndarray,
    I_A: np.ndarray,
    caliber_mm2: int = 1600,
    n_circuits: int = 1,
    layout: str = "flat",
    econ: EconConfig | None = None,
) -> dict[str, np.ndarray]:
    ec = econ or EconConfig()
    wb, hb, Yc, S, rho_bf, rho_conc = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5]
    w_1c = np.maximum(0.65 * wb, 0.65) if layout == "trefoil" else np.maximum(wb, 2.0 * S + 0.29)
    w_trench = w_1c if n_circuits == 1 else (2.0 * w_1c + 0.50)
    y_cc_bot = np.maximum(Yc + 0.5 * hb, Yc + 0.145)
    y_cc_top = np.maximum(Yc - 0.5 * hb, 0.0)
    vol_exc = 1000.0 * w_trench * y_cc_bot
    vol_conc = 1000.0 * w_trench * np.maximum(y_cc_bot - y_cc_top, 0.10)
    vol_bf = 1000.0 * w_trench * y_cc_top
    c_bf_unit = ec.c_bf_base_usd_m3 + ec.c_bf_k_prem_usd_m3 * np.maximum(1.0 / rho_bf - 1.0 / 1.2, 0.0)
    c_conc_unit = ec.c_conc_base_usd_m3 + ec.c_conc_k_prem_usd_m3 * np.maximum(1.0 / rho_conc - 1.0 / 1.2, 0.0)
    capex_cable = np.full(len(X), n_circuits * ec.cable_capex_scale * CABLE_CATALOG[int(caliber_mm2)]["capex_usd_km"], dtype=float)
    capex_trench = vol_exc * ec.c_exc_usd_m3 + vol_bf * c_bf_unit + vol_conc * c_conc_unit
    capex_total = capex_cable + capex_trench

    r20 = CABLE_CATALOG[int(caliber_mm2)]["R20_ohm_m"] * (0.94 if layout == "trefoil" else 1.0)
    r_eff = r20 * (1.0 + 0.00393 * (T_cond_mean - ec.t_amb))
    I_per_circ = I_A / float(n_circuits)
    w_loss_km_kw = float(n_circuits) * 3.0 * (I_per_circ ** 2) * r_eff
    opex_annual = w_loss_km_kw * 8760.0 * ec.llf_loss * ec.c_energy_usd_kwh
    opex_npv = opex_annual * ec.pv_factor
    return {
        "capex_cable": capex_cable,
        "capex_trench": capex_trench,
        "capex_total": capex_total,
        "opex_npv": opex_npv,
        "npv_total": capex_total + opex_npv,
        "w_loss_km_kw": w_loss_km_kw,
        "area_bf_m2": w_trench * y_cc_top,
        "w_trench_m": w_trench,
    }


def eval_pinn_9d_batch(
    ctx: CYMCAP9DContext,
    model_9d: ParametricDirectPINN,
    X: np.ndarray,
    I_A: Any,
    caliber_mm2: int = 1600,
    rho_soil: Any = 1.2,
    n_circuits: int = 1,
    layout: str = "flat",
    econ: EconConfig | None = None,
) -> dict[str, np.ndarray]:
    ec = econ or EconConfig()
    X = np.atleast_2d(np.asarray(X, dtype=float)).copy()
    X[:, 0] = np.clip(np.maximum(X[:, 0], 2.0 * X[:, 3] + 0.30), ctx.opt_bounds[0, 0], ctx.opt_bounds[0, 1])
    M = len(X)
    I_arr = np.broadcast_to(np.asarray(I_A, dtype=float), (M,))
    rs_arr = np.broadcast_to(np.asarray(rho_soil, dtype=float), (M,))
    P = np.column_stack([rs_arr, X[:, 4], X[:, 5], X[:, 3], X[:, 2], X[:, 0], X[:, 1]])
    xi_np = _norm_xi(ctx, P)

    feats = ctx.base_feats_mid.unsqueeze(0).expand(M, -1, -1).reshape(M * ctx.n_cond_pts, -1)
    rids = ctx.rids_mid_1.unsqueeze(0).expand(M, -1).reshape(-1)
    xi_t = torch.from_numpy(xi_np).unsqueeze(1).expand(-1, ctx.n_cond_pts, -1).reshape(M * ctx.n_cond_pts, -1)
    model_9d.eval()
    with torch.no_grad():
        T_base_pred = model_9d.forward_features_batched(feats, xi_t, rids).numpy().reshape(M, ctx.n_cond_pts).mean(axis=1)

    w_base_ref = (1150.0 ** 2) * CABLE_CATALOG[1600]["R20_ohm_m"]
    r_th_2d = np.maximum((T_base_pred - ec.t_amb) / w_base_ref - CABLE_CATALOG[1600]["T_int_K_m_W"], 0.05)
    f_mut = (1.18 if n_circuits == 2 else 1.0) * (1.12 if layout == "trefoil" else 1.0)
    cal = CABLE_CATALOG[int(caliber_mm2)]
    r_th_tot = cal["T_int_K_m_W"] + ec.lf_cyclic * f_mut * r_th_2d
    r20 = cal["R20_ohm_m"] * (0.94 if layout == "trefoil" else 1.0)
    alpha = 0.00393
    I_per_circ = I_arr / float(n_circuits)
    num = ec.t_amb + (I_per_circ ** 2) * r20 * (1.0 - 20.0 * alpha) * r_th_tot
    den = 1.0 - (I_per_circ ** 2) * r20 * alpha * r_th_tot
    T_cond = np.where(den > 0.05, num / np.maximum(den, 0.05), 350.0)
    econ_res = _compute_capex_opex(X, T_cond, I_arr, caliber_mm2=caliber_mm2, n_circuits=n_circuits, layout=layout, econ=ec)
    return {"T_max": T_cond, "R_th_2d": r_th_2d, **econ_res}


def eval_alt_engine_batch(
    engine_kind: str,
    ctx: CYMCAP9DContext,
    model_9d: ParametricDirectPINN,
    X: np.ndarray,
    I_A: Any,
    caliber_mm2: int = 1600,
    rho_soil: Any = 1.2,
    n_circuits: int = 1,
    layout: str = "flat",
    econ: EconConfig | None = None,
    fem_state: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    if engine_kind == "pinn_9d":
        return eval_pinn_9d_batch(ctx, model_9d, X, I_A, caliber_mm2=caliber_mm2, rho_soil=rho_soil, n_circuits=n_circuits, layout=layout, econ=econ)

    ec = econ or EconConfig()
    X = np.atleast_2d(np.asarray(X, dtype=float)).copy()
    X[:, 0] = np.clip(np.maximum(X[:, 0], 2.0 * X[:, 3] + 0.30), ctx.opt_bounds[0, 0], ctx.opt_bounds[0, 1])
    M = len(X)
    I_arr = np.broadcast_to(np.asarray(I_A, dtype=float), (M,))
    rs_arr = np.broadcast_to(np.asarray(rho_soil, dtype=float), (M,))
    T_cond = np.empty(M, dtype=float)
    r_th_2d = np.empty(M, dtype=float)
    iec_60287 = IEC60287Solver()
    iec_60502 = IEC60502CorrectionFactorSolver()

    for i in range(M):
        doc = build_cymcap_doc_from_params(
            ctx.base_doc, X[i, 0], X[i, 1], X[i, 2], X[i, 3], X[i, 4], X[i, 5],
            rho_soil=float(rs_arr[i]), I_A=float(I_arr[i] / n_circuits), caliber_mm2=caliber_mm2, case_id=f"opt_{engine_kind}_{i}",
        )
        prob = ThermalProblem2D.from_json(doc)
        k_s = 1.0 / float(rs_arr[i])
        if engine_kind == "iec_60287":
            T_cond[i] = float(iec_60287.solve_temperature_fixed_power(prob, k_soil_W_mK=k_s).Tmax_C)
            r_th_2d[i] = max((T_cond[i] - ec.t_amb) / max((I_arr[i] ** 2) * CABLE_CATALOG[int(caliber_mm2)]["R20_ohm_m"], 1e-6), 0.05)
        elif engine_kind == "iec_60502":
            T_cond[i] = float(iec_60502.solve(prob, k_soil_W_mK=k_s, T_limit_C=ec.t_limit).Tmax_at_nominal_C)
            r_th_2d[i] = max((T_cond[i] - ec.t_amb) / max((I_arr[i] ** 2) * CABLE_CATALOG[int(caliber_mm2)]["R20_ohm_m"], 1e-6), 0.05)
        else:
            if fem_state is not None and fem_state["count"] < fem_state["budget"]:
                fem_state["count"] += 1
                mode = "python" if engine_kind == "fem_python" else "wsl"
                art = FEniCSxAdapter(mode=mode).solve(prob, output_dir=fem_state["out_dir"], level=1, reuse_if_valid=False)
                T_cond[i] = float(art.result.get("Tmax_C", 95.0))
                r_th_2d[i] = max((T_cond[i] - ec.t_amb) / max((I_arr[i] ** 2) * CABLE_CATALOG[int(caliber_mm2)]["R20_ohm_m"], 1e-6), 0.05)
            else:
                fb = eval_pinn_9d_batch(ctx, model_9d, X[i : i + 1], I_arr[i : i + 1], caliber_mm2=caliber_mm2, rho_soil=rs_arr[i : i + 1], n_circuits=n_circuits, layout=layout, econ=ec)
                T_cond[i] = float(fb["T_max"][0])
                r_th_2d[i] = float(fb["R_th_2d"][0])

    econ_res = _compute_capex_opex(X, T_cond, I_arr, caliber_mm2=caliber_mm2, n_circuits=n_circuits, layout=layout, econ=ec)
    return {"T_max": T_cond, "R_th_2d": r_th_2d, **econ_res}


def repair_x(X: np.ndarray, bounds: np.ndarray, discrete_grids: dict[int, list[float]] | None = None) -> np.ndarray:
    X = np.clip(np.asarray(X, dtype=float), bounds[:, 0], bounds[:, 1])
    if X.ndim == 1:
        X[0] = np.clip(max(X[0], 2.0 * X[3] + 0.30), bounds[0, 0], bounds[0, 1])
        if discrete_grids:
            for idx, vals in discrete_grids.items():
                if idx < len(X) and vals:
                    X[idx] = min(vals, key=lambda g: abs(g - X[idx]))
    else:
        X[:, 0] = np.clip(np.maximum(X[:, 0], 2.0 * X[:, 3] + 0.30), bounds[0, 0], bounds[0, 1])
        if discrete_grids:
            for idx, vals in discrete_grids.items():
                if idx < X.shape[1] and vals:
                    arr = np.asarray(vals, dtype=float)
                    X[:, idx] = arr[np.argmin(np.abs(X[:, idx : idx + 1] - arr[None, :]), axis=1)]
    return X


def _score_feas(res: dict[str, np.ndarray]) -> np.ndarray:
    return res["obj"] + 1e7 * np.maximum(res["viol"], 0.0) + 1e5 * (res["viol"] > 0.0)


def _run_scipy_multistart(
    method: str,
    eval_fn: Callable[[np.ndarray], dict[str, np.ndarray]],
    bounds: np.ndarray,
    n_starts: int = 4,
    maxiter: int = 60,
    seed: int = 42,
    discrete_grids: dict[int, list[float]] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    d = len(bounds)
    u_starts = qmc.LatinHypercube(d=d, seed=seed).random(max(1, n_starts - 1))
    starts = np.vstack([bounds[:, 0] + u_starts * (bounds[:, 1] - bounds[:, 0]), 0.5 * (bounds[:, 0] + bounds[:, 1])])
    starts = repair_x(starts, bounds, discrete_grids)
    n_evals, best_val, best_res = 0, float("inf"), None
    best_viol_val, best_viol_res = float("inf"), None
    hist_xy: list[tuple[int, float]] = []

    for x0 in starts:
        def obj(x):
            nonlocal n_evals, best_val, best_res, best_viol_val, best_viol_res
            xr = repair_x(x, bounds, discrete_grids)
            n_evals += 1
            r = eval_fn(xr[None, :])
            val, viol = float(r["obj"][0]), float(r["viol"][0])
            if viol < best_viol_val:
                best_viol_val = viol
                best_viol_res = {"x": xr.copy(), **{k: float(v[0]) for k, v in r.items()}}
            if viol <= 1e-3 and val < best_val:
                best_val = val
                best_res = {"x": xr.copy(), **{k: float(v[0]) for k, v in r.items()}}
                hist_xy.append((n_evals, best_val))
            elif best_res is not None:
                hist_xy.append((n_evals, best_val))
            return val / 1e6

        def cons_t(x):
            nonlocal n_evals
            n_evals += 1
            return -float(eval_fn(repair_x(x, bounds, discrete_grids)[None, :])["viol"][0])

        cons = [{"type": "ineq", "fun": cons_t}]
        if method == "COBYLA":
            for j in range(d):
                cons.append({"type": "ineq", "fun": lambda x, _j=j: float(x[_j] - bounds[_j, 0])})
                cons.append({"type": "ineq", "fun": lambda x, _j=j: float(bounds[_j, 1] - x[_j])})
            res = minimize(obj, x0, method="COBYLA", constraints=cons, options={"maxiter": maxiter, "rhobeg": 0.15})
        else:
            res = minimize(obj, x0, method="SLSQP", bounds=list(zip(bounds[:, 0], bounds[:, 1])), constraints=cons, options={"maxiter": maxiter, "ftol": 1e-4, "eps": 1e-3})
        xr_f = repair_x(res.x, bounds, discrete_grids)
        r_f = eval_fn(xr_f[None, :])
        if float(r_f["viol"][0]) <= 0.05 and float(r_f["obj"][0]) < best_val:
            best_val = float(r_f["obj"][0])
            best_res = {"x": xr_f.copy(), **{k: float(v[0]) for k, v in r_f.items()}}
            hist_xy.append((n_evals, best_val))

    return {"best": best_res or best_viol_res, "n_evals": n_evals, "wall_s": time.perf_counter() - t0, "hist_xy": hist_xy}


def optimize_slsqp(eval_fn, bounds: np.ndarray, n_starts: int = 4, maxiter: int = 60, seed: int = 42, discrete_grids=None):
    return _run_scipy_multistart("SLSQP", eval_fn, bounds, n_starts=n_starts, maxiter=maxiter, seed=seed, discrete_grids=discrete_grids)


def optimize_cobyla(eval_fn, bounds: np.ndarray, n_starts: int = 4, maxiter: int = 100, seed: int = 43, discrete_grids=None):
    return _run_scipy_multistart("COBYLA", eval_fn, bounds, n_starts=n_starts, maxiter=maxiter, seed=seed, discrete_grids=discrete_grids)


def optimize_ga(eval_fn, bounds: np.ndarray, pop_size: int = 40, n_gen: int = 50, seed: int = 7, discrete_grids=None):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    d = len(bounds)
    lo, hi = bounds[:, 0], bounds[:, 1]
    pop = repair_x(lo + qmc.LatinHypercube(d=d, seed=seed).random(pop_size) * (hi - lo), bounds, discrete_grids)
    n_evals, best_feas, best_feas_val, best_viol_res, best_viol_val = 0, None, float("inf"), None, float("inf")
    hist_xy: list[tuple[int, float]] = []
    res = eval_fn(pop)
    n_evals += pop_size
    fit = _score_feas(res)

    for _ in range(n_gen):
        idx_mv = int(np.argmin(res["viol"]))
        if float(res["viol"][idx_mv]) < best_viol_val:
            best_viol_val = float(res["viol"][idx_mv])
            best_viol_res = {"x": pop[idx_mv].copy(), **{k: float(v[idx_mv]) for k, v in res.items()}}
        feas = res["viol"] <= 0.0
        if feas.any():
            idx_f = int(np.argmin(np.where(feas, res["obj"], np.inf)))
            if float(res["obj"][idx_f]) < best_feas_val:
                best_feas_val = float(res["obj"][idx_f])
                best_feas = {"x": pop[idx_f].copy(), **{k: float(v[idx_f]) for k, v in res.items()}}
            hist_xy.append((n_evals, best_feas_val))
        elite = np.argsort(fit)[:2]
        nxt = [pop[elite[0]].copy(), pop[elite[1]].copy()]
        while len(nxt) < pop_size:
            i1, i2 = rng.integers(0, pop_size, size=2)
            p1 = pop[i1 if fit[i1] < fit[i2] else i2]
            j1, j2 = rng.integers(0, pop_size, size=2)
            p2 = pop[j1 if fit[j1] < fit[j2] else j2]
            a_c = rng.uniform(-0.15, 1.15, size=d)
            for ch in (p1 + a_c * (p2 - p1), p2 + a_c * (p1 - p2)):
                m = rng.random(d) < (1.5 / d)
                ch[m] += rng.normal(0.0, 0.08, size=m.sum()) * (hi[m] - lo[m])
                nxt.append(ch)
                if len(nxt) >= pop_size:
                    break
        pop = repair_x(np.array(nxt[:pop_size], dtype=float), bounds, discrete_grids)
        res = eval_fn(pop)
        n_evals += pop_size
        fit = _score_feas(res)
    return {"best": best_feas or best_viol_res, "n_evals": n_evals, "wall_s": time.perf_counter() - t0, "hist_xy": hist_xy}


def optimize_de(eval_fn, bounds: np.ndarray, pop_size: int = 40, n_gen: int = 50, F: float = 0.7, CR: float = 0.85, seed: int = 19, discrete_grids=None):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    d = len(bounds)
    lo, hi = bounds[:, 0], bounds[:, 1]
    pop = repair_x(lo + qmc.LatinHypercube(d=d, seed=seed).random(pop_size) * (hi - lo), bounds, discrete_grids)
    res = eval_fn(pop)
    n_evals = pop_size
    fit = _score_feas(res)
    best_feas, best_feas_val, best_viol_res, best_viol_val = None, float("inf"), None, float("inf")
    hist_xy: list[tuple[int, float]] = []

    for _ in range(n_gen):
        trials = np.empty_like(pop)
        for i in range(pop_size):
            idxs = rng.choice([j for j in range(pop_size) if j != i], size=3, replace=False)
            mut = pop[idxs[0]] + F * (pop[idxs[1]] - pop[idxs[2]])
            cross = rng.random(d) < CR
            cross[rng.integers(0, d)] = True
            trials[i] = np.where(cross, mut, pop[i])
        trials = repair_x(trials, bounds, discrete_grids)
        res_t = eval_fn(trials)
        n_evals += pop_size
        fit_t = _score_feas(res_t)
        imp = fit_t < fit
        pop[imp] = trials[imp]
        fit[imp] = fit_t[imp]
        for k in res:
            res[k][imp] = res_t[k][imp]
        idx_mv = int(np.argmin(res["viol"]))
        if float(res["viol"][idx_mv]) < best_viol_val:
            best_viol_val = float(res["viol"][idx_mv])
            best_viol_res = {"x": pop[idx_mv].copy(), **{k: float(v[idx_mv]) for k, v in res.items()}}
        feas = res["viol"] <= 0.0
        if feas.any():
            idx_f = int(np.argmin(np.where(feas, res["obj"], np.inf)))
            if float(res["obj"][idx_f]) < best_feas_val:
                best_feas_val = float(res["obj"][idx_f])
                best_feas = {"x": pop[idx_f].copy(), **{k: float(v[idx_f]) for k, v in res.items()}}
            hist_xy.append((n_evals, best_feas_val))
    return {"best": best_feas or best_viol_res, "n_evals": n_evals, "wall_s": time.perf_counter() - t0, "hist_xy": hist_xy}


def optimize_pso(eval_fn, bounds: np.ndarray, pop_size: int = 40, n_gen: int = 50, seed: int = 31, discrete_grids=None):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    d = len(bounds)
    lo, hi = bounds[:, 0], bounds[:, 1]
    pos = repair_x(lo + qmc.LatinHypercube(d=d, seed=seed).random(pop_size) * (hi - lo), bounds, discrete_grids)
    vel = rng.uniform(-0.1, 0.1, size=(pop_size, d)) * (hi - lo)
    res = eval_fn(pos)
    n_evals = pop_size
    fit = _score_feas(res)
    pbest_pos, pbest_fit = pos.copy(), fit.copy()
    gbest_pos = pbest_pos[int(np.argmin(pbest_fit))].copy()
    best_feas, best_feas_val, best_viol_res, best_viol_val = None, float("inf"), None, float("inf")
    hist_xy: list[tuple[int, float]] = []

    for g in range(n_gen):
        w = 0.9 - 0.5 * (g / max(n_gen - 1, 1))
        r1, r2 = rng.random((pop_size, d)), rng.random((pop_size, d))
        vel = w * vel + 1.5 * r1 * (pbest_pos - pos) + 1.5 * r2 * (gbest_pos - pos)
        pos = repair_x(pos + vel, bounds, discrete_grids)
        res = eval_fn(pos)
        n_evals += pop_size
        fit = _score_feas(res)
        imp = fit < pbest_fit
        pbest_pos[imp] = pos[imp]
        pbest_fit[imp] = fit[imp]
        gbest_pos = pbest_pos[int(np.argmin(pbest_fit))].copy()
        idx_mv = int(np.argmin(res["viol"]))
        if float(res["viol"][idx_mv]) < best_viol_val:
            best_viol_val = float(res["viol"][idx_mv])
            best_viol_res = {"x": pos[idx_mv].copy(), **{k: float(v[idx_mv]) for k, v in res.items()}}
        feas = res["viol"] <= 0.0
        if feas.any():
            idx_f = int(np.argmin(np.where(feas, res["obj"], np.inf)))
            if float(res["obj"][idx_f]) < best_feas_val:
                best_feas_val = float(res["obj"][idx_f])
                best_feas = {"x": pos[idx_f].copy(), **{k: float(v[idx_f]) for k, v in res.items()}}
            hist_xy.append((n_evals, best_feas_val))
    return {"best": best_feas or best_viol_res, "n_evals": n_evals, "wall_s": time.perf_counter() - t0, "hist_xy": hist_xy}


def verify_design_with_fem_p2(
    ctx: CYMCAP9DContext,
    x_vec: np.ndarray,
    I_A: float,
    caliber_mm2: int,
    rho_soil: float,
    out_dir: Path,
    backend: str = "auto",
    level: int = 2,
) -> dict[str, Any]:
    doc = build_cymcap_doc_from_params(
        ctx.base_doc, x_vec[0], x_vec[1], x_vec[2], x_vec[3], x_vec[4], x_vec[5],
        rho_soil=rho_soil, I_A=I_A, caliber_mm2=caliber_mm2, case_id="opt_fem_verify",
    )
    prob = ThermalProblem2D.from_json(doc)
    art_f = FEniCSxAdapter(mode=backend).solve(prob, out_dir=out_dir, level=level, reuse_if_valid=False)
    ev_xy, ev_lbl, _ = prob.evaluation()
    cond_ids = prob.conductors()
    T_f = np.asarray(art_f.predict(ev_xy)["T"], dtype=float)
    T_max_base = float(np.max(T_f[np.isin(ev_lbl, cond_ids)]))
    T_mean_base = float(np.mean(T_f[ev_lbl == cond_ids[1]])) if len(cond_ids) > 1 else T_max_base
    cal = CABLE_CATALOG[int(caliber_mm2)]
    w_i = max((float(I_A) ** 2) * cal["R20_ohm_m"], 1e-6)
    r_th_2d = max((T_mean_base - 20.0) / w_i - cal["T_int_K_m_W"], 0.05)
    r_th_tot = cal["T_int_K_m_W"] + LF_CYCLIC_FACTOR * r_th_2d
    alpha = 0.00393
    T_fem_cyc = (20.0 + w_i * (1.0 - 20.0 * alpha) * r_th_tot) / (1.0 - w_i * alpha * r_th_tot)
    return {
        "T_max_FEM": float(T_fem_cyc),
        "T_max_cont": T_max_base,
        "elapsed_s": float(art_f.result.get("elapsed_s", 0.0)),
        "artifact": art_f,
    }
