"""Campaña corta A/B paralela para validar las mejoras P0-P3 sobre casos KIM, Symmetric y controles."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (SRC, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pinn_thermal.models  # noqa: F401
from pinn_thermal.core.artifact import SolutionArtifact
from pinn_thermal.core.evaluation import CRITERIA_STRICT_THESIS
from pinn_thermal.core.manifest import atomic_replace, write_json_atomic
from pinn_thermal.core.problem import CaseCatalog
from pinn_thermal.core.trainer import PINNTrainer, TrainConfig

CAMP_WS = ROOT / "notebooks_campaign" / "campaign_workspace"
FEM_CACHE = CAMP_WS / "fem_references"
AB_DIR = CAMP_WS / "ab_divergent_fixes"


def load_reference(catalog: CaseCatalog, case_id: str, allow_write_cache: bool = False) -> tuple[Any, np.ndarray, str]:
    problem = catalog.load(case_id)
    xy, _, _ = problem.evaluation()
    exact = problem.reference(xy)
    if exact is not None and np.isfinite(exact).all():
        return problem, np.asarray(exact, dtype=float), "analytic_reference"

    fem_dir = FEM_CACHE / case_id
    mi_path = fem_dir / "mesh_independence.json"
    fem_json = fem_dir / "fem_l1.json"
    ret_lvl = 1
    if mi_path.is_file():
        mi = json.loads(mi_path.read_text(encoding="utf-8-sig"))
        ret_lvl = int(mi.get("retained_level", 1))
        ret_file = mi.get("retained_file")
        if ret_file and (fem_dir / str(ret_file)).is_file():
            fem_json = fem_dir / str(ret_file)

    eval_cache = fem_dir / "eval_ref_T.npz"
    if eval_cache.is_file():
        try:
            with np.load(eval_cache) as data:
                cached_sha = str(data["physics_sha256"]) if "physics_sha256" in data else ""
                cached_lvl = int(data["retained_level"]) if "retained_level" in data else -1
                cached_t = np.asarray(data["T"], dtype=float)
            if (
                cached_sha == problem.physics_sha256
                and cached_lvl == ret_lvl
                and cached_t.shape == (len(xy),)
                and np.isfinite(cached_t).all()
            ):
                return problem, cached_t, f"FEM_WSL_L{ret_lvl}_cache:{case_id}"
        except Exception:
            pass

    fem_art = SolutionArtifact.load(fem_json)
    ref_t = np.asarray(fem_art.predict(xy)["T"], dtype=float)
    if allow_write_cache:
        tmp_cache = fem_dir / "eval_ref_T.tmp.npz"
        with tmp_cache.open("wb") as stream:
            np.savez_compressed(
                stream,
                T=ref_t,
                retained_level=np.array(ret_lvl, dtype=np.int64),
                physics_sha256=np.array(problem.physics_sha256),
            )
        atomic_replace(tmp_cache, eval_cache)
    return problem, ref_t, f"FEM_WSL_L{ret_lvl}:{case_id}"


def _run_task(spec: dict[str, Any]) -> dict[str, Any]:
    import torch

    torch.set_num_threads(2)
    catalog = CaseCatalog(ROOT / "cases")
    run_id = spec["run_id"]
    case_id = spec["case_id"]
    arch = spec["arch"]
    group = spec["group"]
    cfg = TrainConfig(**spec["cfg"])
    problem, ref_t, ref_label = load_reference(catalog, case_id, allow_write_cache=False)
    out_dir = AB_DIR / run_id
    trainer = PINNTrainer(cfg, criteria=CRITERIA_STRICT_THESIS)
    t0 = time.perf_counter()
    art = trainer.train(
        problem,
        architecture=arch,
        output_dir=out_dir,
        reference=ref_t,
        reference_label=ref_label,
        overwrite=True,
    )
    elapsed = time.perf_counter() - t0
    ev = art.result.get("evaluation") or {}
    return {
        "run_id": run_id,
        "group": group,
        "case": case_id,
        "architecture": arch,
        "dtype": cfg.dtype,
        "initializer": cfg.initializer,
        "fbpinn_trench_zoom": cfg.fbpinn_trench_zoom,
        "adam_steps": cfg.adam_steps,
        "lbfgs_steps": cfg.lbfgs_steps,
        "status": art.result.get("status"),
        "diverged": art.result.get("status") == "diverged",
        "elapsed_s": round(float(art.result.get("elapsed_s", elapsed)), 2),
        "nrmse_pct": ev.get("nrmse_pct"),
        "error_Tmax_abs_K": ev.get("error_Tmax_abs_K"),
        "max_error_K": ev.get("max_error_K"),
        "Tmax_pred_C": ev.get("Tmax_pred_C"),
        "Tmax_ref_C": ev.get("Tmax_ref_C"),
        "balance_pct": ev.get("balance_pct"),
        "interface_T_jump_max_K": ev.get("interface_T_jump_max_K"),
        "interface_flux_jump_rms_pct": ev.get("interface_flux_jump_rms_pct"),
        "dirichlet_max_K": ev.get("dirichlet_max_K"),
        "robin_rms_pct": ev.get("robin_rms_pct"),
        "neumann_rms_pct": ev.get("neumann_rms_pct"),
        "exact_boundary": bool(getattr(art.model, "exact_boundary", False)),
        "exact_constraints": bool(getattr(art.model, "exact_constraints", False)),
        "best_loss": art.result.get("best_loss"),
        "reference_label": ref_label,
    }


def _points_for_case(case_id: str) -> dict[str, int]:
    if case_id.startswith("kim_"):
        return {"n_interior": 256, "n_layer": 24, "n_face": 16, "n_boundary": 64}
    return {"n_interior": 512, "n_layer": 64, "n_face": 32, "n_boundary": 128}


def _budget_for_case(case_id: str) -> tuple[int, int]:
    if case_id.startswith("kim_"):
        return 400, 25
    return 600, 50


def main() -> None:
    AB_DIR.mkdir(parents=True, exist_ok=True)
    catalog = CaseCatalog(ROOT / "cases")
    summary_path = AB_DIR / "ab_summary.json"

    critical_cases = (
        "kim_2024_thermal_original",
        "kim_v5_summer",
        "kim_sand",
        "symmetric_full",
        "symmetric_half",
    )
    control_cases = ("cable_disk", "mms_robin", "coaxial_robin", "xlpe_discrete_layers")

    # Precalentar eval_ref_T.npz en el proceso principal para evitar carreras entre workers
    for cid in (*critical_cases, *control_cases):
        load_reference(catalog, cid, allow_write_cache=True)

    tasks: list[dict[str, Any]] = []
    common_cfg = dict(
        lbfgs_iterations=10,
        lr=2e-3,
        width=32,
        depth=3,
        weights={"pde": 1.0, "energy": 100.0},
        exact_energy=True,
        sampling="mixed",
        init_seed=11,
        sampling_seed=101,
        compile_model=False,
        intra_case_workers=2,
        log_every=200,
        lbfgs_log_every=10,
    )

    for cid in critical_cases:
        adam_s, lbfgs_s = _budget_for_case(cid)
        pts = _points_for_case(cid)
        for arch in ("CUSP_EXACT", "M0R"):
            tasks.append(
                {
                    "run_id": f"{cid}__{arch}",
                    "case_id": cid,
                    "arch": arch,
                    "group": "critical",
                    "cfg": {**common_cfg, "adam_steps": adam_s, "lbfgs_steps": lbfgs_s, "points": pts, "dtype": "float32"},
                }
            )

    for cid in ("kim_2024_thermal_original", "kim_v5_summer", "symmetric_half"):
        adam_s, lbfgs_s = _budget_for_case(cid)
        tasks.append(
            {
                "run_id": f"{cid}__FBPINN_zoom",
                "case_id": cid,
                "arch": "FBPINN",
                "group": "critical_zoom",
                "cfg": {
                    **common_cfg,
                    "adam_steps": adam_s,
                    "lbfgs_steps": lbfgs_s,
                    "points": _points_for_case(cid),
                    "dtype": "float32",
                    "fbpinn_trench_zoom": True,
                },
            }
        )

    for cid in ("kim_2024_thermal_original", "kim_v5_summer"):
        tasks.append(
            {
                "run_id": f"{cid}__CUSP_EXACT_rbf_f64",
                "case_id": cid,
                "arch": "CUSP_EXACT",
                "group": "critical_p21",
                "cfg": {
                    **common_cfg,
                    "adam_steps": 200,
                    "lbfgs_steps": 20,
                    "points": _points_for_case(cid),
                    "dtype": "float64",
                    "initializer": "rbf_pretrain",
                    "initializer_settings": {"n_per_region": 80, "steps": 120},
                },
            }
        )

    for cid in control_cases:
        adam_s, lbfgs_s = _budget_for_case(cid)
        tasks.append(
            {
                "run_id": f"{cid}__CUSP_EXACT_ctrl",
                "case_id": cid,
                "arch": "CUSP_EXACT",
                "group": "control",
                "cfg": {
                    **common_cfg,
                    "adam_steps": adam_s,
                    "lbfgs_steps": lbfgs_s,
                    "points": _points_for_case(cid),
                    "dtype": "float32",
                },
            }
        )

    results: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    print(f"Lanzando {len(tasks)} corridas A/B en paralelo (max_workers=4)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        future_map = {pool.submit(_run_task, spec): spec for spec in tasks}
        for fut in as_completed(future_map):
            rec = fut.result()
            results.append(rec)
            write_json_atomic(summary_path, {"runs": sorted(results, key=lambda r: r["run_id"])})
            nrmse = rec["nrmse_pct"] if rec["nrmse_pct"] is not None else float("nan")
            dtmax = rec["error_Tmax_abs_K"] if rec["error_Tmax_abs_K"] is not None else float("nan")
            tpred = rec["Tmax_pred_C"] if rec["Tmax_pred_C"] is not None else float("nan")
            tref = rec["Tmax_ref_C"] if rec["Tmax_ref_C"] is not None else float("nan")
            bal = rec["balance_pct"] if rec["balance_pct"] is not None else float("nan")
            print(
                f"[{len(results):2d}/{len(tasks)}] [{rec['group']:13s}] {rec['case']:26s} | {rec['architecture']:10s} | "
                f"st={str(rec['status']):9s} | NRMSE={nrmse:6.3f}% | dTmax={dtmax:6.3f}K | "
                f"Tmax={tpred:6.2f}/{tref:6.2f}C | bal={bal:6.3f}% | t={rec['elapsed_s']:.1f}s",
                flush=True,
            )

    print(f"A/B finalizado en {time.perf_counter() - t_start:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
