"""Motor unificado de clasificación STRICT y ranking multicriterio para la campaña PINN_V4."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


DEFAULT_STRICT_CRITERIA: dict[str, float] = {
    "error_Tmax_abs_K": 0.05,
    "nrmse_pct": 0.25,
    "balance_pct": 0.5,
}


@dataclass(frozen=True)
class RankingConfig:
    """Pesos y umbrales unificados para el ranking multicriterio (Etapas 1, 2, 4 y 5)."""

    weight_phys_case: float = 3.0
    weight_mms_case: float = 1.0
    worst_phys_weight: float = 0.35

    w_dtmax: float = 2.5
    w_nrmse: float = 2.5
    w_balance: float = 1.0

    dtmax_excess_start_K: float = 1.0
    dtmax_excess_scale_K: float = 2.0
    w_dtmax_excess: float = 3.0

    nrmse_excess_start_pct: float = 2.0
    nrmse_excess_scale_pct: float = 2.0
    w_nrmse_excess: float = 3.0

    w_time: float = 3.0

    hard_nonconv_penalty: float = 120.0
    loss_nonconv_start: float = 1.0
    w_nonconv_loss: float = 3.0
    balance_nonconv_start_pct: float = 25.0
    w_nonconv_balance: float = 4.0
    dtmax_collapse_K: float = 15.0
    balance_collapse_pct: float = 40.0
    collapse_penalty: float = 15.0
    alert_loss_threshold: float = 5.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_RANKING_CONFIG = RankingConfig()

_PHYSICAL_FAMILIES = frozenset({"cable", "coaxial", "aras", "kim", "xlpe"})
_NON_PHYSICAL_PREFIXES = ("mms_",)
_NON_PHYSICAL_IDS = frozenset({"annulus", "two_layer_slab"})


def is_finite_number(val: Any) -> bool:
    """Devuelve True si ``val`` es convertible a float finito."""
    try:
        return val is not None and math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def is_physical_case(
    case_id: str,
    catalog_entries: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Clasifica si un caso es físico (peso 3x) o analítico/manufacturado (peso 1x)."""
    cid = str(case_id)
    if cid == "cable_disk":
        return True
    if cid in _NON_PHYSICAL_IDS or cid.startswith(_NON_PHYSICAL_PREFIXES):
        return False
    if catalog_entries is not None and cid in catalog_entries:
        entry = catalog_entries[cid]
        if entry.get("category") == "thesis_curated":
            return True
        family = str(entry.get("family", "")).lower()
        if family in _PHYSICAL_FAMILIES:
            return True
        return False
    return True


def case_family_label(case_id: str) -> str:
    """Agrupa los 29 casos en familias interpretables para tablas y mapas de calor."""
    cid = str(case_id)
    if cid.startswith("aras_"):
        return "aras"
    if cid.startswith("kim_"):
        return "kim"
    if cid.startswith("xlpe_"):
        return "xlpe"
    if cid.startswith("coaxial_"):
        return "coaxial"
    if cid.startswith("symmetric_"):
        return "symmetric"
    if cid == "cable_disk":
        return "cable_disk"
    if cid == "tabla_heterogenea_demo":
        return "heterog"
    if cid.startswith("mms_"):
        return "mms"
    return "otros_analiticos"


def extract_record_metrics(rec: dict[str, Any] | None) -> dict[str, Any]:
    """Extrae estado, métricas finales y tiempo de un registro (Etapas 1, 2, 3, 4A, 4B)."""
    if not isinstance(rec, dict):
        return {
            "status": "missing",
            "error_Tmax_abs_K": None,
            "nrmse_pct": None,
            "balance_pct": None,
            "elapsed_s": None,
            "best_loss": None,
        }

    status = rec.get("status")
    dtmax = rec.get("error_Tmax_abs_K")
    nrmse = rec.get("nrmse_pct")
    balance = rec.get("balance_pct")
    elapsed_s = rec.get("elapsed_s")
    best_loss = rec.get("best_loss")

    stages = rec.get("stages") or []
    if stages and any(v is None for v in (dtmax, nrmse, balance)):
        for st in reversed(stages):
            metrics = st.get("metrics") or {}
            if all(metrics.get(k) is not None for k in ("error_Tmax_abs_K", "nrmse_pct", "balance_pct")):
                if dtmax is None:
                    dtmax = metrics.get("error_Tmax_abs_K")
                if nrmse is None:
                    nrmse = metrics.get("nrmse_pct")
                if balance is None:
                    balance = metrics.get("balance_pct")
                if elapsed_s is None:
                    elapsed_s = metrics.get("elapsed_s")
                if best_loss is None and "best_loss" in metrics:
                    best_loss = metrics.get("best_loss")
                break

    if elapsed_s is None and stages:
        stage_times = [
            float((st.get("metrics") or {}).get("elapsed_s"))
            for st in stages
            if is_finite_number((st.get("metrics") or {}).get("elapsed_s"))
        ]
        if stage_times:
            elapsed_s = float(sum(stage_times))

    return {
        "status": status if status is not None else "completed",
        "error_Tmax_abs_K": dtmax,
        "nrmse_pct": nrmse,
        "balance_pct": balance,
        "elapsed_s": elapsed_s,
        "best_loss": best_loss,
    }


def classify_run_strict(
    rec: dict[str, Any] | None,
    strict_criteria: dict[str, float] | None = None,
) -> str:
    """Clasifica una corrida según las compuertas oficiales STRICT."""
    criteria = strict_criteria or DEFAULT_STRICT_CRITERIA
    if not isinstance(rec, dict):
        return "missing"
    st = rec.get("status")
    if st in ("diverged", "failed"):
        return str(st)
    if st is not None and st != "completed":
        return str(st)

    m = extract_record_metrics(rec)
    dtmax, nrmse, bal = m["error_Tmax_abs_K"], m["nrmse_pct"], m["balance_pct"]
    if not all(is_finite_number(v) for v in (dtmax, nrmse, bal)):
        return "missing"

    ok = (
        abs(float(dtmax)) < float(criteria["error_Tmax_abs_K"])
        and max(0.0, float(nrmse)) < float(criteria["nrmse_pct"])
        and max(0.0, float(bal)) < float(criteria["balance_pct"])
    )
    return "qualified" if ok else "requires_more_steps"


def compute_case_time_refs(
    records: list[tuple[str, dict[str, Any] | None]],
    cases: list[str] | tuple[str, ...],
) -> dict[str, float]:
    """Calcula la mediana de tiempo válido por caso entre corridas completadas."""
    by_case: dict[str, list[float]] = {c: [] for c in cases}
    for case_id, rec in records:
        if case_id not in by_case or not isinstance(rec, dict):
            continue
        m = extract_record_metrics(rec)
        if m["status"] == "completed" and is_finite_number(m["elapsed_s"]):
            t_val = float(m["elapsed_s"])
            if t_val > 0.0:
                by_case[case_id].append(t_val)
    return {
        c: (float(np.median(vals)) if vals else 1.0)
        for c, vals in by_case.items()
    }


def score_run_record(
    rec: dict[str, Any] | None,
    t_ref: float,
    strict_criteria: dict[str, float] | None = None,
    config: RankingConfig | None = None,
) -> dict[str, Any]:
    """Calcula el puntaje de penalización por corrida/caso (menor es mejor)."""
    cfg = config or DEFAULT_RANKING_CONFIG
    criteria = strict_criteria or DEFAULT_STRICT_CRITERIA
    m = extract_record_metrics(rec)
    status = m["status"]

    elapsed_s = float(m["elapsed_s"]) if is_finite_number(m["elapsed_s"]) else float("nan")
    c_time = (
        cfg.w_time * math.log1p(max(0.0, elapsed_s) / max(float(t_ref), 1e-9))
        if math.isfinite(elapsed_s) and elapsed_s > 0.0
        else 0.0
    )

    if rec is None or status != "completed":
        return {
            "total": float(cfg.hard_nonconv_penalty + c_time),
            "base_acc": 0.0,
            "excess_dtmax": 0.0,
            "excess_nrmse": 0.0,
            "excess": 0.0,
            "time": float(c_time),
            "nonconv": float(cfg.hard_nonconv_penalty),
            "hard_nonconv": True,
            "soft_nonconv": False,
            "completed": False,
            "diverged": status == "diverged",
            "missing": rec is None or status == "missing",
            "strict_qualified": False,
            "dtmax": float("nan"),
            "nrmse": float("nan"),
            "balance": float("nan"),
            "best_loss": float("nan"),
            "elapsed_s": elapsed_s,
        }

    raw_dtmax = m["error_Tmax_abs_K"]
    raw_nrmse = m["nrmse_pct"]
    raw_bal = m["balance_pct"]
    raw_loss = m["best_loss"]
    loss_valid = (raw_loss is None) or is_finite_number(raw_loss)

    if not all(is_finite_number(v) for v in (raw_dtmax, raw_nrmse, raw_bal)) or not loss_valid:
        return {
            "total": float(cfg.hard_nonconv_penalty + c_time),
            "base_acc": 0.0,
            "excess_dtmax": 0.0,
            "excess_nrmse": 0.0,
            "excess": 0.0,
            "time": float(c_time),
            "nonconv": float(cfg.hard_nonconv_penalty),
            "hard_nonconv": True,
            "soft_nonconv": False,
            "completed": False,
            "diverged": False,
            "missing": True,
            "strict_qualified": False,
            "dtmax": float("nan"),
            "nrmse": float("nan"),
            "balance": float("nan"),
            "best_loss": float("nan"),
            "elapsed_s": elapsed_s,
        }

    dtmax = abs(float(raw_dtmax))
    nrmse = max(0.0, float(raw_nrmse))
    bal = max(0.0, float(raw_bal))
    best_loss = max(0.0, float(raw_loss)) if raw_loss is not None else float("nan")

    c_dtmax_base = cfg.w_dtmax * math.log1p(dtmax / float(criteria["error_Tmax_abs_K"]))
    c_nrmse_base = cfg.w_nrmse * math.log1p(nrmse / float(criteria["nrmse_pct"]))
    c_bal_base = cfg.w_balance * math.log1p(bal / float(criteria["balance_pct"]))
    c_base = c_dtmax_base + c_nrmse_base + c_bal_base

    c_exc_dtmax = cfg.w_dtmax_excess * (
        max(0.0, dtmax - cfg.dtmax_excess_start_K) / max(cfg.dtmax_excess_scale_K, 1e-9)
    ) ** 0.85
    c_exc_nrmse = cfg.w_nrmse_excess * (
        max(0.0, nrmse - cfg.nrmse_excess_start_pct) / max(cfg.nrmse_excess_scale_pct, 1e-9)
    ) ** 0.85

    c_nc_loss = (
        cfg.w_nonconv_loss * math.log1p(max(0.0, best_loss - cfg.loss_nonconv_start))
        if math.isfinite(best_loss)
        else 0.0
    )
    c_nc_bal = cfg.w_nonconv_balance * math.log1p(
        max(0.0, bal - cfg.balance_nonconv_start_pct) / max(cfg.balance_nonconv_start_pct, 1e-9)
    )
    is_collapse = (dtmax >= cfg.dtmax_collapse_K) and (bal >= cfg.balance_collapse_pct)
    c_nonconv = c_nc_loss + c_nc_bal + (cfg.collapse_penalty if is_collapse else 0.0)
    soft_nonconv = (
        is_collapse
        or (math.isfinite(best_loss) and best_loss > cfg.alert_loss_threshold)
        or (bal >= cfg.balance_collapse_pct)
    )

    strict_ok = (
        dtmax < float(criteria["error_Tmax_abs_K"])
        and nrmse < float(criteria["nrmse_pct"])
        and bal < float(criteria["balance_pct"])
    )
    total = c_base + c_exc_dtmax + c_exc_nrmse + c_time + c_nonconv
    return {
        "total": float(total),
        "base_acc": float(c_base),
        "excess_dtmax": float(c_exc_dtmax),
        "excess_nrmse": float(c_exc_nrmse),
        "excess": float(c_exc_dtmax + c_exc_nrmse),
        "time": float(c_time),
        "nonconv": float(c_nonconv),
        "hard_nonconv": False,
        "soft_nonconv": bool(soft_nonconv),
        "completed": True,
        "diverged": False,
        "missing": False,
        "strict_qualified": bool(strict_ok),
        "dtmax": dtmax,
        "nrmse": nrmse,
        "balance": bal,
        "best_loss": best_loss,
        "elapsed_s": elapsed_s,
    }


def _aggregate_case_scores(seed_scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Consolida 1 o varias semillas de un par (arquitectura, caso)."""
    n_runs = len(seed_scores)
    comp_scores = [s for s in seed_scores if s["completed"]]
    n_comp = len(comp_scores)
    return {
        "total": float(np.mean([s["total"] for s in seed_scores])),
        "base_acc": float(np.mean([s["base_acc"] for s in seed_scores])),
        "excess": float(np.mean([s["excess"] for s in seed_scores])),
        "time": float(np.mean([s["time"] for s in seed_scores])),
        "nonconv": float(np.mean([s["nonconv"] for s in seed_scores])),
        "hard_nonconv_cnt": sum(1 for s in seed_scores if s["hard_nonconv"]),
        "soft_nonconv_cnt": sum(1 for s in seed_scores if s["soft_nonconv"]),
        "diverged_cnt": sum(1 for s in seed_scores if s["diverged"]),
        "missing_cnt": sum(1 for s in seed_scores if s["missing"]),
        "completed_cnt": n_comp,
        "total_runs": n_runs,
        "strict_cnt": sum(1 for s in seed_scores if s["strict_qualified"]),
        "completed": n_comp > 0,
        "all_completed": n_comp == n_runs,
        "dtmax": float(np.mean([s["dtmax"] for s in comp_scores])) if comp_scores else float("nan"),
        "dtmax_max": float(np.max([s["dtmax"] for s in comp_scores])) if comp_scores else float("nan"),
        "nrmse": float(np.mean([s["nrmse"] for s in comp_scores])) if comp_scores else float("nan"),
        "nrmse_max": float(np.max([s["nrmse"] for s in comp_scores])) if comp_scores else float("nan"),
        "balance": float(np.mean([s["balance"] for s in comp_scores])) if comp_scores else float("nan"),
        "balance_max": float(np.max([s["balance"] for s in comp_scores])) if comp_scores else float("nan"),
        "best_loss": (
            float(np.mean([s["best_loss"] for s in comp_scores if math.isfinite(s["best_loss"])]))
            if any(math.isfinite(s["best_loss"]) for s in comp_scores)
            else float("nan")
        ),
        "elapsed_s": (
            float(np.sum([s["elapsed_s"] for s in seed_scores if math.isfinite(s["elapsed_s"])]))
            if any(math.isfinite(s["elapsed_s"]) for s in seed_scores)
            else float("nan")
        ),
        "elapsed_mean_s": (
            float(np.mean([s["elapsed_s"] for s in comp_scores if math.isfinite(s["elapsed_s"])]))
            if any(math.isfinite(s["elapsed_s"]) for s in comp_scores)
            else float("nan")
        ),
    }


def aggregate_stage_ranking(
    records_by_arch_case: dict[tuple[str, str], list[dict[str, Any] | None]],
    architectures: list[str] | tuple[str, ...],
    cases: list[str] | tuple[str, ...],
    t_ref_case: dict[str, float],
    catalog_entries: dict[str, dict[str, Any]] | None = None,
    strict_criteria: dict[str, float] | None = None,
    config: RankingConfig | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Genera el ranking unificado por arquitectura y el desglose por caso."""
    cfg = config or DEFAULT_RANKING_CONFIG
    criteria = strict_criteria or DEFAULT_STRICT_CRITERIA

    phys_cases = [c for c in cases if is_physical_case(c, catalog_entries)]
    mms_cases = [c for c in cases if c not in phys_cases]
    case_weights = {
        c: (cfg.weight_phys_case if c in phys_cases else cfg.weight_mms_case)
        for c in cases
    }
    total_case_weight = sum(case_weights.values()) or 1.0

    ranking_rows: list[dict[str, Any]] = []
    case_detail_rows: list[dict[str, Any]] = []

    for arch in architectures:
        per_case: dict[str, dict[str, Any]] = {}
        all_seed_scores: list[dict[str, Any]] = []

        for case_id in cases:
            recs = records_by_arch_case.get((arch, case_id)) or [None]
            seed_scores = [
                score_run_record(r, t_ref_case.get(case_id, 1.0), criteria, cfg)
                for r in recs
            ]
            all_seed_scores.extend(seed_scores)
            agg_c = _aggregate_case_scores(seed_scores)
            per_case[case_id] = agg_c

            case_detail_rows.append({
                "Arquitectura": arch,
                "Caso": case_id,
                "Familia": case_family_label(case_id),
                "Tipo": "Físico" if case_id in phys_cases else "Analítico/MMS",
                "Completadas": f"{agg_c['completed_cnt']}/{agg_c['total_runs']}",
                "Strict": f"{agg_c['strict_cnt']}/{agg_c['total_runs']}",
                "Divergidas": agg_c["diverged_cnt"],
                "Faltantes": agg_c["missing_cnt"],
                "ΔTmax [K]": round(agg_c["dtmax"], 4) if math.isfinite(agg_c["dtmax"]) else float("nan"),
                "NRMSE [%]": round(agg_c["nrmse"], 3) if math.isfinite(agg_c["nrmse"]) else float("nan"),
                "Balance [%]": round(agg_c["balance"], 2) if math.isfinite(agg_c["balance"]) else float("nan"),
                "Tiempo [s]": round(agg_c["elapsed_mean_s"], 1) if math.isfinite(agg_c["elapsed_mean_s"]) else float("nan"),
                "Score_caso": round(agg_c["total"], 3),
                "Alerta_no_conv": bool(agg_c["hard_nonconv_cnt"] > 0 or agg_c["soft_nonconv_cnt"] > 0),
            })

        w_base = sum(case_weights[c] * per_case[c]["base_acc"] for c in cases) / total_case_weight
        w_excess = sum(case_weights[c] * per_case[c]["excess"] for c in cases) / total_case_weight
        w_time = sum(case_weights[c] * per_case[c]["time"] for c in cases) / total_case_weight
        w_nonconv = sum(case_weights[c] * per_case[c]["nonconv"] for c in cases) / total_case_weight
        score_weighted = w_base + w_excess + w_time + w_nonconv

        phys_scores = [per_case[c]["total"] for c in phys_cases]
        score_phys = float(np.mean(phys_scores)) if phys_scores else float("nan")
        score_worst_phys = float(np.max(phys_scores)) if phys_scores else 0.0
        comp_worst_phys = float(cfg.worst_phys_weight * score_worst_phys) if phys_scores else 0.0
        score_mms = (
            float(np.mean([per_case[c]["total"] for c in mms_cases]))
            if mms_cases
            else float("nan")
        )
        score_total = float(score_weighted + comp_worst_phys)

        # Puntaje informativo restringido a casos completados (evita ocultar huecos en Score_total)
        eval_cases = [c for c in cases if per_case[c]["completed"]]
        if eval_cases:
            ev_w = sum(case_weights[c] for c in eval_cases)
            ev_weighted = sum(case_weights[c] * per_case[c]["total"] for c in eval_cases) / ev_w
            ev_phys = [per_case[c]["total"] for c in phys_cases if per_case[c]["completed"]]
            ev_worst = float(np.max(ev_phys)) if ev_phys else 0.0
            score_completed_only = float(ev_weighted + cfg.worst_phys_weight * ev_worst)
        else:
            score_completed_only = float("nan")

        phys_dtmax_max = [per_case[c]["dtmax_max"] for c in phys_cases if math.isfinite(per_case[c]["dtmax_max"])]
        phys_dtmax_mean = [per_case[c]["dtmax"] for c in phys_cases if math.isfinite(per_case[c]["dtmax"])]
        phys_nrmse_max = [per_case[c]["nrmse_max"] for c in phys_cases if math.isfinite(per_case[c]["nrmse_max"])]
        phys_nrmse_mean = [per_case[c]["nrmse"] for c in phys_cases if math.isfinite(per_case[c]["nrmse"])]
        phys_bal_max = [per_case[c]["balance_max"] for c in phys_cases if math.isfinite(per_case[c]["balance_max"])]
        phys_times = [per_case[c]["elapsed_s"] for c in phys_cases if math.isfinite(per_case[c]["elapsed_s"])]
        all_times = [per_case[c]["elapsed_s"] for c in cases if math.isfinite(per_case[c]["elapsed_s"])]

        total_runs = len(all_seed_scores)
        comp_runs = sum(1 for s in all_seed_scores if s["completed"])
        div_runs = sum(1 for s in all_seed_scores if s["diverged"])
        miss_runs = sum(1 for s in all_seed_scores if s["missing"])
        strict_runs = sum(1 for s in all_seed_scores if s["strict_qualified"])
        hard_nc_runs = sum(1 for s in all_seed_scores if s["hard_nonconv"])
        soft_nc_runs = sum(1 for s in all_seed_scores if s["soft_nonconv"])

        ranking_rows.append({
            "Arquitectura": arch,
            "Score_total": score_total,
            "Score_solo_OK": score_completed_only,
            "Score_fisicos": score_phys,
            "Peor_fisico": score_worst_phys,
            "Score_MMS": score_mms,
            "Comp_base": w_base,
            "Comp_exceso": w_excess,
            "Comp_tiempo": w_time,
            "Comp_no_conv": w_nonconv,
            "Comp_peor_fis": comp_worst_phys,
            "Mean_ΔTmax_fis_K": float(np.mean(phys_dtmax_mean)) if phys_dtmax_mean else float("nan"),
            "Max_ΔTmax_fis_K": float(np.max(phys_dtmax_max)) if phys_dtmax_max else float("nan"),
            "Mean_NRMSE_fis_%": float(np.mean(phys_nrmse_mean)) if phys_nrmse_mean else float("nan"),
            "Max_NRMSE_fis_%": float(np.max(phys_nrmse_max)) if phys_nrmse_max else float("nan"),
            "Max_Bal_fis_%": float(np.max(phys_bal_max)) if phys_bal_max else float("nan"),
            "Tiempo_fis_s": float(np.sum(phys_times)) if phys_times else float("nan"),
            "Tiempo_total_s": float(np.sum(all_times)) if all_times else float("nan"),
            "Completados": f"{comp_runs}/{total_runs}",
            "Strict": f"{strict_runs}/{total_runs}",
            "Strict_rate_%": 100.0 * strict_runs / max(total_runs, 1),
            "Divergidas": div_runs,
            "Faltantes": miss_runs,
            "Alertas_no_conv": (
                f"{hard_nc_runs} dura / {soft_nc_runs} física"
                if (hard_nc_runs or soft_nc_runs)
                else "0"
            ),
            "_sort_dtmax": float(np.max(phys_dtmax_max)) if phys_dtmax_max else float("inf"),
            "_sort_time": float(np.sum(all_times)) if all_times else float("inf"),
        })

    ranking_rows.sort(key=lambda r: (r["Score_total"], r["_sort_dtmax"], r["_sort_time"]))
    for idx, row in enumerate(ranking_rows, start=1):
        row["Rank"] = idx

    return ranking_rows, case_detail_rows
