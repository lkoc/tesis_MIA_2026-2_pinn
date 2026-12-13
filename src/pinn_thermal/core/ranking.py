"""Motor unificado de clasificación STRICT y ranking multicriterio para la campaña PINN_V4."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
import json
from pathlib import Path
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


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _stage_case_weight_sum(
    cases: tuple[str, ...] | list[str],
    catalog_entries: dict[str, dict[str, Any]] | None,
    cfg: RankingConfig,
) -> float:
    return float(
        sum(
            cfg.weight_phys_case if is_physical_case(c, catalog_entries) else cfg.weight_mms_case
            for c in cases
        )
    )


def _select_latest_stage_tag(records: list[dict[str, Any]]) -> str | None:
    counts: dict[str, int] = {}
    for rec in records:
        tag = rec.get("campaign_tag")
        if tag:
            t_str = str(tag)
            counts[t_str] = counts.get(t_str, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def aggregate_integrated_funnel_ranking(
    workspace_dir: Path | str,
    architectures: list[str] | tuple[str, ...],
    catalog_entries: dict[str, dict[str, Any]] | None = None,
    strict_criteria: dict[str, float] | None = None,
    config: RankingConfig | None = None,
    *,
    promoted_energy_config: dict[str, dict[str, Any]] | None = None,
    include_stage4a: bool = True,
    stage3_campaign_tag: str | None = None,
    stage4a_campaign_tag: str | None = None,
    stage4a_expected_sigs: dict[str, str] | None = None,
    stage4a_cases: tuple[str, ...] | list[str] | None = None,
    stage4a_seeds: tuple[int, ...] | list[int] | None = None,
    finalist_count: int = 3,
) -> dict[str, Any]:
    """Calcula el ranking acumulado integrado (Etapas 01 + 02 + 03 + 4A) con peso físico 3x."""
    ws = Path(workspace_dir)
    cfg = config or DEFAULT_RANKING_CONFIG
    criteria = strict_criteria or DEFAULT_STRICT_CRITERIA
    archs = list(dict.fromkeys(str(a) for a in architectures if a))
    if not archs:
        return {
            "ranking": [],
            "finalists": [],
            "stages_included": [],
            "stage_meta": {},
            "stage4a_complete": False,
            "stage4a_closed_cases": 0,
            "stage4a_total_cases": len(stage4a_cases) if stage4a_cases else (len(catalog_entries) if catalog_entries else 0),
        }

    stage_tables: dict[str, dict[str, dict[str, Any]]] = {}
    stage_weights: dict[str, float] = {}
    stage_meta: dict[str, dict[str, Any]] = {}
    stages_included: list[str] = []

    # --- Etapa 1: Smoke test ---
    d1 = _load_json_dict(ws / "stage1_smoke_summary.json")
    if d1:
        c1_all = tuple(dict.fromkeys(str(v.get("case")) for v in d1.values() if isinstance(v, dict) and v.get("case")))
        c1_closed = tuple(
            c for c in c1_all
            if all((d1.get(f"{c}:{a}") or {}).get("status") in ("completed", "diverged") for a in archs)
        )
        if c1_closed:
            tref1 = compute_case_time_refs(
                [(str(v.get("case")), v) for v in d1.values() if isinstance(v, dict) and v.get("case")],
                c1_all,
            )
            rec1 = {(a, c): [d1.get(f"{c}:{a}")] for a in archs for c in c1_closed}
            r1, _ = aggregate_stage_ranking(rec1, archs, c1_closed, tref1, catalog_entries, criteria, cfg)
            w1 = _stage_case_weight_sum(c1_closed, catalog_entries, cfg)
            if w1 > 0.0:
                stages_included.append("Etapa 1")
                stage_tables["Etapa 1"] = {row["Arquitectura"]: row for row in r1}
                stage_weights["Etapa 1"] = w1
                stage_meta["Etapa 1"] = {"closed_cases": len(c1_closed), "total_cases": len(c1_all), "seeds": 1, "weight": w1}

    # --- Etapa 2: Screening dual ---
    d2 = _load_json_dict(ws / "stage2_selection_summary.json")
    if d2:
        exp2 = [v for k, v in d2.items() if isinstance(v, dict) and str(k).count(":") >= 2]
        c2_all = tuple(dict.fromkeys(str(v.get("case")) for v in exp2 if v.get("case")))
        mode_by_arch = {
            a: str((promoted_energy_config or {}).get(a, {}).get("energy_mode", "with_energy"))
            for a in archs
        }
        c2_closed = tuple(
            c for c in c2_all
            if all((d2.get(f"{c}:{a}:{mode_by_arch[a]}") or {}).get("status") in ("completed", "diverged") for a in archs)
        )
        if c2_closed:
            tref2 = compute_case_time_refs([(str(v.get("case")), v) for v in exp2 if v.get("case")], c2_all)
            rec2 = {(a, c): [d2.get(f"{c}:{a}:{mode_by_arch[a]}")] for a in archs for c in c2_closed}
            r2, _ = aggregate_stage_ranking(rec2, archs, c2_closed, tref2, catalog_entries, criteria, cfg)
            w2 = _stage_case_weight_sum(c2_closed, catalog_entries, cfg)
            if w2 > 0.0:
                stages_included.append("Etapa 2")
                stage_tables["Etapa 2"] = {row["Arquitectura"]: row for row in r2}
                stage_weights["Etapa 2"] = w2
                stage_meta["Etapa 2"] = {"closed_cases": len(c2_closed), "total_cases": len(c2_all), "seeds": 1, "weight": w2}

    # --- Etapa 3: Multicaso multi-semilla ---
    d3 = _load_json_dict(ws / "stage3_multicase_smoke" / "summary.json")
    if d3:
        vals3 = [v for v in d3.values() if isinstance(v, dict) and v.get("architecture") and v.get("case") and v.get("seed") is not None]
        if stage3_campaign_tag is not None:
            vals3 = [v for v in vals3 if v.get("campaign_tag") == stage3_campaign_tag]
        by_acs3 = {(str(v["architecture"]), str(v["case"]), int(v["seed"])): v for v in vals3}
        seeds_3 = tuple(sorted({int(v["seed"]) for v in vals3})) or (0, 1, 2)
        c3_all = tuple(catalog_entries.keys()) if catalog_entries else tuple(dict.fromkeys(str(v["case"]) for v in vals3))
        c3_closed = tuple(
            c for c in c3_all
            if all((by_acs3.get((a, c, s)) or {}).get("status") in ("completed", "diverged") for a in archs for s in seeds_3)
        )
        if c3_closed:
            tp3 = [(c, by_acs3[(a, c, s)]) for a in archs for c in c3_closed for s in seeds_3 if (a, c, s) in by_acs3]
            tref3 = compute_case_time_refs(tp3, c3_closed)
            rec3 = {(a, c): [by_acs3.get((a, c, s)) for s in seeds_3] for a in archs for c in c3_closed}
            r3, _ = aggregate_stage_ranking(rec3, archs, c3_closed, tref3, catalog_entries, criteria, cfg)
            w3 = float(len(seeds_3)) * _stage_case_weight_sum(c3_closed, catalog_entries, cfg)
            if w3 > 0.0:
                stages_included.append("Etapa 3")
                stage_tables["Etapa 3"] = {row["Arquitectura"]: row for row in r3}
                stage_weights["Etapa 3"] = w3
                stage_meta["Etapa 3"] = {"closed_cases": len(c3_closed), "total_cases": len(c3_all), "seeds": len(seeds_3), "weight": w3}

    # --- Etapa 4A: Campaña adaptativa ---
    c4a_all = tuple(stage4a_cases) if stage4a_cases else (tuple(catalog_entries.keys()) if catalog_entries else ())
    seeds_4a = tuple(int(s) for s in stage4a_seeds) if stage4a_seeds else (0, 1, 2)
    stage4a_closed_count = 0
    stage4a_complete = False
    if include_stage4a:
        d4a = _load_json_dict(ws / "stage4_adaptive_campaign" / "summary.json")
        if d4a:
            vals4a_raw = []
            for k, v in d4a.items():
                if not isinstance(v, dict):
                    continue
                arch = v.get("architecture")
                cid = v.get("case") or str(k).split(":", 1)[0]
                sd = v.get("seed")
                if sd is None and ":seed" in str(k):
                    try:
                        sd = int(str(k).split(":seed", 1)[1].split(":", 1)[0])
                    except Exception:
                        sd = None
                if arch and cid and sd is not None:
                    vals4a_raw.append((str(arch), str(cid), int(sd), v))

            active_tag_4a = stage4a_campaign_tag
            if active_tag_4a is None:
                active_tag_4a = _select_latest_stage_tag([v for _, _, _, v in vals4a_raw])

            by_acs4a: dict[tuple[str, str, int], dict[str, Any]] = {}
            for arch, cid, sd, v in vals4a_raw:
                if active_tag_4a is not None and v.get("campaign_tag") != active_tag_4a:
                    continue
                if stage4a_expected_sigs is not None and arch in stage4a_expected_sigs:
                    if v.get("config_sig") != stage4a_expected_sigs[arch]:
                        continue
                by_acs4a[(arch, cid, sd)] = v

            if not c4a_all:
                c4a_all = tuple(dict.fromkeys(cid for _, cid, _ in by_acs4a))
            if not stage4a_seeds and by_acs4a:
                seeds_4a = tuple(sorted({sd for _, _, sd in by_acs4a})) or (0, 1, 2)

            c4a_closed = tuple(
                c for c in c4a_all
                if all((by_acs4a.get((a, c, s)) or {}).get("status") in ("completed", "diverged") for a in archs for s in seeds_4a)
            )
            stage4a_closed_count = len(c4a_closed)
            stage4a_complete = bool(c4a_all) and (stage4a_closed_count == len(c4a_all))
            if c4a_closed:
                tp4a = [(c, by_acs4a[(a, c, s)]) for a in archs for c in c4a_closed for s in seeds_4a if (a, c, s) in by_acs4a]
                tref4a = compute_case_time_refs(tp4a, c4a_closed)
                rec4a = {(a, c): [by_acs4a.get((a, c, s)) for s in seeds_4a] for a in archs for c in c4a_closed}
                r4a, _ = aggregate_stage_ranking(rec4a, archs, c4a_closed, tref4a, catalog_entries, criteria, cfg)
                w4a = float(len(seeds_4a)) * _stage_case_weight_sum(c4a_closed, catalog_entries, cfg)
                if w4a > 0.0:
                    stages_included.append("Etapa 4A")
                    stage_tables["Etapa 4A"] = {row["Arquitectura"]: row for row in r4a}
                    stage_weights["Etapa 4A"] = w4a
                    stage_meta["Etapa 4A"] = {"closed_cases": len(c4a_closed), "total_cases": len(c4a_all), "seeds": len(seeds_4a), "weight": w4a}

    if not stages_included:
        finalists = archs[: max(1, int(finalist_count))]
        return {
            "ranking": [],
            "finalists": finalists,
            "stages_included": [],
            "stage_meta": {},
            "stage4a_complete": stage4a_complete,
            "stage4a_closed_cases": stage4a_closed_count,
            "stage4a_total_cases": len(c4a_all),
        }

    total_w = sum(stage_weights[st] for st in stages_included)
    latest_stage = stages_included[-1]
    rows: list[dict[str, Any]] = []
    for arch in archs:
        w_sum = 0.0
        comp_sum = 0
        strict_sum = 0
        div_sum = 0
        tot_sum = 0
        per_stage_scores: dict[str, float] = {}
        for st in stages_included:
            r_st = stage_tables[st][arch]
            per_stage_scores[st] = float(r_st["Score_total"])
            w_sum += stage_weights[st] * float(r_st["Score_total"])
            c_ok, c_tot = (int(x) for x in str(r_st["Completados"]).split("/"))
            s_ok, _ = (int(x) for x in str(r_st["Strict"]).split("/"))
            comp_sum += c_ok
            strict_sum += s_ok
            div_sum += int(r_st["Divergidas"])
            tot_sum += c_tot

        r_last = stage_tables[latest_stage][arch]
        rows.append({
            "Arquitectura": arch,
            "Score_acumulado": float(w_sum / max(total_w, 1e-12)),
            "Score_E1": per_stage_scores.get("Etapa 1", float("nan")),
            "Score_E2": per_stage_scores.get("Etapa 2", float("nan")),
            "Score_E3": per_stage_scores.get("Etapa 3", float("nan")),
            "Score_E4A": per_stage_scores.get("Etapa 4A", float("nan")),
            "Completados_total": f"{comp_sum}/{tot_sum}",
            "Strict_total": f"{strict_sum}/{tot_sum}",
            "Strict_rate_total_%": 100.0 * strict_sum / max(tot_sum, 1),
            "Divergidas_total": div_sum,
            "_sort_latest": float(r_last["Score_total"]),
            "_sort_dtmax": float(r_last["_sort_dtmax"]),
            "_sort_time": float(r_last["_sort_time"]),
        })

    rows.sort(key=lambda r: (r["Score_acumulado"], r["_sort_latest"], r["_sort_dtmax"], r["_sort_time"]))
    for idx, row in enumerate(rows, start=1):
        row["Rank"] = idx

    finalists = [row["Arquitectura"] for row in rows[: max(1, int(finalist_count))]]
    return {
        "ranking": rows,
        "finalists": finalists,
        "stages_included": stages_included,
        "stage_meta": stage_meta,
        "stage4a_complete": stage4a_complete,
        "stage4a_closed_cases": stage4a_closed_count,
        "stage4a_total_cases": len(c4a_all),
    }
