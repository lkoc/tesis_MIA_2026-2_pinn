"""Gestor de espacio de trabajo compartido entre la interfaz Streamlit, Jupyter y CLI.

Este módulo **no importa ``streamlit``**: permite que los cuadernos Jupyter guarden y
carguen corridas o casos JSON directamente dentro de ``frontend/workspace/`` de forma
que sean visibles al instante en la interfaz gráfica (y viceversa), así como descubrir
corridas de campañas (``notebooks_campaign/campaign_workspace``), referencias FEM y
checkpoints paramétricos 9D.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any

from pinn_thermal.core.artifact import SolutionArtifact
from pinn_thermal.core.manifest import write_json_atomic
from pinn_thermal.core.problem import CaseCatalog, ThermalProblem2D
from pinn_thermal.core.schema import validate_problem
from pinn_thermal.visualization.geometry_editor import CaseEditorHelper


def default_workspace_root() -> Path:
    """Devuelve ``PINN_V4/frontend/workspace`` independientemente del directorio de trabajo."""
    pkg_root = Path(__file__).resolve().parents[1]
    return pkg_root / "frontend" / "workspace"


def default_repo_root() -> Path:
    """Devuelve la raíz del repositorio."""
    return Path(__file__).resolve().parents[1]


class WorkspaceStore:
    """Repositorio compartible de casos de usuario, campañas y artefactos de solución."""

    def __init__(self, workspace_root: str | Path | None = None, cases_root: str | Path | None = None) -> None:
        self.repo_root = default_repo_root()
        self.root = Path(workspace_root) if workspace_root is not None else default_workspace_root()
        self.cases_root = Path(cases_root) if cases_root is not None else (self.repo_root / "cases")
        self.user_cases_dir = self.root / "user_cases"
        self.runs_dir = self.root / "runs"
        self.campaign_dir = self.repo_root / "notebooks_campaign" / "campaign_workspace"
        self.tutorial_dir = self.repo_root / "notebooks" / "tutorial_workspace"
        self.cymcap_dir = self.repo_root / "notebooks_CYME" / "cymcap_workspace"
        self.cymcap_dataset_dir = self.repo_root / "notebooks_CYME" / "Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP"
        self.user_cases_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.catalog = CaseCatalog(self.cases_root)

    # ------------------------------------------------------------------
    # Gestión unificada de problemas JSON (catálogo + usuario + carpetas)
    # ------------------------------------------------------------------

    def is_thesis_case(self, path: str | Path) -> bool:
        """Indica si la ruta pertenece al catálogo oficial de casos de la tesis."""
        try:
            p = Path(path).resolve()
            return self.cases_root.resolve() in p.parents
        except Exception:
            return False

    def is_notebook_case(self, path: str | Path) -> bool:
        """Indica si la ruta pertenece a un workspace de cuadernos (solo lectura desde el frontend)."""
        try:
            p = Path(path).resolve()
            nb_roots = (
                (self.repo_root / "notebooks_campaign").resolve(),
                (self.repo_root / "notebooks").resolve(),
                (self.repo_root / "notebooks_CYME").resolve(),
            )
            return any(r == p or r in p.parents for r in nb_roots)
        except Exception:
            return False

    def is_readonly_case(self, path: str | Path) -> bool:
        """Indica si el caso es de solo lectura (catálogo oficial o cuadernos)."""
        return self.is_thesis_case(path) or self.is_notebook_case(path)

    def list_all_problems(self, extra_dirs: list[str | Path] | None = None) -> list[dict[str, Any]]:
        """Lista casos de ``user_cases``, carpetas personalizadas y catálogo oficial."""
        entries: list[dict[str, Any]] = []
        seen_paths: set[Path] = set()

        def _scan_dir(folder: Path, category: str, is_thesis: bool, is_readonly: bool = False) -> None:
            if not folder.is_dir():
                return
            for path in sorted(folder.rglob("*.json")):
                if path.name not in ("problem.json",) and path.parent != folder:
                    continue
                rp = path.resolve()
                if rp in seen_paths:
                    continue
                try:
                    data = json.loads(path.read_text(encoding="utf-8-sig"))
                    if "domain" not in data or "regions" not in data:
                        continue
                    seen_paths.add(rp)
                    entries.append(
                        {
                            "id": data.get("id", path.stem),
                            "category": category,
                            "title": data.get("title", path.stem),
                            "family": data.get("family", "generic"),
                            "path": path,
                            "is_thesis_case": is_thesis,
                            "is_readonly": bool(is_thesis or is_readonly),
                        }
                    )
                except Exception:
                    continue

        _scan_dir(self.user_cases_dir, "user_cases", False, False)
        _scan_dir(self.campaign_dir / "cases", "campaign", False, True)
        _scan_dir(self.campaign_dir / "user_cases", "campaign", False, True)
        _scan_dir(self.repo_root / "notebooks" / "tutorial_cases", "tutorial", False, True)
        _scan_dir(self.tutorial_dir / "user_cases", "tutorial", False, True)
        _scan_dir(self.cymcap_dir / "user_cases", "cymcap", False, True)
        _scan_dir(self.cymcap_dataset_dir, "cymcap", False, True)
        for d in extra_dirs or []:
            dp = Path(d)
            _scan_dir(dp, f"custom:{dp.name}", False, False)

        for cat_entry in self.catalog.list_entries():
            rp = Path(cat_entry["path"]).resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                cat_entry["is_thesis_case"] = True
                cat_entry["is_readonly"] = True
                entries.append(cat_entry)
        return entries

    def load_problem(self, identifier: str | Path) -> ThermalProblem2D:
        """Carga un problema desde archivo directo, ``user_cases`` o catálogo oficial."""
        p = Path(identifier)
        if p.is_file():
            return ThermalProblem2D.from_json(p)
        candidate = self.user_cases_dir / f"{identifier}.json"
        if candidate.is_file():
            return ThermalProblem2D.from_json(candidate)
        for entry in self.list_all_problems():
            if entry["id"] == str(identifier) or f"{entry['category']}/{entry['id']}" == str(identifier):
                return ThermalProblem2D.from_json(entry["path"])
        raise FileNotFoundError(f"No se encontró el problema {identifier!r} en workspace ni catálogo.")

    def save_case(
        self,
        case_or_doc: CaseEditorHelper | ThermalProblem2D | dict[str, Any],
        target_dir: str | Path | None = None,
        filename: str | None = None,
        allow_overwrite_thesis: bool = False,
    ) -> Path:
        """Valida y guarda atómicamente un caso JSON en ``user_cases`` o carpeta personalizada."""
        if isinstance(case_or_doc, CaseEditorHelper):
            doc = case_or_doc.doc
        elif isinstance(case_or_doc, ThermalProblem2D):
            doc = case_or_doc.doc
        else:
            doc = dict(case_or_doc)
        validate_problem(doc)
        dest_dir = Path(target_dir) if target_dir is not None else self.user_cases_dir
        dest_dir.mkdir(parents=True, exist_ok=True)
        slug = filename or f"{doc['id']}.json"
        if not slug.lower().endswith(".json"):
            slug = f"{slug}.json"
        target = dest_dir / Path(slug).name
        if self.is_thesis_case(target) and not allow_overwrite_thesis:
            raise PermissionError(
                f"La ruta {target} pertenece al catálogo oficial de la tesis. "
                "Clona a user_cases o habilita explícitamente la sobreescritura."
            )
        if self.is_notebook_case(target) and target.resolve().parent != self.user_cases_dir.resolve():
            raise PermissionError(
                f"La ruta {target} pertenece a un workspace de cuadernos (solo lectura desde el frontend). "
                "Clona el caso a user_cases."
            )
        write_json_atomic(target, doc)
        return target

    def save_user_case(self, case_or_doc: CaseEditorHelper | ThermalProblem2D | dict[str, Any], filename: str | None = None) -> Path:
        """Atajo compatible para guardar en ``workspace/user_cases``."""
        return self.save_case(case_or_doc, target_dir=self.user_cases_dir, filename=filename)

    def delete_user_case(self, name_or_id: str) -> bool:
        stem = Path(name_or_id).stem
        base = self.user_cases_dir.resolve()
        target = (self.user_cases_dir / f"{stem}.json").resolve()
        if target.parent != base:
            raise ValueError(f"Ruta inválida fuera de user_cases: {name_or_id}")
        if target.is_file():
            target.unlink()
            return True
        return False

    # ------------------------------------------------------------------
    # Diagnóstico inteligente y sugerencia de configuración
    # ------------------------------------------------------------------

    @staticmethod
    def diagnose_case(doc: dict[str, Any]) -> dict[str, Any]:
        """Analiza un JSON ``pinn-v4-problem-1`` y sugiere arquitectura e hiperparámetros."""
        warnings: list[str] = []
        suggestions: list[str] = []
        errors = CaseEditorHelper(doc).validate()

        regions = doc.get("regions", [])
        priorities = [r.get("priority") for r in regions]
        if len(priorities) != len(set(priorities)):
            warnings.append("Existen prioridades duplicadas entre regiones; la regla last-wins puede ser ambigua.")

        k_vals: list[float] = []
        has_conductors = False
        has_layers = False
        for r in regions:
            if r.get("kind") == "conductor":
                has_conductors = True
            k_spec = r.get("conductivity")
            if isinstance(k_spec, (int, float)):
                k_vals.append(float(k_spec))
            elif isinstance(k_spec, dict):
                if k_spec.get("type") in ("layers", "table_1d", "table_2d"):
                    has_layers = True

        contrast = (max(k_vals) / min(k_vals)) if k_vals and min(k_vals) > 0 else 1.0
        if contrast >= 100.0:
            suggestions.append(
                f"Contraste térmico elevado ({contrast:.0f}x): se recomienda `M0R` o `CUSP_EXACT` "
                "con `dtype='float32'` en NAdam y `lbfgs_dtype='float64'` en L-BFGS."
            )
        else:
            suggestions.append("Contraste moderado: `M0R` o `M1_EXACT` convergen de forma estable.")

        if has_layers:
            suggestions.append(
                "Se detectaron estratos o tablas espaciales: use `M1_EXACT` o `M0R` con `area_quadrature=True`."
            )
        if has_conductors:
            suggestions.append(
                "Mantenga `focus_surfaces=False` y `exact_energy=True` para preservar el balance energético exacto."
            )

        rec_arch = "M1_EXACT" if has_layers else ("CUSP_EXACT" if contrast >= 100.0 else "M0R")
        return {
            "errors": errors,
            "warnings": warnings,
            "suggestions": suggestions,
            "contrast": contrast,
            "recommended_arch": rec_arch,
            "recommended_cfg": {
                "adam_steps": 1500 if contrast >= 100 else 800,
                "lbfgs_steps": 150,
                "first_order_optimizer": "NAdam",
                "lbfgs_dtype": "float64",
                "focus_surfaces": False,
                "exact_energy": has_conductors,
                "area_quadrature": has_layers,
            },
        }

    # ------------------------------------------------------------------
    # Descubrimiento unificado de corridas (workspace + campañas + FEM)
    # ------------------------------------------------------------------

    def make_run_dir(self, case_id: str, architecture: str, tag: str = "") -> Path:
        """Reserva un identificador único y legible para una nueva corrida."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_tag = f"_{tag}" if tag else ""
        base = f"{case_id}__{architecture}__{stamp}{safe_tag}"
        out = self.runs_dir / base
        suffix = 1
        while out.exists():
            out = self.runs_dir / f"{base}_{suffix}"
            suffix += 1
        return out

    def save_artifact(self, artifact: SolutionArtifact, run_name: str | None = None) -> Path:
        """Persiste un ``SolutionArtifact`` en ``workspace/runs`` para uso transversal."""
        name = run_name or f"{artifact.problem.id}__{artifact.architecture}__{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        target = self.runs_dir / name
        artifact.save(target)
        return target

    def _scan_run_root(self, root: Path, source_label: str, max_depth: int = 3) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        if not root.is_dir():
            return found

        def _walk(cur: Path, depth: int) -> None:
            res_file = cur / "result.json"
            fem_files = sorted(cur.glob("fem_l*.json"))
            if res_file.is_file() or fem_files:
                try:
                    if res_file.is_file():
                        record = json.loads(res_file.read_text(encoding="utf-8-sig"))
                        kind = record.get("kind", "pinn" if (cur / "model.pt").is_file() else "fem")
                    else:
                        record = json.loads(fem_files[-1].read_text(encoding="utf-8-sig"))
                        kind = "fem"
                    ev = record.get("evaluation") or {}
                    bal = (ev.get("balance") or {}) if isinstance(ev, dict) else {}
                    found.append(
                        {
                            "run_id": cur.name if cur.parent == root else f"{cur.relative_to(root).as_posix()}",
                            "source": source_label,
                            "path": cur,
                            "kind": kind,
                            "case": record.get("case", cur.name),
                            "architecture": record.get("architecture", record.get("method", kind)),
                            "status": record.get("status", "completed"),
                            "Tmax_C": ev.get("Tmax_pred_C", record.get("Tmax_C")),
                            "nrmse_pct": ev.get("nrmse_pct"),
                            "error_Tmax_abs_K": ev.get("error_Tmax_abs_K"),
                            "balance_pct": bal.get("global_derived_pct", record.get("balance_pct")),
                            "elapsed_s": record.get("elapsed_s"),
                            "parameters": record.get("parameters"),
                            "device": record.get("device", "-"),
                        }
                    )
                    return
                except Exception:
                    pass
            if depth < max_depth:
                for sub in sorted((p for p in cur.iterdir() if p.is_dir()), reverse=True):
                    _walk(sub, depth + 1)

        _walk(root, 0)
        return found

    def list_runs(
        self,
        sources: tuple[str, ...] = ("workspace",),
        extra_dirs: list[str | Path] | None = None,
    ) -> list[dict[str, Any]]:
        """Enumera corridas válidas en ``workspace/runs``, campañas y carpetas externas."""
        runs: list[dict[str, Any]] = []
        if "workspace" in sources:
            runs.extend(self._scan_run_root(self.runs_dir, "workspace", max_depth=2))
        if "campaign" in sources and self.campaign_dir.is_dir():
            for sub_name in (
                "best_models",
                "stage1_smoke_models",
                "stage2_selection_4000_200",
                "stage3_multicase_smoke",
                "stage4_adaptive_campaign",
                "stage4_long_focused",
                "ab_fem_upgrades",
                "ab_divergent_fixes",
                "camp06_5seeds_extra",
            ):
                runs.extend(self._scan_run_root(self.campaign_dir / sub_name, f"camp:{sub_name}", max_depth=3))
        if "tutorial" in sources and (self.tutorial_dir / "runs").is_dir():
            runs.extend(self._scan_run_root(self.tutorial_dir / "runs", "tutorial", max_depth=3))
        if "cymcap" in sources and (self.cymcap_dir / "runs").is_dir():
            runs.extend(self._scan_run_root(self.cymcap_dir / "runs", "cymcap", max_depth=3))
        if "fem_cache" in sources and self.campaign_dir.is_dir():
            runs.extend(self._scan_run_root(self.campaign_dir / "fem_references", "fem_cache", max_depth=2))
            runs.extend(self._scan_run_root(self.campaign_dir / "fem_python_internal", "fem_python", max_depth=2))
        for d in extra_dirs or []:
            dp = Path(d)
            runs.extend(self._scan_run_root(dp, f"custom:{dp.name}", max_depth=3))
        return runs

    def list_parametric_checkpoints(self, extra_dirs: list[str | Path] | None = None) -> list[dict[str, Any]]:
        """Localiza checkpoints paramétricos 9D (``V1``..``V4``) en el workspace y campañas."""
        ckpts: list[dict[str, Any]] = []
        seen: set[Path] = set()
        search_roots = [
            self.cymcap_dir / "runs",
            self.cymcap_dir,
            self.runs_dir,
            self.campaign_dir,
            self.repo_root / "cymcap_validation",
            self.repo_root / "notebooks_cymcap",
            self.repo_root / "notebooks_campaign",
            *(Path(d) for d in (extra_dirs or [])),
        ]
        for root in search_roots:
            if not root.is_dir():
                continue
            for meta_file in root.rglob("ablation_9d_ckpts/*/meta.json"):
                ckpt_dir = meta_file.parent.resolve()
                if ckpt_dir in seen:
                    continue
                if (ckpt_dir / "model.pt").is_file():
                    seen.add(ckpt_dir)
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
                    except Exception:
                        meta = {}
                    ckpts.append(
                        {
                            "name": ckpt_dir.name,
                            "path": ckpt_dir,
                            "meta": meta,
                        }
                    )
        return sorted(ckpts, key=lambda c: c["name"])

    def load_run(self, run_id_or_path: str | Path, device: str = "cpu", selection: str = "inference") -> SolutionArtifact:
        """Carga cualquier corrida PINN, FEM o RBF desde ``workspace/runs`` o ruta."""
        p = Path(run_id_or_path)
        if not p.exists():
            p = self.runs_dir / str(run_id_or_path)
        return SolutionArtifact.load(p, device=device, selection=selection)

    PROTECTED_RUN_NAMES: tuple[str, ...] = ()

    @staticmethod
    def _dir_size_bytes(path: Path) -> int:
        total = 0
        try:
            for item in path.rglob("*"):
                if item.is_file():
                    try:
                        total += item.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass
        return total

    @classmethod
    def classify_workspace_run(cls, name: str) -> tuple[str, bool, str]:
        if name.startswith(("_mm_", "_tmp_", "_opt_")):
            return ("temporal", False, "Carpeta temporal de comparación, optimización o ampacidad")
        return ("corrida_usuario", False, "Corrida local creada desde Streamlit")

    def list_workspace_inventory(self) -> dict[str, list[dict[str, Any]]]:
        """Inventaría los casos en ``user_cases/`` y las corridas en ``runs/`` con tamaño y categoría."""
        user_cases: list[dict[str, Any]] = []
        if self.user_cases_dir.is_dir():
            for p in sorted(self.user_cases_dir.glob("*.json")):
                try:
                    st_stat = p.stat()
                    size_bytes = st_stat.st_size
                    mtime = datetime.fromtimestamp(st_stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                except OSError:
                    size_bytes = 0
                    mtime = "-"
                user_cases.append(
                    {
                        "name": p.name,
                        "stem": p.stem,
                        "path": p,
                        "size_bytes": size_bytes,
                        "size_kb": round(size_bytes / 1024.0, 2),
                        "modified": mtime,
                    }
                )

        runs: list[dict[str, Any]] = []
        if self.runs_dir.is_dir():
            for d in sorted(p for p in self.runs_dir.iterdir() if p.is_dir()):
                cat, protected, reason = self.classify_workspace_run(d.name)
                size_bytes = self._dir_size_bytes(d)
                try:
                    mtime = datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                    files_count = sum(1 for item in d.rglob("*") if item.is_file())
                except OSError:
                    mtime = "-"
                    files_count = 0
                runs.append(
                    {
                        "name": d.name,
                        "path": d,
                        "category": cat,
                        "protected": protected,
                        "reason": reason,
                        "size_bytes": size_bytes,
                        "size_mb": round(size_bytes / (1024.0 * 1024.0), 2),
                        "modified": mtime,
                        "files_count": files_count,
                    }
                )
        return {"user_cases": user_cases, "runs": runs}

    def delete_run(self, run_id: str, allow_protected: bool = False) -> bool:
        base = self.runs_dir.resolve()
        target = (self.runs_dir / run_id).resolve()
        if target.parent != base:
            raise ValueError(f"Ruta inválida fuera de runs: {run_id}")
        if target.name in self.PROTECTED_RUN_NAMES and not allow_protected:
            raise PermissionError(f"La corrida '{target.name}' está protegida y requiere allow_protected=True.")
        if target.is_dir():
            shutil.rmtree(target)
            return True
        return False
