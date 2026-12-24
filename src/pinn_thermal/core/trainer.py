"""Entrenador principal unificado para todos los modelos PINN (``PINNTrainer``).

Soporta:
- Optimización en dos fases ``Adam + CosineAnnealingLR -> L-BFGS (strong_wolfe)``.
- Ejecución transparente en CPU, NVIDIA CUDA, AMD ROCm, Intel XPU, NPU, MPS y DirectML.
- Muestreo focalizado periódico, currículum progresivo de puntos, atención RBA/SA y parada temprana.
- Continuación mediante cualquiera de los cuatro mecanismos de :mod:`pinn_thermal.core.transfer`:
  1. ``resume_from`` (reanudación exacta de estado del optimizador/RNG/nubes).
  2. ``warm_start_from`` con ``transfer_mode="auto"|"weights"|"functional_readout"|"functional_pretrain"``.
  3. ``chain_from`` con ``chain_mode="residual"|"feature"`` (encadenamiento directo sobre un modelo previo).
  4. Inicialización por modelo discreto (`RBFFDInitializer` o `FEMInitializer`).
- Emisión uniforme de artefactos ``SolutionArtifact`` compatibles con Jupyter y Streamlit.

Referencias académicas (trazabilidad R4):
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR 2015*
  (arXiv:1412.6980; optimizador de primera fase).
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm
  restarts. *ICLR 2017* (arXiv:1608.03983; planificación ``CosineAnnealingLR``).
- Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale
  optimization. *Math. Program.*, 45(1-3), 503-528. DOI: 10.1007/BF01589116
  (método L-BFGS en ``torch.optim.LBFGS``).
- Byrd, R. H., Lu, P., Nocedal, J., & Zhu, C. (1995). A limited memory algorithm for bound
  constrained optimization. *SIAM J. Sci. Comput.*, 16(5), 1190-1208.
  DOI: 10.1137/0916069 (referencia de optimización L-BFGS cuasi-Newton).
- Müller, J., & Zeinhofer, M. (2023). Achieving high accuracy with PINNs via energy natural
  gradient descent (ENGD). *ICML 2023*, PMLR 202, 25471-25485 (precondicionador dual de
  energía y protocolo multigrid de dos niveles vía ``ChainedPINN``).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import copy
from dataclasses import asdict, dataclass, field
import importlib.util
import numbers
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Callable, Iterator

import numpy as np
import torch

from pinn_thermal.core.artifact import (
    ARTIFACT_FORMAT,
    SolutionArtifact,
    build_specification,
    cpu_state,
)
from pinn_thermal.core.base_model import BasePINNModel, ModelRegistry, compiled_bmm_scope
from pinn_thermal.core.device import DeviceManager
from pinn_thermal.core.evaluation import CRITERIA_STANDARD, evaluate_model
from pinn_thermal.core.manifest import atomic_replace, build_manifest, host_hardware, replace_json_atomic, write_json_atomic, write_manifest
from pinn_thermal.core.objective import DEFAULT_WEIGHTS, FOCUS_CRITERIA, PhysicsObjective
from pinn_thermal.core.physics import gradients
from pinn_thermal.core.problem import ThermalProblem2D, load_problem
from pinn_thermal.core.transfer import ChainedPINN, CompatibilityChecker, FunctionalTransfer, WeightTransfer

DEFAULT_POINTS: dict[str, int] = {"n_interior": 512, "n_layer": 256, "n_face": 128, "n_boundary": 128}


@dataclass
class TrainConfig:
    """Configuración declarativa y validable de un entrenamiento PINN."""

    adam_steps: int = 1500
    lbfgs_steps: int = 100
    lbfgs_iterations: int = 20
    lr: float = 2e-3
    first_order_optimizer: str = "Adam"
    lr_scheduler: str = "cosine"
    weight_decay: float = 0.0
    width: int = 32
    depth: int = 3
    activation: str = "tanh"
    fbpinn_grid_nx: int = 2
    fbpinn_grid_ny: int = 2
    fbpinn_overlap: float = 0.25
    fbpinn_trench_zoom: bool = False
    weights: dict[str, float] = field(default_factory=dict)
    points: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_POINTS))
    init_seed: int = 11
    sampling_seed: int = 101
    log_every: int = 100
    lbfgs_log_every: int | None = None
    validation_every: int = 250
    device: str = "auto"
    dtype: str = "float32"
    lbfgs_dtype: str | None = None
    sampling: str = "mixed"
    resample_every: int = 0
    attention: str | None = None
    input_normalization: str | None = None
    trace_parameterization: str = "standard"
    soil_envelope_gain: float = 1.0
    exact_energy: bool = False
    focused: bool = False
    focus_criterion: str = "residual"
    focus_surfaces: bool = True
    point_schedule_stages: int = 0
    point_schedule_start: float = 0.5
    full_audit: bool = True
    initializer: str | None = None  # None, 'rbf_readout', 'rbf_pretrain', 'fem_readout', 'fem_pretrain'
    initializer_settings: dict[str, Any] = field(default_factory=dict)
    # Rutas de continuación y encadenamiento
    resume_from: str | Path | None = None
    warm_start_from: str | Path | None = None
    transfer_mode: str = "auto"  # 'auto', 'weights', 'functional_readout', 'functional_readout_gls', 'functional_pretrain'
    transfer_steps: int = 150
    chain_from: str | Path | None = None
    chain_mode: str = "residual"  # 'residual', 'feature'
    freeze_chain_source: bool = True
    accuracy_stop: dict[str, Any] | None = None
    divergence_stop: dict[str, Any] | None = None
    adam_early_switch: dict[str, Any] | None = None
    # Cuadratura, atenuación de esquina, fronteras DtN y mejoras de optimización (#4-#6)
    area_quadrature: bool = False
    corner_attenuation_beta: float = 0.0
    dtn_farfield_sides: tuple[str, ...] = ()
    engd_preconditioner: bool = False
    engd_damping: float = 1e-2
    engd_probe_points: int = 16
    engd_update_every: int = 25
    multigrid_2level: bool = False
    multigrid_coarse_fraction: float = 0.25
    multigrid_coarse_width: int | None = None
    multigrid_coarse_depth: int | None = None
    study: str | None = None
    intra_case_workers: int | str = "auto"
    use_cuda_streams: bool = True
    compile_model: bool | str = "auto"


def _resolve_intra_case_workers(
    setting: int | str,
    device: torch.device,
    problem: ThermalProblem2D,
    n_int_pts: int,
) -> int:
    """Resuelve el número de hilos intra-caso para CPU sin sobre-suscripción."""
    if setting == "auto":
        if device.type != "cpu":
            return 1
        if n_int_pts < 256 and len(problem.regions) < 2:
            return 1
        return min(6, max(1, (os.cpu_count() or 2) // 2))
    if isinstance(setting, bool) or not isinstance(setting, (int, np.integer)) or int(setting) < 0:
        raise ValueError(f"intra_case_workers debe ser 'auto' o entero >= 0; recibido {setting!r}.")
    if device.type != "cpu":
        return 1
    return max(1, int(setting))


def _resolve_compile_model(setting: bool | str, device: torch.device, adam_steps: int) -> bool:
    """Activa ``torch.compile`` sobre ``_bmm_mlp_core`` solo cuando hay backend Triton viable."""
    if isinstance(setting, bool):
        return bool(setting and device.type == "cuda")
    if setting == "auto":
        return (
            device.type == "cuda"
            and sys.platform != "win32"
            and int(adam_steps) >= 500
            and importlib.util.find_spec("triton") is not None
        )
    raise ValueError(f"compile_model debe ser 'auto' o bool; recibido {setting!r}.")


@contextmanager
def _cpu_thread_scope(
    device: torch.device,
    n_intra: int,
    width: int,
    auto_mode: bool,
) -> Iterator[None]:
    """Fija ``torch.set_num_threads(1)`` en CPU para MLPs pequeños/paralelismo intra-caso."""
    if device.type != "cpu":
        yield
        return
    prev = torch.get_num_threads()
    if n_intra > 1 or (auto_mode and width <= 64 and prev > 2):
        torch.set_num_threads(1)
    try:
        yield
    finally:
        if torch.get_num_threads() != prev:
            torch.set_num_threads(prev)


class AccuracyStop:
    """Criterio opcional de parada temprana basado en métricas de evaluación."""

    DEFAULTS: dict[str, Any] = {
        "error_Tmax_abs_K": 0.01,
        "nrmse_pct": 0.1,
        "balance_pct": 0.5,
        "every": 100,
        "after_phase": "adam",
    }

    def __init__(self, settings: dict[str, Any], reference: np.ndarray | None = None, reference_label: str = "supplied") -> None:
        unknown = set(settings) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"Claves desconocidas en accuracy_stop: {sorted(unknown)}.")
        self.settings = dict(self.DEFAULTS, **settings)
        self.reference = reference
        self.reference_label = reference_label
        self.checks: list[dict[str, Any]] = []
        self.triggered = False
        self.snapshot: dict[str, torch.Tensor] | None = None

    def check(self, row: dict[str, Any], model: BasePINNModel, force: bool = False) -> bool:
        if self.triggered:
            return True
        if self.settings["after_phase"] == "lbfgs" and row["phase"] != "lbfgs":
            return False
        step = int(row["step"])
        if self.checks and self.checks[-1]["step"] == step:
            return False
        if self.checks and not force and (step - self.checks[-1]["step"]) < int(self.settings["every"]):
            return False
        report, _ = evaluate_model(model, self.reference, self.reference_label, include_audit=True)
        vals = {
            "error_Tmax_abs_K": report.get("error_Tmax_abs_K"),
            "nrmse_pct": report.get("nrmse_pct"),
            "balance_pct": (report.get("balance") or {}).get("global_derived_pct"),
        }
        gates = {
            name: val is not None and np.isfinite(val) and val < float(self.settings[name])
            for name, val in vals.items()
        }
        self.triggered = bool(gates) and all(gates.values())
        self.checks.append({"step": step, "phase": row["phase"], "values": vals, "gates": gates, "met": self.triggered})
        if self.triggered:
            self.snapshot = cpu_state(model.state_dict())
        return self.triggered

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "settings": dict(self.settings),
            "triggered": self.triggered,
            "checks": self.checks,
            "reference_label": self.reference_label,
        }


class DivergenceGuard:
    """Detector temprano de divergencia y estancamiento para abortar corridas inestables."""

    DEFAULTS: dict[str, Any] = {
        "patience": 3,
        "max_loss": 1e12,
        "patience_max_loss": None,
        "explosion_factor": 1e4,
        "patience_explosion": None,
        "growth_patience": 6,
        "min_growth_ratio": 1.05,
        "warmup_steps": 150,
        "lbfgs_explosion_factor": 100.0,
        "lbfgs_explosion_patience": None,
        "lbfgs_stagnation_checks": 8,
        "lbfgs_min_rel_improve": 1e-6,
        "check_nonfinite_grads": True,
        "check_every": None,
        "check_every_adam": "auto",
        "check_every_lbfgs": None,
    }

    def __init__(self, settings: dict[str, Any]) -> None:
        unknown = set(settings) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"Claves desconocidas en divergence_stop: {sorted(unknown)}.")
        merged = dict(self.DEFAULTS, **settings)
        base_patience = int(merged["patience"])
        if base_patience < 1:
            raise ValueError("patience en divergence_stop debe ser >= 1.")
        merged["patience"] = base_patience
        merged["patience_max_loss"] = (
            base_patience if merged["patience_max_loss"] is None else int(merged["patience_max_loss"])
        )
        merged["patience_explosion"] = (
            base_patience if merged["patience_explosion"] is None else int(merged["patience_explosion"])
        )
        merged["lbfgs_explosion_patience"] = (
            base_patience
            if merged["lbfgs_explosion_patience"] is None
            else int(merged["lbfgs_explosion_patience"])
        )
        if "growth_patience" not in settings:
            merged["growth_patience"] = max(int(self.DEFAULTS["growth_patience"]), base_patience)
        else:
            merged["growth_patience"] = int(merged["growth_patience"])
        for key in ("patience_max_loss", "patience_explosion", "lbfgs_explosion_patience", "growth_patience"):
            if merged[key] < 1:
                raise ValueError(f"{key} en divergence_stop debe ser >= 1.")
        if merged["check_every"] is not None:
            raw_ce = merged["check_every"]
            if isinstance(raw_ce, bool) or not isinstance(raw_ce, (int, np.integer)):
                raise ValueError("check_every en divergence_stop debe ser None o un entero >= 1.")
            merged["check_every"] = int(raw_ce)
            if merged["check_every"] < 1:
                raise ValueError("check_every en divergence_stop debe ser >= 1.")
        for key in ("check_every_adam", "check_every_lbfgs"):
            val = merged[key]
            if val is None or val == "auto":
                continue
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                raise ValueError(f"{key} en divergence_stop debe ser 'auto', None o un entero >= 1.")
            merged[key] = int(val)
            if merged[key] < 1:
                raise ValueError(f"{key} en divergence_stop debe ser >= 1.")

        self.settings = merged
        self.triggered: bool = False
        self.reason: str | None = None
        self.message: str | None = None
        self.step: int | None = None
        self.phase: str | None = None
        self.best_loss: float = float("inf")
        self.prev_loss: float | None = None
        self.max_loss_streak: int = 0
        self._last_max_loss_key: tuple[str, int] | None = None
        self._last_max_loss_val: float | None = None
        self.explosion_streak: int = 0
        self.growth_streak: int = 0
        self.lbfgs_best_loss: float = float("inf")
        self.lbfgs_stagnation_streak: int = 0
        self.lbfgs_explosion_streak: int = 0
        self.lbfgs_early_stop: dict[str, Any] | None = None

    def _trip(self, reason: str, message: str, step: int, phase: str) -> bool:
        self.triggered = True
        self.reason = reason
        self.message = message
        self.step = int(step)
        self.phase = phase
        return True

    def notify_resample(self) -> None:
        """Reinicia la racha de crecimiento tras remuestreo para evitar falsos positivos."""
        self.prev_loss = None
        self.growth_streak = 0

    def resolve_check_every(self, device_type: str) -> tuple[int | None, int | None]:
        """Resuelve ``(check_every_adam, check_every_lbfgs)`` según el dispositivo.

        Por defecto (``'auto'``): Adam usa ``50`` en CPU y ``None`` en GPU;
        L-BFGS usa ``None`` en ambos.
        """
        is_cpu = str(device_type).lower().startswith("cpu")
        raw_adam = self.settings.get("check_every_adam", "auto")
        if raw_adam == "auto":
            legacy = self.settings.get("check_every")
            adam_every: int | None = int(legacy) if legacy is not None else (50 if is_cpu else None)
        else:
            adam_every = int(raw_adam) if raw_adam is not None else None

        raw_lbfgs = self.settings.get("check_every_lbfgs")
        if raw_lbfgs in (None, "auto"):
            lbfgs_every: int | None = None
        else:
            lbfgs_every = int(raw_lbfgs)
        return adam_every, lbfgs_every

    def check_step(self, step: int, phase: str, loss_val: float) -> bool:
        """Comprueba por paso si la pérdida es no finita o supera ``max_loss`` con paciencia."""
        if self.triggered:
            return True
        if not np.isfinite(loss_val):
            return self._trip(
                "non_finite_loss",
                f"Pérdida no finita ({loss_val}) en {phase} paso {step}.",
                step,
                phase,
            )
        max_loss = float(self.settings["max_loss"])
        if loss_val > max_loss:
            step_key = (phase, int(step))
            if self._last_max_loss_key != step_key:
                # Durante warmup_steps en Adam, caídas >= 50 % indican convergencia rápida y no divergencia
                in_warmup = phase == "adam" and int(step) < int(self.settings["warmup_steps"])
                if in_warmup and self._last_max_loss_val is not None and loss_val <= 0.5 * self._last_max_loss_val:
                    self.max_loss_streak = 1
                else:
                    self.max_loss_streak += 1
                self._last_max_loss_key = step_key
                self._last_max_loss_val = float(loss_val)
            patience_max_loss = int(self.settings["patience_max_loss"])
            if self.max_loss_streak >= patience_max_loss:
                return self._trip(
                    "loss_exceeded_max_loss",
                    (
                        f"Pérdida ({loss_val:.3e}) superó max_loss ({max_loss:.3e}) durante "
                        f"{self.max_loss_streak} pasos consecutivos (paciencia={patience_max_loss}) "
                        f"en {phase} paso {step}."
                    ),
                    step,
                    phase,
                )
        else:
            self.max_loss_streak = 0
            self._last_max_loss_key = None
            self._last_max_loss_val = None
        return False

    def check_gradients(self, step: int, phase: str, model: BasePINNModel) -> bool:
        """Comprueba gradientes NaN/Inf tras ``backward()`` con una sola reducción en dispositivo."""
        if self.triggered or not self.settings["check_nonfinite_grads"]:
            return self.triggered
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if grads:
            all_finite = torch.stack([torch.isfinite(g).all() for g in grads]).all()
            if not bool(all_finite.item()):
                return self._trip(
                    "non_finite_gradient",
                    f"Gradiente no finito detectado en {phase} paso {step}.",
                    step,
                    phase,
                )
        return False

    def check_adam_log(self, step: int, loss_val: float) -> bool:
        """Evalúa explosión relativa y crecimiento sostenido de pérdida en puntos de log."""
        if self.check_step(step, "adam", loss_val):
            return True
        if loss_val < self.best_loss:
            self.best_loss = loss_val

        if step >= int(self.settings["warmup_steps"]):
            baseline = max(self.best_loss, 1e-12)
            if loss_val > float(self.settings["explosion_factor"]) * baseline:
                self.explosion_streak += 1
            else:
                self.explosion_streak = 0
            if self.explosion_streak >= int(self.settings["patience_explosion"]):
                return self._trip(
                    "loss_explosion_vs_best",
                    f"Explosión de pérdida ({loss_val:.3e} > {self.settings['explosion_factor']}x mejor {baseline:.3e}) en adam paso {step}.",
                    step,
                    "adam",
                )

            if self.prev_loss is not None and loss_val > self.prev_loss * float(self.settings["min_growth_ratio"]):
                self.growth_streak += 1
            else:
                self.growth_streak = 0
            if self.growth_streak >= int(self.settings["growth_patience"]):
                return self._trip(
                    "sustained_loss_growth",
                    f"Crecimiento sostenido de pérdida durante {self.growth_streak} logs consecutivos hasta {loss_val:.3e} en adam paso {step}.",
                    step,
                    "adam",
                )

        self.prev_loss = loss_val
        return False

    def check_lbfgs_log(self, g_step: int, loss_val: float) -> str | None:
        """Evalúa divergencia dura o meseta/explosión en L-BFGS."""
        if self.check_step(g_step, "lbfgs", loss_val):
            return "diverged"

        baseline = min(self.best_loss, self.lbfgs_best_loss)
        if not np.isfinite(baseline):
            baseline = loss_val
        if loss_val > float(self.settings["lbfgs_explosion_factor"]) * max(baseline, 1e-12):
            self.lbfgs_explosion_streak += 1
            if self.lbfgs_explosion_streak >= int(self.settings["lbfgs_explosion_patience"]):
                self.lbfgs_early_stop = {"reason": "lbfgs_loss_explosion", "step": int(g_step), "loss": float(loss_val)}
                return "plateau"
        else:
            self.lbfgs_explosion_streak = 0

        if loss_val < self.lbfgs_best_loss * (1.0 - float(self.settings["lbfgs_min_rel_improve"])):
            self.lbfgs_best_loss = loss_val
            self.lbfgs_stagnation_streak = 0
        else:
            self.lbfgs_stagnation_streak += 1
            if self.lbfgs_stagnation_streak >= int(self.settings["lbfgs_stagnation_checks"]):
                self.lbfgs_early_stop = {"reason": "lbfgs_plateau", "step": int(g_step), "loss": float(loss_val)}
                return "plateau"
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "settings": dict(self.settings),
            "triggered": self.triggered,
            "reason": self.reason,
            "message": self.message,
            "step": self.step,
            "phase": self.phase,
            "best_loss": self.best_loss if np.isfinite(self.best_loss) else None,
            "lbfgs_early_stop": self.lbfgs_early_stop,
        }


class AdamStagnationSwitch:
    """Transición condicional Adam -> L-BFGS cuando Adam se estanca sin mejora relativa.

    Es un criterio adicional e independiente de ``DivergenceGuard`` y de ``RELAXED_CRITERIA``:
    solo finaliza anticipadamente el bucle de Adam (conservando ``status="completed"``)
    para pasar de inmediato a la etapa L-BFGS. Se evalúa exclusivamente en pasos ``is_log_step``
    donde el escalar ya reside en CPU, sin introducir sincronizaciones GPU↔CPU.
    """

    DEFAULTS: dict[str, Any] = {
        "enabled": True,
        "patience": 5,
        "min_rel_improve": 1e-3,
        "min_steps": 200,
        "max_loss": None,
    }

    def __init__(self, settings: dict[str, Any]) -> None:
        unknown = set(settings) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"Claves desconocidas en adam_early_switch: {sorted(unknown)}.")
        merged = dict(self.DEFAULTS, **settings)
        merged["enabled"] = bool(merged["enabled"])
        patience = merged["patience"]
        if isinstance(patience, bool) or not isinstance(patience, (int, np.integer)) or int(patience) < 1:
            raise ValueError("patience en adam_early_switch debe ser un entero >= 1.")
        merged["patience"] = int(patience)
        min_rel = float(merged["min_rel_improve"])
        if not np.isfinite(min_rel) or min_rel < 0.0:
            raise ValueError("min_rel_improve en adam_early_switch debe ser finito y >= 0.")
        merged["min_rel_improve"] = min_rel
        min_steps = merged["min_steps"]
        if isinstance(min_steps, bool) or not isinstance(min_steps, (int, np.integer)) or int(min_steps) < 0:
            raise ValueError("min_steps en adam_early_switch debe ser un entero >= 0.")
        merged["min_steps"] = int(min_steps)
        if merged["max_loss"] is not None:
            max_loss = float(merged["max_loss"])
            if not np.isfinite(max_loss) or max_loss <= 0.0:
                raise ValueError("max_loss en adam_early_switch debe ser None o un número finito > 0.")
            merged["max_loss"] = max_loss

        self.settings = merged
        self.triggered: bool = False
        self.reason: str | None = None
        self.message: str | None = None
        self.step: int | None = None
        self.best_loss: float = float("inf")
        self.last_loss: float | None = None
        self.stagnation_streak: int = 0

    def notify_resample(self) -> None:
        """Reinicia la racha de estancamiento tras remuestreo adaptativo."""
        self.stagnation_streak = 0

    def check_adam_log(self, step: int, loss_val: float) -> bool:
        """Evalúa en un paso registrado si Adam se estancó durante ``patience`` logs."""
        if not self.settings["enabled"] or self.triggered or not np.isfinite(loss_val):
            return False

        loss_f = float(loss_val)
        min_rel = float(self.settings["min_rel_improve"])
        improved = (not np.isfinite(self.best_loss)) or (
            (self.best_loss - loss_f) >= min_rel * max(abs(self.best_loss), 1e-12)
        )

        if int(step) < int(self.settings["min_steps"]):
            if loss_f < self.best_loss:
                self.best_loss = loss_f
            self.stagnation_streak = 0
            return False

        if improved:
            self.best_loss = loss_f
            self.stagnation_streak = 0
            return False

        self.stagnation_streak += 1
        if self.stagnation_streak >= int(self.settings["patience"]):
            max_loss = self.settings["max_loss"]
            if max_loss is not None and self.best_loss > float(max_loss):
                return False
            self.triggered = True
            self.step = int(step)
            self.last_loss = loss_f
            self.reason = "adam_stagnation_to_lbfgs"
            self.message = (
                f"Adam estancado durante {self.stagnation_streak} evaluaciones consecutivas "
                f"(mejora < {min_rel:.1e}, best_loss={self.best_loss:.4e}, actual={loss_f:.4e}) "
                f"en paso {step}; transición condicional a L-BFGS."
            )
            return True
        return False

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.settings["enabled"]),
            "settings": dict(self.settings),
            "triggered": self.triggered,
            "reason": self.reason,
            "message": self.message,
            "step": self.step,
            "best_loss": self.best_loss if np.isfinite(self.best_loss) else None,
            "last_loss": self.last_loss,
            "stagnation_streak": self.stagnation_streak,
        }


class _MuonWithAdamWFallback(torch.optim.Optimizer):
    """Muon para matrices 2D y AdamW para bias, offsets y otros parámetros 1D."""

    def __init__(self, parameters: Any, lr: float, weight_decay: float) -> None:
        params = [p for p in parameters if p.requires_grad]
        super().__init__(params, {})
        muon_params = [p for p in params if p.ndim == 2]
        fallback_params = [p for p in params if p.ndim != 2]
        self.muon = torch.optim.Muon(
            muon_params,
            lr=lr,
            weight_decay=weight_decay,
            adjust_lr_fn="match_rms_adamw",
        ) if muon_params else None
        self.adamw = torch.optim.AdamW(
            fallback_params,
            lr=lr,
            weight_decay=weight_decay,
        ) if fallback_params else None

        groups: list[dict[str, Any]] = []
        if self.muon is not None:
            groups.extend(self.muon.param_groups)
        if self.adamw is not None:
            groups.extend(self.adamw.param_groups)
        self.param_groups = groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Any | None = None) -> Any:
        muon_loss = self.muon.step(closure) if self.muon is not None else None
        adamw_loss = self.adamw.step(closure) if self.adamw is not None else None
        return muon_loss if muon_loss is not None else adamw_loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.muon is not None and state.get("muon") is not None:
            self.muon.load_state_dict(state["muon"])
        if self.adamw is not None and state.get("adamw") is not None:
            self.adamw.load_state_dict(state["adamw"])


class _EnergyNaturalGradientPreconditioner:
    """Precondicionador dual Gauss-Newton / ENGD sobre el Gramiano energético (Müller & Zeinhofer, 2023)."""

    def __init__(
        self,
        objective: PhysicsObjective,
        damping: float = 1e-2,
        probe_points: int = 32,
        update_every: int = 10,
    ) -> None:
        self.objective = objective
        self.damping = max(float(damping), 1e-6)
        self.update_every = max(int(update_every), 1)
        self.m_max = max(4, int(probe_points))
        self._J_f64: torch.Tensor | None = None
        self._L_f64: torch.Tensor | None = None
        self._eff_damping: float = self.damping
        self.refresh_probe_points()

    def refresh_probe_points(self) -> None:
        """Reconstruye los puntos sonda desde el muestreo vigente del objetivo."""
        problem = self.objective.problem
        ref = self.objective._int_xy

        pts_list: list[torch.Tensor] = []
        rids_list: list[torch.Tensor] = []
        w_list: list[torch.Tensor] = []
        non_empty = [r for r in problem.regions if len(self.objective.interior[r.id]) > 0]
        if non_empty:
            per_reg = max(2, self.m_max // len(non_empty))
            for reg in non_empty:
                pts_r = self.objective.interior[reg.id]
                take = min(len(pts_r), per_reg)
                idx = torch.linspace(0, len(pts_r) - 1, steps=take, device=ref.device).long()
                sel = pts_r.index_select(0, idx).detach()
                k_sel = problem.conductivity(reg, sel).detach().clamp_min(1e-12)
                flux_scale = max(float(problem.scales(reg)["flux"]), 1e-12)
                w_sel = torch.sqrt(k_sel) / flux_scale
                pts_list.append(sel)
                rids_list.append(torch.full((take,), reg.id, dtype=torch.long, device=ref.device))
                w_list.append(w_sel)

        if pts_list:
            xy_all = torch.cat(pts_list, dim=0)
            rids_all = torch.cat(rids_list, dim=0)
            w_all = torch.cat(w_list, dim=0)
            if len(xy_all) > self.m_max:
                idx = torch.linspace(0, len(xy_all) - 1, steps=self.m_max, device=ref.device).long()
                xy_all = xy_all.index_select(0, idx)
                rids_all = rids_all.index_select(0, idx)
                w_all = w_all.index_select(0, idx)
            self.probe_xy = xy_all.detach()
            self.probe_rids = rids_all.detach()
            self.probe_weights = (w_all / w_all.mean().clamp_min(1e-12)).detach()
        else:
            self.probe_xy = None
            self.probe_rids = None
            self.probe_weights = None

        self._J_f64 = None
        self._L_f64 = None
        self._eff_damping = self.damping

    def _refresh(self, model: BasePINNModel, params: list[torch.nn.Parameter]) -> None:
        if self.probe_xy is None or self.probe_rids is None or self.probe_weights is None or not params:
            self._J_f64 = None
            self._L_f64 = None
            return
        xy_p = self.probe_xy.detach().clone().requires_grad_(True)
        t_p, _ = model.field_batched(xy_p, self.probe_rids)
        grad_xy = gradients(t_p, xy_p)[:, :2]
        z_flat = (grad_xy * self.probe_weights).reshape(-1)
        k_rows = int(z_flat.numel())
        if k_rows == 0:
            self._J_f64 = None
            self._L_f64 = None
            return

        rows: list[torch.Tensor] = []
        for idx in range(k_rows):
            grads = torch.autograd.grad(
                z_flat[idx],
                params,
                retain_graph=(idx < k_rows - 1),
                allow_unused=True,
            )
            flat_row = torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g.detach()).reshape(-1)
                    for p, g in zip(params, grads)
                ]
            )
            rows.append(flat_row.to(torch.float64))

        jac = torch.stack(rows, dim=0)
        if not bool(torch.isfinite(jac).all()):
            self._J_f64 = None
            self._L_f64 = None
            return

        gram = jac @ jac.transpose(0, 1)
        trace_mean = float(torch.trace(gram).clamp_min(0.0)) / max(k_rows, 1)
        eff_lam = max(self.damping, 0.05 * trace_mean, 1e-8)
        mat = gram + eff_lam * torch.eye(k_rows, dtype=torch.float64, device=jac.device)
        try:
            chol = torch.linalg.cholesky(mat)
        except RuntimeError:
            mat = gram + max(eff_lam * 10.0, 1e-4) * torch.eye(k_rows, dtype=torch.float64, device=jac.device)
            try:
                chol = torch.linalg.cholesky(mat)
                eff_lam = max(eff_lam * 10.0, 1e-4)
            except RuntimeError:
                self._J_f64 = None
                self._L_f64 = None
                return
        self._J_f64 = jac
        self._L_f64 = chol
        self._eff_damping = eff_lam

    def precondition(self, model: BasePINNModel, params: list[torch.nn.Parameter], step: int) -> None:
        if not params or self.probe_xy is None:
            return
        if self._L_f64 is None or (step % self.update_every == 0):
            try:
                self._refresh(model, params)
            except Exception:
                self._J_f64 = None
                self._L_f64 = None
                return
        if self._J_f64 is None or self._L_f64 is None:
            return

        g_vec = torch.cat(
            [(p.grad.detach() if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]
        ).to(torch.float64)
        if not bool(torch.isfinite(g_vec).all()):
            return
        g_norm = float(g_vec.norm())
        if g_norm <= 1e-18:
            return

        jg = torch.mv(self._J_f64, g_vec).unsqueeze(1)
        solved = torch.cholesky_solve(jg, self._L_f64).squeeze(1)
        d_vec = (g_vec - torch.mv(self._J_f64.transpose(0, 1), solved)) / self._eff_damping
        if not bool(torch.isfinite(d_vec).all()):
            return
        d_norm = float(d_vec.norm())
        if d_norm <= 1e-18:
            return
        d_vec = d_vec * min(g_norm / d_norm, 1.0)

        d_norm_limited = float(d_vec.norm())
        if d_norm_limited > 1e-18:
            cosine = float(torch.dot(g_vec, d_vec) / (g_norm * d_norm_limited))
            if cosine <= 0.0:
                d_vec = g_vec.clone()
            elif cosine < 0.5:
                d_vec = 0.5 * g_vec + 0.5 * d_vec

        offset = 0
        for p in params:
            n_el = p.numel()
            if p.grad is not None:
                p.grad.copy_(d_vec[offset : offset + n_el].view_as(p).to(dtype=p.grad.dtype))
            offset += n_el


def _build_first_order_optimizer(name: str, parameters: Any, lr: float, weight_decay: float) -> Any:
    """Construye el optimizador de primer orden solicitado sin alterar la fase L-BFGS."""
    key = str(name).strip().lower()
    params = [p for p in parameters if p.requires_grad]
    if key in ("adam", "adamw", "nadam", "muon", "engd", "adam_engd"):
        if key in ("adam", "engd", "adam_engd"):
            return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        if key == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        if key == "nadam":
            return torch.optim.NAdam(params, lr=lr, weight_decay=weight_decay)
        return _MuonWithAdamWFallback(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(
        "first_order_optimizer debe ser uno de: Adam, AdamW, NAdam, Muon, ENGD."
    )


def _build_lr_scheduler(name: str, optimizer: Any, adam_steps: int, lr: float) -> Any:
    """Construye el plan de tasa constante o coseno para Adam y variantes."""
    key = str(name).strip().lower()
    if key in ("constant", "fixed", "none"):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _step: 1.0)
    if key in ("cosine", "cosineannealing"):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(int(adam_steps), 1),
            eta_min=float(lr) * 1e-2,
        )
    raise ValueError("lr_scheduler debe ser 'constant' o 'cosine'.")


def _to_json_safe(value: Any) -> Any:
    """Convierte recursivamente objetos ``Path`` y estructuras anidadas a tipos JSON."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    return value


def _tree_is_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_tree_is_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_tree_is_finite(v) for v in value)
    if isinstance(value, np.ndarray):
        return (not np.issubdtype(value.dtype, np.number)) or bool(np.isfinite(value).all())
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return bool(np.isfinite(value))
    return True


def _save_collocation(path: Path, objective: PhysicsObjective) -> None:
    tmp = path.with_name("collocation.tmp.npz")
    arrays: dict[str, np.ndarray] = {f"interior_{rid}": pts.detach().cpu().numpy() for rid, pts in objective.interior.items()}
    arrays.update({f"interface_{idx}": entry[1].detach().cpu().numpy() for idx, entry in enumerate(objective.faces)})
    arrays.update({f"interface_right_{idx}": entry[3].detach().cpu().numpy() for idx, entry in enumerate(objective.faces)})
    arrays.update({f"boundary_{idx}": xy.detach().cpu().numpy() for idx, (_, xy, _) in enumerate(objective.pieces)})
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    atomic_replace(tmp, path)


class PINNTrainer:
    """Orquestador de entrenamiento, optimización híbrida, transferencia y persistencia."""

    def __init__(self, config: TrainConfig | None = None, criteria: dict[str, float] = CRITERIA_STANDARD) -> None:
        self.config = config or TrainConfig()
        self.criteria = dict(criteria)

    @staticmethod
    def _row(step: int, phase: str, total: torch.Tensor, parts: dict[str, torch.Tensor], lr: float) -> dict[str, Any]:
        return {
            "step": int(step),
            "phase": phase,
            "total": float(total.detach()),
            "lr": float(lr),
            **{k: float(v.detach()) for k, v in parts.items()},
        }

    def _fit_loop(
        self,
        model: BasePINNModel,
        objective: PhysicsObjective,
        device: torch.device,
        cfg: TrainConfig,
        on_log: Callable[[dict[str, Any], BasePINNModel], None] | None = None,
        on_checkpoint: Callable[[dict[str, Any], BasePINNModel, dict[str, Any]], None] | None = None,
        resume_state: dict[str, Any] | None = None,
        accuracy_stop: AccuracyStop | None = None,
        divergence_guard: DivergenceGuard | None = None,
        adam_switch: AdamStagnationSwitch | None = None,
        lbfgs_dtype: torch.dtype | None = None,
        val_objective: PhysicsObjective | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        history: list[dict[str, Any]] = copy.deepcopy(resume_state["history"]) if resume_state else []
        best: dict[str, Any] = (
            copy.deepcopy(resume_state["best"])
            if resume_state
            else {"total": float("inf"), "state": None, "step": -1}
        )
        stopped = False
        diverged = False

        def keep(total: torch.Tensor | float, step: int) -> None:
            val = float(total.detach()) if isinstance(total, torch.Tensor) else float(total)
            if np.isfinite(val) and val < best["total"]:
                best.update(total=val, state=cpu_state(model.state_dict()), step=int(step))

        optimizer = _build_first_order_optimizer(
            cfg.first_order_optimizer,
            model.parameters(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
        )
        scheduler = _build_lr_scheduler(
            cfg.lr_scheduler,
            optimizer,
            adam_steps=int(cfg.adam_steps),
            lr=float(cfg.lr),
        )
        use_engd = bool(cfg.engd_preconditioner) or str(cfg.first_order_optimizer).strip().lower() in ("engd", "adam_engd")
        trainable_adam_params = [p for p in model.parameters() if p.requires_grad]
        engd = (
            _EnergyNaturalGradientPreconditioner(
                objective=objective,
                damping=float(cfg.engd_damping),
                probe_points=int(cfg.engd_probe_points),
                update_every=int(cfg.engd_update_every),
            )
            if use_engd
            else None
        )

        def notify(row: dict[str, Any], opt: Any, sched: Any, phase: str, next_step: int) -> None:
            if accuracy_stop is not None:
                accuracy_stop.check(row, model, force=phase == "lbfgs")
            row["optimized_pde"] = float(objective.optimized_pde)
            best["training"] = {
                "model": cpu_state(model.state_dict()),
                "optimizer": cpu_state(opt.state_dict()),
                "scheduler": cpu_state(sched.state_dict()) if sched is not None else None,
                "phase": phase,
                "next_step": int(next_step),
                "completed_updates": int(row["step"]) + 1,
                "device_type": device.type,
                "adam_steps": int(cfg.adam_steps),
                "lbfgs_steps": int(cfg.lbfgs_steps),
                "best": cpu_state({"total": best["total"], "state": best["state"], "step": best["step"]}),
                "history": copy.deepcopy(history),
                "rng": cpu_state(DeviceManager.capture_rng(device)),
                "objective": cpu_state(objective.state_dict()),
            }
            if on_checkpoint is not None:
                on_checkpoint(row, model, best)
            if on_log is not None:
                on_log(row, model)

        adam_start = 0
        if resume_state is not None:
            model.load_state_dict(resume_state["model"])
            objective.load_state_dict(resume_state["objective"])
            if engd is not None:
                engd.refresh_probe_points()
            DeviceManager.restore_rng(resume_state["rng"])
            if resume_state["phase"] == "adam":
                optimizer.load_state_dict(resume_state["optimizer"])
                if resume_state.get("scheduler"):
                    scheduler.load_state_dict(resume_state["scheduler"])
                    if hasattr(scheduler, "T_max") and int(cfg.adam_steps) > int(getattr(scheduler, "T_max", 0)):
                        scheduler.T_max = max(int(cfg.adam_steps), 1)
                        if hasattr(scheduler, "_get_closed_form_lr"):
                            for pg, lr_val in zip(optimizer.param_groups, scheduler._get_closed_form_lr()):
                                pg["lr"] = lr_val
                adam_start = int(resume_state["next_step"])
            else:
                adam_start = int(cfg.adam_steps)
            best["training"] = cpu_state(resume_state)

        elapsed_phases = {"adam": 0.0, "lbfgs": 0.0}
        DeviceManager.synchronize(device)
        t0 = time.perf_counter()

        active_stage = None
        stages = int(cfg.point_schedule_stages)
        stage_interval = max((int(cfg.adam_steps) + stages - 1) // stages, 1) if stages else 1
        check_every_adam, check_every_lbfgs = (
            divergence_guard.resolve_check_every(device.type)
            if divergence_guard is not None
            else (None, None)
        )
        log_every = max(int(cfg.log_every), 1)
        last_adam_step = int(cfg.adam_steps) - 1
        n_intra = _resolve_intra_case_workers(
            cfg.intra_case_workers, device, objective.problem, len(objective._int_xy)
        )
        use_compiled = _resolve_compile_model(cfg.compile_model, device, int(cfg.adam_steps))
        pool_cm = (
            ThreadPoolExecutor(max_workers=n_intra + 1)
            if n_intra > 1
            else nullcontext(None)
        )

        with _cpu_thread_scope(
            device, n_intra, model.width, cfg.intra_case_workers == "auto"
        ), compiled_bmm_scope(use_compiled), pool_cm as intra_executor:
            objective._parallel_executor = intra_executor
            try:
                for step in range(adam_start, int(cfg.adam_steps)):
                    if cfg.resample_every and step > 0 and step % int(cfg.resample_every) == 0:
                        objective.resample()
                        if engd is not None:
                            engd.refresh_probe_points()
                        best.update(total=float("inf"), state=None, step=-1)
                        if divergence_guard is not None:
                            divergence_guard.notify_resample()
                        if adam_switch is not None:
                            adam_switch.notify_resample()
                    if stages:
                        p_stage = min(step // stage_interval, stages - 1)
                        if p_stage != active_stage:
                            frac = cfg.point_schedule_start + (1.0 - cfg.point_schedule_start) * p_stage / (stages - 1)
                            objective.set_point_fraction(frac)
                            active_stage = p_stage
                    is_log_step = (step % log_every == 0) or (step == last_adam_step)
                    is_extra_check = (
                        divergence_guard is not None
                        and check_every_adam is not None
                        and not is_log_step
                        and (step % check_every_adam == 0)
                    )
                    optimizer.zero_grad(set_to_none=True)
                    if intra_executor is not None:
                        total, parts, _ = objective.compute_and_backward_parallel(intra_executor, n_intra)
                    else:
                        total, parts, _ = objective()
                    if is_extra_check and divergence_guard is not None:
                        total_val = float(total.detach())
                        if divergence_guard.check_step(step, "adam", total_val):
                            if np.isfinite(total_val):
                                row = self._row(step, "adam", total, parts, optimizer.param_groups[0]["lr"])
                                history.append(row)
                                notify(row, optimizer, scheduler, "adam", step + 1)
                            diverged = True
                            break
                    if intra_executor is None:
                        total.backward()
                    if engd is not None:
                        engd.precondition(model, trainable_adam_params, step)
                    if divergence_guard is not None and (is_log_step or is_extra_check):
                        if divergence_guard.check_gradients(step, "adam", model):
                            diverged = True
                            break
                    optimizer.step()
                    scheduler.step()
                    objective.update_attention()

                    if is_log_step:
                        total_e, parts_e, _ = objective()
                        row = self._row(step, "adam", total_e, parts_e, optimizer.param_groups[0]["lr"])
                        total_e_val = row["total"]
                        if not np.isfinite(total_e_val):
                            if divergence_guard is not None:
                                divergence_guard.check_step(step, "adam", total_e_val)
                                diverged = True
                                break
                            raise FloatingPointError(f"La pérdida de Adam divergió en el paso {step}.")
                        keep(total_e_val, step)
                        history.append(row)
                        notify(row, optimizer, scheduler, "adam", step + 1)
                        if divergence_guard is not None and divergence_guard.check_adam_log(step, total_e_val):
                            diverged = True
                            break
                        if accuracy_stop is not None and accuracy_stop.triggered:
                            best["stopped_state"] = cpu_state(model.state_dict())
                            best["stopped_step"] = step
                            stopped = True
                            break
                        if (
                            adam_switch is not None
                            and cfg.attention is None
                            and step < last_adam_step
                            and adam_switch.check_adam_log(step, total_e_val)
                        ):
                            break

                DeviceManager.synchronize(device)
                elapsed_phases["adam"] = time.perf_counter() - t0

                if int(cfg.lbfgs_steps) > 0 and not stopped and not diverged and cfg.attention is None:
                    DeviceManager.synchronize(device)
                    t1 = time.perf_counter()
                    objective.set_point_fraction(1.0)
                    continuing_lbfgs = resume_state is not None and resume_state["phase"] == "lbfgs"
                    if best["state"] is not None and not continuing_lbfgs:
                        model.load_state_dict(best["state"])
                    if lbfgs_dtype is not None:
                        cur_dtype = next(model.parameters()).dtype
                        if lbfgs_dtype != cur_dtype:
                            model.to(device=device, dtype=lbfgs_dtype)
                            objective.to_dtype(lbfgs_dtype)
                            if val_objective is not None:
                                val_objective.to_dtype(lbfgs_dtype)
                            if best["state"] is not None:
                                best["state"] = {
                                    k: (v.to(dtype=lbfgs_dtype) if torch.is_floating_point(v) else v)
                                    for k, v in best["state"].items()
                                }
                    trainable_params = [p for p in model.parameters() if p.requires_grad]
                    lbfgs = torch.optim.LBFGS(
                        trainable_params,
                        lr=1.0,
                        max_iter=int(cfg.lbfgs_iterations),
                        history_size=50,
                        line_search_fn="strong_wolfe",
                    )
                    lbfgs_start = int(resume_state["next_step"]) if continuing_lbfgs and resume_state else 0
                    if continuing_lbfgs and resume_state is not None:
                        lbfgs.load_state_dict(resume_state["optimizer"])
                    if best["state"] is None:
                        init_tot, _, _ = objective()
                        keep(float(init_tot.detach()), int(cfg.adam_steps))
                    best_lbfgs_val = float("inf")
                    if val_objective is not None:
                        v0_tot, _, _ = val_objective()
                        v0_val = float(v0_tot.detach())
                        if np.isfinite(v0_val):
                            best_lbfgs_val = v0_val

                    def closure() -> torch.Tensor:
                        lbfgs.zero_grad()
                        if intra_executor is not None:
                            tot, _, _ = objective.compute_and_backward_parallel(intra_executor, n_intra)
                        else:
                            tot, _, _ = objective()
                            tot.backward()
                        return tot

                    lbfgs_log_every = (
                        max(int(cfg.lbfgs_log_every), 1)
                        if cfg.lbfgs_log_every is not None
                        else max(int(cfg.log_every) // 20, 1)
                    )
                    last_lbfgs_step = int(cfg.lbfgs_steps) - 1
                    for step in range(lbfgs_start, int(cfg.lbfgs_steps)):
                        try:
                            lbfgs.step(closure)
                        except (FloatingPointError, RuntimeError):
                            break
                        is_lbfgs_log = (step % lbfgs_log_every == 0) or (step == last_lbfgs_step)
                        is_lbfgs_extra_check = (
                            divergence_guard is not None
                            and check_every_lbfgs is not None
                            and not is_lbfgs_log
                            and (step % check_every_lbfgs == 0)
                        )
                        if is_lbfgs_log or is_lbfgs_extra_check:
                            total_e, parts_e, _ = objective()
                            g_step = int(cfg.adam_steps) + step
                            total_e_val = float(total_e.detach())
                            if not np.isfinite(total_e_val):
                                if divergence_guard is not None:
                                    divergence_guard.check_step(g_step, "lbfgs", total_e_val)
                                    diverged = True
                                break
                            if is_lbfgs_log:
                                val_ok = True
                                val_abort = False
                                if val_objective is not None:
                                    v_cur_t, _, _ = val_objective()
                                    v_cur = float(v_cur_t.detach())
                                    if not np.isfinite(v_cur):
                                        val_ok = False
                                        val_abort = True
                                    elif v_cur < best_lbfgs_val:
                                        best_lbfgs_val = v_cur
                                    elif np.isfinite(best_lbfgs_val) and v_cur > max(4.0 * best_lbfgs_val, best_lbfgs_val + 2.0):
                                        val_ok = False
                                        if v_cur > max(12.0 * best_lbfgs_val, best_lbfgs_val + 10.0):
                                            val_abort = True
                                if val_ok:
                                    keep(total_e_val, g_step)
                                row = self._row(g_step, "lbfgs", total_e, parts_e, 1.0)
                                history.append(row)
                                notify(row, lbfgs, None, "lbfgs", step + 1)
                                if val_abort:
                                    if best["state"] is not None:
                                        model.load_state_dict(best["state"])
                                    break
                                if divergence_guard is not None:
                                    action = divergence_guard.check_lbfgs_log(g_step, total_e_val)
                                    if action == "diverged":
                                        diverged = True
                                        break
                                    if action == "plateau":
                                        break
                                if accuracy_stop is not None and accuracy_stop.triggered:
                                    best["stopped_state"] = cpu_state(model.state_dict())
                                    best["stopped_step"] = g_step
                                    break
                            elif divergence_guard is not None and divergence_guard.check_step(g_step, "lbfgs", total_e_val):
                                diverged = True
                                break
                    DeviceManager.synchronize(device)
                    elapsed_phases["lbfgs"] = time.perf_counter() - t1
            finally:
                objective._parallel_executor = None

        if "stopped_state" in best:
            model.load_state_dict(best["stopped_state"])
        elif best["state"] is not None:
            model.load_state_dict(best["state"])
        best["phase_elapsed_s"] = elapsed_phases
        best["diverged"] = diverged
        return history, best

    def train(
        self,
        problem_source: str | Path | dict[str, Any] | ThermalProblem2D,
        architecture: str,
        output_dir: str | Path,
        reference: np.ndarray | None = None,
        reference_label: str = "supplied",
        on_log: Callable[[dict[str, Any], BasePINNModel], None] | None = None,
        overwrite: bool = False,
    ) -> SolutionArtifact:
        """Ejecuta un entrenamiento completo y devuelve su ``SolutionArtifact`` persistido."""
        import pinn_thermal.models  # noqa: F401 - registra todas las arquitecturas

        cfg = copy.deepcopy(self.config)
        if cfg.attention and cfg.lbfgs_steps > 0:
            raise ValueError("L-BFGS requiere pesos de pérdida fijos; configure lbfgs_steps=0 al usar RBA/SA.")
        if cfg.focused and not cfg.resample_every:
            raise ValueError("El muestreo focalizado requiere resample_every > 0.")
        if cfg.focus_criterion not in FOCUS_CRITERIA:
            raise ValueError(f"focus_criterion debe ser uno de {FOCUS_CRITERIA}.")
        if not np.isfinite(float(cfg.corner_attenuation_beta)) or float(cfg.corner_attenuation_beta) < 0.0:
            raise ValueError("corner_attenuation_beta debe ser finito y >= 0.0.")
        if not np.isfinite(float(cfg.multigrid_coarse_fraction)) or not (0.0 < float(cfg.multigrid_coarse_fraction) < 1.0):
            raise ValueError("multigrid_coarse_fraction debe estar en (0, 1).")

        out = Path(output_dir)
        if out.exists() and any(out.iterdir()) and not overwrite:
            raise FileExistsError(f"El directorio de salida ya existe y no está vacío: {out}.")

        started = time.perf_counter()
        problem = load_problem(problem_source)
        device = DeviceManager.resolve(cfg.device)
        dtype = DeviceManager.resolve_dtype(device, cfg.dtype, allow_fallback=True)
        dtype_name = "float64" if dtype == torch.float64 else "float32"
        lbfgs_torch_dtype = (
            DeviceManager.resolve_dtype(device, cfg.lbfgs_dtype, allow_fallback=True)
            if cfg.lbfgs_dtype
            else dtype
        )
        lbfgs_dtype_name = (
            ("float64" if lbfgs_torch_dtype == torch.float64 else "float32")
            if cfg.lbfgs_dtype
            else None
        )
        DeviceManager.seed_all(cfg.init_seed, device)

        out.mkdir(parents=True, exist_ok=True)
        val_seed = (int(cfg.sampling_seed) + 1_000_003) % (2 ** 32)
        seeds = {"init": int(cfg.init_seed), "sampling": int(cfg.sampling_seed), "validation": val_seed}

        # Construcción del modelo base
        base_model = ModelRegistry.build(
            problem=problem,
            architecture=architecture,
            width=int(cfg.width),
            depth=int(cfg.depth),
            activation=cfg.activation,
            input_normalization=cfg.input_normalization,
            grid_nx=int(cfg.fbpinn_grid_nx),
            grid_ny=int(cfg.fbpinn_grid_ny),
            overlap=float(cfg.fbpinn_overlap),
            trench_zoom=bool(cfg.fbpinn_trench_zoom),
            trace_parameterization=cfg.trace_parameterization,
            soil_envelope_gain=float(cfg.soil_envelope_gain),
        ).to(device=device, dtype=dtype)

        transfer_report: dict[str, Any] | None = None
        resume_state: dict[str, Any] | None = None
        model: BasePINNModel = base_model
        chain_meta: dict[str, Any] | None = None

        # Ruta 1: Reanudación exacta
        if cfg.resume_from is not None:
            if cfg.warm_start_from is not None or cfg.chain_from is not None:
                raise ValueError("Use solo una ruta a la vez: resume_from, warm_start_from o chain_from.")
            src_art = SolutionArtifact.load(cfg.resume_from, device=device, selection="latest")
            if src_art.training_state is None or "optimizer" not in src_art.training_state:
                raise ValueError("El checkpoint indicado no contiene estado completo para reanudación exacta.")
            if src_art.problem.physics_sha256 != problem.physics_sha256:
                raise ValueError("La reanudación exacta exige exactamente la misma física (physics_sha256).")
            resume_state = src_art.training_state
            if src_art.model is not None:
                resume_dtype = lbfgs_torch_dtype if resume_state.get("phase") == "lbfgs" else dtype
                model = src_art.model.to(device=device, dtype=resume_dtype)
            if src_art.specification.get("chain") is not None:
                chain_meta = copy.deepcopy(src_art.specification["chain"])
            transfer_report = {"method": "exact_resume", "source": str(cfg.resume_from)}

        # Ruta 2: Transferencia de pesos o transferencia funcional automática/explícita
        elif cfg.warm_start_from is not None:
            if cfg.chain_from is not None:
                raise ValueError("No combine warm_start_from y chain_from en la misma ejecución.")
            src_art = SolutionArtifact.load(cfg.warm_start_from, device=device, selection="inference")
            mode = cfg.transfer_mode
            if mode == "auto":
                comp = CompatibilityChecker.check(src_art, model)
                if comp.compatible:
                    transfer_report = WeightTransfer.apply(src_art, model)
                else:
                    transfer_report = FunctionalTransfer.apply(
                        src_art, model, method="pretrain", steps=int(cfg.transfer_steps), lr=float(cfg.lr), seed=int(cfg.sampling_seed)
                    )
                    transfer_report["compatibility"] = comp.to_dict()
            elif mode == "weights":
                transfer_report = WeightTransfer.apply(src_art, model)
            elif mode.startswith("functional_"):
                sub_method = mode.replace("functional_", "", 1)
                transfer_report = FunctionalTransfer.apply(
                    src_art, model, method=sub_method, steps=int(cfg.transfer_steps), lr=float(cfg.lr), seed=int(cfg.sampling_seed)
                )
            else:
                raise ValueError(f"transfer_mode inválido: {mode!r}.")

        # Ruta 3: Encadenamiento directo (modelo previo como campo base residual o característica)
        elif cfg.chain_from is not None:
            src_art = SolutionArtifact.load(cfg.chain_from, device=device, selection="inference")
            model = ChainedPINN(
                source_artifact=src_art,
                target_model=base_model,
                chain_mode=cfg.chain_mode,
                freeze_source=cfg.freeze_chain_source,
            ).to(device=device, dtype=dtype)
            chain_meta = {
                "base_architecture": architecture,
                "chain_mode": cfg.chain_mode,
                "freeze_source": bool(cfg.freeze_chain_source),
                "source_specification": copy.deepcopy(src_art.specification),
            }
            transfer_report = {
                "method": "chain",
                "chain_mode": cfg.chain_mode,
                "source_id": src_art.id,
                "source_architecture": src_art.architecture,
            }

        # Ruta 3b: Multigrid de 2 niveles (campo grueso -> corrección fina vía ChainedPINN)
        elif bool(cfg.multigrid_2level) and int(cfg.adam_steps) >= 40:
            coarse_adam_steps = max(20, int(round(float(cfg.adam_steps) * float(cfg.multigrid_coarse_fraction))))
            coarse_adam_steps = min(coarse_adam_steps, max(20, int(cfg.adam_steps) - 20))
            base_pts = dict(DEFAULT_POINTS, **(cfg.points or {}))
            coarse_pts = {
                k: max(64 if k == "n_interior" else 32, int(v) // 2)
                for k, v in base_pts.items()
            }
            coarse_lbfgs = min(10, max(0, int(cfg.lbfgs_steps) // 4)) if cfg.attention is None else 0
            coarse_cfg = copy.deepcopy(cfg)
            coarse_cfg.multigrid_2level = False
            coarse_cfg.adam_steps = coarse_adam_steps
            coarse_cfg.lbfgs_steps = coarse_lbfgs
            coarse_cfg.width = (
                int(cfg.multigrid_coarse_width)
                if cfg.multigrid_coarse_width is not None
                else max(16, int(cfg.width) // 2)
            )
            coarse_cfg.depth = (
                int(cfg.multigrid_coarse_depth)
                if cfg.multigrid_coarse_depth is not None
                else max(2, int(cfg.depth) - 1)
            )
            coarse_cfg.sampling = "uniform"
            coarse_cfg.resample_every = 0
            coarse_cfg.focused = False
            coarse_cfg.points = coarse_pts
            coarse_cfg.full_audit = False
            coarse_cfg.accuracy_stop = None
            coarse_cfg.initializer = None

            coarse_trainer = PINNTrainer(config=coarse_cfg, criteria=self.criteria)
            coarse_art = coarse_trainer.train(
                problem_source=problem,
                architecture=architecture,
                output_dir=out / "multigrid_coarse",
                reference=None,
                overwrite=True,
            )
            if coarse_art.result.get("status") == "completed" and coarse_art.model is not None:
                coarse_src_art = SolutionArtifact(
                    kind="pinn",
                    problem=problem,
                    specification=copy.deepcopy(coarse_art.specification),
                    model=coarse_art.model,
                    result=copy.deepcopy(coarse_art.result),
                    source_dir=out / "multigrid_coarse",
                )
                model = ChainedPINN(
                    source_artifact=coarse_src_art,
                    target_model=base_model,
                    chain_mode=cfg.chain_mode,
                    freeze_source=bool(cfg.freeze_chain_source),
                    warm_init_target=True,
                    residual_scale=0.05,
                ).to(device=device, dtype=dtype)
                chain_meta = {
                    "base_architecture": architecture,
                    "chain_mode": cfg.chain_mode,
                    "freeze_source": bool(cfg.freeze_chain_source),
                    "multigrid_2level": True,
                    "coarse_adam_steps": int(coarse_adam_steps),
                    "coarse_lbfgs_steps": int(coarse_lbfgs),
                    "source_specification": copy.deepcopy(coarse_art.specification),
                }
                transfer_report = {
                    "method": "multigrid_2level",
                    "chain_mode": cfg.chain_mode,
                    "coarse_adam_steps": int(coarse_adam_steps),
                    "coarse_lbfgs_steps": int(coarse_lbfgs),
                    "coarse_width": int(coarse_cfg.width),
                    "coarse_depth": int(coarse_cfg.depth),
                    "coarse_elapsed_s": float(coarse_art.result.get("elapsed_s", 0.0)),
                    "source_architecture": coarse_art.architecture,
                }
                cfg.adam_steps = max(20, int(cfg.adam_steps) - coarse_adam_steps)
            else:
                transfer_report = {
                    "method": "multigrid_2level_fallback",
                    "coarse_status": coarse_art.result.get("status"),
                }

        # Pesos efectivos de pérdida
        eff_weights = dict(DEFAULT_WEIGHTS, **(cfg.weights or {}))
        if getattr(model, "exact_constraints", False):
            kept = ("pde", "interface_flux", "energy") if cfg.exact_energy else ("pde", "interface_flux")
            eff_weights = {k: (eff_weights[k] if k in kept else 0.0) for k in DEFAULT_WEIGHTS}

        points = dict(DEFAULT_POINTS, **(cfg.points or {}))
        config_record = _to_json_safe(asdict(cfg))
        config_record.update(
            {
                "architecture": model.architecture,
                "base_architecture": (
                    chain_meta["base_architecture"] if chain_meta and "base_architecture" in chain_meta else architecture
                ),
                "dtype": dtype_name,
                "lbfgs_dtype": lbfgs_dtype_name,
                "device": str(device),
                "weights": eff_weights,
                "points": points,
                "input_normalization": model.input_normalization,
            }
        )
        specification = build_specification(problem, config_record, seeds, model=model)
        if chain_meta is not None:
            specification["chain"] = chain_meta

        objective = PhysicsObjective(
            model=model,
            seed=int(cfg.sampling_seed),
            sampling=cfg.sampling,
            weights=eff_weights,
            attention=cfg.attention,
            exact_energy=cfg.exact_energy,
            focused=cfg.focused,
            focus_criterion=cfg.focus_criterion,
            focus_surfaces=cfg.focus_surfaces,
            use_cuda_streams=bool(cfg.use_cuda_streams),
            area_quadrature=bool(cfg.area_quadrature),
            corner_attenuation_beta=float(cfg.corner_attenuation_beta),
            dtn_farfield_sides=tuple(cfg.dtn_farfield_sides),
            **points,
        )
        val_objective = PhysicsObjective(
            model=model,
            seed=val_seed,
            weights=eff_weights,
            exact_energy=cfg.exact_energy,
            use_cuda_streams=bool(cfg.use_cuda_streams),
            area_quadrature=bool(cfg.area_quadrature),
            corner_attenuation_beta=float(cfg.corner_attenuation_beta),
            dtn_farfield_sides=tuple(cfg.dtn_farfield_sides),
            **points,
        )

        # Ruta 4: Inicialización discreta RBF-FD o FEM previa al entrenamiento
        init_report: dict[str, Any] | None = None
        if cfg.initializer is not None and resume_state is None:
            if cfg.initializer.startswith("rbf_"):
                from pinn_thermal.models.rbf_init import RBFFDInitializer

                method_name = cfg.initializer.replace("rbf_", "", 1)
                init_report = RBFFDInitializer(**cfg.initializer_settings).apply(
                    model, objective, transfer=method_name, seed=int(cfg.sampling_seed)
                )
            elif cfg.initializer.startswith("fem_"):
                from pinn_thermal.models.rbf_init import FEMInitializer

                method_name = cfg.initializer.replace("fem_", "", 1)
                init_report = FEMInitializer(**cfg.initializer_settings).apply(
                    model, objective, output_dir=out / "fem_init", transfer=method_name
                )
            else:
                raise ValueError(f"Inicializador desconocido: {cfg.initializer!r}.")

        _save_collocation(out / "collocation.npz", objective)
        monitor = AccuracyStop(cfg.accuracy_stop, reference, reference_label) if cfg.accuracy_stop else None
        div_guard = DivergenceGuard(cfg.divergence_stop) if cfg.divergence_stop else None
        adam_switch = (
            AdamStagnationSwitch(cfg.adam_early_switch)
            if (cfg.adam_early_switch and cfg.attention is None)
            else None
        )

        total_planned_steps = max(int(cfg.adam_steps) + (int(cfg.lbfgs_steps) if cfg.attention is None else 0), 1)
        replace_json_atomic(
            out / "progress.json",
            {
                "status": "running",
                "phase": "init",
                "step": 0,
                "completed_steps": 0,
                "adam_steps": int(cfg.adam_steps),
                "lbfgs_steps": int(cfg.lbfgs_steps) if cfg.attention is None else 0,
                "total_steps": total_planned_steps,
                "pct": 0.0,
                "loss_total": None,
                "elapsed_s": 0.0,
            },
        )

        best_val = {"loss": float("inf"), "step": None}
        last_val_step: int | None = None

        def on_ckpt(row: dict[str, Any], cur_model: BasePINNModel, best_state: dict[str, Any]) -> None:
            nonlocal last_val_step
            if last_val_step is None or int(row["step"]) - last_val_step >= int(cfg.validation_every):
                v_tot, _, _ = val_objective()
                v_loss = float(v_tot.detach())
                row["validation_loss"] = v_loss
                last_val_step = int(row["step"])
                if np.isfinite(v_loss) and v_loss < best_val["loss"]:
                    best_val.update(loss=v_loss, step=int(row["step"]))
            completed_steps = min(int(row["step"]) + 1, total_planned_steps)
            pct = 100.0 * completed_steps / total_planned_steps
            replace_json_atomic(
                out / "progress.json",
                {
                    "status": "running",
                    "phase": row["phase"],
                    "step": int(row["step"]),
                    "completed_steps": completed_steps,
                    "adam_steps": int(cfg.adam_steps),
                    "lbfgs_steps": int(cfg.lbfgs_steps) if cfg.attention is None else 0,
                    "total_steps": total_planned_steps,
                    "pct": round(pct, 2),
                    "loss_total": float(row["total"]),
                    "elapsed_s": round(time.perf_counter() - started, 2),
                    "best_validation": best_val,
                },
            )

        status = "completed"
        error_info: dict[str, Any] | None = None
        history: list[dict[str, Any]] = []
        best: dict[str, Any] = {}
        report: dict[str, Any] = {}
        arrays: dict[str, np.ndarray] = {}

        try:
            history, best = self._fit_loop(
                model=model,
                objective=objective,
                device=device,
                cfg=cfg,
                on_log=on_log,
                on_checkpoint=on_ckpt,
                resume_state=resume_state,
                accuracy_stop=monitor,
                divergence_guard=div_guard,
                adam_switch=adam_switch,
                lbfgs_dtype=lbfgs_torch_dtype,
                val_objective=val_objective,
            )
            if best.get("diverged") and div_guard is not None and div_guard.triggered:
                status = "diverged"
                error_info = {
                    "type": "DivergenceDetected",
                    "reason": div_guard.reason,
                    "message": div_guard.message,
                    "step": div_guard.step,
                    "phase": div_guard.phase,
                }
                if best.get("state") is not None:
                    try:
                        cand_report, cand_arrays = evaluate_model(
                            model,
                            reference=reference,
                            reference_label=reference_label,
                            include_audit=cfg.full_audit,
                            criteria=self.criteria,
                        )
                        if _tree_is_finite(cand_report) and _tree_is_finite(cand_arrays):
                            report, arrays = cand_report, cand_arrays
                    except Exception:
                        report, arrays = {}, {}
            else:
                report, arrays = evaluate_model(
                    model, reference=reference, reference_label=reference_label, include_audit=cfg.full_audit, criteria=self.criteria
                )
                if not (_tree_is_finite(report) and _tree_is_finite(arrays)):
                    raise FloatingPointError("La evaluación final produjo métricas o temperaturas no finitas.")
        except Exception as exc:
            status = "failed"
            error_info = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
            write_json_atomic(out / "failure.json", {"error": error_info, "history": history, "config": config_record})

        final_dtype_name = "float64" if next(model.parameters()).dtype == torch.float64 else "float32"
        if final_dtype_name != dtype_name:
            config_record["final_dtype"] = final_dtype_name
            specification["config"]["final_dtype"] = final_dtype_name
        total_loss = float(best["total"]) if best.get("state") is not None else float("nan")
        result: dict[str, Any] = {
            "format": ARTIFACT_FORMAT,
            "case": problem.id,
            "architecture": model.architecture,
            "model_kind": model.model_kind,
            "parameters": model.parameter_count(),
            "device": str(device),
            "hardware": host_hardware(
                cores_used=int(getattr(cfg, "cpu_threads", 1) or 1) if str(device) == "cpu" else None,
                workers=1,
                device=str(device),
            ),
            "dtype": final_dtype_name,
            "status": status,
            "config": config_record,
            "seeds": seeds,
            "physics_sha256": problem.physics_sha256,
            "fem_labels_used": 0,
            "reference_used_in_loss": False,
            "best_step": int(best.get("step", -1)),
            "best_loss": total_loss,
            "best_validation": best_val,
            "training_elapsed_s": best.get("phase_elapsed_s", {}),
            "elapsed_s": time.perf_counter() - started,
            "transfer_report": transfer_report,
            "initializer_report": init_report,
            "evaluation": report,
            "history": history,
            "error": error_info,
            "study": cfg.study,
        }
        if objective.attention is not None:
            try:
                result["attention_weights"] = objective.attention.summary()
            except Exception as exc:
                if status == "completed":
                    raise
                result["attention_weights_error"] = f"{type(exc).__name__}: {exc}"
        if monitor is not None:
            result["accuracy_stop"] = monitor.summary()
        if div_guard is not None:
            result["divergence_stop"] = div_guard.summary()
        if adam_switch is not None:
            result["adam_early_switch"] = adam_switch.summary()

        artifact = SolutionArtifact(
            kind="pinn",
            problem=problem,
            specification=specification,
            result=result,
            model=model,
            training_state=best.get("training"),
            source_dir=out,
        )
        artifact.save(out, training_state=best.get("training"), evaluation_arrays=arrays or None)
        write_manifest(
            out,
            build_manifest(
                kind="pinn_training_run",
                command=sys.argv,
                seeds=seeds,
                extra={"case": problem.id, "architecture": model.architecture, "status": status, "physics_sha256": problem.physics_sha256},
            ),
            with_sources=False,
        )
        final_step = int(history[-1]["step"]) if history else -1
        if status == "diverged" and div_guard is not None and div_guard.step is not None:
            final_step = max(final_step, int(div_guard.step))
        final_completed = total_planned_steps if status == "completed" else min(max(final_step + 1, 0), total_planned_steps)
        final_prog = {
            "status": status,
            "phase": "done" if status == "completed" else status,
            "step": final_step,
            "completed_steps": final_completed,
            "adam_steps": int(cfg.adam_steps),
            "lbfgs_steps": int(cfg.lbfgs_steps) if cfg.attention is None else 0,
            "total_steps": total_planned_steps,
            "pct": 100.0 if status == "completed" else round(100.0 * final_completed / total_planned_steps, 2),
            "loss_total": total_loss if np.isfinite(total_loss) else None,
            "elapsed_s": round(time.perf_counter() - started, 2),
        }
        if status == "diverged" and div_guard is not None:
            final_prog["reason"] = div_guard.reason
        replace_json_atomic(out / "progress.json", final_prog)
        return artifact
