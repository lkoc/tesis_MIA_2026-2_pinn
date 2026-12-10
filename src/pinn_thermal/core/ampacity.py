"""Cálculo acoplado electrotérmico y búsqueda acotada de ampacidad (corriente límite).

Implementa la formulación descrita en la tesis para conductores con resistencia DC
dependiente de la temperatura:
    R(T) = R_20 * (1 + alpha_20 * (T_media - 20))

1. **Acoplamiento de punto fijo relajado** para una corriente fija ``I``:
   Actualiza la temperatura media del conductor con relajación ``0.5 * T_prev + 0.5 * T_new``
   hasta satisfacer tolerancia térmica (``< 0.001 K``) y relativa de potencia (``< 1e-4``).
2. **Encerramiento y bisección acotada** de la corriente máxima ``I_max`` tal que
   ``T_max(I_max) = T_lim`` dentro de ``|T_max - T_lim| <= 0.05 K`` y ``(I_U - I_L) / I_U <= 1e-3``.

El solucionador acepta cualquier función evaluadora ``field_solver(power_W_m)``, o bien
las fachadas de alto nivel :meth:`AmpacitySolver.solve_with_pinn` y
:meth:`AmpacitySolver.solve_with_fem`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np


@dataclass
class AmpacityResult:
    """Resultado completo y trazable de una búsqueda acotada de ampacidad."""

    converged: bool
    I_lower_A: float
    I_upper_A: float
    I_mid_A: float
    Tmax_at_mid_C: float
    T_limit_C: float
    bisection_steps: int
    total_solves: int
    reason: str
    trace: list[dict[str, float]]
    power_W_m: float = 0.0
    method: str = "bisection"

    @property
    def peak_temperature_C(self) -> float:
        return self.Tmax_at_mid_C

    @property
    def history(self) -> list[dict[str, float]]:
        return self.trace


class AmpacitySolver:
    """Solucionador desacoplado de punto fijo electrotérmico y bisección de ampacidad."""

    def __init__(
        self,
        R20_ohm_m: float = 1.0e-4,
        alpha20_1_K: float = 0.00393,
        T_limit_C: float = 90.0,
        T_ref_C: float = 20.0,
        relaxation: float = 0.5,
        coupling_tol_K: float = 1e-3,
        source_tol_rel: float = 1e-4,
        max_coupling_iters: int = 100,
        max_bracket_doublings: int = 12,
        max_bisection_steps: int = 60,
        bisection_rel_tol: float = 1e-3,
        bisection_temp_tol_K: float = 0.05,
        target_temp_C: float | None = None,
        max_iters: int | None = None,
        method: str = "bisection",
        fd_rel_step: float = 0.02,
        newton_max_step_ratio: float = 0.5,
        temp_tol_K: float | None = None,
        rel_tol: float | None = None,
    ) -> None:
        method_norm = str(method).strip().lower()
        if method_norm not in ("bisection", "newton"):
            raise ValueError(f"method debe ser 'bisection' o 'newton'; recibido {method!r}.")
        self.R20 = float(R20_ohm_m)
        self.alpha20 = float(alpha20_1_K)
        self.T_limit = float(target_temp_C) if target_temp_C is not None else float(T_limit_C)
        self.T_ref = float(T_ref_C)
        self.relaxation = float(relaxation)
        self.coupling_tol_K = float(coupling_tol_K)
        self.source_tol_rel = float(source_tol_rel)
        self.max_coupling_iters = int(max_coupling_iters)
        self.max_bracket_doublings = int(max_bracket_doublings)
        self.max_bisection_steps = int(max_iters) if max_iters is not None else int(max_bisection_steps)
        self.bisection_rel_tol = float(rel_tol) if rel_tol is not None else float(bisection_rel_tol)
        self.bisection_temp_tol_K = float(temp_tol_K) if temp_tol_K is not None else float(bisection_temp_tol_K)
        self.method = method_norm
        self.fd_rel_step = max(float(fd_rel_step), 1e-4)
        self.newton_max_step_ratio = min(max(float(newton_max_step_ratio), 0.05), 2.0)

    def effective_power_W_m(self, current_A: float, T_mean_C: float) -> float:
        """Calcula las pérdidas Joule lineales [W/m] a temperatura media del conductor."""
        resistance = self.R20 * (1.0 + self.alpha20 * (T_mean_C - self.T_ref))
        if resistance <= 0.0:
            raise ValueError(f"La resistencia efectiva se volvió no positiva ({resistance:.4g} ohm/m).")
        return (float(current_A) ** 2) * resistance

    def solve_coupled_temperature(
        self,
        current_A: float,
        field_solver: Callable[[float], tuple[float, float]],
        initial_T_C: float | None = None,
    ) -> dict[str, Any]:
        """Ejecuta el punto fijo relajado para una corriente fija ``current_A``.

        ``field_solver(power_W_m)`` debe devolver ``(T_max_conductor_C, T_mean_conductor_C)``.
        """
        T_bar = float(self.T_ref if initial_T_C is None else initial_T_C)
        q_prev = self.effective_power_W_m(current_A, T_bar)
        q_scale = max(self.effective_power_W_m(max(current_A, 1.0), self.T_ref), 1e-9)

        t_max = T_bar
        for it in range(1, self.max_coupling_iters + 1):
            t_max, t_mean_new = field_solver(q_prev)
            t_next = (1.0 - self.relaxation) * T_bar + self.relaxation * float(t_mean_new)
            q_next = self.effective_power_W_m(current_A, t_next)
            dT = abs(t_next - T_bar)
            dq_rel = abs(q_next - q_prev) / max(abs(q_next), q_scale)
            T_bar, q_prev = t_next, q_next
            if dT < self.coupling_tol_K and dq_rel < self.source_tol_rel:
                return {
                    "converged": True,
                    "iterations": it,
                    "Tmax_C": float(t_max),
                    "Tmean_C": float(T_bar),
                    "power_W_m": float(q_next),
                }
        return {
            "converged": False,
            "iterations": self.max_coupling_iters,
            "Tmax_C": float(t_max),
            "Tmean_C": float(T_bar),
            "power_W_m": float(q_prev),
        }

    def _find_ampacity_newton(
        self,
        initial_current_A: float,
        field_solver: Callable[[float], tuple[float, float]],
    ) -> AmpacityResult:
        """Calcula ampacidad mediante Newton-Raphson con derivada por diferencias finitas de 1.er orden."""
        if initial_current_A <= 0.0:
            raise ValueError("initial_current_A debe ser positivo.")

        trace: list[dict[str, float]] = []
        solves = 0
        best_I_L: float | None = None
        best_I_U: float | None = None

        def eval_current(curr: float, init_T: float | None = None) -> tuple[float, float, float]:
            nonlocal solves, best_I_L, best_I_U
            solves += 1
            res = self.solve_coupled_temperature(curr, field_solver, initial_T_C=init_T)
            if not res["converged"]:
                raise RuntimeError(f"El acoplamiento electrotérmico no convergió para I={curr:.2f} A.")
            t_max = float(res["Tmax_C"])
            t_mean = float(res["Tmean_C"])
            p_wm = float(res["power_W_m"])
            if t_max <= self.T_limit:
                best_I_L = float(curr) if best_I_L is None else max(best_I_L, float(curr))
            else:
                best_I_U = float(curr) if best_I_U is None else min(best_I_U, float(curr))
            trace.append(
                {
                    "current_A": float(curr),
                    "Tmax_C": t_max,
                    "Tmean_C": t_mean,
                    "power_W_m": p_wm,
                    "dT_dI_K_A": float("nan"),
                    "delta_I_A": float("nan"),
                }
            )
            return t_max, t_mean, p_wm

        def bracket_bounds(curr: float) -> tuple[float, float]:
            lo = best_I_L if best_I_L is not None else float(curr)
            hi = best_I_U if best_I_U is not None else float(curr)
            return lo, hi

        I_prev = max(float(initial_current_A), 1.0)
        T_prev, Tmean_prev, P_prev = eval_current(I_prev)
        if abs(T_prev - self.T_limit) <= self.bisection_temp_tol_K:
            lo, hi = bracket_bounds(I_prev)
            return AmpacityResult(
                True, lo, hi, I_prev, T_prev, self.T_limit, 0, solves,
                "converged_newton_fd", trace, P_prev, method="newton",
            )

        I_cur = I_prev + max(self.fd_rel_step * I_prev, 1.0)
        T_cur, Tmean_cur, P_cur = eval_current(I_cur, init_T=Tmean_prev)
        if abs(T_cur - self.T_limit) <= self.bisection_temp_tol_K:
            lo, hi = bracket_bounds(I_cur)
            return AmpacityResult(
                True, lo, hi, I_cur, T_cur, self.T_limit, 0, solves,
                "converged_newton_fd", trace, P_cur, method="newton",
            )

        for step in range(1, self.max_bisection_steps + 1):
            dI_fd = I_cur - I_prev
            dT_dI = (T_cur - T_prev) / dI_fd if abs(dI_fd) > 1e-9 else float("nan")
            has_bracket = best_I_L is not None and best_I_U is not None and best_I_L < best_I_U

            if math.isfinite(dT_dI) and dT_dI > 1e-9:
                delta_I = -(T_cur - self.T_limit) / dT_dI
                trace[-1]["dT_dI_K_A"] = float(dT_dI)
                trace[-1]["delta_I_A"] = float(delta_I)
                max_step = self.newton_max_step_ratio * max(I_cur, 10.0)
                delta_clamped = max(-max_step, min(max_step, delta_I))
                I_next = max(1.0, 0.25 * I_cur, I_cur + delta_clamped)
                if has_bracket and (I_next <= best_I_L or I_next >= best_I_U):
                    I_next = 0.5 * (best_I_L + best_I_U)
            elif has_bracket:
                I_next = 0.5 * (best_I_L + best_I_U)
            else:
                I_next = I_cur * (0.85 if T_cur > self.T_limit else 1.15)

            T_next, Tmean_next, P_next = eval_current(I_next, init_T=Tmean_cur)
            lo, hi = bracket_bounds(I_next)
            temp_err = abs(T_next - self.T_limit)
            rel_step = abs(I_next - I_cur) / max(I_next, 1e-12)
            if temp_err <= self.bisection_temp_tol_K or (
                rel_step <= self.bisection_rel_tol and temp_err <= max(self.bisection_temp_tol_K, 0.5)
            ):
                return AmpacityResult(
                    True, lo, hi, I_next, T_next, self.T_limit, step, solves,
                    "converged_newton_fd", trace, P_next, method="newton",
                )

            I_prev, T_prev = I_cur, T_cur
            I_cur, T_cur, Tmean_cur, P_cur = I_next, T_next, Tmean_next, P_next

        lo, hi = bracket_bounds(I_cur)
        return AmpacityResult(
            False, lo, hi, I_cur, T_cur, self.T_limit, self.max_bisection_steps, solves,
            "Se alcanzó el máximo de iteraciones Newton-Raphson sin cumplir la tolerancia.",
            trace, P_cur, method="newton",
        )

    def find_ampacity(
        self,
        initial_upper_A: float,
        field_solver: Callable[[float], tuple[float, float]],
        method: str | None = None,
    ) -> AmpacityResult:
        """Encierra el intervalo ``[I_L, I_U]`` y resuelve ampacidad por bisección o Newton-Raphson FD."""
        chosen = self.method if method is None else str(method).strip().lower()
        if chosen == "newton":
            return self._find_ampacity_newton(initial_upper_A, field_solver)
        if chosen != "bisection":
            raise ValueError(f"method debe ser 'bisection' o 'newton'; recibido {chosen!r}.")
        if initial_upper_A <= 0.0:
            raise ValueError("initial_upper_A debe ser positivo.")

        trace: list[dict[str, float]] = []
        solves = 0

        def eval_current(curr: float) -> float:
            nonlocal solves
            solves += 1
            res = self.solve_coupled_temperature(curr, field_solver)
            if not res["converged"]:
                raise RuntimeError(f"El acoplamiento electrotérmico no convergió para I={curr:.2f} A.")
            trace.append(
                {
                    "current_A": float(curr),
                    "Tmax_C": res["Tmax_C"],
                    "Tmean_C": res["Tmean_C"],
                    "power_W_m": res["power_W_m"],
                }
            )
            return float(res["Tmax_C"])

        I_L = 0.0
        T_L = eval_current(I_L)
        if T_L > self.T_limit:
            p0 = trace[-1]["power_W_m"] if trace else 0.0
            return AmpacityResult(False, I_L, I_L, I_L, T_L, self.T_limit, 0, solves, "T(0 A) excede el límite térmico.", trace, p0)

        I_U = float(initial_upper_A)
        T_U = eval_current(I_U)
        for _ in range(self.max_bracket_doublings):
            if T_U > self.T_limit:
                break
            I_L, T_L = I_U, T_U
            I_U *= 2.0
            T_U = eval_current(I_U)
        else:
            pu = trace[-1]["power_W_m"] if trace else 0.0
            return AmpacityResult(
                False, I_L, I_U, I_U, T_U, self.T_limit, 0, solves,
                "No se logró acotar T_max > T_lim tras máximo de duplicaciones.", trace, pu,
            )

        I_M = 0.5 * (I_L + I_U)
        T_M = T_L
        for step in range(1, self.max_bisection_steps + 1):
            I_M = 0.5 * (I_L + I_U)
            T_M = eval_current(I_M)
            if T_M > self.T_limit:
                I_U = I_M
            else:
                I_L = I_M
            if abs(T_M - self.T_limit) <= self.bisection_temp_tol_K and (I_U - I_L) / max(I_U, 1e-12) <= self.bisection_rel_tol:
                pm = trace[-1]["power_W_m"]
                return AmpacityResult(True, I_L, I_U, I_M, T_M, self.T_limit, step, solves, "converged", trace, pm)

        pm = trace[-1]["power_W_m"] if trace else 0.0
        return AmpacityResult(
            False, I_L, I_U, I_M, T_M, self.T_limit, self.max_bisection_steps, solves,
            "Se alcanzó el máximo de bisecciones sin cumplir ambas tolerancias.", trace, pm,
        )

    @staticmethod
    def _conductor_probe_points(problem: Any, per_region: int = 80) -> np.ndarray:
        cond_regs = [r for r in problem.regions if r.shape.shape_type == "disk"]
        if not cond_regs:
            cond_regs = [r for r in problem.regions if r.kind == "conductor"] or [problem.regions[0]]
        blocks = [problem.sample_region_interior(r, per_region, rng=17 + r.id) for r in cond_regs]
        return np.vstack(blocks)

    def solve_with_pinn(
        self,
        problem: Any,
        architecture: str = "CUSPR",
        config: Any | None = None,
        work_dir: str | Path = "ampacity_pinn_runs",
        initial_upper_A: float = 500.0,
    ) -> AmpacityResult:
        """Calcula ampacidad acoplada usando ``PINNTrainer`` como evaluador térmico 2D."""
        from pinn_thermal.core.problem import ThermalProblem2D, load_problem
        from pinn_thermal.core.trainer import PINNTrainer, TrainConfig

        base_prob = load_problem(problem)
        probe_xy = self._conductor_probe_points(base_prob)
        base_cfg = copy.deepcopy(config) if config is not None else TrainConfig(adam_steps=300, lbfgs_steps=20, width=24, depth=3)
        base_cfg.resume_from = None
        base_cfg.chain_from = None
        root = Path(work_dir)
        root.mkdir(parents=True, exist_ok=True)
        prev_dir: Path | None = None
        counter = 0

        def _solve_for_power(power_W_m: float) -> tuple[float, float]:
            nonlocal prev_dir, counter
            counter += 1
            mod_doc = with_conductor_power(base_prob.doc, power_W_m)
            mod_doc["id"] = f"{base_prob.id}_amp_{counter}"
            mod_prob = ThermalProblem2D.from_json(mod_doc)
            run_cfg = copy.deepcopy(base_cfg)
            if prev_dir is not None:
                run_cfg.warm_start_from = str(prev_dir)
                run_cfg.transfer_mode = "auto"
                run_cfg.initializer = None
            out_dir = root / f"eval_{counter:03d}"
            art = PINNTrainer(run_cfg).train(mod_prob, architecture, out_dir, overwrite=True)
            t_vals = art.predict(probe_xy)["T"] if art.model is not None else np.array([], dtype=float)
            ok = (
                art.result.get("status") == "completed"
                and len(t_vals) > 0
                and bool(np.all(np.isfinite(t_vals)))
            )
            if not ok:
                retry_cfg = copy.deepcopy(base_cfg)
                retry_cfg.warm_start_from = None
                retry_cfg.initializer = None
                retry_cfg.adam_steps = max(int(retry_cfg.adam_steps), 40)
                retry_cfg.lbfgs_steps = max(int(retry_cfg.lbfgs_steps), 5)
                out_dir = root / f"eval_{counter:03d}_retry"
                art = PINNTrainer(retry_cfg).train(mod_prob, architecture, out_dir, overwrite=True)
                t_vals = art.predict(probe_xy)["T"] if art.model is not None else np.array([], dtype=float)
                ok = (
                    art.result.get("status") == "completed"
                    and len(t_vals) > 0
                    and bool(np.all(np.isfinite(t_vals)))
                )
            if not ok:
                raise RuntimeError(
                    f"El evaluador PINN de ampacidad no produjo temperaturas finitas "
                    f"(status={art.result.get('status')!r}, power={power_W_m:.3f} W/m)."
                )
            prev_dir = out_dir
            return float(np.max(t_vals)), float(np.mean(t_vals))

        return self.find_ampacity(initial_upper_A=initial_upper_A, field_solver=_solve_for_power)

    def solve_with_fem(
        self,
        problem: Any,
        work_dir: str | Path = "ampacity_fem_runs",
        level: int = 1,
        initial_upper_A: float = 500.0,
    ) -> AmpacityResult:
        """Calcula ampacidad acoplada usando FEniCSx (WSL2/nativo/Docker) como evaluador."""
        from pinn_thermal.core.problem import ThermalProblem2D, load_problem
        from pinn_thermal.fem.runner import FEniCSxAdapter

        base_prob = load_problem(problem)
        probe_xy = self._conductor_probe_points(base_prob)
        adapter = FEniCSxAdapter()
        root = Path(work_dir)
        root.mkdir(parents=True, exist_ok=True)
        counter = 0

        def _solve_for_power(power_W_m: float) -> tuple[float, float]:
            nonlocal counter
            counter += 1
            mod_doc = with_conductor_power(base_prob.doc, power_W_m)
            mod_doc["id"] = f"{base_prob.id}_fem_amp_{counter}"
            mod_prob = ThermalProblem2D.from_json(mod_doc)
            out_dir = root / f"fem_{counter:03d}"
            art = adapter.solve(mod_prob, output_dir=out_dir, level=level, reuse_if_valid=False)
            t_vals = art.predict(probe_xy)["T"]
            return float(np.max(t_vals)), float(np.mean(t_vals))

        return self.find_ampacity(initial_upper_A=initial_upper_A, field_solver=_solve_for_power)


def with_conductor_power(problem_doc: dict[str, Any], power_W_m: float) -> dict[str, Any]:
    """Genera una copia del JSON sustituyendo la fuente volumétrica por ``power_W_m / area`` en conductores."""
    doc = copy.deepcopy(problem_doc)
    for region in doc["regions"]:
        shape = region["shape"]
        is_cond = region.get("kind") == "conductor" or (
            shape["type"] == "disk" and isinstance(region.get("source", 0.0), (int, float)) and float(region.get("source", 0.0) or 0.0) != 0.0
        )
        if is_cond and shape["type"] == "disk":
            area = math.pi * float(shape["radius_m"]) ** 2
            region["source"] = float(power_W_m) / area
    return doc
