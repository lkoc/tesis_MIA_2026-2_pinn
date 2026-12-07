"""Pruebas de selección transparente de dispositivo y paralelismo multi-proceso."""

from __future__ import annotations

import os
from pathlib import Path
import warnings

import torch

from pinn_thermal.core.device import DeviceManager
from pinn_thermal.core.parallel import AdaptiveRunTask, ParallelRunner, RunTask
from pinn_thermal.core.problem import ThermalProblem2D


def test_device_manager_and_dtype_resolution() -> None:
    desc = DeviceManager.describe()
    assert "cpu" in desc["backends"]
    dev = DeviceManager.resolve("cpu")
    assert dev.type == "cpu"
    assert DeviceManager.resolve_dtype(dev, "float32") == torch.float32
    assert DeviceManager.resolve_dtype(dev, "float64") == torch.float64

    # Verifica que torch.dot / Tensor.dot sigan intactos en CPU
    a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    b = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float32)
    assert torch.allclose(a.dot(b), torch.tensor(32.0))
    assert torch.allclose(torch.dot(a, b), torch.tensor(32.0))

    # Verifica captura/restauración determinista RNG
    DeviceManager.seed_all(42, dev)
    snap = DeviceManager.capture_rng(dev)
    r1 = torch.rand(4)
    DeviceManager.restore_rng(snap)
    r2 = torch.rand(4)
    assert torch.allclose(r1, r2)


def test_xpu_native_dot_and_lbfgs_no_cpu_fallback() -> None:
    """Si Intel XPU está disponible, verifica 0 fallbacks a CPU en dot() y LBFGS."""
    info = DeviceManager.available_backends()
    if not info["xpu"]["available"]:
        return

    assert DeviceManager.patch_xpu_ops() is True
    dev = DeviceManager.resolve("xpu")
    prev = os.environ.get("PYTORCH_DEBUG_XPU_FALLBACK")
    os.environ["PYTORCH_DEBUG_XPU_FALLBACK"] = "1"
    try:
        a_cpu = torch.randn(128, dtype=torch.float32)
        b_cpu = torch.randn(128, dtype=torch.float32)
        expected = a_cpu.dot(b_cpu)
        a_xpu = a_cpu.to(dev)
        b_xpu = b_cpu.to(dev)
        out_xpu = torch.empty((), device=dev, dtype=torch.float32)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r1 = a_xpu.dot(b_xpu)
            r2 = torch.dot(a_xpu, b_xpu)
            r3 = torch.dot(a_xpu, b_xpu, out=out_xpu)

            p = torch.nn.Parameter(torch.randn(32, device=dev, dtype=torch.float32))
            opt = torch.optim.LBFGS([p], max_iter=5, history_size=10, line_search_fn="strong_wolfe")

            def closure() -> torch.Tensor:
                opt.zero_grad()
                loss = (p ** 2).sum()
                loss.backward()
                return loss

            opt.step(closure)

        fallback_warnings = [str(w.message) for w in caught if "fallback" in str(w.message).lower() or "falling back" in str(w.message).lower()]
        assert not fallback_warnings, f"Se detectaron fallbacks XPU->CPU inesperados: {fallback_warnings}"
        assert r1.device.type == "xpu" and r2.device.type == "xpu" and r3.device.type == "xpu"
        assert torch.allclose(r1.cpu(), expected, atol=1e-4)
        assert torch.allclose(r2.cpu(), expected, atol=1e-4)
        assert torch.allclose(out_xpu.cpu(), expected, atol=1e-4)
    finally:
        if prev is None:
            os.environ.pop("PYTORCH_DEBUG_XPU_FALLBACK", None)
        else:
            os.environ["PYTORCH_DEBUG_XPU_FALLBACK"] = prev


def test_parallel_runner_executes_spawn_pool(tmp_path: Path, mms_problem: ThermalProblem2D) -> None:
    prob_path = tmp_path / "problem.json"
    from pinn_thermal.core.manifest import write_json_atomic

    write_json_atomic(prob_path, mms_problem.doc)
    tasks = [
        RunTask(
            name="t_m1",
            problem_source=str(prob_path),
            architecture="M1",
            output_dir=str(tmp_path / "out_m1"),
            config_kwargs={"adam_steps": 15, "lbfgs_steps": 0, "width": 12, "depth": 2, "device": "cpu"},
            overwrite=True,
        ),
        RunTask(
            name="t_cuspr",
            problem_source=str(prob_path),
            architecture="CUSPR",
            output_dir=str(tmp_path / "out_cuspr"),
            config_kwargs={"adam_steps": 15, "lbfgs_steps": 0, "width": 12, "depth": 2, "device": "cpu"},
            overwrite=True,
        ),
    ]
    completed: list[str] = []
    results = ParallelRunner(max_workers=2).run(
        tasks,
        on_complete=lambda r: completed.append(r["name"]),
        show_progress=True,
        progress_interval=0.25,
    )
    assert len(results) == 2
    assert set(completed) == {"t_m1", "t_cuspr"}
    assert all(r["status"] == "completed" for r in results)
    assert all(r["device"] == "cpu" for r in results)
    assert all("best_loss" in r for r in results)
    assert (tmp_path / "out_m1" / "model.pt").is_file()
    assert (tmp_path / "out_cuspr" / "model.pt").is_file()

    import json

    prog = json.loads((tmp_path / "out_m1" / "progress.json").read_text(encoding="utf-8"))
    assert prog["status"] == "completed"
    assert prog["total_steps"] == 15
    assert prog["completed_steps"] == 15
    assert prog["pct"] == 100.0


def test_parallel_runner_executes_adaptive_tasks(tmp_path: Path, mms_problem: ThermalProblem2D) -> None:
    tasks = [
        AdaptiveRunTask(
            name="a_m0",
            case_id=mms_problem.id,
            problem_source=mms_problem.doc,
            architecture="M0",
            seed=0,
            run_root=tmp_path / "adapt_m0",
            adam_blocks=(8,),
            lbfgs_blocks=(2,),
            relaxed_criteria={"error_Tmax_abs_K": 0.1, "nrmse_pct": 0.5, "balance_pct": 1.0},
            strict_criteria={"error_Tmax_abs_K": 0.05, "nrmse_pct": 0.25, "balance_pct": 0.5},
            base_config_kwargs={"lr": 2e-3, "width": 12, "depth": 2, "dtype": "float32", "device": "cpu"},
            overwrite=True,
        ),
        AdaptiveRunTask(
            name="a_m1",
            case_id=mms_problem.id,
            problem_source=mms_problem.doc,
            architecture="M1",
            seed=0,
            run_root=tmp_path / "adapt_m1",
            adam_blocks=(8,),
            lbfgs_blocks=(2,),
            relaxed_criteria={"error_Tmax_abs_K": 0.1, "nrmse_pct": 0.5, "balance_pct": 1.0},
            strict_criteria={"error_Tmax_abs_K": 0.05, "nrmse_pct": 0.25, "balance_pct": 0.5},
            base_config_kwargs={"lr": 2e-3, "width": 12, "depth": 2, "dtype": "float32", "device": "cpu"},
            overwrite=True,
        ),
    ]
    results = ParallelRunner(max_workers=2).run_adaptive(tasks)
    assert len(results) == 2
    assert all(r["status"] == "completed" for r in results)
    assert all(len(r["stages"]) == 2 for r in results)


def test_divergence_guard_rules() -> None:
    import pytest
    from pinn_thermal.core.trainer import DivergenceGuard

    # 1. NaN/Inf inmediato y max_loss con paciencia >= 3 por defecto (sin doble conteo por paso)
    g1 = DivergenceGuard({"max_loss": 1e6})
    assert g1.check_step(3, "adam", float("nan")) is True
    assert g1.reason == "non_finite_loss"

    g2 = DivergenceGuard({"max_loss": 1e6})
    assert g2.settings["patience"] == 3
    assert g2.settings["patience_max_loss"] == 3
    assert g2.settings["patience_explosion"] == 3
    assert g2.settings["lbfgs_explosion_patience"] == 3
    assert g2.check_step(0, "adam", 2e6) is False
    assert g2.check_step(0, "adam", 2e6) is False  # mismo paso no incrementa dos veces
    assert g2.max_loss_streak == 1
    assert g2.check_step(1, "adam", 2e6) is False
    assert g2.max_loss_streak == 2
    assert g2.check_step(2, "adam", 1e5) is False  # valor válido reinicia la racha
    assert g2.max_loss_streak == 0
    assert g2.check_step(3, "adam", 2e6) is False
    assert g2.check_step(4, "adam", 2e6) is False
    assert g2.check_step(5, "adam", 2e6) is True
    assert g2.reason == "loss_exceeded_max_loss"

    # 1b. Propagación de patience personalizado y validación (incl. check_every_adam/lbfgs y gradientes consolidados)
    import torch

    g_def = DivergenceGuard({})
    assert g_def.settings["check_every"] is None
    assert g_def.settings["check_every_adam"] == "auto"
    assert g_def.settings["check_every_lbfgs"] is None
    assert g_def.resolve_check_every("cpu") == (50, None)
    assert g_def.resolve_check_every("cuda") == (None, None)
    assert g_def.resolve_check_every("xpu") == (None, None)

    assert DivergenceGuard({"check_every_adam": 25, "check_every_lbfgs": 2}).resolve_check_every("cuda") == (25, 2)
    assert DivergenceGuard({"check_every_adam": None, "check_every_lbfgs": None}).resolve_check_every("cpu") == (None, None)
    assert DivergenceGuard({"check_every": 20}).resolve_check_every("cuda") == (20, None)

    g_custom = DivergenceGuard({"patience": 4})
    assert g_custom.settings["patience_max_loss"] == 4
    assert g_custom.settings["patience_explosion"] == 4
    assert g_custom.settings["lbfgs_explosion_patience"] == 4
    for bad_cfg in (
        {"patience": 0},
        {"check_every": 0},
        {"check_every_adam": 0},
        {"check_every_lbfgs": 0},
        {"check_every_adam": "invalid"},
        {"check_every_adam": True},
    ):
        with pytest.raises(ValueError):
            DivergenceGuard(bad_cfg)

    lin = torch.nn.Linear(2, 1)
    x = torch.ones(1, 2)
    (lin(x).sum()).backward()
    g_grad = DivergenceGuard({"patience": 3})
    assert g_grad.check_gradients(0, "adam", lin) is False  # type: ignore[arg-type]
    with torch.no_grad():
        assert lin.weight.grad is not None
        lin.weight.grad[0, 0] = float("nan")
    assert g_grad.check_gradients(1, "adam", lin) is True  # type: ignore[arg-type]
    assert g_grad.reason == "non_finite_gradient"

    # 2. Explosión relativa con paciencia (no dispara en un pico aislado tras resample)
    g3 = DivergenceGuard({"warmup_steps": 10, "explosion_factor": 100.0, "patience_explosion": 3})
    assert g3.check_adam_log(10, 1.0) is False
    assert g3.check_adam_log(20, 200.0) is False
    g3.notify_resample()
    assert g3.check_adam_log(30, 50.0) is False  # resetea racha
    assert g3.check_adam_log(40, 200.0) is False
    assert g3.check_adam_log(50, 300.0) is False
    assert g3.check_adam_log(60, 400.0) is True
    assert g3.reason == "loss_explosion_vs_best"

    # 3. Crecimiento sostenido
    g4 = DivergenceGuard({"warmup_steps": 10, "growth_patience": 3, "min_growth_ratio": 1.05})
    for step, loss_v in ((10, 1.0), (20, 1.2), (30, 1.4), (40, 1.6)):
        res = g4.check_adam_log(step, loss_v)
    assert res is True
    assert g4.reason == "sustained_loss_growth"

    # 4. Meseta temprana y explosión en L-BFGS con paciencia=3
    g5 = DivergenceGuard({"lbfgs_stagnation_checks": 3, "lbfgs_min_rel_improve": 1e-4})
    assert g5.check_lbfgs_log(100, 1.0) is None
    assert g5.check_lbfgs_log(101, 1.0) is None
    assert g5.check_lbfgs_log(102, 1.0) is None
    assert g5.check_lbfgs_log(103, 1.0) == "plateau"
    assert g5.lbfgs_early_stop is not None and g5.lbfgs_early_stop["reason"] == "lbfgs_plateau"

    g6 = DivergenceGuard({"patience": 3, "lbfgs_explosion_factor": 10.0, "lbfgs_stagnation_checks": 10})
    assert g6.check_lbfgs_log(100, 1.0) is None
    assert g6.check_lbfgs_log(101, 20.0) is None
    assert g6.check_lbfgs_log(102, 30.0) is None
    assert g6.check_lbfgs_log(103, 40.0) == "plateau"
    assert g6.lbfgs_early_stop is not None and g6.lbfgs_early_stop["reason"] == "lbfgs_loss_explosion"


def test_trainer_and_parallel_runner_stop_on_divergence(tmp_path: Path, mms_problem: ThermalProblem2D) -> None:
    import json
    from pinn_thermal.core.trainer import PINNTrainer, TrainConfig

    # Corrida intencionalmente inestable (lr=1e3) debe abortar muy antes de 300 pasos y saltar L-BFGS
    cfg = TrainConfig(
        adam_steps=300,
        lbfgs_steps=20,
        lr=1e3,
        width=12,
        depth=2,
        log_every=10,
        device="cpu",
        dtype="float32",
        full_audit=False,
        divergence_stop={"max_loss": 1e6, "warmup_steps": 5, "growth_patience": 3},
    )
    art = PINNTrainer(cfg).train(mms_problem.doc, "M0", tmp_path / "div_direct", overwrite=True)
    assert art.result["status"] == "diverged"
    assert art.result["divergence_stop"]["triggered"] is True
    assert art.result["divergence_stop"]["step"] < 300
    assert art.result["training_elapsed_s"]["lbfgs"] == 0.0
    prog = json.loads((tmp_path / "div_direct" / "progress.json").read_text(encoding="utf-8"))
    assert prog["status"] == "diverged"

    # ParallelRunner con una tarea normal y una divergente
    tasks = [
        RunTask(
            name="ok_run",
            problem_source=mms_problem.doc,
            architecture="M1",
            output_dir=tmp_path / "par_ok",
            config_kwargs={"adam_steps": 15, "lbfgs_steps": 0, "width": 12, "depth": 2, "device": "cpu", "full_audit": False},
            overwrite=True,
        ),
        RunTask(
            name="div_run",
            problem_source=mms_problem.doc,
            architecture="M0",
            output_dir=tmp_path / "par_div",
            config_kwargs={
                "adam_steps": 200,
                "lbfgs_steps": 10,
                "lr": 1e3,
                "width": 12,
                "depth": 2,
                "log_every": 10,
                "device": "cpu",
                "full_audit": False,
                "divergence_stop": {"max_loss": 1e6, "warmup_steps": 5},
            },
            overwrite=True,
        ),
    ]
    results = ParallelRunner(max_workers=2).run(tasks, show_progress=True, progress_interval=0.2)
    assert results[0]["status"] == "completed"
    assert results[1]["status"] == "diverged"
    assert results[1]["divergence_stop"]["triggered"] is True


def test_adaptive_worker_executes_cumulative_multi_blocks(tmp_path: Path, mms_problem: ThermalProblem2D) -> None:
    """Verifica que adam_i y lbfgs_j avancen acumulativamente tras cada bloque reanudado."""
    import json

    run_root = tmp_path / "adapt_multi"
    tasks = [
        AdaptiveRunTask(
            name="multi_m0",
            case_id=mms_problem.id,
            problem_source=mms_problem.doc,
            architecture="M0",
            seed=0,
            run_root=run_root,
            adam_blocks=(6, 6),
            lbfgs_blocks=(2, 2),
            relaxed_criteria={"error_Tmax_abs_K": 1e-6, "nrmse_pct": 1e-6, "balance_pct": 1e-6},
            strict_criteria={"error_Tmax_abs_K": 1e-6, "nrmse_pct": 1e-6, "balance_pct": 1e-6},
            base_config_kwargs={
                "lr": 2e-3,
                "width": 12,
                "depth": 2,
                "log_every": 2,
                "dtype": "float32",
                "device": "cpu",
                "full_audit": False,
            },
            overwrite=True,
        ),
    ]
    results = ParallelRunner(max_workers=1).run_adaptive(tasks)
    assert len(results) == 1
    assert results[0]["status"] == "completed"
    assert [s["name"] for s in results[0]["stages"]] == ["adam_1", "adam_2", "lbfgs_1", "lbfgs_2"]

    r_adam2 = json.loads((run_root / "adam_2" / "result.json").read_text(encoding="utf-8"))
    assert r_adam2["training_elapsed_s"]["adam"] > 0.0
    assert r_adam2["history"][-1]["step"] == 11

    r_lbfgs2 = json.loads((run_root / "lbfgs_2" / "result.json").read_text(encoding="utf-8"))
    assert r_lbfgs2["training_elapsed_s"]["lbfgs"] > 0.0
    assert r_lbfgs2["history"][-1]["step"] == 3


def test_adaptive_worker_split_adam_then_lbfgs_resume(tmp_path: Path, mms_problem: ThermalProblem2D) -> None:
    """Verifica ejecución desacoplada: primero Adam-only y luego L-BFGS desde el checkpoint Adam."""
    import json

    xy, _, _ = mms_problem.evaluation()
    ref_vals = mms_problem.reference(xy)
    assert ref_vals is not None
    run_root = tmp_path / "adapt_split"
    tight_gate = {"error_Tmax_abs_K": 1e-9, "nrmse_pct": 1e-9, "balance_pct": 1e-9}
    base_cfg = {
        "lr": 2e-3,
        "width": 12,
        "depth": 2,
        "log_every": 2,
        "dtype": "float32",
        "device": "cpu",
        "full_audit": False,
    }

    phase1 = ParallelRunner(max_workers=1).run_adaptive(
        [
            AdaptiveRunTask(
                name="split_m0",
                case_id=mms_problem.id,
                problem_source=mms_problem.doc,
                architecture="M0",
                seed=0,
                run_root=run_root,
                adam_blocks=(6, 6),
                lbfgs_blocks=(),
                relaxed_criteria=tight_gate,
                strict_criteria=tight_gate,
                base_config_kwargs=base_cfg,
                reference=ref_vals,
                reference_label="analytic_reference",
                overwrite=True,
            )
        ]
    )
    assert len(phase1) == 1
    r1 = phase1[0]
    assert r1["status"] == "completed"
    assert r1["strict_converged"] is False
    assert r1["relaxed_reached"] is False
    assert [s["name"] for s in r1["stages"]] == ["adam_1", "adam_2"]
    assert r1["last_checkpoint"] == str(run_root / "adam_2" / "model.pt")
    assert Path(r1["last_checkpoint"]).is_file()
    assert not (run_root / "lbfgs_1").exists()

    phase2 = ParallelRunner(max_workers=1).run_adaptive(
        [
            AdaptiveRunTask(
                name="split_m0",
                case_id=mms_problem.id,
                problem_source=mms_problem.doc,
                architecture="M0",
                seed=0,
                run_root=run_root,
                adam_blocks=(),
                lbfgs_blocks=(2, 2),
                relaxed_criteria=tight_gate,
                strict_criteria=tight_gate,
                base_config_kwargs=base_cfg,
                reference=ref_vals,
                reference_label="analytic_reference",
                overwrite=True,
                initial_checkpoint=r1["last_checkpoint"],
                initial_stages=tuple(r1["stages"]),
                initial_relaxed_reached=bool(r1["relaxed_reached"]),
                initial_elapsed_s=float(r1["elapsed_s"]),
            )
        ]
    )
    assert len(phase2) == 1
    r2 = phase2[0]
    assert r2["status"] == "completed"
    assert [s["name"] for s in r2["stages"]] == ["adam_1", "adam_2", "lbfgs_1", "lbfgs_2"]
    assert r2["elapsed_s"] >= r1["elapsed_s"]

    r_lbfgs2 = json.loads((run_root / "lbfgs_2" / "result.json").read_text(encoding="utf-8"))
    assert r_lbfgs2["training_elapsed_s"]["lbfgs"] > 0.0
    assert r_lbfgs2["history"][-1]["step"] == 3


def test_parallel_runner_requeues_transient_failure(
    tmp_path: Path,
    mms_problem: ThermalProblem2D,
    monkeypatch,
) -> None:
    """Verifica reencolado automático ante fallo transitorio sin invalidar la corrida ni notificar failed prematuro."""
    import pinn_thermal.core.parallel as par

    calls = 0

    def fake_worker(task: AdaptiveRunTask, cpu_threads: int, on_log=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise PermissionError("transient lock")
        return {
            "name": task.name,
            "case": task.case_id,
            "architecture": task.architecture,
            "seed": int(task.seed),
            "status": "completed",
            "relaxed_reached": True,
            "strict_converged": True,
            "elapsed_s": 0.1,
            "stages": [],
        }

    monkeypatch.setattr(par, "_adaptive_worker_execute", fake_worker)
    task = AdaptiveRunTask(
        name="retry_m0",
        case_id=mms_problem.id,
        problem_source=mms_problem.doc,
        architecture="M0",
        seed=0,
        run_root=tmp_path / "retry_m0",
        adam_blocks=(4,),
        lbfgs_blocks=(),
        relaxed_criteria={"error_Tmax_abs_K": 0.1, "nrmse_pct": 0.5, "balance_pct": 1.0},
        strict_criteria={"error_Tmax_abs_K": 0.05, "nrmse_pct": 0.25, "balance_pct": 0.5},
        overwrite=True,
    )
    callbacks: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        results = ParallelRunner(max_workers=1, max_retries=1).run_adaptive([task], on_complete=callbacks.append)

    assert calls == 2
    assert len(results) == 1
    assert results[0]["status"] == "completed"
    assert len(callbacks) == 1
    assert callbacks[0]["status"] == "completed"


def test_parallel_runner_terminates_pool_and_requeues_on_broken_pool(
    tmp_path: Path,
    mms_problem: ThermalProblem2D,
    monkeypatch,
) -> None:
    """Verifica terminación de procesos del pool roto y reencolado sin repetir tareas ya completadas."""
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    import pinn_thermal.core.parallel as par

    class FakeProc:
        def __init__(self, alive: bool = True) -> None:
            self._alive = alive
            self.terminated = False
            self.killed = False

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:
            self.terminated = True
            self._alive = False

        def join(self, timeout=None) -> None:
            return None

        def kill(self) -> None:
            self.killed = True
            self._alive = False

    class DirectPool:
        def __init__(self) -> None:
            self._processes = {1: FakeProc(True), 2: FakeProc(True)}
            self.shutdown_calls: list[tuple[bool, bool]] = []

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            self.shutdown_calls.append((wait, cancel_futures))

    direct_pool = DirectPool()
    par._terminate_pool_processes(direct_pool)  # type: ignore[arg-type]
    assert all(p.terminated for p in direct_pool._processes.values())
    assert direct_pool.shutdown_calls == [(False, True)]

    terminated_pools: list[object] = []
    orig_terminate = par._terminate_pool_processes

    def spy_terminate(pool) -> None:
        terminated_pools.append(pool)
        orig_terminate(pool)

    class FakeBrokenPool:
        def __init__(self, max_workers: int, mp_context=None) -> None:
            self._processes = {10: FakeProc(True)}
            self.shutdown_calls: list[tuple[bool, bool]] = []

        def submit(self, fn, task: AdaptiveRunTask, cpu_threads: int) -> Future:
            fut: Future = Future()
            if task.name == "t1":
                fut.set_result(
                    {
                        "name": "t1",
                        "case": task.case_id,
                        "architecture": task.architecture,
                        "seed": int(task.seed),
                        "status": "completed",
                        "relaxed_reached": True,
                        "strict_converged": True,
                        "elapsed_s": 0.1,
                        "stages": [],
                    }
                )
            else:
                fut.set_exception(BrokenProcessPool("simulated crash"))
            return fut

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            self.shutdown_calls.append((wait, cancel_futures))

    fallback_calls: list[str] = []

    def fake_seq_worker(task: AdaptiveRunTask, cpu_threads: int, on_log=None):
        fallback_calls.append(task.name)
        return {
            "name": task.name,
            "case": task.case_id,
            "architecture": task.architecture,
            "seed": int(task.seed),
            "status": "completed",
            "relaxed_reached": True,
            "strict_converged": False,
            "elapsed_s": 0.2,
            "stages": [],
        }

    monkeypatch.setattr(par, "_terminate_pool_processes", spy_terminate)
    monkeypatch.setattr(par, "ProcessPoolExecutor", FakeBrokenPool)
    monkeypatch.setattr(par, "_adaptive_worker_execute", fake_seq_worker)

    gate = {"error_Tmax_abs_K": 0.05, "nrmse_pct": 0.25, "balance_pct": 0.5}
    tasks = [
        AdaptiveRunTask(
            name=nm,
            case_id=mms_problem.id,
            problem_source=mms_problem.doc,
            architecture="M0",
            seed=0,
            run_root=tmp_path / nm,
            adam_blocks=(4,),
            lbfgs_blocks=(),
            relaxed_criteria=gate,
            strict_criteria=gate,
            overwrite=True,
        )
        for nm in ("t1", "t2")
    ]
    callbacks: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        results = ParallelRunner(max_workers=2).run_adaptive(tasks, on_complete=lambda r: callbacks.append(r["name"]))

    assert len(terminated_pools) == 1
    assert fallback_calls == ["t2"]
    assert set(callbacks) == {"t1", "t2"}
    assert [r["name"] for r in results] == ["t1", "t2"]
    assert all(r["status"] == "completed" for r in results)


def test_bmm_field_batched_parity_float64(cable_problem: ThermalProblem2D) -> None:
    """Verifica paridad exacta (<1e-11) de ``torch.bmm`` en FBPINN, M1 y M2 sobre region_slices."""
    import torch
    import pinn_thermal.models  # noqa: F401
    from pinn_thermal.core.base_model import ModelRegistry
    from pinn_thermal.core.objective import PhysicsObjective

    for arch in ("FBPINN", "M1", "M2"):
        torch.manual_seed(42)
        model = ModelRegistry.build(cable_problem, arch, width=16, depth=2).to(dtype=torch.float64)
        obj = PhysicsObjective(model, n_interior=64, n_layer=32, n_face=16, n_boundary=16, exact_energy=True)
        # Paridad field_batched con _int_slices y _surf_slices frente a field por región
        t_batched, q_batched = model.field_batched(obj._int_xy, obj._int_rids, region_slices=obj._int_slices)
        for region, s, e in obj._int_slices:
            if e <= s:
                continue
            t_seq, q_seq = model.field(region, obj._int_xy[s:e])
            assert float((t_batched[s:e] - t_seq).detach().abs().max()) < 1e-11, f"{arch} T parity failed"
            if q_seq is not None and q_batched is not None:
                assert float((q_batched[s:e] - q_seq).detach().abs().max()) < 1e-11, f"{arch} q parity failed"
        t_sb, q_sb = model.field_batched(obj._surf_xy_sorted, obj._surf_rids_sorted, region_slices=obj._surf_slices)
        for region, s, e in obj._surf_slices:
            if e <= s:
                continue
            t_ss, q_ss = model.field(region, obj._surf_xy_sorted[s:e])
            assert float((t_sb[s:e] - t_ss).detach().abs().max()) < 1e-11
            if q_ss is not None and q_sb is not None:
                assert float((q_sb[s:e] - q_ss).detach().abs().max()) < 1e-11


def test_intra_case_parallel_gradient_parity(cable_problem: ThermalProblem2D, mms_problem: ThermalProblem2D) -> None:
    """Verifica equivalencia exacta (<1e-11 en float64) entre pérdida/gradientes paralelos y seriales."""
    from concurrent.futures import ThreadPoolExecutor
    import torch
    import pinn_thermal.models  # noqa: F401
    from pinn_thermal.core.base_model import ModelRegistry
    from pinn_thermal.core.objective import PhysicsObjective

    cases = [
        (cable_problem, "M1"),
        (cable_problem, "M2"),
        (cable_problem, "FBPINN"),
        (cable_problem, "M0"),
        (cable_problem, "CUSPR"),
        (cable_problem, "M1_EXACT"),
        (mms_problem, "M0"),
    ]
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            for prob, arch in cases:
                torch.manual_seed(17)
                model = ModelRegistry.build(prob, arch, width=16, depth=2).to(dtype=torch.float64)
                obj = PhysicsObjective(model, n_interior=320, n_layer=64, n_face=16, n_boundary=16, exact_energy=True)
                params = [p for p in model.parameters() if p.requires_grad]

                for p in params:
                    p.grad = None
                tot_ser, parts_ser, _ = obj()
                tot_ser.backward()
                grads_ser = [None if p.grad is None else p.grad.detach().clone() for p in params]

                for p in params:
                    p.grad = None
                tot_par, parts_par, _ = obj.compute_and_backward_parallel(ex, 4)
                grads_par = [None if p.grad is None else p.grad.detach().clone() for p in params]

                assert abs(float(tot_ser.detach()) - float(tot_par.detach())) < 1e-10 * max(1.0, abs(float(tot_ser.detach())))
                for k in parts_ser:
                    assert abs(float(parts_ser[k].detach()) - float(parts_par[k].detach())) < 1e-10 * max(1.0, abs(float(parts_ser[k].detach())))
                for idx, (gs, gp) in enumerate(zip(grads_ser, grads_par)):
                    if gs is None:
                        assert gp is None, f"{prob.id}:{arch} param {idx} unexpected grad"
                    else:
                        assert gp is not None, f"{prob.id}:{arch} param {idx} missing parallel grad"
                        scale = max(1.0, float(gs.abs().max()))
                        diff = float((gs - gp).abs().max())
                        assert diff < 1e-10 * scale, f"{prob.id}:{arch} param {idx} grad diff={diff}"
    finally:
        torch.set_num_threads(prev_threads)


def test_trainer_intra_case_parallel_adam_and_lbfgs(tmp_path: Path, cable_problem: ThermalProblem2D) -> None:
    """Verifica entrenamiento completo Adam + L-BFGS con ``intra_case_workers=4`` y restauración de hilos."""
    import torch
    from pinn_thermal.core.trainer import PINNTrainer, TrainConfig

    prev_threads = torch.get_num_threads()
    cfg = TrainConfig(
        adam_steps=6,
        lbfgs_steps=2,
        lbfgs_iterations=2,
        width=12,
        depth=2,
        log_every=3,
        points={"n_interior": 280, "n_layer": 64, "n_face": 16, "n_boundary": 16},
        device="cpu",
        dtype="float32",
        full_audit=False,
        intra_case_workers=4,
    )
    art = PINNTrainer(cfg).train(cable_problem.doc, "FBPINN", tmp_path / "intra_fbpinn", overwrite=True)
    assert art.result["status"] == "completed"
    assert torch.get_num_threads() == prev_threads
    assert all(not k.startswith("_orig_mod.") for k in art.model.state_dict())


def test_fbpinn_custom_grid_artifact_load_and_transfer(tmp_path: Path, cable_problem: ThermalProblem2D) -> None:
    """Verifica carga, resume, warm-start, transferencia funcional y chain en FBPINN con malla personalizada."""
    from pinn_thermal.core.artifact import SolutionArtifact
    from pinn_thermal.core.trainer import PINNTrainer, TrainConfig

    base_dir = tmp_path / "fbpinn_base"
    art_base = PINNTrainer(
        TrainConfig(
            adam_steps=3,
            lbfgs_steps=0,
            width=12,
            depth=2,
            fbpinn_grid_nx=3,
            fbpinn_grid_ny=2,
            fbpinn_overlap=0.3,
            device="cpu",
            full_audit=False,
        )
    ).train(cable_problem.doc, "FBPINN", base_dir, overwrite=True)
    reloaded = SolutionArtifact.load(base_dir)
    assert reloaded.specification["config"]["fbpinn_grid_nx"] == 3
    assert reloaded.specification["config"]["fbpinn_grid_ny"] == 2
    assert len(reloaded.model.networks) == len(art_base.model.networks)

    res_art = PINNTrainer(
        TrainConfig(
            adam_steps=5,
            lbfgs_steps=0,
            width=12,
            depth=2,
            fbpinn_grid_nx=3,
            fbpinn_grid_ny=2,
            fbpinn_overlap=0.3,
            device="cpu",
            full_audit=False,
            resume_from=base_dir,
        )
    ).train(cable_problem.doc, "FBPINN", tmp_path / "fbpinn_resume", overwrite=True)
    assert res_art.result["status"] == "completed"

    warm_art = PINNTrainer(
        TrainConfig(
            adam_steps=2,
            lbfgs_steps=0,
            width=12,
            depth=2,
            fbpinn_grid_nx=3,
            fbpinn_grid_ny=2,
            fbpinn_overlap=0.3,
            device="cpu",
            full_audit=False,
            warm_start_from=base_dir,
            transfer_mode="weights",
        )
    ).train(cable_problem.doc, "FBPINN", tmp_path / "fbpinn_warm", overwrite=True)
    assert warm_art.result["transfer_report"]["method"] == "weight_transfer"

    func_dir = tmp_path / "fbpinn_to_cuspr"
    PINNTrainer(
        TrainConfig(
            adam_steps=2,
            lbfgs_steps=0,
            width=16,
            depth=2,
            device="cpu",
            full_audit=False,
            warm_start_from=base_dir,
            transfer_mode="functional_pretrain",
            transfer_steps=3,
        )
    ).train(cable_problem.doc, "CUSPR", func_dir, overwrite=True)
    assert SolutionArtifact.load(func_dir).architecture == "CUSPR"

    chain_dir = tmp_path / "fbpinn_chain"
    PINNTrainer(
        TrainConfig(
            adam_steps=2,
            lbfgs_steps=0,
            width=12,
            depth=2,
            fbpinn_grid_nx=3,
            fbpinn_grid_ny=2,
            fbpinn_overlap=0.3,
            device="cpu",
            full_audit=False,
            chain_from=base_dir,
            chain_mode="residual",
        )
    ).train(cable_problem.doc, "FBPINN", chain_dir, overwrite=True)
    assert SolutionArtifact.load(chain_dir).architecture == "CHAINED(FBPINN)"


def test_chained_m2_preserves_source_flux_and_converges(tmp_path: Path, mms_problem: ThermalProblem2D) -> None:
    """Verifica que ChainedPINN propague el flujo previo q_prev en M2 y siga la perturbación 1.5x."""
    import copy
    import torch
    import pinn_thermal.models  # noqa: F401
    from pinn_thermal.core.base_model import ModelRegistry
    from pinn_thermal.core.problem import ThermalProblem2D
    from pinn_thermal.core.trainer import PINNTrainer, TrainConfig
    from pinn_thermal.core.transfer import ChainedPINN

    base_dir = tmp_path / "m2_base"
    art_base = PINNTrainer(
        TrainConfig(adam_steps=120, lbfgs_steps=12, width=16, depth=2, device="cpu", full_audit=False)
    ).train(mms_problem.doc, "M2", base_dir, overwrite=True)

    # 1. Verificación exacta en residual y feature con target_model en salida cero -> q_total == q_prev
    xy = torch.tensor([[0.25, 0.35], [0.65, 0.70]], dtype=torch.float32)
    with torch.no_grad():
        t_prev, q_prev = art_base.model.field(mms_problem.regions[0], xy)
    assert q_prev is not None

    for mode in ("residual", "feature"):
        tgt = ModelRegistry.build(mms_problem, "M2", width=12, depth=2)
        with torch.no_grad():
            for p in tgt.parameters():
                p.zero_()
        chained = ChainedPINN(art_base, tgt, chain_mode=mode, warm_init_target=False)
        with torch.no_grad():
            t_tot, q_tot = chained.field(mms_problem.regions[0], xy)
        assert q_tot is not None
        assert torch.allclose(t_tot, t_prev, atol=1e-5)
        assert torch.allclose(q_tot, q_prev, atol=1e-5)

    # 2. Perturbación 1.5x -> M2->CHAINED(M2) debe reflejar el aumento de temperatura (ΔTmax > +8 K)
    doc_p = copy.deepcopy(mms_problem.doc)
    doc_p["id"] = "mms_constant_x1p5_test"
    doc_p.pop("reference", None)
    doc_p["regions"][0]["source"] = {"expression": f"(1.5) * ({doc_p['regions'][0]['source']['expression']})"}
    prob_p = ThermalProblem2D.from_json(doc_p)

    art_chain = PINNTrainer(
        TrainConfig(
            adam_steps=60,
            lbfgs_steps=10,
            width=16,
            depth=2,
            device="cpu",
            full_audit=False,
            chain_from=base_dir,
            chain_mode="residual",
        )
    ).train(prob_p, "M2", tmp_path / "m2_chain", overwrite=True)
    tmax_base = float(art_base.result["evaluation"]["Tmax_pred_C"])
    tmax_chain = float(art_chain.result["evaluation"]["Tmax_pred_C"])
    assert tmax_chain - tmax_base > 8.0, f"CHAINED(M2) no siguió la perturbación: base={tmax_base}, chain={tmax_chain}"
    assert tmax_chain > 55.0, f"CHAINED(M2) no alcanzó la temperatura esperada (> 55 °C): {tmax_chain}"


def test_adam_stagnation_switch_logic() -> None:
    """Verifica warmup, paciencia=5, min_rel_improve, max_loss, resample y enabled=False."""
    from pinn_thermal.core.trainer import AdamStagnationSwitch

    sw = AdamStagnationSwitch({"patience": 5, "min_rel_improve": 1e-3, "min_steps": 50})
    # Durante warmup (< 50) no cuenta racha de estancamiento
    assert sw.check_adam_log(0, 10.0) is False
    assert sw.check_adam_log(20, 10.0) is False
    assert sw.check_adam_log(40, 10.0) is False
    assert sw.stagnation_streak == 0

    # Tras warmup, requiere 5 logs consecutivos sin mejora >= 0.1 %
    assert sw.check_adam_log(50, 10.0) is False
    assert sw.check_adam_log(60, 9.999) is False
    sw.notify_resample()
    assert sw.stagnation_streak == 0

    for step in (70, 80, 90, 100):
        assert sw.check_adam_log(step, 9.998) is False
    assert sw.stagnation_streak == 4
    assert sw.check_adam_log(110, 9.997) is True
    assert sw.triggered is True
    assert sw.reason == "adam_stagnation_to_lbfgs"
    assert sw.step == 110

    # Tope max_loss impide saltar si best_loss sigue demasiado alto
    sw_cap = AdamStagnationSwitch({"patience": 2, "min_steps": 0, "max_loss": 1.0})
    assert sw_cap.check_adam_log(0, 5.0) is False
    assert sw_cap.check_adam_log(10, 5.0) is False
    assert sw_cap.check_adam_log(20, 5.0) is False
    assert sw_cap.triggered is False

    # enabled=False nunca dispara
    sw_off = AdamStagnationSwitch({"enabled": False, "patience": 1, "min_steps": 0})
    assert sw_off.check_adam_log(0, 1.0) is False
    assert sw_off.check_adam_log(10, 1.0) is False
    assert sw_off.triggered is False


def test_trainer_and_adaptive_runner_adam_early_switch_to_lbfgs(tmp_path: Path, mms_problem: ThermalProblem2D) -> None:
    """Verifica transición condicional Adam -> L-BFGS en PINNTrainer y ParallelRunner.run_adaptive."""
    import numpy as np
    from pinn_thermal.core.trainer import PINNTrainer, TrainConfig

    # 1. PINNTrainer con min_rel_improve alto debe cortar Adam temprano sin marcar diverged y correr L-BFGS
    cfg = TrainConfig(
        adam_steps=120,
        lbfgs_steps=3,
        lbfgs_iterations=2,
        width=12,
        depth=2,
        log_every=5,
        lr=1e-6,
        device="cpu",
        full_audit=False,
        adam_early_switch={"enabled": True, "patience": 5, "min_rel_improve": 0.5, "min_steps": 10},
    )
    art = PINNTrainer(cfg).train(mms_problem.doc, "M1", tmp_path / "direct_switch", overwrite=True)
    assert art.result["status"] == "completed"
    sw = art.result["adam_early_switch"]
    assert sw["triggered"] is True
    assert sw["reason"] == "adam_stagnation_to_lbfgs"
    assert sw["step"] < 119
    assert any(row["phase"] == "lbfgs" for row in art.result["history"])

    # 2. ParallelRunner.run_adaptive corta adam_blocks al dispararse adam_early_switch sin tocar relaxed_reached
    xy, labels, _ = mms_problem.evaluation()
    ref = np.asarray(mms_problem.reference(xy, labels), dtype=float)
    task = AdaptiveRunTask(
        name="adapt_switch",
        case_id=mms_problem.id,
        problem_source=mms_problem.doc,
        architecture="M1",
        seed=0,
        run_root=str(tmp_path / "adapt_switch"),
        adam_blocks=(60, 60),
        lbfgs_blocks=(2,),
        relaxed_criteria={"error_Tmax_abs_K": 1e-9, "nrmse_pct": 1e-9, "balance_pct": 1e-9},
        strict_criteria={"error_Tmax_abs_K": 1e-10, "nrmse_pct": 1e-10, "balance_pct": 1e-10},
        base_config_kwargs={
            "width": 12,
            "depth": 2,
            "log_every": 5,
            "lr": 1e-6,
            "device": "cpu",
            "full_audit": False,
            "adam_early_switch": {"enabled": True, "patience": 5, "min_rel_improve": 0.5, "min_steps": 10},
        },
        reference=ref,
        overwrite=True,
    )
    out = ParallelRunner(max_workers=1).run_adaptive([task])
    assert len(out) == 1
    rec = out[0]
    assert rec["status"] == "completed"
    assert rec["adam_early_switched"] is True
    assert rec["relaxed_reached"] is False
    stage_names = [s["name"] for s in rec["stages"]]
    assert stage_names == ["adam_1", "lbfgs_1"]
