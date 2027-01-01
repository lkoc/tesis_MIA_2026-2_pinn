"""Entrenador unificado para PINNs paramétricas multi-geometría (``ParametricPINNTrainer``).

Extiende la infraestructura de :mod:`pinn_thermal.core.trainer` (calibración BLAS,
``_cpu_thread_scope``, paralelismo intra-caso con ``ThreadPoolExecutor`` y
``compute_and_backward_parallel``, remuestreo focalizado adaptativo por residuo y
``L-BFGS`` en ``float64``) a modelos paramétricos evaluados simultáneamente sobre un
lote de geometrías/configuraciones (p. ej. LHS), con *checkpoints* atómicos,
reanudación incremental, tiempo acumulado real y registro de hardware.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

import torch
from torch import nn

from pinn_thermal.core.base_model import BasePINNModel
from pinn_thermal.core.manifest import host_hardware, write_json_atomic
from pinn_thermal.core.objective import DEFAULT_WEIGHTS, PhysicsObjective
from pinn_thermal.core.trainer import _cpu_thread_scope, _resolve_intra_case_workers


@dataclass
class ParametricTrainConfig:
    """Configuración declarativa para entrenamiento paramétrico multi-geometría."""

    adam_steps: int = 1000
    lbfgs_steps: int = 150
    first_order_optimizer: str = "NAdam"
    lr: float = 2e-3
    lr_scheduler: str = "cosine"
    grad_clip_norm: float = 5.0
    use_lbfgs: bool = True
    lbfgs_lr: float = 0.8
    lbfgs_max_iter: int = 6
    lbfgs_dtype: str = "float64"
    points: dict[str, int] = field(
        default_factory=lambda: {"n_interior": 256, "n_layer": 128, "n_face": 64, "n_boundary": 96}
    )
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    sampling: str = "mixed"
    exact_energy: bool = True
    focused: bool = True
    focus_surfaces: bool = False
    resample_every: int = 100
    intra_case_workers: int | str = "auto"
    seed_base: int = 500
    rewrite: bool = False
    continue_from_cache: bool = True
    save_every_adam: int = 200
    save_every_lbfgs: int = 25
    lhs_batch_size: int | None = None
    lbfgs_max_bridges: int | None = None
    lbfgs_rotate_every: int = 0
    reset_lbfgs: bool = False


def _save_ckpt(
    ckpt_dir: Path | None,
    model: nn.Module,
    meta: dict[str, Any],
    opt: Any = None,
    pt_name: str = "model.pt",
    meta_name: str = "meta.json",
) -> None:
    if ckpt_dir is None:
        return
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_pt = ckpt_dir / f"{pt_name}.tmp"
    payload = {"model": model.state_dict(), "opt": opt.state_dict() if opt is not None else None}
    torch.save(payload, tmp_pt)
    os.replace(tmp_pt, ckpt_dir / pt_name)
    write_json_atomic(ckpt_dir / meta_name, meta)


def _load_ckpt(
    ckpt_dir: Path | None,
    model: nn.Module,
    expected_sig: dict[str, Any] | None,
    rewrite: bool,
    continue_from_cache: bool,
) -> tuple[dict[str, Any] | None, Any]:
    if ckpt_dir is None or rewrite or not continue_from_cache:
        return None, None
    pt_p, meta_p = ckpt_dir / "model.pt", ckpt_dir / "meta.json"
    if not pt_p.is_file() or not meta_p.is_file():
        return None, None
    meta = json.loads(meta_p.read_text(encoding="utf-8-sig"))
    if expected_sig is not None and meta.get("arch_sig") != expected_sig:
        return None, None
    payload = torch.load(pt_p, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    return meta, payload.get("opt")


class ParametricPINNTrainer:
    """Entrenador paramétrico con paralelismo intra-caso, remuestreo focalizado y checkpoints."""

    def __init__(self, config: ParametricTrainConfig | None = None) -> None:
        self.config = config or ParametricTrainConfig()

    def _make_opt(self, model: nn.Module, param_groups: list[dict[str, Any]] | None) -> torch.optim.Optimizer:
        params = param_groups if param_groups is not None else model.parameters()
        if self.config.first_order_optimizer == "NAdam":
            return torch.optim.NAdam(params, lr=self.config.lr)
        return torch.optim.Adam(params, lr=self.config.lr)

    def _make_sch(self, opt: torch.optim.Optimizer, steps: int):
        if self.config.lr_scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
        return None

    def train(
        self,
        name: str,
        model: nn.Module,
        bridges: list[BasePINNModel],
        ckpt_dir: Path | None = None,
        arch_sig: dict[str, Any] | None = None,
        extra_loss_fn: Callable[[torch.dtype], torch.Tensor] | None = None,
        param_groups: list[dict[str, Any]] | None = None,
        log_every_adam: int = 200,
        log_every_lbfgs: int = 25,
    ) -> tuple[nn.Module, list[float], float, dict[str, Any]]:
        """Entrena o reanuda ``model`` sobre ``bridges`` devolviendo ``(model, history, elapsed_s, meta)``."""
        cfg = self.config
        device = next(model.parameters()).device
        n_bridges = max(len(bridges), 1)
        n_int_pts = int(cfg.points.get("n_interior", 256)) * max(len(bridges[0].problem.regions), 1)
        n_intra = _resolve_intra_case_workers(cfg.intra_case_workers, device, bridges[0].problem, n_int_pts)
        hw_info = host_hardware(cores_used=n_intra, workers=1, device=str(device))

        meta, opt_state = _load_ckpt(ckpt_dir, model, arch_sig, cfg.rewrite, cfg.continue_from_cache)
        restored_post_adam = False
        if meta is None:
            meta = {
                "name": name,
                "arch_sig": arch_sig,
                "hardware": hw_info,
                "adam_done": 0,
                "lbfgs_done": 0,
                "elapsed_s": 0.0,
                "history": [],
                "sessions": [],
            }
        else:
            meta["hardware"] = hw_info
            target_lbfgs = int(cfg.lbfgs_steps) if cfg.use_lbfgs else 0
            target_adam = int(cfg.adam_steps)
            if (
                ckpt_dir is not None
                and int(meta["lbfgs_done"]) > 0
                and (cfg.reset_lbfgs or target_lbfgs < int(meta["lbfgs_done"]) or target_adam > int(meta["adam_done"]))
                and (ckpt_dir / "model_post_adam.pt").is_file()
                and (ckpt_dir / "meta_post_adam.json").is_file()
            ):
                meta_pa = json.loads((ckpt_dir / "meta_post_adam.json").read_text(encoding="utf-8-sig"))
                if arch_sig is None or meta_pa.get("arch_sig") == arch_sig:
                    payload_pa = torch.load(ckpt_dir / "model_post_adam.pt", map_location="cpu", weights_only=False)
                    model.load_state_dict(payload_pa["model"])
                    opt_state = payload_pa.get("opt")
                    meta = meta_pa
                    meta["hardware"] = hw_info
                    restored_post_adam = True
                    print(
                        f"[{name}] Snapshot post-Adam restaurado ({meta['adam_done']} {cfg.first_order_optimizer} "
                        f"conservados) para calibrar L-BFGS -> {target_lbfgs} pasos"
                    )

        rem_adam = max(0, int(cfg.adam_steps) - int(meta["adam_done"]))
        rem_lbfgs = max(0, int(cfg.lbfgs_steps) - int(meta["lbfgs_done"])) if cfg.use_lbfgs else 0
        if rem_adam == 0 and rem_lbfgs == 0:
            if restored_post_adam:
                _save_ckpt(ckpt_dir, model, meta)
            print(
                f"[{name}] Reutilizado de caché ({meta['adam_done']} {cfg.first_order_optimizer} "
                f"+ {meta['lbfgs_done']} L-BFGS | t_acum={meta['elapsed_s']:.1f}s | cores={n_intra})"
            )
            return model, meta["history"], float(meta["elapsed_s"]), meta

        objs_32 = [
            PhysicsObjective(
                model=bridges[k],
                seed=cfg.seed_base + k,
                sampling=cfg.sampling,
                weights=cfg.weights,
                exact_energy=cfg.exact_energy,
                focused=cfg.focused,
                focus_surfaces=cfg.focus_surfaces,
                **cfg.points,
            )
            for k in range(n_bridges)
        ]

        exec_ctx = ThreadPoolExecutor(max_workers=n_intra) if n_intra > 1 else nullcontext(None)
        with _cpu_thread_scope(device, n_intra, getattr(model, "width", 32), cfg.intra_case_workers == "auto"):
            with exec_ctx as intra_executor:
                for ob in objs_32:
                    ob._parallel_executor = intra_executor
                try:
                    if rem_adam > 0:
                        t_ph = time.perf_counter()
                        opt = self._make_opt(model, param_groups)
                        if opt_state is not None and meta["adam_done"] > 0:
                            try:
                                opt.load_state_dict(opt_state)
                            except Exception:
                                pass
                        sch = self._make_sch(opt, rem_adam)
                        import numpy as _np
                        rng_batch = _np.random.default_rng(int(cfg.seed_base) + int(meta["adam_done"]))
                        b_size = min(int(cfg.lhs_batch_size), n_bridges) if cfg.lhs_batch_size else n_bridges
                        for st in range(1, rem_adam + 1):
                            opt.zero_grad(set_to_none=True)
                            lv = 0.0
                            if b_size < n_bridges:
                                b_idx = rng_batch.choice(n_bridges, size=b_size, replace=False)
                                active_objs = [objs_32[int(i)] for i in b_idx]
                            else:
                                active_objs = objs_32
                            k_act = len(active_objs)
                            for ob in active_objs:
                                if intra_executor is not None:
                                    lp, _, _ = ob.compute_and_backward_parallel(intra_executor, n_intra)
                                else:
                                    lp, _, _ = ob()
                                    if torch.isfinite(lp):
                                        lp.backward()
                                if torch.isfinite(lp):
                                    lv += float(lp.detach()) / k_act
                            if k_act > 1:
                                for p in model.parameters():
                                    if p.grad is not None:
                                        p.grad.div_(k_act)
                            if extra_loss_fn is not None:
                                la = extra_loss_fn(torch.float32)
                                la.backward()
                                lv += float(la.detach())
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
                            opt.step()
                            if sch is not None:
                                sch.step()
                            meta["history"].append(lv)
                            meta["adam_done"] += 1
                            if st == 1 or st % log_every_adam == 0 or st == rem_adam:
                                print(f"[{name}] {cfg.first_order_optimizer} {meta['adam_done']}/{cfg.adam_steps} | loss={lv:.4f} | cores={n_intra}")
                            if cfg.resample_every > 0 and st % cfg.resample_every == 0:
                                for ob in objs_32:
                                    ob.resample()
                            if cfg.save_every_adam > 0 and st % cfg.save_every_adam == 0:
                                dt = time.perf_counter() - t_ph
                                meta["elapsed_s"] += dt
                                t_ph = time.perf_counter()
                                _save_ckpt(ckpt_dir, model, meta, opt=opt)
                        dt = time.perf_counter() - t_ph
                        meta["elapsed_s"] += dt
                        meta["sessions"].append({"phase": cfg.first_order_optimizer, "steps_added": rem_adam, "elapsed_s": round(dt, 2), "hardware": hw_info})
                        _save_ckpt(ckpt_dir, model, meta, opt=opt)
                        if int(meta["lbfgs_done"]) == 0:
                            _save_ckpt(
                                ckpt_dir,
                                model,
                                copy.deepcopy(meta),
                                opt=opt,
                                pt_name="model_post_adam.pt",
                                meta_name="meta_post_adam.json",
                            )

                    if rem_lbfgs > 0:
                        if (
                            ckpt_dir is not None
                            and int(meta["lbfgs_done"]) == 0
                            and not (ckpt_dir / "model_post_adam.pt").is_file()
                        ):
                            _save_ckpt(
                                ckpt_dir,
                                model,
                                copy.deepcopy(meta),
                                pt_name="model_post_adam.pt",
                                meta_name="meta_post_adam.json",
                            )
                        t_ph = time.perf_counter()
                        n_lb = min(int(cfg.lbfgs_max_bridges), n_bridges) if cfg.lbfgs_max_bridges else n_bridges
                        rot_every = int(getattr(cfg, "lbfgs_rotate_every", 0) or 0)
                        model.to(device=device, dtype=torch.float64)
                        for br in (bridges if (rot_every > 0 and n_lb < n_bridges) else bridges[:n_lb]):
                            br.to(device=device, dtype=torch.float64)

                        def _select_lbfgs_batch(rot_idx: int):
                            idxs = [(rot_idx * n_lb + j) % n_bridges for j in range(n_lb)]
                            obs = [
                                PhysicsObjective(
                                    model=bridges[k],
                                    seed=cfg.seed_base + k,
                                    sampling=cfg.sampling,
                                    weights=cfg.weights,
                                    exact_energy=cfg.exact_energy,
                                    focused=False,
                                    focus_surfaces=False,
                                    **cfg.points,
                                )
                                for k in idxs
                            ]
                            for ob in obs:
                                ob._parallel_executor = intra_executor
                            opt_lb = torch.optim.LBFGS(
                                model.parameters(),
                                lr=cfg.lbfgs_lr,
                                max_iter=cfg.lbfgs_max_iter,
                                line_search_fn="strong_wolfe",
                            )
                            return obs, opt_lb

                        rot_idx = 0
                        objs_64, lb = _select_lbfgs_batch(rot_idx)

                        def _cl() -> torch.Tensor:
                            model.zero_grad(set_to_none=True)
                            tot = torch.zeros((), dtype=torch.float64, device=device)
                            for ob in objs_64:
                                if intra_executor is not None:
                                    lp, _, _ = ob.compute_and_backward_parallel(intra_executor, n_intra)
                                else:
                                    lp, _, _ = ob()
                                    if torch.isfinite(lp):
                                        lp.backward()
                                if torch.isfinite(lp):
                                    tot = tot + lp.detach() / n_lb
                            if n_lb > 1:
                                for p in model.parameters():
                                    if p.grad is not None:
                                        p.grad.div_(n_lb)
                            if extra_loss_fn is not None:
                                la = extra_loss_fn(torch.float64)
                                la.backward()
                                tot = tot + la.detach()
                            return tot

                        done_now = 0
                        for st in range(1, rem_lbfgs + 1):
                            if rot_every > 0 and n_lb < n_bridges and st > 1 and (st - 1) % rot_every == 0:
                                rot_idx += 1
                                objs_64, lb = _select_lbfgs_batch(rot_idx)
                            try:
                                lv = float(lb.step(_cl))
                            except RuntimeError:
                                break
                            meta["history"].append(lv)
                            meta["lbfgs_done"] += 1
                            done_now += 1
                            if st == 1 or st % log_every_lbfgs == 0 or st == rem_lbfgs:
                                print(f"[{name}] L-BFGS {meta['lbfgs_done']} | loss={lv:.4f} | cores={n_intra}")
                            if cfg.save_every_lbfgs > 0 and st % cfg.save_every_lbfgs == 0:
                                dt = time.perf_counter() - t_ph
                                meta["elapsed_s"] += dt
                                t_ph = time.perf_counter()
                                model.to(device=device, dtype=torch.float32)
                                _save_ckpt(ckpt_dir, model, meta)
                                model.to(device=device, dtype=torch.float64)
                        dt = time.perf_counter() - t_ph
                        meta["elapsed_s"] += dt
                        meta["sessions"].append({"phase": "L-BFGS", "steps_added": done_now, "elapsed_s": round(dt, 2), "hardware": hw_info})
                        model.to(device=device, dtype=torch.float32)
                        _save_ckpt(ckpt_dir, model, meta)
                finally:
                    for ob in objs_32:
                        ob._parallel_executor = None
        return model, meta["history"], float(meta["elapsed_s"]), meta
