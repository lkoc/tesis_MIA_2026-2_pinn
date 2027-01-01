"""Arquitecturas y envoltorios PINN paramétricos para ampacidad y transferencia térmica 2D.

Centraliza las clases paramétricas reutilizadas en los cuadernos de ampacidad inversa,
comparativa IEC 60287 y el caso CYMCAP 231 kV (extensión 6D/9D):

1. ``ParametricCurrentWrapper``: envuelve un ``BasePINNModel`` resuelto en un sustituto
   paramétrico ``T(x, y; I)`` con escalado de pérdidas ``w_ratio`` y corrección residual
   (opcionalmente con *lifting* exacto de frontera Dirichlet).
2. ``ParametricDirectPINN`` y ``ParametricProblemBridge``: arquitectura multi-región de campo
   completo ``T(x, y; xi)`` para cualquier dimensión paramétrica ``xi in R^{n_params}``
   (``n_params >= 0``), con transferencia directa de pesos o **transferencia funcional
   automática** (destilación maestro–estudiante por subdominio) desde un ``M0R`` 2D base.
3. ``PurePDEParametricM0R`` y ``PurePDEBridge``: extensión paramétrica pura sin datos
   mediante modulación afín FiLM (*Feature-wise Linear Modulation*) por región sobre un
   tronco ``M0R`` 2D pre-entrenado.
4. ``HybridNoIECParametricM0R``: modelo híbrido multifidelidad sin prior IEC 60287 que
   aprende la resistencia térmica equivalente ``R_th,2D(xi)`` junto a una red espacial.
5. ``PhysicsResidualParametricM0R``: modelo híbrido multifidelidad con prior analítico
   IEC 60287 que aprende un factor de corrección multiplicativo sobre ``T4_IEC(xi)``.

Referencias académicas:
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks.
  *J. Comput. Phys.*, 378, 686–707.
- Perez, E., Strub, F., De Vries, H., Dumoulin, V., & Courville, A. (2018). FiLM: Visual
  reasoning with a general conditioning layer. *AAAI 2018*.
- Sun, L., Gao, H., Pan, S., & Wang, J.-X. (2020). Surrogate modeling for fluid flows based
  on physics-constrained deep learning without simulation data. *CMAME*, 361, 112732.
- Meng, X., & Karniadakis, G. E. (2020). A composite neural network that learns from
  multi-fidelity data. *J. Comput. Phys.*, 401, 109020.
- Buciluă, C., Caruana, R., & Niculescu-Mizil, A. (2006). Model compression. *KDD 2006*.
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network.
  *arXiv:1503.02531*.
- Czarnecki, W. M., Osindero, S., Jaderberg, M., Świrszcz, G., & Pascanu, R. (2017).
  Sobolev training for neural networks. *NeurIPS 30*, 4278–4287.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch import nn

from pinn_thermal.core.base_model import BasePINNModel, build_mlp
from pinn_thermal.core.problem import RegionSpec, ThermalProblem2D
from pinn_thermal.core.transfer import sample_multiscale_region_points
from pinn_thermal.models.exact import _boundary_lift_and_distance


class ParametricCurrentWrapper(BasePINNModel):
    """Envuelve cualquier ``BasePINNModel`` resuelto en un sustituto paramétrico ``T(x, y; I)``."""

    model_kind = "parametric_current_wrapper"

    def __init__(
        self,
        base_model: BasePINNModel,
        i_min: float,
        i_max: float,
        width: int = 32,
        depth: int = 2,
        activation: str = "tanh",
        exact_bc_lift: bool = False,
        init_scale: float = 0.01,
    ) -> None:
        prob_ref = base_model.problem
        has_nat = any(c["type"] in ("neumann", "robin") for c in prob_ref.doc["boundaries"].values())
        super().__init__(
            problem=prob_ref,
            architecture=f"{base_model.architecture}_PARAM",
            width=int(width),
            depth=int(depth),
            activation=str(activation),
            partition=base_model.partition,
            formulation="strong",
            input_normalization=base_model.input_normalization,
        )
        self.base_model = base_model
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        if hasattr(self.base_model, "power_scale_factor"):
            self.base_model.power_scale_factor = 1.0  # type: ignore[attr-defined]
        self.i_min = float(i_min)
        self.i_max = float(i_max)
        self.mixed = False
        self.exact_bc_lift = bool(exact_bc_lift)
        self.exact_boundary = bool(exact_bc_lift and getattr(base_model, "exact_boundary", False) and not has_nat)
        self.exact_constraints = bool(exact_bc_lift and getattr(base_model, "exact_constraints", False) and not has_nat)
        self.corr_net = build_mlp(3, int(width), int(depth), 1, str(activation))
        last = self.corr_net[-1]
        if isinstance(last, nn.Linear):
            with torch.no_grad():
                last.weight.mul_(float(init_scale))
                last.bias.zero_()
        self._active_i_norm: float = 0.0
        self._active_w_ratio: float = 1.0

    def set_current_state(self, curr_a: float, w_ratio: float) -> None:
        """Actualiza la corriente normalizada ``[-1, 1]`` y la razón de potencia ``w_ratio``."""
        self._active_i_norm = 2.0 * (float(curr_a) - self.i_min) / max(self.i_max - self.i_min, 1e-6) - 1.0
        self._active_w_ratio = float(w_ratio)

    def _combine(self, xy: torch.Tensor, t_base: torch.Tensor) -> torch.Tensor:
        norm_xy = self.problem.normalized_xy(xy, mode="region_coordinates")
        i_col = xy.new_full((len(xy), 1), float(self._active_i_norm))
        raw = self.corr_net(torch.cat([norm_xy, i_col], dim=1))
        if self.exact_bc_lift:
            g_d, d_d = _boundary_lift_and_distance(self.problem, xy)
            return g_d + float(self._active_w_ratio) * ((t_base - g_d) + d_d * float(self.problem.T_scale) * raw)
        t_ref = float(self.problem.T_ref)
        return t_ref + float(self._active_w_ratio) * ((t_base - t_ref) + float(self.problem.T_scale) * raw)

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        t_base, _ = self.base_model.field(region, xy)
        return self._combine(xy, t_base), None

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        t_base, _ = self.base_model.field_batched(xy, region_ids, region_slices=region_slices)
        return self._combine(xy, t_base), None


class ParametricDirectPINN(BasePINNModel):
    """PINN global con escalado por región (``M0R``) para ``T(x, y; xi)`` y ``n_params >= 0``."""

    model_kind = "parametric_direct_pinn"

    def __init__(
        self,
        problem: ThermalProblem2D,
        base_model: BasePINNModel,
        n_params: int,
        width: int | None = None,
        depth: int | None = None,
        activation: str | None = None,
        architecture: str = "M0R_PARAMETRIC",
    ) -> None:
        if int(n_params) < 0:
            raise ValueError(f"n_params debe ser >= 0, recibido {n_params!r}.")
        w = int(width if width is not None else base_model.width)
        d = int(depth if depth is not None else base_model.depth)
        act = str(activation if activation is not None else base_model.activation)
        super().__init__(
            problem=problem,
            architecture=architecture,
            width=w,
            depth=d,
            activation=act,
            partition="global",
            formulation="strong",
            input_normalization="region_coordinates",
        )
        self.n_params = int(n_params)
        self._base_in_features = int(problem.input_size(problem.regions[0], "global"))
        self._region_amps = tuple(float(problem.amplitude(r, "region")) for r in problem.regions)
        self.networks = nn.ModuleList([
            build_mlp(self._base_in_features + self.n_params, w, d, len(problem.regions), act)
        ])
        self.offsets = nn.ParameterList([
            nn.Parameter(torch.zeros((), dtype=torch.float32)) for _ in problem.regions
        ])
        if self.n_params > 0:
            self.scale_net: nn.Module | None = build_mlp(self.n_params, w, d, 1, act)
            self.offset_net: nn.Module | None = build_mlp(self.n_params, w, d, len(problem.regions), act)
            self._soil_id = int(problem.regions[0].id)
            self._zero_parametric_heads()
        else:
            self.scale_net = None
            self.offset_net = None
            self._soil_id = int(problem.regions[0].id)
        self._xi_vec = np.zeros(self.n_params, dtype=np.float32)

    def _zero_parametric_heads(self) -> None:
        for net in (self.scale_net, self.offset_net):
            if net is not None:
                last = net[-1]
                if isinstance(last, nn.Linear):
                    with torch.no_grad():
                        last.weight.zero_()
                        last.bias.zero_()

    def _global_scale(self, xi_t: torch.Tensor) -> torch.Tensor:
        if self.scale_net is None:
            return xi_t.new_ones((xi_t.shape[0], 1))
        return torch.exp(torch.clamp(self.scale_net(xi_t), -1.8, 1.8))

    def _delta_offsets(self, xi_t: torch.Tensor) -> torch.Tensor:
        if self.offset_net is None:
            return xi_t.new_zeros((xi_t.shape[0], len(self.offsets)))
        raw_off = 0.08 * torch.tanh(self.offset_net(xi_t))
        mask = torch.ones_like(raw_off)
        mask[:, self._soil_id] = 0.0
        return raw_off * mask

    def parametric_l2_penalty(
        self,
        scale_wd: float = 1e-3,
        offset_wd: float = 1e-2,
        trunk_xi_wd: float = 1e-3,
    ) -> torch.Tensor:
        """Regularización L2 suave sobre las cabezas paramétricas para evitar sobreajuste en pocas anclas."""
        ref = next(self.parameters())
        reg = ref.new_zeros(())
        if self.scale_net is not None and scale_wd > 0.0:
            reg = reg + 0.5 * float(scale_wd) * sum((p * p).sum() for p in self.scale_net.parameters())
        if self.offset_net is not None and offset_wd > 0.0:
            reg = reg + 0.5 * float(offset_wd) * sum((p * p).sum() for p in self.offset_net.parameters())
        if self.n_params > 0 and trunk_xi_wd > 0.0:
            first = self.networks[0][0]
            if isinstance(first, nn.Linear):
                w_xi = first.weight[:, self._base_in_features :]
                reg = reg + 0.5 * float(trunk_xi_wd) * (w_xi * w_xi).sum()
        return reg

    def forward_features_batched(
        self,
        feats: torch.Tensor,
        xi_batch: torch.Tensor,
        region_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Evalúa ``T`` vectorizado sobre características geométricas precalculadas ``(B, F)`` y ``xi_batch (B, P)``."""
        rids = region_ids.to(device=feats.device, dtype=torch.long)
        inp = torch.cat([feats, xi_batch], dim=-1) if self.n_params > 0 else feats
        raw = self.networks[0](inp).gather(1, rids.unsqueeze(1))
        base_off = torch.stack([p.to(dtype=feats.dtype, device=feats.device) for p in self.offsets]).gather(0, rids).unsqueeze(1)
        amps = feats.new_tensor(self._region_amps).gather(0, rids).unsqueeze(1)
        alpha = self._global_scale(xi_batch)
        d_off = self._delta_offsets(xi_batch).gather(1, rids.unsqueeze(1))
        t_scale = float(self.problem.T_scale)
        return float(self.problem.T_ref) + alpha * (t_scale * base_off + amps * raw) + t_scale * d_off

    def supports_batched_field(self) -> bool:
        return True

    def set_xi(self, xi_vec: np.ndarray) -> None:
        """Fija el vector paramétrico normalizado ``xi`` de longitud ``n_params``."""
        arr = np.asarray(xi_vec, dtype=np.float32).reshape(-1)
        if arr.size != self.n_params:
            raise ValueError(f"Se esperaba vector xi de longitud {self.n_params}, recibido {arr.size}.")
        self._xi_vec = arr

    def init_from_base_2d(
        self,
        base_model: BasePINNModel,
        func_transfer_steps: int = 300,
        lr: float = 3e-3,
        n_points: int = 256,
        sampling: str = "mixed",
        n_interface: int = 48,
        n_boundary: int = 48,
        grad_weight: float = 0.05,
        lbfgs_steps: int = 20,
    ) -> str:
        """Inicializa desde ``base_model`` por copia exacta de pesos o destilación Sobolev."""
        same_arch = (
            base_model.width == self.width
            and base_model.depth == self.depth
            and base_model.activation == self.activation
            and len(base_model.networks) == 1
            and len(self.networks) == 1
            and isinstance(base_model.networks[0][0], nn.Linear)
            and base_model.networks[0][0].in_features == self._base_in_features
            and base_model.networks[0][-1].out_features == len(self.problem.regions)
        )
        if same_arch:
            with torch.no_grad():
                for l_src, l_dst in zip(base_model.networks[0], self.networks[0]):
                    if isinstance(l_src, nn.Linear) and isinstance(l_dst, nn.Linear):
                        if l_src.in_features == self._base_in_features and l_dst.in_features == self._base_in_features + self.n_params:
                            l_dst.weight[:, : self._base_in_features].copy_(l_src.weight)
                            if self.n_params > 0:
                                l_dst.weight[:, self._base_in_features :].zero_()
                            l_dst.bias.copy_(l_src.bias)
                        elif l_src.weight.shape == l_dst.weight.shape:
                            l_dst.weight.copy_(l_src.weight)
                            l_dst.bias.copy_(l_src.bias)
                if hasattr(base_model, "offsets") and len(base_model.offsets) == len(self.offsets):
                    for p_src, p_dst in zip(base_model.offsets, self.offsets):
                        p_dst.copy_(p_src.to(dtype=p_dst.dtype, device=p_dst.device))
            self._zero_parametric_heads()
            print(f"[init_from_base_2d] Transferencia directa de pesos ({base_model.width}x{base_model.depth} -> {self.width}x{self.depth})")
            return "weights"

        base_model.eval()
        self.train()
        self.set_xi(np.zeros(self.n_params, dtype=np.float32))
        src_param = next(base_model.parameters())
        dst_param = next(self.parameters())
        src_dtype, src_device = src_param.dtype, src_param.device
        dst_dtype, dst_device = dst_param.dtype, dst_param.device
        region_pts = sample_multiscale_region_points(
            self.problem,
            points_per_region=int(n_points),
            n_interface=int(n_interface),
            n_boundary=int(n_boundary),
            rng=100,
            policy=sampling,
        )
        xy_all_np = np.vstack([region_pts[rg.id] for rg in self.problem.regions])
        rids_all_np = np.concatenate([np.full(len(region_pts[rg.id]), rg.id, dtype=np.int64) for rg in self.problem.regions])
        xy_src = torch.as_tensor(xy_all_np, dtype=src_dtype, device=src_device).requires_grad_(grad_weight > 0)
        rids_src = torch.as_tensor(rids_all_np, dtype=torch.long, device=src_device)
        tgt_T, _ = base_model.field_batched(xy_src, rids_src)
        if grad_weight > 0:
            tgt_grad = torch.autograd.grad(tgt_T.sum(), xy_src)[0].detach().to(device=dst_device, dtype=dst_dtype)
        else:
            tgt_grad = None
        tgt_T = tgt_T.detach().to(device=dst_device, dtype=dst_dtype)

        xy_dst = torch.as_tensor(xy_all_np, dtype=dst_dtype, device=dst_device).requires_grad_(grad_weight > 0)
        rids_dst = torch.as_tensor(rids_all_np, dtype=torch.long, device=dst_device)
        ft_params = list(self.networks.parameters()) + list(self.offsets.parameters())
        opt_ft = torch.optim.Adam(ft_params, lr=float(lr))
        sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_ft, T_max=max(int(func_transfer_steps), 1), eta_min=float(lr) * 0.05
        )
        last_mse_t, last_mse_g = 0.0, 0.0
        for _ in range(int(func_transfer_steps)):
            opt_ft.zero_grad(set_to_none=True)
            pred_T, _ = self.field_batched(xy_dst, rids_dst)
            mse_t = torch.nn.functional.mse_loss(pred_T, tgt_T)
            loss_ft = mse_t
            if grad_weight > 0 and tgt_grad is not None:
                pred_grad = torch.autograd.grad(pred_T.sum(), xy_dst, create_graph=True)[0]
                mse_g = torch.nn.functional.mse_loss(pred_grad, tgt_grad)
                loss_ft = loss_ft + float(grad_weight) * mse_g
                last_mse_g = float(mse_g.detach())
            loss_ft.backward()
            opt_ft.step()
            sched_ft.step()
            last_mse_t = float(mse_t.detach())

        if int(lbfgs_steps) > 0:
            opt_lbfgs = torch.optim.LBFGS(
                ft_params, lr=0.8, max_iter=5, history_size=20, line_search_fn="strong_wolfe"
            )
            def _closure():
                opt_lbfgs.zero_grad(set_to_none=True)
                p_t, _ = self.field_batched(xy_dst, rids_dst)
                m_t = torch.nn.functional.mse_loss(p_t, tgt_T)
                l_ft = m_t
                if grad_weight > 0 and tgt_grad is not None:
                    p_g = torch.autograd.grad(p_t.sum(), xy_dst, create_graph=True)[0]
                    m_g = torch.nn.functional.mse_loss(p_g, tgt_grad)
                    l_ft = l_ft + float(grad_weight) * m_g
                l_ft.backward()
                return l_ft
            for _ in range(int(lbfgs_steps)):
                opt_lbfgs.step(_closure)
            with torch.enable_grad():
                p_t, _ = self.field_batched(xy_dst, rids_dst)
                last_mse_t = float(torch.nn.functional.mse_loss(p_t, tgt_T).detach())
                if grad_weight > 0 and tgt_grad is not None:
                    p_g = torch.autograd.grad(p_t.sum(), xy_dst)[0]
                    last_mse_g = float(torch.nn.functional.mse_loss(p_g, tgt_grad).detach())

        if self.n_params > 0:
            with torch.no_grad():
                for l_dst in self.networks[0]:
                    if isinstance(l_dst, nn.Linear) and l_dst.in_features == self._base_in_features + self.n_params:
                        l_dst.weight[:, self._base_in_features :].zero_()
                        break
        self._zero_parametric_heads()
        print(
            f"[init_from_base_2d] Transferencia funcional Sobolev ({func_transfer_steps} pasos Adam, "
            f"grad_w={grad_weight}, sampling={sampling}, {len(xy_all_np)} pts) "
            f"{base_model.width}x{base_model.depth} ({base_model.activation}) -> "
            f"{self.width}x{self.depth} ({self.activation}) | MSE_T={last_mse_t:.4e} | MSE_grad={last_mse_g:.4e}"
        )
        return "functional"

    def _concat_xi(self, nxy: torch.Tensor) -> torch.Tensor:
        if self.n_params == 0:
            return nxy
        xi_t = torch.as_tensor(self._xi_vec, dtype=nxy.dtype, device=nxy.device).unsqueeze(0).expand(nxy.shape[0], -1)
        return torch.cat([nxy, xi_t], dim=-1)

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.input_coordinates(region, xy)
        raw = self.networks[0](self._concat_xi(features))[:, region.id : region.id + 1]
        xi_t = torch.as_tensor(self._xi_vec, dtype=xy.dtype, device=xy.device).unsqueeze(0)
        alpha = self._global_scale(xi_t)[0, 0]
        d_off = self._delta_offsets(xi_t)[0, region.id]
        t_scale = float(self.problem.T_scale)
        base_off = self.offsets[region.id].to(dtype=xy.dtype, device=xy.device)
        temp = float(self.problem.T_ref) + alpha * (t_scale * base_off + self._region_amps[region.id] * raw) + t_scale * d_off
        return temp, None

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del region_slices
        if len(xy) == 0:
            return xy.new_zeros((0, 1)), None
        rids = region_ids.to(device=xy.device, dtype=torch.long)
        feats = self.problem.coordinates_global_batched(
            xy,
            rids,
            unit_box=(self.input_normalization == "unit_box_v1"),
            mode=self.input_normalization,
        )
        raw = self.networks[0](self._concat_xi(feats)).gather(1, rids.unsqueeze(1))
        xi_t = torch.as_tensor(self._xi_vec, dtype=xy.dtype, device=xy.device).unsqueeze(0)
        alpha = self._global_scale(xi_t)[0, 0]
        d_off = self._delta_offsets(xi_t)[0].gather(0, rids).unsqueeze(1)
        base_off = torch.stack([p.to(dtype=xy.dtype, device=xy.device) for p in self.offsets]).gather(0, rids).unsqueeze(1)
        amps_vec = xy.new_tensor(self._region_amps).gather(0, rids).unsqueeze(1)
        t_scale = float(self.problem.T_scale)
        temp = float(self.problem.T_ref) + alpha * (t_scale * base_off + amps_vec * raw) + t_scale * d_off
        return temp, None


class ParametricProblemBridge(BasePINNModel):
    """Puente ligero por configuración LHS para evaluar ``ParametricDirectPINN`` en ``PhysicsObjective``."""

    model_kind = "parametric_problem_bridge"

    def __init__(self, prob_k: ThermalProblem2D, parent_model: ParametricDirectPINN, xi_k: np.ndarray) -> None:
        super().__init__(
            problem=prob_k,
            architecture=parent_model.architecture,
            width=parent_model.width,
            depth=parent_model.depth,
            activation=parent_model.activation,
            partition=parent_model.partition,
            formulation="strong",
            input_normalization="region_coordinates",
        )
        self.parent_model = parent_model
        self.xi_k = np.asarray(xi_k, dtype=np.float32)

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.parent_model.problem = self.problem
        self.parent_model.set_xi(self.xi_k)
        return self.parent_model.field(region, xy)

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.parent_model.problem = self.problem
        self.parent_model.set_xi(self.xi_k)
        return self.parent_model.field_batched(xy, region_ids, region_slices=region_slices)


class PurePDEParametricM0R(BasePINNModel):
    """Extensión paramétrica 6D pura mediante modulación afín FiLM por región sobre ``M0R``."""

    model_kind = "pure_pde_parametric_m0r"

    def __init__(
        self,
        problem: ThermalProblem2D,
        base_model: BasePINNModel,
        n_params: int,
        n_regions: int,
        architecture: str | None = None,
        width: int | None = None,
        depth: int | None = None,
        activation: str | None = None,
        film_width: int = 48,
        film_depth: int = 2,
    ) -> None:
        super().__init__(
            problem=problem,
            architecture=architecture or f"{base_model.architecture}_PURE_PDE",
            width=int(width if width is not None else base_model.width),
            depth=int(depth if depth is not None else base_model.depth),
            activation=str(activation if activation is not None else base_model.activation),
            partition=base_model.partition,
            formulation="strong",
            input_normalization="region_coordinates",
        )
        self.trunk = copy.deepcopy(base_model)
        self.n_regions = int(n_regions)
        self.film_net = build_mlp(int(n_params), int(film_width), int(film_depth), 2 * self.n_regions, "tanh")
        with torch.no_grad():
            self.film_net[-1].weight.mul_(0.02)
            self.film_net[-1].bias.zero_()
        self._xi_vec = np.zeros(int(n_params), dtype=np.float32)
        self._soil_id = int(problem.regions[0].id)

    def set_xi(self, xi_vec: np.ndarray) -> None:
        """Fija el vector paramétrico normalizado ``xi``."""
        self._xi_vec = np.asarray(xi_vec, dtype=np.float32)

    def _film_params(self, xi_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.film_net(xi_t)
        gamma = torch.clamp(raw[..., : self.n_regions], -1.5, 1.5)
        beta = raw[..., self.n_regions :].clone()
        beta[..., self._soil_id] = 0.0
        return torch.exp(gamma), 50.0 * beta

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        t_tr, _ = self.trunk.field(region, xy)
        xi_t = torch.as_tensor(self._xi_vec, dtype=xy.dtype, device=xy.device).unsqueeze(0)
        s_all, b_all = self._film_params(xi_t)
        t_ref = float(self.problem.T_ref)
        return t_ref + s_all[0, region.id] * (t_tr - t_ref) + b_all[0, region.id], None

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        t_tr, _ = self.trunk.field_batched(xy, region_ids, region_slices=region_slices)
        xi_t = torch.as_tensor(self._xi_vec, dtype=xy.dtype, device=xy.device).unsqueeze(0)
        s_all, b_all = self._film_params(xi_t)
        ridx = region_ids.long()
        t_ref = float(self.problem.T_ref)
        return t_ref + s_all[0].gather(0, ridx).unsqueeze(1) * (t_tr - t_ref) + b_all[0].gather(0, ridx).unsqueeze(1), None


class PurePDEBridge(BasePINNModel):
    """Puente ligero por configuración LHS para que ``PhysicsObjective`` cachee su propio ``prob_k``."""

    model_kind = "pure_pde_bridge"

    def __init__(self, prob_k: ThermalProblem2D, parent_model: PurePDEParametricM0R, xi_k: np.ndarray) -> None:
        super().__init__(
            problem=prob_k,
            architecture=parent_model.architecture,
            width=parent_model.width,
            depth=parent_model.depth,
            activation=parent_model.activation,
            partition=parent_model.partition,
            formulation="strong",
            input_normalization=parent_model.input_normalization,
        )
        self.parent_model = parent_model
        self.xi_k = np.asarray(xi_k, dtype=np.float32)

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.parent_model.problem = self.problem
        self.parent_model.trunk.problem = self.problem
        self.parent_model.set_xi(self.xi_k)
        return self.parent_model.field(region, xy)

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.parent_model.problem = self.problem
        self.parent_model.trunk.problem = self.problem
        self.parent_model.set_xi(self.xi_k)
        return self.parent_model.field_batched(xy, region_ids, region_slices=region_slices)


class HybridNoIECParametricM0R(nn.Module):
    """Modelo híbrido multifidelidad sin prior IEC 60287 que predice ``R_th,2D(xi)``."""

    def __init__(
        self,
        in_coord: int,
        n_params: int,
        width: int,
        depth: int,
        n_regions: int,
        rth_width: int = 48,
        rth_depth: int = 3,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.spatial_net = build_mlp(in_coord + n_params, width, depth, n_regions, activation)
        self.rth_net = build_mlp(n_params, rth_width, rth_depth, 1, activation)

    def forward_rth(self, xi_t: torch.Tensor) -> torch.Tensor:
        """Devuelve la resistencia térmica equivalente positiva ``R_th,2D(xi)``."""
        return torch.exp(self.rth_net(xi_t).squeeze(-1))


class PhysicsResidualParametricM0R(nn.Module):
    """Modelo híbrido multifidelidad con prior analítico IEC 60287 para ``T4_2D(xi)``."""

    def __init__(
        self,
        in_coord: int,
        n_params: int,
        width: int,
        depth: int,
        n_regions: int,
        corr_width: int = 32,
        corr_depth: int = 2,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.in_coord = int(in_coord)
        self.spatial_net = build_mlp(self.in_coord + n_params, width, depth, n_regions, activation)
        self.corr_t4_net = build_mlp(n_params, corr_width, corr_depth, 1, activation)
        with torch.no_grad():
            self.corr_t4_net[-1].weight.mul_(0.05)
            self.corr_t4_net[-1].bias.zero_()

    def init_spatial_from_base(self, base_model: BasePINNModel) -> None:
        """Copia los pesos espaciales de ``base_model.networks[0]`` a la subred paramétrica."""
        with torch.no_grad():
            for i, (s_m, t_m) in enumerate(zip(base_model.networks[0], self.spatial_net)):
                if isinstance(s_m, nn.Linear) and isinstance(t_m, nn.Linear):
                    if i == 0:
                        c = min(self.in_coord, s_m.weight.shape[1])
                        t_m.weight[:, :c].copy_(s_m.weight[:, :c])
                        t_m.weight[:, c:].mul_(0.05)
                        t_m.bias.copy_(s_m.bias)
                    elif s_m.weight.shape == t_m.weight.shape:
                        t_m.weight.copy_(s_m.weight)
                        t_m.bias.copy_(s_m.bias)

    def predict_t4_2d(self, xi_t: torch.Tensor, t4_iec_steady: torch.Tensor) -> torch.Tensor:
        """Aplica una corrección multiplicativa acotada sobre ``t4_iec_steady``."""
        return t4_iec_steady * (1.0 + 0.45 * torch.tanh(self.corr_t4_net(xi_t).squeeze(-1)))


# Alias de compatibilidad hacia atrás
Direct9DPINN = ParametricDirectPINN
Bridge9D = ParametricProblemBridge
PhysicsResidualParametricM0R6D = PhysicsResidualParametricM0R
