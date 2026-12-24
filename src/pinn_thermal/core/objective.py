"""Función objetivo física adimensional compartida por todos los modelos PINN.

Evalúa cada término normalizado por las escalas físicas propias de cada subregión:
- ``pde``: residuo ``-div(k grad T) - Q`` en cada región (o ``div(q) - Q`` en M2).
- ``constitutive``: ley de Fourier ``q + k grad T = 0`` (solo en formulaciones mixtas).
- ``interface_temperature``: continuidad de temperatura ``[T] = 0`` entre regiones vecinas.
- ``interface_flux``: continuidad de flujo normal ``[q · n] = 0`` entre regiones vecinas.
- ``dirichlet``, ``neumann``, ``robin``: condiciones de contorno externas.
- ``energy``: balance energético regional entre potencia generada y flujos de borde.

Ningún término lee soluciones FEM ni referencias analíticas.

Referencias académicas (trazabilidad R4):
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks:
  A deep learning framework for solving forward and inverse problems involving nonlinear
  partial differential equations. *J. Comput. Phys.*, 378, 686-707.
  DOI: 10.1016/j.jcp.2018.10.045 (función de pérdida compuesta por residuos físicos).
- Jagtap, A. D., Kharazmi, E., & Karniadakis, G. E. (2020). Conservative physics-informed
  neural networks on discrete domains for conservation laws (cPINN). *CMAME*, 365, 113028.
  DOI: 10.1016/j.cma.2020.113028 (continuidad de flujo, temperatura y balance energético).
- Jagtap, A. D., & Karniadakis, G. E. (2020). Extended physics-informed neural networks
  (XPINNs). *Commun. Comput. Phys.*, 28(5), 2002-2041. DOI: 10.4208/cicp.OA-2020-0164.
- Gladstone, R. J., Nabian, M. A., Sukumar, N., Srivastava, A., & Meidani, H. (2022).
  FO-PINNs: A first-order formulation for physics informed neural networks. arXiv:2210.14320,
  DOI: 10.48550/arXiv.2210.14320 (referenciado en el registro base previo como
  arXiv:2211.09321) (residuo mixto).
- Anagnostopoulos, S. J., Toscano, J. D., Stergiopulos, N., & Karniadakis, G. E. (2024).
  Residual-based attention in physics-informed neural networks. *CMAME*, 421, 116805.
  DOI: 10.1016/j.cma.2024.116805 (atención RBA por región).
- McClenny, L. D., & Braga-Neto, U. M. (2023). Self-adaptive physics-informed neural
  networks. *J. Comput. Phys.*, 474, 111722 (arXiv:2009.04544) (pesos autoadaptativos SA).
- Hu, W.-F., Lin, T.-S., & Lai, M.-C. (2022). A discontinuity capturing shallow neural
  network for elliptic interface problems (DCSNN). *J. Comput. Phys.*, 469, 111576.
  DOI: 10.1016/j.jcp.2022.111576 (evaluación global por lotes con indicador regional).
- Tseng, Y.-H., Lin, T.-S., Hu, W.-F., & Lai, M.-C. (2023). A cusp-capturing PINN for
  elliptic interface problems (CUSP-PINN). *J. Comput. Phys.*, 491, 112359.
  DOI: 10.1016/j.jcp.2023.112359 (batching global continuo con características de cúspide).
- Sukumar, N., & Srivastava, A. (2022). Exact imposition of boundary conditions with
  distance functions in physics-informed deep neural networks. *CMAME*, 389, 114333.
  DOI: 10.1016/j.cma.2021.114333 (guardia de independencia regional en fronteras exactas).
- Bergman, T. L., Lavine, A. S., Incropera, F. P., & DeWitt, D. P. (2018).
  *Fundamentals of Heat and Mass Transfer* (8th ed.). Wiley, ISBN 978-1119353881.
- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S.
  (2019). PyTorch: An imperative style, high-performance deep learning library.
  *Adv. Neural Inf. Process. Syst.*, 32, 8024-8035 (licencia BSD-3-Clause,
  https://github.com/pytorch/pytorch; batching autograd y caché de tensores).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
from typing import Any

import numpy as np
import torch

from pinn_thermal.core.attention import BaseAttention, build_attention
from pinn_thermal.core.base_model import BasePINNModel
from pinn_thermal.core.fields import ConstantField
from pinn_thermal.core.physics import derived_flux, gradients, heat_residual, mixed_residual
from pinn_thermal.core.problem import (
    BoundaryPiece,
    INTERFACE_MARGIN_FACTOR,
    InterfaceCloud,
    LOG_RADIAL_AREA_RATIO_THRESHOLD,
    RegionSpec,
    ThermalProblem2D,
)
from pinn_thermal.core.shapes import ANNULUS_LOG_RATIO_THRESHOLD

DEFAULT_WEIGHTS: dict[str, float] = {
    "pde": 1.0,
    "constitutive": 15.0,  # Calibrado para balanceo residual mixto FO-PINN (Gladstone et al., 2022, arXiv:2210.14320)
    "interface_temperature": 100.0,
    "interface_flux": 100.0,
    "dirichlet": 100.0,
    "neumann": 10.0,
    "robin": 10.0,
    "energy": 0.0,
}
LOSS_TERMS: tuple[str, ...] = tuple(DEFAULT_WEIGHTS)
FOCUS_CRITERIA: tuple[str, ...] = ("residual", "gradient", "mixed")


def _linear_layers(module: torch.nn.Module) -> list[torch.nn.Linear]:
    return [m for m in module.modules() if isinstance(m, torch.nn.Linear)]


def _has_region_independent_bcs(problem: ThermalProblem2D, model: BasePINNModel) -> bool:
    """Verifica si los bordes Neumann/Robin de un envoltorio exacto poseen propietario único.

    Evita agrupar en un solo lote global los casos donde ``_boundary_conductivity``
    depende de qué región toca un lado natural compartido (p. ej., ``two_layer_slab``).
    """
    m_sides = [s for s, c in problem.doc["boundaries"].items() if c["type"] in ("neumann", "robin")]
    if not m_sides:
        return True
    side_owners = getattr(model, "_side_owners", None)
    if not isinstance(side_owners, dict):
        return False
    return all(len(side_owners.get(s, ())) == 1 for s in m_sides)


def flux_fields(
    model: BasePINNModel,
    region: RegionSpec,
    xy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Devuelve ``(T, flujo_primario, flujo_derivado_Fourier, k)`` en ``xy``."""
    T, predicted = model.field(region, xy)
    k = model.problem.conductivity(region, xy)
    derived = derived_flux(T, xy, k)
    return T, (derived if predicted is None else predicted), derived, k


class PhysicsObjective:
    """Evaluador adimensional de residuos físicos con soporte para muestreo focalizado y currículum."""

    def __init__(
        self,
        model: BasePINNModel,
        n_interior: int = 512,
        n_layer: int = 256,
        n_face: int = 128,
        n_boundary: int = 128,
        seed: int = 11,
        sampling: str = "mixed",
        weights: dict[str, float] | None = None,
        attention: str | None = None,
        exact_energy: bool = False,
        focused: bool = False,
        focus_criterion: str = "residual",
        focus_surfaces: bool = True,
        initial_fraction: float | None = None,
        use_cuda_streams: bool = True,
        area_quadrature: bool = False,
        corner_attenuation_beta: float = 0.0,
        dtn_farfield_sides: tuple[str, ...] | list[str] = (),
    ) -> None:
        self.model = model
        self.problem = problem = model.problem
        self.seed = int(seed)
        self.sampling = sampling
        self.focus_criterion = focus_criterion
        self.focus_surfaces = bool(focus_surfaces)
        if focus_criterion not in FOCUS_CRITERIA:
            raise ValueError(f"focus_criterion debe ser uno de {FOCUS_CRITERIA}.")
        self.area_quadrature = bool(area_quadrature)
        self.corner_attenuation_beta = float(corner_attenuation_beta)
        if not np.isfinite(self.corner_attenuation_beta) or self.corner_attenuation_beta < 0.0:
            raise ValueError("corner_attenuation_beta debe ser finito y >= 0.0.")
        dtn_sides = tuple(str(s).strip().lower() for s in dtn_farfield_sides)
        invalid_dtn = [s for s in dtn_sides if s not in ("left", "right", "bottom", "top")]
        if invalid_dtn:
            raise ValueError(f"Lados inválidos en dtn_farfield_sides: {invalid_dtn}.")
        self.dtn_farfield_sides: tuple[str, ...] = dtn_sides
        self._incompatible_corners: tuple[tuple[float, float], ...] = (
            problem.incompatible_dirichlet_robin_corners() if self.corner_attenuation_beta > 0.0 else ()
        )
        x0_b, x1_b, y0_b, y1_b = problem.bounds
        self._corner_length_scale: float = max(0.05 * min(x1_b - x0_b, y1_b - y0_b), 1e-6)

        self.counts = {r.id: (int(n_interior) if r.kind == "soil" else int(n_layer)) for r in problem.regions}
        if initial_fraction is not None and (not np.isfinite(initial_fraction) or not 0.0 < initial_fraction <= 1.0):
            raise ValueError("initial_fraction debe ser finito y estar en (0, 1].")
        if initial_fraction is not None and attention is not None:
            raise ValueError("El crecimiento progresivo de puntos no es compatible con atención adaptativa.")

        self.face_count = int(n_face)
        self.boundary_count = int(n_boundary)
        self.weights = dict(DEFAULT_WEIGHTS, **(weights or {}))
        unknown = set(self.weights) - set(LOSS_TERMS)
        if unknown or any(not np.isfinite(v) or v < 0 for v in self.weights.values()):
            raise ValueError(f"Pesos inválidos en función objetivo: {sorted(unknown)}.")

        self.exact_constraints = bool(getattr(model, "exact_constraints", False))
        self.exact_energy = bool(exact_energy) and self.exact_constraints
        if self.exact_constraints:
            if self.weights["pde"] <= 0:
                raise ValueError("Los modelos exactos requieren peso positivo en el término 'pde'.")
            kept = ("pde", "interface_flux", "energy") if self.exact_energy else ("pde", "interface_flux")
            self.weights = {name: (self.weights[name] if name in kept else 0.0) for name in LOSS_TERMS}

        self.focused = bool(focused)
        ref = next(model.parameters())
        self.tensor = lambda arr: torch.as_tensor(np.asarray(arr), dtype=ref.dtype, device=ref.device).clone().detach().requires_grad_(True)

        init_counts = {
            r.id: (
                self.counts[r.id]
                if initial_fraction is None
                else max(1, int(np.ceil(self.counts[r.id] * initial_fraction)))
            )
            for r in problem.regions
        }
        self.interior: dict[int, torch.Tensor] = {
            r.id: self.tensor(
                self._focused_points(r, seed + 7919 * r.id, init_counts[r.id])
                if self.focused
                else problem.sample_interior(r, init_counts[r.id], seed + 7919 * r.id, sampling)
            )
            for r in problem.regions
        }
        self.sources: dict[int, torch.Tensor] = {
            r.id: problem.source(r, self.interior[r.id]).detach() for r in problem.regions
        }
        self.faces: list[tuple[InterfaceCloud, torch.Tensor, torch.Tensor, torch.Tensor]] = (
            self._surface_clouds("face", n_face, seed + 104729)
            if self.focused and self.focus_surfaces
            else [
                self._surface_entry("face", f, f.xy, f.normal, self._right_xy(f))
                for f in problem.faces(n_face)
            ]
        )
        self.pieces: list[tuple[BoundaryPiece, torch.Tensor, torch.Tensor]] = (
            self._surface_clouds("piece", n_boundary, seed + 209759)
            if self.focused and self.focus_surfaces
            else [(p, self.tensor(p.xy), self.tensor(p.normal)) for p in problem.pieces(n_boundary)]
        )
        self.attention: BaseAttention | None = (
            None
            if attention is None
            else build_attention(
                attention,
                {r.name: len(self.interior[r.id]) for r in problem.regions},
                dtype=ref.dtype,
                device=ref.device,
            )
        )
        self.residuals: dict[str, torch.Tensor] = {}
        self.resampling_count: int = 0
        self._full_interior = self.interior
        self._full_sources = self.sources
        self.point_fraction: float = 1.0
        self.optimized_pde: torch.Tensor = torch.zeros((), dtype=ref.dtype, device=ref.device)
        self.source_scale: torch.Tensor | float = 1.0

        self._region_scales: tuple[dict[str, float], ...] = tuple(problem.scales(r) for r in problem.regions)
        self._region_amps: tuple[float, ...] = tuple(float(problem.amplitude(r, "region")) for r in problem.regions)
        self._region_is_const_k: tuple[bool, ...] = tuple(
            isinstance(r.conductivity_spec, ConstantField) for r in problem.regions
        )
        self._all_const_k_interior: bool = all(self._region_is_const_k)
        self._skip_pieces: bool = bool(self.exact_constraints and not self.exact_energy)
        self._global_batch_mode: str | None = self._resolve_global_batch_mode()
        self.use_cuda_streams: bool = bool(use_cuda_streams)
        self._stream_int: Any = None
        self._stream_surf: Any = None
        self._parallel_executor: ThreadPoolExecutor | None = None
        self._disjoint_region_params: bool = self._check_disjoint_region_params()
        self._cable_region_groups: tuple[tuple[int, ...], ...] = tuple(
            tuple(int(layer.region_id) for layer in cable.layers)
            for cable in problem.cable_layout
            if cable.layers
        )

        self._rebuild_interior_cache()
        self._rebuild_surface_cache()

    def _scaled_source(self, tensor: torch.Tensor) -> torch.Tensor:
        sc = self.source_scale
        if isinstance(sc, (int, float)) and sc == 1.0:
            return tensor
        if isinstance(sc, torch.Tensor):
            return tensor * sc.to(device=tensor.device, dtype=tensor.dtype)
        return tensor * float(sc)

    def _energy_loss_from_balance(self, balance_vec: torch.Tensor) -> torch.Tensor:
        """Balance energético regional, por cada cable completo y global de frontera externa."""
        inv_p = 1.0 / max(float(self.problem.power_scale), 1e-12)
        loss = ((balance_vec * inv_p) ** 2).sum() + (balance_vec.sum() * inv_p) ** 2
        for group in self._cable_region_groups:
            cable_bal = sum(balance_vec[rid] for rid in group)
            loss = loss + (cable_bal * inv_p) ** 2
        return loss

    def _check_disjoint_region_params(self) -> bool:
        """Verifica si cada región posee subredes y sesgos disjuntos para ``backward()`` paralelo."""
        model = self.model
        if (
            getattr(model, "partition", "") != "region"
            or getattr(model, "exact_constraints", False)
            or type(model).__name__ == "ChainedPINN"
            or len(self.problem.regions) < 2
        ):
            return False
        nets = getattr(model, "networks", None)
        offs = getattr(model, "offsets", None)
        if not isinstance(nets, torch.nn.ModuleList) or not isinstance(offs, torch.nn.ParameterList):
            return False
        if len(offs) != len(self.problem.regions):
            return False
        covered = sum(p.numel() for p in nets.parameters()) + sum(p.numel() for p in offs)
        total_p = sum(p.numel() for p in model.parameters())
        if covered != total_p:
            return False
        reg_windows = getattr(model, "_region_windows", None)
        if isinstance(reg_windows, dict):
            seen: set[int] = set()
            for r in self.problem.regions:
                for win in reg_windows.get(r.id, ()):
                    idx = int(win.net_idx)
                    if idx in seen:
                        return False
                    seen.add(idx)
            return True
        return len(nets) == len(self.problem.regions)

    def _resolve_global_batch_mode(self) -> str | None:
        """Determina el despacho vectorizado seguro para modelos globales (Hu et al., 2022; Tseng et al., 2023)."""
        model = self.model
        if model.supports_batched_field():
            return "custom_batched"
        if type(model).__name__ == "ChainedPINN" or getattr(model, "model_kind", "") == "chained":
            return None
        if getattr(model, "partition", "") != "global":
            return None

        kind = getattr(model, "model_kind", "")
        n_reg = len(self.problem.regions)
        n_lvl = len(self.problem._level_set_specs())

        if kind in ("baseline_global", "cusp_global"):
            nets = getattr(model, "networks", None)
            offs = getattr(model, "offsets", None)
            if nets is not None and offs is not None and len(nets) == 1 and len(offs) == 1 and not model.mixed:
                lins = _linear_layers(nets[0])
                exp_in = 2 if kind == "baseline_global" else (2 + n_lvl)
                if lins and lins[0].in_features == exp_in and lins[-1].out_features == 1:
                    return "direct_global"
            return None

        if kind in ("exact_boundary", "exact_corrector"):
            base = getattr(model, "base_model", None)
            base_kind = getattr(base, "model_kind", "") if base is not None else ""
            if (
                base is not None
                and base_kind in ("baseline_global", "cusp_global")
                and _has_region_independent_bcs(self.problem, model)
                and not model.mixed
            ):
                nets = getattr(base, "networks", None)
                offs = getattr(base, "offsets", None)
                if nets is not None and offs is not None and len(nets) == 1 and len(offs) == 1:
                    lins = _linear_layers(nets[0])
                    exp_in = 2 if base_kind == "baseline_global" else (2 + n_lvl)
                    if lins and lins[0].in_features == exp_in and lins[-1].out_features == 1:
                        return "direct_global"
            return None

        if kind in ("global_region_scaled", "cusp_region_scaled"):
            nets = getattr(model, "networks", None)
            offs = getattr(model, "offsets", None)
            exp_in = self.problem.input_size(self.problem.regions[0], "global") + (
                n_lvl if kind == "cusp_region_scaled" else 0
            )
            if (
                nets is not None
                and offs is not None
                and len(nets) == 1
                and len(offs) == n_reg
                and not model.mixed
                and model.input_normalization in ("region_coordinates", "unit_box_v1", "trench_conformal")
                and (kind != "cusp_region_scaled" or hasattr(model, "_length_scale"))
            ):
                lins = _linear_layers(nets[0])
                if lins and lins[0].in_features == exp_in and lins[-1].out_features == n_reg:
                    return kind
            return None

        return None

    def _compute_region_interior_weights(self, region: RegionSpec, xy: torch.Tensor) -> torch.Tensor | None:
        """Pesos de cuadratura por área/Jacobiano y atenuación d_esquina^beta (media unitaria)."""
        use_corner = self.corner_attenuation_beta > 0.0 and bool(self._incompatible_corners)
        if (not self.area_quadrature and not use_corner) or len(xy) == 0:
            return None

        w = xy.new_ones((len(xy), 1))
        if self.area_quadrature:
            s = region.shape
            if (
                s.shape_type == "annulus"
                and self.sampling == "mixed"
                and (float(s.outer_radius_m) / float(s.inner_radius_m)) > ANNULUS_LOG_RATIO_THRESHOLD  # type: ignore[attr-defined]
            ):
                ri, ro = float(s.inner_radius_m), float(s.outer_radius_m)  # type: ignore[attr-defined]
                center = xy.new_tensor(s.center).unsqueeze(0)  # type: ignore[attr-defined]
                diff = xy[:, :2] - center
                r2 = (diff * diff).sum(dim=1, keepdim=True).clamp_min(ri * ri)
                inv_den = (ro * ro - ri * ri) / (2.0 * math.log(ro / ri))
                w_area = (1.0 / (0.5 + 0.5 * inv_den / r2)).clamp_min(1e-6).pow(0.5).clamp(0.25, 2.5)
                w = w * w_area
            elif s.shape_type == "rectangle" and self.problem.source_disks and (self.sampling == "mixed" or self.focused):
                x0, x1, y0, y1 = self.problem.bounds
                dom_area = max((x1 - x0) * (y1 - y0), 1e-12)
                anchors = (
                    [(c.center, float(c.radius)) for c in self.problem.cable_layout]
                    if self.problem.cable_layout
                    else [(tuple(d.center), float(d.radius_m)) for d in self.problem.source_disks]  # type: ignore[attr-defined]
                )
                max_r = max((r for _, r in anchors), default=0.0)
                area_ratio = dom_area / max(math.pi * max_r * max_r, 1e-12)
                if self.focused or area_ratio > LOG_RADIAL_AREA_RATIO_THRESHOLD:
                    a_reg = max(float(self.problem.areas.get(region.id, dom_area)), 1e-12)
                    has_var_k = hasattr(region.conductivity_spec, "expression")
                    frac_uni = 0.5 if self.focused else (0.45 if has_var_k else 0.55)
                    frac_log = 1.0 - frac_uni
                    span_dom = max(x1 - x0, y1 - y0, 1.0)
                    margin_log = s.interior_margin(span_dom, INTERFACE_MARGIN_FACTOR)
                    r_max = max(0.5 * min(x1 - x0, y1 - y0), 4.0 * max_r)
                    centers = xy.new_tensor([a[0] for a in anchors]).unsqueeze(0)
                    r_lo_arr = xy.new_tensor([[max(a[1] + margin_log, 1e-6) for a in anchors]])
                    r_hi_arr = torch.clamp(r_lo_arr * 1.5, min=r_max)
                    log_span = torch.log(r_hi_arr / r_lo_arr).clamp_min(1e-6)
                    diff = xy[:, None, :2] - centers
                    r2 = (diff * diff).sum(dim=2).clamp(min=r_lo_arr * r_lo_arr, max=r_hi_arr * r_hi_arr)
                    p_log = (1.0 / (2.0 * math.pi * r2 * log_span)).mean(dim=1, keepdim=True)
                    p_mix = (frac_uni / a_reg) + frac_log * p_log
                    w_area = ((1.0 / a_reg) / p_mix.clamp_min(1e-18)).clamp_min(1e-6).pow(0.5).clamp(0.25, 2.5)
                    w = w * w_area

        if use_corner:
            corners_t = xy.new_tensor(self._incompatible_corners).unsqueeze(0)
            diff_c = xy[:, None, :2] - corners_t
            d_c = torch.sqrt((diff_c * diff_c).sum(dim=2).clamp_min(1e-24))
            att = torch.tanh(d_c / self._corner_length_scale).clamp_min(1e-4).pow(self.corner_attenuation_beta)
            w = w * att.prod(dim=1, keepdim=True)

        return (w / w.mean().clamp_min(1e-12)).detach()

    def _surface_corner_weights(self, xy: torch.Tensor) -> torch.Tensor | None:
        """Atenuación normalizada en piezas de frontera próximas a esquinas Dirichlet-Robin incompatibles."""
        if self.corner_attenuation_beta <= 0.0 or not self._incompatible_corners or len(xy) == 0:
            return None
        corners_t = xy.new_tensor(self._incompatible_corners).unsqueeze(0)
        diff_c = xy[:, None, :2] - corners_t
        d_c = torch.sqrt((diff_c * diff_c).sum(dim=2).clamp_min(1e-24))
        att = torch.tanh(d_c / self._corner_length_scale).clamp_min(1e-4).pow(self.corner_attenuation_beta)
        w = att.prod(dim=1, keepdim=True)
        return (w / w.mean().clamp_min(1e-12)).detach()

    def _rebuild_interior_cache(self) -> None:
        """Reconstruye los tensores interiores contiguos y segmentos de conductividad constante."""
        ref = next(self.model.parameters())
        device, dtype = ref.device, ref.dtype
        self._region_amps_vec = torch.tensor(self._region_amps, dtype=dtype, device=device)
        self._init_balance_vec = torch.tensor(
            [-float(self.problem.region_power[r.id]) for r in self.problem.regions],
            dtype=dtype,
            device=device,
        )

        xy_parts: list[torch.Tensor] = []
        src_parts: list[torch.Tensor] = []
        rid_parts: list[torch.Tensor] = []
        inv_div_parts: list[torch.Tensor] = []
        inv_flux_parts: list[torch.Tensor] = []
        inv_count_parts: list[torch.Tensor] = []
        quad_w_parts: list[torch.Tensor] = []
        quad_w_dict: dict[int, torch.Tensor] = {}
        has_any_quad_w = False
        slices: list[tuple[RegionSpec, int, int]] = []
        const_k_dict: dict[int, torch.Tensor] = {}
        k_runs: list[tuple[bool, RegionSpec | None, int, int, torch.Tensor | None]] = []

        cursor = 0
        const_buf: list[torch.Tensor] = []
        const_start = 0
        for region in self.problem.regions:
            xy_r = self.interior[region.id]
            if xy_r.device != device or xy_r.dtype != dtype:
                xy_r = xy_r.to(device=device, dtype=dtype).detach().clone().requires_grad_(True)
                self.interior[region.id] = xy_r
            src_r = self.sources[region.id]
            if src_r.device != device or src_r.dtype != dtype:
                src_r = src_r.to(device=device, dtype=dtype).detach()
                self.sources[region.id] = src_r
            n_r = len(xy_r)
            start, end = cursor, cursor + n_r
            cursor = end
            slices.append((region, start, end))
            xy_parts.append(xy_r)
            src_parts.append(src_r)
            rid_parts.append(torch.full((n_r,), region.id, dtype=torch.long, device=device))

            w_r = self._compute_region_interior_weights(region, xy_r)
            if w_r is not None:
                has_any_quad_w = True
                quad_w_dict[region.id] = w_r
                quad_w_parts.append(w_r)
            else:
                quad_w_parts.append(torch.ones((n_r, 1), dtype=dtype, device=device))

            scales = self._region_scales[region.id]
            inv_div_parts.append(torch.full((n_r, 1), 1.0 / float(scales["divergence"]), dtype=dtype, device=device))
            if self.model.mixed:
                inv_flux_parts.append(torch.full((n_r, 1), 1.0 / float(scales["flux"]), dtype=dtype, device=device))
                inv_count_parts.append(torch.full((n_r, 1), 1.0 / max(n_r, 1), dtype=dtype, device=device))

            if self._region_is_const_k[region.id]:
                k_val = float(region.conductivity_spec.value)  # type: ignore[attr-defined]
                k_seg = torch.full((n_r, 1), k_val, dtype=dtype, device=device)
                const_k_dict[region.id] = k_seg
                if not const_buf:
                    const_start = start
                const_buf.append(k_seg)
            else:
                if const_buf:
                    k_runs.append((True, None, const_start, start, torch.cat(const_buf, dim=0)))
                    const_buf.clear()
                k_runs.append((False, region, start, end, None))

        if const_buf:
            k_runs.append((True, None, const_start, cursor, torch.cat(const_buf, dim=0)))

        self._int_slices = tuple(slices)
        self._int_const_k_dict = const_k_dict
        self._int_k_segments = tuple(k_runs)
        self._int_quad_weights_dict = quad_w_dict
        if xy_parts:
            self._int_xy = torch.cat(xy_parts, dim=0).detach().clone().requires_grad_(True)
            self._int_src = torch.cat(src_parts, dim=0).detach()
            self._int_rids = torch.cat(rid_parts, dim=0)
            self._int_inv_div = torch.cat(inv_div_parts, dim=0)
            self._int_quad_weights = torch.cat(quad_w_parts, dim=0) if has_any_quad_w else None
            self._int_inv_flux = torch.cat(inv_flux_parts, dim=0) if self.model.mixed else None
            self._int_inv_counts = torch.cat(inv_count_parts, dim=0) if self.model.mixed else None
            self._int_const_k_all = (
                torch.cat([const_k_dict[r.id] for r in self.problem.regions], dim=0)
                if self._all_const_k_interior
                else None
            )
        else:
            self._int_xy = torch.empty((0, 2), dtype=dtype, device=device, requires_grad=True)
            self._int_src = torch.empty((0, 1), dtype=dtype, device=device)
            self._int_rids = torch.empty((0,), dtype=torch.long, device=device)
            self._int_inv_div = torch.empty((0, 1), dtype=dtype, device=device)
            self._int_quad_weights = None
            self._int_inv_flux = torch.empty((0, 1), dtype=dtype, device=device) if self.model.mixed else None
            self._int_inv_counts = torch.empty((0, 1), dtype=dtype, device=device) if self.model.mixed else None
            self._int_const_k_all = torch.empty((0, 1), dtype=dtype, device=device) if self._all_const_k_interior else None

    def _rebuild_surface_cache(self) -> None:
        """Precalcula nubes superficiales contiguas, conductividades ``k`` y objetivos BC desconectados."""
        ref = next(self.model.parameters())
        device, dtype = ref.device, ref.dtype
        problem = self.problem
        self._face_inv_T_scale = 1.0 / float(problem.T_scale)

        fl_xy_parts: list[torch.Tensor] = []
        fr_xy_parts: list[torch.Tensor] = []
        fl_k_parts: list[torch.Tensor] = []
        fr_k_parts: list[torch.Tensor] = []
        fl_rid_parts: list[torch.Tensor] = []
        fr_rid_parts: list[torch.Tensor] = []
        f_norm_parts: list[torch.Tensor] = []
        f_inv_scale_parts: list[torch.Tensor] = []
        f_inv_count_parts: list[torch.Tensor] = []
        f_weight_parts: list[torch.Tensor] = []
        fl_inv_flux_parts: list[torch.Tensor] = []
        fr_inv_flux_parts: list[torch.Tensor] = []

        n_face_pts = 0
        for face, xy_f, normal_f, xy_right_f in self.faces:
            xy_l = xy_f.to(device=device, dtype=dtype)
            xy_r = xy_right_f.to(device=device, dtype=dtype)
            n_t = normal_f.to(device=device, dtype=dtype).detach()
            left, right = problem.regions[face.left], problem.regions[face.right]
            n_pts = len(xy_l)
            n_face_pts += n_pts
            fl_xy_parts.append(xy_l)
            fr_xy_parts.append(xy_r)
            fl_k_parts.append(problem.conductivity(left, xy_l).detach())
            fr_k_parts.append(problem.conductivity(right, xy_r).detach())
            fl_rid_parts.append(torch.full((n_pts,), left.id, dtype=torch.long, device=device))
            fr_rid_parts.append(torch.full((n_pts,), right.id, dtype=torch.long, device=device))
            f_norm_parts.append(n_t)
            f_scale = float(problem.interface_flux_scale(face))
            f_inv_scale_parts.append(torch.full((n_pts, 1), 1.0 / f_scale, dtype=dtype, device=device))
            f_inv_count_parts.append(torch.full((n_pts, 1), 1.0 / max(n_pts, 1), dtype=dtype, device=device))
            f_weight_parts.append(torch.full((n_pts,), float(face.weight), dtype=dtype, device=device))
            if self.model.mixed:
                fl_inv_flux_parts.append(
                    torch.full((n_pts, 1), 1.0 / float(self._region_scales[left.id]["flux"]), dtype=dtype, device=device)
                )
                fr_inv_flux_parts.append(
                    torch.full((n_pts, 1), 1.0 / float(self._region_scales[right.id]["flux"]), dtype=dtype, device=device)
                )

        self._n_face_pts = n_face_pts
        if n_face_pts > 0:
            self._face_normals = torch.cat(f_norm_parts, dim=0)
            self._face_inv_f_scale = torch.cat(f_inv_scale_parts, dim=0)
            self._face_inv_counts = torch.cat(f_inv_count_parts, dim=0)
            self._face_weights = torch.cat(f_weight_parts, dim=0)
            self._face_left_rids = torch.cat(fl_rid_parts, dim=0)
            self._face_right_rids = torch.cat(fr_rid_parts, dim=0)
            self._face_left_inv_flux = torch.cat(fl_inv_flux_parts, dim=0) if self.model.mixed else None
            self._face_right_inv_flux = torch.cat(fr_inv_flux_parts, dim=0) if self.model.mixed else None
        else:
            self._face_normals = torch.empty((0, 2), dtype=dtype, device=device)
            self._face_inv_f_scale = torch.empty((0, 1), dtype=dtype, device=device)
            self._face_inv_counts = torch.empty((0, 1), dtype=dtype, device=device)
            self._face_weights = torch.empty((0,), dtype=dtype, device=device)
            self._face_left_rids = torch.empty((0,), dtype=torch.long, device=device)
            self._face_right_rids = torch.empty((0,), dtype=torch.long, device=device)
            self._face_left_inv_flux = None
            self._face_right_inv_flux = None

        p_xy_parts: list[torch.Tensor] = []
        p_k_parts: list[torch.Tensor] = []
        p_rid_parts: list[torch.Tensor] = []
        p_norm_parts: list[torch.Tensor] = []
        p_inv_scale_parts: list[torch.Tensor] = []
        p_inv_count_parts: list[torch.Tensor] = []
        p_weight_parts: list[torch.Tensor] = []
        dir_idx: list[torch.Tensor] = []
        dir_targets: list[torch.Tensor] = []
        dir_inv_counts: list[torch.Tensor] = []
        neu_idx: list[torch.Tensor] = []
        neu_targets: list[torch.Tensor] = []
        neu_inv_scale: list[torch.Tensor] = []
        neu_inv_counts: list[torch.Tensor] = []
        rob_idx: list[torch.Tensor] = []
        rob_targets: list[torch.Tensor] = []
        rob_h: list[torch.Tensor] = []
        rob_inv_scale: list[torch.Tensor] = []
        rob_inv_counts: list[torch.Tensor] = []

        n_piece_pts = 0
        if not self._skip_pieces:
            for piece, xy_p, normal_p in self.pieces:
                xy_t = xy_p.to(device=device, dtype=dtype)
                n_t = normal_p.to(device=device, dtype=dtype).detach()
                region = problem.regions[piece.region]
                n_pts = len(xy_t)
                start_p = n_piece_pts
                n_piece_pts += n_pts
                inv_scale = 1.0 / float(self._region_scales[region.id]["flux"])
                inv_cnt = 1.0 / max(n_pts, 1)

                p_xy_parts.append(xy_t)
                p_k_parts.append(problem.conductivity(region, xy_t).detach())
                p_rid_parts.append(torch.full((n_pts,), region.id, dtype=torch.long, device=device))
                p_norm_parts.append(n_t)
                p_inv_scale_parts.append(torch.full((n_pts, 1), inv_scale, dtype=dtype, device=device))
                p_inv_count_parts.append(torch.full((n_pts, 1), inv_cnt, dtype=dtype, device=device))
                p_weight_parts.append(torch.full((n_pts,), float(piece.weight), dtype=dtype, device=device))

                bc = piece.bc
                idx_seg = torch.arange(start_p, start_p + n_pts, dtype=torch.long, device=device)
                inv_cnt_t = p_inv_count_parts[-1]
                inv_sc_t = p_inv_scale_parts[-1]
                corner_w = self._surface_corner_weights(xy_t)
                bc_cnt_t = inv_cnt_t if corner_w is None else (inv_cnt_t * corner_w)
                if piece.side in self.dtn_farfield_sides and problem.domain_shape == "rectangle":
                    h_dtn, t_inf_dtn = problem.dtn_farfield_admittance(piece.side, xy_t, n_t)
                    rob_idx.append(idx_seg)
                    rob_targets.append(t_inf_dtn.to(device=device, dtype=dtype).detach())
                    rob_h.append(h_dtn.to(device=device, dtype=dtype).detach())
                    rob_inv_scale.append(inv_sc_t)
                    rob_inv_counts.append(bc_cnt_t)
                elif bc["type"] == "dirichlet":
                    dir_idx.append(idx_seg)
                    dir_targets.append(bc["value"](xy_t).to(device=device, dtype=dtype).detach())
                    dir_inv_counts.append(bc_cnt_t)
                elif bc["type"] == "neumann":
                    neu_idx.append(idx_seg)
                    neu_targets.append(bc["value"](xy_t).to(device=device, dtype=dtype).detach())
                    neu_inv_scale.append(inv_sc_t)
                    neu_inv_counts.append(inv_cnt_t)
                else:
                    rob_idx.append(idx_seg)
                    rob_targets.append(bc["T_inf"](xy_t).to(device=device, dtype=dtype).detach())
                    rob_h.append(torch.full((n_pts, 1), float(bc["h"]), dtype=dtype, device=device))
                    rob_inv_scale.append(inv_sc_t)
                    rob_inv_counts.append(bc_cnt_t)

        self._n_piece_pts = n_piece_pts
        if n_piece_pts > 0:
            self._piece_normals = torch.cat(p_norm_parts, dim=0)
            self._piece_inv_scale = torch.cat(p_inv_scale_parts, dim=0)
            self._piece_inv_counts = torch.cat(p_inv_count_parts, dim=0)
            self._piece_weights = torch.cat(p_weight_parts, dim=0)
            self._piece_rids = torch.cat(p_rid_parts, dim=0)
        else:
            self._piece_normals = torch.empty((0, 2), dtype=dtype, device=device)
            self._piece_inv_scale = torch.empty((0, 1), dtype=dtype, device=device)
            self._piece_inv_counts = torch.empty((0, 1), dtype=dtype, device=device)
            self._piece_weights = torch.empty((0,), dtype=dtype, device=device)
            self._piece_rids = torch.empty((0,), dtype=torch.long, device=device)

        self._dir_idx = torch.cat(dir_idx, dim=0) if dir_idx else None
        self._dir_targets = torch.cat(dir_targets, dim=0) if dir_targets else None
        self._dir_inv_counts = torch.cat(dir_inv_counts, dim=0) if dir_inv_counts else None
        self._dir_is_all = bool(dir_idx and len(self._dir_idx) == n_piece_pts)  # type: ignore[arg-type]

        self._neu_idx = torch.cat(neu_idx, dim=0) if neu_idx else None
        self._neu_targets = torch.cat(neu_targets, dim=0) if neu_targets else None
        self._neu_inv_scale = torch.cat(neu_inv_scale, dim=0) if neu_inv_scale else None
        self._neu_inv_counts = torch.cat(neu_inv_counts, dim=0) if neu_inv_counts else None
        self._neu_is_all = bool(neu_idx and len(self._neu_idx) == n_piece_pts)  # type: ignore[arg-type]

        self._rob_idx = torch.cat(rob_idx, dim=0) if rob_idx else None
        self._rob_targets = torch.cat(rob_targets, dim=0) if rob_targets else None
        self._rob_h = torch.cat(rob_h, dim=0) if rob_h else None
        self._rob_inv_scale = torch.cat(rob_inv_scale, dim=0) if rob_inv_scale else None
        self._rob_inv_counts = torch.cat(rob_inv_counts, dim=0) if rob_inv_counts else None
        self._rob_is_all = bool(rob_idx and len(self._rob_idx) == n_piece_pts)  # type: ignore[arg-type]

        all_surf_xy = [*fl_xy_parts, *fr_xy_parts, *p_xy_parts]
        if all_surf_xy:
            self._surf_xy = torch.cat(all_surf_xy, dim=0).detach().clone().requires_grad_(True)
            self._surf_k = torch.cat([*fl_k_parts, *fr_k_parts, *p_k_parts], dim=0).detach()
            self._surf_rids = torch.cat([*fl_rid_parts, *fr_rid_parts, *p_rid_parts], dim=0)
            sort_perm = torch.argsort(self._surf_rids, stable=True)
            inv_perm = torch.empty_like(sort_perm)
            inv_perm[sort_perm] = torch.arange(len(sort_perm), device=device, dtype=torch.long)
            self._surf_xy_sorted = self._surf_xy.detach().index_select(0, sort_perm).clone().requires_grad_(True)
            self._surf_rids_sorted = self._surf_rids.index_select(0, sort_perm)
            self._surf_inv_perm = inv_perm
            rids_cpu = self._surf_rids_sorted.detach().cpu().tolist()
            surf_slices: list[tuple[RegionSpec, int, int]] = []
            i_s = 0
            n_surf_tot = len(rids_cpu)
            while i_s < n_surf_tot:
                rid_val = int(rids_cpu[i_s])
                j_s = i_s + 1
                while j_s < n_surf_tot and int(rids_cpu[j_s]) == rid_val:
                    j_s += 1
                surf_slices.append((problem.regions[rid_val], i_s, j_s))
                i_s = j_s
            self._surf_slices: tuple[tuple[RegionSpec, int, int], ...] = tuple(surf_slices)
        else:
            self._surf_xy = torch.empty((0, 2), dtype=dtype, device=device, requires_grad=True)
            self._surf_k = torch.empty((0, 1), dtype=dtype, device=device)
            self._surf_rids = torch.empty((0,), dtype=torch.long, device=device)
            self._surf_xy_sorted = torch.empty((0, 2), dtype=dtype, device=device, requires_grad=True)
            self._surf_rids_sorted = torch.empty((0,), dtype=torch.long, device=device)
            self._surf_inv_perm = torch.empty((0,), dtype=torch.long, device=device)
            self._surf_slices = ()

    @staticmethod
    def _right_xy(face: InterfaceCloud) -> np.ndarray:
        return face.xy if face.xy_right is None else face.xy_right

    def _surface_entry(
        self,
        kind: str,
        surface: Any,
        xy: np.ndarray,
        normal: np.ndarray,
        xy_right: np.ndarray | None = None,
    ) -> Any:
        entry = (surface, self.tensor(xy), self.tensor(normal))
        if kind != "face":
            return entry
        return entry + (self.tensor(self._right_xy(surface) if xy_right is None else xy_right),)

    @staticmethod
    def _active_indices(point_count: int, fraction: float, focused: bool, device: torch.device) -> torch.Tensor:
        if point_count == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        active = max(1, min(point_count, int(np.ceil(point_count * fraction))))
        if not focused:
            return torch.arange(active, device=device)
        focused_count = point_count // 2
        active_focused = min(focused_count, (active + 1) // 2)
        active_uniform = active - active_focused
        indices = [torch.arange(active_focused, device=device)]
        if active_uniform:
            indices.append(torch.arange(focused_count, focused_count + active_uniform, device=device))
        return torch.cat(indices)

    def set_point_fraction(self, fraction: float) -> None:
        """Activa un subconjunto anidado de puntos interiores conservando superficies completas."""
        frac = float(fraction)
        if not np.isfinite(frac) or not 0.0 < frac <= 1.0:
            raise ValueError("point_fraction debe ser finito y estar en (0, 1].")
        self.point_fraction = frac
        self.interior, self.sources = {}, {}
        for region in self.problem.regions:
            full_xy = self._full_interior[region.id]
            idx = self._active_indices(len(full_xy), frac, self.focused, full_xy.device)
            self.interior[region.id] = full_xy.index_select(0, idx).detach().clone().requires_grad_(True)
            self.sources[region.id] = self._full_sources[region.id].index_select(0, idx).detach().clone()
        self._rebuild_interior_cache()

    def grow_interior(self, fraction: float, stage: int) -> None:
        """Agrega progresivamente nuevos puntos interiores hasta alcanzar la fracción deseada."""
        if self.attention is not None:
            raise ValueError("El crecimiento incremental no soporta atención adaptativa.")
        frac = float(fraction)
        if not np.isfinite(frac) or not 0.0 < frac <= 1.0:
            raise ValueError("point_fraction debe ser finito y estar en (0, 1].")
        for region in self.problem.regions:
            target = max(1, int(np.ceil(self.counts[region.id] * frac)))
            missing = target - len(self._full_interior[region.id])
            if missing <= 0:
                continue
            seed = self.seed + 7919 * region.id + 1_000_003 * (int(stage) + 1)
            new_pts = (
                self._focused_points(region, seed, missing)
                if self.focused
                else self.problem.sample_interior(region, missing, seed, self.sampling)
            )
            pts = self.tensor(np.vstack((self._full_interior[region.id].detach().cpu().numpy(), new_pts)))
            self._full_interior[region.id] = pts
            self._full_sources[region.id] = self.problem.source(region, pts).detach()
        self.point_fraction = 1.0
        self.interior = dict(self._full_interior)
        self.sources = dict(self._full_sources)
        self._rebuild_interior_cache()

    def resample(self, seed: int | None = None) -> int:
        """Renueva la nube de colocación manteniendo cobertura uniforme por material."""
        frac = self.point_fraction
        resolved_seed = self.seed + (self.resampling_count + 1) * 1_000_003 if seed is None else int(seed)
        if self.focused:
            if (
                self._parallel_executor is not None
                and len(self.problem.regions) >= 2
                and self._int_xy.device.type == "cpu"
            ):
                sampled = list(
                    self._parallel_executor.map(
                        lambda r: (r.id, self._focused_points(r, resolved_seed + 7919 * r.id)),
                        self.problem.regions,
                    )
                )
                self.interior = {rid: self.tensor(pts) for rid, pts in sampled}
            else:
                self.interior = {
                    r.id: self.tensor(self._focused_points(r, resolved_seed + 7919 * r.id)) for r in self.problem.regions
                }
        else:
            self.interior = {
                r.id: self.tensor(self.problem.sample_interior(r, self.counts[r.id], resolved_seed + 7919 * r.id, self.sampling))
                for r in self.problem.regions
            }
        self.sources = {r.id: self.problem.source(r, self.interior[r.id]).detach() for r in self.problem.regions}
        if self.focused and self.focus_surfaces:
            self.faces = self._surface_clouds("face", self.face_count, resolved_seed + 104729)
            self.pieces = self._surface_clouds("piece", self.boundary_count, resolved_seed + 209759)
        if self.attention is not None:
            ref = next(self.model.parameters())
            self.attention = build_attention(
                self.attention.kind,
                {r.name: self.counts[r.id] for r in self.problem.regions},
                dtype=ref.dtype,
                device=ref.device,
                rate=self.attention.rate,
                decay=self.attention.decay,
            )
        self.residuals = {}
        self._full_interior = self.interior
        self._full_sources = self.sources
        self.set_point_fraction(frac)
        if self.focused and self.focus_surfaces:
            self._rebuild_surface_cache()
        self.resampling_count += 1
        return resolved_seed

    def _surface_clouds(self, kind: str, count: int, seed: int) -> list[Any]:
        ref = next(self.model.parameters())
        if kind == "face":
            uniform = self.problem.faces(count)
            candidates = {f.name: f for f in self.problem.faces(max(2, 16 * count))}
        else:
            uniform = self.problem.pieces(count)
            candidates = dict(enumerate(self.problem.pieces(max(2, 16 * count))))
        result = []
        for idx, base in enumerate(uniform):
            group = candidates.get(base.name if kind == "face" else idx)
            if group is None or len(base.xy) < 2:
                result.append(self._surface_entry(kind, base, base.xy, base.normal))
                continue
            xy = torch.as_tensor(group.xy, dtype=ref.dtype, device=ref.device).requires_grad_(True)
            normal = torch.as_tensor(group.normal, dtype=ref.dtype, device=ref.device)
            xy_right = None
            if kind == "face":
                xy_right = torch.as_tensor(self._right_xy(group), dtype=ref.dtype, device=ref.device).requires_grad_(True)
            score = self._surface_score(kind, base, xy, normal, xy_right).detach().cpu().numpy()
            focused_count = min(len(base.xy) // 2, len(group.xy))
            selected = np.argsort(-score)[:focused_count]
            uniform_count = len(base.xy) - focused_count
            if uniform_count > 0:
                u_idx = np.linspace(0, len(base.xy) - 1, uniform_count, dtype=int)
                u_xy = base.xy[u_idx]
                u_norm = base.normal[u_idx]
            else:
                u_idx = np.empty((0,), dtype=int)
                u_xy = np.empty((0, base.xy.shape[1]), dtype=base.xy.dtype)
                u_norm = np.empty((0, base.normal.shape[1]), dtype=base.normal.dtype)
            sel_xy = np.vstack([group.xy[selected], u_xy])
            sel_normal = np.vstack([group.normal[selected], u_norm])
            if kind == "face":
                u_right = (
                    self._right_xy(base)[u_idx]
                    if uniform_count > 0
                    else np.empty((0, base.xy.shape[1]), dtype=base.xy.dtype)
                )
                sel_right = np.vstack([self._right_xy(group)[selected], u_right])
                surf = replace(base, xy=sel_xy, normal=sel_normal, xy_right=sel_right)
                result.append(self._surface_entry(kind, surf, sel_xy, sel_normal, sel_right))
            else:
                surf = replace(base, xy=sel_xy, normal=sel_normal)
                result.append(self._surface_entry(kind, surf, sel_xy, sel_normal))
        return result

    def _surface_score(
        self,
        kind: str,
        surface: Any,
        xy: torch.Tensor,
        normal: torch.Tensor,
        xy_right: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if kind == "face":
            left, right = self.problem.regions[surface.left], self.problem.regions[surface.right]
            xy_r = xy if xy_right is None else xy_right
            tl, ql, _, _ = flux_fields(self.model, left, xy)
            tr, qr, _, _ = flux_fields(self.model, right, xy_r)
            t_err = (tl - tr).abs() / max(self.problem.T_scale, 1e-12)
            f_scale = max(self.problem.scales(left)["flux"], self.problem.scales(right)["flux"], 1e-12)
            q_err = ((ql * normal).sum(1, keepdim=True) - (qr * normal).sum(1, keepdim=True)).abs() / f_scale
            residual = (t_err + q_err).flatten()
            g_l = torch.linalg.vector_norm(gradients(tl, xy)[:, :2], dim=1) / max(
                self.problem.scales(left)["temperature"] / max(np.sqrt(self.problem.area(left)), 1e-12), 1e-12
            )
            g_r = torch.linalg.vector_norm(gradients(tr, xy_r)[:, :2], dim=1) / max(
                self.problem.scales(right)["temperature"] / max(np.sqrt(self.problem.area(right)), 1e-12), 1e-12
            )
            grad_score = 0.5 * (g_l + g_r)
        else:
            region = self.problem.regions[surface.region]
            t_pred, q_pred, _, _ = flux_fields(self.model, region, xy)
            qn = (q_pred * normal).sum(1, keepdim=True)
            bc = surface.bc
            scale = max(self.problem.scales(region)["flux"], 1e-12)
            if bc["type"] == "dirichlet":
                residual = ((t_pred - bc["value"](xy)).abs() / max(self.problem.T_scale, 1e-12)).flatten()
            elif bc["type"] == "neumann":
                residual = ((qn - bc["value"](xy)).abs() / scale).flatten()
            else:
                residual = ((qn - bc["h"] * (t_pred - bc["T_inf"](xy))).abs() / scale).flatten()
            g_scale = max(
                self.problem.scales(region)["temperature"] / max(np.sqrt(self.problem.area(region)), 1e-12), 1e-12
            )
            grad_score = torch.linalg.vector_norm(gradients(t_pred, xy)[:, :2], dim=1) / g_scale

        if self.focus_criterion == "residual":
            return residual
        if self.focus_criterion == "gradient":
            return grad_score
        return 0.5 * (
            residual / residual.mean().clamp_min(1e-12) + grad_score / grad_score.mean().clamp_min(1e-12)
        )

    def _importance_score(self, region: RegionSpec, xy: torch.Tensor) -> torch.Tensor:
        T, _ = self.model.field(region, xy)
        scales = self.problem.scales(region)
        res = (
            heat_residual(T, xy, self.problem.conductivity(region, xy), self.problem.source(region, xy).detach())
            / scales["divergence"]
        ).detach().abs().flatten()
        if self.focus_criterion == "residual":
            return res
        grad = gradients(T, xy)[:, :2]
        g_scale = scales["temperature"] / max(np.sqrt(self.problem.area(region)), 1e-12)
        g_score = (torch.linalg.vector_norm(grad, dim=1) / g_scale).detach().abs()
        if self.focus_criterion == "gradient":
            return g_score
        return 0.5 * (res / res.mean().clamp_min(1e-12) + g_score / g_score.mean().clamp_min(1e-12))

    def _focused_points(self, region: RegionSpec, seed: int, count: int | None = None) -> np.ndarray:
        n = self.counts[region.id] if count is None else int(count)
        pool = np.asarray(self.problem.focused_interior_pool(region, 16 * n, seed, self.sampling))
        ref = next(self.model.parameters())
        xy = torch.as_tensor(pool, dtype=ref.dtype, device=ref.device).requires_grad_(True)
        score = self._importance_score(region, xy).cpu().numpy()
        important = pool[np.argsort(-score)[: n // 3]]
        fresh = np.asarray(self.problem.sample_interior(region, n - len(important), seed + 1, self.sampling))
        return np.vstack([important, fresh])

    def update_attention(self) -> None:
        if self.attention is not None:
            for name, r2 in self.residuals.items():
                self.attention.update(name, r2)

    def state_dict(self) -> dict[str, Any]:
        """Serializa nubes interiores, fuentes y estado de atención para reanudación exacta."""
        return {
            "interior": {k: v.detach().cpu().clone() for k, v in self._full_interior.items()},
            "sources": {k: v.detach().cpu().clone() for k, v in self._full_sources.items()},
            "point_fraction": float(self.point_fraction),
            "resampling_count": int(self.resampling_count),
            "attention": None if self.attention is None else self.attention.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restaura nubes interiores y estado de atención."""
        ref = next(self.model.parameters())
        self._full_interior = {
            k: v.to(ref).detach().clone().requires_grad_(True) for k, v in state["interior"].items()
        }
        self._full_sources = {k: v.to(ref).detach().clone() for k, v in state["sources"].items()}
        self.resampling_count = int(state["resampling_count"])
        if (self.attention is None) != (state["attention"] is None):
            raise ValueError("Incompatibilidad de atención adaptativa al restaurar el objetivo.")
        if self.attention is not None and state["attention"] is not None:
            self.attention.load_state_dict(state["attention"], ref_tensor=ref)
        self.set_point_fraction(state.get("point_fraction", 1.0))
        if self._surf_xy.device != ref.device or self._surf_xy.dtype != ref.dtype:
            self._rebuild_surface_cache()
        self.residuals = {}

    def to_dtype(self, dtype: torch.dtype) -> None:
        """Promueve tensores internos y cachés del objetivo a ``dtype`` sin remuestrear."""
        ref = next(self.model.parameters())
        device = ref.device
        self.tensor = lambda arr: (
            torch.as_tensor(np.asarray(arr), dtype=dtype, device=device)
            .clone()
            .detach()
            .requires_grad_(True)
        )
        self._full_interior = {
            k: v.to(device=device, dtype=dtype).detach().clone().requires_grad_(True)
            for k, v in self._full_interior.items()
        }
        self._full_sources = {
            k: v.to(device=device, dtype=dtype).detach()
            for k, v in self._full_sources.items()
        }
        if self.point_fraction >= 1.0 - 1e-12:
            self.interior = self._full_interior
            self.sources = self._full_sources
        else:
            self.interior = {
                k: v.to(device=device, dtype=dtype).detach().clone().requires_grad_(True)
                for k, v in self.interior.items()
            }
            self.sources = {
                k: v.to(device=device, dtype=dtype).detach()
                for k, v in self.sources.items()
            }
        self.faces = [
            (
                face,
                xy_f.to(device=device, dtype=dtype).detach().clone().requires_grad_(True),
                normal_f.to(device=device, dtype=dtype).detach(),
                xy_right_f.to(device=device, dtype=dtype).detach().clone().requires_grad_(True),
            )
            for face, xy_f, normal_f, xy_right_f in self.faces
        ]
        self.pieces = [
            (
                piece,
                xy_p.to(device=device, dtype=dtype).detach().clone().requires_grad_(True),
                normal_p.to(device=device, dtype=dtype).detach(),
            )
            for piece, xy_p, normal_p in self.pieces
        ]
        self.optimized_pde = self.optimized_pde.to(device=device, dtype=dtype).detach()
        if self.attention is not None:
            att_state = self.attention.state_dict()
            probe_ref = torch.empty((), device=device, dtype=dtype)
            self.attention.load_state_dict(att_state, ref_tensor=probe_ref)
        self._rebuild_interior_cache()
        self._rebuild_surface_cache()
        self.residuals = {}

    def _eval_batched_global(
        self,
        xy: torch.Tensor,
        rids: torch.Tensor,
        region_slices: tuple[tuple[RegionSpec, int, int], ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Despacha un lote completo de coordenadas para arquitecturas globales compatibles."""
        mode = self._global_batch_mode
        model = self.model
        problem = self.problem
        if mode == "custom_batched":
            return model.field_batched(xy, rids, region_slices=region_slices)
        if mode == "direct_global":
            return model.field(problem.regions[0], xy)

        feats = problem.coordinates_global_batched(
            xy,
            rids,
            unit_box=(model.input_normalization == "unit_box_v1"),
            mode=model.input_normalization,
        )
        if mode == "cusp_region_scaled":
            cusp = problem.level_sets(xy).abs() / model._length_scale  # type: ignore[attr-defined]
            feats = torch.cat([feats, cusp], dim=1)
        raw_all = model.networks[0](feats)  # type: ignore[attr-defined,index]
        raw = raw_all.gather(1, rids.unsqueeze(1))
        offsets_vec = torch.stack([p.to(dtype=xy.dtype, device=xy.device) for p in model.offsets])  # type: ignore[attr-defined]
        temp = (
            problem.T_ref
            + problem.T_scale * offsets_vec.index_select(0, rids).unsqueeze(1)
            + self._region_amps_vec.index_select(0, rids).unsqueeze(1) * raw
        )
        return temp, None

    def _accumulate_surfaces(
        self,
        t_surf: torch.Tensor,
        grad_surf: torch.Tensor,
        q_pred_surf: torch.Tensor | None,
        parts: dict[str, torch.Tensor],
        constitutive: torch.Tensor,
        balance_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evalúa interfaces y fronteras externas sobre tensores en orden canónico."""
        if len(t_surf) == 0:
            return constitutive, balance_vec

        derived_surf = -self._surf_k * grad_surf
        q_surf = derived_surf if q_pred_surf is None else q_pred_surf
        n_f = self._n_face_pts
        n_p = self._n_piece_pts

        if n_f > 0:
            tl = t_surf[:n_f]
            tr = t_surf[n_f : 2 * n_f]
            ql = q_surf[:n_f]
            qr = q_surf[n_f : 2 * n_f]
            if self.model.mixed:
                dl = derived_surf[:n_f]
                dr = derived_surf[n_f : 2 * n_f]
                constitutive = constitutive + 0.5 * (
                    ((ql - dl) * self._face_left_inv_flux) ** 2 * self._face_inv_counts  # type: ignore[operator]
                ).sum()
                constitutive = constitutive + 0.5 * (
                    ((qr - dr) * self._face_right_inv_flux) ** 2 * self._face_inv_counts  # type: ignore[operator]
                ).sum()
            qln = (ql * self._face_normals).sum(dim=1, keepdim=True)
            qrn = (qr * self._face_normals).sum(dim=1, keepdim=True)
            parts["interface_temperature"] = parts["interface_temperature"] + (
                ((tl - tr) * self._face_inv_T_scale) ** 2 * self._face_inv_counts
            ).sum()
            parts["interface_flux"] = parts["interface_flux"] + (
                ((qln - qrn) * self._face_inv_f_scale) ** 2 * self._face_inv_counts
            ).sum()
            balance_vec = balance_vec.index_add(0, self._face_left_rids, qln.squeeze(1) * self._face_weights)
            balance_vec = balance_vec.index_add(0, self._face_right_rids, -qrn.squeeze(1) * self._face_weights)

        if n_p > 0:
            p_start = 2 * n_f
            tp = t_surf[p_start : p_start + n_p]
            qp = q_surf[p_start : p_start + n_p]
            if self.model.mixed:
                dp = derived_surf[p_start : p_start + n_p]
                constitutive = constitutive + 0.5 * (
                    ((qp - dp) * self._piece_inv_scale) ** 2 * self._piece_inv_counts
                ).sum()
            qn = (qp * self._piece_normals).sum(dim=1, keepdim=True)
            if not getattr(self.model, "exact_boundary", False):
                if self._dir_idx is not None:
                    t_d = tp if self._dir_is_all else tp.index_select(0, self._dir_idx)
                    parts["dirichlet"] = parts["dirichlet"] + (
                        ((t_d - self._dir_targets) * self._face_inv_T_scale) ** 2 * self._dir_inv_counts  # type: ignore[operator]
                    ).sum()
                if self._neu_idx is not None:
                    q_n = qn if self._neu_is_all else qn.index_select(0, self._neu_idx)
                    parts["neumann"] = parts["neumann"] + (
                        ((q_n - self._neu_targets) * self._neu_inv_scale) ** 2 * self._neu_inv_counts  # type: ignore[operator]
                    ).sum()
                if self._rob_idx is not None:
                    t_r = tp if self._rob_is_all else tp.index_select(0, self._rob_idx)
                    q_r = qn if self._rob_is_all else qn.index_select(0, self._rob_idx)
                    parts["robin"] = parts["robin"] + (
                        ((q_r - self._rob_h * (t_r - self._rob_targets)) * self._rob_inv_scale) ** 2  # type: ignore[operator]
                        * self._rob_inv_counts
                    ).sum()
            balance_vec = balance_vec.index_add(0, self._piece_rids, qn.squeeze(1) * self._piece_weights)

        return constitutive, balance_vec

    def _eval_surface_branch(
        self,
        zero: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Evalúa interfaces, fronteras y energía usando ``_surf_xy_sorted`` y ``_surf_slices``."""
        surf_parts: dict[str, torch.Tensor] = {
            "interface_temperature": zero,
            "interface_flux": zero,
            "dirichlet": zero,
            "neumann": zero,
            "robin": zero,
            "energy": zero,
        }
        surf_const = zero
        balance_vec = self._scaled_source(self._init_balance_vec)

        if len(self._surf_xy_sorted) > 0:
            if self._global_batch_mode is not None:
                t_sorted, q_sorted = self._eval_batched_global(
                    self._surf_xy_sorted, self._surf_rids_sorted, self._surf_slices
                )
            else:
                t_sorted, q_sorted = self.model.field_batched(
                    self._surf_xy_sorted, self._surf_rids_sorted, region_slices=self._surf_slices
                )
            grad_sorted = gradients(t_sorted, self._surf_xy_sorted)[:, :2]
            t_surf = t_sorted.index_select(0, self._surf_inv_perm)
            grad_surf = grad_sorted.index_select(0, self._surf_inv_perm)
            q_pred_surf = None if q_sorted is None else q_sorted.index_select(0, self._surf_inv_perm)
            surf_const, balance_vec = self._accumulate_surfaces(
                t_surf, grad_surf, q_pred_surf, surf_parts, surf_const, balance_vec
            )

        if self._skip_pieces:
            surf_parts["energy"] = zero
            surf_total_weighted = (
                self.weights["constitutive"] * surf_const
                + self.weights["interface_temperature"] * surf_parts["interface_temperature"]
                + self.weights["interface_flux"] * surf_parts["interface_flux"]
            )
        else:
            surf_parts["energy"] = self._energy_loss_from_balance(balance_vec)
            if self.exact_constraints:
                surf_total_weighted = (
                    self.weights["energy"] * surf_parts["energy"]
                    + self.weights["constitutive"] * surf_const
                    + self.weights["interface_temperature"] * surf_parts["interface_temperature"]
                    + self.weights["interface_flux"] * surf_parts["interface_flux"]
                )
            else:
                surf_total_weighted = self.weights["constitutive"] * surf_const + sum(
                    self.weights[name] * surf_parts[name]
                    for name in ("energy", "interface_temperature", "interface_flux", "dirichlet", "neumann", "robin")
                )
        return surf_parts, surf_const, surf_total_weighted

    def _eval_interior_branch(
        self,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Evalúa el residuo PDE interior y la ley constitutiva sobre las regiones del problema."""
        model, problem = self.model, self.problem
        pde_sum = zero
        weighted_pde = zero
        int_const = zero
        region_pde: dict[str, torch.Tensor] = {}
        residuals_out: dict[str, torch.Tensor] = {}
        has_att = self.attention is not None

        if self._global_batch_mode is not None:
            if len(self._int_xy) > 0:
                T_int, pred_int = self._eval_batched_global(self._int_xy, self._int_rids, self._int_slices)
                if self._int_const_k_all is not None:
                    k_int = self._int_const_k_all
                else:
                    k_parts = [
                        k_seg if is_const else problem.conductivity(reg, self._int_xy[s:e])  # type: ignore[arg-type]
                        for is_const, reg, s, e, k_seg in self._int_k_segments
                    ]
                    k_int = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=0)

                src_all = self._scaled_source(self._int_src)
                if model.mixed:
                    if pred_int is None:
                        raise ValueError(f"El modelo mixto {model.architecture!r} devolvió flujo None.")
                    residual_all, law_all = mixed_residual(T_int, pred_int, self._int_xy, k_int, src_all)
                    int_const = int_const + 0.5 * (
                        ((law_all * self._int_inv_flux) ** 2) * self._int_inv_counts  # type: ignore[operator]
                    ).sum()
                else:
                    residual_all = heat_residual(T_int, self._int_xy, k_int, src_all)

                r2_all = (residual_all * self._int_inv_div) ** 2
                if self._int_quad_weights is not None:
                    r2_all = r2_all * self._int_quad_weights
                for region, start, end in self._int_slices:
                    r2_reg = r2_all[start:end]
                    reg_mean = zero if r2_reg.numel() == 0 else torch.mean(r2_reg)
                    region_pde[region.name] = reg_mean
                    pde_sum = pde_sum + reg_mean
                    if has_att:
                        residuals_out[region.name] = r2_reg.detach()
                        if r2_reg.numel() > 0:
                            weighted_pde = weighted_pde + torch.mean(self.attention.weight(region.name) * r2_reg)  # type: ignore[union-attr]
            else:
                for region in problem.regions:
                    region_pde[region.name] = zero
                    if has_att:
                        residuals_out[region.name] = self._int_xy.new_zeros((0, 1))
        else:
            for region in problem.regions:
                xy = self.interior[region.id]
                if len(xy) == 0:
                    region_pde[region.name] = zero
                    if has_att:
                        residuals_out[region.name] = xy.new_zeros((0, 1))
                    continue
                T, predicted = model.field(region, xy)
                k = self._int_const_k_dict.get(region.id)
                if k is None:
                    k = problem.conductivity(region, xy)
                scales = self._region_scales[region.id]
                reg_src = self._scaled_source(self.sources[region.id])
                if model.mixed:
                    if predicted is None:
                        raise ValueError(f"El modelo mixto {model.architecture!r} devolvió flujo None.")
                    residual, law = mixed_residual(T, predicted, xy, k, reg_src)
                    if law.numel() > 0:
                        int_const = int_const + torch.mean((law / scales["flux"]) ** 2)
                else:
                    residual = heat_residual(T, xy, k, reg_src)
                r2 = (residual / scales["divergence"]) ** 2
                wq = self._int_quad_weights_dict.get(region.id)
                if wq is not None:
                    r2 = r2 * wq
                reg_mean = zero if r2.numel() == 0 else torch.mean(r2)
                region_pde[region.name] = reg_mean
                pde_sum = pde_sum + reg_mean
                if has_att:
                    residuals_out[region.name] = r2.detach()
                    if r2.numel() > 0:
                        weighted_pde = weighted_pde + torch.mean(self.attention.weight(region.name) * r2)  # type: ignore[union-attr]

        return pde_sum, weighted_pde, int_const, region_pde, residuals_out

    def __call__(self) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        zero = next(self.model.parameters()).new_zeros(())
        dev = self._int_xy.device
        use_streams = (
            dev.type == "cuda"
            and self.use_cuda_streams
            and len(self._int_xy) > 0
            and len(self._surf_xy_sorted) > 0
        )

        if use_streams:
            if self._stream_int is None or self._stream_int.device != dev:
                self._stream_int = torch.cuda.Stream(device=dev)
                self._stream_surf = torch.cuda.Stream(device=dev)
            cur = torch.cuda.current_stream(dev)
            self._stream_int.wait_stream(cur)
            self._stream_surf.wait_stream(cur)
            with torch.cuda.stream(self._stream_int):
                pde_sum, weighted_pde, int_const, region_pde, residuals_out = self._eval_interior_branch(zero)
            with torch.cuda.stream(self._stream_surf):
                surf_parts, surf_const, surf_total_weighted = self._eval_surface_branch(zero)
            cur.wait_stream(self._stream_int)
            cur.wait_stream(self._stream_surf)
            for t in (pde_sum, weighted_pde, int_const, *region_pde.values(), *residuals_out.values()):
                t.record_stream(cur)
            for t in (surf_const, surf_total_weighted, *surf_parts.values()):
                t.record_stream(cur)
        else:
            pde_sum, weighted_pde, int_const, region_pde, residuals_out = self._eval_interior_branch(zero)
            surf_parts, surf_const, surf_total_weighted = self._eval_surface_branch(zero)

        if self.attention is not None:
            self.residuals.update(residuals_out)

        parts: dict[str, torch.Tensor] = {
            "pde": pde_sum,
            "constitutive": int_const + surf_const,
            **surf_parts,
        }
        total = self.weights["pde"] * pde_sum + self.weights["constitutive"] * int_const + surf_total_weighted
        if self.attention is not None:
            # Conserva el valor escalar comparable de PDE, aplicando gradiente ponderado por atención
            total = total + self.weights["pde"] * (
                (weighted_pde - weighted_pde.detach()) - (parts["pde"] - parts["pde"].detach())
            )
        self.optimized_pde = (weighted_pde if self.attention is not None else parts["pde"]).detach()
        return total, parts, region_pde

    def _partition_regions_lpt(self, n_workers: int) -> list[list[RegionSpec]]:
        """Reparte regiones no vacías en ``k`` cubetas balanceadas por tamaño de nube (LPT)."""
        non_empty = [r for r in self.problem.regions if len(self.interior[r.id]) > 0]
        if not non_empty:
            return []
        non_empty.sort(key=lambda r: len(self.interior[r.id]), reverse=True)
        k = min(max(int(n_workers), 1), len(non_empty))
        bins: list[list[RegionSpec]] = [[] for _ in range(k)]
        loads = [0] * k
        for reg in non_empty:
            idx = min(range(k), key=loads.__getitem__)
            bins[idx].append(reg)
            loads[idx] += len(self.interior[reg.id])
        return [b for b in bins if b]

    def _eval_region_chunk(
        self,
        regions_chunk: list[RegionSpec],
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Evalúa PDE + ley constitutiva de un subconjunto de regiones con igual ponderación que ``__call__``."""
        model, problem = self.model, self.problem
        pde_sum = zero
        int_const = zero
        reg_pde: dict[str, torch.Tensor] = {}
        for region in regions_chunk:
            xy = self.interior[region.id]
            T, predicted = model.field(region, xy)
            k = self._int_const_k_dict.get(region.id)
            if k is None:
                k = problem.conductivity(region, xy)
            scales = self._region_scales[region.id]
            if model.mixed:
                if predicted is None:
                    raise ValueError(f"El modelo mixto {model.architecture!r} devolvió flujo None.")
                residual, law = mixed_residual(T, predicted, xy, k, self.sources[region.id])
                if law.numel() > 0:
                    int_const = int_const + torch.mean((law / scales["flux"]) ** 2)
            else:
                residual = heat_residual(T, xy, k, self.sources[region.id])
            r2 = (residual / scales["divergence"]) ** 2
            wq = self._int_quad_weights_dict.get(region.id)
            if wq is not None:
                r2 = r2 * wq
            reg_mean = torch.mean(r2)
            reg_pde[region.name] = reg_mean.detach()
            pde_sum = pde_sum + reg_mean
        weighted = self.weights["pde"] * pde_sum + self.weights["constitutive"] * int_const
        return weighted, pde_sum.detach(), int_const.detach(), reg_pde

    def _eval_single_region_slice(
        self,
        region: RegionSpec,
        start: int,
        end: int,
        total_pts: int,
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evalúa una fracción contigua de una única región conservando la media exacta."""
        xy = self.interior[region.id][start:end].detach().clone().requires_grad_(True)
        src = self.sources[region.id][start:end]
        model, problem = self.model, self.problem
        T, predicted = model.field(region, xy)
        k = self._int_const_k_dict.get(region.id)
        if k is not None:
            k = k[start:end]
        else:
            k = problem.conductivity(region, xy)
        scales = self._region_scales[region.id]
        inv_n = 1.0 / max(total_pts, 1)
        int_const = zero
        if model.mixed:
            if predicted is None:
                raise ValueError(f"El modelo mixto {model.architecture!r} devolvió flujo None.")
            residual, law = mixed_residual(T, predicted, xy, k, src)
            if law.numel() > 0:
                n_comp = max(int(law.shape[1]), 1)
                int_const = (inv_n / n_comp) * torch.sum((law / scales["flux"]) ** 2)
        else:
            residual = heat_residual(T, xy, k, src)
        r2 = (residual / scales["divergence"]) ** 2
        wq = self._int_quad_weights_dict.get(region.id)
        if wq is not None:
            r2 = r2 * wq[start:end]
        pde_part = torch.sum(r2) * inv_n
        weighted = self.weights["pde"] * pde_part + self.weights["constitutive"] * int_const
        return weighted, pde_part.detach(), int_const.detach()

    def compute_and_backward_parallel(
        self,
        executor: ThreadPoolExecutor,
        n_workers: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Evalúa y retropropaga en paralelo por subregiones/chunks en CPU con equivalencia exacta."""
        if (
            n_workers <= 1
            or self.attention is not None
            or self._int_xy.device.type != "cpu"
            or len(self._int_xy) < 256
        ):
            total, parts, region_pde = self()
            total.backward()
            return total, parts, region_pde

        zero = next(self.model.parameters()).new_zeros(())
        non_empty = [r for r in self.problem.regions if len(self.interior[r.id]) > 0]
        region_pde: dict[str, torch.Tensor] = {
            r.name: zero for r in self.problem.regions if len(self.interior[r.id]) == 0
        }

        if self._disjoint_region_params and len(non_empty) >= 2:
            bins = self._partition_regions_lpt(n_workers)

            def _worker_disjoint(chunk: list[RegionSpec]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
                weighted, pde_d, const_d, rp = self._eval_region_chunk(chunk, zero)
                if weighted.requires_grad:
                    weighted.backward()
                return weighted.detach(), pde_d, const_d, rp

            fut_surf = executor.submit(self._eval_surface_branch, zero)
            futs_int = [executor.submit(_worker_disjoint, ch) for ch in bins]
            int_results = [f.result() for f in futs_int]
            surf_parts, surf_const, surf_total_weighted = fut_surf.result()
            if surf_total_weighted.requires_grad:
                surf_total_weighted.backward()

            pde_sum = zero
            int_const = zero
            total_acc = surf_total_weighted.detach()
            for w_d, pde_d, const_d, rp in int_results:
                total_acc = total_acc + w_d
                pde_sum = pde_sum + pde_d
                int_const = int_const + const_d
                region_pde.update(rp)

            parts = {
                "pde": pde_sum,
                "constitutive": int_const + surf_const.detach(),
                **{k: v.detach() for k, v in surf_parts.items()},
            }
            self.optimized_pde = pde_sum.detach()
            return total_acc.detach(), parts, region_pde

        trainable_params = tuple(p for p in self.model.parameters() if p.requires_grad)

        def _worker_surf_grads() -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, ...] | None]:
            surf_parts, surf_const, surf_total_weighted = self._eval_surface_branch(zero)
            s_grads = (
                torch.autograd.grad(surf_total_weighted, trainable_params, allow_unused=True)
                if surf_total_weighted.requires_grad and trainable_params
                else None
            )
            return (
                {k: v.detach() for k, v in surf_parts.items()},
                surf_const.detach(),
                surf_total_weighted.detach(),
                s_grads,
            )

        fut_surf = executor.submit(_worker_surf_grads)

        grad_batches: list[tuple[torch.Tensor | None, ...] | None] = []
        pde_sum = zero
        int_const = zero
        total_acc = zero

        if len(non_empty) >= 2:
            bins = self._partition_regions_lpt(n_workers)

            def _worker_shared_regions(
                chunk: list[RegionSpec],
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], tuple[torch.Tensor | None, ...] | None]:
                weighted, pde_d, const_d, rp = self._eval_region_chunk(chunk, zero)
                grads = (
                    torch.autograd.grad(weighted, trainable_params, allow_unused=True)
                    if weighted.requires_grad and trainable_params
                    else None
                )
                return weighted.detach(), pde_d, const_d, rp, grads

            futs_int = [executor.submit(_worker_shared_regions, ch) for ch in bins]
            for f in futs_int:
                w_d, pde_d, const_d, rp, g = f.result()
                total_acc = total_acc + w_d
                pde_sum = pde_sum + pde_d
                int_const = int_const + const_d
                region_pde.update(rp)
                if g is not None:
                    grad_batches.append(g)
        elif len(non_empty) == 1:
            only_reg = non_empty[0]
            n_pts = len(self.interior[only_reg.id])
            n_slices = min(n_workers, max(1, n_pts // 128))
            edges = np.linspace(0, n_pts, n_slices + 1, dtype=int)
            slice_ranges = [(int(edges[i]), int(edges[i + 1])) for i in range(n_slices) if edges[i + 1] > edges[i]]

            def _worker_slice(
                bounds: tuple[int, int],
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, ...] | None]:
                weighted, pde_d, const_d = self._eval_single_region_slice(only_reg, bounds[0], bounds[1], n_pts, zero)
                grads = (
                    torch.autograd.grad(weighted, trainable_params, allow_unused=True)
                    if weighted.requires_grad and trainable_params
                    else None
                )
                return weighted.detach(), pde_d, const_d, grads

            futs_int = [executor.submit(_worker_slice, b) for b in slice_ranges]
            reg_acc = zero
            for f in futs_int:
                w_d, pde_d, const_d, g = f.result()
                total_acc = total_acc + w_d
                reg_acc = reg_acc + pde_d
                int_const = int_const + const_d
                if g is not None:
                    grad_batches.append(g)
            pde_sum = pde_sum + reg_acc
            region_pde[only_reg.name] = reg_acc

        surf_parts_d, surf_const_d, surf_w_d, s_grads = fut_surf.result()
        total_acc = total_acc + surf_w_d
        if s_grads is not None:
            grad_batches.append(s_grads)

        for idx, param in enumerate(trainable_params):
            acc_g: torch.Tensor | None = None
            for batch in grad_batches:
                g_i = batch[idx]
                if g_i is not None:
                    acc_g = g_i if acc_g is None else (acc_g + g_i)
            if acc_g is not None:
                if param.grad is None:
                    param.grad = acc_g.clone()
                else:
                    param.grad.add_(acc_g)

        parts = {
            "pde": pde_sum,
            "constitutive": int_const + surf_const_d,
            **surf_parts_d,
        }
        self.optimized_pde = pde_sum.detach()
        return total_acc.detach(), parts, region_pde
