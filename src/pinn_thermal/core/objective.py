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

from dataclasses import replace
from typing import Any

import numpy as np
import torch

from pinn_thermal.core.attention import BaseAttention, build_attention
from pinn_thermal.core.base_model import BasePINNModel
from pinn_thermal.core.fields import ConstantField
from pinn_thermal.core.physics import derived_flux, gradients, heat_residual, mixed_residual
from pinn_thermal.core.problem import BoundaryPiece, InterfaceCloud, RegionSpec, ThermalProblem2D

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
    ) -> None:
        self.model = model
        self.problem = problem = model.problem
        self.seed = int(seed)
        self.sampling = sampling
        self.focus_criterion = focus_criterion
        self.focus_surfaces = bool(focus_surfaces)
        if focus_criterion not in FOCUS_CRITERIA:
            raise ValueError(f"focus_criterion debe ser uno de {FOCUS_CRITERIA}.")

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

        self._region_scales: tuple[dict[str, float], ...] = tuple(problem.scales(r) for r in problem.regions)
        self._region_amps: tuple[float, ...] = tuple(float(problem.amplitude(r, "region")) for r in problem.regions)
        self._region_is_const_k: tuple[bool, ...] = tuple(
            isinstance(r.conductivity_spec, ConstantField) for r in problem.regions
        )
        self._all_const_k_interior: bool = all(self._region_is_const_k)
        self._skip_pieces: bool = bool(self.exact_constraints and not self.exact_energy)
        self._global_batch_mode: str | None = self._resolve_global_batch_mode()

        self._rebuild_interior_cache()
        self._rebuild_surface_cache()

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
                and model.input_normalization in ("region_coordinates", "unit_box_v1")
                and (kind != "cusp_region_scaled" or hasattr(model, "_length_scale"))
            ):
                lins = _linear_layers(nets[0])
                if lins and lins[0].in_features == exp_in and lins[-1].out_features == n_reg:
                    return kind
            return None

        return None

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
        if xy_parts:
            self._int_xy = torch.cat(xy_parts, dim=0).detach().clone().requires_grad_(True)
            self._int_src = torch.cat(src_parts, dim=0).detach()
            self._int_rids = torch.cat(rid_parts, dim=0)
            self._int_inv_div = torch.cat(inv_div_parts, dim=0)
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
                if bc["type"] == "dirichlet":
                    dir_idx.append(idx_seg)
                    dir_targets.append(bc["value"](xy_t).to(device=device, dtype=dtype).detach())
                    dir_inv_counts.append(inv_cnt_t)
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
                    rob_inv_counts.append(inv_cnt_t)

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
        else:
            self._surf_xy = torch.empty((0, 2), dtype=dtype, device=device, requires_grad=True)
            self._surf_k = torch.empty((0, 1), dtype=dtype, device=device)
            self._surf_rids = torch.empty((0,), dtype=torch.long, device=device)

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
            sel_xy = np.vstack([group.xy[selected], base.xy[:uniform_count]])
            sel_normal = np.vstack([group.normal[selected], base.normal[:uniform_count]])
            if kind == "face":
                sel_right = np.vstack([self._right_xy(group)[selected], self._right_xy(base)[:uniform_count]])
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
        important = pool[np.argsort(-score)[: n // 2]]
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
            xy, rids, unit_box=(model.input_normalization == "unit_box_v1")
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
        q_pred_surf: torch.Tensor | None,
        parts: dict[str, torch.Tensor],
        constitutive: torch.Tensor,
        balance_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evalúa interfaces y fronteras externas en un único pase vectorizado sobre ``self._surf_xy``."""
        if len(self._surf_xy) == 0:
            return constitutive, balance_vec

        grad_surf = gradients(t_surf, self._surf_xy)[:, :2]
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

    def __call__(self) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        model, problem = self.model, self.problem
        zero = next(model.parameters()).new_zeros(())
        parts: dict[str, torch.Tensor] = {name: zero for name in LOSS_TERMS}
        region_pde: dict[str, torch.Tensor] = {}
        weighted_pde = zero
        constitutive = zero
        balance_vec = self._init_balance_vec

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

                if model.mixed:
                    if pred_int is None:
                        raise ValueError(f"El modelo mixto {model.architecture!r} devolvió flujo None.")
                    residual_all, law_all = mixed_residual(T_int, pred_int, self._int_xy, k_int, self._int_src)
                    constitutive = constitutive + 0.5 * (
                        ((law_all * self._int_inv_flux) ** 2) * self._int_inv_counts  # type: ignore[operator]
                    ).sum()
                else:
                    residual_all = heat_residual(T_int, self._int_xy, k_int, self._int_src)

                r2_all = (residual_all * self._int_inv_div) ** 2
                has_att = self.attention is not None
                for region, start, end in self._int_slices:
                    r2_reg = r2_all[start:end]
                    reg_mean = zero if r2_reg.numel() == 0 else torch.mean(r2_reg)
                    region_pde[region.name] = reg_mean
                    parts["pde"] = parts["pde"] + reg_mean
                    if has_att:
                        self.residuals[region.name] = r2_reg.detach()
                        if r2_reg.numel() > 0:
                            weighted_pde = weighted_pde + torch.mean(self.attention.weight(region.name) * r2_reg)  # type: ignore[union-attr]
            else:
                for region in problem.regions:
                    region_pde[region.name] = zero
                    if self.attention is not None:
                        self.residuals[region.name] = self._int_xy.new_zeros((0, 1))

            if len(self._surf_xy) > 0:
                t_surf, q_pred_surf = self._eval_batched_global(self._surf_xy, self._surf_rids)
                constitutive, balance_vec = self._accumulate_surfaces(
                    t_surf, q_pred_surf, parts, constitutive, balance_vec
                )
        else:
            for region in problem.regions:
                xy = self.interior[region.id]
                if len(xy) == 0:
                    region_pde[region.name] = zero
                    if self.attention is not None:
                        self.residuals[region.name] = xy.new_zeros((0, 1))
                    continue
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
                        constitutive = constitutive + torch.mean((law / scales["flux"]) ** 2)
                else:
                    residual = heat_residual(T, xy, k, self.sources[region.id])
                r2 = (residual / scales["divergence"]) ** 2
                reg_mean = zero if r2.numel() == 0 else torch.mean(r2)
                region_pde[region.name] = reg_mean
                parts["pde"] = parts["pde"] + reg_mean
                if self.attention is not None:
                    self.residuals[region.name] = r2.detach()
                    if r2.numel() > 0:
                        weighted_pde = weighted_pde + torch.mean(self.attention.weight(region.name) * r2)

            if len(self._surf_xy) > 0:
                t_surf, q_pred_surf = model.field_batched(self._surf_xy, self._surf_rids)
                constitutive, balance_vec = self._accumulate_surfaces(
                    t_surf, q_pred_surf, parts, constitutive, balance_vec
                )

        parts["constitutive"] = constitutive
        if self._skip_pieces:
            parts["energy"] = zero
            total = sum(
                self.weights[name] * parts[name]
                for name in ("pde", "constitutive", "interface_temperature", "interface_flux")
            )
        else:
            parts["energy"] = ((balance_vec / problem.power_scale) ** 2).sum()
            if self.exact_constraints:
                total = sum(
                    self.weights[name] * parts[name]
                    for name in ("pde", "energy", "constitutive", "interface_temperature", "interface_flux")
                )
            else:
                total = sum(self.weights[name] * value for name, value in parts.items())

        if self.attention is not None:
            # Conserva el valor escalar comparable de PDE, aplicando gradiente ponderado por atención
            total = total + self.weights["pde"] * (
                (weighted_pde - weighted_pde.detach()) - (parts["pde"] - parts["pde"].detach())
            )
        self.optimized_pde = (weighted_pde if self.attention is not None else parts["pde"]).detach()
        return total, parts, region_pde
