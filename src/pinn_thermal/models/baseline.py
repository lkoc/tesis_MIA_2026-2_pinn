"""Modelos PINN base: ``M0`` (global), ``M1`` (descomposición por subdominios) y ``M2`` (mixto flujo-temperatura).

Estos tres modelos constituyen la línea base clásica sobre la que se comparan las
formulaciones enriquecidas (``CUSP``, ``CUSPR``, ``DCSNN``, ``FBPINN`` y variantes exactas).

Referencias académicas (trazabilidad R4):
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks.
  *J. Comput. Phys.*, 378, 686-707. DOI: 10.1016/j.jcp.2018.10.045 (``M0``).
- Jagtap, A. D., Kharazmi, E., & Karniadakis, G. E. (2020). Conservative physics-informed
  neural networks on discrete domains for conservation laws (cPINN). *CMAME*, 365, 113028.
  DOI: 10.1016/j.cma.2020.113028 (``M1``).
- Jagtap, A. D., & Karniadakis, G. E. (2020). Extended physics-informed neural networks
  (XPINNs): A generalized space-time domain decomposition based deep learning framework for
  nonlinear partial differential equations. *Commun. Comput. Phys.*, 28(5), 2002-2041.
  DOI: 10.4208/cicp.OA-2020-0164 (``M1``).
- Gladstone, R. J., Nabian, M. A., Sukumar, N., Srivastava, A., & Meidani, H. (2022).
  FO-PINNs: A first-order formulation for physics informed neural networks.
  arXiv:2210.14320, DOI: 10.48550/arXiv.2210.14320 (referenciado en el registro base previo
  como arXiv:2211.09321) (``M2``).
- Carslaw, H. S., & Jaeger, J. C. (1959). *Conduction of Heat in Solids* (2nd ed.).
  Oxford University Press, ISBN 978-0198533689 (base radial de Green 2D ``1/r`` para flujo).
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from pinn_thermal.core.base_model import (
    BasePINNModel,
    ModelMetadata,
    ModelRegistry,
    batched_mlp_forward,
    build_mlp,
    can_batch_mlps,
)
from pinn_thermal.core.problem import RegionSpec, ThermalProblem2D
from pinn_thermal.core.shapes import ANNULUS_LOG_RATIO_THRESHOLD


class _OffsetMLPModel(BasePINNModel):
    """Base interna compartida para redes MLP con sesgos regionales entrenables (``offsets``)."""

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str,
        width: int = 32,
        depth: int = 3,
        activation: str = "tanh",
        partition: str = "region",
        formulation: str = "strong",
        input_normalization: str | None = None,
    ) -> None:
        super().__init__(
            problem=problem,
            architecture=architecture,
            width=width,
            depth=depth,
            activation=activation,
            partition=partition,
            formulation=formulation,
            input_normalization=input_normalization or "region_coordinates",
        )
        self.networks = nn.ModuleList()
        self.offsets = nn.ParameterList()

    def _raw_with_offset(
        self,
        network: nn.Module,
        offset: nn.Parameter,
        features: torch.Tensor,
        amplitude: float,
        channel: int = 0,
    ) -> torch.Tensor:
        raw = network(features)[:, channel:channel + 1]
        return self.problem.T_ref + self.problem.T_scale * offset + float(amplitude) * raw

    def _batched_raw_by_slice(
        self,
        xy: torch.Tensor,
        region_slices: tuple[tuple[RegionSpec, int, int], ...] | None,
    ) -> list[tuple[RegionSpec, int, int, torch.Tensor]] | None:
        """Evalúa subredes homogéneas por lotes ``torch.bmm`` sobre segmentos contiguos."""
        if region_slices is None or len(xy) == 0:
            return None
        cursor = 0
        non_empty: list[tuple[int, RegionSpec, int, int, torch.Tensor]] = []
        for region, start, end in region_slices:
            if start != cursor:
                return None
            cursor = end
            if end > start:
                feats = self.input_coordinates(region, xy[start:end])
                non_empty.append((len(non_empty), region, start, end, feats))
        if cursor != len(xy) or not non_empty:
            return None

        groups: dict[tuple[int, int], list[tuple[int, RegionSpec, torch.Tensor]]] = {}
        for pos, region, _s, _e, feats in non_empty:
            net = self.networks[region.id]
            last_lin = [m for m in net.modules() if isinstance(m, nn.Linear)][-1]
            key = (int(feats.shape[1]), int(last_lin.out_features))
            groups.setdefault(key, []).append((pos, region, feats))

        raw_outputs: list[torch.Tensor | None] = [None] * len(non_empty)
        for _key, items in groups.items():
            nets = [self.networks[region.id] for _, region, _ in items]
            lengths = [int(feats.shape[0]) for _, _, feats in items]
            min_len, max_len = min(lengths), max(lengths)
            if len(items) >= 2 and can_batch_mlps(nets) and max_len <= 2 * max(min_len, 1):
                if min_len == max_len:
                    x_b = torch.stack([feats for _, _, feats in items], dim=0)
                else:
                    x_b = torch.stack(
                        [F.pad(feats, (0, 0, 0, max_len - feats.shape[0])) for _, _, feats in items],
                        dim=0,
                    )
                raw_b = batched_mlp_forward(nets, x_b, self.activation)  # type: ignore[arg-type]
                for g_idx, (pos, _region, feats) in enumerate(items):
                    raw_outputs[pos] = raw_b[g_idx, : len(feats)]
            else:
                for pos, region, feats in items:
                    raw_outputs[pos] = self.networks[region.id](feats)

        result: list[tuple[RegionSpec, int, int, torch.Tensor]] = []
        for pos, region, start, end, _feats in non_empty:
            raw_t = raw_outputs[pos]
            assert raw_t is not None
            result.append((region, start, end, raw_t))
        return result


@ModelRegistry.register(
    "M0",
    ModelMetadata(
        name="M0",
        family="baseline",
        partition="global",
        formulation="strong",
        authors="Raissi, Perdikaris & Karniadakis",
        year=2019,
        doi="10.1016/j.jcp.2018.10.045",
        summary=(
            "PINN global clásica en formulación fuerte de segundo orden: una única red "
            "compartida recibe coordenadas normalizadas y salidas por región con escala global."
        ),
        modifications=(
            "Se emplea una red escalar continua única sobre coordenadas globales normalizadas "
            "del dominio (x, y) manteniendo escala térmica uniforme T_scale y sesgo global único."
        ),
        supports_exact_constraints=False,
        supports_mixed_flux=False,
        tags=("baseline", "global", "strong-form"),
    ),
)
class M0GlobalPINN(_OffsetMLPModel):
    """PINN global única ``M0`` con campo escalar continuo y escala térmica uniforme ``T_scale``."""

    model_kind = "baseline_global"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str = "M0",
        width: int = 32,
        depth: int = 3,
        activation: str = "tanh",
        input_normalization: str | None = None,
        **_extra: object,
    ) -> None:
        super().__init__(
            problem=problem,
            architecture=architecture,
            width=width,
            depth=depth,
            activation=activation,
            partition="global",
            formulation="strong",
            input_normalization=input_normalization,
        )
        self.networks.append(build_mlp(2, self.width, self.depth, 1, self.activation))
        self.offsets.append(nn.Parameter(torch.zeros((), dtype=torch.float32)))

    def _features(self, xy: torch.Tensor) -> torch.Tensor:
        norm = self.problem.normalized_xy(xy, mode=self.input_normalization)
        if self.input_normalization == "unit_box_v1":
            norm = (norm + 1.0) * 0.5
        return norm

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        raw = self.networks[0](self._features(xy))[:, 0:1]
        temp = self.problem.T_ref + self.problem.T_scale * (self.offsets[0] + raw)
        return temp, None

    def subnetwork_map(self) -> dict[str, nn.Module]:
        return {"global": self.networks[0]}


@ModelRegistry.register(
    "M1",
    ModelMetadata(
        name="M1",
        family="baseline",
        partition="region",
        formulation="strong",
        authors="Jagtap, Kharazmi & Karniadakis (cPINN / XPINN)",
        year=2020,
        doi="10.1016/j.cma.2020.113028",
        summary=(
            "Descomposición conservativa de dominio (cPINN/XPINN) en formulación fuerte: "
            "asigna una subred neuronal independiente a cada material o subregión física."
        ),
        modifications=(
            "Especialización para cables subterráneos concéntricos sobre cPINN/XPINN "
            "(Jagtap et al., 2020, DOI: 10.4208/cicp.OA-2020-0164): usa coordenadas locales "
            "normalizadas (cartesianas con distancia log-radial en suelo, polares periódicas "
            "(rho, cos theta, sin theta) en coronas circulares, mapeo log-radial para ro/ri > 4.0 "
            "según Boyd, 2001) y amplitud adimensional Q*L^2/k."
        ),
        supports_exact_constraints=False,
        supports_mixed_flux=False,
        tags=("baseline", "subdomain", "strong-form", "thesis-retained"),
    ),
)
class M1SubdomainPINN(_OffsetMLPModel):
    """PINN descompuesta por subdominio ``M1`` con subredes independientes por material."""

    model_kind = "baseline_subdomain"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str = "M1",
        width: int = 32,
        depth: int = 3,
        activation: str = "tanh",
        input_normalization: str | None = None,
        **_extra: object,
    ) -> None:
        super().__init__(
            problem=problem,
            architecture=architecture,
            width=width,
            depth=depth,
            activation=activation,
            partition="region",
            formulation="strong",
            input_normalization=input_normalization,
        )
        for region in problem.regions:
            in_features = problem.input_size(region, "region")
            self.networks.append(build_mlp(in_features, self.width, self.depth, 1, self.activation))
            self.offsets.append(nn.Parameter(torch.zeros((), dtype=torch.float32)))

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.input_coordinates(region, xy)
        amplitude = self.problem.amplitude(region, "region")
        temp = self._raw_with_offset(self.networks[region.id], self.offsets[region.id], features, amplitude, channel=0)
        return temp, None

    def supports_batched_field(self) -> bool:
        return True

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: tuple[tuple[RegionSpec, int, int], ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batched = self._batched_raw_by_slice(xy, region_slices)
        if batched is None:
            return super().field_batched(xy, region_ids, region_slices=region_slices)
        t_parts: list[torch.Tensor] = []
        for region, _start, _end, raw in batched:
            amplitude = self.problem.amplitude(region, "region")
            t_parts.append(self.problem.T_ref + self.problem.T_scale * self.offsets[region.id] + float(amplitude) * raw[:, 0:1])
        return torch.cat(t_parts, dim=0), None


@ModelRegistry.register(
    "M2",
    ModelMetadata(
        name="M2",
        family="mixed",
        partition="region",
        formulation="mixed",
        authors="Gladstone, Nabian, Sukumar, Srivastava & Meidani (FO-PINNs)",
        year=2022,
        doi="10.48550/arXiv.2210.14320 (arXiv:2210.14320; ref. base arXiv:2211.09321)",
        summary=(
            "Formulación mixta de primer orden por subdominio: cada subred predice de forma "
            "simultánea temperatura T y vector de flujo térmico q = (qx, qy), evitando segundas derivadas."
        ),
        modifications=(
            "Se acopla la ley constitutiva adimensional q + k*grad(T) = 0 mediante las escalas "
            "locales de cada material, imponiendo continuidad de temperatura y flujo normal en "
            "interfaces, junto con envolvente radial l_eff/r en anillos de razón alta (ro/ri > 4.0) "
            "y base radial C^inf de función de Green 2D (Carslaw & Jaeger, 1959) para cables en suelo "
            "(citado en el registro base previo como arXiv:2211.09321)."
        ),
        supports_exact_constraints=False,
        supports_mixed_flux=True,
        tags=("mixed", "first-order", "subdomain", "thesis-retained"),
    ),
)
class M2MixedFluxPINN(_OffsetMLPModel):
    """PINN mixta ``M2`` que aproxima temperatura y vector flujo térmico en primer orden."""

    model_kind = "mixed_subdomain"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str = "M2",
        width: int = 32,
        depth: int = 3,
        activation: str = "tanh",
        input_normalization: str | None = None,
        **_extra: object,
    ) -> None:
        super().__init__(
            problem=problem,
            architecture=architecture,
            width=width,
            depth=depth,
            activation=activation,
            partition="region",
            formulation="mixed",
            input_normalization=input_normalization,
        )
        cab_centers: list[tuple[float, float]] = []
        cab_radii: list[float] = []
        cab_q: list[float] = []
        if problem.cable_layout:
            for cable in problem.cable_layout:
                r_c = max(float(cable.radius), 1e-12)
                p_c = float(problem._cable_power_abs.get(cable.index, 0.0))
                q_c = max(p_c / (2.0 * math.pi * r_c), 1.0)
                cab_centers.append((float(cable.center[0]), float(cable.center[1])))
                cab_radii.append(r_c)
                cab_q.append(q_c)
        elif problem.source_disks:
            n_src = max(len(problem.source_disks), 1)
            for disk in problem.source_disks:
                r_c = max(float(disk.radius_m), 1e-12)  # type: ignore[attr-defined]
                q_c = max(float(problem.power_scale) / (2.0 * math.pi * r_c * n_src), 1.0)
                cx, cy = disk.center  # type: ignore[attr-defined]
                cab_centers.append((float(cx), float(cy)))
                cab_radii.append(r_c)
                cab_q.append(q_c)

        self._cab_centers: tuple[tuple[float, float], ...] = tuple(cab_centers)
        self._cab_radii: tuple[float, ...] = tuple(cab_radii)
        self._cab_q: tuple[float, ...] = tuple(cab_q)
        self._annulus_l_eff: dict[int, tuple[tuple[float, float], float]] = {}
        self._region_scales: list[tuple[float, float]] = []

        n_cab = len(self._cab_centers)
        for region in problem.regions:
            in_features = problem.input_size(region, "region")
            use_green = n_cab > 0 and region.shape.shape_type in ("rectangle", "polygon")
            out_features = (3 + n_cab) if use_green else 3
            net = build_mlp(in_features, self.width, self.depth, out_features, self.activation)
            if use_green:
                last = net[-1]
                if isinstance(last, nn.Linear):
                    with torch.no_grad():
                        last.weight[3:].mul_(0.1)
                        last.bias[3:].zero_()
            self.networks.append(net)
            self.offsets.append(nn.Parameter(torch.zeros((), dtype=torch.float32)))
            self._region_scales.append(
                (float(problem.amplitude(region, "region")), float(problem.scales(region)["flux"]))
            )
            if region.shape.shape_type == "annulus":
                ri = float(region.shape.inner_radius_m)  # type: ignore[attr-defined]
                ro = float(region.shape.outer_radius_m)  # type: ignore[attr-defined]
                if (ro / max(ri, 1e-12)) > ANNULUS_LOG_RATIO_THRESHOLD:
                    cx, cy = region.shape.center  # type: ignore[attr-defined]
                    self._annulus_l_eff[region.id] = ((float(cx), float(cy)), math.sqrt(ri * ro))

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.input_coordinates(region, xy)
        raw = self.networks[region.id](features)
        amplitude, flux_scale = self._region_scales[region.id]
        temp = self.problem.T_ref + self.problem.T_scale * self.offsets[region.id] + amplitude * raw[:, 0:1]
        flux = flux_scale * raw[:, 1:3]
        if region.id in self._annulus_l_eff:
            center, l_eff = self._annulus_l_eff[region.id]
            c_t = xy.new_tensor(center)
            r = torch.linalg.vector_norm(xy[:, :2] - c_t, dim=1, keepdim=True).clamp_min(1e-12)
            flux = flux * (l_eff / r)
        elif self._cab_centers and region.shape.shape_type in ("rectangle", "polygon"):
            centers = xy.new_tensor(self._cab_centers).unsqueeze(0)
            radii = xy.new_tensor(self._cab_radii).view(1, -1, 1)
            q_cab = xy.new_tensor(self._cab_q).view(1, -1, 1)
            diff = xy[:, None, :2] - centers
            r2 = (diff * diff).sum(dim=2, keepdim=True)
            basis = (radii / (r2 + radii * radii)) * diff
            flux = flux + (raw[:, 3:].unsqueeze(2) * q_cab * basis).sum(dim=1)
        return temp, flux

    def supports_batched_field(self) -> bool:
        return True

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: tuple[tuple[RegionSpec, int, int], ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batched = self._batched_raw_by_slice(xy, region_slices)
        if batched is None:
            return super().field_batched(xy, region_ids, region_slices=region_slices)
        t_parts: list[torch.Tensor] = []
        q_parts: list[torch.Tensor] = []
        centers_cache: torch.Tensor | None = None
        radii_cache: torch.Tensor | None = None
        q_cab_cache: torch.Tensor | None = None
        for region, start, end, raw in batched:
            amplitude, flux_scale = self._region_scales[region.id]
            t_seg = self.problem.T_ref + self.problem.T_scale * self.offsets[region.id] + amplitude * raw[:, 0:1]
            flux = flux_scale * raw[:, 1:3]
            xy_seg = xy[start:end]
            if region.id in self._annulus_l_eff:
                center, l_eff = self._annulus_l_eff[region.id]
                c_t = xy.new_tensor(center)
                r = torch.linalg.vector_norm(xy_seg[:, :2] - c_t, dim=1, keepdim=True).clamp_min(1e-12)
                flux = flux * (l_eff / r)
            elif self._cab_centers and region.shape.shape_type in ("rectangle", "polygon"):
                if centers_cache is None:
                    centers_cache = xy.new_tensor(self._cab_centers).unsqueeze(0)
                    radii_cache = xy.new_tensor(self._cab_radii).view(1, -1, 1)
                    q_cab_cache = xy.new_tensor(self._cab_q).view(1, -1, 1)
                assert radii_cache is not None and q_cab_cache is not None
                diff = xy_seg[:, None, :2] - centers_cache
                r2 = (diff * diff).sum(dim=2, keepdim=True)
                basis = (radii_cache / (r2 + radii_cache * radii_cache)) * diff
                flux = flux + (raw[:, 3:].unsqueeze(2) * q_cab_cache * basis).sum(dim=1)
            t_parts.append(t_seg)
            q_parts.append(flux)
        return torch.cat(t_parts, dim=0), torch.cat(q_parts, dim=0)
