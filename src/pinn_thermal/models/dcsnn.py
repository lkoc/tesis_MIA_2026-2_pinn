"""Modelos globales capturadores de discontinuidades (``DCSNN``) y reescalados (``M0R``).

Referencias académicas (trazabilidad R4):
- Hu, W.-F., Lin, T.-S., & Lai, M.-C. (2022). A discontinuity capturing shallow neural
  network for elliptic interface problems (DCSNN). *J. Comput. Phys.*, 469, 111576.
  DOI: 10.1016/j.jcp.2022.111576.
- Wang, S., Wang, H., & Perdikaris, P. (2021). On the eigenvector bias of Fourier feature
  networks: From regression to solving multi-scale PDEs with physics-informed neural networks.
  *CMAME*, 384, 113938. DOI: 10.1016/j.cma.2021.113938 (características log-radiales hacia fuentes).
- Tseng, Y.-H., Lin, T.-S., Hu, W.-F., & Lai, M.-C. (2023). A cusp-capturing PINN for
  elliptic interface problems. *J. Comput. Phys.*, 491, 112359.
  DOI: 10.1016/j.jcp.2023.112359 (coordenadas locales por subregión).
- Boyd, J. P. (2001). *Chebyshev and Fourier Spectral Methods* (2nd ed.). Dover,
  ISBN 978-0486411835 (mapeo log-polar en coronas de razón alta).
- Paszke, A. et al. (2019). PyTorch. *NeurIPS* 32 (evaluación global por lotes ``field_batched``).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from pinn_thermal.core.base_model import BasePINNModel, ModelMetadata, ModelRegistry, build_mlp
from pinn_thermal.core.problem import RegionSpec, ThermalProblem2D


@ModelRegistry.register(
    "DCSNN",
    ModelMetadata(
        name="DCSNN",
        family="interface_enriched",
        partition="global",
        formulation="strong",
        authors="Hu, Lin & Lai (DCSNN) + Wang et al. / Tseng et al.",
        year=2022,
        doi="10.1016/j.jcp.2022.111576",
        summary=(
            "Discontinuity-Capturing Neural Network: una sola red neuronal aumenta su vector "
            "de entrada con un indicador discontinuo por región z(x), coordenadas locales y "
            "funciones de nivel."
        ),
        modifications=(
            "Adapta el indicador por pieza (Hu, Lin & Lai, 2022) a un número arbitrario de "
            "regiones incorporando coordenadas locales/log-polares por subdominio (Tseng et al., "
            "2023; Boyd, 2001), características log-radiales C^inf hacia fuentes (Wang et al., "
            "2021), funciones de nivel regularizadas, amplitud física regional y despacho "
            "vectorizado por lotes field_batched (Paszke et al., 2019)."
        ),
        supports_exact_constraints=False,
        supports_mixed_flux=False,
        tags=("interface-enriched", "global", "discontinuity-capturing"),
    ),
)
class DCSNNPINN(BasePINNModel):
    """Implementación 2D generalizada de ``DCSNN`` (Hu, Lin & Lai, 2022) con coordenadas multiescala."""

    model_kind = "dcsnn_global"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str = "DCSNN",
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
            input_normalization=input_normalization or "region_coordinates",
        )
        n_levels = len(problem._level_set_specs())
        x0, x1, y0, y1 = problem.bounds
        self._length_scale = max(math.hypot(x1 - x0, y1 - y0), 1e-12)
        self._region_amps = tuple(float(problem.amplitude(r, "region")) for r in problem.regions)
        in_features = problem.input_size(problem.regions[0], "global") + n_levels
        self.networks = nn.ModuleList([build_mlp(in_features, self.width, self.depth, 1, self.activation)])
        if len(problem.regions) > 1:
            last_linear = self.networks[0][-1]
            if isinstance(last_linear, nn.Linear):
                with torch.no_grad():
                    last_linear.weight.mul_(0.25)
        self.offsets = nn.ParameterList(
            [nn.Parameter(torch.zeros((), dtype=torch.float32)) for _ in problem.regions]
        )

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        rids = torch.full((len(xy),), region.id, dtype=torch.long, device=xy.device)
        coords = self.problem.coordinates_global_batched(
            xy,
            rids,
            unit_box=(self.input_normalization == "unit_box_v1"),
            mode=self.input_normalization,
        )
        levels = self.problem.level_sets(xy) / self._length_scale
        raw = self.networks[0](torch.cat([coords, levels], dim=1))[:, 0:1]
        amplitude = self._region_amps[region.id]
        temp = self.problem.T_ref + self.problem.T_scale * self.offsets[region.id] + amplitude * raw
        return temp, None

    def supports_batched_field(self) -> bool:
        return True

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: tuple[tuple[RegionSpec, int, int], ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if len(xy) == 0:
            return xy.new_zeros((0, 1)), None
        rids = region_ids.to(device=xy.device, dtype=torch.long)
        coords = self.problem.coordinates_global_batched(
            xy,
            rids,
            unit_box=(self.input_normalization == "unit_box_v1"),
            mode=self.input_normalization,
        )
        levels = self.problem.level_sets(xy) / self._length_scale
        raw = self.networks[0](torch.cat([coords, levels], dim=1))[:, 0:1]
        offsets_vec = torch.stack([p.to(dtype=xy.dtype, device=xy.device) for p in self.offsets])
        amps_vec = xy.new_tensor(self._region_amps)
        temp = (
            self.problem.T_ref
            + self.problem.T_scale * offsets_vec.index_select(0, rids).unsqueeze(1)
            + amps_vec.index_select(0, rids).unsqueeze(1) * raw
        )
        return temp, None

    def subnetwork_map(self) -> dict[str, nn.Module]:
        return {"global": self.networks[0]}


@ModelRegistry.register(
    "M0R",
    ModelMetadata(
        name="M0R",
        family="baseline_scaled",
        partition="global",
        formulation="strong",
        authors="Raissi et al. (base) + adaptación escalada de tesis",
        year=2025,
        doi="10.1016/j.jcp.2018.10.045",
        summary=(
            "PINN global escalada por región (M0R): mantiene una red compartida única pero "
            "escala cada cabeza de salida con su temperatura característica física Q*L^2/k."
        ),
        modifications=(
            "Corrige la subestimación de picos térmicos observada en M0 cuando coexisten fuentes "
            "intensas en conductores pequeños dentro de dominios extensos de suelo; incorpora "
            "coordenadas log-radiales en anillos de razón alta (ro/ri > 4.0, Boyd, 2001; Wang et al., "
            "2021) y evaluación global por lotes en PhysicsObjective (Paszke et al., 2019)."
        ),
        supports_exact_constraints=False,
        supports_mixed_flux=False,
        tags=("global", "region-scaled", "thesis-retained"),
    ),
)
class RegionScaledGlobalPINN(BasePINNModel):
    """PINN global ``M0R`` con escalamiento físico local por subregión."""

    model_kind = "global_region_scaled"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str = "M0R",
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
            input_normalization=input_normalization or "region_coordinates",
        )
        in_features = problem.input_size(problem.regions[0], "global")
        self._region_amps = tuple(float(problem.amplitude(r, "region")) for r in problem.regions)
        self.networks = nn.ModuleList(
            [build_mlp(in_features, self.width, self.depth, len(problem.regions), self.activation)]
        )
        self.offsets = nn.ParameterList(
            [nn.Parameter(torch.zeros((), dtype=torch.float32)) for _ in problem.regions]
        )

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.input_coordinates(region, xy)
        raw = self.networks[0](features)[:, region.id:region.id + 1]
        amplitude = self._region_amps[region.id]
        temp = self.problem.T_ref + self.problem.T_scale * self.offsets[region.id] + amplitude * raw
        return temp, None

    def supports_batched_field(self) -> bool:
        return True

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: tuple[tuple[RegionSpec, int, int], ...] | None = None,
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
        raw = self.networks[0](feats).gather(1, rids.unsqueeze(1))
        offsets_vec = torch.stack([p.to(dtype=xy.dtype, device=xy.device) for p in self.offsets])
        amps_vec = xy.new_tensor(self._region_amps)
        temp = (
            self.problem.T_ref
            + self.problem.T_scale * offsets_vec.index_select(0, rids).unsqueeze(1)
            + amps_vec.index_select(0, rids).unsqueeze(1) * raw
        )
        return temp, None

    def subnetwork_map(self) -> dict[str, nn.Module]:
        return {"global": self.networks[0]}
