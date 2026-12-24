"""Finite Basis Physics-Informed Neural Network (``FBPINN``) para conducción térmica 2D.

Implementación basada en Moseley, Markham & Nissen-Meyer (2023) usando ventanas
solapadas tipo partición de la unidad en subdominios de suelo/material y subredes
independientes sobre regiones de cable o capas diferenciadas.

Referencias académicas y de código abierto (trazabilidad R4):
- Moseley, B., Markham, A., & Nissen-Meyer, T. (2023). Finite basis physics-informed
  neural networks (FBPINNs): a scalable domain decomposition approach for solving
  differential equations. *Adv. Comput. Math.*, 49, 62. DOI: 10.1007/s10444-023-10065-9.
- Repositorio de referencia open source: ``benmoseley/FBPINNs``
  (https://github.com/benmoseley/FBPINNs, licencia MIT; descomposición en ventanas
  solapadas con partición de la unidad normalizada).
- Perlin, K. (2002). Improving noise. *ACM Trans. Graph.*, 21(3), 681-682.
  DOI: 10.1145/566654.566636 (polinomio C^2 ``smootherstep`` para ventanas sin singularidad).
- Boyd, J. P. (2001). *Chebyshev and Fourier Spectral Methods* (2nd ed.). Dover,
  ISBN 978-0486411835 (partición log-radial 1D para coronas anulares de razón alta).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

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


@dataclass(frozen=True)
class _TileWindow:
    """Especificación de ventana tensorizada y caja local de normalización para ``FBPINN``."""

    net_idx: int
    box: tuple[float, float, float, float] | None
    x_left: tuple[float, float] | None = None
    x_right: tuple[float, float] | None = None
    y_left: tuple[float, float] | None = None
    y_right: tuple[float, float] | None = None
    additive: bool = False


@ModelRegistry.register(
    "FBPINN",
    ModelMetadata(
        name="FBPINN",
        family="domain_decomposition",
        partition="region",
        formulation="strong",
        authors="Moseley, Markham & Nissen-Meyer (FBPINN)",
        year=2023,
        doi="10.1007/s10444-023-10065-9",
        summary=(
            "Red neuronal de base finita (Finite Basis PINN): descompone regiones extensas en "
            "ventanas espaciales solapadas suavemente ponderadas mediante partición de la unidad."
        ),
        modifications=(
            "Las regiones rectangulares o poligonales de suelo se particionan en ventanas C2 "
            "tipo partición de la unidad (smootherstep de Perlin, 2002, DOI: 10.1145/566654.566636 "
            "en solapamientos interiores y valor 1 en bordes globales; adaptado de Moseley et al., "
            "2023 y https://github.com/benmoseley/FBPINNs bajo licencia MIT) con guardas de razón "
            "de aspecto y bisección completa por estratos de mayor prioridad, además de ventanas "
            "log-radiales 1D en anillos de razón alta (ro/ri > 4.0, Boyd, 2001) y cálculo vectorizado de pesos."
        ),
        supports_exact_constraints=False,
        supports_mixed_flux=False,
        tags=("domain-decomposition", "partition-of-unity", "overlapping-windows"),
    ),
)
class FBPINNPINN(BasePINNModel):
    """``FBPINN`` con partición de la unidad por ventanas solapadas y subredes locales."""

    model_kind = "fbpinn"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str = "FBPINN",
        width: int = 32,
        depth: int = 3,
        activation: str = "tanh",
        input_normalization: str | None = None,
        overlap: float = 0.25,
        grid_nx: int = 2,
        grid_ny: int = 2,
        annulus_n_rad: int = 2,
        aspect_ratio_threshold: float = 4.0,
        trench_zoom: bool = False,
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
            input_normalization=input_normalization or "region_coordinates",
        )
        self.overlap = float(overlap)
        self.grid_nx = max(1, int(grid_nx))
        self.grid_ny = max(1, int(grid_ny))
        self.annulus_n_rad = max(1, int(annulus_n_rad))
        self.aspect_ratio_threshold = float(aspect_ratio_threshold)
        self.trench_zoom = bool(trench_zoom)

        self.networks = nn.ModuleList()
        self.offsets = nn.ParameterList([nn.Parameter(torch.zeros((), dtype=torch.float32)) for _ in problem.regions])
        self._region_windows: dict[int, list[_TileWindow]] = {}
        self._annulus_log_regions: set[int] = set()
        self._rect_tile_specs: dict[int, dict[str, list[float]]] = {}
        self._rect_tensor_cache: dict[tuple[int, torch.device, torch.dtype], dict[str, torch.Tensor]] = {}
        self._subnet_keys: list[str] = []

        alpha = min(max(self.overlap, 1e-3), 0.5)
        for region in problem.regions:
            in_features = problem.input_size(region, "region")
            if region.shape.shape_type == "rectangle" and (self.grid_nx > 1 or self.grid_ny > 1):
                x0, x1, y0, y1 = region.shape.bounds  # type: ignore[attr-defined]
                dx_box = max(float(x1 - x0), 1e-12)
                dy_box = max(float(y1 - y0), 1e-12)
                tol = 1e-6 * max(dx_box, dy_box, 1.0)
                nx, ny = self.grid_nx, self.grid_ny

                # Guarda de razón de aspecto: evita solapamientos de curvatura extrema en láminas delgadas
                if (dx_box / dy_box) >= self.aspect_ratio_threshold:
                    ny = 1
                if (dy_box / dx_box) >= self.aspect_ratio_threshold:
                    nx = 1

                # Guarda de bisección completa por región rectangular de mayor prioridad
                for other in problem.regions:
                    if other.id != region.id and other.priority > region.priority and other.shape.shape_type == "rectangle":
                        ox0, ox1, oy0, oy1 = other.shape.bounds  # type: ignore[attr-defined]
                        if ox0 <= x0 + tol and ox1 >= x1 - tol and oy0 > y0 + tol and oy1 < y1 - tol:
                            ny = 1
                        if oy0 <= y0 + tol and oy1 >= y1 - tol and ox0 > x0 + tol and ox1 < x1 - tol:
                            nx = 1

                if nx > 1 or ny > 1:
                    dx = dx_box / nx
                    dy = dy_box / ny
                    windows: list[_TileWindow] = []
                    for ix in range(nx):
                        wx0 = x0 if ix == 0 else x0 + (ix - alpha) * dx
                        wx1 = x1 if ix == nx - 1 else x0 + (ix + 1.0 + alpha) * dx
                        x_left = (x0 + (ix - alpha) * dx, x0 + (ix + alpha) * dx) if ix > 0 else None
                        x_right = (
                            (x0 + (ix + 1.0 - alpha) * dx, x0 + (ix + 1.0 + alpha) * dx)
                            if ix < nx - 1
                            else None
                        )
                        for iy in range(ny):
                            wy0 = y0 if iy == 0 else y0 + (iy - alpha) * dy
                            wy1 = y1 if iy == ny - 1 else y0 + (iy + 1.0 + alpha) * dy
                            y_left = (y0 + (iy - alpha) * dy, y0 + (iy + alpha) * dy) if iy > 0 else None
                            y_right = (
                                (y0 + (iy + 1.0 - alpha) * dy, y0 + (iy + 1.0 + alpha) * dy)
                                if iy < ny - 1
                                else None
                            )
                            net_idx = len(self.networks)
                            self.networks.append(build_mlp(in_features, self.width, self.depth, 1, self.activation))
                            self._subnet_keys.append(f"fbpinn:{region.name}:tile_{ix}_{iy}")
                            windows.append(
                                _TileWindow(
                                    net_idx=net_idx,
                                    box=(wx0, wx1, wy0, wy1),
                                    x_left=x_left,
                                    x_right=x_right,
                                    y_left=y_left,
                                    y_right=y_right,
                                )
                            )
                    if self.trench_zoom and region.kind == "soil" and problem.cable_layout:
                        zoom_win = self._build_trench_zoom_window(
                            problem=problem,
                            region=region,
                            in_features=in_features,
                            box=(float(x0), float(x1), float(y0), float(y1)),
                            tol=tol,
                        )
                        if zoom_win is not None:
                            windows.append(zoom_win)
                    self._region_windows[region.id] = windows
                    self._rect_tile_specs[region.id] = self._build_rect_spec(windows)
                    continue

            if (
                region.shape.shape_type == "annulus"
                and (float(region.shape.outer_radius_m) / max(float(region.shape.inner_radius_m), 1e-12))  # type: ignore[attr-defined]
                > ANNULUS_LOG_RATIO_THRESHOLD
                and self.annulus_n_rad > 1
            ):
                d_rho = 2.0 / self.annulus_n_rad
                windows = []
                for ir in range(self.annulus_n_rad):
                    r0 = -1.0 if ir == 0 else -1.0 + (ir - alpha) * d_rho
                    r1 = 1.0 if ir == self.annulus_n_rad - 1 else -1.0 + (ir + 1.0 + alpha) * d_rho
                    r_left = (-1.0 + (ir - alpha) * d_rho, -1.0 + (ir + alpha) * d_rho) if ir > 0 else None
                    r_right = (
                        (-1.0 + (ir + 1.0 - alpha) * d_rho, -1.0 + (ir + 1.0 + alpha) * d_rho)
                        if ir < self.annulus_n_rad - 1
                        else None
                    )
                    net_idx = len(self.networks)
                    self.networks.append(build_mlp(in_features, self.width, self.depth, 1, self.activation))
                    self._subnet_keys.append(f"fbpinn:{region.name}:rad_{ir}")
                    windows.append(
                        _TileWindow(
                            net_idx=net_idx,
                            box=(r0, r1, -1.0, 1.0),
                            x_left=r_left,
                            x_right=r_right,
                        )
                    )
                self._region_windows[region.id] = windows
                self._annulus_log_regions.add(region.id)
                continue

            net_idx = len(self.networks)
            self.networks.append(build_mlp(in_features, self.width, self.depth, 1, self.activation))
            self._subnet_keys.append(f"region:{region.name}")
            if self.trench_zoom and region.kind == "soil" and region.shape.shape_type == "rectangle" and problem.cable_layout:
                x0, x1, y0, y1 = region.shape.bounds  # type: ignore[attr-defined]
                tol = 1e-6 * max(float(x1 - x0), float(y1 - y0), 1.0)
                zoom_win = self._build_trench_zoom_window(
                    problem=problem,
                    region=region,
                    in_features=in_features,
                    box=(float(x0), float(x1), float(y0), float(y1)),
                    tol=tol,
                )
                if zoom_win is not None:
                    windows = [_TileWindow(net_idx=net_idx, box=(float(x0), float(x1), float(y0), float(y1))), zoom_win]
                    self._region_windows[region.id] = windows
                    self._rect_tile_specs[region.id] = self._build_rect_spec(windows)
                    continue
            self._region_windows[region.id] = [_TileWindow(net_idx=net_idx, box=None)]

    def _build_trench_zoom_window(
        self,
        problem: ThermalProblem2D,
        region: RegionSpec,
        in_features: int,
        box: tuple[float, float, float, float],
        tol: float,
    ) -> _TileWindow | None:
        """Crea una subventana multiescala centrada en el racimo de cables cuando cubre <50% del suelo."""
        x0, x1, y0, y1 = box
        dom_area = max((x1 - x0) * (y1 - y0), 1e-12)
        cables = problem.cable_layout
        cx_min = min(float(c.center[0]) - float(c.radius) for c in cables)
        cx_max = max(float(c.center[0]) + float(c.radius) for c in cables)
        cy_min = min(float(c.center[1]) - float(c.radius) for c in cables)
        cy_max = max(float(c.center[1]) + float(c.radius) for c in cables)
        max_r = max(float(c.radius) for c in cables)
        cluster_w = max(cx_max - cx_min, 2.0 * max_r)
        cluster_h = max(cy_max - cy_min, 2.0 * max_r)
        pad = max(3.0 * max_r, 0.5 * max(cluster_w, cluster_h))
        zx0 = max(x0, cx_min - pad)
        zx1 = min(x1, cx_max + pad)
        zy0 = max(y0, cy_min - pad)
        zy1 = min(y1, cy_max + pad)
        if zx1 <= zx0 + tol or zy1 <= zy0 + tol:
            return None
        if ((zx1 - zx0) * (zy1 - zy0)) >= 0.5 * dom_area:
            return None
        tx_pad = max(min(0.3 * (zx1 - zx0), 0.5 * pad), 1e-6)
        ty_pad = max(min(0.3 * (zy1 - zy0), 0.5 * pad), 1e-6)
        x_left = (zx0, zx0 + tx_pad) if zx0 > x0 + tol else None
        x_right = (zx1 - tx_pad, zx1) if zx1 < x1 - tol else None
        y_left = (zy0, zy0 + ty_pad) if zy0 > y0 + tol else None
        y_right = (zy1 - ty_pad, zy1) if zy1 < y1 - tol else None
        net_idx = len(self.networks)
        zoom_net = build_mlp(in_features, self.width, self.depth, 1, self.activation)
        linear_layers = [m for m in zoom_net.modules() if isinstance(m, nn.Linear)]
        if linear_layers:
            with torch.no_grad():
                linear_layers[-1].weight.mul_(1e-3)
                if linear_layers[-1].bias is not None:
                    linear_layers[-1].bias.zero_()
        self.networks.append(zoom_net)
        self._subnet_keys.append(f"fbpinn:{region.name}:trench_zoom")
        return _TileWindow(
            net_idx=net_idx,
            box=(zx0, zx1, zy0, zy1),
            x_left=x_left,
            x_right=x_right,
            y_left=y_left,
            y_right=y_right,
            additive=True,
        )

    @staticmethod
    def _build_rect_spec(windows: list[_TileWindow]) -> dict[str, list[float]]:
        spec: dict[str, list[float]] = {
            "x0": [], "inv_dx": [], "y0": [], "inv_dy": [],
            "xl_a": [], "xl_inv": [], "xr_a": [], "xr_inv": [],
            "yl_a": [], "yl_inv": [], "yr_a": [], "yr_inv": [],
            "is_additive": [],
        }
        for win in windows:
            assert win.box is not None
            bx0, bx1, by0, by1 = win.box
            spec["x0"].append(bx0)
            spec["inv_dx"].append(2.0 / max(bx1 - bx0, 1e-12))
            spec["y0"].append(by0)
            spec["inv_dy"].append(2.0 / max(by1 - by0, 1e-12))
            for key_pair, bound in (
                (("xl_a", "xl_inv"), win.x_left),
                (("xr_a", "xr_inv"), win.x_right),
                (("yl_a", "yl_inv"), win.y_left),
                (("yr_a", "yr_inv"), win.y_right),
            ):
                if bound is None:
                    # Valores dummy con inv=0 y a=0 -> clamp en [0, 1] da s=0 (smootherstep=0 o 1-0=1)
                    spec[key_pair[0]].append(0.0)
                    spec[key_pair[1]].append(0.0)
                else:
                    spec[key_pair[0]].append(bound[0])
                    spec[key_pair[1]].append(1.0 / max(bound[1] - bound[0], 1e-12))
            spec["is_additive"].append(1.0 if win.additive else 0.0)
        # Nota: para left=None queremos w=1, por lo que si xl_inv==0 usamos s=1.0; para right=None s=0.0
        return spec

    def _rect_spec_tensors(self, region_id: int, ref: torch.Tensor) -> dict[str, torch.Tensor]:
        """Cachea los tensores constantes de ventana rectangular por dispositivo y precisión."""
        key = (region_id, ref.device, ref.dtype)
        cached = self._rect_tensor_cache.get(key)
        if cached is None:
            spec = self._rect_tile_specs[region_id]
            cached = {k: ref.new_tensor(v).unsqueeze(0) for k, v in spec.items()}
            self._rect_tensor_cache[key] = cached
        return cached

    def supports_batched_field(self) -> bool:
        """Habilita evaluación global en un único pase autograd desde ``PhysicsObjective``."""
        return True

    @staticmethod
    def _smootherstep(s: torch.Tensor) -> torch.Tensor:
        """Polinomio C2 de Perlin (2002, DOI: 10.1145/566654.566636) monótono en [0, 1]."""
        t = s.clamp(0.0, 1.0)
        return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))

    @classmethod
    def _axis_window(
        cls,
        coord: torch.Tensor,
        left: tuple[float, float] | None,
        right: tuple[float, float] | None,
    ) -> torch.Tensor:
        w = torch.ones_like(coord)
        if left is not None:
            a, b = left
            w = w * cls._smootherstep((coord - a) / max(b - a, 1e-12))
        if right is not None:
            a, b = right
            w = w * (1.0 - cls._smootherstep((coord - a) / max(b - a, 1e-12)))
        return w

    @classmethod
    def _window_weight(cls, xy: torch.Tensor, win: _TileWindow) -> torch.Tensor:
        return cls._axis_window(xy[:, 0:1], win.x_left, win.x_right) * cls._axis_window(
            xy[:, 1:2], win.y_left, win.y_right
        )

    @staticmethod
    def _tile_coords(xy: torch.Tensor, box: tuple[float, float, float, float]) -> torch.Tensor:
        x0, x1, y0, y1 = box
        tx = 2.0 * (xy[:, 0:1] - x0) / max(x1 - x0, 1e-12) - 1.0
        ty = 2.0 * (xy[:, 1:2] - y0) / max(y1 - y0, 1e-12) - 1.0
        return torch.cat([tx, ty], dim=1)

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        windows = self._region_windows[region.id]
        amplitude = self.problem.amplitude(region, "region")
        base_features = self.input_coordinates(region, xy)

        if len(windows) == 1 and windows[0].box is None:
            raw = self.networks[windows[0].net_idx](base_features)
            temp = self.problem.T_ref + self.problem.T_scale * self.offsets[region.id] + amplitude * raw
            return temp, None

        if region.id in self._annulus_log_regions:
            rho = base_features[:, 0:1]
            rho_win = (2.0 * rho - 1.0) if self.input_normalization == "unit_box_v1" else rho
            ws = [self._axis_window(rho_win, win.x_left, win.x_right) for win in windows]
            w_sum = sum(ws).clamp_min(1e-12)
            ang_tail = base_features[:, 1:]
            tile_nets = [self.networks[win.net_idx] for win in windows]
            if len(windows) >= 2 and can_batch_mlps(tile_nets):
                local_rs: list[torch.Tensor] = []
                for win in windows:
                    assert win.box is not None
                    r0, r1 = win.box[0], win.box[1]
                    local_r = 2.0 * (rho_win - r0) / max(r1 - r0, 1e-12) - 1.0
                    if self.input_normalization == "unit_box_v1":
                        local_r = (local_r + 1.0) * 0.5
                    local_rs.append(local_r)
                r_b = torch.stack(local_rs, dim=0)
                if ang_tail.shape[1] > 0:
                    tail_b = ang_tail.unsqueeze(0).expand(len(windows), -1, -1)
                    x_b = torch.cat([r_b, tail_b], dim=2)
                else:
                    x_b = r_b
                raw_all = batched_mlp_forward(tile_nets, x_b, self.activation)  # type: ignore[arg-type]
                w_norm = torch.stack([w / w_sum for w in ws], dim=0)
                total_raw = (w_norm * raw_all).sum(dim=0)
            else:
                total_raw = xy.new_zeros((len(xy), 1))
                for win, w in zip(windows, ws):
                    assert win.box is not None
                    r0, r1 = win.box[0], win.box[1]
                    local_r = 2.0 * (rho_win - r0) / max(r1 - r0, 1e-12) - 1.0
                    if self.input_normalization == "unit_box_v1":
                        local_r = (local_r + 1.0) * 0.5
                    tile_feats = torch.cat([local_r, ang_tail], dim=1) if ang_tail.shape[1] > 0 else local_r
                    total_raw = total_raw + (w / w_sum) * self.networks[win.net_idx](tile_feats)
            temp = self.problem.T_ref + self.problem.T_scale * self.offsets[region.id] + amplitude * total_raw
            return temp, None

        spec = self._rect_spec_tensors(region.id, xy)
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        xl_a = spec["xl_a"]
        xl_inv = spec["xl_inv"]
        xr_a = spec["xr_a"]
        xr_inv = spec["xr_inv"]
        yl_a = spec["yl_a"]
        yl_inv = spec["yl_inv"]
        yr_a = spec["yr_a"]
        yr_inv = spec["yr_inv"]

        wx_l = torch.where(xl_inv > 0.0, self._smootherstep((x - xl_a) * xl_inv), 1.0)
        wx_r = 1.0 - self._smootherstep((x - xr_a) * xr_inv)
        wy_l = torch.where(yl_inv > 0.0, self._smootherstep((y - yl_a) * yl_inv), 1.0)
        wy_r = 1.0 - self._smootherstep((y - yr_a) * yr_inv)
        w_all = (wx_l * wx_r) * (wy_l * wy_r)
        is_add = spec["is_additive"]
        w_coarse = w_all * (1.0 - is_add)
        w_norm = (w_coarse / w_coarse.sum(dim=1, keepdim=True).clamp_min(1e-12)) + w_all * is_add

        tx_all = (x - spec["x0"]) * spec["inv_dx"] - 1.0
        ty_all = (y - spec["y0"]) * spec["inv_dy"] - 1.0
        if self.input_normalization == "unit_box_v1":
            tx_all = (tx_all + 1.0) * 0.5
            ty_all = (ty_all + 1.0) * 0.5

        extra_tail = base_features[:, 2:]
        has_tail = extra_tail.shape[1] > 0
        tile_nets = [self.networks[win.net_idx] for win in windows]
        if len(windows) >= 2 and can_batch_mlps(tile_nets):
            tx_b = tx_all.transpose(0, 1).unsqueeze(2)
            ty_b = ty_all.transpose(0, 1).unsqueeze(2)
            if has_tail:
                tail_b = extra_tail.unsqueeze(0).expand(len(windows), -1, -1)
                x_b = torch.cat([tx_b, ty_b, tail_b], dim=2)
            else:
                x_b = torch.cat([tx_b, ty_b], dim=2)
            raw_all = batched_mlp_forward(tile_nets, x_b, self.activation)  # type: ignore[arg-type]
            total_raw = (w_norm.transpose(0, 1).unsqueeze(2) * raw_all).sum(dim=0)
        else:
            total_raw = xy.new_zeros((len(xy), 1))
            for idx, win in enumerate(windows):
                local = torch.cat([tx_all[:, idx:idx + 1], ty_all[:, idx:idx + 1]], dim=1)
                tile_feats = torch.cat([local, extra_tail], dim=1) if has_tail else local
                total_raw = total_raw + w_norm[:, idx:idx + 1] * self.networks[win.net_idx](tile_feats)

        temp = self.problem.T_ref + self.problem.T_scale * self.offsets[region.id] + amplitude * total_raw
        return temp, None

    def subnetwork_map(self) -> dict[str, nn.Module]:
        return {key: net for key, net in zip(self._subnet_keys, self.networks)}
