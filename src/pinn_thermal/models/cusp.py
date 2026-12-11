"""Modelos PINN enriquecidos con características de cúspide (``CUSP`` y ``CUSPR``).

Basados en el método CUSP-PINN (Tseng, Lin, Hu & Lai, 2023, *J. Comput. Phys.* 491,
112359, DOI: 10.1016/j.jcp.2023.112359), donde las discontinuidades de pendiente térmica
provocadas por saltos de conductividad :math:`k` se representan agregando el valor absoluto
:math:`|\\phi_\\Gamma(\\mathbf{x})|` de funciones de distancia con signo hacia cada interfaz.

En ``CUSPR`` (``CuspRegionScaledPINN``), la formulación se extiende mediante:
- Una única salida escalar continua (``[T] == 0`` exacto en todas las interfaces) y
  características continuas independientes de la etiqueta de región (coordenadas locales
  log-polares en anillos de razón alta sin cúspides espurias de borde, Boyd, 2001;
  características log-radiales hacia fuentes, Wang et al., 2021).
- Base particular analítica multicapa de Carslaw & Jaeger (1959) y Neher & McGrath (1957)
  con continuidad exacta de temperatura y flujo radial :math:`[k \\partial_r \\Phi_c] = 0`
  en cables concéntricos embebidos, combinada con interpolación transfinita de Coons
  (Gordon & Hall, 1973, *Numer. Math.* 21, 109-129, DOI: 10.1007/BF01436298) para anulación
  en fronteras Dirichlet externas y desacople suave entre múltiples cables.
- Envolvente multiescala continua :math:`C^2` :math:`A_{\\text{cont}}(\\mathbf{x})` basada
  en polinomio *smootherstep* (Perlin, 2002, *ACM Trans. Graph.* 21(3), 681-682,
  DOI: 10.1145/566654.566636), que escala la amplitud residual hacia :math:`\\Delta T_{\\text{local}}`
  dentro de los conductores de alta conductividad sin romper ``[T] == 0``.
- Evaluación vectorizada por lotes ``field_batched`` compatible con PyTorch (Paszke et al., 2019).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from pinn_thermal.core.base_model import BasePINNModel, ModelMetadata, ModelRegistry, build_mlp
from pinn_thermal.core.fields import evaluate_field_numpy
from pinn_thermal.core.problem import RegionSpec, ThermalProblem2D


def _domain_length_scale(problem: ThermalProblem2D) -> float:
    x0, x1, y0, y1 = problem.bounds
    return max(math.hypot(x1 - x0, y1 - y0), 1e-12)


def _is_homogeneous_neumann(problem: ThermalProblem2D, side: str) -> bool:
    cond = problem.doc["boundaries"].get(side)
    if cond is None or cond["type"] != "neumann":
        return False
    xy = problem._domain_sides(17)[side]["xy"]
    vals = evaluate_field_numpy(cond.get("q_n_W_m2", 0.0), xy[:, 0], xy[:, 1])
    return bool(np.max(np.abs(vals)) <= 1e-9)


def _smootherstep(t: torch.Tensor) -> torch.Tensor:
    """Polinomio C^2 de Perlin (2002) ``6t^5 - 15t^4 + 10t^3`` saturado en ``[0, 1]``."""
    tc = t.clamp(0.0, 1.0)
    return tc * tc * tc * (10.0 + tc * (-15.0 + 6.0 * tc))


@ModelRegistry.register(
    "CUSP",
    ModelMetadata(
        name="CUSP",
        family="interface_enriched",
        partition="global",
        formulation="strong",
        authors="Tseng, Lin, Hu & Lai (CUSP-PINN)",
        year=2023,
        doi="10.1016/j.jcp.2023.112359",
        summary=(
            "Red neuronal global continua enriquecida con funciones cúspide |phi_Gamma(x)| "
            "para capturar quiebres en el gradiente térmico a través de interfaces sin partir la red."
        ),
        modifications=(
            "Genera automáticamente distancias con signo hacia círculos concéntricos, polígonos, "
            "subcajas y planos de estratificación declarados en el JSON del problema "
            "(Tseng, Lin, Hu & Lai, 2023, J. Comput. Phys. 491, 112359)."
        ),
        supports_exact_constraints=False,
        supports_mixed_flux=False,
        tags=("interface-enriched", "global", "continuous-temperature"),
    ),
)
class CuspPINN(BasePINNModel):
    """``CUSP`` clásica: salida escalar continua en todo el dominio enriquecida con ``|phi|``."""

    model_kind = "cusp_global"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str = "CUSP",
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
        n_cusps = len(problem._level_set_specs())
        # Coordenadas globales normalizadas + |level_sets| (fiel a Tseng et al., 2023)
        in_features = 2 + n_cusps
        self._length_scale = _domain_length_scale(problem)
        self._amp = max(
            [problem.T_scale, *(problem.amplitude(r, "region") for r in problem.regions)]
        )
        self.networks = nn.ModuleList([build_mlp(in_features, self.width, self.depth, 1, self.activation)])
        self.offsets = nn.ParameterList([nn.Parameter(torch.zeros((), dtype=torch.float32))])

    def _features(self, xy: torch.Tensor) -> torch.Tensor:
        norm = self.problem.normalized_xy(xy, mode=self.input_normalization)
        if self.input_normalization == "unit_box_v1":
            norm = (norm + 1.0) * 0.5
        cusp = self.problem.level_sets(xy).abs() / self._length_scale
        return torch.cat([norm, cusp], dim=1)

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        raw = self.networks[0](self._features(xy))[:, 0:1]
        temp = self.problem.T_ref + self.problem.T_scale * self.offsets[0] + self._amp * raw
        return temp, None

    def subnetwork_map(self) -> dict[str, nn.Module]:
        return {"global": self.networks[0]}


@ModelRegistry.register(
    "CUSPR",
    ModelMetadata(
        name="CUSPR",
        family="interface_enriched",
        partition="global",
        formulation="strong",
        authors="Tseng, Lin, Hu & Lai (CUSP-PINN) + Carslaw & Jaeger / Neher & McGrath / Gordon & Hall",
        year=2025,
        doi="10.1016/j.jcp.2023.112359",
        summary=(
            "Variante continua multiescala de CUSP: mantiene continuidad exacta C^0 ([T]=0) "
            "con una sola salida escalar, envolvente multiescala continua, características "
            "independientes de región y base analítica multicapa con anulación de Coons en bordes."
        ),
        modifications=(
            "Reemplaza la red multicabezal discontinua por una salida escalar continua única "
            "([T]=0 exacto); omite cúspides de borde en dominios de región única (annulus) usando "
            "coordenadas log-polares (Boyd, 2001); incorpora base particular radial multicapa "
            "(Carslaw & Jaeger, 1959; Neher & McGrath, 1957) con interpolación transfinita de "
            "Coons (Gordon & Hall, 1973) y desacople multicable suave; aplica envolvente "
            "multiescala C^2 smootherstep (Perlin, 2002; Wang et al., 2021) hacia local_T dentro "
            "de cables de alta conductividad; y evaluación vectorizada field_batched (Paszke et al., 2019)."
        ),
        supports_exact_constraints=False,
        supports_mixed_flux=False,
        tags=("interface-enriched", "global", "continuous-temperature", "multiscale-basis", "thesis-retained"),
    ),
)
class CuspRegionScaledPINN(BasePINNModel):
    """``CUSPR``: red global continua enriquecida con ``|phi|``, envolvente multiescala y base particular."""

    model_kind = "cusp_region_scaled"

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str = "CUSPR",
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
        has_internal = len(problem.regions) > 1 or bool(problem.doc.get("interfaces"))
        self._use_cusps = has_internal
        n_cusps = len(problem._level_set_specs()) if self._use_cusps else 0
        self._length_scale = _domain_length_scale(problem)
        self._is_single_annulus = problem.domain_shape == "annulus" and len(problem.regions) == 1
        if self._is_single_annulus:
            in_features = 3 + n_cusps
        else:
            in_features = 2 + len(problem.source_disks) + n_cusps

        self.networks = nn.ModuleList([build_mlp(in_features, self.width, self.depth, 1, self.activation)])
        self.offsets = nn.ParameterList([nn.Parameter(torch.zeros((), dtype=torch.float32))])
        self._amp = float(problem.T_scale)
        bounds = problem.doc["boundaries"]
        self._dirichlet_sides: tuple[str, ...] = tuple(
            s for s, c in bounds.items() if c["type"] == "dirichlet"
        )
        self._has_dirichlet = bool(self._dirichlet_sides)
        self._is_rect_domain = problem.domain_shape == "rectangle"
        x0_b, x1_b, y0_b, y1_b = problem.bounds
        self._homog_neumann_sides: frozenset[str] = (
            frozenset(s for s in ("left", "right", "bottom", "top") if _is_homogeneous_neumann(problem, s))
            if self._is_rect_domain
            else frozenset()
        )
        self._mirror_x_walls: tuple[float, ...] = tuple(
            float(wall)
            for side, wall in (("left", x0_b), ("right", x1_b))
            if side in self._homog_neumann_sides
        )
        self._amb_y0 = float(y0_b)
        self._amb_slope_y = 0.0
        if (
            self._is_rect_domain
            and tuple(sorted(self._dirichlet_sides)) == ("bottom",)
            and bounds["top"]["type"] == "robin"
            and {"left", "right"}.issubset(self._homog_neumann_sides)
        ):
            bot_vals = problem._reference_on_side("bottom")
            top_vals = problem._reference_on_side("top")
            h_top = float(bounds["top"].get("h_W_m2K", 0.0))
            if (
                bot_vals is not None
                and top_vals is not None
                and np.ptp(bot_vals) <= 1e-9
                and np.ptp(top_vals) <= 1e-9
                and h_top > 0.0
            ):
                t_bot = float(bot_vals[0])
                t_inf = float(top_vals[0])
                if abs(t_inf - t_bot) > 0.5:
                    soil_regs = [r for r in problem.regions if r.kind == "soil"]
                    bg_reg = soil_regs[0] if soil_regs else problem.regions[0]
                    mid_x = 0.5 * (float(x0_b) + float(x1_b))
                    k_top = max(
                        float(bg_reg.conductivity_spec.evaluate_numpy(np.array([mid_x]), np.array([float(y1_b) - 1e-6]))[0]),
                        1e-12,
                    )
                    ly = max(float(y1_b) - float(y0_b), 1e-12)
                    self._amb_slope_y = (t_inf - t_bot) / (ly + k_top / h_top)
        self._a_min_frac = 0.01
        self._geom_cache: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}

        # Precomputar base analítica continua multicapa de Carslaw & Jaeger (1959) por cada CableGroup
        x0, x1, y0, y1 = problem.bounds
        self._cable_specs: list[
            tuple[tuple[float, float], float, float, float, list[tuple[str, float, float, float]], float]
        ] = []
        centers: list[tuple[float, float]] = []
        r_outs: list[float] = []
        r_blends: list[float] = []
        r_env_blends: list[float] = []
        r_effs: list[float] = []
        soil_coefs: list[float] = []
        for cable in problem.cable_layout:
            c_power = float(problem._cable_power_abs.get(cable.index, 0.0))
            if c_power <= 0.0 or not cable.layers:
                continue
            cx, cy = float(cable.center[0]), float(cable.center[1])
            r_out = max(float(cable.radius), 1e-12)
            edge_dist = min(cx - x0, x1 - cx, cy - y0, y1 - cy)
            r_env_blend = max(0.9 * edge_dist, 2.0 * r_out)
            other_surf = [
                math.hypot(cx - oc.center[0], cy - oc.center[1]) - float(oc.radius)
                for oc in problem.cable_layout
                if oc.index != cable.index
            ]
            min_other = min(other_surf) if other_surf else float("inf")
            r_blend = max(min(0.9 * edge_dist, 0.9 * min_other), 1.05 * r_out)
            max_corner = max(math.hypot(px - cx, py - cy) for px in (x0, x1) for py in (y0, y1))
            r_eff = max(max_corner, 1.01 * r_out)

            # Identificar conductividad local del suelo/matriz circundante justo fuera de r_out
            probe_y = cy + 1.05 * r_out
            if probe_y > y1 - 1e-9:
                probe_y = max(y0 + 1e-9, cy - 1.05 * r_out)
            probe = np.array([[min(max(cx, x0 + 1e-9), x1 - 1e-9), probe_y]], dtype=float)
            owner_id = int(problem.owner_index(probe)[0])
            if owner_id < 0 or owner_id >= len(problem.regions) or problem.regions[owner_id].kind != "soil":
                soil_fallback = next(
                    (
                        (px, py, int(oid))
                        for px, py in (
                            (cx, cy - 1.05 * r_out),
                            (cx + 1.05 * r_out, cy),
                            (cx - 1.05 * r_out, cy),
                        )
                        if x0 < px < x1 and y0 < py < y1
                        for oid in (int(problem.owner_index(np.array([[px, py]], dtype=float))[0]),)
                        if 0 <= oid < len(problem.regions) and problem.regions[oid].kind == "soil"
                    ),
                    None,
                )
                if soil_fallback is not None:
                    probe = np.array([[soil_fallback[0], soil_fallback[1]]], dtype=float)
                    owner_id = soil_fallback[2]
                elif owner_id < 0 or owner_id >= len(problem.regions):
                    owner_id = 0
            soil_reg = problem.regions[owner_id]
            k_soil = max(float(soil_reg.conductivity_spec.evaluate_numpy(probe[:, 0], probe[:, 1])[0]), 1e-12)
            soil_coef = c_power / (2.0 * math.pi * k_soil)

            layer_terms: list[tuple[str, float, float, float]] = []
            p_enclosed = 0.0
            min_local_t = self._amp
            for layer in cable.layers:
                p_enclosed += abs(float(problem.region_power[layer.region_id]))
                min_local_t = min(
                    min_local_t,
                    float(problem.amplitude(problem.regions[layer.region_id], "region")),
                )
                k_layer = max(float(problem.k_ref[layer.region_id]), 1e-12)
                r_in = float(layer.inner_radius)
                r_l = max(float(layer.outer_radius), 1e-12)
                if r_in <= 0.0:
                    coef = p_enclosed / (4.0 * math.pi * k_layer)
                    layer_terms.append(("disk", 0.0, r_l * r_l, coef))
                else:
                    coef = p_enclosed / (2.0 * math.pi * k_layer)
                    layer_terms.append(("annulus", r_in * r_in, r_l * r_l, coef))

            centers.append((cx, cy))
            r_outs.append(r_out)
            r_blends.append(r_blend)
            r_env_blends.append(r_env_blend)
            r_effs.append(r_eff)
            soil_coefs.append(soil_coef)
            self._cable_specs.append(
                ((cx, cy), r_out * r_out, math.log(r_eff), soil_coef, layer_terms, min_local_t)
            )

        self._centers = centers
        self._r_outs = r_outs
        self._r_blends = r_blends
        self._r_env_blends = r_env_blends
        self._same_env_blend: bool = all(abs(a - b) <= 1e-12 for a, b in zip(r_blends, r_env_blends))
        self._r_effs = r_effs
        self._soil_coefs = soil_coefs

        if self._cable_specs:
            self.cable_weights = nn.Parameter(
                torch.ones(len(self._cable_specs), dtype=torch.float32),
                requires_grad=False,
            )
            # Permite ajustar el nivel térmico interior por cable frente a estratificación o forma de frontera
            self.cable_deltas = nn.Parameter(
                torch.zeros(len(self._cable_specs), dtype=torch.float32),
                requires_grad=True,
            )
        else:
            self.cable_weights = None
            self.cable_deltas = None

    def _get_geom_cache(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (device, dtype)
        cached = self._geom_cache.get(key)
        if cached is not None:
            return cached
        x0, x1, y0, y1 = self.problem.bounds
        centers = torch.tensor(self._centers, device=device, dtype=dtype).unsqueeze(0)
        cx = centers[..., 0]
        cy = centers[..., 1]
        r_outs = torch.tensor(self._r_outs, device=device, dtype=dtype).unsqueeze(0)
        r_blends = torch.tensor(self._r_blends, device=device, dtype=dtype).unsqueeze(0)
        r_env_blends = torch.tensor(self._r_env_blends, device=device, dtype=dtype).unsqueeze(0)
        r_effs = torch.tensor(self._r_effs, device=device, dtype=dtype).unsqueeze(0)
        log_r_effs = torch.log(r_effs)
        soil_coefs = torch.tensor(self._soil_coefs, device=device, dtype=dtype).unsqueeze(0)
        a_mins = torch.tensor(
            [max(min(spec[5] / self._amp, self._a_min_frac), 1e-4) for spec in self._cable_specs],
            device=device,
            dtype=dtype,
        ).unsqueeze(0)
        corners = torch.tensor([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], device=device, dtype=dtype)
        x0_2 = (x0 - cx) ** 2
        x1_2 = (x1 - cx) ** 2
        y0_2 = (y0 - cy) ** 2
        y1_2 = (y1 - cy) ** 2
        cached: dict[str, torch.Tensor] = {
            "centers": centers,
            "cx": cx,
            "cy": cy,
            "r_outs": r_outs,
            "r_outs2": r_outs * r_outs,
            "inv_log_blend": 1.0 / torch.log(r_blends / r_outs).clamp_min(1e-6),
            "inv_log_env_blend": 1.0 / torch.log(r_env_blends / r_outs).clamp_min(1e-6),
            "log_r_effs": log_r_effs,
            "soil_coefs": soil_coefs,
            "a_mins": a_mins,
            "x0_2": x0_2,
            "x1_2": x1_2,
            "y0_2": y0_2,
            "y1_2": y1_2,
        }
        cached["fc"] = self._log_soil_potential(corners[:, 0:1], corners[:, 1:2], cached)
        c_pts = centers[0]
        coons_cc = (
            self._coons_interp(c_pts[:, 0:1], c_pts[:, 1:2], cached)
            if (self._is_rect_domain and self._has_dirichlet)
            else torch.zeros((len(self._cable_specs), len(self._cable_specs)), device=device, dtype=dtype)
        )
        f_cc = self._log_soil_potential(c_pts[:, 0:1], c_pts[:, 1:2], cached) - coons_cc
        cached["f_cc"] = f_cc
        cached["coons_cc"] = coons_cc
        cached["f_img_diag"] = (
            torch.diagonal(self._log_soil_image(c_pts[:, 0:1], c_pts[:, 1:2], cached)).unsqueeze(0)
            if self._mirror_x_walls
            else torch.zeros((1, len(self._cable_specs)), device=device, dtype=dtype)
        )
        disks = [[t for t in spec[4] if t[0] == "disk"] for spec in self._cable_specs]
        anns = [[t for t in spec[4] if t[0] != "disk"] for spec in self._cable_specs]
        n_cab = len(self._cable_specs)
        max_d = max((len(d) for d in disks), default=0)
        max_a = max((len(a) for a in anns), default=0)
        if max_d > 0:
            disk_r_l2 = torch.ones((1, n_cab, max_d), device=device, dtype=dtype)
            disk_coef = torch.zeros((1, n_cab, max_d), device=device, dtype=dtype)
            for c_idx, d_list in enumerate(disks):
                for l_idx, (_, _, r_l2, coef) in enumerate(d_list):
                    disk_r_l2[0, c_idx, l_idx] = r_l2
                    disk_coef[0, c_idx, l_idx] = coef
            cached["disk_r_l2"] = disk_r_l2
            cached["disk_coef"] = disk_coef
        if max_a > 0:
            ann_r_in2 = torch.ones((1, n_cab, max_a), device=device, dtype=dtype)
            ann_r_l2 = torch.ones((1, n_cab, max_a), device=device, dtype=dtype)
            ann_log_r_l2 = torch.zeros((1, n_cab, max_a), device=device, dtype=dtype)
            ann_coef = torch.zeros((1, n_cab, max_a), device=device, dtype=dtype)
            for c_idx, a_list in enumerate(anns):
                for l_idx, (_, r_in2, r_l2, coef) in enumerate(a_list):
                    ann_r_in2[0, c_idx, l_idx] = r_in2
                    ann_r_l2[0, c_idx, l_idx] = r_l2
                    ann_log_r_l2[0, c_idx, l_idx] = math.log(r_l2)
                    ann_coef[0, c_idx, l_idx] = coef
            cached["ann_r_in2"] = ann_r_in2
            cached["ann_r_l2"] = ann_r_l2
            cached["ann_log_r_l2"] = ann_log_r_l2
            cached["ann_coef"] = ann_coef
        self._geom_cache[key] = cached
        return cached

    def _log_soil_real(
        self, px: torch.Tensor, py: torch.Tensor, cache: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Potencial log-radial directo de cada cable en el suelo."""
        dx = px - cache["cx"]
        dy = py - cache["cy"]
        return cache["log_r_effs"] - 0.5 * torch.log((dx * dx + dy * dy).clamp_min(cache["r_outs2"]))

    def _log_soil_image(
        self, px: torch.Tensor, py: torch.Tensor, cache: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Suma de imágenes especulares respecto a paredes laterales adiabáticas."""
        if not self._mirror_x_walls:
            return px.new_zeros((len(px), cache["cx"].shape[1]))
        dy = py - cache["cy"]
        dy2 = dy * dy
        f_img = px.new_zeros((len(px), cache["cx"].shape[1]))
        for x_wall in self._mirror_x_walls:
            img_dx = px - (2.0 * x_wall - cache["cx"])
            f_img = f_img + (
                cache["log_r_effs"]
                - 0.5 * torch.log((img_dx * img_dx + dy2).clamp_min(cache["r_outs2"]))
            )
        return f_img

    def _log_soil_potential(
        self, px: torch.Tensor, py: torch.Tensor, cache: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Potencial log-radial del suelo incluyendo imágenes especulares en paredes adiabáticas."""
        f = self._log_soil_real(px, py, cache)
        if self._mirror_x_walls:
            f = f + self._log_soil_image(px, py, cache)
        return f

    def _coons_interp(
        self, px: torch.Tensor, py: torch.Tensor, cache: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Interpolación transfinita selectiva de Coons (Gordon & Hall, 1973) solo sobre lados Dirichlet."""
        x0, x1, y0, y1 = self.problem.bounds
        dx_dom = max(x1 - x0, 1e-12)
        dy_dom = max(y1 - y0, 1e-12)
        u = (px - x0) / dx_dom
        v = (py - y0) / dy_dom
        dir_set = set(self._dirichlet_sides)
        zeros = px.new_zeros((len(px), 1))
        w_l = (
            ((1.0 - u) ** 2 if "right" in self._homog_neumann_sides else (1.0 - u))
            if "left" in dir_set
            else zeros
        )
        w_r = (
            (u * u if "left" in self._homog_neumann_sides else u)
            if "right" in dir_set
            else zeros
        )
        w_b = (
            ((1.0 - v) ** 2 if "top" in self._homog_neumann_sides else (1.0 - v))
            if "bottom" in dir_set
            else zeros
        )
        w_t = (
            (v * v if "bottom" in self._homog_neumann_sides else v)
            if "top" in dir_set
            else zeros
        )
        fc = cache["fc"]
        f_l = self._log_soil_potential(px.new_full((1, 1), x0), py, cache) if "left" in dir_set else zeros
        f_r = self._log_soil_potential(px.new_full((1, 1), x1), py, cache) if "right" in dir_set else zeros
        f_b = self._log_soil_potential(px, py.new_full((1, 1), y0), cache) if "bottom" in dir_set else zeros
        f_t = self._log_soil_potential(px, py.new_full((1, 1), y1), cache) if "top" in dir_set else zeros
        bilin = (
            w_l * w_b * fc[0:1]
            + w_r * w_b * fc[1:2]
            + w_l * w_t * fc[2:3]
            + w_r * w_t * fc[3:4]
        )
        return w_l * f_l + w_r * f_r + w_b * f_b + w_t * f_t - bilin

    def _coons_boundary(self, xy: torch.Tensor, cache: dict[str, torch.Tensor]) -> torch.Tensor:
        """Interpolación transfinita selectiva de Coons en bordes Dirichlet."""
        return self._coons_interp(xy[:, 0:1], xy[:, 1:2], cache)

    def _features(self, xy: torch.Tensor) -> torch.Tensor:
        if self._is_single_annulus:
            local = self.problem._local_tensor_coordinates(
                self.problem.regions[0], xy, mode=self.input_normalization
            )
            coords = (local + 1.0) * 0.5 if self.input_normalization == "unit_box_v1" else local
        else:
            norm = self.problem.normalized_xy(xy, mode=self.input_normalization)
            src_feats = self.problem._source_distance_features(xy, self.problem.bounds)
            if self.input_normalization == "unit_box_v1":
                norm = (norm + 1.0) * 0.5
                src_feats = [(f + 1.0) * 0.5 for f in src_feats]
            coords = torch.cat([norm, *src_feats], dim=1)
        if not self._use_cusps:
            return coords
        cusp = self.problem.level_sets(xy).abs() / self._length_scale
        return torch.cat([coords, cusp], dim=1)

    def _cable_psi(self, xy: torch.Tensor) -> torch.Tensor | None:
        if not self._cable_specs or self.cable_weights is None:
            return None
        c = self._get_geom_cache(xy.device, xy.dtype)
        diff = xy[:, None, :2] - c["centers"]
        r = torch.sqrt((diff * diff).sum(dim=2).clamp_min(1e-24))
        s_env = _smootherstep(torch.log((r / c["r_outs"]).clamp_min(1.0)) * c["inv_log_blend"])
        return s_env.prod(dim=1, keepdim=True)

    def _particular_and_envelope_and_psi(
        self, xy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        n_pts = len(xy)
        if not self._cable_specs or self.cable_weights is None:
            return xy.new_zeros((n_pts, 1)), xy.new_full((n_pts, 1), self._amp), None

        c = self._get_geom_cache(xy.device, xy.dtype)
        diff = xy[:, None, :2] - c["centers"]
        r2 = (diff * diff).sum(dim=2)
        r = torch.sqrt(r2.clamp_min(1e-24))
        log_r_ratio = torch.log((r / c["r_outs"]).clamp_min(1.0))
        s_env = _smootherstep(log_r_ratio * c["inv_log_blend"])
        s_amp = s_env if self._same_env_blend else _smootherstep(log_r_ratio * c["inv_log_env_blend"])
        env = self._amp * (c["a_mins"] + (1.0 - c["a_mins"]) * s_amp).prod(dim=1, keepdim=True)
        psi = s_env.prod(dim=1, keepdim=True)

        px, py = xy[:, 0:1], xy[:, 1:2]
        n_cab = len(self._cable_specs)
        p_d = 1.0 - s_env
        p_total = p_d.sum(dim=1, keepdim=True)
        # Denominador exacto >= 1.0 en todo el dominio (evita 0/0 y picos de Laplaciano en r = r_blend)
        denom_all = psi + p_total
        f_xy = self._log_soil_real(px, py, c)
        if self._mirror_x_walls:
            f_xy = f_xy + s_env * self._log_soil_image(px, py, c) + p_d * c["f_img_diag"]
        if self._is_rect_domain and self._has_dirichlet:
            if n_cab == 1:
                f_sub = f_xy - psi * self._coons_boundary(xy, c)
            else:
                coons_blended = (psi * self._coons_boundary(xy, c) + (p_d @ c["coons_cc"])) / denom_all
                f_sub = f_xy - coons_blended
        else:
            f_sub = f_xy
        if n_cab > 1:
            # Desacople O(C) prefijo/sufijo preservando acoplamiento térmico constante entre cables
            prefix = [xy.new_ones((n_pts, 1))]
            for k in range(n_cab - 1):
                prefix.append(prefix[-1] * s_env[:, k:k + 1])
            suffix = xy.new_ones((n_pts, 1))
            other_cols = [suffix] * n_cab
            for k in range(n_cab - 1, -1, -1):
                other_cols[k] = prefix[k] * suffix
                suffix = suffix * s_env[:, k:k + 1]
            g_other = torch.cat(other_cols, dim=1)
            p_other_raw = p_total - p_d
            denom_other = g_other + p_other_raw
            diag_f = torch.diagonal(c["f_cc"]).unsqueeze(0)
            f_const_num = (p_d @ c["f_cc"]) - p_d * diag_f
            soil_phi = c["soil_coefs"] * ((g_other * f_sub + f_const_num) / denom_other)
        else:
            soil_phi = c["soil_coefs"] * f_sub

        phi_all = soil_phi
        r2_3d = r2.unsqueeze(-1)
        if "disk_coef" in c:
            phi_all = phi_all + (
                c["disk_coef"] * (1.0 - torch.minimum(r2_3d, c["disk_r_l2"]) / c["disk_r_l2"])
            ).sum(dim=2)
        if "ann_coef" in c:
            r2_clamped = torch.clamp(r2_3d, min=c["ann_r_in2"], max=c["ann_r_l2"])
            phi_all = phi_all + (
                0.5 * c["ann_coef"] * (c["ann_log_r_l2"] - torch.log(r2_clamped))
            ).sum(dim=2)
        w = self.cable_weights.to(dtype=xy.dtype, device=xy.device)
        total = (phi_all * w.unsqueeze(0)).sum(dim=1, keepdim=True)
        if self.cable_deltas is not None:
            deltas = self.cable_deltas.to(dtype=xy.dtype, device=xy.device).unsqueeze(0)
            total = total + (p_d * (self._amp * deltas)).sum(dim=1, keepdim=True)
        if self._amb_slope_y != 0.0:
            amb_y = (
                psi * (py - self._amb_y0)
                + (p_d * (c["cy"] - self._amb_y0)).sum(dim=1, keepdim=True)
            ) / denom_all
            total = total + self._amb_slope_y * amb_y
        return total, env, psi

    def _particular_and_envelope(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total, env, _ = self._particular_and_envelope_and_psi(xy)
        return total, env

    def _cable_particular(self, xy: torch.Tensor) -> torch.Tensor:
        return self._particular_and_envelope_and_psi(xy)[0]

    def field_decomposed(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        raw = self.networks[0](self._features(xy))[:, 0:1]
        particular, env, psi = self._particular_and_envelope_and_psi(xy)
        offset = self.offsets[0].to(dtype=xy.dtype, device=xy.device)
        residual = env * (offset + raw)
        return residual, particular, psi

    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual, particular, _ = self.field_decomposed(xy)
        temp = self.problem.T_ref + residual + particular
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
        return self.field(self.problem.regions[0], xy)

    def subnetwork_map(self) -> dict[str, nn.Module]:
        return {"global": self.networks[0]}
