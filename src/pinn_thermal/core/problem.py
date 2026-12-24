"""Definición unificada de un problema térmico 2D (``ThermalProblem2D``) y catálogo de casos.

Consolida en una sola clase orientada a objetos:
- Carga y validación desde archivo JSON o diccionario (``pinn-v4-problem-1`` / ``pinn-v3-problem-1``).
- Huella física determinista SHA-256 compartida entre los motores PINN y FEniCSx.
- Consultas de pertenencia por prioridad, muestreo interior geométrico/focalizado,
  segmentos de frontera externa y pares de anillos de interfaz.
- Coordenadas locales por región y características log-radiales para cables.

Importación **100 % libre de PyTorch**; las conversiones a tensor importan ``torch``
únicamente dentro de los métodos tensores correspondientes.

Referencias académicas (trazabilidad R4):
- Davis, P. J., & Rabinowitz, P. (1984). *Methods of Numerical Integration* (2nd ed.).
  Academic Press / Dover (2007), ISBN 978-0486453392 (cuadratura por punto medio).
- Carslaw, H. S., & Jaeger, J. C. (1959). *Conduction of Heat in Solids* (2nd ed.).
  Oxford University Press, ISBN 978-0198533689 (perfil logarítmico cilíndrico).
- Boyd, J. P. (2001). *Chebyshev and Fourier Spectral Methods* (2nd ed., Ch. 18).
  Dover Publications, ISBN 978-0486411835 (mapeo log-polar en coronas).
- Wang, S., Wang, H., & Perdikaris, P. (2021). On the eigenvector bias of Fourier
  feature networks. *CMAME*, 384, 113938. DOI: 10.1016/j.cma.2021.113938.
- Wang, S., Teng, Y., & Perdikaris, P. (2021). Understanding and mitigating gradient flow
  pathologies in physics-informed neural networks. *SIAM J. Sci. Comput.*, 43(5),
  A3055-A3081. DOI: 10.1137/20M1318043 (``interface_flux_scale`` en capas pasivas).
- Bergman, T. L., Lavine, A. S., Incropera, F. P., & DeWitt, D. P. (2018).
  *Fundamentals of Heat and Mass Transfer* (8th ed.). Wiley, ISBN 978-1119353881.
- Neher, J. H., & McGrath, M. H. (1957). The calculation of the temperature rise and
  load capability of cable systems. *Trans. AIEE Part III*, 76(3), 752-764.
- CIGRÉ Working Group B1.87 (2025). *Finite element analysis for cable rating
  calculations*, Technical Brochure 963, ISBN 978-2-85873-668-3.
- Jagtap, A. D., Kharazmi, E., & Karniadakis, G. E. (2020). Conservative PINNs on
  discrete domains. *CMAME*, 365, 113028. DOI: 10.1016/j.cma.2020.113028.
- Hu, W.-F., Lin, T.-S., & Lai, M.-C. (2022). A discontinuity capturing shallow neural
  network for elliptic interface problems. *J. Comput. Phys.*, 469, 111576.
  DOI: 10.1016/j.jcp.2022.111576 (funciones de nivel con signo para interfaces).
- Tseng, Y.-H., Lin, T.-S., Hu, W.-F., & Lai, M.-C. (2023). A cusp-capturing PINN for
  elliptic interface problems. *J. Comput. Phys.*, 491, 112359.
  DOI: 10.1016/j.jcp.2023.112359.
- Osher, S., & Fedkiw, R. (2003). *Level Set Methods and Dynamic Implicit Surfaces*.
  Springer, ISBN 978-0387954820 (representación implícita de isocontornos cero y
  deduplicación geométrica en ``_build_level_set_specs``: ``102->54`` en ``kim_layered``,
  ``15->5`` en ``xlpe_discrete_layers``).
- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S.
  (2019). PyTorch: An imperative style, high-performance deep learning library.
  *Adv. Neural Inf. Process. Syst.*, 32, 8024-8035 (vectorización por difusión y caché por dispositivo/dtype).
- Goldberg, D. (1991). What every computer scientist should know about floating-point
  arithmetic. *ACM Comput. Surv.*, 23(1), 5-48. DOI: 10.1145/103162.103163.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from pinn_thermal.core.fields import FieldSpec, evaluate_field_numpy, evaluate_field_torch
from pinn_thermal.core.schema import SCHEMA_V4, validate_problem
from pinn_thermal.core.shapes import ANNULUS_LOG_RATIO_THRESHOLD, Shape2D

NORMAL_OFFSET: float = 1e-7
MEMBERSHIP_TOLERANCE: float = 1e-8
INTERFACE_MARGIN_FACTOR: float = 1e-7
LOG_RADIAL_AREA_RATIO_THRESHOLD: float = 200.0
SCALE_GRID: tuple[int, int] = (401, 201)
MAX_SAMPLE_ATTEMPTS: int = 1000
SIDE_NORMALS: dict[str, tuple[float, float]] = {
    "bottom": (0.0, -1.0),
    "top": (0.0, 1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
}


@dataclass(frozen=True)
class RegionSpec:
    """Descriptor inmutable de una subregión material del dominio."""

    id: int
    name: str
    kind: str
    priority: int
    shape: Shape2D
    conductivity_spec: FieldSpec
    source_spec: FieldSpec
    heat_capacity_spec: FieldSpec | None = None
    axis: int = 0
    lower: float = 0.0
    upper: float = 1.0


@dataclass(frozen=True)
class CableLayer:
    """Capa concéntrica (conductor, aislamiento, pantalla o cubierta) de un cable."""

    cable_index: int
    region_id: int
    center: tuple[float, float]
    inner_radius: float
    outer_radius: float


@dataclass(frozen=True)
class CableGroup:
    """Agrupación geométrica de todas las capas concéntricas de un mismo cable."""

    index: int
    center: tuple[float, float]
    radius: float
    layers: tuple[CableLayer, ...]


@dataclass(frozen=True)
class CircularInterface:
    """Interfaz circular entre capas vecinas de un cable o entre cubierta y suelo."""

    name: str
    left: int
    right: int
    center: tuple[float, float]
    radius: float
    cable_index: int


@dataclass(frozen=True)
class InterfaceCloud:
    """Nube de colocación de una interfaz con anillos simétricos en ambos materiales."""

    name: str
    left: int
    right: int
    xy: np.ndarray
    normal: np.ndarray
    weight: float
    axis: int = -1
    xy_right: np.ndarray | None = None


@dataclass(frozen=True)
class BoundaryPiece:
    """Segmento muestreado de una frontera externa perteneciente a una sola región."""

    side: str
    region: int
    xy: np.ndarray
    normal: np.ndarray
    weight: float
    bc: dict[str, Any]
    length: float = 0.0


def canonical_physics_payload(doc: dict[str, Any]) -> dict[str, Any]:
    """Extrae exclusivamente las claves que determinan la física matemática del problema."""
    payload: dict[str, Any] = {
        "schema": SCHEMA_V4,
        "id": doc["id"],
        "domain": doc["domain"],
        "regions": doc["regions"],
        "boundaries": doc["boundaries"],
    }
    if "temperature_scale_K" in doc:
        payload["temperature_scale_K"] = doc["temperature_scale_K"]
    if "interfaces" in doc:
        payload["interfaces"] = doc["interfaces"]
    return payload


def compute_physics_sha256(doc: dict[str, Any]) -> str:
    """Calcula la huella SHA-256 determinista compartida entre PINN y FEniCSx."""
    encoded = json.dumps(canonical_physics_payload(doc), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class ThermalProblem2D:
    """Representación unificada de un problema térmico 2D estacionario/transitorio."""

    reference_label: str = "referencia declarada en el archivo del problema"

    def __init__(self, doc: dict[str, Any]) -> None:
        validated = validate_problem(doc)
        self.doc: dict[str, Any] = validated
        self.id: str = validated["id"]
        self.name: str = validated["id"]
        self.title: str = str(validated.get("title", self.id))
        self.bounds: tuple[float, float, float, float] = tuple(float(v) for v in validated["domain"]["bounds"])  # type: ignore[assignment]
        self.domain_shape: str = validated["domain"]["shape"]
        self.physics_sha256: str = compute_physics_sha256(validated)
        self.family: str = self._infer_family(validated)

        self.regions: tuple[RegionSpec, ...] = tuple(
            self._build_region(idx, entry) for idx, entry in enumerate(validated["regions"])
        )
        self.region_by_name: dict[str, RegionSpec] = {r.name: r for r in self.regions}
        self.cable_layout: tuple[CableGroup, ...] = self._build_cable_layout()
        self.circular_interfaces: tuple[CircularInterface, ...] = self._build_circular_interfaces()
        self.source_disks: tuple[Shape2D, ...] = tuple(
            r.shape
            for r in self.regions
            if r.shape.shape_type == "disk"
            and bool(
                np.any(
                    r.source_spec.evaluate_numpy(
                        np.array([r.shape.center[0]]), np.array([r.shape.center[1]])  # type: ignore[attr-defined]
                    )
                    != 0.0
                )
            )
        )

        self.T_ref: float = self._reference_temperature()
        self.T_level: float = self.T_ref

        # Pre-cálculo de escalas térmicas adimensionales por región
        grid_xy, cell_area = self._scale_grid()
        owner = self.owner_index(grid_xy)
        exact_areas = self._exact_cable_areas()
        local_rng = np.random.default_rng(20261125)
        self.k_ref: dict[int, float] = {}
        self.region_power: dict[int, float] = {}
        self.source_abs: dict[int, float] = {}
        self.areas: dict[int, float] = {}
        absolute = 0.0
        for region in self.regions:
            mine = owner == region.id
            hits = int(np.count_nonzero(mine))
            if region.id in exact_areas:
                self.areas[region.id] = exact_areas[region.id]
                points = grid_xy[mine] if hits >= 64 else self._representative_point(region).reshape(1, 2)
                if hits < 64:
                    local_pts = region.shape.sample_local(4096, local_rng)
                    owned = self.owner(local_pts[:, 0], local_pts[:, 1]) == region.id
                    if np.any(owned):
                        points = local_pts[owned]
            elif hits >= 64:
                self.areas[region.id] = max(float(hits) * cell_area, 1e-12)
                points = grid_xy[mine]
            else:
                local_pts = region.shape.sample_local(4096, local_rng)
                owned = self.owner(local_pts[:, 0], local_pts[:, 1]) == region.id
                frac = float(np.mean(owned)) if len(owned) else 0.0
                self.areas[region.id] = max(region.shape.area() * frac, 1e-12)
                points = local_pts[owned] if np.any(owned) else self._representative_point(region).reshape(1, 2)
            k_values = region.conductivity_spec.evaluate_numpy(points[:, 0], points[:, 1])
            q_values = region.source_spec.evaluate_numpy(points[:, 0], points[:, 1])
            self.k_ref[region.id] = float(np.mean(k_values))
            self.region_power[region.id] = float(np.mean(q_values) * self.areas[region.id])
            self.source_abs[region.id] = float(np.mean(np.abs(q_values)))
            absolute += self.source_abs[region.id] * self.areas[region.id]

        self._region_to_cable: dict[int, int] = {}
        self._cable_power_abs: dict[int, float] = {}
        for cable in self.cable_layout:
            c_power = sum(abs(self.region_power[layer.region_id]) for layer in cable.layers)
            self._cable_power_abs[cable.index] = c_power
            for layer in cable.layers:
                self._region_to_cable[layer.region_id] = cable.index

        self._source_power_abs: float = absolute
        self.power_total: float = sum(self.region_power.values())
        self.T_scale: float = self._temperature_scale()
        characteristic = max(self.k_ref.values()) * self.T_scale
        boundary_power = self._boundary_heat_power() if absolute <= 0.0 else 0.0
        self.power_scale: float = absolute if absolute > 0.0 else (boundary_power if boundary_power > 0.0 else characteristic)

        # Pre-cálculo NumPy (libre de PyTorch) para vectorización de level_sets, fuentes y coordenadas globales
        self._level_set_specs_cache: tuple[tuple[Any, ...], ...] = self._build_level_set_specs()
        c_centers: list[tuple[float, float]] = []
        c_eps_r2: list[float] = []
        c_offset: list[float] = []
        p_axes: list[int] = []
        p_pos: list[float] = []
        p_signs: list[float] = []
        for spec in self._level_set_specs_cache:
            kind = spec[0]
            if kind == "circle":
                cx, cy = spec[1]
                r_val = float(spec[2])
                eps_r = max(0.1 * r_val, 1e-6)
                c_centers.append((float(cx), float(cy)))
                c_eps_r2.append(eps_r * eps_r)
                c_offset.append(math.hypot(r_val, eps_r))
            elif kind == "x_left":
                p_axes.append(0)
                p_pos.append(float(spec[1]))
                p_signs.append(1.0)
            elif kind == "x_right":
                p_axes.append(0)
                p_pos.append(float(spec[1]))
                p_signs.append(-1.0)
            elif kind == "y_bottom":
                p_axes.append(1)
                p_pos.append(float(spec[1]))
                p_signs.append(1.0)
            elif kind == "plane":
                p_axes.append(int(spec[1]))
                p_pos.append(float(spec[2]))
                p_signs.append(1.0)
            else:  # y_top
                p_axes.append(1)
                p_pos.append(float(spec[1]))
                p_signs.append(-1.0)
        self._ls_circle_centers: np.ndarray = np.asarray(c_centers, dtype=np.float64).reshape(-1, 2)
        self._ls_circle_eps_r2: np.ndarray = np.asarray(c_eps_r2, dtype=np.float64)
        self._ls_circle_offset: np.ndarray = np.asarray(c_offset, dtype=np.float64)
        self._ls_plane_axes: np.ndarray = np.asarray(p_axes, dtype=np.int64)
        self._ls_plane_pos: np.ndarray = np.asarray(p_pos, dtype=np.float64)
        self._ls_plane_signs: np.ndarray = np.asarray(p_signs, dtype=np.float64)
        self._level_set_tensor_cache: dict[tuple[Any, Any], dict[str, Any]] = {}

        if self.source_disks:
            self._src_centers: np.ndarray = np.asarray(
                [d.center for d in self.source_disks], dtype=np.float64  # type: ignore[attr-defined]
            ).reshape(-1, 2)
            self._src_rm2: np.ndarray = np.asarray(
                [[max(float(d.radius_m) ** 2, 1e-24) for d in self.source_disks]], dtype=np.float64  # type: ignore[attr-defined]
            )
        else:
            self._src_centers = np.empty((0, 2), dtype=np.float64)
            self._src_rm2 = np.empty((1, 0), dtype=np.float64)
        self._source_dist_tensor_cache: dict[
            tuple[Any, Any, tuple[float, float, float, float]], tuple[Any, Any, Any]
        ] = {}

        n_reg = len(self.regions)
        self._reg_shape_code: np.ndarray = np.zeros(n_reg, dtype=np.int64)
        self._reg_aff_origin: np.ndarray = np.zeros((n_reg, 2), dtype=np.float64)
        self._reg_aff_inv_span: np.ndarray = np.ones((n_reg, 2), dtype=np.float64)
        self._reg_aff_bias: np.ndarray = np.zeros((n_reg, 2), dtype=np.float64)
        self._reg_ann_center: np.ndarray = np.zeros((n_reg, 2), dtype=np.float64)
        self._reg_ann_ri: np.ndarray = np.ones((n_reg, 1), dtype=np.float64)
        self._reg_ann_inv_span: np.ndarray = np.ones((n_reg, 1), dtype=np.float64)
        for region in self.regions:
            rid = region.id
            s = region.shape
            if s.shape_type == "rectangle":
                a0, a1, b0, b1 = s.bounds  # type: ignore[attr-defined]
                self._reg_shape_code[rid] = 0
                self._reg_aff_origin[rid] = (float(a0), float(b0))
                self._reg_aff_inv_span[rid] = (2.0 / float(a1 - a0), 2.0 / float(b1 - b0))
                self._reg_aff_bias[rid] = (-1.0, -1.0)
            elif s.shape_type == "polygon":
                a0, a1, b0, b1 = s._bbox()  # type: ignore[attr-defined]
                self._reg_shape_code[rid] = 0
                self._reg_aff_origin[rid] = (float(a0), float(b0))
                self._reg_aff_inv_span[rid] = (2.0 / max(float(a1 - a0), 1e-12), 2.0 / max(float(b1 - b0), 1e-12))
                self._reg_aff_bias[rid] = (-1.0, -1.0)
            elif s.shape_type == "disk":
                cx, cy = s.center  # type: ignore[attr-defined]
                r_m = float(s.radius_m)  # type: ignore[attr-defined]
                self._reg_shape_code[rid] = 1
                self._reg_aff_origin[rid] = (float(cx), float(cy))
                self._reg_aff_inv_span[rid] = (1.0 / r_m, 1.0 / r_m)
                self._reg_aff_bias[rid] = (0.0, 0.0)
            else:  # annulus
                cx, cy = s.center  # type: ignore[attr-defined]
                ri, ro = float(s.inner_radius_m), float(s.outer_radius_m)  # type: ignore[attr-defined]
                is_log = (ro / ri) > ANNULUS_LOG_RATIO_THRESHOLD
                self._reg_shape_code[rid] = 3 if is_log else 2
                self._reg_ann_center[rid] = (float(cx), float(cy))
                self._reg_ann_ri[rid, 0] = ri
                self._reg_ann_inv_span[rid, 0] = 1.0 / (math.log(ro / ri) if is_log else (ro - ri))
        self._has_affine_reg: bool = bool(np.any(self._reg_shape_code <= 1))
        self._has_ann_lin_reg: bool = bool(np.any(self._reg_shape_code == 2))
        self._has_ann_log_reg: bool = bool(np.any(self._reg_shape_code == 3))
        self._reg_is_soil_rect: np.ndarray = np.asarray(
            [r.shape.shape_type == "rectangle" and r.kind == "soil" for r in self.regions],
            dtype=bool,
        )
        self._trench_conf_cache: dict[tuple[float, float, float, float], dict[str, Any]] = {}
        self._coord_tensor_cache: dict[tuple[Any, Any], dict[str, Any]] = {}

    @classmethod
    def from_json(cls, source: str | Path | dict[str, Any]) -> ThermalProblem2D:
        """Carga y construye ``ThermalProblem2D`` desde un archivo JSON o diccionario."""
        if isinstance(source, ThermalProblem2D):
            return source
        if isinstance(source, dict):
            return cls(source)
        path = Path(source)
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        return cls(doc)

    # ------------------------------------------------------------------
    # Construcción interna de regiones y cables
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_family(doc: dict[str, Any]) -> str:
        declared = doc.get("family")
        if declared:
            return str(declared)
        if doc.get("domain", {}).get("shape") == "annulus":
            return "annulus"
        if doc.get("reference", {}).get("exact") is not None:
            return "mms"
        for region in doc["regions"]:
            if region.get("kind") == "conductor":
                return "cable"
            shape = region["shape"]
            if shape["type"] == "disk":
                source = region.get("source", 0.0)
                pt = np.asarray(shape["center"], dtype=float).reshape(1, 2)
                if np.any(evaluate_field_numpy(source, pt[:, 0], pt[:, 1]) != 0.0):
                    return "cable"
        return "generic"

    def _build_region(self, index: int, entry: dict[str, Any]) -> RegionSpec:
        shape = Shape2D.from_dict(entry["shape"])
        if shape.shape_type == "rectangle":
            lower, upper = float(shape.bounds[0]), float(shape.bounds[1])  # type: ignore[attr-defined]
        else:
            lower, upper = 0.0, 1.0
        declared_kind = entry.get("kind")
        if declared_kind is not None:
            kind = str(declared_kind)
        elif self.family == "cable" and shape.shape_type in ("disk", "annulus"):
            kind = "conductor"
        else:
            kind = "soil"
        return RegionSpec(
            id=index,
            name=entry["id"],
            kind=kind,
            priority=int(entry["priority"]),
            shape=shape,
            conductivity_spec=FieldSpec.from_dict(entry["conductivity"], f"region {entry['id']!r}.conductivity"),
            source_spec=FieldSpec.from_dict(entry.get("source", 0.0), f"region {entry['id']!r}.source"),
            heat_capacity_spec=(
                FieldSpec.from_dict(entry["heat_capacity"], f"region {entry['id']!r}.heat_capacity")
                if "heat_capacity" in entry
                else None
            ),
            axis=0,
            lower=lower,
            upper=upper,
        )

    def _build_cable_layout(self) -> tuple[CableGroup, ...]:
        if self.family != "cable":
            return ()
        grouped: dict[tuple[float, float], list[tuple[float, float, int]]] = {}
        for region in self.regions:
            if region.shape.shape_type == "disk":
                center = region.shape.center  # type: ignore[attr-defined]
                inner, outer = 0.0, float(region.shape.radius_m)  # type: ignore[attr-defined]
            elif region.shape.shape_type == "annulus":
                center = region.shape.center  # type: ignore[attr-defined]
                inner = float(region.shape.inner_radius_m)  # type: ignore[attr-defined]
                outer = float(region.shape.outer_radius_m)  # type: ignore[attr-defined]
            else:
                continue
            key = (float(center[0]), float(center[1]))
            grouped.setdefault(key, []).append((inner, outer, region.id))
        cables: list[CableGroup] = []
        for cable_index, (center, entries) in enumerate(sorted(grouped.items())):
            entries.sort(key=lambda item: (item[0], item[1], item[2]))
            layers = tuple(
                CableLayer(cable_index, region_id, center, inner, outer)
                for inner, outer, region_id in entries
            )
            cables.append(CableGroup(cable_index, center, max(l.outer_radius for l in layers), layers))
        return tuple(cables)

    @property
    def supports_exact_cable_interfaces(self) -> bool:
        """Indica si el problema admite trazas de Fourier circulares exactas (``M1_EXACT``)."""
        if self.family != "cable" or not self.cable_layout or self.domain_shape != "rectangle":
            return False
        shell_regions = {layer.region_id for cable in self.cable_layout for layer in cable.layers}
        non_shell = [r for r in self.regions if r.id not in shell_regions]
        if not non_shell:
            return False
        return all(r.kind == "soil" and r.shape.shape_type == "rectangle" for r in non_shell)

    def _exact_cable_areas(self) -> dict[int, float]:
        if self.family != "cable" or not self.cable_layout or self.domain_shape != "rectangle":
            return {}
        layer_ids = {layer.region_id for cable in self.cable_layout for layer in cable.layers}
        backgrounds = [r.id for r in self.regions if r.id not in layer_ids]
        if len(backgrounds) != 1:
            return {}
        bg_id = backgrounds[0]
        bg_shape = self.regions[bg_id].shape
        if bg_shape.shape_type != "rectangle" or list(bg_shape.bounds) != list(self.bounds):  # type: ignore[attr-defined]
            return {}
        x0, x1, y0, y1 = self.bounds
        for idx, cable in enumerate(self.cable_layout):
            cx, cy = cable.center
            if min(cx - x0, x1 - cx, cy - y0, y1 - cy) < cable.radius:
                return {}
            for other in self.cable_layout[idx + 1:]:
                if math.hypot(cx - other.center[0], cy - other.center[1]) < cable.radius + other.radius:
                    return {}
        areas: dict[int, float] = {}
        for cable in self.cable_layout:
            for layer in cable.layers:
                areas[layer.region_id] = math.pi * (layer.outer_radius ** 2 - layer.inner_radius ** 2)
        domain_area = (x1 - x0) * (y1 - y0)
        areas[bg_id] = domain_area - sum(math.pi * cable.radius ** 2 for cable in self.cable_layout)
        return areas

    def _representative_point(self, region: RegionSpec) -> np.ndarray:
        shape = region.shape
        if shape.shape_type == "rectangle":
            x0, x1, y0, y1 = shape.bounds  # type: ignore[attr-defined]
            return np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=float)
        if shape.shape_type == "disk":
            return np.asarray(shape.center, dtype=float)  # type: ignore[attr-defined]
        if shape.shape_type == "annulus":
            r = math.sqrt(0.5 * (shape.inner_radius_m ** 2 + shape.outer_radius_m ** 2))  # type: ignore[attr-defined]
            return np.asarray(shape.center, dtype=float) + np.array([r, 0.0])  # type: ignore[attr-defined]
        verts = np.asarray(shape.vertices, dtype=float)  # type: ignore[attr-defined]
        return verts.mean(axis=0)

    def _build_circular_interfaces(self) -> tuple[CircularInterface, ...]:
        if not self.cable_layout:
            return ()
        span = max(self.bounds[1] - self.bounds[0], self.bounds[3] - self.bounds[2], 1.0)
        probe_dist = max(NORMAL_OFFSET, 2.0 * MEMBERSHIP_TOLERANCE * span)
        interfaces: list[CircularInterface] = []
        for cable in self.cable_layout:
            for layer_index, layer in enumerate(cable.layers):
                right = (
                    cable.layers[layer_index + 1].region_id
                    if layer_index + 1 < len(cable.layers)
                    else None
                )
                if right is None:
                    probe = np.asarray(cable.center, dtype=float) + np.array([layer.outer_radius + probe_dist, 0.0])
                    right = int(self.owner_index(probe.reshape(1, 2))[0])
                if right < 0 or (self.regions[right].kind == "conductor" and right == layer.region_id):
                    raise ValueError(f"La capa de cable {layer.region_id!r} carece de región vecina exterior.")
                interfaces.append(
                    CircularInterface(
                        name=f"cable_{cable.index}_radius_{layer.outer_radius:g}",
                        left=layer.region_id,
                        right=right,
                        center=cable.center,
                        radius=layer.outer_radius,
                        cable_index=cable.index,
                    )
                )
        return tuple(interfaces)

    # ------------------------------------------------------------------
    # Referencias térmicas y lados del dominio
    # ------------------------------------------------------------------

    def _scale_grid(self) -> tuple[np.ndarray, float]:
        """Grilla de cuadratura por punto medio centrado en celda (orden 2, Davis & Rabinowitz, 1984)."""
        x0, x1, y0, y1 = self.bounds
        nx, ny = SCALE_GRID
        dx = (x1 - x0) / nx
        dy = (y1 - y0) / ny
        xs = x0 + (np.arange(nx, dtype=float) + 0.5) * dx
        ys = y0 + (np.arange(ny, dtype=float) + 0.5) * dy
        gx, gy = np.meshgrid(xs, ys)
        return np.c_[gx.ravel(), gy.ravel()], float(dx * dy)

    def _boundary_heat_power(self) -> float:
        """Potencia térmica absoluta prescrita en bordes Neumann (o respaldo Robin) sin fuentes."""
        neumann_total = 0.0
        robin_total = 0.0
        for seg in self.sample_boundary_regions(64, rows=1):
            cond = seg["condition"]
            if cond["type"] == "neumann":
                xy = seg["xy"]
                qn = evaluate_field_numpy(cond["q_n_W_m2"], xy[:, 0], xy[:, 1])
                neumann_total += float(np.mean(np.abs(qn)) * seg["length"])
            elif cond["type"] == "robin":
                robin_total += float(cond["h_W_m2K"]) * self.T_scale * float(seg["length"])
        return neumann_total if neumann_total > 0.0 else robin_total

    def _domain_sides(self, n: int) -> dict[str, dict[str, Any]]:
        if self.domain_shape == "annulus":
            domain = self.doc["domain"]
            center = np.asarray(domain["center"], dtype=float)
            angle = (np.arange(n) + 0.5) * 2.0 * np.pi / n
            circle = np.c_[np.cos(angle), np.sin(angle)]
            ri, ro = float(domain["inner_radius_m"]), float(domain["outer_radius_m"])
            return {
                "inner": {"xy": center + ri * circle, "normal": -circle, "length": 2.0 * np.pi * ri},
                "outer": {"xy": center + ro * circle, "normal": circle, "length": 2.0 * np.pi * ro},
            }
        x0, x1, y0, y1 = self.bounds
        s = (np.arange(n) + 0.5) / n
        ones = np.ones(n)
        return {
            "bottom": {"xy": np.c_[x0 + (x1 - x0) * s, y0 * ones], "normal": np.tile(SIDE_NORMALS["bottom"], (n, 1)), "length": x1 - x0},
            "top": {"xy": np.c_[x0 + (x1 - x0) * s, y1 * ones], "normal": np.tile(SIDE_NORMALS["top"], (n, 1)), "length": x1 - x0},
            "left": {"xy": np.c_[x0 * ones, y0 + (y1 - y0) * s], "normal": np.tile(SIDE_NORMALS["left"], (n, 1)), "length": y1 - y0},
            "right": {"xy": np.c_[x1 * ones, y0 + (y1 - y0) * s], "normal": np.tile(SIDE_NORMALS["right"], (n, 1)), "length": y1 - y0},
        }

    def _reference_on_side(self, side: str) -> np.ndarray | None:
        cond = self.doc["boundaries"][side]
        spec = cond.get("value") if cond["type"] == "dirichlet" else cond.get("T_inf_C")
        if spec is None:
            return None
        xy = self._domain_sides(33)[side]["xy"]
        return evaluate_field_numpy(spec, xy[:, 0], xy[:, 1])

    def _reference_temperature(self) -> float:
        levels = [v for v in (self._reference_on_side(s) for s in self.doc["boundaries"]) if v is not None]
        if not levels:
            return 20.0
        return float(min(np.min(v) for v in levels))

    def _temperature_scale(self) -> float:
        """Escala térmica de referencia con respaldo conductivo Neher-McGrath / Carslaw-Jaeger."""
        levels = [v for v in (self._reference_on_side(s) for s in self.doc["boundaries"]) if v is not None]
        boundary_span = max(np.max(v) - self.T_ref for v in levels) if levels else 0.0
        source_rise = 0.0
        if getattr(self, "_source_power_abs", 0.0) > 0.0:
            soil_k = [self.k_ref[r.id] for r in self.regions if r.kind == "soil"]
            k_soil = min(soil_k) if soil_k else min(self.k_ref.values())
            x0, x1, y0, y1 = self.bounds
            dom_len = max(min(x1 - x0, y1 - y0), 1e-12)
            cable_drop = 0.0
            if self.cable_layout:
                drops = []
                for cable in self.cable_layout:
                    cp = self._cable_power_abs.get(cable.index, 0.0)
                    drop = 0.0
                    for layer in cable.layers:
                        if self.source_abs[layer.region_id] == 0.0 and layer.inner_radius > 0.0:
                            drop += cp * math.log(layer.outer_radius / layer.inner_radius) / (
                                2.0 * math.pi * max(self.k_ref[layer.region_id], 1e-12)
                            )
                    drops.append(drop)
                cable_drop = max(drops)
            r_cab = max((c.radius for c in self.cable_layout), default=0.1 * dom_len)
            soil_drop = self._source_power_abs * math.log(max(dom_len / max(r_cab, 1e-12), math.e)) / (
                2.0 * math.pi * max(k_soil, 1e-12)
            )
            source_rise = cable_drop + soil_drop
        if not levels and source_rise <= 0.0:
            auto_scale = 50.0
        else:
            auto_scale = float(max(1.0, boundary_span, source_rise))
        if "temperature_scale_K" in self.doc:
            explicit = float(self.doc["temperature_scale_K"])
            if source_rise > 5.0 and explicit < 0.1 * source_rise:
                return auto_scale
            return explicit
        return auto_scale

    # ------------------------------------------------------------------
    # Superficie geométrica y evaluación NumPy (torch-free)
    # ------------------------------------------------------------------

    def owner(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Devuelve el índice de región propietaria de cada punto ``(x, y)`` según ``priority``."""
        xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        index = np.full(xa.shape, -1, dtype=int)
        x0, x1, y0, y1 = self.bounds
        tol = MEMBERSHIP_TOLERANCE * max(x1 - x0, y1 - y0, 1.0)
        for region in sorted(self.regions, key=lambda item: item.priority):
            index[region.shape.contains(xa, ya, tolerance=tol)] = region.id
        return index

    def owner_index(self, xy: np.ndarray) -> np.ndarray:
        """Índice de región propietaria para una matriz ``xy`` de forma ``(N, 2)``."""
        pts = np.asarray(xy, dtype=float)
        return self.owner(pts[:, 0], pts[:, 1])

    def contains_points(self, region: RegionSpec | int, points: np.ndarray) -> np.ndarray:
        rid = region.id if isinstance(region, RegionSpec) else int(region)
        return self.owner_index(points) == rid

    def conductors(self) -> list[int]:
        """Lista de identificadores numéricos de las regiones conductoras."""
        return [r.id for r in self.regions if r.kind == "conductor"]

    def area(self, region: RegionSpec | int) -> float:
        rid = region.id if isinstance(region, RegionSpec) else int(region)
        return self.areas[rid]

    def domain_to_local(self, region: RegionSpec | int, xy: np.ndarray) -> np.ndarray:
        reg = region if isinstance(region, RegionSpec) else self.regions[int(region)]
        return reg.shape.domain_to_local(xy)

    def local_to_domain(self, region: RegionSpec | int, local: np.ndarray) -> np.ndarray:
        reg = region if isinstance(region, RegionSpec) else self.regions[int(region)]
        return reg.shape.local_to_domain(local)

    def field_numpy(self, name: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evalúa ``conductivity``, ``source`` o ``heat_capacity`` en NumPy desde la región propietaria."""
        xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        owners = self.owner(xa, ya)
        out = np.full(xa.shape, np.nan, dtype=float)
        for region in self.regions:
            mine = owners == region.id
            if not np.any(mine):
                continue
            if name == "conductivity":
                spec = region.conductivity_spec
            elif name == "source":
                spec = region.source_spec
            elif name == "heat_capacity":
                if region.heat_capacity_spec is None:
                    raise KeyError(f"La región {region.name!r} no declara heat_capacity.")
                spec = region.heat_capacity_spec
            else:
                raise KeyError(f"Campo físico desconocido: {name!r}.")
            out[mine] = spec.evaluate_numpy(xa[mine], ya[mine])
        return out

    def reference(self, xy: np.ndarray, labels: Any = None) -> np.ndarray | None:
        """Evalúa ``reference.exact`` si el JSON declara solución exacta."""
        spec = self.doc.get("reference", {}).get("exact")
        if spec is None:
            return None
        pts = np.asarray(xy, dtype=float)
        return evaluate_field_numpy(spec, pts[:, 0], pts[:, 1])

    def _clear_membership(self, region: RegionSpec, points: np.ndarray) -> np.ndarray:
        owners = self.owner_index(points)
        span = max(self.bounds[1] - self.bounds[0], self.bounds[3] - self.bounds[2], 1.0)
        margin = region.shape.interior_margin(span, INTERFACE_MARGIN_FACTOR)
        dist = region.shape.boundary_distance(points[:, 0], points[:, 1])
        return (owners == region.id) & (dist > margin)

    def _sample_grad_k_belt(
        self,
        reg: RegionSpec,
        n_pts: int,
        gen: np.random.Generator,
        margin: float,
    ) -> np.ndarray:
        """Muestrea puntos concentrados en bandas de alto gradiente |∇k(x,y)| (ej. zonas secas tanh)."""
        if n_pts <= 0 or not hasattr(reg.conductivity_spec, "expression"):
            return np.empty((0, 2), dtype=float)
        pool_target = max(1024, 16 * n_pts)
        cand_list: list[np.ndarray] = []
        collected = 0
        for _ in range(8):
            cand = reg.shape.sample_local(pool_target, gen, margin)
            owned = cand[self.owner(cand[:, 0], cand[:, 1]) == reg.id]
            if len(owned):
                cand_list.append(owned)
                collected += len(owned)
                if collected >= pool_target:
                    break
        if collected <= n_pts:
            return self.sample_region_interior(reg, n_pts, gen, policy="uniform")
        pool = np.vstack(cand_list)[:pool_target]
        eps = 0.02
        px, py = pool[:, 0], pool[:, 1]
        kx = reg.conductivity_spec.evaluate_numpy(px + eps, py) - reg.conductivity_spec.evaluate_numpy(px - eps, py)
        ky = reg.conductivity_spec.evaluate_numpy(px, py + eps) - reg.conductivity_spec.evaluate_numpy(px, py - eps)
        dk = np.hypot(kx, ky)
        dk_max = float(np.max(dk))
        if dk_max <= 1e-9:
            return pool[:n_pts]
        w = dk + 0.02 * dk_max
        p = w / np.sum(w)
        idx = gen.choice(len(pool), size=n_pts, replace=False, p=p)
        return pool[idx]

    def sample_region_interior(
        self,
        region: RegionSpec | int,
        count: int,
        rng: np.random.Generator | int = 0,
        policy: str = "uniform",
    ) -> np.ndarray:
        """Muestrea puntos interiores pertenecientes exclusivamente a ``region``."""
        reg = region if isinstance(region, RegionSpec) else self.regions[int(region)]
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(int(rng))
        count_int = int(count)
        if count_int == 0:
            return np.empty((0, 2), dtype=float)
        if (
            policy == "mixed"
            and reg.shape.shape_type == "annulus"
            and (float(reg.shape.outer_radius_m) / float(reg.shape.inner_radius_m)) > ANNULUS_LOG_RATIO_THRESHOLD  # type: ignore[attr-defined]
        ):
            n_uni = count_int // 2
            n_log = count_int - n_uni
            pts_uni = self.sample_region_interior(reg, n_uni, gen, policy="uniform")
            pts_log = self.sample_region_interior(reg, n_log, gen, policy="log_radial")
            pts = np.vstack([pts_uni, pts_log])
            return pts[gen.permutation(len(pts))]

        if policy == "mixed" and reg.shape.shape_type == "rectangle" and self.source_disks:
            x0, x1, y0, y1 = self.bounds
            dom_area = max((x1 - x0) * (y1 - y0), 1e-12)
            anchors = (
                [(c.center, float(c.radius)) for c in self.cable_layout]
                if self.cable_layout
                else [(tuple(d.center), float(d.radius_m)) for d in self.source_disks]  # type: ignore[attr-defined]
            )
            max_r = max((r for _, r in anchors), default=0.0)
            area_ratio = dom_area / max(math.pi * max_r * max_r, 1e-12)
            if area_ratio > LOG_RADIAL_AREA_RATIO_THRESHOLD:
                has_var_k = hasattr(reg.conductivity_spec, "expression")
                n_uni = int(round((0.45 if has_var_k else 0.55) * count_int))
                n_gk = int(round(0.20 * count_int)) if has_var_k else 0
                n_log = max(0, count_int - n_uni - n_gk)
                pts_uni = self.sample_region_interior(reg, n_uni, gen, policy="uniform")
                span_dom = max(x1 - x0, y1 - y0, 1.0)
                margin_log = reg.shape.interior_margin(span_dom, INTERFACE_MARGIN_FACTOR)
                pts_gk = self._sample_grad_k_belt(reg, n_gk, gen, margin_log) if n_gk > 0 else np.empty((0, 2), dtype=float)
                if n_log <= 0:
                    parts_out = [arr for arr in (pts_uni, pts_gk) if len(arr)]
                    pts = np.vstack(parts_out)
                    return pts[gen.permutation(len(pts))]
                r_max = max(0.5 * min(x1 - x0, y1 - y0), 4.0 * max_r)
                focused: list[np.ndarray] = []
                remaining_log = n_log
                for _ in range(MAX_SAMPLE_ATTEMPTS):
                    batch = max(128, 3 * remaining_log)
                    idxs = gen.integers(0, len(anchors), batch)
                    r_lo = np.array([max(anchors[i][1] + margin_log, 1e-6) for i in idxs], dtype=float)
                    r_hi = np.maximum(r_max, r_lo * 1.5)
                    radii = r_lo * np.exp(gen.uniform(0.0, np.log(r_hi / r_lo)))
                    angles = gen.uniform(0.0, 2.0 * np.pi, batch)
                    cx = np.array([anchors[i][0][0] for i in idxs], dtype=float)
                    cy = np.array([anchors[i][0][1] for i in idxs], dtype=float)
                    cand = np.c_[cx + radii * np.cos(angles), cy + radii * np.sin(angles)]
                    owned = cand[(self.owner(cand[:, 0], cand[:, 1]) == reg.id) & (self._clear_membership(reg, cand))]
                    if len(owned):
                        take = owned[:remaining_log]
                        focused.append(take)
                        remaining_log -= len(take)
                        if remaining_log == 0:
                            break
                if remaining_log > 0:
                    focused.append(self.sample_region_interior(reg, remaining_log, gen, policy="uniform"))
                parts_out = [arr for arr in (pts_uni, pts_gk, *focused) if len(arr)]
                pts = np.vstack(parts_out)
                return pts[gen.permutation(len(pts))]

        span = max(self.bounds[1] - self.bounds[0], self.bounds[3] - self.bounds[2], 1.0)
        margin = reg.shape.interior_margin(span, INTERFACE_MARGIN_FACTOR)
        accepted: list[np.ndarray] = []
        remaining = count_int
        for _ in range(MAX_SAMPLE_ATTEMPTS):
            batch = max(64, 2 * remaining)
            if reg.shape.shape_type == "annulus":
                cand = reg.shape.sample_local(batch, gen, margin, policy=policy)  # type: ignore[call-arg]
            else:
                cand = reg.shape.sample_local(batch, gen, margin)
            owned = cand[self.owner(cand[:, 0], cand[:, 1]) == reg.id]
            if len(owned):
                take = owned[:remaining]
                accepted.append(take)
                remaining -= len(take)
                if remaining == 0:
                    return np.vstack(accepted)
        raise RuntimeError(
            f"La región {reg.name!r} posee muy poca área efectiva no solapada para muestrear {count} puntos."
        )

    def sample_interior(self, region: RegionSpec | int, n: int, seed: int = 0, policy: str = "uniform") -> np.ndarray:
        if policy == "paired":
            raise NotImplementedError("La política 'paired' heredada no aplica a documentos de regiones.")
        return self.sample_region_interior(region, n, seed, policy=policy)

    def focused_interior_pool(self, region: RegionSpec, n: int, seed: int, policy: str = "mixed") -> np.ndarray:
        """Combina mitad uniforme y mitad concentrada log-radialmente cerca de fuentes circulares o corona."""
        if (
            region.shape.shape_type == "annulus"
            and (float(region.shape.outer_radius_m) / float(region.shape.inner_radius_m)) > ANNULUS_LOG_RATIO_THRESHOLD  # type: ignore[attr-defined]
        ):
            return self.sample_interior(region, n, seed, policy="mixed")
        has_var_k = hasattr(region.conductivity_spec, "expression") and region.shape.shape_type == "rectangle"
        gk_count = (n // 5) if has_var_k else 0
        uniform_count = (n - gk_count) // 2
        uniform = self.sample_interior(region, uniform_count, seed, policy)
        if not self.source_disks or region.shape.shape_type != "rectangle":
            return np.vstack([uniform, self.sample_interior(region, n - uniform_count, seed + 1, policy)])
        rng = np.random.default_rng(seed + 2)
        x0, x1, y0, y1 = self.bounds
        span_dom = max(x1 - x0, y1 - y0, 1.0)
        pts_gk = (
            self._sample_grad_k_belt(region, gk_count, rng, region.shape.interior_margin(span_dom, INTERFACE_MARGIN_FACTOR))
            if gk_count > 0
            else np.empty((0, 2), dtype=float)
        )
        anchors = (
            [(c.center, float(c.radius)) for c in self.cable_layout]
            if self.cable_layout
            else [(tuple(d.center), float(d.radius_m)) for d in self.source_disks]  # type: ignore[attr-defined]
        )
        max_r = max((r for _, r in anchors), default=0.0)
        r_max = max(min(x1 - x0, y1 - y0) * 0.5, 4.0 * max_r)
        focused: list[np.ndarray] = []
        accepted = 0
        target = n - uniform_count - len(pts_gk)
        for _ in range(MAX_SAMPLE_ATTEMPTS):
            count = max(256, target * 2)
            idxs = rng.integers(0, len(anchors), count)
            radii = np.array([anchors[i][1] for i in idxs], dtype=float)
            radii *= np.exp(rng.uniform(1e-6, np.log(r_max / np.maximum(radii, 1e-6))))
            angles = rng.uniform(0.0, 2.0 * np.pi, count)
            centers_x = np.array([anchors[i][0][0] for i in idxs], dtype=float)
            centers_y = np.array([anchors[i][0][1] for i in idxs], dtype=float)
            cand = np.c_[centers_x + radii * np.cos(angles), centers_y + radii * np.sin(angles)]
            mine = cand[self._clear_membership(region, cand)]
            if len(mine):
                focused.append(mine)
                accepted += len(mine)
                if accepted >= target:
                    parts_out = [arr for arr in (uniform, pts_gk, np.vstack(focused)[:target]) if len(arr)]
                    return np.vstack(parts_out)
        parts_out = [arr for arr in (uniform, pts_gk, self.sample_interior(region, target, seed + 3, policy)) if len(arr)]
        return np.vstack(parts_out)

    def _boundary_rows(self, region_id: int, xy: np.ndarray, normal: np.ndarray, rows: int = 1) -> tuple[np.ndarray, np.ndarray]:
        if rows == 1:
            return xy, normal
        offset = self.regions[region_id].shape.boundary_offset()
        inner = xy - offset * normal
        keep = self.owner(inner[:, 0], inner[:, 1]) == region_id
        return np.vstack([xy, inner[keep]]), np.vstack([normal, normal[keep]])

    def sample_boundary_regions(self, n_per_piece: int, rows: int = 1) -> list[dict[str, Any]]:
        """Muestrea cada segmento de frontera externa perteneciente a una sola región."""
        if rows not in (1, 2):
            raise ValueError("rows debe ser 1 o 2.")
        if n_per_piece < 1:
            raise ValueError("n_per_piece debe ser positivo.")
        if self.domain_shape == "annulus":
            domain = self.doc["domain"]
            center = np.asarray(domain["center"], dtype=float)
            result: list[dict[str, Any]] = []
            for side, radius, sign in (
                ("inner", float(domain["inner_radius_m"]), -1.0),
                ("outer", float(domain["outer_radius_m"]), 1.0),
            ):
                angle = 2.0 * np.pi * (np.arange(n_per_piece) + 0.5) / n_per_piece
                dirs = np.c_[np.cos(angle), np.sin(angle)]
                xy = center + radius * dirs
                normals = sign * dirs
                owners = self.owner(xy[:, 0], xy[:, 1])
                for region_id in np.unique(owners[owners >= 0]):
                    sel = owners == region_id
                    r_xy, r_n = self._boundary_rows(int(region_id), xy[sel], normals[sel], rows)
                    result.append(
                        {
                            "side": side,
                            "region": int(region_id),
                            "xy": r_xy,
                            "normal": r_n,
                            "length": 2.0 * np.pi * radius * float(np.count_nonzero(sel)) / n_per_piece,
                            "condition": self.doc["boundaries"][side],
                        }
                    )
            return result

        x0, x1, y0, y1 = self.bounds
        grouped: dict[str, list[dict[str, Any]]] = {}
        side_geom = {
            "bottom": (1, y0, x0, x1),
            "top": (1, y1, x0, x1),
            "left": (0, x0, y0, y1),
            "right": (0, x1, y0, y1),
        }
        span = max(x1 - x0, y1 - y0, 1.0)
        poly_tol = MEMBERSHIP_TOLERANCE * span
        for side, (fixed_axis, fixed, tan0, tan1) in side_geom.items():
            cuts = {float(tan0), float(tan1)}
            for region in self.regions:
                s = region.shape
                if s.shape_type == "rectangle":
                    a0, a1, b0, b1 = s.bounds  # type: ignore[attr-defined]
                    touches = (
                        np.isclose(fixed, a0 if side == "left" else a1)
                        if fixed_axis == 0
                        else np.isclose(fixed, b0 if side == "bottom" else b1)
                    )
                    if touches:
                        cuts.update((max(tan0, b0 if fixed_axis == 0 else a0), min(tan1, b1 if fixed_axis == 0 else a1)))
                elif s.shape_type in ("disk", "annulus"):
                    center = s.center  # type: ignore[attr-defined]
                    offset = fixed - center[fixed_axis]
                    tan_c = center[1 - fixed_axis]
                    radii = [s.radius_m] if s.shape_type == "disk" else [s.inner_radius_m, s.outer_radius_m]  # type: ignore[attr-defined]
                    for r in radii:
                        if abs(offset) <= r:
                            half = math.sqrt(max(r * r - offset * offset, 0.0))
                            cuts.update((max(tan0, tan_c - half), min(tan1, tan_c + half)))
                elif s.shape_type == "polygon":
                    verts = s.vertices  # type: ignore[attr-defined]
                    tan_axis = 1 - fixed_axis
                    n_v = len(verts)
                    for idx in range(n_v):
                        va = verts[idx]
                        vb = verts[(idx + 1) % n_v]
                        fa = float(va[fixed_axis]) - float(fixed)
                        fb = float(vb[fixed_axis]) - float(fixed)
                        ta = float(va[tan_axis])
                        tb = float(vb[tan_axis])
                        if abs(fa) <= poly_tol and abs(fb) <= poly_tol:
                            lo_e, hi_e = min(ta, tb), max(ta, tb)
                            if hi_e >= tan0 - poly_tol and lo_e <= tan1 + poly_tol:
                                cuts.add(float(min(max(lo_e, tan0), tan1)))
                                cuts.add(float(min(max(hi_e, tan0), tan1)))
                        else:
                            if abs(fa) <= poly_tol and (tan0 - poly_tol <= ta <= tan1 + poly_tol):
                                cuts.add(float(min(max(ta, tan0), tan1)))
                            if abs(fb) <= poly_tol and (tan0 - poly_tol <= tb <= tan1 + poly_tol):
                                cuts.add(float(min(max(tb, tan0), tan1)))
                            if (fa < -poly_tol and fb > poly_tol) or (fa > poly_tol and fb < -poly_tol):
                                frac = -fa / (fb - fa)
                                t_cross = ta + frac * (tb - ta)
                                if tan0 - poly_tol <= t_cross <= tan1 + poly_tol:
                                    cuts.add(float(min(max(t_cross, tan0), tan1)))
            ordered = sorted(v for v in cuts if tan0 <= v <= tan1)
            min_seg = max(1e-12 * max(abs(tan1 - tan0), 1.0), np.finfo(float).eps * max(abs(tan0), abs(tan1), 1.0))
            for lo, hi in zip(ordered, ordered[1:]):
                if hi - lo <= min_seg:
                    continue
                mid = 0.5 * (lo + hi)
                probe = np.array([[fixed, mid]]) if fixed_axis == 0 else np.array([[mid, fixed]])
                region_id = int(self.owner(probe[:, 0], probe[:, 1])[0])
                if region_id < 0:
                    continue
                tangent = lo + (np.arange(n_per_piece) + 0.5) * (hi - lo) / n_per_piece
                xy = np.c_[np.full(n_per_piece, fixed), tangent] if fixed_axis == 0 else np.c_[tangent, np.full(n_per_piece, fixed)]
                r_xy, r_n = self._boundary_rows(region_id, xy, np.tile(SIDE_NORMALS[side], (n_per_piece, 1)), rows)
                grouped.setdefault(side, []).append(
                    {
                        "side": side,
                        "region": region_id,
                        "xy": r_xy,
                        "normal": r_n,
                        "length": float(hi - lo),
                        "condition": self.doc["boundaries"][side],
                    }
                )
        return [piece for pieces in grouped.values() for piece in pieces]

    @staticmethod
    def _clamped_ring_offset(
        xy: np.ndarray,
        base_delta: float,
        min_char_size: float,
        span: float,
    ) -> float:
        """Acota el desplazamiento normal de anillos de interfaz evitando salto térmico y subgradiente phi=0 en float32.

        Referencias: Jagtap et al. (2020, cPINN); Tseng et al. (2023, CUSP-PINN);
        Goldberg (1991, ACM Comput. Surv. 23(1)) para cota inferior segura respecto al ULP float32.
        """
        tol = MEMBERSHIP_TOLERANCE * span
        eps32 = float(np.finfo(np.float32).eps)
        coord_mag = max(float(np.abs(xy).max()), 1.0) if len(xy) else 1.0
        raw_delta = min(float(base_delta), 5e-5 * span)
        f32_floor = max(64.0 * eps32 * coord_mag, 20.0 * tol)
        return float(min(0.05 * min_char_size, max(raw_delta, f32_floor)))

    def sample_interfaces(self, n_per_curve: int) -> list[dict[str, Any]]:
        """Genera pares de anillos simétricos a ambos lados de cada interfaz material."""
        span = max(self.bounds[1] - self.bounds[0], self.bounds[3] - self.bounds[2], 1.0)
        tol = MEMBERSHIP_TOLERANCE * span
        probe = max(1e-7, 2.0 * tol)
        result: list[dict[str, Any]] = []
        for region in self.regions:
            for c_idx, (xy, normal, length) in enumerate(region.shape.boundary_curves(n_per_curve)):
                outside = self.owner(*(xy + probe * normal).T)
                for neighbor in np.unique(outside[(outside >= 0) & (outside != region.id)]):
                    neighbor_id = int(neighbor)
                    on_neighbor = self.regions[neighbor_id].shape.boundary_distance(xy[:, 0], xy[:, 1]) <= tol
                    selected = (outside == neighbor_id) & (~on_neighbor | (region.id < neighbor_id))
                    min_cs = min(region.shape.characteristic_size(), self.regions[neighbor_id].shape.characteristic_size())
                    base_delta = min(region.shape.ring_offset(), self.regions[neighbor_id].shape.ring_offset())
                    delta = self._clamped_ring_offset(xy, base_delta, min_cs, span)
                    left_ring = xy - delta * normal
                    right_ring = xy + delta * normal
                    keep = (
                        selected
                        & (self.owner(left_ring[:, 0], left_ring[:, 1]) == region.id)
                        & (self.owner(right_ring[:, 0], right_ring[:, 1]) == neighbor_id)
                    )
                    if not np.any(keep):
                        continue
                    result.append(
                        {
                            "name": f"{region.name}->{self.regions[neighbor_id].name}@{c_idx}",
                            "left": region.id,
                            "right": neighbor_id,
                            "xy": left_ring[keep],
                            "xy_right": right_ring[keep],
                            "normal": normal[keep],
                            "weight": float(length) / n_per_curve,
                        }
                    )
        # Interfaces planas internas declaradas explícitamente sobre una misma región
        for declared in self.doc.get("interfaces", ()):
            left_name, right_name = declared["regions"]
            if left_name != right_name:
                continue
            reg = self.region_by_name[left_name]
            if reg.shape.shape_type != "rectangle":
                raise ValueError(f"La interfaz declarada {declared['id']!r} requiere región rectangular.")
            x0, x1, y0, y1 = reg.shape.bounds  # type: ignore[attr-defined]
            axis = 0 if declared["axis"] == "x" else 1
            lo, hi = (y0, y1) if axis == 0 else (x0, x1)
            lo_ax, hi_ax = (x0, x1) if axis == 0 else (y0, y1)
            tangent = lo + (hi - lo) * (np.arange(n_per_curve) + 0.5) / n_per_curve
            pos = np.full(n_per_curve, float(declared["position"]))
            xy = np.c_[pos, tangent] if axis == 0 else np.c_[tangent, pos]
            normal = np.tile([1.0, 0.0] if axis == 0 else [0.0, 1.0], (n_per_curve, 1))
            min_edge_dist = min(abs(float(declared["position"]) - lo_ax), abs(hi_ax - float(declared["position"])))
            min_cs = min(reg.shape.characteristic_size(), min_edge_dist)
            delta = self._clamped_ring_offset(xy, reg.shape.ring_offset(), min_cs, span)
            l_ring, r_ring = xy - delta * normal, xy + delta * normal
            keep = (
                (self.owner(l_ring[:, 0], l_ring[:, 1]) == reg.id)
                & (self.owner(r_ring[:, 0], r_ring[:, 1]) == reg.id)
            )
            if not np.any(keep):
                raise ValueError(f"La interfaz declarada {declared['id']!r} cae fuera de su región.")
            result.append(
                {
                    "name": f"{declared['id']}@declared",
                    "left": reg.id,
                    "right": reg.id,
                    "xy": l_ring[keep],
                    "xy_right": r_ring[keep],
                    "normal": normal[keep],
                    "weight": float(hi - lo) / n_per_curve,
                }
            )
        return result

    def faces(self, n: int) -> list[InterfaceCloud]:
        """Interfaces adaptadas para el cálculo de pérdidas y auditoría."""
        return [
            InterfaceCloud(
                name=item["name"],
                left=item["left"],
                right=item["right"],
                xy=item["xy"],
                normal=item["normal"],
                weight=item["weight"],
                xy_right=item["xy_right"],
            )
            for item in self.sample_interfaces(n)
        ]

    def pieces(self, n: int) -> list[BoundaryPiece]:
        """Segmentos de frontera externa adaptados con sus condiciones límite."""
        out: list[BoundaryPiece] = []
        for item in self.sample_boundary_regions(n, rows=1):
            count = len(item["xy"])
            if count:
                out.append(
                    BoundaryPiece(
                        side=item["side"],
                        region=item["region"],
                        xy=item["xy"],
                        normal=item["normal"],
                        weight=float(item["length"]) / count,
                        bc=self.boundary_condition(item["condition"]),
                        length=float(item["length"]),
                    )
                )
        return out

    def evaluation(self, per_region: int = 1000, seed: int = 20261024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nube determinista de evaluación con pesos de cuadratura por área."""
        xy_blocks, labels, weights = [], [], []
        for region in self.regions:
            pts = self.sample_interior(region, per_region, seed + region.id)
            xy_blocks.append(pts)
            labels.append(np.full(per_region, region.id, dtype=np.int64))
            weights.append(np.full(per_region, self.areas[region.id] / per_region, dtype=float))
        return np.vstack(xy_blocks), np.concatenate(labels), np.concatenate(weights)

    # ------------------------------------------------------------------
    # Superficie tensor PyTorch (importación diferida de torch)
    # ------------------------------------------------------------------

    def boundary_condition(self, condition: dict[str, Any]) -> dict[str, Any]:
        """Devuelve un descriptor de frontera con evaluadores tensores diferidos."""
        if condition["type"] == "dirichlet":
            return {"type": "dirichlet", "value": lambda xy, spec=condition["value"]: evaluate_field_torch(spec, xy[:, 0:1], xy[:, 1:2])}
        if condition["type"] == "neumann":
            return {"type": "neumann", "value": lambda xy, spec=condition["q_n_W_m2"]: evaluate_field_torch(spec, xy[:, 0:1], xy[:, 1:2])}
        return {
            "type": "robin",
            "h": float(condition["h_W_m2K"]),
            "T_inf": lambda xy, spec=condition["T_inf_C"]: evaluate_field_torch(spec, xy[:, 0:1], xy[:, 1:2]),
        }

    def conductivity(self, region: RegionSpec, xy: Any) -> Any:
        return evaluate_field_torch(region.conductivity_spec, xy[:, 0:1], xy[:, 1:2])

    def source(self, region: RegionSpec, xy: Any) -> Any:
        return evaluate_field_torch(region.source_spec, xy[:, 0:1], xy[:, 1:2])

    def heat_capacity(self, region: RegionSpec, xy: Any) -> Any:
        if region.heat_capacity_spec is None:
            raise ValueError(f"La región {region.name!r} no declara heat_capacity.")
        return evaluate_field_torch(region.heat_capacity_spec, xy[:, 0:1], xy[:, 1:2])

    def scales(self, region: RegionSpec) -> dict[str, float]:
        """Escalas físicas adimensionales propias de cada región (Bergman et al., 2018; CIGRÉ TB 963, 2025)."""
        k = self.k_ref[region.id]
        s = region.shape
        is_high_ratio_annulus = (
            s.shape_type == "annulus"
            and (float(s.outer_radius_m) / float(s.inner_radius_m)) > ANNULUS_LOG_RATIO_THRESHOLD  # type: ignore[attr-defined]
        )
        if is_high_ratio_annulus and self.source_abs[region.id] == 0.0 and region.id not in self._region_to_cable:
            length = max(math.sqrt(float(s.inner_radius_m) * float(s.outer_radius_m)), 1e-12)  # type: ignore[attr-defined]
        else:
            length = max(min(math.sqrt(self.areas[region.id]), s.characteristic_size()), 1e-12)

        length_div = length
        if (
            region.kind == "soil"
            and s.shape_type == "rectangle"
            and self.source_abs[region.id] == 0.0
            and self.cable_layout
        ):
            max_r_cab = max(float(c.radius) for c in self.cable_layout)
            if max_r_cab > 0.0 and (length / max_r_cab) > 300.0:
                length_div = max(math.sqrt(max_r_cab * length), 1e-12)

        src = self.source_abs[region.id]
        if src > 0.0:
            local = src * (length ** 2) / k
        elif region.id in self._region_to_cable:
            cable_power = self._cable_power_abs[self._region_to_cable[region.id]]
            if cable_power > 0.0:
                fourier_local = cable_power * (length ** 2) / max(k * self.areas[region.id], 1e-12)
                local = min(self.T_scale, max(fourier_local, 1e-6 * self.T_scale))
            else:
                local = self.T_scale
        elif self._source_power_abs > 0.0:
            fourier_local = 2.0 * math.pi * self._source_power_abs * (length ** 2) / max(k * self.areas[region.id], 1e-12)
            local = min(self.T_scale, max(fourier_local, 1e-6 * self.T_scale))
        else:
            local = self.T_scale
        return {
            "temperature": self.T_scale,
            "local_temperature": local,
            "flux": k * local / length,
            "divergence": k * local / (length_div ** 2),
        }

    def amplitude(self, region: RegionSpec, partition: str) -> float:
        if self.source_abs[region.id] > 0.0 or region.kind != "soil":
            return self.scales(region)["local_temperature"]
        return self.T_scale

    def interface_flux_scale(self, face: InterfaceCloud) -> float:
        """Escala física de flujo normal en interfaces usando potencia por CableGroup en capas pasivas."""
        length = max(face.weight * len(face.xy), 1e-12)
        power = max(abs(self.region_power[face.left]), abs(self.region_power[face.right]))
        if power == 0.0:
            c_left = self._region_to_cable.get(face.left)
            c_right = self._region_to_cable.get(face.right)
            if c_left is not None and (c_right is None or c_left == c_right):
                power = self._cable_power_abs[c_left]
            elif c_right is not None and c_left is None:
                power = self._cable_power_abs[c_right]
        if power > 0.0:
            return max(power / length, 1e-12)
        return max(self.scales(self.regions[face.left])["flux"], self.scales(self.regions[face.right])["flux"], 1e-12)

    def input_size(self, region: RegionSpec, partition: str) -> int:
        stype = region.shape.shape_type
        local_size = 3 if stype == "annulus" else 2
        if partition == "global":
            return 2 + 3 + len(self.regions) + len(self.source_disks)
        return local_size + (len(self.source_disks) if stype == "rectangle" else 0)

    def _trench_conformal_params(
        self,
        bounds: tuple[float, float, float, float] | None = None,
    ) -> dict[str, Any]:
        """Parámetros C^inf del mapeo conforme asinh centrado en la zanja de cables."""
        b = self.bounds if bounds is None else tuple(float(v) for v in bounds)
        key = (b[0], b[1], b[2], b[3])
        cached = self._trench_conf_cache.get(key)
        if cached is not None:
            return cached

        x0, x1, y0, y1 = key
        dx = max(x1 - x0, 1e-12)
        dy = max(y1 - y0, 1e-12)
        if self.domain_shape != "rectangle" or (not self.cable_layout and not self.source_disks):
            params: dict[str, Any] = {
                "bounds": key,
                "dx": dx,
                "dy": dy,
                "use_x": False,
                "use_y": False,
            }
            self._trench_conf_cache[key] = params
            return params

        anchors = (
            [(c.center, float(c.radius)) for c in self.cable_layout]
            if self.cable_layout
            else [(tuple(d.center), float(d.radius_m)) for d in self.source_disks]  # type: ignore[attr-defined]
        )
        xs = [float(a[0][0]) for a in anchors]
        ys = [float(a[0][1]) for a in anchors]
        r_max = max((float(a[1]) for a in anchors), default=0.0)
        area_ratio = (dx * dy) / max(math.pi * r_max * r_max, 1e-12)
        if area_ratio <= 60000.0:
            params = {
                "bounds": key,
                "dx": dx,
                "dy": dy,
                "use_x": False,
                "use_y": False,
            }
            self._trench_conf_cache[key] = params
            return params

        cx_min, cx_max = min(xs), max(xs)
        cy_min, cy_max = min(ys), max(ys)
        cx = min(max(0.5 * (cx_min + cx_max), x0), x1)
        cy = min(max(0.5 * (cy_min + cy_max), y0), y1)
        sx = max(0.5 * (cx_max - cx_min) + 4.0 * r_max, 0.10 * dx)
        sy = max(0.5 * (cy_max - cy_min) + 4.0 * r_max, 0.10 * dy)
        use_x = (dx / sx) > 4.0
        use_y = (dy / sy) > 4.0
        u0x = math.asinh((x0 - cx) / sx)
        u1x = math.asinh((x1 - cx) / sx)
        u0y = math.asinh((y0 - cy) / sy)
        u1y = math.asinh((y1 - cy) / sy)
        params = {
            "bounds": key,
            "dx": dx,
            "dy": dy,
            "use_x": bool(use_x),
            "use_y": bool(use_y),
            "cx": cx,
            "cy": cy,
            "sx": sx,
            "sy": sy,
            "u0x": u0x,
            "inv_dux": 2.0 / max(u1x - u0x, 1e-12),
            "u0y": u0y,
            "inv_duy": 2.0 / max(u1y - u0y, 1e-12),
        }
        self._trench_conf_cache[key] = params
        return params

    def conformal_trench_xy(
        self,
        xy: Any,
        bounds: tuple[float, float, float, float] | None = None,
    ) -> Any:
        """Mapeo conforme C^inf tipo asinh que expande la zanja y comprime el campo lejano en [-1, 1]^2."""
        p = self._trench_conformal_params(bounds)
        x0, _x1, y0, _y1 = p["bounds"]
        import torch

        if torch.is_tensor(xy):
            x = xy[:, 0:1]
            y = xy[:, 1:2]
            xi = (
                (torch.asinh((x - p["cx"]) / p["sx"]) - p["u0x"]) * p["inv_dux"] - 1.0
                if p["use_x"]
                else 2.0 * (x - x0) / p["dx"] - 1.0
            )
            eta = (
                (torch.asinh((y - p["cy"]) / p["sy"]) - p["u0y"]) * p["inv_duy"] - 1.0
                if p["use_y"]
                else 2.0 * (y - y0) / p["dy"] - 1.0
            )
            return torch.cat([xi, eta], dim=1)

        arr = np.asarray(xy, dtype=float)
        x_np = arr[:, 0:1]
        y_np = arr[:, 1:2]
        xi_np = (
            (np.arcsinh((x_np - p["cx"]) / p["sx"]) - p["u0x"]) * p["inv_dux"] - 1.0
            if p["use_x"]
            else 2.0 * (x_np - x0) / p["dx"] - 1.0
        )
        eta_np = (
            (np.arcsinh((y_np - p["cy"]) / p["sy"]) - p["u0y"]) * p["inv_duy"] - 1.0
            if p["use_y"]
            else 2.0 * (y_np - y0) / p["dy"] - 1.0
        )
        return np.concatenate([xi_np, eta_np], axis=1)

    def incompatible_dirichlet_robin_corners(self, delta_T_threshold: float = 0.5) -> tuple[tuple[float, float], ...]:
        """Identifica esquinas rectangulares donde confluyen Dirichlet y Robin con salto térmico."""
        if self.domain_shape != "rectangle":
            return ()
        bounds = self.bounds
        corner_coords = {
            ("left", "bottom"): (bounds[0], bounds[2]),
            ("left", "top"): (bounds[0], bounds[3]),
            ("right", "bottom"): (bounds[1], bounds[2]),
            ("right", "top"): (bounds[1], bounds[3]),
        }
        corners: list[tuple[float, float]] = []
        bcs = self.doc.get("boundaries", {})
        for v_side in ("left", "right"):
            v_bc = bcs.get(v_side)
            if not v_bc:
                continue
            for h_side in ("bottom", "top"):
                h_bc = bcs.get(h_side)
                if not h_bc:
                    continue
                if {v_bc["type"], h_bc["type"]} != {"dirichlet", "robin"}:
                    continue
                cx, cy = corner_coords[(v_side, h_side)]
                pt_x, pt_y = np.array([cx], dtype=float), np.array([cy], dtype=float)
                dir_bc = v_bc if v_bc["type"] == "dirichlet" else h_bc
                rob_bc = h_bc if h_bc["type"] == "robin" else v_bc
                t_dir = float(evaluate_field_numpy(dir_bc["value"], pt_x, pt_y)[0])
                t_inf = float(evaluate_field_numpy(rob_bc["T_inf_C"], pt_x, pt_y)[0])
                if abs(t_dir - t_inf) > float(delta_T_threshold):
                    corners.append((float(cx), float(cy)))
        return tuple(corners)

    def dtn_farfield_admittance(self, side: str, xy: Any, normal: Any) -> tuple[Any, Any]:
        """Calcula admitancia local DtN (Kennelly / Kelvin-Green 2D) y temperatura remota para truncamientos."""
        import torch

        if self.domain_shape != "rectangle":
            raise ValueError("dtn_farfield_admittance requiere un dominio rectangular.")
        if side not in ("left", "right", "bottom", "top"):
            raise ValueError(f"Lado de frontera inválido para DtN: {side!r}.")

        soil_regs = [r for r in self.regions if r.kind == "soil"]
        soil_reg = soil_regs[0] if soil_regs else self.regions[0]
        k_soil = float(self.k_ref.get(soil_reg.id, 1.0))
        y_top = float(self.bounds[3])

        # Temperatura de referencia remota tomada del suelo/superficie superior si existe
        t_inf_val = float(self.T_ref)
        bcs = self.doc.get("boundaries", {})
        top_bc = bcs.get("top")
        side_bc = bcs.get(side)
        if side_bc and side_bc["type"] == "robin":
            t_inf_spec = FieldSpec.from_dict(side_bc["T_inf_C"], where=f"{self.id}.{side}.T_inf_C")
        elif top_bc and top_bc["type"] == "robin":
            t_inf_spec = FieldSpec.from_dict(top_bc["T_inf_C"], where=f"{self.id}.top.T_inf_C")
        elif top_bc and top_bc["type"] == "dirichlet":
            t_inf_spec = FieldSpec.from_dict(top_bc["value"], where=f"{self.id}.top.value")
        else:
            t_inf_spec = None

        anchors = (
            [
                (
                    (float(c.center[0]), float(c.center[1])),
                    max(float(self._cable_power_abs.get(c.index, 1.0)), 1.0),
                )
                for c in self.cable_layout
            ]
            if self.cable_layout
            else [
                (
                    (float(d.center[0]), float(d.center[1])),  # type: ignore[attr-defined]
                    max(float(self.source_abs.get(r.id, 1.0)) * float(self.areas.get(r.id, 1.0)), 1.0),
                )
                for r, d in (
                    (reg, reg.shape)
                    for reg in self.regions
                    if reg.shape.shape_type == "disk"
                )
            ]
        )

        if torch.is_tensor(xy):
            n_t = normal if torch.is_tensor(normal) else xy.new_tensor(normal)
            t_inf_t = (
                t_inf_spec.evaluate_torch(xy[:, 0:1], xy[:, 1:2], torch).to(dtype=xy.dtype, device=xy.device).detach()
                if t_inf_spec is not None
                else xy.new_full((len(xy), 1), t_inf_val)
            )
            if not anchors:
                x0, x1, y0, y1 = self.bounds
                span = max(x1 - x0, y1 - y0, 1.0)
                h_fb = k_soil / max(0.5 * span, 1e-6)
                return xy.new_full((len(xy), 1), h_fb), t_inf_t

            centers = xy.new_tensor([a[0] for a in anchors])
            imgs = torch.stack([centers[:, 0], 2.0 * y_top - centers[:, 1]], dim=1)
            weights = xy.new_tensor([a[1] for a in anchors]).unsqueeze(0)
            weights = weights / weights.sum().clamp_min(1e-12)

            diff_c = xy[:, None, :2] - centers.unsqueeze(0)
            diff_i = xy[:, None, :2] - imgs.unsqueeze(0)
            r2_c = (diff_c * diff_c).sum(dim=2).clamp_min(1e-16)
            r2_i = (diff_i * diff_i).sum(dim=2).clamp_min(1e-16)
            g_terms = 0.5 * torch.log(r2_i / r2_c)
            if bool((g_terms <= 1e-10).all()):
                # Fallback radial Kelvin 2D si no hay contraste de imagen (p. ej. simetría sin tapa superior)
                cx_m = centers[:, 0].mean()
                cy_m = centers[:, 1].mean()
                dx_c = xy[:, 0:1] - cx_m
                dy_c = xy[:, 1:2] - cy_m
                r_eff = torch.sqrt(dx_c * dx_c + dy_c * dy_c).clamp_min(1e-6)
                r_outer = max(self.bounds[1] - self.bounds[0], self.bounds[3] - self.bounds[2], 1.0) * 2.0
                log_ratio = torch.log((r_outer / r_eff).clamp_min(1.1))
                r_hat_n = ((dx_c * n_t[:, 0:1] + dy_c * n_t[:, 1:2]) / r_eff).clamp_min(0.0)
                h_dtn = (k_soil * r_hat_n / (r_eff * log_ratio)).clamp(0.0, 1e4).detach()
                return h_dtn, t_inf_t

            grad_x = (diff_i[:, :, 0] / r2_i - diff_c[:, :, 0] / r2_c) * weights
            grad_y = (diff_i[:, :, 1] / r2_i - diff_c[:, :, 1] / r2_c) * weights
            g_val = (g_terms * weights).sum(dim=1, keepdim=True).clamp_min(1e-12)
            dn_g = -(grad_x.sum(dim=1, keepdim=True) * n_t[:, 0:1] + grad_y.sum(dim=1, keepdim=True) * n_t[:, 1:2])
            h_dtn = (k_soil * dn_g / g_val).clamp(0.0, 1e4).detach()
            return h_dtn, t_inf_t

        xy_np = np.asarray(xy, dtype=float)
        n_np = np.asarray(normal, dtype=float)
        t_inf_np = (
            evaluate_field_numpy(
                side_bc["T_inf_C"] if (side_bc and side_bc["type"] == "robin") else (top_bc["T_inf_C"] if top_bc["type"] == "robin" else top_bc["value"]),
                xy_np[:, 0],
                xy_np[:, 1],
            ).reshape(-1, 1)
            if t_inf_spec is not None
            else np.full((len(xy_np), 1), t_inf_val, dtype=float)
        )
        if not anchors:
            x0, x1, y0, y1 = self.bounds
            span = max(x1 - x0, y1 - y0, 1.0)
            return np.full((len(xy_np), 1), k_soil / max(0.5 * span, 1e-6)), t_inf_np
        centers_np = np.asarray([a[0] for a in anchors], dtype=float)
        imgs_np = np.c_[centers_np[:, 0], 2.0 * y_top - centers_np[:, 1]]
        w_np = np.asarray([a[1] for a in anchors], dtype=float)[None, :]
        w_np = w_np / max(float(w_np.sum()), 1e-12)
        diff_c = xy_np[:, None, :2] - centers_np[None, :, :]
        diff_i = xy_np[:, None, :2] - imgs_np[None, :, :]
        r2_c = np.maximum((diff_c * diff_c).sum(axis=2), 1e-16)
        r2_i = np.maximum((diff_i * diff_i).sum(axis=2), 1e-16)
        g_terms = 0.5 * np.log(r2_i / r2_c)
        grad_x = (diff_i[:, :, 0] / r2_i - diff_c[:, :, 0] / r2_c) * w_np
        grad_y = (diff_i[:, :, 1] / r2_i - diff_c[:, :, 1] / r2_c) * w_np
        g_val = np.maximum((g_terms * w_np).sum(axis=1, keepdims=True), 1e-12)
        dn_g = -(grad_x.sum(axis=1, keepdims=True) * n_np[:, 0:1] + grad_y.sum(axis=1, keepdims=True) * n_np[:, 1:2])
        h_dtn_np = np.clip(k_soil * dn_g / g_val, 0.0, 1e4)
        return h_dtn_np, t_inf_np

    def normalized_xy(self, xy: Any, mode: str = "region_coordinates") -> Any:
        import torch

        if mode == "trench_conformal":
            return self.conformal_trench_xy(xy, bounds=self.bounds)
        x0, x1, y0, y1 = self.bounds
        return torch.cat(
            [2.0 * (xy[:, 0:1] - x0) / (x1 - x0) - 1.0, 2.0 * (xy[:, 1:2] - y0) / (y1 - y0) - 1.0],
            dim=1,
        )

    def _local_tensor_coordinates(
        self,
        region: RegionSpec,
        xy: Any,
        mode: str = "region_coordinates",
    ) -> Any:
        import torch

        s = region.shape
        if s.shape_type == "rectangle":
            if mode == "trench_conformal" and region.kind == "soil":
                return self.conformal_trench_xy(xy, bounds=s.bounds)  # type: ignore[attr-defined]
            x0, x1, y0, y1 = s.bounds  # type: ignore[attr-defined]
            return torch.cat(
                [2.0 * (xy[:, 0:1] - x0) / (x1 - x0) - 1.0, 2.0 * (xy[:, 1:2] - y0) / (y1 - y0) - 1.0],
                dim=1,
            )
        if s.shape_type == "polygon":
            x0, x1, y0, y1 = s._bbox()  # type: ignore[attr-defined]
            return torch.cat(
                [
                    2.0 * (xy[:, 0:1] - x0) / max(x1 - x0, 1e-12) - 1.0,
                    2.0 * (xy[:, 1:2] - y0) / max(y1 - y0, 1e-12) - 1.0,
                ],
                dim=1,
            )
        center = xy.new_tensor(s.center)  # type: ignore[attr-defined]
        delta = xy[:, :2] - center
        if s.shape_type == "disk":
            return delta / float(s.radius_m)  # type: ignore[attr-defined]
        radius = torch.linalg.vector_norm(delta, dim=1, keepdim=True).clamp_min(torch.finfo(xy.dtype).tiny)
        ri, ro = float(s.inner_radius_m), float(s.outer_radius_m)  # type: ignore[attr-defined]
        if (ro / ri) > ANNULUS_LOG_RATIO_THRESHOLD:
            radial = 2.0 * torch.log(radius / ri) / math.log(ro / ri) - 1.0
        else:
            radial = 2.0 * (radius - ri) / (ro - ri) - 1.0
        return torch.cat([radial, delta / radius], dim=1)

    def _source_distance_features(self, xy: Any, bounds: tuple[float, float, float, float]) -> list[Any]:
        """Características log-radiales C^inf respecto a discos con fuente térmica (Paszke et al., 2019)."""
        import torch

        if not self.source_disks:
            return []
        b_key = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
        key = (xy.device, xy.dtype, b_key)
        cached = self._source_dist_tensor_cache.get(key)
        if cached is None:
            x0, x1, y0, y1 = b_key
            corners = torch.tensor([[x0, y0], [x0, y1], [x1, y0], [x1, y1]], device=xy.device, dtype=xy.dtype)
            centers_2d = torch.as_tensor(self._src_centers, device=xy.device, dtype=xy.dtype)
            rm2 = torch.as_tensor(self._src_rm2, device=xy.device, dtype=xy.dtype)
            max_r2 = ((corners.unsqueeze(1) - centers_2d.unsqueeze(0)) ** 2).sum(dim=2).max(dim=0, keepdim=True).values
            eps = torch.finfo(xy.dtype).eps
            denom = (0.5 * torch.log1p(max_r2 / rm2)).clamp_min(eps)
            cached = (centers_2d.unsqueeze(0), rm2, denom)
            self._source_dist_tensor_cache[key] = cached
        centers, rm2, denom = cached
        diff = xy[:, None, :2] - centers
        r2 = (diff * diff).sum(dim=2)
        log_d = 0.5 * torch.log1p(r2 / rm2)
        return [2.0 * log_d / denom - 1.0]

    def coordinates(
        self,
        region: RegionSpec,
        xy: Any,
        partition: str,
        mode: str = "region_coordinates",
    ) -> Any:
        import torch

        local = self._local_tensor_coordinates(region, xy, mode=mode)
        if partition == "global":
            if local.shape[1] < 3:
                local = torch.cat([local, xy.new_zeros((len(xy), 3 - local.shape[1]))], dim=1)
            one_hot = xy.new_zeros((len(xy), len(self.regions)))
            one_hot[:, region.id] = 1.0
            return torch.cat(
                [self.normalized_xy(xy, mode=mode), local, one_hot, *self._source_distance_features(xy, self.bounds)],
                dim=1,
            )
        if region.shape.shape_type == "rectangle":
            return torch.cat([local, *self._source_distance_features(xy, region.shape.bounds)], dim=1)  # type: ignore[attr-defined]
        return local

    def coordinates_global_batched(
        self,
        xy: Any,
        region_ids: Any,
        unit_box: bool = False,
        mode: str = "region_coordinates",
    ) -> Any:
        """Calcula coordenadas globales enriquecidas por lote agrupando regiones según tipo geométrico."""
        import torch

        n_pts = len(xy)
        rids = region_ids.to(device=xy.device, dtype=torch.long)
        key = (xy.device, xy.dtype)
        cached = self._coord_tensor_cache.get(key)
        if cached is None:
            cached = {
                "aff_mask": torch.as_tensor(self._reg_shape_code <= 1, device=xy.device, dtype=torch.bool),
                "ann_lin_mask": torch.as_tensor(self._reg_shape_code == 2, device=xy.device, dtype=torch.bool),
                "ann_log_mask": torch.as_tensor(self._reg_shape_code == 3, device=xy.device, dtype=torch.bool),
                "soil_rect_mask": torch.as_tensor(self._reg_is_soil_rect, device=xy.device, dtype=torch.bool),
                "aff_origin": torch.as_tensor(self._reg_aff_origin, device=xy.device, dtype=xy.dtype),
                "aff_inv_span": torch.as_tensor(self._reg_aff_inv_span, device=xy.device, dtype=xy.dtype),
                "aff_bias": torch.as_tensor(self._reg_aff_bias, device=xy.device, dtype=xy.dtype),
                "ann_center": torch.as_tensor(self._reg_ann_center, device=xy.device, dtype=xy.dtype),
                "ann_ri": torch.as_tensor(self._reg_ann_ri, device=xy.device, dtype=xy.dtype),
                "ann_inv_span": torch.as_tensor(self._reg_ann_inv_span, device=xy.device, dtype=xy.dtype),
            }
            self._coord_tensor_cache[key] = cached

        tiny = torch.finfo(xy.dtype).tiny
        has_any_ann = self._has_ann_lin_reg or self._has_ann_log_reg
        if not has_any_ann:
            aff = (
                (xy[:, :2] - cached["aff_origin"].index_select(0, rids))
                * cached["aff_inv_span"].index_select(0, rids)
                + cached["aff_bias"].index_select(0, rids)
            )
            local = torch.cat([aff, xy.new_zeros((n_pts, 1))], dim=1)
        elif not self._has_affine_reg and (self._has_ann_lin_reg != self._has_ann_log_reg):
            delta = xy[:, :2] - cached["ann_center"].index_select(0, rids)
            radius = torch.linalg.vector_norm(delta, dim=1, keepdim=True).clamp_min(tiny)
            ri_sel = cached["ann_ri"].index_select(0, rids)
            inv_sel = cached["ann_inv_span"].index_select(0, rids)
            if self._has_ann_log_reg:
                radial = 2.0 * torch.log(radius / ri_sel) * inv_sel - 1.0
            else:
                radial = 2.0 * (radius - ri_sel) * inv_sel - 1.0
            local = torch.cat([radial, delta / radius], dim=1)
        else:
            local = xy.new_zeros((n_pts, 3))
            if self._has_affine_reg:
                m_aff = cached["aff_mask"].index_select(0, rids)
                if bool(m_aff.any()):
                    r_aff = rids[m_aff]
                    local[m_aff, :2] = (
                        (xy[m_aff, :2] - cached["aff_origin"].index_select(0, r_aff))
                        * cached["aff_inv_span"].index_select(0, r_aff)
                        + cached["aff_bias"].index_select(0, r_aff)
                    )
            for has_kind, mask_key, is_log in (
                (self._has_ann_lin_reg, "ann_lin_mask", False),
                (self._has_ann_log_reg, "ann_log_mask", True),
            ):
                if not has_kind:
                    continue
                m_ann = cached[mask_key].index_select(0, rids)
                if bool(m_ann.any()):
                    r_ann = rids[m_ann]
                    delta = xy[m_ann, :2] - cached["ann_center"].index_select(0, r_ann)
                    radius = torch.linalg.vector_norm(delta, dim=1, keepdim=True).clamp_min(tiny)
                    ri_sel = cached["ann_ri"].index_select(0, r_ann)
                    inv_sel = cached["ann_inv_span"].index_select(0, r_ann)
                    if is_log:
                        radial = 2.0 * torch.log(radius / ri_sel) * inv_sel - 1.0
                    else:
                        radial = 2.0 * (radius - ri_sel) * inv_sel - 1.0
                    local[m_ann] = torch.cat([radial, delta / radius], dim=1)

        if mode == "trench_conformal" and bool(np.any(self._reg_is_soil_rect)):
            m_soil = cached["soil_rect_mask"].index_select(0, rids)
            if bool(m_soil.any()):
                if int(np.count_nonzero(self._reg_is_soil_rect)) == 1 and bool(m_soil.all()):
                    soil_reg = self.regions[int(np.flatnonzero(self._reg_is_soil_rect)[0])]
                    local[:, :2] = self.conformal_trench_xy(xy, bounds=soil_reg.shape.bounds)  # type: ignore[attr-defined]
                else:
                    local = local.clone()
                    for rid_idx in np.flatnonzero(self._reg_is_soil_rect):
                        soil_reg = self.regions[int(rid_idx)]
                        m_r = rids == int(rid_idx)
                        if bool(m_r.any()):
                            local[m_r, :2] = self.conformal_trench_xy(
                                xy[m_r], bounds=soil_reg.shape.bounds  # type: ignore[attr-defined]
                            )

        one_hot = xy.new_zeros((n_pts, len(self.regions)))
        if n_pts:
            one_hot.scatter_(1, rids.unsqueeze(1), 1.0)
        feats = torch.cat(
            [self.normalized_xy(xy, mode=mode), local, one_hot, *self._source_distance_features(xy, self.bounds)],
            dim=1,
        )
        if unit_box:
            return (feats + 1.0) / 2.0
        return feats

    def unit_coordinates(self, region: RegionSpec, xy: Any, partition: str) -> Any:
        return (self.coordinates(region, xy, partition) + 1.0) / 2.0

    def planar_cuts(self) -> tuple[tuple[int, float], ...]:
        cuts: list[tuple[int, float]] = []
        x0, x1, y0, y1 = self.bounds
        for region in self.regions:
            s = region.shape
            if s.shape_type == "disk":
                cx, cy = s.center  # type: ignore[attr-defined]
                r = s.radius_m  # type: ignore[attr-defined]
                cuts.extend(((0, cx - r), (0, cx + r), (1, cy - r), (1, cy + r)))
            elif s.shape_type == "annulus":
                cx, cy = s.center  # type: ignore[attr-defined]
                for r in (s.inner_radius_m, s.outer_radius_m):  # type: ignore[attr-defined]
                    cuts.extend(((0, cx - r), (0, cx + r), (1, cy - r), (1, cy + r)))
            elif s.shape_type == "rectangle" and list(s.bounds) != [x0, x1, y0, y1]:  # type: ignore[attr-defined]
                a0, a1, b0, b1 = s.bounds  # type: ignore[attr-defined]
                cuts.extend(((0, a0), (0, a1), (1, b0), (1, b1)))
        for item in self.doc.get("interfaces", ()):
            if item["regions"][0] == item["regions"][1]:
                cuts.append((0 if item["axis"] == "x" else 1, float(item["position"])))
        return tuple(
            sorted(
                set(
                    (axis, float(pos))
                    for axis, pos in cuts
                    if self.bounds[axis * 2] < pos < self.bounds[axis * 2 + 1]
                )
            )
        )

    def _build_level_set_specs(self) -> tuple[tuple[Any, ...], ...]:
        """Construye la lista deduplicada de interfaces geométricas únicas (Osher & Fedkiw, 2003)."""
        x0, x1, y0, y1 = self.bounds
        span = max(x1 - x0, y1 - y0, 1.0)
        bound_tol = 1e-12 * span
        seen_circles: set[tuple[float, float, float]] = set()
        seen_planes: set[tuple[int, float]] = set()
        specs: list[tuple[Any, ...]] = []

        def _add_circle(cx: float, cy: float, r: float) -> None:
            key = (round(float(cx), 12), round(float(cy), 12), round(float(r), 12))
            if key not in seen_circles:
                seen_circles.add(key)
                specs.append(("circle", (float(cx), float(cy)), float(r)))

        def _add_plane(kind: str, axis: int, pos: float) -> None:
            p = float(pos)
            lo, hi = (x0, x1) if axis == 0 else (y0, y1)
            if not (lo + bound_tol < p < hi - bound_tol):
                return
            key = (axis, round(p, 12))
            if key not in seen_planes:
                seen_planes.add(key)
                specs.append(("plane", axis, p) if kind == "plane" else (kind, p))

        for region in self.regions:
            s = region.shape
            if s.shape_type == "disk":
                _add_circle(s.center[0], s.center[1], s.radius_m)  # type: ignore[attr-defined]
            elif s.shape_type == "annulus":
                _add_circle(s.center[0], s.center[1], s.inner_radius_m)  # type: ignore[attr-defined]
                _add_circle(s.center[0], s.center[1], s.outer_radius_m)  # type: ignore[attr-defined]
            elif s.shape_type == "rectangle" and list(s.bounds) != [x0, x1, y0, y1]:  # type: ignore[attr-defined]
                a0, a1, b0, b1 = s.bounds  # type: ignore[attr-defined]
                _add_plane("x_left", 0, a0)
                _add_plane("x_right", 0, a1)
                _add_plane("y_bottom", 1, b0)
                _add_plane("y_top", 1, b1)
            elif s.shape_type == "polygon":
                a0, a1, b0, b1 = s._bbox()  # type: ignore[attr-defined]
                _add_plane("x_left", 0, a0)
                _add_plane("x_right", 0, a1)
                _add_plane("y_bottom", 1, b0)
                _add_plane("y_top", 1, b1)
        for item in self.doc.get("interfaces", ()):
            if item["regions"][0] == item["regions"][1]:
                _add_plane("plane", 0 if item["axis"] == "x" else 1, float(item["position"]))
        return tuple(specs)

    def _level_set_specs(self) -> tuple[tuple[Any, ...], ...]:
        return self._level_set_specs_cache

    def level_sets(self, xy: Any) -> Any:
        """Distancias con signo vectorizadas hacia todas las interfaces únicas (Hu et al., 2022; Tseng et al., 2023)."""
        import torch

        if not self._level_set_specs_cache:
            return xy.new_zeros((len(xy), 0))

        key = (xy.device, xy.dtype)
        cached = self._level_set_tensor_cache.get(key)
        if cached is None:
            cached = {}
            if len(self._ls_circle_centers):
                cached["centers"] = torch.as_tensor(self._ls_circle_centers, device=xy.device, dtype=xy.dtype).unsqueeze(0)
                cached["eps_r2"] = torch.as_tensor(self._ls_circle_eps_r2, device=xy.device, dtype=xy.dtype).unsqueeze(0)
                cached["offset"] = torch.as_tensor(self._ls_circle_offset, device=xy.device, dtype=xy.dtype).unsqueeze(0)
            if len(self._ls_plane_axes):
                cached["axes"] = torch.as_tensor(self._ls_plane_axes, device=xy.device, dtype=torch.long)
                cached["pos"] = torch.as_tensor(self._ls_plane_pos, device=xy.device, dtype=xy.dtype).unsqueeze(0)
                cached["signs"] = torch.as_tensor(self._ls_plane_signs, device=xy.device, dtype=xy.dtype).unsqueeze(0)
            self._level_set_tensor_cache[key] = cached

        parts = []
        if "axes" in cached:
            parts.append((xy.index_select(1, cached["axes"]) - cached["pos"]) * cached["signs"])
        if "centers" in cached:
            diff = xy[:, None, :2] - cached["centers"]
            r_reg = torch.sqrt((diff * diff).sum(dim=2) + cached["eps_r2"])
            parts.append(r_reg - cached["offset"])
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class CaseCatalog:
    """Descubridor centralizado de casos JSON autocontenidos dentro de ``PINN_V4``."""

    def __init__(self, root: str | Path | None = None) -> None:
        if root is None:
            # Sube desde src/pinn_thermal/core/problem.py hasta la raíz PINN_V4 si existe
            pkg_root = Path(__file__).resolve().parents[3]
            self.root = pkg_root / "cases" if (pkg_root / "cases").is_dir() else Path.cwd() / "cases"
        else:
            self.root = Path(root)

    def list_entries(self) -> list[dict[str, Any]]:
        """Lista todos los casos organizados por categoría (``benchmarks``, ``thesis_curated``, etc.)."""
        entries: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return entries
        for cat_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            for prob_file in sorted(cat_dir.glob("*/problem.json")):
                data = json.loads(prob_file.read_text(encoding="utf-8-sig"))
                entries.append(
                    {
                        "id": data["id"],
                        "category": cat_dir.name,
                        "title": data.get("title", data["id"]),
                        "family": data.get("family", "generic"),
                        "path": prob_file,
                    }
                )
        return entries

    def load(self, identifier: str | Path) -> ThermalProblem2D:
        """Carga un problema por ruta directa ``.json`` o por ``id`` dentro del catálogo."""
        path = Path(identifier)
        if path.is_file():
            return ThermalProblem2D.from_json(path)
        for entry in self.list_entries():
            if entry["id"] == str(identifier) or f"{entry['category']}/{entry['id']}" == str(identifier):
                return ThermalProblem2D.from_json(entry["path"])
        raise FileNotFoundError(f"No se encontró el caso {identifier!r} en el catálogo {self.root}.")


def load_problem(source: str | Path | dict[str, Any] | ThermalProblem2D) -> ThermalProblem2D:
    """Carga un ``ThermalProblem2D`` aceptando archivo, diccionario JSON o identificador de catálogo."""
    if isinstance(source, ThermalProblem2D):
        return source
    if isinstance(source, dict):
        return ThermalProblem2D.from_json(source)
    text = str(source)
    path = Path(source)
    if path.is_file() or text.lower().endswith(".json"):
        return ThermalProblem2D.from_json(path)
    return CaseCatalog().load(text)
