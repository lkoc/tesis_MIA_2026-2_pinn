"""Clase base abstracta de modelos PINN, bloques MLP y registro extensible de arquitecturas.

Define la Capa 1 (Core) sobre la que se construye cada familia especializada en
``pinn_thermal.models``. Agregar un nuevo modelo en el futuro consiste simplemente en:
1. Heredar de :class:`BasePINNModel` (o una subclase existente).
2. Implementar ``field(region, xy)`` (y opcionalmente ``supports_batched_field`` / ``field_batched``,
   ``compatibility_profile`` o ``subnetwork_map``).
3. Decorar la clase o registrarla con :meth:`ModelRegistry.register`.

Referencias académicas (trazabilidad R4):
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks:
  A deep learning framework for solving forward and inverse problems involving nonlinear
  partial differential equations. *J. Comput. Phys.*, 378, 686-707.
  DOI: 10.1016/j.jcp.2018.10.045.
- Jagtap, A. D., Kharazmi, E., & Karniadakis, G. E. (2020). Conservative physics-informed
  neural networks on discrete domains for conservation laws (cPINN). *CMAME*, 365, 113028.
  DOI: 10.1016/j.cma.2020.113028.
- Jagtap, A. D., & Karniadakis, G. E. (2020). Extended physics-informed neural networks
  (XPINNs). *Commun. Comput. Phys.*, 28(5), 2002-2041. DOI: 10.4208/cicp.OA-2020-0164.
- Hu, W.-F., Lin, T.-S., & Lai, M.-C. (2022). A discontinuity capturing shallow neural
  network for elliptic interface problems (DCSNN). *J. Comput. Phys.*, 469, 111576.
  DOI: 10.1016/j.jcp.2022.111576.
- Tseng, Y.-H., Lin, T.-S., Hu, W.-F., & Lai, M.-C. (2023). A cusp-capturing PINN for
  elliptic interface problems (CUSP-PINN). *J. Comput. Phys.*, 491, 112359.
  DOI: 10.1016/j.jcp.2023.112359.
- Sitzmann, V., Martel, J. N. P., Bergman, A. W., Lindell, D. B., & Wetzstein, G. (2020).
  Implicit neural representations with periodic activation functions (SIREN).
  *Adv. Neural Inf. Process. Syst.*, 33, 7462-7473 (arXiv:2006.09661).
- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S.
  (2019). PyTorch: An imperative style, high-performance deep learning library.
  *Adv. Neural Inf. Process. Syst.*, 32, 8024-8035.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from pinn_thermal.core.physics import derived_flux
from pinn_thermal.core.problem import RegionSpec, ThermalProblem2D

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}


class SinActivation(nn.Module):
    """Activación sinusoidal tipo SIREN (Sitzmann et al., 2020, NeurIPS 33) para soluciones oscilatorias."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def build_mlp(
    in_features: int,
    width: int,
    depth: int,
    out_features: int,
    activation: str = "tanh",
    init_mode: str = "xavier_normal",
) -> nn.Sequential:
    """Construye una red perceptrón multicapa (MLP) totalmente conectada.

    La última capa es siempre una transformación lineal sin activación ``nn.Linear``
    para permitir proyección por mínimos cuadrados (``readout``) sobre sus pesos.
    """
    act_key = activation.lower()
    if act_key == "sin":
        act_cls: Callable[[], nn.Module] = SinActivation
    elif act_key in ACTIVATIONS:
        act_cls = ACTIVATIONS[act_key]
    else:
        raise ValueError(f"Activación no soportada {activation!r}; elija entre {sorted([*ACTIVATIONS, 'sin'])}.")

    init_fn = nn.init.xavier_normal_ if init_mode == "xavier_normal" else nn.init.xavier_uniform_
    layers: list[nn.Module] = []
    size = int(in_features)
    for _ in range(int(depth)):
        linear = nn.Linear(size, int(width))
        init_fn(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.extend([linear, act_cls()])
        size = int(width)
    last = nn.Linear(size, int(out_features))
    init_fn(last.weight)
    nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


_ACTIVATION_FUNCS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "tanh": torch.tanh,
    "silu": F.silu,
    "gelu": F.gelu,
    "sin": torch.sin,
}


def can_batch_mlps(nets: list[nn.Module]) -> bool:
    """Comprueba si una lista de subredes MLP homogéneas es apta para despacho ``torch.bmm``."""
    if len(nets) < 2:
        return False
    first = nets[0]
    if not isinstance(first, nn.Sequential) or len(first) == 0 or len(first) % 2 == 0:
        return False
    ref_len = len(first)
    ref_shapes: list[tuple[int, int]] = []
    ref_act_type: type[nn.Module] | None = None
    for idx, layer in enumerate(first):
        if idx % 2 == 0:
            if not isinstance(layer, nn.Linear):
                return False
            ref_shapes.append((int(layer.in_features), int(layer.out_features)))
        else:
            if ref_act_type is None:
                ref_act_type = type(layer)
            elif type(layer) is not ref_act_type:
                return False
    for net in nets[1:]:
        if not isinstance(net, nn.Sequential) or len(net) != ref_len:
            return False
        for idx, layer in enumerate(net):
            if idx % 2 == 0:
                if not isinstance(layer, nn.Linear):
                    return False
                if (int(layer.in_features), int(layer.out_features)) != ref_shapes[idx // 2]:
                    return False
            elif type(layer) is not ref_act_type:
                return False
    return True


def _bmm_mlp_core(
    x_batched: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    biases: tuple[torch.Tensor, ...],
    act_key: str,
) -> torch.Tensor:
    """Evaluación batcheada ``(B, N, D_in)`` de ``B`` MLPs homogéneos sin alterar ``state_dict``."""
    act_fn = _ACTIVATION_FUNCS[act_key]
    h = x_batched
    last = len(weights) - 1
    for idx, (w, b) in enumerate(zip(weights, biases)):
        h = torch.bmm(h, w.transpose(1, 2)) + b
        if idx < last:
            h = act_fn(h)
    return h


_ACTIVE_BMM_CORE: Callable[..., torch.Tensor] = _bmm_mlp_core


@contextmanager
def compiled_bmm_scope(enabled: bool) -> Iterator[None]:
    """Activa temporalmente ``torch.compile`` sobre ``_bmm_mlp_core`` preservando claves de modelo."""
    global _ACTIVE_BMM_CORE
    prev = _ACTIVE_BMM_CORE
    if enabled and hasattr(torch, "compile"):
        try:
            _ACTIVE_BMM_CORE = torch.compile(_bmm_mlp_core, mode="default")
        except Exception:
            _ACTIVE_BMM_CORE = _bmm_mlp_core
    try:
        yield
    finally:
        _ACTIVE_BMM_CORE = prev


def batched_mlp_forward(
    nets: list[nn.Sequential],
    x_batched: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    """Despacha ``B`` subredes homogéneas en una sola cascada ``torch.bmm``."""
    act_key = activation.lower()
    if act_key not in _ACTIVATION_FUNCS:
        raise ValueError(f"Activación no soportada para bmm: {activation!r}.")
    n_layers = (len(nets[0]) + 1) // 2
    weights = tuple(torch.stack([net[2 * i].weight for net in nets], dim=0) for i in range(n_layers))  # type: ignore[arg-type]
    biases = tuple(torch.stack([net[2 * i].bias for net in nets], dim=0).unsqueeze(1) for i in range(n_layers))  # type: ignore[arg-type]
    return _ACTIVE_BMM_CORE(x_batched, weights, biases, act_key)


@dataclass(frozen=True)
class ModelMetadata:
    """Ficha documental y bibliográfica de una arquitectura PINN registrada."""

    name: str
    family: str
    partition: str
    formulation: str
    authors: str
    year: int | None
    doi: str = ""
    summary: str = ""
    modifications: str = ""
    supports_exact_constraints: bool = False
    supports_mixed_flux: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "partition": self.partition,
            "formulation": self.formulation,
            "authors": self.authors,
            "year": self.year,
            "doi": self.doi,
            "summary": self.summary,
            "modifications": self.modifications,
            "supports_exact_constraints": self.supports_exact_constraints,
            "supports_mixed_flux": self.supports_mixed_flux,
            "tags": list(self.tags),
        }


class BasePINNModel(nn.Module, ABC):
    """Interfaz común orientada a objetos para todos los modelos PINN del núcleo térmico."""

    model_kind: str = "baseline"
    exact_constraints: bool = False
    exact_boundary: bool = False

    def __init__(
        self,
        problem: ThermalProblem2D,
        architecture: str,
        width: int = 32,
        depth: int = 3,
        activation: str = "tanh",
        partition: str = "region",
        formulation: str = "strong",
        input_normalization: str = "region_coordinates",
    ) -> None:
        super().__init__()
        self.problem: ThermalProblem2D = problem
        self.architecture: str = str(architecture)
        self.width: int = int(width)
        self.depth: int = int(depth)
        self.activation: str = str(activation)
        self.partition: str = str(partition)
        self.formulation: str = str(formulation)
        self.mixed: bool = self.formulation == "mixed"
        self.input_normalization: str = str(input_normalization)

    def input_coordinates(self, region: RegionSpec, xy: torch.Tensor) -> torch.Tensor:
        """Codifica coordenadas físicas según la política de normalización del modelo."""
        if self.input_normalization == "unit_box_v1":
            return self.problem.unit_coordinates(region, xy, self.partition)
        if self.input_normalization == "trench_conformal":
            return self.problem.coordinates(region, xy, self.partition, mode="trench_conformal")
        return self.problem.coordinates(region, xy, self.partition)

    @abstractmethod
    def field(self, region: RegionSpec, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evalúa ``(temperatura_C, flujo_o_None)`` dentro de ``region`` sobre los puntos ``xy``."""

    def supports_batched_field(self) -> bool:
        """Indica si el modelo implementa evaluación vectorizada directa vía :meth:`field_batched`.

        Las arquitecturas globales o enlazadas pueden sobrescribir este método para habilitar
        despacho por lotes sin cambiar el contrato de ``field(region, xy)``.
        """
        return False

    def field_batched(
        self,
        xy: torch.Tensor,
        region_ids: torch.Tensor,
        region_slices: tuple[tuple[RegionSpec, int, int], ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evalúa ``(temperatura_C, flujo_o_None)`` por lotes de coordenadas etiquetadas con ``region_ids``.

        La implementación por defecto agrupa de forma segura por segmentos contiguos
        ``region_slices`` (si se proveen) o por máscara sobre ``region_ids``, delegando en
        :meth:`field` para preservar equivalencia estricta.
        """
        n_pts = len(xy)
        if n_pts == 0:
            return xy.new_zeros((0, 1)), (xy.new_zeros((0, 2)) if self.mixed else None)

        if region_slices is not None:
            t_chunks: list[torch.Tensor] = []
            q_chunks: list[torch.Tensor] | None = [] if self.mixed else None
            cursor = 0
            for region, start, end in region_slices:
                if start != cursor:
                    break
                if end > start:
                    t_seg, q_seg = self.field(region, xy[start:end])
                    t_chunks.append(t_seg)
                    if q_chunks is not None:
                        if q_seg is None:
                            raise ValueError(f"El modelo mixto {self.architecture!r} devolvió flujo None.")
                        q_chunks.append(q_seg)
                cursor = end
            if cursor == n_pts and t_chunks:
                return torch.cat(t_chunks, dim=0), (torch.cat(q_chunks, dim=0) if q_chunks is not None else None)

        t_out = xy.new_empty((n_pts, 1))
        q_out = xy.new_empty((n_pts, 2)) if self.mixed else None
        for region in self.problem.regions:
            mask = region_ids == region.id
            if bool(torch.any(mask)):
                t_seg, q_seg = self.field(region, xy[mask])
                t_out[mask] = t_seg
                if q_out is not None:
                    if q_seg is None:
                        raise ValueError(f"El modelo mixto {self.architecture!r} devolvió flujo None.")
                    q_out[mask] = q_seg
        return t_out, q_out

    def temperature(self, xy: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Evalúa la temperatura escalar para puntos etiquetados por su región propietaria."""
        out = torch.empty((len(xy), 1), dtype=xy.dtype, device=xy.device)
        for region in self.problem.regions:
            mask = labels == region.id
            if bool(torch.any(mask)):
                out[mask] = self.field(region, xy[mask])[0]
        return out

    def predict(
        self,
        xy: np.ndarray,
        with_flux: bool = False,
        chunk_size: int = 20000,
    ) -> dict[str, np.ndarray]:
        """Inferencia uniforme desde NumPy sobre cualquier dispositivo (CPU/GPU/XPU/NPU).

        Devuelve un diccionario con ``T``, ``region_ids`` y opcionalmente ``q`` (flujo derivado).
        """
        pts = np.asarray(xy, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
            raise ValueError("Las coordenadas de inferencia deben formar un arreglo finito (N, 2) en metros.")
        labels = np.asarray(self.problem.owner_index(pts), dtype=np.int64)
        if np.any(labels < 0):
            raise ValueError("Existen puntos de inferencia fuera del dominio físico del problema.")

        ref_param = next(self.parameters())
        temps = np.empty(len(pts), dtype=float)
        flux_arr = np.empty((len(pts), 2), dtype=float) if with_flux else None

        was_training = self.training
        self.eval()
        try:
            with torch.set_grad_enabled(with_flux):
                for region in self.problem.regions:
                    indices = np.flatnonzero(labels == region.id)
                    if not len(indices):
                        continue
                    for start in range(0, len(indices), chunk_size):
                        batch = indices[start:start + chunk_size]
                        coords = torch.as_tensor(
                            pts[batch], dtype=ref_param.dtype, device=ref_param.device
                        ).requires_grad_(with_flux)
                        t_pred, q_pred = self.field(region, coords)
                        temps[batch] = t_pred.detach().cpu().numpy().ravel()
                        if with_flux and flux_arr is not None:
                            if q_pred is not None:
                                q_out = q_pred
                            else:
                                k = self.problem.conductivity(region, coords)
                                q_out = derived_flux(t_pred, coords, k)
                            flux_arr[batch] = q_out.detach().cpu().numpy()
        finally:
            if was_training:
                self.train()

        result: dict[str, np.ndarray] = {"T": temps, "region_ids": labels}
        if flux_arr is not None:
            result["q"] = flux_arr
        return result

    def parameter_count(self) -> int:
        """Número total de parámetros entrenables del modelo."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def subnetwork_map(self) -> dict[str, nn.Module]:
        """Mapa simbólico ``clave -> subred`` para transferencia de pesos y readout.

        Las claves por defecto usan ``region:<nombre>`` (para partición por subdominio)
        o ``global`` (para redes compartidas), más entradas auxiliares si existen.
        """
        mapping: dict[str, nn.Module] = {}
        networks = getattr(self, "networks", None)
        if isinstance(networks, nn.ModuleList) and len(networks) > 0:
            if self.partition == "global" and len(networks) == 1:
                mapping["global"] = networks[0]
            elif len(networks) == len(self.problem.regions):
                for region, net in zip(self.problem.regions, networks):
                    mapping[f"region:{region.name}"] = net
            else:
                for idx, net in enumerate(networks):
                    mapping[f"net:{idx}"] = net
        return mapping

    def compatibility_profile(self) -> dict[str, Any]:
        """Perfil estructurado de compatibilidad para comparar con otros artefactos/modelos."""
        subnet_shapes: dict[str, dict[str, Any]] = {}
        for key, mod in self.subnetwork_map().items():
            linears = [m for m in mod.modules() if isinstance(m, nn.Linear)]
            if linears:
                subnet_shapes[key] = {
                    "in_features": int(linears[0].in_features),
                    "out_features": int(linears[-1].out_features),
                    "shape_signature": [(int(l.in_features), int(l.out_features)) for l in linears],
                }
        return {
            "architecture": self.architecture,
            "model_kind": self.model_kind,
            "partition": self.partition,
            "formulation": self.formulation,
            "mixed": self.mixed,
            "width": self.width,
            "depth": self.depth,
            "activation": self.activation,
            "input_normalization": self.input_normalization,
            "exact_constraints": self.exact_constraints,
            "exact_boundary": self.exact_boundary,
            "domain_shape": self.problem.domain_shape,
            "region_names": [r.name for r in self.problem.regions],
            "region_kinds": {r.name: r.kind for r in self.problem.regions},
            "subnets": subnet_shapes,
        }


class ModelRegistry:
    """Registro central basado en clases para arquitecturas PINN extensibles."""

    _factories: dict[str, Callable[..., BasePINNModel]] = {}
    _metadata: dict[str, ModelMetadata] = {}

    @classmethod
    def register(
        cls,
        name: str,
        metadata: ModelMetadata,
        factory: Callable[..., BasePINNModel] | None = None,
    ) -> Callable[[Any], Any]:
        """Registra una clase o función fábrica bajo ``name`` y guarda su ficha teórica."""
        def _decorator(obj: Any) -> Any:
            cls._factories[name] = factory if factory is not None else obj
            cls._metadata[name] = metadata
            return obj

        if factory is not None:
            cls._factories[name] = factory
            cls._metadata[name] = metadata
        return _decorator

    @classmethod
    def register_entry(
        cls,
        name: str,
        metadata: ModelMetadata,
        factory: Callable[..., BasePINNModel],
    ) -> None:
        """Registra directamente una entrada sin sintaxis de decorador."""
        cls._factories[name] = factory
        cls._metadata[name] = metadata

    @classmethod
    def list_models(cls) -> list[str]:
        """Lista ordenada de todas las arquitecturas registradas."""
        return sorted(cls._factories)

    @classmethod
    def get_metadata(cls, name: str) -> ModelMetadata:
        """Devuelve la ficha documental del modelo solicitado."""
        if name not in cls._metadata:
            raise KeyError(f"Modelo PINN desconocido {name!r}; disponibles: {cls.list_models()}.")
        return cls._metadata[name]

    @classmethod
    def describe_all(cls) -> list[dict[str, Any]]:
        """Resumen serializable de todos los modelos registrados."""
        return [cls._metadata[name].to_dict() for name in cls.list_models()]

    @classmethod
    def build(
        cls,
        problem: ThermalProblem2D,
        architecture: str,
        width: int = 32,
        depth: int = 3,
        activation: str = "tanh",
        **kwargs: Any,
    ) -> BasePINNModel:
        """Instancia el modelo registrado con los hiperparámetros declarados."""
        if architecture not in cls._factories:
            raise ValueError(
                f"Arquitectura no registrada {architecture!r}. "
                f"Modelos disponibles: {cls.list_models()}."
            )
        factory = cls._factories[architecture]
        return factory(
            problem=problem,
            architecture=architecture,
            width=width,
            depth=depth,
            activation=activation,
            **kwargs,
        )
