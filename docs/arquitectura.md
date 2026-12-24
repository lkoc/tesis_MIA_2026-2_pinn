# Arquitectura Modular por Capas de `PINN_V4`

El paquete `pinn_thermal` está estructurado bajo principios de programación orientada a objetos (POO) con separación estricta entre **dominio matemático**, **modelos neuronales**, **evaluación FEM**, **visualización** e **interfaces de usuario**.

```mermaid
flowchart TB
    ui["Capa 4: Interfaces (Streamlit frontend/, CLI, Cuadernos Jupyter)"]
    viz["Capa 3: Visualización y Edición Desacoplada (visualization/)"]
    models["Capa 2: Arquitecturas PINN Especializadas y RBF-FD (models/)"]
    fem["Motor FEM Externo Libre de PyTorch (fem/: Gmsh + DolfinX)"]
    core_torch["Capa 1B: Entrenamiento, Dispositivos, Transferencia y Artefactos (core/)"]
    core_geom["Capa 1A: Geometría, Campos y Esquema JSON 100% Libre de PyTorch (core/)"]

    ui --> viz
    ui --> models
    ui --> fem
    viz --> core_geom
    models --> core_torch
    core_torch --> core_geom
    fem --> core_geom
```

## Estructura de Directorios

| Ruta | Responsabilidad | Dependencia de PyTorch |
| :--- | :--- | :--- |
| `core/expressions.py`, `fields.py`, `shapes.py`, `schema.py`, `problem.py`, `manifest.py` | Árbol AST de expresiones, campos heterogéneos (`const`, `expr`, `piecewise`, `table` 1D/2D, `layers`, `patch`), geometrías exactas (`Shape2D.area()`), escalas de Fourier, deduplicación de `level_sets` (`_build_level_set_specs`), `coordinates_global_batched` y muestreo log-radial `ro/ri > 4.0` | **Ninguna** en tiempo de importación |
| `core/device.py`, `parallel.py`, `physics.py`, `base_model.py`, `attention.py`, `objective.py` | Backends hardware, `ParallelRunner` resiliente (`spawn`, `max_retries`, `BrokenProcessPool`, `_disable_intra_case_if_unset`, promoción adaptativa `adam_early_switched`), operadores autograd, `BasePINNModel` + `batched_mlp_forward` (`torch.bmm`) + `compiled_bmm_scope`, `ModelRegistry`, `PhysicsObjective` (batching global, `_surf_slices` preordenado, `compute_and_backward_parallel`, streams CUDA duales, caché `ConstantField`, `interface_flux`, escalado diferenciable `source_scale` para modo inverso) | Sí (`torch`) |
| `core/artifact.py`, `transfer.py`, `evaluation.py`, `ranking.py`, `trainer.py`, `parametric_trainer.py`, `ampacity.py` | Formato único `pinn-v4-artifact-1` (`final_dtype`), `WeightTransfer`, `FunctionalTransfer` (con `sample_multiscale_region_points`), `ChainedPINN` (módulo compuesto con `source_model` + `target_model`, propagación de flujo mixto $\mathbf{q}$ e inicialización residual escalada), auditoría energética unilateral (`PhysicsAuditor` fuera de `phi=0`), ranking multicriterio unificado (`RankingConfig`, `score_run_record`, `aggregate_stage_ranking` y compuerta `STRICT`), `PINNTrainer` y `ParametricPINNTrainer` (precisión mixta `lbfgs_dtype="float64"`, `_cpu_thread_scope`, `ThreadPoolExecutor` intra-caso, `compute_and_backward_parallel`, remuestreo focalizado, *checkpoints* atómicos), cálculo de ampacidad directa (`solve_with_pinn`, `solve_with_fem`), inversa (`solve_inverse_pinn`) y paramétrica (`04A_`) | Sí (`torch`) excepto `ranking.py` |
| `models/baseline.py`, `cusp.py`, `dcsnn.py`, `fbpinn.py`, `exact.py`, `parametric.py`, `rbf_init.py`, `deepxde_adapter.py` | Subclases concretas registradas sobre `ModelRegistry` (evaluación `torch.bmm` en `M1`, `M2`, `FBPINN`; `trench_zoom` aditivo multinivel en `FBPINN`; desacople multicable regularizado $\ge 1$ en `CUSPR`; imposición analítica Dirichlet/Neumann/Robin; soporte `M1_EXACT` multi-estrato con imágenes Carslaw–Jaeger + cúspides 2D localizadas; modelos paramétricos generales ($n_{\text{params}} \ge 0$) `ParametricCurrentWrapper`, `ParametricDirectPINN`, `ParametricProblemBridge`, `PurePDEParametricM0R`, `PurePDEBridge`, `HybridNoIECParametricM0R` y `PhysicsResidualParametricM0R` en `parametric.py`) | Sí |
| `fem/ufl_backend.py`, `mesh_resolution.py`, `worker.py`, `runner.py` | Traductor simbólico UFL, trabajador P2 Gmsh/DolfinX y lanzador WSL2/nativo/Docker | `worker.py` **libre de PyTorch** |
| `visualization/grids.py`, `plots.py`, `geometry_editor.py` | Muestreo regular/cortes, Plotly interactivo, Matplotlib estático y constructor fluido JSON | **Independiente** del entrenamiento |
| `frontend/state.py`, `frontend/app.py`, `frontend/views/*.py` | `WorkspaceStore` compartido y vistas multipágina Streamlit | No requiere ejecución para importar `state.py` |
| `cases/benchmarks/`, `cases/thesis_curated/` | 12 casos benchmark verificables + 17 casos curados de cables subterráneos | JSON puro autocontenido |

## Cómo Agregar un Nuevo Modelo PINN

1. Cree una clase en `src/pinn_thermal/models/` heredando de `BasePINNModel`.
2. Defina los bloques de red dentro de `self.networks` (`nn.ModuleList`) e implemente `field(self, region, xy) -> (T, q_opcional)`.
3. Si utiliza subredes con estructura propia, sobrescriba `subnetwork_map(self)` para habilitar automáticamente `WeightTransfer` y proyección `readout`.
4. Decore la clase con `@ModelRegistry.register("NOMBRE", ModelMetadata(...))`. Automáticamente quedará visible en CLI, Jupyter y Streamlit.

Para los detalles matemáticos y de auditoría de cada implementación PINN consulte [`docs/detalle_tecnico_implementaciones_pinn.md`](detalle_tecnico_implementaciones_pinn.md), para el criterio unificado de evaluación y ranking multicriterio consulte [`docs/criterio_ranking_multicriterio.md`](criterio_ranking_multicriterio.md), y para la arquitectura completa de paralelización multi-caso y aceleración intra-caso en 3 niveles consulte [`docs/estrategia_paralelizacion.md`](estrategia_paralelizacion.md).
