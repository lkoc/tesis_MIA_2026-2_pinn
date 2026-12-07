# Aceleración Transparente de Hardware y Paralelismo

## 1. Cambio Transparente de Hardware (`DeviceManager`)

`PINN_V4` nunca fija llamadas específicas a un único fabricante (sin `.cuda()` rígidos en el código). Toda selección de dispositivo y precisión pasa por `pinn_thermal.core.device.DeviceManager`:

| Backend PyTorch instalado | Resolución `device="auto"` | Ejemplo de instalación PyTorch externa |
| :--- | :--- | :--- |
| NVIDIA GPU | `cuda:0` | `pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| AMD GPU | `cuda:0` (ROCm HIP) | `pip install torch --index-url https://download.pytorch.org/whl/rocm6.2` |
| Intel Arc / Iris Xe | `xpu:0` | Paquete PyTorch XPU / IPEX estándar |
| Huawei Ascend NPU | `npu:0` | `torch_npu` |
| Apple Silicon | `mps` | `pip install torch` en macOS arm64 |
| DirectML | `privateuseone:0` | `torch-directml` |
| CPU multipropósito | `cpu` | Cualquier compilación de `torch` |

En este proyecto basta con sustituir la rueda (*wheel*) de `torch` correspondiente al acelerador del equipo y utilizar `device="auto"` (o indicar explícitamente `--device xpu`, `--device cuda:0`, etc.).

### Política de Precisión Numérica (`float32` vs `float64`) y Parche Nativo XPU
Algunos aceleradores (como ciertas GPUs integradas Intel XPU o MPS) no admiten operaciones completas en doble precisión (`float64`). `DeviceManager.resolve_dtype()` ejecuta una prueba real sobre el acelerador seleccionado; si `float64` no es soportado y `allow_fallback=True`, emite una advertencia informativa y degrada limpiamente a `float32` sin abortar la corrida.

Adicionalmente, cuando Intel XPU está disponible, `DeviceManager.patch_xpu_ops()` reemplaza automáticamente `torch.Tensor.dot` y `torch.dot` para tensores 1D en XPU mediante `torch.sum(a * b)` (kernel nativo XPU), eliminando los fallbacks `aten::dot` a CPU durante `torch.optim.LBFGS`.

---

## 2. Ejecución Paralela Multi-Proceso (`ParallelRunner`)

Para campañas con múltiples casos JSON, múltiples semillas o comparaciones entre arquitecturas (`M1`, `CUSPR`, `M0R`, `M2`, `M1_EXACT`), el módulo [`parallel.py`](../src/pinn_thermal/core/parallel.py) provee `ParallelRunner` (`run()` y `run_adaptive()`):

- Utiliza `concurrent.futures.ProcessPoolExecutor` con contexto **`spawn`** seguro tanto en Windows como en Linux/macOS (`_ensure_spawn_pythonpath()`).
- En modo **CPU**, divide equitativamente los hilos intra-operador (`cpu_threads = max(1, total_cpus // workers)` vía `_worker_thread_env` y `DeviceManager.configure_threads`) e inyecta automáticamente `intra_case_workers=1` (`_disable_intra_case_if_unset`) cuando `workers > 1` para evitar sobre-suscripción anidada entre procesos e hilos. Si solo queda 1 tarea pendiente (`workers == 1`), reactiva la aceleración intra-caso automáticamente.
- En modo **multi-GPU/multi-XPU**, distribuye las tareas por turno rotatorio (*round-robin*) asignando un índice de dispositivo distinto a cada trabajador (`distribute_devices=True`).
- Incluye resiliencia ante fallos: `max_retries=1` para reencolar excepciones transitorias, recuperación automática ante `BrokenProcessPool` (reduce `workers = max(1, workers // 2)` y reintenta las tareas pendientes), limpieza determinista (`_terminate_pool_processes()`) y monitor en vivo (`progress.json`).

```python
from pinn_thermal.core.parallel import ParallelRunner, RunTask

tasks = [
    RunTask("xlpe_m1", "xlpe_discrete_layers", "M1", "salidas/xlpe_m1"),
    RunTask("xlpe_cuspr", "xlpe_discrete_layers", "CUSPR", "salidas/xlpe_cuspr"),
    RunTask("xlpe_exact", "xlpe_discrete_layers", "M1_EXACT", "salidas/xlpe_exact"),
]
results = ParallelRunner(max_workers=2, max_retries=1).run(tasks)
```

---

## 3. Aceleración Intra-Caso en 3 Niveles (Caso Único y Base Compartida)

Cuando se resuelve un solo caso (`USE_PARALLEL = False`, `max_workers = 1` o `PINNTrainer.train(...)` directo), el núcleo aplica tres niveles complementarios en [`trainer.py`](../src/pinn_thermal/core/trainer.py), [`objective.py`](../src/pinn_thermal/core/objective.py), [`base_model.py`](../src/pinn_thermal/core/base_model.py), [`fbpinn.py`](../src/pinn_thermal/models/fbpinn.py) y [`baseline.py`](../src/pinn_thermal/models/baseline.py):

1. **Nivel 1 — Concurrencia intra-caso en CPU y calibración OpenMP/BLAS (`intra_case_workers="auto"`)**:
   - `_cpu_thread_scope()` fija temporalmente `torch.set_num_threads(1)` en CPU para evitar la contención OpenMP en MLPs pequeños (`width <= 64`) y paraleliza regiones, interfaces/fronteras, pasos de Adam, `closure()` de L-BFGS y remuestreo focalizado (`resample()`) en un `ThreadPoolExecutor` persistente.
   - Usa empaquetado LPT con `.backward()` paralelo cuando los parámetros por región son disjuntos (`M1`, `M2`, `FBPINN`) o `torch.autograd.grad` local por bloques/rebanadas cuando existen parámetros compartidos (`M0`, `M0R`, `CUSP`, `CUSPR`, `DCSNN`, `M1_EXACT`, `CUSP_EXACT`), con paridad exacta `< 1e-10` en `float64`.
   - **Nota**: al usar `USE_PARALLEL = True` (`workers > 1`), este nivel se desactiva automáticamente (`intra_case_workers = 1`) por proceso, mientras los Niveles 2 y 3 siguen completamente activos.
2. **Nivel 2 — Vectorización estructural (siempre activo en CPU y GPU, tanto en `USE_PARALLEL=True` como `False`)**:
   - `_rebuild_surface_cache()` preordena `_surf_xy` por región en `_surf_slices` (elimina hasta 55 sincronizaciones `bool(torch.any(mask))` GPU→CPU por paso en `kim_*`).
   - `batched_mlp_forward()` (`torch.bmm`) agrupa ventanas de `FBPINN` y regiones homogéneas de `M1`/`M2` sin alterar las claves de `state_dict`.
3. **Nivel 3 — Aceleración CUDA nativa (siempre activo en CUDA)**:
   - `use_cuda_streams=True` solapa el grafo de derivadas de 2.º orden del interior con las superficies/energía mediante dos `torch.cuda.Stream`.
   - `compile_model="auto"` activa `torch.compile` sobre `_bmm_mlp_core` (`compiled_bmm_scope`) solo en CUDA Linux con Triton y `adam_steps >= 500`, sin prefijos `_orig_mod.`.
4. **`DivergenceGuard` sin cuellos de botella GPU↔CPU y `AdamStagnationSwitch`**: paciencia configurable (`patience=3`), `check_every_adam="auto"` (`50` en CPU, `None` en GPU), `check_every_lbfgs=None`, reducción única en `check_gradients()`, y transición condicional **Adam → L-BFGS** ante estancamiento (`adam_early_switch` con `patience=5`, criterio adicional e independiente de `RELAXED_CRITERIA` que solo se evalúa en pasos `is_log_step`).

> **Reporte técnico completo:** para diagramas Mermaid, detalles de rutas A/B, interacción completa `USE_PARALLEL=True` vs. `USE_PARALLEL=False`, benchmarks medidos (hasta `3.50×` en `kim_2024_thermal_original:M1` y `4.46×` en L-BFGS) y referencia exhaustiva de parámetros, consulte [`docs/estrategia_paralelizacion.md`](estrategia_paralelizacion.md).
