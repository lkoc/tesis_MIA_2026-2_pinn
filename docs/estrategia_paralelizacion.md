# Estrategia Integral de Paralelización y Aceleración en `PINN_V4`

Este documento detalla la arquitectura de paralelismo y aceleración implementada en `PINN_V4` (`pinn_thermal`) para dos escenarios complementarios de ejecución:

1. **Eje Inter-Caso (Multi-Proceso)**: ejecución simultánea de campañas con múltiples casos JSON, arquitecturas y semillas mediante `ParallelRunner` (`USE_PARALLEL = True`, `max_workers > 1`).
2. **Eje Intra-Caso (Paso Único / Un Solo Caso)**: aceleración interna de un entrenamiento individual (`USE_PARALLEL = False`, `max_workers = 1` o llamada directa a `PINNTrainer.train(...)`) mediante tres niveles ortogonales en CPU y GPU.

Ambos ejes se diseñaron para **coexistir sin conflicto ni sobre-suscripción**, garantizando equivalencia matemática exacta frente a la referencia secuencial (`< 1e-10` en `float64`).

---

## 1. Resumen Ejecutivo y Matriz Rápida

| Eje / Escenario | Mecanismo Principal | Niveles Activos | Objetivo Técnico |
| :--- | :--- | :--- | :--- |
| **`USE_PARALLEL = True` (`CPU`, `workers > 1`)** | `ParallelRunner` (`ProcessPoolExecutor` en modo `spawn`) | **Inter-caso** + **Nivel 2** (`_surf_slices`, `torch.bmm`); **Nivel 1 desactivado** (`intra_case_workers = 1`) | Maximizar throughput global de campaña repartiendo casos entre procesos sin saturar OpenMP/BLAS |
| **`USE_PARALLEL = True` (`GPU` / `Multi-GPU`)** | `ParallelRunner` con asignación *round-robin* de GPU/XPU | **Inter-caso** + **Nivel 2** + **Nivel 3** (`torch.cuda.Stream`, `torch.compile` selectivo) | Ocupar todas las GPUs/XPUs disponibles y solapar interior vs. interfaces |
| **`USE_PARALLEL = False` (`CPU`, caso único)** | `PINNTrainer` + `ThreadPoolExecutor` persistente | **Nivel 1** + **Nivel 2** (`_surf_slices`, `torch.bmm`) | Acelerar un solo entrenamiento CPU eliminando barreras OpenMP en MLPs pequeños |
| **`USE_PARALLEL = False` (`GPU`, caso único)** | `PINNTrainer` en acelerador (`cuda` / `xpu`) | **Nivel 2** + **Nivel 3** (`torch.cuda.Stream`, `torch.compile` selectivo); **Nivel 1 en `1`** | Evitar sincronizaciones GPU→CPU innecesarias y solapar kernels en GPU |

---

## 2. Diagrama de Flujo de Decisión en Tiempo de Ejecución

```mermaid
flowchart TD
    A["Inicio de ejecución (Campaña o Caso Único)"] --> B{"Usa ParallelRunner con workers > 1?"}
    B -- "Sí (USE_PARALLEL = True)" --> C["ProcessPoolExecutor en modo spawn"]
    C --> D["Reparto CPU: cpu_threads = max(1, cpus // workers)"]
    C --> E["Multi-GPU/XPU: round-robin cuda:i / xpu:i"]
    C --> F["Inyecta intra_case_workers = 1 si no fue fijado"]
    F --> G{"Dispositivo del trabajador"}

    B -- "No (USE_PARALLEL = False o ultima tarea workers == 1)" --> H["Ejecución en proceso actual (PINNTrainer.train)"]
    H --> I{"Dispositivo resuelto por DeviceManager"}

    I -- "CPU" --> J["Nivel 1: torch.set_num_threads(1) + ThreadPoolExecutor"]
    J --> K["Ruta A (M1/M2/FBPINN): LPT backward paralelo + hilo superficies"]
    J --> L["Ruta B (M0/CUSP/EXACT): chunks autograd.grad + hilo superficies"]
    K --> M["Nivel 2: _surf_slices + torch.bmm en FBPINN/M1/M2"]
    L --> M

    G -- "CPU" --> M
    G -- "CUDA / XPU" --> N["Nivel 2: _surf_slices + torch.bmm"]
    I -- "CUDA / XPU" --> N
    N --> O{"Es backend CUDA?"}
    O -- "Sí" --> P["Nivel 3a: Dual torch.cuda.Stream (interior || superficies)"]
    P --> Q["Nivel 3b: compiled_bmm_scope (Linux CUDA + Triton + adam >= 500)"]
    O -- "No (XPU)" --> R["Parche nativo aten::dot en XPU (patch_xpu_ops)"]
```

---

## 3. Eje 1: Paralelismo Multi-Caso (`ParallelRunner`)

Implementado en [`src/pinn_thermal/core/parallel.py`](../src/pinn_thermal/core/parallel.py), `ParallelRunner` orquesta lotes de `RunTask` (`run()` / `run_batch()`) y cadenas adaptativas `AdaptiveRunTask` (`run_adaptive()` para bloques reanudables `adam_i -> lbfgs_j`).

### 3.1 Mecanismos de Aislamiento y Despacho
- **Contexto `spawn` multiplataforma**: utiliza `multiprocessing.get_context("spawn")` en `ProcessPoolExecutor`, evitando corrupción de estados CUDA/OpenMP heredados por `fork` en Linux y garantizando compatibilidad nativa en Windows y macOS. Invoca `_ensure_spawn_pythonpath()` para que cada subproceso encuentre el paquete `pinn_thermal`.
- **Calibración de hilos CPU por proceso**: calcula `cpu_threads = max(1, total_cpus // workers)` y configura variables de entorno antes de arrancar el pool mediante `_worker_thread_env(cpu_threads)` (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`), complementado con `DeviceManager.configure_threads(cpu_threads)` dentro de cada trabajador.
- **Distribución multi-GPU / multi-XPU (`distribute_devices=True`)**: cuando la tarea solicita `device="auto"` o `"gpu"` y hay múltiples aceleradores, `_assign_task_device()` asigna `cuda:{worker_index % count}` o `xpu:{worker_index % count}` en turno rotatorio (*round-robin*).
- **Monitor de avance en vivo (`_LiveProgressDisplay`)**: cuando `show_progress=True`, inspecciona periódicamente los archivos `progress.json` emitidos atómicamente por cada trabajador y actualiza una barra HTML/consola con pasos ejecutados, fase (`adam` / `lbfgs`), pérdida actual y ETA.

### 3.2 Protección contra Sobre-Suscripción Anidada (`_disable_intra_case_if_unset`)
Cuando `workers > 1`, antes de enviar cada `RunTask` o `AdaptiveRunTask` al pool, `ParallelRunner` ejecuta `_disable_intra_case_if_unset()`:
- Invoca `kwargs.setdefault("intra_case_workers", 1)`.
- **Objetivo**: si se lanzaran `W = 4` procesos simultáneos y cada uno abriera `K = 6` hilos internos del Nivel 1, competirían `24` hilos activos por los núcleos físicos, degradando caché L1/L2 y planificación del SO. Con `intra_case_workers = 1`, la concurrencia ocurre limpiamente a nivel de proceso (`W` casos en paralelo) y se respeta cualquier *override* explícito si el usuario fijó `intra_case_workers` manualmente.
- **Caso favorable de última tarea**: cuando `max_workers == 1` o cuando tras recuperarse solo queda `len(pending) == 1` tarea en la cola, el bucle de `ParallelRunner` entra en la rama secuencial (`if workers == 1:`), donde **no** se llama a `_disable_intra_case_if_unset()`, activando automáticamente el Nivel 1 para aprovechar todos los núcleos disponibles en la tarea restante.

### 3.3 Resiliencia y Recuperación ante Fallos
- **Reintento automático (`max_retries=1`)**: si una tarea lanza una excepción transitoria dentro del trabajador, se marca como `retry_1` y se reencola sin abortar el resto de la campaña.
- **Recuperación ante `BrokenProcessPool`**: si un subproceso muere inesperadamente a nivel de SO, `ParallelRunner` termina limpiamente los procesos restantes con `_terminate_pool_processes(pool)`, reduce a la mitad la concurrencia (`workers = max(1, workers // 2)`) y reencola únicamente las tareas pendientes que no terminaron.
- **Recomendación práctica de `MAX_WORKERS` en CPU**: en arquitecturas MLP pequeñas (`width <= 64`), asignar demasiados hilos OpenMP por proceso penaliza la velocidad por barreras de sincronización (ver Sección 7.1). En CPUs de 12–16 hilos lógicos, elegir `MAX_WORKERS` cercano al número de núcleos físicos (p. ej. `6`–`7`, lo que asigna `1`–`2` hilos por proceso) maximiza el rendimiento agregado de campaña.

---

## 4. Eje 2: Aceleración Intra-Caso en 3 Niveles (`USE_PARALLEL = False` / Caso Único)

Cuando se entrena un solo caso (`PINNTrainer.train(...)` directo, cuadernos con `USE_PARALLEL = False` o `ParallelRunner(max_workers=1)`), la paralelización entre casos no aplica. Para acelerar la solución interna de un único problema PINN, el motor aplica tres niveles complementarios en `trainer.py`, `objective.py`, `base_model.py`, `fbpinn.py` y `baseline.py`.

### 4.1 Nivel 1 — Concurrencia Intra-Caso en CPU y Calibración OpenMP/BLAS
Implementado en [`src/pinn_thermal/core/trainer.py`](../src/pinn_thermal/core/trainer.py) y [`src/pinn_thermal/core/objective.py`](../src/pinn_thermal/core/objective.py):

1. **Resolución automática (`_resolve_intra_case_workers`)**:
   - Con `intra_case_workers="auto"` en CPU: activa `min(6, max(1, (os.cpu_count() or 2) // 2))` trabajadores siempre que `n_int_pts >= 256` o `len(problem.regions) >= 2`.
   - En GPU/XPU o problemas triviales de 1 región con muy pocos puntos, devuelve `1` para no introducir sobrecarga de hilos Python sobre colas asíncronas de acelerador.
2. **Calibración OpenMP (`_cpu_thread_scope`)**:
   - En CPU, si `n_intra > 1` o si se usa `"auto"` con `width <= 64` y `torch.get_num_threads() > 2`, reduce temporalmente los hilos intra-operador BLAS/OpenMP a `torch.set_num_threads(1)` durante el entrenamiento y restaura el valor original en el bloque `finally`.
   - **Por qué funciona**: los MLPs de las PINN térmicas tienen anchos moderados (`width` entre 24 y 64). Para matrices `N × 32`, el costo de sincronizar barreras OpenMP de 7+ hilos en cada `tanh` y `matmul` supera al cómputo aritmético útil. Fijar `1` hilo OpenMP por tarea y paralelizar **por regiones/superficies en Python/C++** (PyTorch libera el GIL en los kernels C++) escala mucho mejor.
3. **Ejecutor persistente y cobertura de fases**:
   - `PINNTrainer` crea un único `ThreadPoolExecutor(max_workers=n_intra + 1)` persistente para todo el ciclo de vida de `train()`.
   - `PhysicsObjective.compute_and_backward_parallel(executor, n_workers)` se ejecuta tanto en cada paso de **Adam** como dentro del `closure()` de **L-BFGS** (`strong_wolfe`).
   - Además, el remuestreo adaptativo focalizado (`PhysicsObjective.resample(..., focused=True)`) distribuye el cálculo `_focused_points` de las distintas regiones en paralelo usando el mismo `executor`.
4. **Dos rutas exactas de diferenciación automática según estructura de parámetros**:
   - **Ruta A — Subredes disjuntas (`_disjoint_region_params = True`: `M1`, `M2`, `FBPINN`)**:
     - Las regiones se agrupan mediante empaquetado balanceado *LPT (Longest-Processing-Time)* ponderado por número de puntos.
     - `k` hilos ejecutan simultáneamente `forward + derivadas 2.º orden + backward()` sobre su subconjunto de regiones; dado que cada región tiene sus propios `nn.Linear` en `self.networks`, los `.grad` no colisionan entre hilos.
     - Simultáneamente, `1` hilo dedicado evalúa las ramas de superficies (`_eval_surface_branch`: interfaz $T$, flujo normal $q_n$, fronteras exteriores y balance energético) y acumula sus gradientes en el hilo principal mediante `surf_total_weighted.backward()`.
   - **Ruta B — Parámetros compartidos, modelos globales, exactos o de 1 sola región (`M0`, `M0R`, `CUSP`, `CUSPR`, `DCSNN`, `M1_EXACT`, `CUSP_EXACT`, etc.)**:
     - Reparte el trabajo por bloques de regiones (o divide el dominio en rebanadas espaciales si solo hay `1` región) más el hilo paralelo de superficies.
     - Cada hilo calcula gradientes locales con `torch.autograd.grad(branch_loss, active_params, allow_unused=True)` (en lugar de `.backward()` compartido) y el hilo principal suma exactamente los tensores de gradiente resultantes en `p.grad`, garantizando ausencia total de condiciones de carrera (*race conditions*) y paridad numérica exacta.

### 4.2 Nivel 2 — Vectorización Estructural (CPU y GPU — Siempre Activo)
Este nivel modifica cómo se indexan y evalúan los tensores dentro de cada paso, acelerando **tanto CPU como GPU** y **tanto `USE_PARALLEL=False` como `USE_PARALLEL=True`**:

1. **Caché preordenada de superficies (`PhysicsObjective._rebuild_surface_cache`)**:
   - Antes de la optimización, al inicializar puntos o remuestrear, ordena `_surf_xy` por `region_id` generando `_surf_xy_sorted`, `_surf_rids_sorted`, `_surf_slices` (pares `[start, end)` contiguos en Python) y `_surf_inv_perm` para restaurar el orden original sin copiar máscaras booleanas.
   - **Impacto**: en casos multiregión como `kim_2024_thermal_original` (55 regiones), el esquema previo ejecutaba `bool(torch.any(mask))` 55 veces por paso para filtrar puntos por región — lo que forzaba 55 sincronizaciones bloqueantes GPU→CPU por iteración. Con `_surf_slices`, la indexación pasa a ser puro *slicing* de memoria contigua (`O(1)` y cero sincronizaciones).
2. **Evaluación MLP por lotes con `torch.bmm` (`src/pinn_thermal/core/base_model.py`)**:
   - Funciones centrales: `can_batch_mlps`, `_bmm_mlp_core`, `batched_mlp_forward`.
   - Agrupa redes homogéneas (misma profundidad, ancho, función de activación y capa `nn.Linear`) apilando sus pesos `[B, out_dim, in_dim]` y sesgos `[B, 1, out_dim]`, ejecutando `torch.bmm` en una única operación vectorial por capa en lugar de un bucle Python sobre `B` subredes pequeñas.
   - **Preservación total de artefactos**: los pesos siguen residiendo en los `nn.Linear` originales de cada subred; no cambia ninguna clave del `state_dict`, asegurando compatibilidad 100 % con `resume_from`, `WeightTransfer` y `SolutionArtifact`.
   - **Integración en modelos (`models/fbpinn.py` y `models/baseline.py`)**:
     - `FBPINN`: evalúa todas las ventanas rectangulares/anulares de cada región en una sola pasada `torch.bmm`.
     - `M1SubdomainPINN` y `M2MixedFluxPINN`: `_OffsetMLPModel._batched_raw_by_slice` y `field_batched` agrupan automáticamente regiones por firma `(in_features, out_features)`. En `kim_2024_thermal_original`, 54 de las 55 regiones tienen idéntico tamaño de lote interior y se fusionan sin relleno (*zero-padding*).

### 4.3 Nivel 3 — Aceleración Nativa en GPU CUDA (Siempre Activo en CUDA)
Implementado en [`src/pinn_thermal/core/objective.py`](../src/pinn_thermal/core/objective.py), [`src/pinn_thermal/core/base_model.py`](../src/pinn_thermal/core/base_model.py) y [`src/pinn_thermal/core/trainer.py`](../src/pinn_thermal/core/trainer.py):

1. **Solapamiento mediante flujos CUDA duales (`use_cuda_streams=True`)**:
   - En GPU CUDA, `PhysicsObjective.__call__()` instancia dos flujos independientes (`_stream_int` y `_stream_surf`).
   - El flujo del grafo interior (derivadas 2.º orden) y el flujo de superficies/energía (evaluación y derivadas 1.º orden) se lanzan concurrentemente sincronizando dependencias mediante `wait_stream()` y protegiendo la vida útil de los tensores en caché con `record_stream()`.
2. **Compilación JIT selectiva (`compile_model="auto"`)**:
   - El gestor de contexto `compiled_bmm_scope()` envuelve únicamente la función matemática pura `_bmm_mlp_core` con `torch.compile(..., mode="default")`.
   - En modo `"auto"`, se activa solo si se cumplen las 4 condiciones: `device.type == "cuda"`, `sys.platform != "win32"` (Linux), `adam_steps >= 500` (amortiza el tiempo de compilación inicial) y presencia de `triton`.
   - Si no se cumplen o falla la compilación en el entorno destino, hace *fallback* silencioso a ejecución eager sin prefijos `_orig_mod.` en el `state_dict`.

---

## 5. Qué Ocurre Cuando `USE_PARALLEL = True` vs. `USE_PARALLEL = False`

Cuando en los cuadernos (o al usar `ParallelRunner`) se activa `USE_PARALLEL = True`, **todo el flujo multi-proceso sigue funcionando con normalidad y con mayor velocidad neta**, sin que ocurra choque entre paralelismo de procesos y paralelismo de hilos:

| Componente / Nivel | `USE_PARALLEL = True` (CPU, `workers > 1`) | `USE_PARALLEL = True` (GPU / Multi-GPU) | `USE_PARALLEL = False` (CPU, caso único) | `USE_PARALLEL = False` (GPU, caso único) |
| :--- | :--- | :--- | :--- | :--- |
| **`ParallelRunner` (`ProcessPoolExecutor` `spawn`)** | **Activo** (reparte casos entre procesos + `max_retries=1` + `BrokenProcessPool` recovery) | **Activo** (distribuye casos *round-robin* entre GPUs/XPUs) | Inactivo (solo 1 proceso) | Inactivo (solo 1 proceso) |
| **Nivel 1 (`intra_case_workers`, `_cpu_thread_scope`, `ThreadPoolExecutor`)** | **Desactivado automáticamente** (`intra_case_workers = 1` vía `_disable_intra_case_if_unset`) mientras `workers > 1`. Se reactiva solo si queda 1 tarea pendiente (`workers == 1`) | Inactivo (`1` trabajador por diseño en GPU) | **Activo automáticamente** (`"auto"`, hasta `min(6, cpus // 2)` hilos + `torch.set_num_threads(1)`) | Inactivo (`1` trabajador en GPU) |
| **Nivel 2a (`_surf_xy_sorted` + `_surf_slices`)** | **Activo** en cada proceso trabajador | **Activo** en cada proceso trabajador | **Activo** | **Activo** |
| **Nivel 2b (`torch.bmm` en `FBPINN`, `M1`, `M2`)** | **Activo** en cada proceso trabajador | **Activo** en cada proceso trabajador | **Activo** | **Activo** |
| **Nivel 3a (`use_cuda_streams`)** | No aplica (CPU) | **Activo** en cada proceso CUDA | No aplica (CPU) | **Activo** en CUDA |
| **Nivel 3b (`compile_model="auto"`)** | No aplica (CPU) | **Activo** en Linux CUDA con Triton (`adam_steps >= 500`) | No aplica (CPU) | **Activo** en Linux CUDA con Triton (`adam_steps >= 500`) |
| **`DivergenceGuard` sin cuello de botella** | **Activo** (`patience=3`, `check_every_adam=50` CPU) | **Activo** (`patience=3`, `check_every_adam=None` GPU) | **Activo** (`patience=3`, `check_every_adam=50` CPU) | **Activo** (`patience=3`, `check_every_adam=None` GPU) |

> **Nota sobre `cpu_threads` en `ParallelRunner` (`USE_PARALLEL = True`)**: cuando `ParallelRunner` lanza `W` procesos en CPU, fija `intra_case_workers = 1` (no `"auto"`) y asigna `cpu_threads = max(1, total_cpus // W)` mediante `DeviceManager.configure_threads`. Como el parámetro deja de ser `"auto"`, `_cpu_thread_scope` respeta exactamente esa asignación. Si se busca máximo rendimiento por lote en una máquina de ~14 hilos lógicos ejecutando MLPs pequeños (`width <= 64`), usar `MAX_WORKERS = 6` o `7` mantiene `cpu_threads` en `1–2` y aprovecha tanto la concurrencia entre procesos como la baja sobrecarga OpenMP.

---

## 6. Optimización de `DivergenceGuard` y Transición Condicional Adam → L-BFGS (`AdamStagnationSwitch`)

### 6.1 `DivergenceGuard` sin Cuellos de Botella GPU↔CPU

La detección temprana de divergencia en [`src/pinn_thermal/core/trainer.py`](../src/pinn_thermal/core/trainer.py) se optimizó para evitar falsos abortos y transferencias dispositivo→host innecesarias en GPU:

- **Paciencia configurable (`patience=3`)**: permite controlar el número de verificaciones consecutivas anómalas antes de abortar (`patience_max_loss`, `patience_explosion`, `lbfgs_explosion_patience`), tolerando picos transitorios (como los que ocurren inmediatamente después de un remuestreo focalizado). Las pérdidas o gradientes no finitos (`NaN`/`Inf`) siguen provocando aborto inmediato (`patience=1` implícito).
- **Frecuencia adaptativa según dispositivo (`resolve_check_every(device_type)`)**:
  - `check_every_adam="auto"` se resuelve a **`50`** en **CPU** (donde consultar un escalar de pérdida cuesta nanosegundos) y a **`None`** en **GPU/XPU** (donde solo se evalúa en los pasos `is_log_step` determinados por `log_every`, típicamente cada `100` pasos, evitando sincronizaciones GPU→CPU intermedias).
  - `check_every_lbfgs=None` en ambos dispositivos (verifica únicamente en los pasos registrados).
- **Reducción única en gradientes (`check_gradients`)**: en lugar de sincronizar cada tensor de gradiente por separado, apila las normas máximas de los parámetros activos en un único tensor GPU y realiza **una sola** transferencia dispositivo→host por verificación.
- **Eliminación de evaluaciones duplicadas post-L-BFGS**: al finalizar cada paso L-BFGS no registrado (`not is_log_step`), el entrenador evita lanzar una pasada `objective()` adicional solo para inspección de métricas cuando `check_every_lbfgs` es `None`.

### 6.2 Transición Condicional Adam → L-BFGS por Estancamiento (`AdamStagnationSwitch`)

Para no malgastar pasos de primer orden cuando Adam alcanza una meseta antes de agotar `adam_steps`, [`AdamStagnationSwitch`](../src/pinn_thermal/core/trainer.py) (`TrainConfig.adam_early_switch`) implementa un **criterio adicional e independiente** tanto de `DivergenceGuard` como de `RELAXED_CRITERIA`:

- **Cero sincronizaciones extra**: solo se evalúa en los pasos `is_log_step`, reutilizando `total_e_val` que ya fue transferido a CPU para registro.
- **Condición de disparo**: superado un calentamiento mínimo (`min_steps=200` en campaña completa / `60` en tutoriales o `demo_fast`), si durante **`patience=5`** evaluaciones `log_every` consecutivas la mejora relativa respecto a `best_loss` es menor que `min_rel_improve` (`1e-3` por defecto) y se respeta el tope opcional `max_loss`, interrumpe únicamente el bucle de Adam (conservando `status="completed"`), restaura `best["state"]` y pasa de inmediato a **L-BFGS**. Se reinicia automáticamente tras cada remuestreo focalizado (`notify_resample()`).
- **Independencia total en `ParallelRunner.run_adaptive()`**: en campañas adaptativas por bloques (`Etapa 03` y `Etapa 04A`), si un bloque `adam_i` dispara `adam_early_switch`, el orquestador corta los bloques Adam restantes y avanza directamente a `lbfgs_blocks` registrando `adam_early_switched=True` **sin alterar `relaxed_reached`** ni mezclar condiciones cruzadas con `RELAXED_CRITERIA`.

---

## 7. Validación Empírica: Benchmarks Medidos y Paridad Numérica

Las mediciones reales siguientes se ejecutaron en el equipo de desarrollo (**CPU de 14 hilos lógicos**, arquitectura `width=32, depth=3`, misma semilla e hiperparámetros).

### 7.1 Impacto de Hilos OpenMP en CPU para MLPs Pequeños (`aras_flat`, `FBPINN`)

| Configuración OpenMP (`torch.set_num_threads`) | Tiempo medio por paso | Observación |
| :--- | :--- | :--- |
| `threads = 1` | **`453.8 – 504.0 ms/paso`** | Sin contención ni barreras de sincronización |
| `threads = 7` | `1667.2 ms/paso` | **`3.3×` más lento** por overhead OpenMP sobre matrices pequeñas |

### 7.2 Comparativa *End-to-End* de los 3 Niveles (`CPU 14 hilos lógicos`)

| Caso y Modelo | Presupuesto | Referencia 7 hilos OpenMP | 1 hilo + Nivel 2 (`bmm`/`_surf_slices`) | **3 Niveles AUTO (Nivel 1 + Nivel 2)** | Aceleración vs. 7 hilos | Pérdida final `best_loss` (idéntica) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `kim_2024_thermal_original` (55 regiones) · `M1` | `15 Adam + 3 L-BFGS` | `36.94 s` (`12.70 s` Adam + `24.24 s` L-BFGS) | `16.75 s` | **`10.57 s`** (`5.14 s` Adam + `5.43 s` L-BFGS) | **`3.50×`** total (**`4.46×`** en L-BFGS) | `1.755e+02` |
| `aras_flat` (13 regiones) · `FBPINN` | `20 Adam + 3 L-BFGS` | `15.00 s` (`8.08 s` Adam + `6.91 s` L-BFGS) | `13.17 s` | **`7.82 s`** (`4.25 s` Adam + `3.57 s` L-BFGS) | **`1.92×`** total | `3.922e+01` |
| `cable_disk` (2 regiones) · `CUSPR` | `20 Adam + 3 L-BFGS` | `2.56 s` | `2.39 s` | **`1.54 s`** (`0.83 s` Adam + `0.70 s` L-BFGS) | **`1.67×`** total | `6.840e-01` |

### 7.3 Verificación de Paridad Matemática y Suite de Pruebas
- **Suite automatizada (`pytest`)**: **74 pruebas aprobadas** (`tests/test_models_registry.py`, `tests/test_tier5_adversarial.py`, `tests/test_device_and_parallel.py`).
- **Paridad `torch.bmm` (`test_bmm_field_batched_parity_float64`)**: diferencia máxima `< 1e-12` en `float64` respecto al lazo secuencial por subred.
- **Paridad de gradientes intra-caso (`test_intra_case_parallel_gradient_parity`)**: diferencia máxima `< 1e-10` en `float64` en pérdida y en todos los gradientes `p.grad` respecto a la ejecución secuencial para `M1`, `M2`, `FBPINN` (Ruta A), `M0`, `CUSPR`, `M1_EXACT` (Ruta B multiregión) y `mms_constant:M0` (Ruta B de 1 región).

---

## 8. Referencia Rápida de Configuración

### 8.1 Parámetros en `TrainConfig` (`src/pinn_thermal/core/trainer.py`)

| Parámetro | Valor por defecto | Descripción |
| :--- | :--- | :--- |
| `device` | `"auto"` | Selección transparente: `cuda:0`, `xpu:0`, `mps`, `npu:0`, `privateuseone:0` o `cpu`. |
| `dtype` | `"float32"` | Precisión base (`DeviceManager.resolve_dtype()` verifica soporte antes de ejecutar). |
| `intra_case_workers` | `"auto"` | Concurrencia Nivel 1 en CPU (`min(6, cpus // 2)` si procede; `1` en GPU/XPU o dentro de `ParallelRunner`). |
| `use_cuda_streams` | `True` | Habilita flujos CUDA duales (`_stream_int` \|\| `_stream_surf`) en GPUs NVIDIA/AMD. |
| `compile_model` | `"auto"` | Activa `torch.compile` sobre `_bmm_mlp_core` en CUDA Linux con Triton y `adam_steps >= 500`. |
| `divergence_stop` | `None` (opcional dict) | Configura `patience`, `check_every_adam="auto"` (`50` CPU / `None` GPU) y `check_every_lbfgs=None`. |
| `adam_early_switch` | `None` (opcional dict) | Transición condicional Adam → L-BFGS ante estancamiento (`enabled`, `patience=5`, `min_rel_improve=1e-3`, `min_steps`, `max_loss`), independiente de `DivergenceGuard` y `RELAXED_CRITERIA`. |

### 8.2 Parámetros en `ParallelRunner` (`src/pinn_thermal/core/parallel.py`)

| Parámetro | Valor por defecto | Descripción |
| :--- | :--- | :--- |
| `max_workers` | `min(4, cpus)` | Número máximo de procesos `spawn` simultáneos (`1` ejecuta secuencialmente con Nivel 1 activo). |
| `distribute_devices` | `True` | Asigna GPUs/XPUs distintas en *round-robin* cuando `device in ("auto", "gpu")`. |
| `max_retries` | `1` | Reintentos por tarea ante fallos transitorios antes de marcarla como `failed`. |

### 8.3 Variables Centralizadas en Celda 1 de los Cuadernos

| Variable | Significado |
| :--- | :--- |
| `USE_PARALLEL` | `True`: campaña multi-proceso en `ParallelRunner`; `False`: ejecución serial con los 3 niveles intra-caso activos. |
| `MAX_WORKERS` | Número de procesos paralelos cuando `USE_PARALLEL = True`. |
| `DEVICE` | `"cpu"`, `"auto"` o identificador explícito (`"cuda:0"`, `"xpu:0"`). |
| `OVERWRITE` | Sobrescribe artefactos existentes (`True`) o reanuda/omite corridas previas (`False`). |
| `RETRY_DIVERGED` | `True`: permite reintentar corridas marcadas previamente como `diverged` cuando `OVERWRITE = False`. |
| `DIVERGENCE_PATIENCE` | Verificaciones anómalas consecutivas toleradas antes de declarar divergencia (por defecto `3`). |
| `DIVERGENCE_CHECK_EVERY_ADAM` | Cadencia de inspección en Adam (`"auto"` -> `50` en CPU, `None` en GPU). |
| `DIVERGENCE_CHECK_EVERY_LBFGS` | Cadencia de inspección en L-BFGS (`None` -> solo en pasos `log_every`). |
| `ADAM_EARLY_SWITCH*` | Salto condicional Adam → L-BFGS tras `ADAM_SWITCH_PATIENCE=5` evaluaciones estancadas (criterio adicional independiente). |

### 8.4 Ejemplos en Python

```python
# 1) Entrenamiento de un solo caso con aceleración intra-caso automática (3 niveles)
from pinn_thermal.core.trainer import PINNTrainer, TrainConfig

cfg = TrainConfig(
    adam_steps=1500,
    lbfgs_steps=50,
    device="auto",
    intra_case_workers="auto",
    use_cuda_streams=True,
    compile_model="auto",
)
artifact = PINNTrainer(cfg).train("kim_2024_thermal_original", "M1", "salidas/kim_m1", overwrite=True)
```

```python
# 2) Campaña multi-caso con ParallelRunner (Nivel 1 desactivado por proceso; Nivel 2/3 activos)
from pinn_thermal.core.parallel import ParallelRunner, RunTask

tasks = [
    RunTask("xlpe_m1", "xlpe_discrete_layers", "M1", "salidas/xlpe_m1", config_kwargs={"device": "cpu"}),
    RunTask("xlpe_cuspr", "xlpe_discrete_layers", "CUSPR", "salidas/xlpe_cuspr", config_kwargs={"device": "cpu"}),
    RunTask("aras_fbpinn", "aras_flat", "FBPINN", "salidas/aras_fbpinn", config_kwargs={"device": "cpu"}),
]
results = ParallelRunner(max_workers=4, max_retries=1).run(tasks, show_progress=True)
```

```python
# 3) Control explícito de parámetros de aceleración intra-caso
cfg_manual = TrainConfig(
    adam_steps=2000,
    device="cpu",
    intra_case_workers=4,   # Fuerza 4 trabajadores + 1 hilo de superficies
    use_cuda_streams=False, # Desactiva streams CUDA explícitamente
    compile_model=False,    # Fuerza modo eager sin torch.compile
)
```

---

## 9. Extensión Paramétrica (`ParametricPINNTrainer`) y Fronteras MST

- **`ParametricPINNTrainer` (`src/pinn_thermal/core/parametric_trainer.py`)**: hereda el mismo esquema de aceleración intra-caso de Nivel 1 (`_resolve_intra_case_workers("auto")`, `_cpu_thread_scope`, `ThreadPoolExecutor` persistente y `compute_and_backward_parallel`), añade guardado atómico de *checkpoints* (`model_post_adam.pt` al concluir `NAdam`/`Adam` para recalibrar `lbfgs_steps` sin repetir el primer orden) y registra metadatos de cómputo mediante `host_hardware(cores_used=n_intra)`.
- **Ejecución paralela por fronteras MST (`01_cymcap_231kv_base_fem_y_m0r.ipynb`)**: los 420 casos del estudio externo se despachan en paralelo por nivel topológico del árbol de expansión mínima (`MST_PAR_WORKERS = 6` sobre `ParallelRunner` + `RunTask`), reutilizando resultados previos y evitando sobre-suscripción mediante `intra_case_workers = 1`.
