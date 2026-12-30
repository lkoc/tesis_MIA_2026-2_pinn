# Campaña Experimental Reproducible en Embudo — `PINN_V4`

Esta carpeta separada contiene los **6 cuadernos Jupyter** necesarios para reproducir, auditar y repetir íntegramente el flujo de campañas, *smoke tests*, cribado (*screening*) y clasificación aplicado en la versión `pinnV3`, pero ejecutado sobre el núcleo orientado a objetos de **`PINN_V4`** (`pinn_thermal`) con caché **FEniCSx P2 vía WSL2**.

> **Sustento metodológico para la tesis:** consulta [enfoque_metodologico_campana.md](./enfoque_metodologico_campana.md) para el documento metodológico completo de las Etapas `00`–`05` (diseño en embudo multifidelidad, auditoría MMS, independencia de malla FEM P2 con GCI, cribado dual, control multi-semilla, bloques adaptativos y citas académicas).
>
> **Validación del solver FEM interno (`00B_FEM_interno.ipynb`):** complementa la Etapa 0 comparando la implementación propia `PythonP2FEMSolver` (Lagrange $P_2$, cuadratura de Dunavant, Delaunay/Qhull, refinamiento adaptativo Kelly–Dörfler y SuperLU sobre `numpy`+`scipy`; Zienkiewicz et al., 2013; Dunavant, 1985; Barber et al., 1996; Kelly et al., 1983; Dörfler, 1996; Li, 2005; Virtanen et al., 2020) contra las referencias FEniCSx/Gmsh (Baratta et al., 2023; Geuzaine & Remacle, 2009) cacheadas en `fem_references/` (29 casos: mediana $|\Delta T_{\max}|=0{,}0192\;\mathrm{K}$, $\mathrm{NRMSE}=0{,}0794\,\%$, balance $0{,}0132\,\%$), midiendo por separado `mesh_time_s` y `solve_time_s` en `L2` y `L3`, e incluyendo un visualizador de mallas graduadas, refinamiento adaptativo y comparación espacial frente a `Gmsh OCC`.

## Flujo en Embudo (Reducción Progresiva de Modelos)

```mermaid
flowchart LR
    S0["00: Auditoría MMS y FEM WSL2 P2"] --> S1["01: Smoke de 10 Arquitecturas"]
    S1 --> S2["02: Screening Dual (with/no energy) y Poda Acotada"]
    S2 --> S3["03: Smoke Multicaso sobre Promovidos"]
    S3 --> S4["04: Campaña Adaptativa y Corridas Largas 8000+20"]
    S4 --> S5["05: Clasificación STRICT y Reporte Tesis"]
    S5 --> S6["06: Comparación Pareada IEC 60287 + IEC 60502-2 (OE3/OE4)"]
```

> **Criterio de Etapa 2 (`02_screening_seleccion_modelos_1200_50.ipynb`)**: evalúa todas las arquitecturas en dos pasadas (`with_energy` con `"energy": 100.0` y `no_energy` con `"energy": 0.0`) manteniendo activo `interface_flux=100.0`, con `divergence_stop` temprano, puntuación compuesta logarítmica `log1p` y compuerta de sanidad sobre `mms_sine` antes de promover hasta 5 modelos a las Etapas 3 y 4.

## Presupuestos por Modo de Ejecución (`RUN_MODE`)

Cada cuaderno declara al inicio la variable `RUN_MODE`:

| Parámetro | `"demo_fast"` (validación rápida) | `"full_campaign"` (tesis completa) |
| :--- | :--- | :--- |
| Casos evaluados en Etapas 0, 3, 4 | Subconjunto representativo (`2–4` casos) | Catálogo completo (`29` casos) |
| Modelos en Etapa 1 / 2 | Subconjunto base (`5–6` modelos) | Abanico completo (`10` arquitecturas) |
| Presupuesto Screening (Etapa 2) | `400 Adam + 15 L-BFGS` | `4000 Adam + 200 L-BFGS` |
| Semillas multi-corrida (Etapa 3 y 4A) | `(0,)` | `(0, 1, 2)` |
| Bloques Adaptativos (Etapa 4A) | `ADAM=(60, 60)`, `LBFGS=(10, 10)` | `ADAM=(500, 500, 500)`, `LBFGS=(50, 50, 50)` |
| Corrida Larga Profunda (Etapa 4B) | `120 Adam + 15 L-BFGS` | `8000 Adam + 100 L-BFGS` con `AccuracyStop` |

## Paralelismo y Selección de Dispositivo (`USE_PARALLEL`) y Controles de Celda 1

Los cuadernos de entrenamiento (`01` a `04`) centralizan y documentan sus parámetros clave en la **Celda 1** (pasos `Adam`/`L-BFGS`, `USE_PARALLEL`, `MAX_WORKERS`, `DEVICE`, `OVERWRITE`, `RETRY_DIVERGED`, `DIVERGENCE_PATIENCE`, `DIVERGENCE_CHECK_EVERY_ADAM`, `DIVERGENCE_CHECK_EVERY_LBFGS` y `ADAM_EARLY_SWITCH_*`):

- **`USE_PARALLEL = True` (predeterminado)**: fija automáticamente `DEVICE = "cpu"` y ejecuta las corridas en paralelo con `ParallelRunner` (contexto `spawn`, reparto `cpu_threads = max(1, cpus // workers)`, reintento `max_retries=1` y recuperación `BrokenProcessPool`). Para evitar sobre-suscripción, desactiva automáticamente el **Nivel 1** (`intra_case_workers = 1`) mientras `workers > 1` (reactivándolo si solo queda 1 tarea), mientras mantiene **100 % activos** el **Nivel 2** (`_surf_slices` preordenado + `torch.bmm` en `FBPINN`/`M1`/`M2`), el **Nivel 3** (en GPU) y `DivergenceGuard` sin cuellos de botella.
- **`USE_PARALLEL = False`**: fija `DEVICE = "auto"` y ejecuta secuencialmente en el acelerador detectado (GPU CUDA con dual *streams* / `torch.compile` selectivo, Intel XPU con parche nativo `patch_xpu_ops()`, o CPU activando los **3 niveles intra-caso**: `torch.set_num_threads(1)` + `ThreadPoolExecutor` en Adam/L-BFGS/resample + `_surf_slices` + `torch.bmm`).
- **Tolerancia, reintento y transición condicional Adam → L-BFGS**: `DIVERGENCE_PATIENCE = 3`, `DIVERGENCE_CHECK_EVERY_ADAM = "auto"` (`50` en CPU, `None` en GPU), `DIVERGENCE_CHECK_EVERY_LBFGS = None`, `RETRY_DIVERGED = True`, y `ADAM_EARLY_SWITCH_*` (`AdamStagnationSwitch`, `patience=5`, `min_rel_improve=1e-3`) como criterio adicional e independiente de `RELAXED_CRITERIA` para pasar de inmediato a L-BFGS si Adam se estanca.
- **Avance en vivo (`show_progress = True`)**: `ParallelRunner` muestra en los cuadernos un panel HTML actualizado en sitio (o resumen en consola) con barra global por pasos ejecutados, porcentaje, fase (`adam` / `lbfgs`), `loss` actual, tiempo transcurrido y ETA estimada leyendo `progress.json` de cada trabajador.

- **`M1_EXACT` en suelos multi-estrato** (`ExactInterfaceCablePINN`, Sección `3.3` de [`../docs/detalle_tecnico_implementaciones_pinn.md`](../docs/detalle_tecnico_implementaciones_pinn.md)): además del desacople por subdominios y trazas armónicas en el cable, en suelos estratificados (`xlpe_discrete_layers`, `tabla_heterogenea_demo`, `two_layer_slab`) activa cúspides unilaterales + 2D localizadas y el término de imágenes de Carslaw–Jaeger ($\Gamma = \frac{k_1 - k_2}{k_1 + k_2}$) sin modificar los 13 casos de suelo homogéneo.
- **Estabilidad en Etapa 1 y paralelismo en Etapa 4**: `CUSPR`/`CUSP_EXACT` usan denominadores exactos de partición $\ge 1$ en multicable (`aras_flat`), `FBPINN(..., trench_zoom=True)` actúa como corrección aditiva de nivel fino (`xlpe_single`), `DivergenceGuard` tolera caídas rápidas $\ge 50\,\%$ durante `warmup_steps`, y `04_` fija `USE_PARALLEL = True` (`DEVICE_ADAM = "cpu"`, `4` trabajadores).
- **Precisión mixta por fases (`LBFGS_DTYPE`)**: los cuadernos `01`–`04` exponen `LBFGS_DTYPE_S*`: las etapas de cribado rápido (`01`–`02`) mantienen `LBFGS_DTYPE = None` (`float32`), mientras las etapas de precisión sobre CPU (`03` y `04`) fijan **`LBFGS_DTYPE = "float64"`** (`float32` en Adam $\to$ promoción automática a `float64` al iniciar L-BFGS vía `TrainConfig.lbfgs_dtype`), evitando el estancamiento de *Strong Wolfe* sin penalizar el costo de Adam. Para estudios complementarios de ampacidad inversa y paramétrica sobre el caso curado `xlpe_discrete_layers`, véase [`../notebooks/04A_ampacidad_inversa_y_parametrica.ipynb`](../notebooks/04A_ampacidad_inversa_y_parametrica.ipynb).

> **Detalle arquitectónico y benchmarks:** consulte [`../docs/estrategia_paralelizacion.md`](../docs/estrategia_paralelizacion.md).

> **Combinaciones recomendadas y alertas de configuración:** revise [`../docs/guia_combinaciones_opciones.md`](../docs/guia_combinaciones_opciones.md) antes de modificar los parámetros de Celda 1. En particular: mantenga **`FOCUS_SURFACES = False`** cuando el término `energy` esté activo, conserve `INPUT_NORMALIZATION = "region_coordinates"` y `AREA_QUADRATURE = False` por defecto (*opt-in* tras el A/B en `kim_2024`), reserve **`MULTIGRID_2LEVEL = True`** para corridas largas (Etapa 4B, `>= 1000` Adam) y deje `DTN_FARFIELD_SIDES = ()` al comparar contra las referencias FEM del catálogo.

## Criterios Oficiales de Calificación

- **Umbral Estricto (`STRICT`, calificación oficial)**: simultáneamente:
  - `error_Tmax_abs_K < 0.05 K`
  - `nrmse_pct < 0.25 %`
  - `balance_pct < 0.5 %`
- **Umbral Relajado (`RELAXED`, promoción temprana a L-BFGS en Etapa 4A)**: `2 × STRICT` (`error_Tmax_abs_K < 0.10 K`, `nrmse_pct < 0.50 %`, `balance_pct < 1.0 %`).

### Ranking Multicriterio Unificado (`Score_total`)

Todos los cuadernos de campaña (`01`–`05`) evalúan las arquitecturas y los perfiles de sensibilidad con el motor único [`../src/pinn_thermal/core/ranking.py`](../src/pinn_thermal/core/ranking.py), donde **un menor `Score_total` indica un mejor modelo** (función de costo adimensional):

- **Componentes por corrida ($S_{\text{run}}$):** combina exactitud base logarítmica normalizada por `STRICT` ($C_{\text{base}}$, pesos `2.5 / 2.5 / 1.0`), sobrecosto progresivo por errores severos ($C_{\text{exc}}$ más allá de `1.0 K` y `2.0 %`), tiempo relativo respecto a la mediana del caso ($C_{\text{time}}$, peso `3.0`) y penalización física por pérdida alta (`> 1.0`), desbalance elevado (`> 25 %`) o colapso (`+15.0`). Cualquier corrida `diverged`, `failed`, faltante o no finita recibe recargo duro **`+120.0`** para evitar sesgo de supervivencia.
- **Promedio ponderado normalizado (`3×` físicos vs. `1×` MMS) + robustez:**
  $$S_{\text{total}}(a) = \frac{\sum_{c} w_c\,S_{a,c}}{\sum_{c} w_c} + 0.35\,\max_{c \in \mathcal{C}_{\text{fis}}} S_{a,c}, \qquad w_c = \begin{cases} 3.0 & c \text{ físico}, \\ 1.0 & c \text{ analítico/MMS}. \end{cases}$$
  Multiplicar por `3.0` en los casos físicos **no infla artificialmente el puntaje**, porque **se divide por $\sum_c w_c$** en el denominador (promedio ponderado normalizado idéntico para todos los modelos): simplemente otorga **3 veces más peso relativo** al desempeño en casos físicos reales (**90 %** en Etapas 1–2, **75 %** en sensibilidades de Etapa 3, **85.1 %** en los 29 casos de Etapas 3–4A y **95.5 %** en Etapa 4B), mientras `+0.35 × Peor_físico` impide ocultar fallos críticos en un caso complejo. Consulta el detalle completo y ejemplo numérico en [`../docs/criterio_ranking_multicriterio.md`](../docs/criterio_ranking_multicriterio.md) y [`enfoque_metodologico_campana.md`](./enfoque_metodologico_campana.md).

Los resultados intermedios, referencias FEM cacheadas en WSL2 (`fem_references/`, niveles `L1`–`L8`), la lista de modelos promovidos (`promoted_models.json`) y las tablas consolidadas se almacenan localmente en `notebooks_campaign/campaign_workspace/` con escritura atómica reanudable ante interrupciones.

> **Exclusión en GitHub (`.gitignore`):** debido al alto peso de las mallas FEM refinadas y los artefactos de campaña, **todo el contenido de `notebooks_campaign/campaign_workspace/` está excluido del repositorio en GitHub** (solo se versiona `.gitkeep` para preservar la carpeta vacía); al clonar el repositorio, el contenido se regenera localmente ejecutando los cuadernos `00` a `05`.
>
> **Trazabilidad de hardware:** todos los cuadernos de campaña (`00`–`06`) registran `HW_INFO = host_hardware()`, y cada `result.json`, `fem_l*.json` y `manifest.json` guarda `machine`, `processor`, `ram_gb`, `physical_cores`, `logical_cores`, `cores_used`, `workers` y `device_used` (máquina local: `WPW0KEDMC`, `Intel(R) Core(TM) Ultra 7 165U`, `12` físicos / `14` lógicos, `31.5 GB` RAM; o `Google Colab` en corridas CUDA sincronizadas).
