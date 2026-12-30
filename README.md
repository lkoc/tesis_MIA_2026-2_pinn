# Proyecto de Tesis UNI — `PINN_V4` (`pinn-thermal`)

> **Proyecto de Tesis de Maestría — Universidad Nacional de Ingeniería (UNI)**  
> **Unidad académica:** Unidad de Posgrado de la Facultad de Ingeniería Industrial y de Sistemas (FIIS-UNI)  
> **Programa:** Maestría en Inteligencia Artificial  
> **Tema:** **DISEÑO Y EVALUACIÓN DE UNA RED NEURONAL INFORMADA POR FÍSICA PARA ESTIMAR LA TEMPERATURA Y LA AMPACIDAD DE CABLES ELÉCTRICOS ENTERRADOS EN ENTORNOS HETEROGÉNEOS.**  
> **Tesistas:** Luis Enrique Koc Góngora; Herbert Antonio Meléndez García.  
> **Asesor:** Samuel Oporto.

Este repositorio integra el desarrollo completo del proyecto de tesis de la **Universidad Nacional de Ingeniería (UNI)**: el **Plan de Tesis**, el **borrador del documento de tesis**, la **colección de artículos científicos y papers de referencia**, y el artefacto computacional **`PINN_V4` (`pinn-thermal`)** — una librería Python **autocontenida, instalable vía `pip` / PyPI**, construida sobre **PyTorch**, documentada íntegramente en español y diseñada bajo programación orientada a objetos (POO) por capas para modelar conducción térmica estacionaria y ampacidad en cables subterráneos y medios heterogéneos 2D.

---

## Documentos de Tesis, Plan y Carpeta de Artículos / Papers

| Componente | Ubicación en el repositorio | Contenido principal |
| :--- | :--- | :--- |
| **Plan de Tesis** | [`plan_tesis_final/`](plan_tesis_final/) | Documento fuente LaTeX ([`plan_tesis_cables_pinn.tex`](plan_tesis_final/plan_tesis_cables_pinn.tex)), versión compilada ([`plan_tesis_cables_pinn.pdf`](plan_tesis_final/plan_tesis_cables_pinn.pdf)), capítulos (`capitulos/`), referencias ([`referencias_plan_tesis.bib`](plan_tesis_final/referencias_plan_tesis.bib)), matriz de consistencia (`matriz_consistencia/`) y guías UNI (`guias/`). |
| **Borrador del Documento de Tesis** | [`documento_tesis_borrador/`](documento_tesis_borrador/) | Manuscrito principal en LaTeX ([`tesis.tex`](documento_tesis_borrador/tesis.tex)), borrador compilado ([`tesis.pdf`](documento_tesis_borrador/tesis.pdf)), capítulos (`capitulos/`), tablas e imágenes (`tablas/`, `imagenes/`), referencias ([`referencias.bib`](documento_tesis_borrador/referencias.bib)), script de compilación ([`compilar.ps1`](documento_tesis_borrador/compilar.ps1)), guía ([`README.md`](documento_tesis_borrador/README.md)) y seguimiento ([`PENDIENTES.md`](documento_tesis_borrador/PENDIENTES.md)). |
| **Artículos y Papers (Bibliografía PDF)** | [`documento_tesis_borrador/bibliografia/`](documento_tesis_borrador/bibliografia/) | Colección de **80 artículos científicos, papers, normas técnicas (IEC/CIGRE/ASTM) y libros en PDF** sobre PINNs, conducción térmica, heterogeneidad de suelos y ampacidad de cables subterráneos. |
| **Literatura Metodológica y Datos Fuente** | [`plan_tesis_final/literatura/`](plan_tesis_final/literatura/) y [`plan_tesis_final/datos_fuente/`](plan_tesis_final/datos_fuente/) | Papers base de *Design Science Research* (DSR) y redacción científica, junto con extractos de texto y figuras de apoyo. |
| **Plataforma Computacional y Campañas** | [`src/pinn_thermal/`](src/pinn_thermal/), [`cases/`](cases/), [`notebooks/`](notebooks/), [`notebooks_campaign/`](notebooks_campaign/), [`notebooks_CYME/`](notebooks_CYME/), [`frontend/`](frontend/) | Código fuente de la librería `pinn-thermal`, catálogo de casos JSON, cuadernos de campaña experimental, validación externa CYMCAP 231 kV (420 casos reales FEM $P_2$ vs. PINN `M0R` / `ParametricM0R6D` e IEC 60287), aplicación Streamlit y pruebas unitarias ([`tests/`](tests/)). |

---

## Características Principales

1. **Núcleo extensible por capas (`src/pinn_thermal/core/`)**:
   - Capa geométrica y de campos **100 % libre de PyTorch** (`expressions`, `fields`, `shapes`, `schema`, `problem`), utilizable también dentro de entornos externos como FEniCSx, con cuadratura por punto medio (`401x201`), deduplicación de `level_sets` (`102->54` en `kim_layered`), escalamiento por `CableGroup`, muestreo/mapeo log-radial acotado (`ro/ri > 4.0` en `annulus`) y vectorización `coordinates_global_batched`.
   - Capa de física, entrenamiento, auditoría energética unilateral (`PhysicsAuditor` fuera de `phi=0`), batching global (`PhysicsObjective` + `field_batched`), ampacidad y artefactos portables sobre `BasePINNModel` y `ModelRegistry`.
2. **Modelos PINN especializados y registrados (`src/pinn_thermal/models/`)**:
   - Línea base y escalados: `M0`, `M0R`, `M1`, `M2` (con base radial $1/r$ de función de Green 2D y envolvente $L_{\text{eff}}/r$).
   - Enriquecidos con discontinuidades/cúspides: `CUSP`, `CUSPR` (continuidad exacta $C^0$ `[T]=0` con base particular Carslaw-Jaeger/Neher-McGrath + Coons + *smootherstep*), `DCSNN`, `FBPINN` (partición de la unidad $C^2$ con ventanas 1D log-radiales en `annulus`).
   - Restricciones analíticas exactas: `M1_EXACT` (pesos de Shepard log-radiales e inicialización `cj_deltas`), `M0_EXACT_BC`, `M1_EXACT_BC`, `DCSNN_EXACT_BC`, `M0_EXACT`, `CUSP_EXACT`, `DCSNN_EXACT`, `FBPINN_EXACT`.
   - Inicializadores discretos sin entrenamiento previo: `RBFFDInitializer` (`rbf_readout`, `rbf_pretrain`) y `FEMInitializer`.
   - Adaptador opcional: `DeepXDE_PFNN`, `DeepXDE_FNN`.
3. **Autoconfiguración total desde JSON (`pinn-v4-problem-1`)**:
   - Cualquier modelo arma la física completa leyendo únicamente el archivo JSON del caso, admitiendo **constantes**, **expresiones simbólicas en `(x, y)`**, **reglas lógicas `piecewise`**, **tablas 1D/2D**, **estratos `layers`** y **parches `patch`**.
4. **Compatibilidad, continuación, transferencia y encadenamiento**:
   - Reanudación exacta (`resume_from`), transferencia de pesos entre redes compatibles aunque difiera el problema JSON (`WeightTransfer`), transferencia funcional universal entre arquitecturas o desde FEM/RBF (`FunctionalTransfer`), y encadenamiento directo (`ChainedPINN`: módulo compuesto que encapsula ambas redes —`source_model` congelada + `target_model` correctora con inicialización residual escalada y soporte completo de temperatura y flujo mixto `M2`—).
5. **Aceleración hardware transparente, paralelismo multi-caso y aceleración intra-caso en 3 niveles**:
   - `DeviceManager` detecta y selecciona transparentemente **CPU, NVIDIA CUDA, AMD ROCm, Intel XPU, NPU, Apple MPS y DirectML** simplemente cambiando la variante de `torch` instalada.
   - **Multi-caso (`USE_PARALLEL = True`)**: `ParallelRunner` ejecuta campañas y cadenas adaptativas mediante procesos `spawn` con reparto de hilos CPU (`cpu_threads`), distribución *round-robin* multi-GPU, reintentos (`max_retries=1`), recuperación ante `BrokenProcessPool` y desactivación automática del Nivel 1 (`intra_case_workers=1`) para evitar sobre-suscripción.
   - **Caso único / intra-caso (`USE_PARALLEL = False` o `PINNTrainer.train`)**: combina **Nivel 1** (calibración `torch.set_num_threads(1)` en CPU + `ThreadPoolExecutor` en Adam, L-BFGS `closure()` y remuestreo focalizado), **Nivel 2** (`_surf_slices` preordenado y evaluación por lotes `torch.bmm` en `FBPINN`/`M1`/`M2` preservando `state_dict` — activo también en `ParallelRunner`) y **Nivel 3** (flujos duales `torch.cuda.Stream` y `torch.compile` selectivo sobre `_bmm_mlp_core`), junto con `DivergenceGuard` (`patience=3`, cadencia adaptativa `50` en CPU / `None` en GPU) y transición condicional **Adam → L-BFGS** ante estancamiento (`AdamStagnationSwitch`, `patience=5` sin condicionamientos cruzados con `RELAXED`).
6. **Visualización desacoplada, editor interactivo, Streamlit, Jupyter y CLI**:
   - Visor interactivo Plotly (zoom, lupa, inspección de propiedades y anotaciones editables), láminas estáticas Matplotlib, `CaseEditorHelper`, aplicación Streamlit (`frontend/`) y 5 cuadernos Jupyter (`notebooks/`) intercambiando artefactos a través del mismo espacio de trabajo (`frontend/workspace/`).
7. **Integración FEniCSx P2 y Solver FEM Alternativo en Puro Python**:
   - `FEniCSxAdapter` (`detect_runtime_environment()`) detecta automáticamente **Windows (WSL2)**, **Linux nativo**, **WSL**, **macOS** o **Docker** y localiza el entorno `fenicsx` disponible.
   - Si FEniCSx no está instalado, realiza *fallback* automático (o explícito vía `mode="python"`) al solucionador propio orientado a objetos **`PythonP2FEMSolver`** (elementos Lagrange $P_2$, cuadratura de Dunavant, triangulación Delaunay/Qhull, refinamiento adaptativo Kelly–Dörfler y SuperLU sobre `numpy` + `scipy`; Zienkiewicz et al., 2013; Dunavant, 1985; Barber et al., 1996; Kelly et al., 1983; Dörfler, 1996; Li, 2005; Virtanen et al., 2020; Harris et al., 2020), validado sobre los 29 casos en [`notebooks_campaign/00B_FEM_interno.ipynb`](notebooks_campaign/00B_FEM_interno.ipynb) con mediana $|\Delta T_{\max}| = 0{,}0192\;\mathrm{K}$, mediana $\mathrm{NRMSE} = 0{,}0794\,\%$ y mediana de balance energético $0{,}0132\,\%$.

---

## Instalación Rápida

```bash
cd PINN_V4

# Instalación editable base (núcleo + modelos + visualización Matplotlib/Plotly)
pip install -e .

# Con interfaz web Streamlit y cuadernos Jupyter
pip install -e ".[ui]"

# Con herramientas de prueba y desarrollo
pip install -e ".[ui,dev]"
```

Para construir paquete distribuible estándar (wheel y sdist para PyPI):

```bash
pip install build
python -m build
```

> **Autocontención**: toda la carpeta `PINN_V4/` es independiente. Si se comprime y traslada a otra máquina, tras instalar sus dependencias funciona sin referenciar ninguna ruta externa del repositorio original.

---

## Inicio Rápido

### 1. En Python

```python
from pinn_thermal.core.trainer import PINNTrainer, TrainConfig
from pinn_thermal.visualization import GridSampler, StaticPlotter

# Carga directa desde el catálogo autocontenido o cualquier archivo .json
cfg = TrainConfig(adam_steps=800, lbfgs_steps=40, width=32, depth=3, device="auto")
art = PINNTrainer(cfg).train("mms_layered_y", "CUSPR", "mi_corrida_cuspr", overwrite=True)

print("Evaluación:", art.result["evaluation"])
grid = GridSampler.sample_artifact_grid(art, nx=150, ny=150)
StaticPlotter.plot_temperature_field(grid, art.problem, output_path="mi_corrida_cuspr/campo.png")
```

### 2. En Línea de Comandos (`pinn-thermal`)

```bash
pinn-thermal info
pinn-thermal list-models
pinn-thermal list-cases
pinn-thermal validate xlpe_discrete_layers
pinn-thermal train --problem xlpe_discrete_layers --arch M1_EXACT --out ./salidas/xlpe --focused --overwrite
pinn-thermal fem --problem xlpe_discrete_layers --out ./salidas/fem --level 2
pinn-thermal ui
```

### 3. Interfaz Gráfica Streamlit y Cuadernos Jupyter

```bash
# Aplicación web interactiva (editor visual + texto JSON, ejecución, comparador)
streamlit run frontend/app.py

# Cuadernos reproducibles paso a paso (flujo general)
jupyter lab notebooks/

# Cuadernos separados de la campaña experimental completa (screening -> corridas largas)
jupyter lab notebooks_campaign/
```

Consulta también [`notebooks/README.md`](notebooks/README.md) (incluyendo `04_casos_curados_tesis_y_ampacidad.ipynb`, [`04A_ampacidad_inversa_y_parametrica.ipynb`](notebooks/04A_ampacidad_inversa_y_parametrica.ipynb) y [`06_comparacion_iec60287_y_factores_correccion.ipynb`](notebooks/06_comparacion_iec60287_y_factores_correccion.ipynb)), [`notebooks_campaign/README.md`](notebooks_campaign/README.md), [`notebooks_campaign/enfoque_metodologico_campana.md`](notebooks_campaign/enfoque_metodologico_campana.md) y el estudio de validación externa sobre el dataset **CYMCAP 231 kV (420 casos, Mendeley Data V2, `doi: 10.17632/dmp355brwk.2`)** en [`notebooks_CYME/Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP/README_ejercicio_cymcap_231kv.md`](notebooks_CYME/Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP/README_ejercicio_cymcap_231kv.md), [`cymcap_231kv_pinn_m0r_vs_fem.ipynb`](notebooks_CYME/Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP/cymcap_231kv_pinn_m0r_vs_fem.ipynb) y [`ablation_cold9d_vs_warm_vs_noiec.ipynb`](notebooks_CYME/Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP/ablation_cold9d_vs_warm_vs_noiec.ipynb) — donde la ablación 9D de campo completo selecciona **`V4_Warm9D_Hybrid_NoIEC`** (`MAPE_val = 0.95%`, `R²_val = 0.9936`, `MAPE_420 = 0.91%`, `R²_420 = 0.9926`, `TOPSIS C* = 0.7668`, `p = 3.62e-14` Friedman), **`Param6D-NoIEC`** alcanza **`MAPE = 1.35%`** (`R² = 0.9788`) en 420 casos reales frente a **FEM $P_2$** sobre `Intel Core Ultra 7 165U` (`14` hilos, `31.5 GB RAM`), `cymcap_231kv_pinn_m0r_vs_fem.ipynb` separa `Train (374)` / `Val (46)` con `M0R-MST` escalado a 420 casos, y [`optimization_capex_opex_231kv_pinn_vs_fem.ipynb`](notebooks_CYME/Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP/optimization_capex_opex_231kv_pinn_vs_fem.ipynb) ([`README_optimizacion_capex_opex_231kv.md`](notebooks_CYME/Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP/README_optimizacion_capex_opex_231kv.md)) ejecuta **`249 927` evaluaciones CAPEX+OPEX en `34.81 s`** (`15 095×` sobre FEM `6w`) con 5 optimizadores (`SLSQP`, `COBYLA`, `GA`, `DE`, `PSO`).

Los casos creados en `frontend/workspace/user_cases/` y las soluciones guardadas en `frontend/workspace/runs/` mediante Jupyter o CLI aparecen automáticamente en el comparador de Streamlit (y viceversa).

---

## Documentación Detallada

- [`docs/arquitectura.md`](docs/arquitectura.md): diseño por capas, clases principales y flujo de datos.
- [`docs/teoria_modelos_pinn.md`](docs/teoria_modelos_pinn.md): formulación matemática, autores originales (con DOI), imposición analítica exacta de fronteras Dirichlet/Neumann/Robin, término `interface_flux` y aportes implementados.
- [`docs/detalle_tecnico_implementaciones_pinn.md`](docs/detalle_tecnico_implementaciones_pinn.md): especificación técnica por arquitectura PINN, comparación con sus papers fundacionales y auditoría integral de estabilidad.
- [`docs/formato_json.md`](docs/formato_json.md): manual completo para crear y editar casos 2D en texto o desde la interfaz.
- [`docs/transferencia_y_compatibilidad.md`](docs/transferencia_y_compatibilidad.md): reanudación, pesos compatibles, transferencia funcional y encadenamiento `ChainedPINN`.
- [`docs/aceleracion_y_paralelismo.md`](docs/aceleracion_y_paralelismo.md): guía rápida de hardware (`GPU`/`XPU`/`NPU`/`CPU`), `ParallelRunner` y los 3 niveles de aceleración intra-caso.
- [`docs/estrategia_paralelizacion.md`](docs/estrategia_paralelizacion.md): reporte técnico detallado de la estrategia de paralelización multi-caso (`USE_PARALLEL=True`) y aceleración intra-caso en 3 niveles (`USE_PARALLEL=False` / caso único), interacción exacta, `DivergenceGuard`, diagramas y benchmarks medidos.
- [`docs/instalacion_fenicsx.md`](docs/instalacion_fenicsx.md): configuración de FEniCSx vía WSL2 (estado actual), Linux nativo o Docker.
- [`docs/criterio_ranking_multicriterio.md`](docs/criterio_ranking_multicriterio.md): formulación exacta de `Score_total` (`ranking.py`), componentes, penalizaciones, regla *menor = mejor* y explicación de la ponderación normalizada `3×` en casos físicos.
- [`docs/trazabilidad_29_casos_estudio.md`](docs/trazabilidad_29_casos_estudio.md): trazabilidad bibliográfica y soluciones de referencia de los 29 casos JSON (físicos y MMS/analíticos).
- [`docs/guia_combinaciones_opciones.md`](docs/guia_combinaciones_opciones.md): matriz de combinaciones recomendadas por escenario (`TrainConfig`, `PhysicsObjective`, `ENGD`, `multigrid_2level`) y alertas críticas de combinaciones incompatibles o subóptimas en solución y evaluación (`focus_surfaces`, `trench_conformal`, `dtn_farfield_sides`, malla de graficado para `Tmax`).
- [`notebooks_campaign/enfoque_metodologico_campana.md`](notebooks_campaign/enfoque_metodologico_campana.md): enfoque metodológico completo de las Etapas `00`–`05` para la tesis (embudo multifidelidad, MMS, independencia de malla FEM $P_2$ con GCI, cribado dual, control multi-semilla, bloques adaptativos y bibliografía con DOIs).

---

## Enfoque Metodológico de la Campaña Experimental (Cuadernos `00`–`05`)

La campaña computacional adopta un **diseño secuencial en embudo multifidelidad** (*successive halving*, Li et al., 2018; Wang et al., 2023) documentado íntegramente en [`notebooks_campaign/enfoque_metodologico_campana.md`](notebooks_campaign/enfoque_metodologico_campana.md):

1. **Etapa `00` — Verificación de código (MMS), validación de FEniCSx e independencia de malla FEM $P_2$**: valida las expresiones analíticas mediante MMS (Salari & Knupp, 2000; Oberkampf & Roy, 2010) y ejecuta FEM $P_2$ en WSL2 (Gmsh + DOLFINx/MUMPS) con refinamiento geométrico progresivo $L_1 \to L_8$ ($r_{\text{nom}} = 1.65 \approx 2.72\times$ celdas/DOF en 2D, acotado por `2M` DOFs), exigiendo simultáneamente $\text{NRMSE} < 0.0625\,\%$ y $|\Delta T_{\max}| < 0.0125\text{ K}$ sobre `problem.evaluation()` (`MESH_SAFETY_FACTOR = 0.25`, $4\times$ más estricto que el umbral `STRICT` pedido a las PINN y $8\times$ más estricto que F2 `RELAXED`). Al converger un par $(L_k, L_{k+1})$, **retiene la malla menor $L_k$** y reporta $r_{\text{eff}}$ más el **GCI de Roache/Celik** bajo **ASME V&V 20-2009** (Roache, 1994, 1998; Celik et al., 2008). Con `INCLUDE_ANALYTIC_IN_FEM_AUDIT = True` (predeterminado), también **valida el propio solver FEniCSx $P_2$** frente a las 9 soluciones analíticas exactas (`FEM vs Exacta`), mientras que en las Etapas `01`–`05` las redes PINN continúan evaluándose siempre contra la solución analítica exacta cuando existe.
2. **Etapa `01` — *Smoke test* de estabilidad (`10` arquitecturas $\times$ `4` casos pivote)**: evalúa factibilidad inicial (`1200 Adam + 10 L-BFGS`, muestreo focalizado cada 100 pasos y `DivergenceGuard`; Wu et al., 2023).
3. **Etapa `02` — Cribado dual (`with_energy` vs. `no_energy`) y poda acotada**: ejecuta ablación del balance energético en `4000 Adam + 200 L-BFGS` (Jagtap et al., 2020a; Wang et al., 2021; Markidis, 2021), agrega errores normalizados con puntaje `log1p` más compuerta de sanidad en `mms_sine` y promueve hasta `5` modelos (`2` finalistas) a `promoted_models.json`.
4. **Etapa `03` — Generalización multicaso y varianza multi-semilla**: valida los modelos promovidos sobre los **29 casos** del catálogo y **3 semillas** (`800 Adam + 50 L-BFGS`; Bouthillier et al., 2021; Anders, 2005).
5. **Etapa `04` — Convergencia profunda (`4A` + `4B`)**: combina bloques adaptativos reanudables (`ADAM=(500,500,500)` con transición temprana a `LBFGS=(50,50,50,50)` al cruzar `RELAXED = 2 × STRICT`) y corridas largas focalizadas (`8000 Adam + 20 L-BFGS`) con `AccuracyStop` (`|ΔTmax| < 0.01 K`, `NRMSE < 0.1 %`, `balance < 0.5 %`).
6. **Etapa `05` — Clasificación oficial `STRICT`**: evalúa conjuntamente $|\Delta T_{\max}| < 0.05\text{ K}$, $\text{NRMSE} < 0.25\,\%$ y balance $< 0.5\,\%$, separando explícitamente corridas `qualified`, `requires_more_steps` y `diverged/failed` para evitar sesgos en `CAMPAIGN_CLASSIFICATION.json` y `CAMPAIGN_REPORT.md`.

> **Ranking Multicriterio Unificado (`Score_total`, menor es mejor):** todos los cuadernos `01`–`05` comparan modelos con [`src/pinn_thermal/core/ranking.py`](src/pinn_thermal/core/ranking.py) combinando precisión normalizada contra `STRICT` ($C_{\text{base}}$), sobrecosto por errores severos ($C_{\text{exc}}$), tiempo relativo ($C_{\text{time}}$) y penalización de no convergencia (`+120.0` duro). La agregación $S_{\text{total}} = \frac{\sum_c w_c S_{a,c}}{\sum_c w_c} + 0.35\,\max_{c\in\mathcal{C}_{\text{fis}}} S_{a,c}$ usa peso $w_c = 3.0$ en casos físicos y $1.0$ en analíticos/MMS: al **dividir por $\sum_c w_c$**, ese `3×` **no infla el puntaje**, sino que da tres veces más influencia al desempeño en cables físicos reales que en casos MMS (véase [`docs/criterio_ranking_multicriterio.md`](docs/criterio_ranking_multicriterio.md)).

> **Estabilidad y Precisión Mixta Reciente (`2026-12`):** `TrainConfig.lbfgs_dtype` permite entrenar Adam en `float32` y promover automáticamente a `float64` al iniciar L-BFGS sobre CPU (`03_`–`05_`, `04_`, `04A_`); además, `CUSPR`/`CUSP_EXACT` eliminaron la singularidad multicable `0/0` en $r = r_{\text{blend}}$ (`denom_all >= 1`), `FBPINN(..., trench_zoom=True)` opera como corrección aditiva de nivel fino (Dolean et al., 2024), `DivergenceGuard` tolera caídas rápidas $\ge 50\,\%$ dentro de `warmup_steps`, y [`notebooks/05_paralelismo_y_campana_multicaso.ipynb`](notebooks/05_paralelismo_y_campana_multicaso.ipynb) incorpora ejecución CPU multiparalela con `LBFGS_DTYPE = "float64"` y ranking unificado.

---

## Resumen de Mejoras A/B y Análisis `annulus` vs. FEM

- **Aceleración en casos multiregión (`kim_layered`, 55 regiones)**: la deduplicación de interfaces y el batching global con caché de conductividad constante logran aceleraciones de **`8.74x` (`M0`)**, **`12.36x` (`M0R`)**, **`13.30x` (`CUSPR`)**, **`20.07x` (`DCSNN`)** y **`24.85x` (`CUSP`)** respecto a la línea base.
- **Aceleración intra-caso en 3 niveles (CPU 14 hilos lógicos, caso único `USE_PARALLEL = False`, paridad matemática `< 1e-10` en `float64`)**: frente a la ejecución con 7 hilos OpenMP por defecto, la combinación de calibración BLAS (`torch.set_num_threads(1)`), concurrencia intra-caso LPT/`autograd.grad` (`intra_case_workers="auto"`), caché de superficies `_surf_slices` y batching `torch.bmm` reduce el tiempo total en **`1.67×`** (`cable_disk:CUSPR`), **`1.92×`** (`aras_flat:FBPINN`) y **`3.50×`** global (**`4.46×`** en fase L-BFGS) en `kim_2024_thermal_original:M1`, manteniendo idéntica pérdida final (`74` pruebas verificadas). Véase [`docs/estrategia_paralelizacion.md`](docs/estrategia_paralelizacion.md).
- **Resolución del caso `annulus` ($r_i=0.06, r_o=20.0$) frente a FEM**: en este benchmark el $48.43\%$ del salto térmico ocurre en $<0.25\%$ del área ($r \le 1.0\text{ m}$), donde Gmsh+FEniCSx P2 gradúa su malla hasta `lc = 0.01 m` (`0.019 K` de error en `0.63 s`). Tras corregir `rows=1`, `L_eff = sqrt(r_i r_o)`, muestreo mixto y mapeo log-radial acotado a $r_o / r_i > 4.0$ (sin alterar capas de cables con $r_o/r_i \le 3.0$), las PINNs pasan de `10.35%–52.58%` NRMSE en línea base a **`0.023%` (`CUSPR`)**, **`0.026%` (`M1`)**, **`0.736%` (`M2`)**, **`0.797%` (`FBPINN`)**, **`0.834%` (`M0R`)** y **`1.151%` (`DCSNN`)**, sin degradación en el resto de casos (`cable_disk:M1_EXACT` `27.20% -> 0.141%`, `xlpe_discrete_layers:CUSPR` `[T] = 2.61 K -> 0.00 K`, `cable_disk:DCSNN_EXACT_BC`/`DCSNN_EXACT` `22.74% -> 4.24%`). Las **18 arquitecturas registradas en `ModelRegistry`** cuentan con comparación A/B reproducible (Tablas A–D) y análisis completo en [`docs/detalle_tecnico_implementaciones_pinn.md`](docs/detalle_tecnico_implementaciones_pinn.md).

## Citación Académica y Licencias Open Source (R4)

`pinn-thermal` se distribuye bajo licencia **MIT** (`pyproject.toml`) y mantiene trazabilidad completa de las formulaciones académicas de modelos PINN (Raissi et al., 2019; Jagtap et al., 2020 cPINN/XPINN; Gladstone et al., 2022 `arXiv:2210.14320`; Tseng et al., 2023; Hu et al., 2022; Moseley et al., 2023; McFall & Mahan, 2009; Sheng & Yang, 2021; Sukumar & Srivastava, 2022; Anagnostopoulos et al., 2024; McClenny & Braga-Neto, 2023; Flyer et al., 2016; Bayona et al., 2017), de la **metodología experimental V&V, MMS e independencia de malla** (Salari & Knupp, 2000; Roache, 1994, 1998; Celik et al., 2008; ASME V&V 20-2009; Oberkampf & Roy, 2010; Li et al., 2018; Markidis, 2021; Bouthillier et al., 2021; Wu et al., 2023; Wang et al., 2023) y de las librerías y proyectos open source reutilizados (**PyTorch** BSD-3-Clause, **NumPy** BSD-3-Clause, **SciPy** BSD-3-Clause, **`benmoseley/FBPINNs`** MIT, **FEniCSx/DOLFINx** LGPL-3.0-or-later, **Gmsh** GPL-2.0-or-later, **DeepXDE** LGPL-2.1, **Matplotlib** PSF-based, **Plotly** MIT, **Streamlit** Apache-2.0). Consulte la tabla completa de licencias y DOIs en [`docs/teoria_modelos_pinn.md`](docs/teoria_modelos_pinn.md) y el detalle metodológico con referencias en [`notebooks_campaign/enfoque_metodologico_campana.md`](notebooks_campaign/enfoque_metodologico_campana.md).

## Trazabilidad de Hardware (`hardware` en `result.json`, `fem_l*.json` y `manifest.json`)
- Todos los artefactos de solución PINN (`result.json`), referencias FEM (`fem_l*.json`) y manifiestos (`manifest.json`) registran automáticamente el bloque `hardware` mediante `host_hardware()` (`src/pinn_thermal/core/manifest.py`): `machine`, `os`, `platform`, `processor`, `physical_cores`, `logical_cores`, `ram_gb`, `cores_used`, `workers` y `device_used`.
- Máquina de referencia local: **`WPW0KEDMC`**, **Intel(R) Core(TM) Ultra 7 165U** (`12` núcleos físicos / `14` lógicos), **`31.5 GB` RAM**, Windows 11 (`AMD64`).
