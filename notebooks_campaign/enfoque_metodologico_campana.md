# Enfoque Metodológico de la Campaña Experimental (`PINN_V4`, Cuadernos `00`–`05`)

Este documento formaliza el diseño experimental, los criterios cuantitativos de decisión, la formulación del motor unificado de ranking multicriterio y el sustento bibliográfico de la campaña computacional implementada en los cuadernos [`00`](./00_auditoria_y_referencias_fem_wsl.ipynb) a [`05`](./05_clasificacion_resultados_y_reporte_tesis.ipynb) de `notebooks_campaign/`, estructurado para su incorporación directa en el capítulo de **Metodología** de la tesis.

---

## 1. Diseño Experimental en Embudo Multifidelidad

Evaluar de manera exhaustiva todas las combinaciones posibles de diseño en física informada por redes neuronales (PINN) —10 arquitecturas candidatas, 2 configuraciones de pérdida energética (`with_energy` y `no_energy`), hiperparámetros de entrenamiento (descomposición de subdominios, densidad de colocación, tamaño de red, optimizador de primer orden, función de activación y plan de tasa de aprendizaje), 29 problemas térmicos de cables subterráneos y casos de referencia manufacturados, y 3 semillas estocásticas— implicaría miles de entrenamientos largos de hasta $8\,000$ iteraciones Adam + L-BFGS. Desde el punto de vista metodológico y computacional, un diseño factorial completo a presupuesto máximo resulta ineficiente porque asigna el mismo costo de cómputo a formulaciones que divergen tempranamente o quedan mal condicionadas ante discontinuidades de conductividad térmica ($k_1 \neq k_2$).

Por ello, la campaña adopta un **diseño secuencial en embudo de fidelidad creciente** (*multi-fidelity funnel screening*), análogo a los esquemas de reducción progresiva basados en bandidos y *successive halving* para selección de modelos e hiperparámetros (Li et al., 2018) y a las guías especializadas de entrenamiento de PINNs (Wang et al., 2023). Cada etapa incrementa progresivamente la cobertura de casos, la diversidad de semillas y el presupuesto de optimización mientras poda de forma trazable las arquitecturas no competitivas e incorpora un **ranking multicriterio unificado** ([`ranking.py`](../src/pinn_thermal/core/ranking.py)) transversal desde la Etapa 1 hasta la Etapa 5:

```mermaid
flowchart TD
    E0["Etapa 0: Auditoría MMS e Independencia FEM P2 (Cuaderno 00, tol. 4x STRICT)"]
    E1["Etapa 1: Smoke Test de 10 Arquitecturas (Cuaderno 01, 1200+25)"]
    E2["Etapa 2: Cribado Dual v2 with/no energy (Cuaderno 02, 4000+200 -> 5 prom., 3 fin.)"]
    E3S["Etapa 3 (Sensibilidades 0->3d): Barrida Secuencial 5 Finalistas (Cuaderno 03, 800+100)"]
    E3M["Etapa 3 (Fase 3A/3B): 29 Casos x 3 Semillas con Ganadores (Cuaderno 03, 1200+150)"]
    E4A["Etapa 4A: Bloques Adaptativos 4A-1 Adam (500x3) -> 4A-2 L-BFGS (50x3) (Cuaderno 04)"]
    E4B["Etapa 4B: Corridas Largas 3 Finalistas x 8 Casos con AccuracyStop (Cuaderno 04, 8000+100)"]
    E5["Etapa 5: Clasificación STRICT, Ranking Unificado y Auditoría Sensibilidades (Cuaderno 05)"]

    E0 -->|"Referencias exactas y FEM P2 verificadas"| E1
    E1 -->|"Sanidad numérica + ranking unificado"| E2
    E2 -->|"promoted_models.json (<= 5 promovidos, 3 finalistas)"| E3S
    E3S -->|"sensitivity_winners.json (0->3d)"| E3M
    E2 -->|"<= 5 promovidos + modo energy"| E4A
    E4A -->|"Top 3 finalistas (peso 2x físicos)"| E4B
    E1 --> E5
    E2 --> E5
    E3M --> E5
    E3S -->|"Auditoría contrafactual aparte"| E5
    E4A --> E5
    E4B --> E5
```

### Tabla resumen del protocolo experimental (`RUN_MODE = "full_campaign"` vs. `"demo_fast"`)

| Etapa | Cuaderno | Propósito metodológico | Cobertura (`full_campaign`) | Presupuesto (`full_campaign`) | Criterio de compuerta / salida |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | [`00_auditoria_y_referencias_fem_wsl.ipynb`](./00_auditoria_y_referencias_fem_wsl.ipynb) | Verificación de código (MMS) y de solución (independencia de malla FEM $P_2$) | `9` analíticos/MMS + catálogo FEM (`29` casos con `INCLUDE_ANALYTIC_IN_FEM_AUDIT=True`) | Progresión `L1` $\to$ `L8` ($r_{\text{nom}} = 1.65$, tope `2M` DOFs; `demo_fast`: `2` casos) | $\text{NRMSE} < 0.0625\,\%$ y $\lvert\Delta T_{\max}\rvert < 0.0125\text{ K}$ (`4×` más estricto que `STRICT`); retiene $L_k$ verificada por $L_{k+1}$ |
| **1** | [`01_smoke_test_arquitecturas.ipynb`](./01_smoke_test_arquitecturas.ipynb) | Prueba exploratoria de estabilidad numérica y ausencia de explosión de gradientes | `10` arquitecturas $\times$ `4` casos pivote | `1200 Adam + 25 L-BFGS` (`width=24`, `depth=2`, `lr=1e-3`, `resample=100`; `demo_fast`: `250+25`) | `DivergenceGuard`, `AdamStagnationSwitch` y ranking preliminar unificado (`ranking.py`) |
| **2** | [`02_screening_seleccion_modelos_1200_50.ipynb`](./02_screening_seleccion_modelos_1200_50.ipynb) | Ablación dual `energy` y selección cuantitativa robusta con compuertas de sanidad | `10` arquitecturas $\times$ `2` modos `energy` $\times$ `4` casos | `4000 Adam + 200 L-BFGS` (`width=32`, `depth=3`, `lr=2e-3`, `resample=100`; `demo_fast`: `400+15`) | Compuertas `SANITY_MMS` + `SANITY_PHYS`, score robusto (`WORST_CASE_WEIGHT = 0.5`), empates (`TIE_TOL = 0.10`), promueve `5` modelos y `3` finalistas |
| **3 (Sens. `0→3d`)** | [`03_smoke_multicaso_semillas.ipynb`](./03_smoke_multicaso_semillas.ipynb) | Calibración secuencial encadenada (`0_descomposicion` $\to$ `3d_lbfgs`) sobre los 5 finalistas | `FBPINN` en `0_descomposicion`; `5` finalistas en `1..3d` $\times$ `4` casos pivote (`2` fís. `3×` + `2` MMS `1×`) | `SENS_ADAM_BLOCKS_S3 = (200,200,200,200)` (`800`) + `SENS_LBFGS_BLOCKS_S3 = (50,50)` (`100`, `iters=10`, `log=50/10`) | Ranking unificado `Score_total`, encadenamiento `upstream_sig` y exportación a `sensitivity_winners.json` |
| **3 (Fase 3A/3B)** | [`03_smoke_multicaso_semillas.ipynb`](./03_smoke_multicaso_semillas.ipynb) | Generalización geométrica/material y varianza multi-semilla aplicando ganadores de sensibilidad | `5` promovidos $\times$ `29` casos $\times$ `3` semillas (`demo_fast`: `7` casos, `1` semilla `60+5`) | `ADAM_BLOCKS_S3 = (300,300,300,300)` (`1200`) $\to$ `LBFGS_BLOCKS_S3 = (75,75)` (`150`, `iters=10`, `log=50/10`, `resample=50`) | Caché aislada `short_local_1200_adam_150_lbfgs`, métricas por caso/semilla, tasas `STRICT` y ranking unificado |
| **4A** | [`04_campana_adaptativa_y_corridas_largas.ipynb`](./04_campana_adaptativa_y_corridas_largas.ipynb) | Convergencia adaptativa desacoplada `4A-1 Adam` $\to$ `4A-2 L-BFGS` heredando ganadores de Etapa 3 | `5` promovidos $\times$ `29` casos $\times$ `3` semillas (`demo_fast`: `2` modelos $\times$ `2` casos, `1` semilla) | `ADAM_BLOCKS = (500,500,500)` (`log=50`, `resample=50`) $\to$ `LBFGS_BLOCKS = (50,50,50)` (`iters=10`, `log=10`, `max_loss=1e6`; `demo_fast`: `60+60` / `10+10`) | Salto temprano a L-BFGS por `RELAXED = 2×STRICT` o `AdamStagnationSwitch`; parada por `STRICT`; elige `3` finalistas vía **Ranking Acumulado (`01+02+03+4A`)** |
| **4B** | [`04_campana_adaptativa_y_corridas_largas.ipynb`](./04_campana_adaptativa_y_corridas_largas.ipynb) | Techo de precisión asintótico en corridas largas profundas | `3` finalistas $\times$ `8` casos representativos (`demo_fast`: `4` casos) | `8000 Adam + 100 L-BFGS` (`iters=10`, `resample=100`; `demo_fast`: `120+15`) | `AccuracyStop` ($\lvert\Delta T_{\max}\rvert < 0.01\text{ K}$, $\text{NRMSE} < 0.1\,\%$, $\text{balance} < 0.5\,\%$, `every=100`, `after_phase="adam"`) |
| **5** | [`05_clasificacion_resultados_y_reporte_tesis.ipynb`](./05_clasificacion_resultados_y_reporte_tesis.ipynb) | Clasificación oficial sin sesgo de supervivencia, ranking unificado `1→5` y evaluación contrafactual de sensibilidades | `5` fuentes (`stage1`..`stage4_long_focused`) + `stage3_multicase_smoke/*sensitivity*` | Posprocesamiento determinista + publicación frontend Streamlit (`PUBLISH_BEST_TO_FRONTEND=True`) | `STRICT`: $\lvert\Delta T_{\max}\rvert < 0.05\text{ K}$, $\text{NRMSE} < 0.25\,\%$, balance $< 0.5\,\%$; reportes `.json`, `.md` y figuras |

---

## 2. Etapa 0 — Verificación de Código (MMS) y Verificación de Solución FEM Independiente de Malla (`00`)

En verificación y validación científica (**ASME V&V 20-2009**; Oberkampf & Roy, 2010), antes de evaluar la exactitud de modelos sustitutivos o redes neuronales físicas, se deben separar y controlar dos fuentes de error en las soluciones de referencia: el error de implementación del modelo matemático (*code verification*) y el error de discretización espacial del solucionador de referencia (*solution verification*).

### 2.1 Verificación de código mediante el Método de Soluciones Manufacturadas (MMS)
Para los problemas con solución analítica cerrada (`benchmarks/mms_*` y `annulus`), el cuaderno [`00`](./00_auditoria_y_referencias_fem_wsl.ipynb) ejecuta una auditoría matemática independiente previa al entrenamiento evaluando:
1. El residuo fuerte de la ecuación de conducción de calor en régimen estacionario $-\nabla\cdot(k\nabla T_{\text{exact}}) - Q = 0$ mediante diferencias finitas centradas ($h = 10^{-5}\text{ m}$, `64` puntos interiores por región) sobre puntos interiores seguros del dominio, exigiendo $\max |r| \le 10^{-3}\,\max(|Q|, 1)$.
2. La consistencia exacta de las condiciones de frontera Dirichlet respecto a $T_{\text{exact}}$ dentro de $10^{-4}\,\max(\Delta T_{\text{escala}}, 1)$.

Este procedimiento implementa directamente el **Método de Soluciones Manufacturadas (MMS)** sistematizado por Salari & Knupp (2000) y Roache (1998) para certificar que las expresiones simbólicas de conductividad $k(x,y)$, fuente $Q(x,y)$ y frontera están libres de errores de codificación o inconsistencias de unidades.

### 2.2 Verificación de solución FEM $P_2$ e independencia de malla progresiva
Para los casos de ingeniería real de cables subterráneos y dominios heterogéneos sin solución analítica cerrada, las referencias numéricas se generan con elementos finitos triangulares cuadráticos de Lagrange (**$P_2$**) mediante **Gmsh** (Geuzaine & Remacle, 2009) y **FEniCSx/DOLFINx** en WSL2 con factorización directa LU **PETSc/MUMPS** (Baratta et al., 2023). Adicionalmente, con `INCLUDE_ANALYTIC_IN_FEM_AUDIT = True`, el estudio de independencia FEM $P_2$ también se ejecuta sobre los `9` casos con solución analítica cerrada (`annulus` y `8` casos `mms_*`) como verificación cuantitativa cruzada del propio solver FEM frente a la verdad exacta (`FEM vs Exacta` en `mesh_independence.json`), manteniendo siempre la solución analítica exacta como referencia oficial al evaluar las PINN en las Etapas `01`–`05`.

Utilizar un único nivel fijo de mallado (como `L1` sin contraste) introduce un sesgo de discretización no cuantificado —por ejemplo, en el caso `cable_disk`, la malla gruesa `L1` subestima el punto caliente $T_{\max}$ en $\approx 0.61\text{ K}$ respecto al límite continuo extrapolado, un error superior en un orden de magnitud a la tolerancia de tesis de `0.05 K`—. Para eliminar este sesgo sin incurrir en mallas innecesariamente costosas en los casos FEM, se adopta un **estudio progresivo de independencia de malla con retención de la malla óptima menor**:

1. **Razón de refinamiento geométrico ($r_{\text{nom}} = 1.65$):**
   En `pinn_thermal.fem.mesh_resolution`, los niveles discretos `L1` (bajo/grueso), `L2`, `L3`, `L4` y sucesivos hasta `L8` (sujetos a la guarda de memoria `MESH_MAX_NEXT_DOFS = 2_000_000`) escalan el tamaño característico de elemento como $h_{k+1} = h_k / r_{\text{nom}}$ con $r_{\text{nom}} = 1.65$ (equivalente a $\approx r_{\text{nom}}^2 \approx 2.72\times$ en número de celdas y grados de libertad en 2D).
   - *Justificación frente a $+50\,\%$ ($r=1.5$) y el doble ($r=2.0$):* los estándares editoriales ASME para estimación de incertidumbre de discretización recomiendan $r > 1.3$ para asegurar que la diferencia entre mallas consecutivas domine sobre el error de redondeo y de resolución (Celik et al., 2008; Roache, 1998; Oberkampf & Roy, 2010). Un factor lineal de $r = 2.0$ cuadruplicaría los DOFs por nivel ($4\times$) en 2D, saturando rápidamente la memoria del solver directo LU MUMPS en geometrías multiconductor de 13–55 regiones (`aras_flat`, `kim_layered`). El valor $r_{\text{nom}} = 1.65$ mantiene $r_{\text{eff}} > 1.3$ en todos los niveles y acota el crecimiento de memoria entre saltos.
2. **Evaluación sobre malla común y criterio dual de convergencia (`4×` más exigente que `STRICT` de las PINN):**
   En cada salto consecutivo $(L_k, L_{k+1})$, ambos campos nodales $P_2$ se proyectan sobre los mismos puntos de evaluación física (`problem.evaluation()`) y se comprueban simultáneamente dos métricas globales y locales con factor de seguridad `MESH_SAFETY_FACTOR = 0.25`:
   $$\text{NRMSE}(T_{L_k}, T_{L_{k+1}}) < 0.0625\,\%, \qquad |\Delta T_{\max}(L_k, L_{k+1})| = \max\!\left(|T_{\max}^{\text{DOF},k} - T_{\max}^{\text{DOF},k+1}|,\; |T_{\max}^{\text{eval},k} - T_{\max}^{\text{eval},k+1}|\right) < 0.0125\text{ K},$$
   es decir, **cuatro veces más estricto que la tolerancia máxima admitida para las redes PINN** (`0.25 %` y `0.05 K`). Desde la perspectiva de ASME V&V 20-2009 y Oberkampf & Roy (2010), fijar una tolerancia de referencia al menos $4\times$ más estricta que la compuerta de validación del modelo evaluado evita que el error de discretización de la referencia numérica contamine o distorsione las comparaciones frente al umbral objetivo; asimismo, controlar tanto `NRMSE` global como $T_{\max}$ resguarda la variable crítica de diseño de ampacidad (Anders, 2005).
3. **Regla de parada y retención de la malla de menor resolución ($L_k$):**
   El algoritmo parte en `L1` y compara `(L1, L2)`. Si cumple ambos umbrales, detiene el refinamiento y **retiene `L1`** como referencia oficial verificada por `L2`; de lo contrario avanza a `(L2, L3)`, `(L3, L4)`, ..., hasta `(L7, L8)` (resguardado por `MESH_MAX_NEXT_DOFS = 2_000_000`), reteniendo siempre la malla más gruesa del primer par convergente —o la más fina alcanzada si agota el techo de niveles o memoria—.
4. **Cuantificación formal mediante Índice de Convergencia de Malla (GCI) y verificación ejecutada (`29/29` casos):**
   Para mallas 2D no estructuradas, se calcula la razón efectiva $r_{\text{eff}} = (N_{\text{celdas},k+1} / N_{\text{celdas},k})^{1/2}$ (Celik et al., 2008). En comparaciones de dos niveles se reporta el GCI de Roache (1994, 1998) con factor conservador $F_s = 3.0$ y orden formal $p = 2.0$ (conservador frente al orden teórico $p = 3$ de elementos $P_2$ en norma $L_2$ debido a bordes curvos e interfaces discontinuas), y con $\ge 3$ niveles se evalúa el orden aparente observado $p_{\text{obs}}$ y el $\text{GCI}_{\text{fine}}$ de tres mallas ($F_s = 1.25$):
   $$\text{GCI}_{\text{fine}} = \frac{F_s\,|\varepsilon|}{r_{\text{eff}}^p - 1}, \qquad \text{GCI}_{\text{coarse}} = \frac{F_s\,r_{\text{eff}}^p\,|\varepsilon|}{r_{\text{eff}}^p - 1}.$$
   En la auditoría ejecutada sobre los **29 casos del catálogo**, **`29/29` convergieron** con `NRMSE < 0.062 %` y $|\Delta T_{\max}| < 0.0125\text{ K}$ (`L1: 11`, `L2: 5`, `L3: 10`, `L4: 2`, `L5: 1`): en `cable_disk` el par `(L5, L6)` convergió reteniendo **`L5`** (`406 089` DOFs, $r_{\text{eff}} = 1.644$, $\text{NRMSE} = 0.0020\,\%$, $|\Delta T_{\max}| = 0.0072\text{ K}$, $\text{GCI}_{\text{coarse}} = 0.0345\text{ K}$); en `annulus` se verificó `FEM vs. Exacta` contra CIGRÉ WG B1.87 TB 963 (2025) con error `0.0103 % / 0.0092 K`; y el control de simetría `symmetric_full` frente a `symmetric_half` arrojó $|\Delta T_{\max}| = 0.0000\text{ K}$. Finalmente, la celda de visualización del cuaderno `00` exporta `stage0_verification_summary.json` y tres figuras diagnósticas (trayectorias log-log de refinamiento `L1 → L6`, incertidumbre `GCI_coarse` con orden $p_{\text{obs}}$, y verificación cruzada contra soluciones analíticas y literatura).

---

## 3. Etapa 1 — Prueba Exploratoria (*Smoke Test*) de 10 Arquitecturas (`01`)

Antes de comprometer horas de cómputo en entrenamientos prolongados, la Etapa 1 ([`01`](./01_smoke_test_arquitecturas.ipynb)) ejecuta una prueba diagnóstica rápida de **todas las 10 familias arquitectónicas** implementadas en `pinn_thermal.models` (`M0`, `M1`, `M2`, `DCSNN`, `M0R`, `CUSP`, `CUSPR`, `FBPINN`, `M1_EXACT`, `CUSP_EXACT`) sobre **4 casos pivote** de complejidad física creciente (`CASES_STAGE1`):
- `mms_sine`: solución suave manufacturada de referencia analítica (verifica implementación de PDE y derivadas automáticas; Raissi et al., 2019).
- `cable_disk`: conductor circular embebido en suelo con discontinuidad de conductividad térmica $k$ e interfaz curva.
- `xlpe_single`: cable XLPE monocore multicapa (5 regiones concéntricas con fuerte contraste material y capas delgadas).
- `aras_flat`: disposición trifásica plana de 13 regiones con múltiples fuentes de calor acopladas (Aras et al., 2005).

La inclusión conjunta de estas familias responde a la taxonomía teórica de PINNs para ecuaciones elípticas con interfaces discontinuas, diferenciando explícitamente **tres grados de intervención respecto a la literatura fundacional**:
- **Arquitecturas fieles a los autores originales (líneas base):** formulaciones estándar (`M0`, Raissi et al., 2019; `M1` / cPINN-XPINN, Jagtap et al., 2020; `M2` / FO-PINNs, Gladstone et al., 2022; `DCSNN`, Hu et al., 2022; `CUSP`, Tseng et al., 2023; `FBPINN`, Moseley et al., 2023).
- **Variantes afinadas (*tuned*) para dominio térmico multiescala:** `M0R` (escalamiento de amplitud $\Delta T_{\text{local},r}$ por subregión sobre `M0`), `M2` con base radial $1/r$ en coronas de razón alta y `FBPINN` con partición log-radial y ventana opcional `trench_zoom`.
- **Propuestas de arquitecturas físico-híbridas mejoradas (aporte propio de la tesis):** **`CUSPR`** y **`CUSP_EXACT`** (que integran cúspides `|phi|`, base particular analítica multicapa Carslaw–Jaeger/Neher–McGrath, desacople convexo $O(C)$, envolvente $C^2$ en conductores, `cable_deltas`, simetrías por imágenes especulares, Coons selectivo, perfil 1D ambiente y guardia híbrida de fronteras exactas siguiendo Sukumar & Srivastava, 2022) y **`M1_EXACT`** (continuidad $C^0$ analítica concéntrica mediante trazas armónicas Sobolev y mezcla Shepard log-radial, ampliada para suelos rectangulares multi-estrato con cúspides unilaterales/2D localizadas y potencial de imágenes de Carslaw–Jaeger $\Gamma = (k_1-k_2)/(k_1+k_2)$, manteniendo inalterados los 13 casos de suelo homogéneo).

El presupuesto en `full_campaign` se fija en `1200 Adam + 25 L-BFGS` (`WIDTH_STAGE1 = 24`, `DEPTH_STAGE1 = 2`, `LR_STAGE1 = 1e-3`, `ENERGY_WEIGHT_STAGE1 = 100.0`, `demo_fast`: `250 Adam + 25 L-BFGS`) activando:
- **Muestreo adaptativo focalizado (`focused=True`, `RESAMPLE_EVERY_STAGE1 = 100`)**: concentra puntos de colocación en regiones e interfaces con mayor residuo PDE (Wu et al., 2023; Lu et al., 2021).
- **Guarda temprana de divergencia (`DivergenceGuard`), salto por estancamiento (`AdamStagnationSwitch`) y reintento controlado (`RETRY_DIVERGED = True`)**: aborta corridas con pérdida o gradientes no finitos (`NaN`/`Inf` inmediato) y aplica paciencia configurable (`DIVERGENCE_PATIENCE = 3`, `check_every_adam = 50` en CPU y `None` en GPU; `check_every_lbfgs = None`), habilitando además la transición condicional temprana a L-BFGS ante estancamiento en Adam (`ADAM_SWITCH_PATIENCE = 5`, `min_rel_improve = 1e-3`, `min_steps = 200`). La orquestación multi-proceso (`ParallelRunner`, `USE_PARALLEL = True`) y la aceleración intra-caso en 3 niveles para ejecución individual preservando equivalencia numérica (`< 1e-10` en `float64`) se detallan en [`estrategia_paralelizacion.md`](../docs/estrategia_paralelizacion.md).
- **Ranking preliminar multicriterio unificado (`ranking.py`)**: la celda final del cuaderno `01` ordena las 10 arquitecturas con la misma función objetivo unificada de campaña (Sección 7) para aportar trazabilidad desde la Etapa 1 hasta la Etapa 5.

---

## 4. Etapa 2 — Cribado Cuantitativo Dual v2 (`with_energy` vs. `no_energy`) y Poda Acotada (`02`)

La Etapa 2 ([`02`](./02_screening_seleccion_modelos_1200_50.ipynb)) constituye el filtro cuantitativo previo a las calibraciones y a la campaña multicaso. Su versión actual (`v2`) incorpora seis decisiones metodológicas clave:

1. **Ablación sistemática del término energético global (`with_energy` vs. `no_energy`):**
   Cada arquitectura candidata se entrena en dos pasadas independientes: con conservación energética integral activa (`energy = 100.0`, inspirada en los PINNs conservativos cPINN; Jagtap et al., 2020a) y sin ella (`energy = 0.0`), manteniendo en ambos casos la continuidad de flujo normal en interfaces (`interface_flux = 100.0`). Dado que añadir términos globales de penalización puede mejorar el balance de flujo o inducir conflictos de gradientes entre pérdidas (Wang et al., 2021, 2023), cada arquitectura conserva explícitamente su mejor modo energético en `promoted_models.json`.
2. **Optimización híbrida profunda (`4000 Adam + 200 L-BFGS`, `width = 32`, `depth = 3`, `lr = 2e-3`, `resample = 100`):**
   Adam con decaimiento cosenoidal (Kingma & Ba, 2015; Loshchilov & Hutter, 2017) explora las primeras cuencas no convexas (con transición temprana `AdamStagnationSwitch` si se estanca tras `min_steps = 200`), mientras que `L-BFGS` con búsqueda lineal *strong Wolfe* (Liu & Nocedal, 1989; Byrd et al., 1995) ejecuta el refinamiento cuasi-Newton final recomendado en PINNs (Markidis, 2021; Wang et al., 2023).
3. **Compuerta de sanidad endurecida (`SANITY_MMS` y `SANITY_PHYS`):**
   Antes de rankear las arquitecturas, se exigen cotas de factibilidad tanto sobre el caso suave analítico (`SANITY_MMS`: `nrmse_pct <= 5.0 %`, `balance_pct <= 10.0 %`, `error_Tmax_abs_K <= 2.0 K`, `loss < 10.0`) como sobre los 3 casos físicos (`SANITY_PHYS`: `nrmse_pct <= 10.0 %`, `balance_pct <= 20.0 %`, `error_Tmax_abs_K <= 10.0 K`).
4. **Puntaje compuesto logarítmico robusto al peor caso físico:**
   Para rankear arquitecturas heterogéneas sin que un único caso atípico o una escala física distinta domine la selección, se normaliza cada error respecto a `STRICT_CRITERIA` y se penaliza explícitamente el peor desempeño físico con `WORST_CASE_WEIGHT = 0.5`:
   $$S_{\log} = \ln\!\left(1 + \frac{\lvert\Delta T_{\max}\rvert}{0.05\text{ K}}\right) + \ln\!\left(1 + \frac{\text{NRMSE}}{0.25\,\%}\right) + \ln\!\left(1 + \frac{\text{Balance}}{0.5\,\%}\right), \qquad S_{\text{robust}} = \overline{S}_{\log} + 0.5\,\max_{c \in \mathcal{C}_{\text{fis}}} S_{\log,c}.$$
5. **Control de consistencia, empates técnicos y desempates deterministas:**
   Los puntajes se redondean a `SCORE_DECIMALS = 2`, se detectan empates técnicos (`TIE_TOL = 0.10`) —incluyendo empates en el corte de finalistas—, se desempata por `worst_nrmse_pct_phys`, se audita la consistencia de `CONSISTENCY_KEYS = ("config_hash", "code_version", "git_commit", "seed", "n_params", "epochs", "lbfgs_iters")` entre corridas cacheadas y nuevas, y se incorpora además una vista de **Ranking Preliminar Unificado** (`ranking.py`, con peso $3\times$ en casos físicos).
6. **Poda acotada (*successive halving*):**
   Avanzan exactamente **`N_PROMOTED = 5`** arquitecturas (`promoted_models`: en la campaña ejecutada, `CUSP_EXACT`, `DCSNN`, `FBPINN`, `M0R` y `M1`) y los **`N_FINALISTS = 3`** primeros a corridas largas de referencia, concentrando el cómputo en los modelos de mayor eficiencia precisión–costo (Li et al., 2018).

---

## 5. Etapa 3 — Sensibilidades Secuenciales (5 Finalistas) y Generalización Multicaso Multi-Semilla (`03`)

El cuaderno [`03`](./03_smoke_multicaso_semillas.ipynb) combina dos bloques experimentales secuencialmente acoplados sobre hardware local multi-proceso (`ParallelRunner` en CPU): una **calibración paramétrica por etapas sobre los 5 finalistas** (`0_descomposicion → 1_puntos → 2_tamano_red → 3a_optimizador → 3b_activacion → 3c_scheduler → 3d_lbfgs`) y la **campaña principal de generalización sobre los 29 casos y 3 semillas** (`Fase 3A Adam` $\to$ `Fase 3B L-BFGS`).

### 5.1 Análisis de sensibilidad secuencial en 7 etapas (`0 → 3d`, presupuesto `800 Adam + 100 L-BFGS`)
Para evitar que las arquitecturas promovidas compitan con una única configuración fija posiblemente subóptima (particularmente en descomposición espacial, densidad de colocación, capacidad de red, optimizador de primer orden, función de activación y plan de tasa de aprendizaje), se implementa una **barrida secuencial simétrica** evaluada sobre **4 casos pivote** —**2 físicos** (`cable_disk`, `aras_single` con peso $3\times$) y **2 manufacturados MMS** (`mms_constant`, `mms_layered_y` con peso $1\times$)— con presupuesto homogéneo desacoplado de la corrida larga posterior (`SENS_ADAM_BLOCKS_S3 = (200, 200, 200, 200)` = `800` pasos Adam + `SENS_LBFGS_BLOCKS_S3 = (50, 50)` = `100` pasos L-BFGS, `LBFGS_ITERS_S3 = 10`, `LOG_EVERY_S3 = 50`, `LBFGS_LOG_EVERY_S3 = 10`, `RESAMPLE_EVERY_S3 = 50`):

1. **Sensibilidad 0 — Descomposición estructural exclusiva de `FBPINN` (`0_descomposicion`):**
   Dado que el mallado de subdominios (`grid_nx × grid_ny`, traslape `0.25`) únicamente modifica la parametrización de `FBPINN` (`1×1`: `4 516` params; `2×2`: `11 335`; `3×3`: `22 700` a `32×3`), se ejecuta **primero** sobre semillas `(0, 1, 2)`. Así `FBPINN` entra a las sensibilidades posteriores con su descomposición óptima (`fbpinn_decomposition_winner`), mientras las otras 4 arquitecturas mantienen una grilla neutra `2×2`.
2. **Sensibilidad 1 — Densidad de puntos de colocación (`1_puntos`, semilla `0`):**
   Compara para los **5 finalistas** (`CUSP_EXACT`, `DCSNN`, `FBPINN`, `M0R`, `M1`) tres perfiles: `bajo` `(128, 64, 32, 32)`, `medio` `(256, 128, 64, 64)` y `alto_colab` `(512, 256, 128, 128)`.
3. **Sensibilidad 2 — Tamaño de red (`2_tamano_red`, semillas `(0, 1, 2)`):**
   Heredando la grilla ganadora de `FBPINN` y el perfil ganador de puntos de cada arquitectura, compara `stage1_24x2` (`24×2`), `stage2_32x3` (`32×3`) y `larger_48x3` (`48×3`).
4. **Sensibilidad 3 — Barrida secuencial encadenada (`3a → 3b → 3c → 3d`, semillas `(0, 1, 2)`):**
   Cada subetapa fija el ganador de la anterior mediante la firma de encadenamiento `upstream_sig` (invalidando automáticamente caché desactualizada si cambia un ganador previo):
   - **3a Optimizador (`3a_optimizador`)**: `Adam_cosine`, `AdamW_cosine` (`weight_decay = 1e-4`; Loshchilov & Hutter, 2019), `NAdam_cosine` (Dozat, 2016) y `Muon_cosine` (Jordan et al., 2024).
   - **3b Función de activación (`3b_activacion`)**: `tanh`, `sin` (SIREN; Sitzmann et al., 2020) y `SiLU` (Elfwing et al., 2018).
   - **3c Plan de tasa de aprendizaje (`3c_scheduler`)**: `constant` frente a `cosine`.
   - **3d Refinamiento final (`3d_lbfgs`)**: `Adam_plus_LBFGS`, `NAdam_plus_LBFGS` y, si en `3a` ganó `AdamW` o `Muon`, añade `{opt}_plus_LBFGS` con sus `weight_decay` óptimos.

En las 7 sensibilidades el ganador de cada arquitectura se elige estrictamente mediante el **criterio unificado `Score_total`** de [`ranking.py`](../src/pinn_thermal/core/ranking.py) y se persiste en `sensitivity_winners.json` junto con tablas dinámicas ordenadas por `Score_total`.

### 5.2 Campaña principal multicaso desacoplada y control de granularidad (`Fase 3A` $\to$ `Fase 3B`)
Con `STAGE3_APPLY_SENSITIVITY_WINNERS = True`, la campaña principal hereda automáticamente de `sensitivity_winners.json` la configuración óptima por arquitectura (`resolve_stage3_sensitivity_config`) y evalúa las **5 arquitecturas promovidas** a lo largo de **los 29 casos del catálogo** y **3 semillas estocásticas** (`SEEDS = (0, 1, 2)`):

- **Cobertura física y geométrica del catálogo:** combina benchmarks analíticos/MMS (`mms_constant`, `mms_variable`, `mms_interface`, `mms_layered_y`, `mms_high_contrast`, `mms_robin`, `mms_sine`, `mms_smooth_2d`), geometrías cilíndricas de referencia (`annulus`, `coaxial_bc_dirichlet`, `coaxial_robin`) y casos curados de ingeniería de cables subterráneos: `cable_disk`, `two_layer_slab`, `tabla_heterogenea_demo`, `xlpe_single`, `xlpe_discrete_layers`, `xlpe_backfill`, `xlpe_dry_near/far/large`, bancos planos trifásicos (`aras_single`, `aras_flat`; Aras et al., 2005), suelos estratificados/geotérmicos de hasta 55 regiones (`kim_2024_thermal_original`, `kim_layered`, `kim_pac`, `kim_sand`, `kim_v5_summer`; Kim et al., 2025) y dominios con simetría (`symmetric_full`, `symmetric_half`), siguiendo configuraciones reales de Anders (2005) y CIGRÉ TB 815 (2020) / TB 963 (2025).
- **Ejecución desacoplada en dos fases reanudables con mayor presupuesto (`1200 Adam + 150 L-BFGS`):**
  - **Fase 3A (Adam):** `ADAM_BLOCKS_S3 = (300, 300, 300, 300)` (`1200` pasos Adam, `0` L-BFGS iniciales), deteniendo bloques posteriores si alcanza `RELAXED`, `STRICT` o `AdamStagnationSwitch` (`patience = 4`, `min_steps = 200`).
  - **Fase 3B (L-BFGS):** retoma el último checkpoint `adam_k/model.pt` y ejecuta `LBFGS_BLOCKS_S3 = (75, 75)` (`150` pasos externos L-BFGS, `LBFGS_ITERS_S3 = 10` iteraciones Strong Wolfe por paso), promoviendo automáticamente a doble precisión sobre CPU mediante **`LBFGS_DTYPE_S3 = "float64"`** (`TrainConfig.lbfgs_dtype`).
  - La caché de `summary.json` se aísla explícitamente por presupuesto mediante `CAMPAIGN_TAG = "short_local_1200_adam_150_lbfgs"`.
- **Parametrización independiente de registro en L-BFGS (`lbfgs_log_every`):**
  Para evitar sobrecarga de E/S en `progress.json` y lecturas frecuentes de avance durante L-BFGS (antes derivadas como `max(log_every // 20, 1)`), se añadió `lbfgs_log_every: int | None = None` en `TrainConfig` / `PINNTrainer` ([`trainer.py`](../src/pinn_thermal/core/trainer.py)) y se configuró **`LOG_EVERY_S3 = 50`** en Adam junto a **`LBFGS_LOG_EVERY_S3 = 10`** en L-BFGS (con remuestreo `RESAMPLE_EVERY_S3 = 50`).
- **Ranking preliminar unificado y dashboard interactivo:** las celdas finales del cuaderno `03` calculan el Ranking Preliminar Unificado de la Etapa 3 (separando casos cerrados `3A+3B` de los `29` casos totales) y ofrecen un tablero interactivo de inspección de campos 2D, perfiles y curvas de pérdida.

---

## 6. Etapa 4 — Convergencia Profunda: Bloques Adaptativos (`4A`) y Corridas Largas (`4B`) (`04`)

El cuaderno [`04`](./04_campana_adaptativa_y_corridas_largas.ipynb) ejecuta dos subcampañas complementarias diseñadas para equilibrar **amplitud de cobertura** y **profundidad asintótica de convergencia**:

### 6.1 Subcampaña 4A — Bloques adaptativos desacoplados (`4A-1 Adam` $\to$ `4A-2 L-BFGS`)
En lugar de fijar un único número elevado de iteraciones para todos los problemas, los `5` modelos promovidos se entrenan sobre los `29` casos y `3` semillas en dos fases desacopladas con reanudación exacta (`resume_from` preservando pesos, optimizador, *scheduler*, generadores aleatorios y nubes de colocación):

- **Perfil adaptativo de colocación por complejidad geométrica (`MANY_REGIONS_THRESHOLD = 15`):** heredando la configuración óptima de cada arquitectura desde `sensitivity_winners.json` (`STAGE4_APPLY_SENSITIVITY_WINNERS = True`: red, activación, optimizador de primer orden, *scheduler*, malla FBPINN y puntos), para geometrías de $> 15$ regiones (e.g., suelos estratificados `kim_*`), se acotan `n_layer`/`n_face` mediante `min(opt, POINTS_S4_MANY_REGIONS)` (`96`/`64`) para evitar cuellos de memoria/cómputo en fronteras internas numerosas.
- **Fase 4A-1 (Adam en paralelo CPU, `ADAM_BLOCKS = (500, 500, 500)`, `LOG_EVERY_S4A = 50`, `RESAMPLE_EVERY_S4A = 50`):** tras cada bloque de 500 pasos, verifica si el modelo cruza el umbral relajado **`RELAXED = 2 × STRICT`** ($\lvert\Delta T_{\max}\rvert < 0.10\text{ K}$, $\text{NRMSE} < 0.50\,\%$, $\text{balance} < 1.0\,\%$). Cuando lo logra (o cuando dispara `AdamStagnationSwitch` con `patience = 4`, `min_rel_improve = 1e-3`, `min_steps = 200`), promueve anticipadamente a L-BFGS sin gastar los bloques Adam restantes (Li et al., 2018; Markidis, 2021).
- **Fase 4A-2 (L-BFGS de baja concurrencia CPU, `LBFGS_BLOCKS = (50, 50, 50)`, `LBFGS_ITERS_S4 = 10`, `LBFGS_DTYPE_S4 = "float64"`):** retoma automáticamente desde los checkpoints Adam (`DIVERGENCE_MAX_LOSS = 1e6`), promueve el modelo y `PhysicsObjective` a doble precisión para desbloquear la búsqueda lineal *Strong Wolfe*, y evalúa tras cada bloque de `50` pasos el umbral oficial **`STRICT`**, finalizando inmediatamente si se cumple (Liu & Nocedal, 1989; Byrd et al., 1995). La misma promoción `float32 -> float64` aplica en la fase L-BFGS de las corridas largas `4B`.
- **Selección de finalistas (`01 + 02 + 03 + 4A` $\to$ `4B`):** al inicio de la Etapa `4B`, `aggregate_integrated_funnel_ranking` ([`ranking.py`](../src/pinn_thermal/core/ranking.py)) calcula el **Ranking Acumulado Integrado** ponderando cada etapa cerrada por su peso efectivo caso×semilla ($W_{\text{E1}}=10$, $W_{\text{E2}}=10$, $W_{\text{E3}}=201$, $W_{\text{E4A}}=201$, con peso físico `3×` y MMS `1×`) y promueve automáticamente los **`FINALIST_COUNT = 3`** finalistas hacia las corridas largas de la Etapa `4B`.

### 6.2 Subcampaña 4B — Corridas largas profundas con parada por precisión (`AccuracyStop`)
Para investigar el **techo de precisión asintótico** de las **3 arquitecturas finalistas** sobre **8 casos representativos** (`CASES_S4B`: `mms_sine`, `cable_disk`, `xlpe_single`, `xlpe_discrete_layers`, `aras_flat`, `coaxial_robin`, `kim_2024_thermal_original`, `kim_v5_summer`), se ejecuta un presupuesto largo (`LONG_ADAM = 8000`, `LONG_LBFGS = 100`, `LBFGS_ITERS_S4 = 10`) acoplado a:
- **Muestreo adaptativo basado en residuo (`focused=True`, `RESAMPLE_EVERY_S4 = 100`)**: redistribuye dinámicamente puntos hacia zonas con gradientes pronunciados o errores locales persistentes (Wu et al., 2023; Lu et al., 2021).
- **Criterio de parada temprana por exactitud (`AccuracyStop`)**: evalúa cada `100` pasos después de la fase Adam (`after_phase = "adam"`) si el modelo alcanza un umbral de alta precisión ($\lvert\Delta T_{\max}\rvert < 0.01\text{ K}$, $\text{NRMSE} < 0.1\,\%$, $\text{balance} < 0.5\,\%$), deteniendo el entrenamiento cuando la solución ya converge dentro de precisión numérica de ingeniería para evitar costo superfluo y pérdida de condicionamiento (Wang et al., 2023).
- La última celda genera además el **Ranking Preliminar Multicriterio de Etapa 4** unificado (`ranking.py`).

---

## 7. Motor Unificado de Ranking Multicriterio (`src/pinn_thermal/core/ranking.py`)

Para evitar criterios ad-hoc incompatibles entre etapas y alinear la evaluación tanto de arquitecturas como de perfiles de sensibilidad, se implementó un módulo único determinista en [`ranking.py`](../src/pinn_thermal/core/ranking.py) (`RankingConfig` y `aggregate_stage_ranking`), parametrizado idénticamente en todos los cuadernos `01`–`05`. Para cada corrida $r$ (evaluada sobre un caso $c$ con tiempo mediano de referencia $t_{\text{ref},c}$ entre corridas completadas de ese caso), **un menor puntaje indica mejor desempeño**:

1. **Si la corrida diverge, falla, falta o produce métricas no finitas**, recibe una penalización dura fija plus tiempo:
   $$S_{\text{run}}(r) = 120.0 + 3.0\,\ln\!\left(1 + \frac{\max(0, t_r)}{\max(t_{\text{ref},c}, 10^{-9})}\right).$$
2. **Si la corrida completa con métricas finitas**, se agregan cuatro componentes:
   - **Exactitud base adimensional normalizada por `STRICT`** (`0.05 K`, `0.25 %`, `0.5 %`):
     $$C_{\text{base}} = 2.5\,\ln\!\left(1 + \frac{\lvert\Delta T_{\max}\rvert}{0.05}\right) + 2.5\,\ln\!\left(1 + \frac{\text{NRMSE}}{0.25}\right) + 1.0\,\ln\!\left(1 + \frac{\text{Bal}}{0.5}\right).$$
   - **Sobrecosto progresivo por error severo** (exponente sublineal $0.85$ más allá de $1.0\text{ K}$ y $2.0\,\%$):
     $$C_{\text{exc}} = 3.0\left(\frac{\max(0, \lvert\Delta T_{\max}\rvert - 1.0)}{2.0}\right)^{0.85} + 3.0\left(\frac{\max(0, \text{NRMSE} - 2.0)}{2.0}\right)^{0.85}.$$
   - **Costo temporal relativo normalizado por caso**:
     $$C_{\text{time}} = 3.0\,\ln\!\left(1 + \frac{t_r}{t_{\text{ref},c}}\right).$$
   - **Penalización suave de no-convergencia y colapso físico** (si pérdida final $\ell > 1.0$, $\text{Bal} > 25\,\%$, o colapso simultáneo $\lvert\Delta T_{\max}\rvert \ge 15\text{ K}$ y $\text{Bal} \ge 40\,\%$):
     $$C_{\text{nonconv}} = 3.0\,\ln(1 + \max(0, \ell - 1.0)) + 4.0\,\ln\!\left(1 + \frac{\max(0, \text{Bal} - 25.0)}{25.0}\right) + 15.0\,\mathbb{I}_{\text{colapso}}.$$
3. **Agregación por semillas, casos y robustez entre casos físicos:**
   Para cada par `(arquitectura/perfil a, caso c)` se promedian los puntajes entre semillas obteniendo $S_{a,c}$, ponderando **casos físicos reales con $w_c = 3.0$** frente a **casos analíticos/MMS con $w_c = 1.0$** (`is_physical_case`), e incorporando explícitamente el peor caso físico con factor $0.35$:
   $$S_{\text{total}}(a) = \underbrace{\frac{\sum_{c} w_c\,S_{a,c}}{\sum_{c} w_c}}_{S_{\text{pond}}(a)} + 0.35\,\max_{c \in \mathcal{C}_{\text{fis}}} S_{a,c}.$$

4. **Interpretación de la escala y efecto de la ponderación normalizada (`3×` físicos vs. `1×` MMS):**
   - **Menor `Score_total` = mejor modelo:** $S_{\text{run}}$ y $S_{\text{total}}$ miden costo/penalización adimensional acumulada (`0` representaría error nulo y tiempo despreciable).
   - **Por qué el peso `3×` en casos físicos NO infla el puntaje:** cada caso físico multiplica por $w_c = 3.0$ en el numerador, pero **también suma $3.0$ en el denominador normalizador $\sum_c w_c$** (constante idéntica para todas las arquitecturas). En consecuencia, el promedio ponderado mantiene intacta la escala y simplemente asigna **3 veces más influencia** al error en problemas reales que al de casos analíticos/MMS. Por ejemplo, en un conjunto de `2` físicos + `2` MMS ($\sum w_c = 8$: **75 % físicos / 25 % MMS**), un **Modelo A** con $(S_{\text{fis}}=2,\,S_{\text{MMS}}=10)$ obtiene $S_{\text{pond}} = \frac{3(2)+3(2)+1(10)+1(10)}{8} = 4.0$, venciendo claramente al **Modelo B** con $(S_{\text{fis}}=10,\,S_{\text{MMS}}=2)$ que obtiene $S_{\text{pond}} = \frac{3(10)+3(10)+1(2)+1(2)}{8} = 8.0$ (sin ponderación `1:1`, ambos empatarían en `6.0`). El puntaje solo crece cuando el modelo falla precisamente en los casos físicos relevantes.
   - **Participación efectiva por etapa:** **90.0 % físicos / 10.0 % MMS** en Etapas 1 y 2 (`3×3 + 1×1 = 10`); **75.0 % / 25.0 %** en sensibilidades de Etapa 3 (`2×3 + 2×1 = 8`); **85.1 % / 14.9 %** en el catálogo completo de 29 casos en Etapas 3 y 4A (`19×3 + 10×1 = 67`); y **95.5 % / 4.5 %** en Etapa 4B (`7×3 + 1×1 = 22`).
   - Referencia completa y tabla de parámetros `RankingConfig`: [`../docs/criterio_ranking_multicriterio.md`](../docs/criterio_ranking_multicriterio.md).

---

## 8. Etapa 5 — Clasificación Oficial (`STRICT`), Consolidación Multi-Etapa e Impacto de Sensibilidades (`05`)

El cuaderno [`05`](./05_clasificacion_resultados_y_reporte_tesis.ipynb) consolida de forma determinista y auditable los resultados de las Etapas 1 a 4 (y las sensibilidades de la Etapa 3) sin seleccionar manualmente corridas favorables:

1. **Compuerta de aceptación multi-criterio (`STRICT`):**
   Una corrida solo recibe el estado `qualified` si satisface simultáneamente tres métricas complementarias frente a la referencia verificada en Etapa 0:
   - **Exactitud en cantidad de interés ingenieril:** $\lvert\Delta T_{\max}\rvert < 0.05\text{ K}$ (error máximo permitido en la temperatura pico del conductor, variable crítica que gobierna el cálculo de ampacidad y degradación del aislamiento XLPE; Anders, 2005).
   - **Fidelidad global del campo térmico:** $\text{NRMSE} < 0.25\,\%$ normalizado por la elevación térmica característica del caso (Bergman et al., 2018; Oberkampf & Roy, 2010).
   - **Consistencia conservativa física:** desbalance energético global $< 0.5\,\%$ entre potencia generada $\int Q\,d\Omega$ y flujo neto de calor saliente por la frontera $\int_{\partial\Omega} (-k\nabla T\cdot\mathbf{n})\,ds$ (Jagtap et al., 2020a; ASME V&V 20-2009).
2. **Transparencia ante fallos y corridas incompletas (prevención del sesgo de supervivencia):**
   El clasificador audita las 5 fuentes oficiales (`stage1_smoke_summary.json`, `stage2_selection_summary.json`, `stage3_multicase_smoke/summary.json`, `stage4_adaptive_campaign/summary.json` y `stage4_long_focused/summary.json`), separando explícitamente `qualified`, `requires_more_steps`, `pending_adam` (`adam_completed` en Fase 3A aún pendiente de Fase 3B) y `diverged/failed` (`status_issues`) en `CAMPAIGN_CLASSIFICATION.json` y `CAMPAIGN_REPORT.md` (con resumen desglosado por etapa, arquitectura y caso; Bouthillier et al., 2021).
3. **Publicación reproducible hacia la interfaz de usuario (`PUBLISH_BEST_TO_FRONTEND = True`):**
   Publica automáticamente el mejor artefacto completo por caso físico/analítico desde `stage4_long_focused` (y respaldo adaptativo) hacia el workspace compartido con la aplicación Streamlit.
4. **Consolidación del Ranking Multicriterio Unificado (`Etapas 1 → 5`):**
   La Celda 5 construye una tabla progresiva homogénea comparando `Etapa 1`, `Etapa 2`, `Etapa 3` (diferenciando casos cerrados `3A+3B` de cobertura total `29c` para no penalizar injustamente ejecuciones con `adam_completed`) y `Etapas 4A` / `4B`, exportando `CAMPAIGN_UNIFIED_RANKING.json`, `CAMPAIGN_UNIFIED_RANKING.md`, `campaign_unified_ranking_progression.png` y `campaign_final_stage4a_family_heatmap.png`.
5. **Auditoría aparte del impacto de las 7 sensibilidades de Etapa 3 en el ranking (Celdas 6–7):**
   Evalúa en bloque independiente los 7 estudios (`0_descomposicion` $\to$ `3d_lbfgs`) y `sensitivity_winners.json`: detecta dinámicamente los casos pivote y el presupuesto L-BFGS vigente de cada estudio (excluyendo registros históricos solo-Adam cuando existen corridas con L-BFGS), audita el mapa de calor multi-finalista (`CUSP_EXACT, DCSNN, FBPINN, M0R, M1`), ejecuta dos **análisis contrafactuales** —(i) sustituyendo las variantes ganadoras `3d_lbfgs` en los casos pivote y (ii) proyectando el ajuste en los casos cerrados `3A+3B` de la Etapa 3— y exporta `CAMPAIGN_STAGE3_SENSITIVITY_RANKING_IMPACT.json`, `CAMPAIGN_STAGE3_SENSITIVITY_RANKING_IMPACT.md` (presentando además el veredicto en Markdown formateado en el cuaderno) y `campaign_stage3_sensitivity_ranking_impact.png`.

### 8.1 Mejoras FEM-inspiradas implementadas (#4–#6), inicializadores híbridos y líneas futuras (#1–#3)
- **Mejoras FEM-inspiradas integradas en el núcleo (`problem.py`, `objective.py`, `transfer.py`, `trainer.py`) y configuradas en `01_`–`04_`:** sin añadir nuevas arquitecturas (se mantienen exactamente `18` registradas en `ModelRegistry`) ni utilizar etiquetas FEM en la pérdida (*strong-form physics-only*), se implementaron tres mejoras transversales activables desde Celda 1 de los cuadernos de campaña (y evaluables en corridas limpias con `OVERWRITE = True` o nuevo `CAMPAIGN_TAG`):
  - **(#4) Mapeo conforme `trench_conformal` y fronteras artificiales DtN:** `input_normalization="trench_conformal"` aplica una coordenada $\operatorname{asinh}$ $C^\infty$ suave (`0.10·Δ`) centrada en la zanja únicamente en dominios rectangulares extensos (`area_ratio > 60000`, idéntica a lineal en MMS/compactos) y `dtn_farfield_admittance` provee admitancias Kelvin/Kennelly opcionales (`dtn_farfield_sides`) para bordes exteriores truncados *(expuestos como switches opt-in en Celda 1 para estudios de ablación, manteniéndose `"region_coordinates"` por defecto tras la validación A/B en [`docs/resultados_ab_mejoras_pinn.md`](../docs/resultados_ab_mejoras_pinn.md))*.
  - **(#5) Cuadratura ponderada por área y atenuación de esquina:** `corner_attenuation_beta=1.0` atenúa suavemente ($\tanh(d_c/\ell_c)^\beta$) los vértices Dirichlet–Robin incompatibles **(activo por defecto en `01_`–`04_`)**, y `area_quadrature=True` compensa el sesgo de muestreo mixto log-radial mediante pesos Jacobianos suavizados $\sqrt{w}\in[0.25, 2.5]$ *(opt-in `False` por defecto en Celda 1 tras el A/B en `kim_2024`)*.
  - **(#6) Precondicionamiento `ENGD` y Multigrid de 2 niveles vía `ChainedPINN`:** `first_order_optimizer="ENGD"` incorpora precondicionamiento dual Gauss-Newton sobre $\sqrt{k}\nabla T$ **(compitiendo activamente en la sensibilidad `3a_optimizador` de [`03`](./03_smoke_multicaso_semillas.ipynb))**; `multigrid_2level=True` automatiza un entrenamiento grueso-a-fino mediante `ChainedPINN` vectorizado con `field_batched` **(activo por defecto en corridas largas `4B` de [`04`](./04_campana_adaptativa_y_corridas_largas.ipynb), preservando BCs exactas mediante combinación afín cuando ambas etapas son `exact_boundary`)**.
- **Inicializadores híbridos (`RBFFDInitializer` / `FEMInitializer` y `ChainedPINN`):** implementados en `rbf_init.py` y `transfer.py` como opciones **desactivadas por defecto** (`TrainConfig.initializer = None`) para preservar la campaña principal 100 % *physics-only*; pueden evaluarse en ablaciones separadas (p. ej. `P2.1` `rbf_pretrain float64` validado en [`docs/resultados_ab_mejoras_pinn.md`](../docs/resultados_ab_mejoras_pinn.md)).
- **Líneas futuras estructurales inspiradas en FEM $P_2$ (fuera del alcance del paradigma fuerte actual):** quedan explícitamente para investigación futura los tres desarrollos que sí cambian el paradigma fuerte o la partición geométrica del catálogo: **(1)** formulación variacional débil $H^1$ (`Energy-PINN` / `Deep Ritz` / `VPINN`) con cuadratura polar; **(2)** condensación analítica de capas metálicas/aislantes internas mediante resistencia térmica radial (`55 -> 7` regiones); y **(3)** AMR neural con inserción dinámica de capacidad local en `FBPINN`.
- **Guía operativa de combinaciones válidas y estudios derivados:** véase [`../docs/guia_combinaciones_opciones.md`](../docs/guia_combinaciones_opciones.md) para la matriz completa de combinaciones recomendadas (incluyendo la precisión mixta `dtype="float32"` + `lbfgs_dtype="float64"`) y alertas de configuración incompatibles o subóptimas (`focused+focus_surfaces+energy`, `attention+lbfgs`, `trench_conformal+area_quadrature`, `multigrid_2level` en presupuestos cortos, `dtn_farfield_sides` frente a FEM estándar y resolución de grilla para `Tmax`); y [`../notebooks/04A_ampacidad_inversa_y_parametrica.ipynb`](../notebooks/04A_ampacidad_inversa_y_parametrica.ipynb) para el contraste de ampacidad inversa conjunta $(\theta, I)$ frente a Newton-FD y referencia FEM $P_2$.

---

## 9. Referencias Bibliográficas Consolidadas

### Verificación, Validación, MMS e Independencia de Malla FEM
- **ASME (2009).** *ASME V&V 20-2009: Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer.* American Society of Mechanical Engineers.
- **Baratta, I. A., Dean, J. P., Dokken, J. S., Habera, M., Hale, J. S., Richardson, C. N., Rognes, M. E., Scroggs, M. W., Sime, N., & Wells, G. N. (2023).** DOLFINx: The next generation FEniCS problem solving environment. *Zenodo*. DOI: `10.5281/zenodo.10447666`. *(Clave BibTeX en tesis: `baratta2023dolfinx`)*
- **Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008).** Procedure for estimation and reporting of uncertainty due to discretization in CFD applications. *Journal of Fluids Engineering (ASME)*, 130(7), 078001. DOI: `10.1115/1.2960953`.
- **Geuzaine, C., & Remacle, J.-F. (2009).** Gmsh: A 3-D finite element mesh generator with built-in pre- and post-processing facilities. *International Journal for Numerical Methods in Engineering*, 79(11), 1309–1331. DOI: `10.1002/nme.2579`. *(Clave BibTeX: `geuzaine2009gmsh`)*
- **Oberkampf, W. L., & Roy, C. J. (2010).** *Verification and Validation in Scientific Computing.* Cambridge University Press. DOI: `10.1017/CBO9780511760396`.
- **Roache, P. J. (1994).** Perspective: A method for uniform reporting of grid refinement studies. *Journal of Fluids Engineering (ASME)*, 116(3), 405–413. DOI: `10.1115/1.2910291`.
- **Roache, P. J. (1998).** *Verification and Validation in Computational Science and Engineering.* Hermosa Publishers.
- **Salari, K., & Knupp, P. (2000).** *Code verification by the method of manufactured solutions* (Technical Report SAND2000-1444). Sandia National Laboratories.

### Arquitecturas PINN, Optimizadores, Activaciones, Muestreo Adaptativo y Cribado Experimental
- **Bouthillier, X., Delaunay, P., Bronzi, M., et al. (2021).** Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems (MLSys 2021)*. DOI: `10.48550/arXiv.2103.03098`.
- **Byrd, R. H., Lu, P., Nocedal, J., & Zhu, C. (1995).** A limited memory algorithm for bound constrained optimization. *SIAM Journal on Scientific Computing*, 16(5), 1190–1208. DOI: `10.1137/0916069`. *(Clave BibTeX: `byrd1995lbfgsb`)*
- **Dozat, T. (2016).** Incorporating Nesterov momentum into Adam. *ICLR 2016 Workshop Track*. *(Fundamento de `NAdam`)*
- **Elfwing, S., Uchibe, E., & Doya, K. (2018).** Sigmoid-weighted linear units for neural network function approximation in reinforcement learning. *Neural Networks*, 107, 3–11. DOI: `10.1016/j.neunet.2017.12.012`. *(Fundamento de `SiLU` / Swish)*
- **Gladstone, R. J., Nabian, M. A., Sukumar, N., Srivastava, A., & Meidani, H. (2022).** FO-PINNs: A first-order formulation for physics informed neural networks. *arXiv preprint arXiv:2210.14320*. DOI: `10.48550/arXiv.2210.14320`.
- **Hu, W.-F., Lin, T.-S., & Lai, M.-C. (2022).** A discontinuity capturing shallow neural network for elliptic interface problems. *Journal of Computational Physics*, 469, 111576. DOI: `10.1016/j.jcp.2022.111576`. *(Clave BibTeX: `hu2022dcsnn`)*
- **Jagtap, A. D., Kharazmi, E., & Karniadakis, G. E. (2020a).** Conservative physics-informed neural networks on discrete domains for conservation laws: Applications to forward and inverse problems. *Computer Methods in Applied Mechanics and Engineering*, 365, 113028. DOI: `10.1016/j.cma.2020.113028`. *(Clave BibTeX: `jagtap2020cpinn`)*
- **Jagtap, A. D., & Karniadakis, G. E. (2020b).** Extended physics-informed neural networks (XPINNs): A generalized space-time domain decomposition based deep learning framework for nonlinear partial differential equations. *Communications in Computational Physics*, 28(5), 2002–2041. DOI: `10.4208/cicp.OA-2020-0164`. *(Clave BibTeX: `jagtap2020xpinn`)*
- **Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., & Bernstein, J. (2024).** Muon: An optimizer for hidden layers in neural networks. *(Implementación `torch.optim.Muon` evaluada en `3a_optimizador`)*
- **Kingma, D. P., & Ba, J. (2015).** Adam: A method for stochastic optimization. *ICLR 2015* (`arXiv:1412.6980`). *(Clave BibTeX: `kingma2015adam`)*
- **Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. (2018).** Hyperband: A novel bandit-based approach to hyperparameter optimization. *Journal of Machine Learning Research*, 18(185), 1–52 (`arXiv:1603.06560`).
- **Liu, D. C., & Nocedal, J. (1989).** On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, 45(1–3), 503–528. DOI: `10.1007/BF01589116`. *(Clave BibTeX: `liu1989lbfgs`)*
- **Loshchilov, I., & Hutter, F. (2017).** SGDR: Stochastic gradient descent with warm restarts. *ICLR 2017* (`arXiv:1608.03983`). *(Clave BibTeX: `loshchilov2017sgdr`)*
- **Loshchilov, I., & Hutter, F. (2019).** Decoupled weight decay regularization. *ICLR 2019* (`arXiv:1711.05101`). *(Fundamento de `AdamW`)*
- **Lu, L., Meng, X., Mao, Z., & Karniadakis, G. E. (2021).** DeepXDE: A deep learning library for solving differential equations. *SIAM Review*, 63(1), 208–228. DOI: `10.1137/19M1274067`. *(Clave BibTeX: `lu2021deepxde`)*
- **Markidis, S. (2021).** The old and the new: Can physics-informed deep-learning replace traditional linear solvers? *Frontiers in Big Data*, 4, 669097. DOI: `10.3389/fdata.2021.669097`.
- **Moseley, B., Markham, A., & Nissen-Meyer, T. (2023).** Finite basis physics-informed neural networks (FBPINNs): A scalable domain decomposition approach for solving differential equations. *Advances in Computational Mathematics*, 49, 62. DOI: `10.1007/s10444-023-10065-9`. *(Clave BibTeX: `moseley2023fbpinn`; extensión aditiva `trench_zoom` basada en Dolean et al., 2024, *CMAME* 429, 117116, DOI `10.1016/j.cma.2024.117116`)*
- **He, J.-X., Zhang, Y., Ding, J.-J., et al. (2026).** Layer-aware physics-informed neural networks with condition embedding for electro-thermal coupled temperature-field modeling of XLPE HVDC cables. *Energies*, 19(16), 3788. DOI: `10.3390/en19163788`. *(Antecedente 2026 en sección de cable aislado; no cubre zanjas 2D estratificadas ni física pura $w_d=0$)*
- **Musoke, L. L. (2026).** GridForge: An open physics-informed digital twin and benchmark suite for UK 11 kV underground distribution cables. *arXiv:2611.23241*. *(Antecedente 2026 sobre balances algebraicos IEC 60287/60853)*
- **Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).** Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707. DOI: `10.1016/j.jcp.2018.10.045`. *(Clave BibTeX: `raissi2019`)*
- **Sitzmann, V., Martel, J. N. P., Bergman, A. W., Lindell, D. B., & Wetzstein, G. (2020).** Implicit neural representations with periodic activation functions. *NeurIPS 2020* (`arXiv:2006.09661`). *(Fundamento de activación `sin` / SIREN)*
- **Sukumar, N., & Srivastava, A. (2022).** Exact imposition of boundary conditions with distance functions in physics-informed deep neural networks. *Computer Methods in Applied Mechanics and Engineering*, 389, 114333. DOI: `10.1016/j.cma.2021.114333`. *(Clave BibTeX: `sukumar2022exact`)*
- **Tseng, Y.-H., Lin, T.-S., Hu, W.-F., & Lai, M.-C. (2023).** A cusp-capturing PINN for elliptic interface problems. *Journal of Computational Physics*, 491, 112359. DOI: `10.1016/j.jcp.2023.112359`. *(Clave BibTeX: `tseng2023cusp`)*
- **Wang, S., Sankaran, S., Wang, H., & Perdikaris, P. (2023).** An expert's guide to training physics-informed neural networks. *arXiv preprint arXiv:2308.08468*.
- **Wang, S., Teng, Y., & Perdikaris, P. (2021).** Understanding and mitigating gradient flow pathologies in physics-informed neural networks. *SIAM Journal on Scientific Computing*, 43(5), A3055–A3081. DOI: `10.1137/20M1318043`. *(Clave BibTeX: `wang2021gradient`)*
- **Wu, C., Zhu, M., Tan, Q., Kartha, Y., & Lu, L. (2023).** A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks. *Computer Methods in Applied Mechanics and Engineering*, 403, 115671. DOI: `10.1016/j.cma.2022.115671`.

### Transferencia de Calor e Ingeniería Térmica de Cables Subterráneos
- **Anders, G. J. (2005).** *Rating of Electric Power Cables in Unfavorable Thermal Environment.* IEEE Press / Wiley. DOI: `10.1109/9780471718741`. *(Clave BibTeX: `anders2005`)*
- **Aras, F., Oysu, C., & Yilmaz, G. (2005).** An investigation of the thermal properties of underground power cables using the finite element method. *Electric Power Components and Systems*, 33(11), 1207–1217. DOI: `10.1080/15325000590964425`. *(Clave BibTeX: `aras2005`)*
- **Bergman, T. L., Lavine, A. S., Incropera, F. P., & DeWitt, D. P. (2018).** *Fundamentals of Heat and Mass Transfer* (8th ed.). Wiley. *(Clave BibTeX: `bergman2018heat`)*
- **CIGRÉ Working Group B1.56 (2020).** *Update of service experience of HV underground and submarine cable systems* (Technical Brochure 815). *(Clave BibTeX: `cigre2020tb815`)*
- **CIGRÉ Working Group B1.87 (2025).** *Technical Brochure 963* (benchmark analítico `annulus`, pp. 52–55).
- **Kim, J., et al. (2025).** Evaluación térmica de cables en suelos estratificados y rellenos con contraste de conductividad. *Geothermics*, 125, 103151. DOI: `10.1016/j.geothermics.2024.103151`. *(Clave BibTeX: `kim2025`)*

> **Nota para integración en LaTeX:** las claves indicadas entre paréntesis ya están disponibles en `documento_tesis_borrador/referencias.bib`; para el capítulo de Metodología en LaTeX solo haría falta añadir las entradas de V&V, optimizadores, activaciones y benchmarks recientes (`roache1994gci`, `roache1998vv`, `celik2008gci`, `asme2009vv20`, `oberkampf2010vv`, `salari2000mms`, `li2018hyperband`, `wang2023experts`, `wu2023adaptive`, `markidis2021oldnew`, `bouthillier2021variance`, `dozat2016nadam`, `loshchilov2019adamw`, `jordan2024muon`, `sitzmann2020siren`, `elfwing2018silu`, `cigre2025tb963`) si aún no constan en tu `.bib`.
