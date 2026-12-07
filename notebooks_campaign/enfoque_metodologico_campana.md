# Enfoque Metodológico de la Campaña Experimental (`PINN_V4`, Cuadernos `00`–`05`)

Este documento formaliza el diseño experimental, los criterios cuantitativos de decisión y el sustento bibliográfico de la campaña computacional implementada en los cuadernos `00` a `05` de `notebooks_campaign/`, estructurado para su incorporación directa en el capítulo de **Metodología** de la tesis.

---

## 1. Diseño Experimental en Embudo Multifidelidad

Evaluar de manera exhaustiva todas las combinaciones posibles de diseño en física informada por redes neuronales (PINN) —10 arquitecturas candidatas, 2 configuraciones de pérdida energética (`with_energy` y `no_energy`), 29 problemas térmicos de cables subterráneos y casos de referencia manufacturados, y 3 semillas estocásticas— implicaría $10 \times 2 \times 29 \times 3 = 1\,740$ entrenamientos completos de larga duración ($8\,000$ iteraciones Adam + L-BFGS). Desde el punto de vista metodológico y computacional, un diseño factorial completo a presupuesto máximo resulta ineficiente porque asigna el mismo costo de cómputo a formulaciones que divergen tempranamente o quedan mal condicionadas ante discontinuidades de conductividad térmica ($k_1 \neq k_2$).

Por ello, la campaña adopta un **diseño secuencial en embudo de fidelidad creciente** (*multi-fidelity funnel screening*), análogo a los esquemas de reducción progresiva basados en bandidos y *successive halving* para selección de modelos e hiperparámetros (Li et al., 2018) y a las guías especializadas de entrenamiento de PINNs (Wang et al., 2023). Cada etapa incrementa progresivamente la cobertura de casos, la diversidad de semillas y el presupuesto de optimización mientras poda de forma trazable las arquitecturas no competitivas o inestables:

```mermaid
flowchart TD
    E0["Etapa 0: Auditoría MMS e Independencia de Malla FEM P2 (Cuaderno 00)"]
    E1["Etapa 1: Smoke Test de 10 Arquitecturas en 4 Casos Pivote (Cuaderno 01)"]
    E2["Etapa 2: Cribado Dual with/no energy y Poda Acotada a 5 Modelos (Cuaderno 02)"]
    E3["Etapa 3: Generalización Multicaso en 29 Dominios y 3 Semillas (Cuaderno 03)"]
    E4A["Etapa 4A: Bloques Adaptativos Reanudables Adam -> L-BFGS (Cuaderno 04)"]
    E4B["Etapa 4B: Corridas Largas 8000+20 con AccuracyStop (Cuaderno 04)"]
    E5["Etapa 5: Clasificación STRICT y Reporte Reproducible (Cuaderno 05)"]

    E0 -->|"Referencias exactas y FEM verificadas"| E1
    E1 -->|"Sanidad numérica y estabilidad"| E2
    E2 -->|"promoted_models.json (<= 5 modelos + modo energy)"| E3
    E3 -->|"Cobertura 29 casos x 3 semillas"| E4A
    E2 -->|"1-2 finalistas"| E4B
    E4A --> E5
    E4B --> E5
```

### Tabla resumen del protocolo experimental (`RUN_MODE = "full_campaign"` vs. `"demo_fast"`)

| Etapa | Cuaderno | Propósito metodológico | Cobertura (`full_campaign`) | Presupuesto (`full_campaign`) | Criterio de compuerta / salida |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | `00_auditoria_y_referencias_fem_wsl.ipynb` | Verificación de código (MMS) y verificación de solución (independencia de malla FEM P2) | `9` MMS + catálogo FEM (`29` casos si `INCLUDE_ANALYTIC_IN_FEM_AUDIT=True`, o `20` no analíticos) | Progresión `L1` $\to$ `L8` ($r_{\text{nom}} = 1.65$, acotado por `2M` DOFs) | $\text{NRMSE} < 0.125\,\%$ y $|\Delta T_{\max}| < 0.025\text{ K}$ (`2×` más estricto que `STRICT`); retiene $L_k$ (PINN usa solución analítica cuando existe) |
| **1** | `01_smoke_test_arquitecturas.ipynb` | Prueba exploratoria de estabilidad numérica y ausencia de explosión de gradientes | `10` arquitecturas $\times$ `4` casos pivote | `1200 Adam + 10 L-BFGS` (`width=24`, `depth=2`) | `DivergenceGuard`; señal inicial de factibilidad (`demo_fast`: `5` modelos $\times$ `3` casos, `250+10`) |
| **2** | `02_screening_seleccion_modelos_1200_50.ipynb` | Ablación dual `energy` y selección cuantitativa para poda acotada | `10` arquitecturas $\times$ `2` modos `energy` $\times$ `4` casos | `4000 Adam + 200 L-BFGS` (`demo_fast`: `400+15`) | Puntaje compuesto $\log(1 + e/\tau)$ + sanidad en `mms_sine`; promueve $\le 5$ modelos y `2` finalistas |
| **3** | `03_smoke_multicaso_semillas.ipynb` | Evaluación de generalización geométrica/material y varianza entre semillas | $\le 5$ promovidos $\times$ `29` casos $\times$ `3` semillas | `800 Adam + 50 L-BFGS` (`demo_fast`: `60+5`, `7` casos, `1` semilla) | Métricas por caso/semilla y tasas de calificación `STRICT` |
| **4A** | `04_campana_adaptativa_y_corridas_largas.ipynb` | Convergencia adaptativa por bloques con promoción temprana a L-BFGS | $\le 5$ promovidos $\times$ `29` casos $\times$ `3` semillas | `ADAM=(500,500,500)` $\to$ `LBFGS=(50,50,50,50)` | Salto a L-BFGS si alcanza `RELAXED = 2 × STRICT`; parada si cumple `STRICT` |
| **4B** | `04_campana_adaptativa_y_corridas_largas.ipynb` | Techo de precisión en corridas largas profundas | `2` finalistas $\times$ `6` casos representativos | `8000 Adam + 20 L-BFGS` (`demo_fast`: `120+15`) | `AccuracyStop` (`|\Delta T_{\max}| < 0.01\text{ K}$, `NRMSE < 0.1 %`, `balance < 0.5 %`) |
| **5** | `05_clasificacion_resultados_y_reporte_tesis.ipynb` | Auditoría final y consolidación estadística sin sesgo de supervivencia | Todos los `summary.json` de Etapas 1–4 | Posprocesamiento determinista | `STRICT`: $|\Delta T_{\max}| < 0.05\text{ K}$, $\text{NRMSE} < 0.25\,\%$, balance $< 0.5\,\%$ |

---

## 2. Etapa 0 — Verificación de Código (MMS) y Verificación de Solución FEM Independiente de Malla (`00`)

En verificación y validación científica (**ASME V&V 20-2009**; Oberkampf & Roy, 2010), antes de evaluar la exactitud de modelos sustitutivos o redes neuronales físicas, se deben separar y controlar dos fuentes de error en las soluciones de referencia: el error de implementación del modelo matemático (*code verification*) y el error de discretización espacial del solucionador de referencia (*solution verification*).

### 2.1 Verificación de código mediante el Método de Soluciones Manufacturadas (MMS)
Para los problemas con solución analítica cerrada (`benchmarks/mms_*` y `annulus`), el cuaderno `00` ejecuta una auditoría matemática independiente previa al entrenamiento evaluando:
1. El residuo fuerte de la ecuación de conducción de calor en régimen estacionario $-\nabla\cdot(k\nabla T_{\text{exact}}) - Q = 0$ mediante diferencias finitas centradas sobre puntos interiores seguros del dominio, exigiendo $\max |r| \le 10^{-3}\,\max(|Q|, 1)$.
2. La consistencia exacta de las condiciones de frontera Dirichlet respecto a $T_{\text{exact}}$ dentro de $10^{-4}\,\max(\Delta T_{\text{escala}}, 1)$.

Este procedimiento implementa directamente el **Método de Soluciones Manufacturadas (MMS)** sistematizado por Salari & Knupp (2000) y Roache (1998) para certificar que las expresiones simbólicas de conductividad $k(x,y)$, fuente $Q(x,y)$ y frontera están libres de errores de codificación o inconsistencias de unidades.

### 2.2 Verificación de solución FEM P2 e independencia de malla progresiva
Para los casos de ingeniería real de cables subterráneos y dominios heterogéneos sin solución analítica cerrada, las referencias numéricas se generan con elementos finitos triangulares cuadráticos de Lagrange (**$P_2$**) mediante **Gmsh** (Geuzaine & Remacle, 2009) y **FEniCSx/DOLFINx** con factorización directa LU **PETSc/MUMPS** (Baratta et al., 2023). Adicionalmente, con `INCLUDE_ANALYTIC_IN_FEM_AUDIT = True` en el cuaderno `00`, el estudio de independencia FEM $P_2$ también se ejecuta sobre los 9 casos con solución analítica cerrada (`annulus` y `mms_*`) como verificación cuantitativa del propio solver FEM frente a la verdad exacta (`FEM vs Exacta` en `mesh_independence.json`), manteniendo siempre la solución analítica exacta como referencia oficial al evaluar las PINN en las Etapas `01`–`05`.

Utilizar un único nivel fijo de mallado (como `L1` sin contraste) introduce un sesgo de discretización no cuantificado —por ejemplo, en el caso `cable_disk`, la malla gruesa `L1` subestima el punto caliente $T_{\max}$ en $\approx 0.61\text{ K}$ respecto al límite continuo extrapolado, un error superior en un orden de magnitud a la tolerancia de tesis de `0.05 K`—. Para eliminar este sesgo sin incurrir en mallas innecesariamente costosas en los 20 casos FEM, se adopta un **estudio progresivo de independencia de malla con retención de la malla óptima menor**:

1. **Razón de refinamiento geométrico ($r_{\text{nom}} = 1.65$):**
   En `pinn_thermal.fem.mesh_resolution`, los niveles discretos `L1` (bajo/grueso), `L2` (medio), `L3` (alto), `L4` y sucesivos hasta `L8` (sujetos a la guarda de memoria `MESH_MAX_NEXT_DOFS = 2_000_000`) escalan el tamaño característico de elemento como $h_{k+1} = h_k / r_{\text{nom}}$ con $r_{\text{nom}} = 1.65$ (equivalente a un factor $\approx r_{\text{nom}}^2 \approx 2.72\times$ en número de celdas y grados de libertad en 2D).
   - *Justificación frente a $+50\,\%$ ($r=1.5$) y el doble ($r=2.0$):* los estándares editoriales ASME para estimación de incertidumbre de discretización recomiendan $r > 1.3$ para asegurar que la diferencia entre mallas consecutivas domine sobre el error de redondeo y de resolución (Celik et al., 2008; Roache, 1998; Oberkampf & Roy, 2010). Un factor lineal de $r = 2.0$ cuadruplicaría los DOFs por nivel ($4\times$) en 2D, saturando rápidamente la memoria del solver directo LU MUMPS en geometrías multiconductor de 13–55 regiones (`aras_flat`, `kim_layered`). El valor $r_{\text{nom}} = 1.65$ (cercano al rango práctico $1.5$–$\sqrt{2}$ recomendado en ingeniería) mantiene la consistencia geométrica de `mesh_resolution.py`, garantiza $r_{\text{eff}} > 1.6 > 1.3$ en todos los niveles y acota el crecimiento de memoria entre saltos.
2. **Evaluación sobre malla común y criterio dual de convergencia (`2×` más exigente que las PINN):**
   En cada salto consecutivo $(L_k, L_{k+1})$, ambos campos nodales $P_2$ se proyectan sobre los mismos puntos de evaluación física (`problem.evaluation()`) y se comprueban simultáneamente dos métricas globales y locales con factor de seguridad `MESH_SAFETY_FACTOR = 0.5`:
   $$\text{NRMSE}(T_{L_k}, T_{L_{k+1}}) < 0.125\,\%, \qquad |\Delta T_{\max}(L_k, L_{k+1})| = \max\!\left(|T_{\max}^{\text{DOF},k} - T_{\max}^{\text{DOF},k+1}|,\; |T_{\max}^{\text{eval},k} - T_{\max}^{\text{eval},k+1}|\right) < 0.025\text{ K},$$
   es decir, **la mitad de la tolerancia máxima admitida para las redes PINN** (`0.25 %` y `0.05 K`). Desde la perspectiva de ASME V&V 20-2009 y Oberkampf & Roy (2010), fijar una tolerancia de referencia al menos $2\times$ más estricta que la compuerta de validación del modelo evaluado evita que el error de discretización del "ground truth" numérico contamine o distorsione las comparaciones frente al umbral objetivo; asimismo, controlar tanto `NRMSE` global como $T_{\max}$ resguarda la variable crítica de diseño de ampacidad (Anders, 2005).
3. **Regla de parada y retención de la malla de menor resolución ($L_k$):**
   El algoritmo parte en `L1` y compara `(L1, L2)`. Si cumple ambos umbrales, detiene el refinamiento y **retiene `L1`** como referencia oficial verificada por `L2`; de lo contrario avanza a `(L2, L3)`, `(L3, L4)`, ..., hasta `(L7, L8)` (resguardado por `MESH_MAX_NEXT_DOFS = 2_000_000`), reteniendo siempre la malla más gruesa del primer par convergente —o la más fina alcanzada si agota el techo de niveles o memoria—. Este principio optimiza el costo de interpolación y almacenamiento sin comprometer la cota de error de discretización (Roache, 1998).
4. **Cuantificación formal mediante Índice de Convergencia de Malla (GCI):**
   Para mallas 2D no estructuradas, se calcula la razón efectiva $r_{\text{eff}} = (N_{\text{celdas},k+1} / N_{\text{celdas},k})^{1/2}$ (Celik et al., 2008). En comparaciones de dos niveles se reporta el GCI de Roache (1994, 1998) tanto fino como grueso con factor de seguridad conservador $F_s = 3.0$ y orden formal $p = 2.0$ (conservador frente al orden teórico $p = 3$ de elementos $P_2$ en norma $L_2$ debido a bordes curvos e interfaces discontinuas):
   $$\text{GCI}_{\text{fine}} = \frac{F_s\,|\varepsilon|}{r_{\text{eff}}^p - 1}, \qquad \text{GCI}_{\text{coarse}} = \frac{F_s\,r_{\text{eff}}^p\,|\varepsilon|}{r_{\text{eff}}^p - 1}.$$
   Cuando el algoritmo evalúa tres o más mallas consecutivas (por ejemplo `L3`–`L4`–`L5`), se calcula además el orden aparente observado $p_{\text{obs}}$, el valor extrapolado de Richardson $T_{\max,\text{ext}}$ y la banda $\text{GCI}_{\text{fine}}$ de tres mallas ($F_s = 1.25$) siguiendo el algoritmo de punto fijo de Celik et al. (2008). En la verificación ejecutada sobre `cable_disk` con el criterio `2×` más exigente (`NRMSE < 0.125 %` y `|ΔTmax| < 0.025 K`), el par `(L4, L5)` convergió reteniendo **`L4`** (`150 429` DOFs, verificada con `L5` de `406 089` DOFs; $r_{\text{eff}} = 1.644$, $\text{NRMSE} = 0.00545\,\%$, $|\Delta T_{\max}| = 0.01935\text{ K}$) y la tríada `L3–L4–L5` mostró convergencia monótona con $p_{\text{obs}} = 2.082$, relación asintótica $= 1.0000$, $T_{\max,\text{ext}} = 138.982\ ^\circ\text{C}$ y $\text{GCI}_{\text{coarse}}(L_4) = 0.0375\text{ K}$ ($\text{GCI}_{\text{fine}}(L_5) = 0.0134\text{ K}$).

---

## 3. Etapa 1 — Prueba Exploratoria (*Smoke Test*) de 10 Arquitecturas (`01`)

Antes de comprometer horas de cómputo en entrenamientos prolongados, la Etapa 1 ejecuta una prueba diagnóstica rápida de **todas las 10 familias arquitectónicas** implementadas en `pinn_thermal.models` (`M0`, `M1`, `M2`, `DCSNN`, `M0R`, `CUSP`, `CUSPR`, `FBPINN`, `M1_EXACT`, `CUSP_EXACT`) sobre **4 casos pivote** de complejidad física creciente:
- `mms_sine`: solución suave manufacturada de referencia analítica (verifica implementación de PDE y derivadas automáticas; Raissi et al., 2019).
- `cable_disk`: conductor circular embebido en suelo con discontinuidad de conductividad térmica $k$ e interfaz curva.
- `xlpe_single`: cable XLPE monocore multicapa (5 regiones concéntricas con fuerte contraste material y capas delgadas).
- `aras_flat`: disposición trifásica plana de 13 regiones con múltiples fuentes de calor acopladas (Aras et al., 2005).

La inclusión conjunta de estas familias responde a la taxonomía teórica de PINNs para ecuaciones elípticas con interfaces discontinuas: formulaciones estándar y residuales (`M0`, `M0R`, `M1`), formulaciones mixtas flujo-temperatura de primer orden (`M2` / FO-PINNs; Gladstone et al., 2022), redes con captura de discontinuidades e interfaces (`DCSNN`; Hu et al., 2022), características de cúspide no suaves en $\phi(x,y)=0$ (`CUSP`, `CUSPR`; Tseng et al., 2023), descomposición espectral/espacial en subdominios superpuestos (`FBPINN`; Moseley et al., 2023) y ansatz con imposición exacta de condiciones de borde por funciones de distancia (`M1_EXACT`, `CUSP_EXACT`; Sukumar & Srivastava, 2022).

El presupuesto se acota deliberadamente (`1200 Adam + 10 L-BFGS`, red `width=24`, `depth=2` en `full_campaign`) activando:
- **Muestreo adaptativo focalizado (`focused=True`, `resample_every=100`)**: concentra puntos de colocación en regiones e interfaces con mayor residuo PDE, lo cual acelera la detección temprana de convergencia o patología frente al muestreo uniforme fijo (Wu et al., 2023; Lu et al., 2021).
- **Guarda temprana de divergencia (`DivergenceGuard`) y reintento controlado**: aborta corridas con pérdida o gradientes no finitos (`NaN`/`Inf` de forma inmediata) y aplica paciencia configurable (`patience=3`, `check_every_adam="auto"` $\to 50$ en CPU y `None` en GPU; `check_every_lbfgs=None`, con reducción tensorial única en `check_gradients`) para evitar falsos abortos y sincronizaciones GPU↔CPU innecesarias tras oscilaciones transitorias de remuestreo, permitiendo además la política uniforme `RETRY_DIVERGED` en los cuadernos. La orquestación computacional multi-caso (`ParallelRunner`, `USE_PARALLEL=True`) y la aceleración intra-caso en 3 niveles para ejecución individual (`USE_PARALLEL=False`) preservando equivalencia numérica (`< 1e-10` en `float64`) se detallan en [`../docs/estrategia_paralelizacion.md`](../docs/estrategia_paralelizacion.md).

---

## 4. Etapa 2 — Cribado Cuantitativo Dual (`with_energy` vs. `no_energy`) y Poda Acotada (`02`)

La Etapa 2 constituye el filtro de selección cuantitativa previa a la campaña multicaso. Su diseño incorpora cuatro decisiones metodológicas clave:

1. **Ablación sistemática del término energético global (`with_energy` vs. `no_energy`):**
   Cada arquitectura candidata se entrena en dos pasadas independientes: con conservación energética integral activa (`energy = 100.0`, inspirada en los PINNs conservativos cPINN; Jagtap et al., 2020a) y sin ella (`energy = 0.0`), manteniendo en ambos casos la continuidad de flujo normal en interfaces (`interface_flux = 100.0`). El análisis empírico en PINNs demuestra que añadir términos globales de penalización puede mejorar el balance de flujo pero también inducir rigidez espectral o conflictos de gradientes entre pérdidas (Wang et al., 2021, 2023). Por ello, cada arquitectura conserva explícitamente su mejor modo energético en `promoted_models.json` en lugar de imponer una ponderación rígida única.
2. **Optimización híbrida en dos fases (`Adam + CosineAnnealingLR` $\to$ `L-BFGS`):**
   Con un presupuesto intermedio (`4000 Adam + 200 L-BFGS`), Adam explora de forma robusta las primeras cuencas no convexas de la función objetivo (Kingma & Ba, 2015) con decaimiento cosenoidal de tasa de aprendizaje (Loshchilov & Hutter, 2017), mientras que L-BFGS con búsqueda lineal *strong Wolfe* (Liu & Nocedal, 1989; Byrd et al., 1995) realiza el refinamiento cuasi-Newton final necesario para reducir el residuo PDE varios órdenes de magnitud, estrategia recomendada en la literatura de solvers PINN (Markidis, 2021; Wang et al., 2023).
3. **Puntaje compuesto logarítmico adimensional y compuerta de sanidad:**
   Para rankear arquitecturas heterogéneas sin que un único caso atípico o una métrica en distinta escala física domine la selección, se normaliza cada error respecto a su umbral oficial (`STRICT_CRITERIA`) y se agrega mediante transformación logarítmica:
   $$S_{\log} = \ln\!\left(1 + \frac{|\Delta T_{\max}|}{0.05\text{ K}}\right) + \ln\!\left(1 + \frac{\text{NRMSE}}{0.25\,\%}\right) + \ln\!\left(1 + \frac{\text{Balance}}{0.5\,\%}\right).$$
   Adicionalmente, se exige superar una **compuerta de sanidad** sobre el problema analítico suave `mms_sine`: toda arquitectura que no logre resolver con precisión aceptable el caso más regular queda descartada antes de pasar a geometrías complejas.
4. **Poda acotada (*successive halving*):**
   Solo las **5 mejores arquitecturas** (`promoted_models`) avanzan a la cobertura extensiva de las Etapas 3 y 4A, y los **2 finalistas principales** (`long_run_finalists`) a las corridas largas de la Etapa 4B, concentrando el cómputo en los modelos con mayor eficiencia precisión–costo (Li et al., 2018).

---

## 5. Etapa 3 — Validación de Generalización Multicaso (`29` Casos) y Robustez Multi-Semilla (`03`)

Superado el cribado sobre 4 casos pivote, la Etapa 3 evalúa la capacidad de **generalización fuera del conjunto de selección** de los $\le 5$ modelos promovidos a lo largo de todo el catálogo (`29` casos en `full_campaign`):

- **Cobertura física y geométrica del catálogo:** combina benchmarks analíticos MMS (conductividad constante, variable, interfaces de alto contraste, capas estratificadas y condiciones Robin), geometrías cilíndricas de referencia (`annulus`, `coaxial_bc_dirichlet`, `coaxial_robin`) y casos curados representativos de ingeniería de cables subterráneos: cables XLPE monocore y multicapa discreta, formación de zonas secas cercanas/lejanas (`xlpe_dry_*`), rellenos térmicos (*backfill*), bancos planos de tres cables (`aras_single`, `aras_flat`; Aras et al., 2005), suelos estratificados y rellenos geotérmicos de hasta 55 regiones (`kim_layered`, `kim_pac`, `kim_sand`, `kim_v5_summer`; Kim et al., 2025) y dominios con simetría (`symmetric_full`, `symmetric_half`), siguiendo las configuraciones reales documentadas en Anders (2005) y CIGRÉ TB 815 (2020).
- **Control riguroso de varianza estocástica (`SEEDS = (0, 1, 2)`):** el entrenamiento de redes neuronales presenta sensibilidad conocida a la inicialización aleatoria de pesos y al muestreo de puntos de colocación; reportar una sola semilla induce sesgos optimistas en benchmarks de aprendizaje automático (Bouthillier et al., 2021; Wang et al., 2023). Por ello se ejecutan 3 semillas independientes por par `(caso, arquitectura)` con presupuesto acotado (`800 Adam + 50 L-BFGS`, `lbfgs_iterations=20`, muestreo focalizado cada 100 pasos), midiendo tanto la tendencia central como la dispersión de precisión y la tasa de cumplimiento `STRICT`.

---

## 6. Etapa 4 — Convergencia Profunda: Bloques Adaptativos (`4A`) y Corridas Largas (`4B`) (`04`)

El cuaderno `04` ejecuta dos subcampañas complementarias diseñadas para equilibrar **amplitud de cobertura** y **profundidad asintótica de convergencia**:

### 6.1 Subcampaña 4A — Bloques adaptativos reanudables (`ADAM_BLOCKS` $\to$ `LBFGS_BLOCKS`)
En lugar de fijar un único número elevado de iteraciones para todos los problemas, los modelos promovidos se entrenan en bloques secuenciales reanudables (`resume_from` preservando exactamente el estado de pesos, optimizador, *scheduler*, generadores aleatorios y nubes de colocación):
- **Fase Adam progresiva (`ADAM_BLOCKS = (500, 500, 500)`):** tras cada bloque de 500 pasos, se verifica si el modelo cruza el umbral relajado **`RELAXED = 2 × STRICT`** ($|\Delta T_{\max}| < 0.10\text{ K}$, $\text{NRMSE} < 0.50\,\%$, balance $< 1.0\,\%$). Cuando lo logra, **promueve anticipadamente a L-BFGS** sin gastar los bloques Adam restantes; esto materializa el criterio adaptativo de asignación de presupuesto (Li et al., 2018; Markidis, 2021). Como criterio **adicional e independiente** (sin condicionamientos cruzados con `RELAXED`), [`AdamStagnationSwitch`](../src/pinn_thermal/core/trainer.py) (`ADAM_EARLY_SWITCH`) detecta durante Adam si la pérdida acumula `patience = 5` evaluaciones registradas consecutivas con mejora relativa $< 10^{-3}$ tras el calentamiento mínimo, anticipando el salto a `L-BFGS` sin marcar divergencia ni alterar `relaxed_reached`.
- **Fase L-BFGS progresiva (`LBFGS_BLOCKS = (50, 50, 50, 50)`):** tras cada bloque de 50 pasos cuasi-Newton (Liu & Nocedal, 1989; Byrd et al., 1995), se evalúa el umbral oficial **`STRICT`**; si se satisface, la corrida se da por convergida y finaliza limpiamente.

### 6.2 Subcampaña 4B — Corridas largas profundas con parada por precisión (`AccuracyStop`)
Para investigar el **techo de precisión asintótico** de las 1–2 arquitecturas finalistas sobre 6 casos representativos (`mms_sine`, `cable_disk`, `xlpe_single`, `xlpe_discrete_layers`, `aras_flat`, `coaxial_robin`), se aplica un presupuesto largo (`8000 Adam + 20 L-BFGS`) acoplado a:
- **Muestreo adaptativo basado en residuo (`focused=True`, `resample_every=100`)**: redistribuye dinámicamente puntos hacia zonas con gradientes pronunciados o errores locales persistentes (Wu et al., 2023; Lu et al., 2021).
- **Criterio de parada temprana por exactitud (`AccuracyStop`)**: evalúa cada `100` pasos si el modelo alcanza un umbral de alta precisión ($|\Delta T_{\max}| < 0.01\text{ K}$, $\text{NRMSE} < 0.1\,\%$, balance $< 0.5\,\%$), deteniendo el entrenamiento cuando la solución ya converge dentro de precisión numérica de ingeniería para evitar costo superfluo y degradación por sobreajuste o pérdida de condicionamiento (Wang et al., 2023).

---

## 7. Etapa 5 — Clasificación Oficial (`STRICT`), Auditoría Física y Reporte Reproducible (`05`)

La etapa final consolida de forma determinista y auditable los resultados de las Etapas 1 a 4 sin seleccionar manualmente corridas favorables:

1. **Compuerta de aceptación multi-criterio (`STRICT`):**
   Una corrida solo recibe el estado `qualified` si satisface simultáneamente tres métricas complementarias frente a la referencia verificada en Etapa 0:
   - **Exactitud en cantidad de interés ingenieril:** $|\Delta T_{\max}| < 0.05\text{ K}$ (error máximo permitido en la temperatura pico del conductor, variable crítica que gobierna el cálculo de ampacidad y degradación del aislamiento XLPE; Anders, 2005).
   - **Fidelidad global del campo térmico:** $\text{NRMSE} < 0.25\,\%$ normalizado por la elevación térmica característica del caso (garantiza precisión no solo en el punto caliente sino en todo el gradiente térmico del suelo y rellenos; Bergman et al., 2018; Oberkampf & Roy, 2010).
   - **Consistencia conservativa física:** desbalance energético global $< 0.5\,\%$ entre potencia generada $\int Q\,d\Omega$ y flujo neto de calor saliente por la frontera $\int_{\partial\Omega} (-k\nabla T\cdot\mathbf{n})\,ds$ (auditoría independiente de conservación física; Jagtap et al., 2020a; ASME V&V 20-2009).
2. **Transparencia ante fallos (prevención del sesgo de supervivencia):**
   El clasificador separa explícitamente las corridas `qualified`, `requires_more_steps` y `diverged/failed` (`status_issues`) al exportar `CAMPAIGN_CLASSIFICATION.json` y `CAMPAIGN_REPORT.md`, permitiendo reportar tasas de éxito reales, varianza por arquitectura y modos de falla junto a las mejores métricas obtenidas (Bouthillier et al., 2021).

---

## 8. Referencias Bibliográficas Consolidadas

### Verificación, Validación, MMS e Independencia de Malla FEM
- **ASME (2009).** *ASME V&V 20-2009: Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer.* American Society of Mechanical Engineers.
- **Baratta, I. A., Dean, J. P., Dokken, J. S., Habera, M., Hale, J. S., Richardson, C. N., Rognes, M. E., Scroggs, M. W., Sime, N., & Wells, G. N. (2023).** DOLFINx: The next generation FEniCS problem solving environment. *Zenodo*. DOI: `10.5281/zenodo.10447666`. *(Clave BibTeX en tesis: `baratta2023dolfinx`)*
- **Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008).** Procedure for estimation and reporting of uncertainty due to discretization in CFD applications. *Journal of Fluids Engineering (ASME)*, 130(7), 078001. DOI: `10.1115/1.2960953`.
- **Geuzaine, C., & Remacle, J.-F. (2009).** Gmsh: A 3-D finite element mesh generator with built-in pre- and post-processing facilities. *International Journal for Numerical Methods in Engineering*, 79(11), 1309–1331. DOI: `10.1002/nme.2579`. *(Clave BibTeX: `geuzaine2009gmsh`)*
- **Oberkampf, W. L., & Roy, C. J. (2010).** *Verification and Validation in Scientific Computing.* Cambridge University Press. DOI: `10.1017/CBO9780511760396`.
- **Roache, P. J. (1994).** Perspective: A method for uniform reporting of grid refinement studies. *Journal of Fluids Engineering (ASME)*, 116(3), 405–413. DOI: `10.1115/1.2910291`.
- **Roache, P. J. (1998).** *Verification and Validation in Computational Science and Engineering.* Hermosa Publishers.
- **Salari, K., & Knupp, P. (2000).** *Code verification by the method of manufactured solutions* (Technical Report SAND2000-1444). Sandia National Laboratories.

### Arquitecturas PINN, Muestreo Adaptativo, Optimización y Cribado Experimental
- **Bouthillier, X., Delaunay, P., Bronzi, M., et al. (2021).** Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems (MLSys 2021)*. DOI: `10.48550/arXiv.2103.03098`.
- **Byrd, R. H., Lu, P., Nocedal, J., & Zhu, C. (1995).** A limited memory algorithm for bound constrained optimization. *SIAM Journal on Scientific Computing*, 16(5), 1190–1208. DOI: `10.1137/0916069`. *(Clave BibTeX: `byrd1995lbfgsb`)*
- **Gladstone, R. J., Nabian, M. A., Sukumar, N., Srivastava, A., & Meidani, H. (2022).** FO-PINNs: A first-order formulation for physics informed neural networks. *arXiv preprint arXiv:2210.14320*. DOI: `10.48550/arXiv.2210.14320`.
- **Hu, W.-F., Lin, T.-S., & Lai, M.-C. (2022).** A discontinuity capturing shallow neural network for elliptic interface problems. *Journal of Computational Physics*, 469, 111576. DOI: `10.1016/j.jcp.2022.111576`. *(Clave BibTeX: `hu2022dcsnn`)*
- **Jagtap, A. D., Kharazmi, E., & Karniadakis, G. E. (2020a).** Conservative physics-informed neural networks on discrete domains for conservation laws: Applications to forward and inverse problems. *Computer Methods in Applied Mechanics and Engineering*, 365, 113028. DOI: `10.1016/j.cma.2020.113028`. *(Clave BibTeX: `jagtap2020cpinn`)*
- **Jagtap, A. D., & Karniadakis, G. E. (2020b).** Extended physics-informed neural networks (XPINNs): A generalized space-time domain decomposition based deep learning framework for nonlinear partial differential equations. *Communications in Computational Physics*, 28(5), 2002–2041. DOI: `10.4208/cicp.OA-2020-0164`. *(Clave BibTeX: `jagtap2020xpinn`)*
- **Kingma, D. P., & Ba, J. (2015).** Adam: A method for stochastic optimization. *ICLR 2015* (`arXiv:1412.6980`). *(Clave BibTeX: `kingma2015adam`)*
- **Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. (2018).** Hyperband: A novel bandit-based approach to hyperparameter optimization. *Journal of Machine Learning Research*, 18(185), 1–52 (`arXiv:1603.06560`).
- **Liu, D. C., & Nocedal, J. (1989).** On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, 45(1–3), 503–528. DOI: `10.1007/BF01589116`. *(Clave BibTeX: `liu1989lbfgs`)*
- **Loshchilov, I., & Hutter, F. (2017).** SGDR: Stochastic gradient descent with warm restarts. *ICLR 2017* (`arXiv:1608.03983`). *(Clave BibTeX: `loshchilov2017sgdr`)*
- **Lu, L., Meng, X., Mao, Z., & Karniadakis, G. E. (2021).** DeepXDE: A deep learning library for solving differential equations. *SIAM Review*, 63(1), 208–228. DOI: `10.1137/19M1274067`. *(Clave BibTeX: `lu2021deepxde`)*
- **Markidis, S. (2021).** The old and the new: Can physics-informed deep-learning replace traditional linear solvers? *Frontiers in Big Data*, 4, 669097. DOI: `10.3389/fdata.2021.669097`.
- **Moseley, B., Markham, A., & Nissen-Meyer, T. (2023).** Finite basis physics-informed neural networks (FBPINNs): A scalable domain decomposition approach for solving differential equations. *Advances in Computational Mathematics*, 49, 62. DOI: `10.1007/s10444-023-10065-9`. *(Clave BibTeX: `moseley2023fbpinn`)*
- **Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).** Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707. DOI: `10.1016/j.jcp.2018.10.045`. *(Clave BibTeX: `raissi2019`)*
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
- **Kim, J., et al. (2025).** Evaluación térmica de cables en suelos estratificados y rellenos con contraste de conductividad. *Geothermics*, 103151. DOI: `10.1016/j.geothermics.2024.103151`. *(Clave BibTeX: `kim2025`)*

> **Nota para integración en LaTeX:** las claves indicadas entre paréntesis ya están disponibles en `documento_tesis_borrador/referencias.bib`; para el capítulo de Metodología en LaTeX solo haría falta añadir las entradas de V&V/metodología (`roache1994gci`, `roache1998vv`, `celik2008gci`, `asme2009vv20`, `oberkampf2010vv`, `salari2000mms`, `li2018hyperband`, `wang2023experts`, `wu2023adaptive`, `markidis2021oldnew`, `bouthillier2021variance`) si aún no constan en tu `.bib`.
