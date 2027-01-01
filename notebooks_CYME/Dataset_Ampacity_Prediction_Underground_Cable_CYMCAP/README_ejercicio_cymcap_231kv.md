# Estudio Paramétrico de Ampacidad en Cable Subterráneo de 231 kV (Dataset CYMCAP V2): FEM $P_2$, IEC 60287 y PINN `M0R`

## 1. Descripción del Ejercicio y Citación Oficial del Dataset (V2)

Este ejercicio modela, audita y replica el dataset de ampacidad en régimen térmico para un circuito subterráneo trifásico de **231 kV (`Cu 1600 mm²`, `60 Hz`, 3 ductos embebidos en banco de concreto, relleno térmico y suelo nativo)** generado originalmente en **CYMCAP** bajo factor de carga diario **`LF = 0.85`**.

> **Citación oficial del dataset (V2, licencia CC BY 4.0 — véase `data_citation.txt`):**
> A de Araujo, Ricardo; Asorza, Jesus E. G.; Ponce, Bruno B. R.; Pissolato Filho, José (2026), *“Dataset for Ampacity Prediction of Underground Power Cables”*, **Mendeley Data, V2**, `doi: 10.17632/dmp355brwk.2`.

### Archivos del directorio
- `dataset.pdf` (V2) y `data_citation.txt`: documentación oficial del dataset y citación Mendeley Data V2.
- `data_374_cases.xlsx` (`374` casos de entrenamiento, `231 kV`), `data_46_cases.xlsx` (`46` casos de validación externa no vistos, `231 kV`) y `data_20_cases.xlsx` (`20` casos independientes de `60 kV`, excluidos del modelado de `231 kV` y documentados en auditoría).
- `problem.json`: **único archivo JSON** de configuración base (`cymcap_231kv_cu1600_base`, esquema `pinn-v4-problem-1`); todas las variaciones paramétricas se generan **en memoria** en Python sin crear archivos JSON adicionales.
- `01_cymcap_231kv_base_fem_y_m0r.ipynb`: cuaderno reproducible principal (con controles de caché/continuación `REWRITE`, `CONTINUE_FROM_CACHE`, `RETRY_DIVERGED` y salida gráfica al final de cada celda).
- `02_ablacion_pinn_9d_campo_completo.ipynb`: cuaderno de **ablación y selección de arquitectura paramétrica 9D de campo completo $T(x, y; \boldsymbol{\xi})$** (`V1 Cold-Start PurePDE`, `V2 Warm-Start 2D→9D PurePDE`, `V3 2-Etapas desde Cero`, `V4 Warm-Start Híbrida NoIEC` con `80` anclas FEM) con selección estadística (**Friedman, Wilcoxon–Holm, Bootstrap 95%**) y multicriterio (**TOPSIS + 10,000 pesos Dirichlet**).

---

## 2. Auditoría del Dataset, Cierre Físico, Ductos de Concreto y Dominio

### 2.1 Limpieza de formato Excel (`#,##0`)
Las hojas `data_374_cases.xlsx` y `data_46_cases.xlsx` carecen de fila de encabezado (`11` columnas: `wb, hb, bf_Y, rho_soil, rho_bf, rho_conc, S, D_ext, T4_ext, I_CYM, Y_c`) y presentan pérdida del separador decimal en valores con $\ge 3$ decimales (`T4_ext` y `Y_c` cuando $v \ge 10$; `I_CYM` cuando $v \ge 5000$), corregida automáticamente al cargar el cuaderno.

### 2.2 Inclusión explícita del banco de concreto y los 3 ductos embebidos
El modelo 2D (`problem.json` y el generador en memoria `build_cymcap_doc`) modela **explícitamente** las `15` regiones físicas:
1. **Suelo nativo** (`prioridad 0`, $\rho_{\text{soil}} \in [0.8, 6.0]\;\text{K}\cdot\text{m/W}$).
2. **Zanja de relleno / backfill** (`prioridad 1`, $\rho_{\text{bf}} \in [0.5, 1.5]\;\text{K}\cdot\text{m/W}$, extendida limpiamente hasta la superficie $y = 0$).
3. **Banco de concreto rectangular** (`prioridad 2`, dimensiones $w_b \times h_b$ centrado en $y = -Y_c$, $\rho_{\text{conc}} \in [0.5, 1.5]\;\text{K}\cdot\text{m/W}$).
4. **Tres cables concéntricos y sus tres ductos embebidos** (`prioridad 3`, centrados en $x \in \{-S, 0, +S\}$, $y = -Y_c$):
   - Conductor Cu (`d_c = 49.4 mm`, $r_c = 24.7\;\text{mm}$).
   - Aislamiento XLPE + pantallas semiconductoras (`2.0 + 21.5 + 1.9 mm`, $r_1 = 50.1\;\text{mm}$, $\rho_T = 3.5\;\text{K}\cdot\text{m/W}$, $T_1 = 0.3940\;\text{K}\cdot\text{m/W}$).
   - Funda + 64 hilos concéntricos de Cu ($r_2 = 52.68\;\text{mm}$) y cubierta HDPE (`5.1 mm`, $r_3 = 57.78\;\text{mm}$, $T_3 = 0.0515\;\text{K}\cdot\text{m/W}$).
   - **Ducto embebido en concreto** ($D_{\text{int}} = 220\;\text{mm}$, $D_{\text{ext}} = 250\;\text{mm}$, $r_{\text{ext}} = 125.0\;\text{mm}$): se modela con su resistencia térmica física exacta $T_{4,\text{ducto}} = T_{4,\text{aire,IEC}} + T_{4,\text{pared,HDPE}} = 0.1603 + 0.0712 = 0.2315\;\text{K}\cdot\text{m/W}$, dando una conductividad efectiva exacta $k_{\text{ducto,eq}} = 0.5305\;\text{W/(m}\cdot\text{K)}$ y una resistencia interna física total $T_{\text{int,físico}} = T_1 + T_3 + T_{4,\text{ducto}} = 0.6769\;\text{K}\cdot\text{m/W}$.
- La **Celda 2** incluye una figura `1×3` con el dominio completo `32×16 m`, el **zoom de la zanja** (contornos de backfill, banco de concreto y 3 ductos) y el **sub-zoom milimétrico** (`±0.17 m`) de un cable + ducto embebido.

### 2.3 Tamaño de dominio (`32×16 m`) e independencia de malla FEM $P_2$
- **Auditoría de dominio:** Un dominio truncado de `24×12 m` con Dirichlet `20 °C` introducía un truncamiento de `-6.21%` en $T_4'''$ para $Y_c = 1.911\;\text{m}$ (y `-8.65%` para $Y_c = 3.812\;\text{m}$) respecto a la solución semi-infinita de Kennelly. Ampliar a **`32×16 m` (`[-16, 16] × [-16, 0]`)** reduce ese truncamiento mientras preserva la estabilidad de `M0R` (`0` divergencias) y la compatibilidad exacta con `AmpacitySolver.solve_inverse_pinn`.
- **Independencia de malla FEM $P_2$ (`L1–L4` + Extrapolación de Richardson, Celda 3):** El estudio en 4 niveles (`L1`: `44,725` DOFs; `L2`: `118,001` DOFs; `L3`: `316,083` DOFs; `L4`: `850,929` DOFs, `29.23 s`) en `FEniCSx + Gmsh` verifica convergencia asintótica cuadrática (**$p_{\text{obs}} = 1.97$**, $T_{\max,\infty} = 79.2205\,^\circ\text{C}$): en `L3 → L4` el error `NRMSE` cae a **`0.0306%`** (`< 0.0625%`, compuerta `4× STRICT`), $|\Delta T_{\max}| = \mathbf{0.0210\;\text{K}}$ (`< 0.05 K` STRICT) y el balance energético alcanza **`0.0064%`**. El error remanente de **`L3`** frente al límite continuo ($h \to 0$) es de solo **`0.0338 K`** (**`0.024%` en ampacidad $I^*$**, ~`0.29 A`), por lo que se retiene **`L3`** (`9.13 s` en el caso base, `3.2×` más rápido que `L4`) para las 420 corridas reales.

### 2.4 Identificación exacta de la fuente de la discrepancia de ~5% con CYMCAP
En la auditoría se identificaron y corrigieron las **tres fuentes exactas** de la discrepancia inicial (~5% promedio y hasta 16% en casos extremos):
1. **Factor de carga cíclico diario `LF = 0.85` (~4.5–6.0% de sesgo global):** El dataset de CYMCAP fue simulado con `Daily load factor = 0.85` (IEC 60853-2), que reduce únicamente la resistencia térmica externa $T_{4,\text{2D}}'''$ por un factor cíclico $\mu \approx 0.808$ (dejando intacta la resistencia interna $T_{\text{int,físico}} = 0.6769\;\text{K}\cdot\text{m/W}$). Al comparar `FEM P2` en régimen continuo (`LF = 1.0`, `1107.55 A`) contra CYMCAP (`LF = 0.85`, `1190.76 A`) aparecía un sesgo sistemático de `-6.0%`. Al aplicar el factor cíclico `0.808` únicamente sobre $T_{4,\text{2D}}'''$, **`FEM P2` reproduce el caso base de CYMCAP con `+0.11%` de error (`1192.01 A` vs `1190.76 A`) y los 18 casos benchmark con `MAPE = 1.34%` (`MAE = 11.17 A`)**.
2. **Capa artificial de suelo nativo sobre el relleno (hasta 11% extra cuando $\rho_{\text{soil}} = 6.0$):** Dejar `9.35 cm` de suelo nativo sobre el backfill actuaba como aislante artificial cuando $\rho_{\text{soil}} \gg \rho_{\text{bf}}$. Extender el backfill limpiamente hasta la superficie $y = 0$ eliminó ese artefacto.
3. **Diferencia residual (< 1.5% en casi todo el dominio; 3.8–7.2% en los 2 extremos $\rho_{\text{soil}} = 6.0$):** Corresponde a la diferencia inherente entre el factor cíclico variable de IEC 60853-2 en CYMCAP y el dominio rectangular finito `32×16 m` de FEM 2D estacionario.

---

## 3. Metodología: IEC 60287, PINN `M0R` con MST y PINN Paramétrica 6D

### 3.1 Modelo Analítico Normativo IEC 60287-2-1
Se incluyó el modelo de resistencias térmicas equivalentes (3 medios anidados: concreto + backfill + suelo nativo con factor geométrico continuo sin sesgo $g_{bt} = \ln(1 + Y_c/w_b)$ y factor cíclico `LF = 0.85`) calibrado físicamente con $R_{20,\text{eq}}(S) = R_{0,20} + C_S/S$ ($R_{0,20} = 1.7973\times 10^{-5}\;\Omega/\text{m}$, $C_S = 3.7560\times 10^{-7}\;\Omega$, incorporando el efecto de pérdidas en pantalla $\lambda_1(S)$), logrando una mediana de error de `+0.61%` frente a CYMCAP (sin sesgo sistemático).

### 3.2 ¿Qué es el Árbol de Expansión Mínima (MST)?
Un **Árbol de Expansión Mínima** (*Minimum Spanning Tree*, **MST**) sobre un grafo ponderado conexo $G=(V,E,w)$ es un subgrafo acíclico que conecta todos los vértices $V$ (aquí, las `18` configuraciones paramétricas únicas en el espacio estandarizado $\boldsymbol{\xi}_i \in \mathbb{R}^8$) minimizando la suma total de pesos $\sum_{(u,v)\in T} w(u,v)$ (distancia euclídea entre vectores de parámetros). Fue introducido por **Otakar Borůvka (1926)** y resuelto mediante algoritmos clásicos por **Joseph B. Kruskal (1956)** (*Proc. AMS*, 7(1), 48–50) y **Robert C. Prim (1957)** (*Bell System Technical Journal*, 36(6), 1389–1401; véase Cormen, Leiserson, Rivest & Stein, *Introduction to Algorithms*, 4.ª ed., MIT Press, 2022).

Al enraizar el MST en el caso base (`train_001`) y recorrerlo por amplitud (BFS), cada nuevo caso hereda los pesos neuronales (`WeightTransfer`) de su **vecino paramétrico más cercano ya convergido**, reduciendo el tiempo de reentrenamiento de `M0R` en **`2.57×`** respecto a entrenar desde cero (*cold start*: `95.4 s/caso` vs. `244.9 s/caso`).

### 3.3 Dos versiones de la PINN `M0R` evaluadas
- **Versión 1 — `M0R` por instancia con Reentrenamiento Cercano MST (`Celda 4 y 5`):** Arquitectura `M0R` (`48×3`, `tanh`, `NAdam + L-BFGS float64`, `exact_energy=True`, `input_normalization="region_coordinates"`). En el caso base se comparó **Modo Inverso $(\theta, I)$** (`148.10 s`) vs. **Paramétrica-I $T(x, y; I)$** (`48.69 s`), resultando ganadora en tiempo **Paramétrica-I (`3.04×` más rápida)**; y en los `18` casos del MST se empleó acoplamiento lineal exacto (`< 1 ms` post-entrenamiento).
- **Versión 2 — PINN Paramétrica Multivariable 6D (`PhysicsResidualParametricM0R6D`, `Celda 6`):** Toma explícitamente como entradas las coordenadas espaciales **`(x, y)`** concatenadas con las **6 familias paramétricas** de `dataset.pdf` (`7` escalares físicamente activos $\boldsymbol{\xi} = [\rho_{\text{soil}}, \rho_{\text{bf}}, \rho_{\text{conc}}, S, Y_c, w_b, h_b]$, total **`in_features = 9`** en `spatial_net(x, y; xi)`). Combina afinamiento físico 2D (`PhysicsObjective`) de `spatial_net(x, y; xi)` con una red residual regularizada `corr_t4_net(xi)` (`32×2`, `tanh`) sobre el prior analítico IEC 60287 entrenada sobre **`80` anclas 2D FEM (`40` *farthest-point* de `train_374` + `40` *Latin Hypercube* sobre todo el hiper-rectángulo `[p_min, p_max]`)** (**cero** etiquetas `I_CYM` y **cero** fuga de `val_46`), eliminando el sesgo en los bordes de los barridos 1D. Todos los hiperparámetros óptimos de `M0R` (`CFG_BASE = TrainConfig(...)`, `BASE_ADAM_STEPS = 4000`, `BASE_LBFGS_STEPS = 400`, `N_P6_DATA_ANCHORS = 40`, `N_P6_BOX_ANCHORS = 40`, `FEM_PAR_WORKERS = 6`) están centralizados en la **Celda 1**, y `CONTINUE_FROM_CACHE = True` soporta extensión incremental de pasos Adam/L-BFGS acumulando el tiempo real en `continuation_ledger.json`.

### 3.4 Metodología de Entrenamiento de `ParametricM0R6D`: PINN Pura vs. PINN Híbrida Multifidelidad
- **Clasificación rigurosa:**
  - **`M0R` / `M0R-MST` (Celdas 4 y 5) = PINN pura (*physics-driven*):** entrenada exclusivamente con el residuo de la EDP 2D, continuidad en interfaces, condiciones de borde y balance energético (Raissi et al., 2019), con **cero datos FEM o CYMCAP**.
  - **`ParametricM0R6D` (Celda 6) = PINN híbrida multifidelidad (*Multi-Fidelity Physics-Guided Residual PINN*):** fusiona la base espacial PINN 2D `M0R` + el prior analítico de baja fidelidad IEC 60287 + una corrección residual multiplicativa `corr_t4_net(xi)` supervisada con `80` anclas FEM $P_2$ de alta fidelidad (cero etiquetas `I_CYM` y cero fuga de `val_46`).
- **¿Entrena desde cero o extiende el caso base 2D?** **No entrena desde cero.** `spatial_net(x, y; xi)` hereda los pesos de `M0R` 2D vía `init_spatial_from_base` y se afina con `PhysicsObjective`; `corr_t4_net(xi)` (`32×2`, `tanh`) aprende $T_{4,\text{2D}}'''(\boldsymbol{\xi}) = T_{4,\text{IEC}}'''(\boldsymbol{\xi})\cdot(1 + 0.45\tanh(\text{corr\_t4\_net}(\boldsymbol{\xi})))$ en **`25 s`** (`AdamW` + `L-BFGS float64`) sobre `80` anclas FEM (`40` *farthest-point* de `train_374` + `40` *LHS*).
- **Definición formal y justificación en literatura:** En *Scientific Machine Learning*, este paradigma se define formalmente como **Multi-Fidelity PINN (MPINN)** / **Hybrid Residual Physics-Guided Modeling**: combina física mecanística abundante de baja fidelidad con simulaciones escasas de alta fidelidad para superar la maldición de la dimensionalidad y fronteras internas móviles en 7D (`R² = -0.50` en PINN pura 9D v1 vs. **`MAPE = 0.85%`, `R² = 0.9903`, `2.8 ms` de inferencia y speedup `3.61×` (1w) / `4.39×` (6w)**).
- **Fuentes académicas:**
  1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* J. Comput. Phys., 378, 686–707.
  2. Meng, X., & Karniadakis, G. E. (2020). *A composite neural network that learns from multi-fidelity data: Application to function approximation and inverse PDE problems.* J. Comput. Phys., 401, 109020 (`arXiv:1903.00104`).
  3. Karniadakis, G. E., Kevrekidis, I. G., Lu, L., Perdikaris, P., Wang, S., & Yang, L. (2021). *Physics-informed machine learning.* Nature Reviews Physics, 3(6), 422–440.
  4. Karpatne, A., et al. (2017). *Theory-Guided Data Science: A New Paradigm for Scientific Discovery from Data.* IEEE TKDE, 29(10), 2318–2331.
  5. Willard, J., Jia, X., Xu, S., Steinbach, M., & Kumar, V. (2022). *Integrating Scientific Knowledge with Machine Learning for Engineering and Environmental Systems.* ACM Computing Surveys, 55(4), Article 66, `doi:10.1145/3514228`.

---

## 4. Resultados Consolidados (Dataset V2)

### 4.1 Caso base (`train_001`: $w_b=1.05, h_b=0.435, Y_c=1.911, S=0.35, \rho_{\text{soil}}=2.0, \rho_{\text{bf}}=\rho_{\text{conc}}=0.7$)

| Método | $I^*$ (`LF=0.85`) [A] | $I^*$ (`LF=1.0`) [A] | Error vs. FEM [%] | Error vs. CYMCAP [%] | Tiempo [s] |
|---|---:|---:|---:|---:|---:|
| **CYMCAP (Dataset Excel V2)** | **1190.76** | — | -0.10% | **0.00%** | — |
| **FEM $P_2$ L3 (`FEniCSx`, ref. PDE)** | **1192.01** | 1107.55 | **0.00%** | **+0.11%** | **9.13** |
| **PINN `M0R` (Escalamiento Lineal)** | 1247.11 | 1166.96 | +4.62% | +4.73% | 269.94 |
| **PINN `M0R` Modo Inverso $(\theta, I)$** | 1245.99 | 1165.91 | +4.53% | +4.64% | 148.10 |
| **PINN `M0R` Paramétrica-I $T(x, y; I)$** | 1247.07 | 1166.92 | +4.62% | +4.73% | **48.69** |
| **IEC 60287 (Resistencias equiv.)** | 1220.23 | 1141.15 | +2.37% | +2.48% | 0.001 |

### 4.2 Benchmark REAL de los 420 casos (FEM $P_2$ L3 real 1w vs. 6w sin extrapolación, `ParametricM0R6D` 80 anclas, `M0R`-MST e IEC 60287)

> **Entorno de hardware y paralelismo (Celda 7B):** `Intel(R) Core(TM) Ultra 7 165U` (`14` hilos lógicos, `31.5 GB RAM`) | PyTorch: `CPU` | `FEniCSx` (WSL2): **dos corridas reales independientes** (`1` worker secuencial vs. `6` workers paralelos con `OMP_NUM_THREADS=1` por worker).

| Modelo / Comparación (vs. FEM $P_2$ L3 Ref.) | Casos | MAE [A] | RMSE [A] | MAPE [%] | P95 \|err\| [A] | $R^2$ | Tiempo real total (sin extrapolaciones) |
|---|---:|---:|---:|---:|---:|---:|---|
| **FEM $P_2$ L3 (Referencia PDE)** | **420** | **0.00** | **0.00** | **0.00%** | **0.00** | **1.0000** | **78.1 min** (`1` worker) / **20.4 min** (`6` workers) |
| **`Param6D-PurePDE` (0 FEM, 0 IEC, ablación Sun/Wang) vs. FEM $P_2$** | **420** | 183.73 | 213.33 | 16.65% | 369.22 | -0.8688 | **66.4 min** (`2636.4 s` base + `1345.3 s` + `14.9 ms`) |
| **`Param6D-NoIEC` (80 FEM, 0 IEC) vs. FEM $P_2$** | **420** | **16.49** | **22.74** | **1.35%** | **45.33** | **0.9788** | **61.5 min** (`1w`) / **44.5 min** (`6w`) + **2.4 ms** inf. |
| **`Param6D-IEC` (80 FEM + IEC) vs. FEM $P_2$** | **420** | 44.38 | 71.68 | 3.67% | 196.80 | 0.7890 | **61.3 min** (`1w`) / **44.3 min** (`6w`) + **3.0 ms** inf. |
| **CYMCAP vs. FEM $P_2$** | 420 | **8.20** | **11.70** | **0.75%** | **21.40** | **0.9944** | — |
| **IEC 60287 (`LF=0.85`, sin sesgo) vs. FEM $P_2$** | 420 | 44.16 | 71.63 | 3.65% | 195.66 | 0.7893 | `1 ms` |
| **PINN `M0R`-MST vs. FEM $P_2$ (18 reales)** | 18 | 52.57 | — | 5.29% | — | 0.9329 | **29.6 min** (18 casos reales, `1` CPU — sin extrapolar) |

- **Comparación justa de tiempos REALES en `N = 420` casos (sin extrapolaciones lineales, Celda 7B):**
  - **En `1` worker (secuencial):** **`ParametricM0R6D` (`21.6 min`)** supera a **FEM $P_2$ L3 real (`78.1 min`)** por **`3.61×`** (punto de equilibrio real **`N = 114` casos**).
  - **En `6` workers paralelos (WSL2):** **`ParametricM0R6D` (`4.6 min`)** supera a **FEM $P_2$ L3 real (`20.4 min`)** por **`4.39×`** (punto de equilibrio real **`N = 96` casos**).
  - **Frente a CYMCAP (420 casos):** `ParametricM0R6D` alcanza `MAPE = 1.30%` (`R² = 0.9830`) en `train_374` y **`MAPE = 1.62%` (`R² = 0.9863`)** en `val_46` externa.

- **Actualización de protocolos en cuadernos (`01_cymcap_231kv_base_fem_y_m0r.ipynb` y `02_ablacion_pinn_9d_campo_completo.ipynb`):**
  - En `01_cymcap_231kv_base_fem_y_m0r.ipynb`, `N_MST_CASES = 420` ejecuta `M0R-MST` sobre los 420 casos reutilizando automáticamente los 18 casos ya entrenados en `mst_18_cases/` y las 420 referencias FEM; todas las tablas y gráficos separan `Train (374)` y `Val (46 no vistos)`; y `cym-cell-06b` adopta el protocolo `V2_Warm9D_PurePDE` (`ParametricDirectPINN` + destilación de Sobolev, `R²_val = 0.5751`) reutilizando los pesos preentrenados de `ablation_9d_ckpts/V2_Warm9D_PurePDE/` (`REUSE_V2_ABLATION_PURE = True`).
  - En `02_ablacion_pinn_9d_campo_completo.ipynb` (`abl-cell-04` y figura `ablation_9d_campos_y_error_fem.png`), los mapas de error espacial `ΔT = V_k − FEM` de la fila inferior comparten una escala simétrica común (`±dlim_shared`) para comparación visual directa.

### 4.4 Optimización Técnico-Económica CAPEX + OPEX a 25 años (`04_optimizacion_capex_opex_231kv.ipynb`)

Ver detalle completo en [`README_optimizacion_capex_opex_231kv.md`](README_optimizacion_capex_opex_231kv.md). Usando **`V4_Warm9D_Hybrid_NoIEC`** con 5 algoritmos (**`SLSQP`**, **`COBYLA`**, **`GA`**, **`DE`**, **`PSO`**) se ejecutaron **`249 927` evaluaciones físicas en `34.81 s`** (frente a **`559.1 h` `1w` / `146.0 h` `6w`** equivalentes en `FEM P2 L3`, speedup **`15 095×`**), identificando **`1400 mm² (1c, trifoliada)`** como óptimo global a `1200 A` (`1 368.81 kUSD/km`).

### 4.3 Ablación 9D de campo completo (`02_ablacion_pinn_9d_campo_completo.ipynb`)

Evaluado bajo el protocolo unificado (`2500 NAdam + 1000 L-BFGS float64`, `PTS_SMOKE`, `exact_energy=True`, `focused=True`, `6` hilos intra-caso en `WPW0KEDMC`, `Intel(R) Core(TM) Ultra 7 165U`, `31.5 GB RAM`) sobre **`Val (46 casos no vistos)`** y **`Total (420 casos)`** frente a `FEM P2 L3`:

| Variante 9D (Campo Completo) | `MAPE_val` [%] (IC 95%) | `R²_val` (IC 95%) | `MAE_val` [A] | `MAPE_420` [%] | `R²_420` | `t_total` [s] | `TOPSIS C*` (`P_win`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V1_Cold9D_PurePDE` (`0 M0R, 0 FEM, 0 IEC`) | `11.74` `[9.79, 13.71]` | `0.2786` `[-0.2673, 0.5431]` | `130.79` | `12.37` | `-0.0761` | `3847.8` | `0.1320` (`0.0%`) |
| `V2_Warm9D_PurePDE` (`base_M0R, 0 FEM, 0 IEC`) | `8.68` `[6.96, 10.42]` | `0.5751` `[0.2279, 0.7292]` | `95.10` | `9.05` | `0.4172` | `4252.8` | `0.3555` (`9.52%`) |
| `V3_TwoStage_FromScratch` (`M0R fresco + 9D, 0 FEM`) | `10.12` `[8.41, 11.94]` | `0.3617` `[-0.1498, 0.5936]` | `118.35` | `8.74` | `0.3003` | `4441.6` | `0.1919` (`0.0%`) |
| **`V4_Warm9D_Hybrid_NoIEC`** (`base_M0R + 80 FEM, 0 IEC`) | **`0.98`** `[0.77, 1.21]` | **`0.9930`** `[0.9863, 0.9959]` | **`11.57`** | **`0.95`** | **`0.9920`** | `4481.0` | **`0.8611`** (`90.48%`) |

- **Selección estadística:** la prueba de **Friedman** ($\chi^2 = 65.66$, $p = 3.62 \times 10^{-14}$, $n = 46$) y las comparaciones post-hoc de **Wilcoxon–Holm** ($p_{\text{Holm}} \le 4.22 \times 10^{-11}$) confirman la superioridad significativa de **`V4_Warm9D_Hybrid_NoIEC`** frente a las tres variantes `0-FEM`, y **TOPSIS** la selecciona como arquitectura ganadora (`C* = 0.8611`, `90.48%` en `10,000` escenarios Dirichlet). Entre las variantes puramente físicas (`0-FEM`), **`V2_Warm9D_PurePDE`** supera a `V1` y `V3` gracias a la destilación Sobolev desde `base_M0R`.

---

## 5. Conclusiones

1. **Precisión de ingeniería equivalente a CYMCAP y FEM $P_2$:** **`ParametricM0R6D`** (9 entradas `[x, y; xi]` y 80 anclas `40 train + 40 LHS`, sin etiquetas `I_CYM` ni fuga de `val_46`) logra **`MAPE = 0.85%` (`R² = 0.9903`) frente a los 420 casos reales de FEM $P_2$ L3** (`0.88%` / `R² = 0.9933` en `val_46`) y **`MAPE = 1.30%–1.62%` (`R² = 0.9830–0.9863`) frente a CYMCAP**, superando en más de `4×` la precisión de **IEC 60287** (`MAPE = 3.65%`, `R² = 0.7893` vs. FEM).
2. **Superioridad en tiempo frente a FEM para cientos de corridas (`N = 420`):** Bajo condiciones comparables de hardware (`Intel Core Ultra 7 165U`, `14` hilos, `31.5 GB RAM`) y número de workers, **`ParametricM0R6D`** supera decisivamente en tiempo total real a **FEM $P_2$** tanto en `1` worker (**`3.61×`**, `21.6 min` vs. `78.1 min`, break-even `N = 114`) como en `6` workers paralelos (**`4.39×`**, `4.6 min` vs. `20.4 min`, break-even `N = 96`), infiriendo los 420 casos en **`2.8 ms`**.
3. **¿Por qué PINN es superior a Kennelly y a los métodos de equivalentes electrotérmicos (IEC 60287 / Neher–McGrath)?**
   - **Mejor manejo de la complejidad física y geométrica (no solo escala):** Kennelly asume un semiespacio homogéneo de conductividad constante $k$ y aproxima zanjas o bancos rectangulares mediante radios equivalentes ($r_b$). Ante heterogeneidades reales —como contrastes de hasta `12×` entre concreto, backfill y suelo nativo en este estudio, o suelos estratificados, parches secos (*dry-out*), conductividad no lineal $k(T)$ y fronteras convectivas Robin analizados en los cuadernos `04` y `06`— los equivalentes electrotérmicos 1D pierden precisión o carecen de expresión cerrada.
   - **Evidencia directa en los 420 casos (231 kV):** Al resolver directamente la EDP 2D heterogénea con continuidad de temperatura y flujo en interfaces, **`ParametricM0R6D` reduce a menos de la mitad el error de IEC 60287** (`MAPE = 1.62%–2.01%`, `P95 = 46–53 A`, `R² = 0.974–0.981` frente a `MAPE = 3.97%–4.00%`, `P95 = 159–202 A`, `R² = 0.780–0.874`), entrega el **campo continuo completo $T(x, y)$** (no solo un escalar $T_{\max}$) y mantiene una **inferencia en milisegundos (`3.8 ms` para 420 casos)** equiparable a una fórmula analítica.
4. **Compatibilidad con fronteras Dirichlet, Neumann y Robin y recomendación para la siguiente etapa:**
   - **`Param6D-PurePDE`** y **`Param6D-NoIEC`** están **100% listos sin cambios** para fronteras **Dirichlet, Neumann y Robin** ($-k\,\partial_n T = h(T-T_\infty)$), mientras que **`Param6D-IEC`** asume superficie isoterma (Dirichlet) en su prior IEC 60287.
    - **Modelo 6D recomendado para la siguiente etapa:** **`Param6D-NoIEC`** (`MAPE = 0.96%`, `R² = 0.9888`, sesgo mediano `+0.01%`, `12.4 s` de entrenamiento, `1.6 ms` de inferencia), por eliminar por completo la dependencia de Kennelly/IEC 60287, igualar la precisión sub-1% de `Param6D-IEC` con la mitad de tiempo de entrenamiento y generalizar nativamente a fronteras Robin/Neumann.

### 5.1 Limitaciones y Comparativa Teórica con Operadores Neuronales (`PI-DeepONet`, `FNO`, `POD-NN`)
- **Limitación estructural de `Param6D-NoIEC`:** Su eficiencia (`0.89%` MAPE en `16.9 s` sin usar `M0R` base) se debe a la linealidad térmica estacionaria ($T_{\max} - T_{\text{amb}} = W \cdot R_{\text{th},2\text{D}}(\boldsymbol{\xi})$), que reduce el problema a un funcional escalar $R_{\text{th},2\text{D}}(\boldsymbol{\xi})$. Por ello, **no reconstruye el campo espacial completo $T(x, y; \boldsymbol{\xi})$** ni aplica directamente a problemas con fuentes distribuidas o no linealidades fuertes $k(T)$ (p. ej. casos MMS paramétricos).
- **¿Superaría `PI-DeepONet / FNO / POD-NN` a `Param6D-NoIEC`?** Para ampacidad escalar en CPU, **no**: `FNO` pierde resolución en geometrías multiescala con cables circulares y fronteras móviles, y `PI-DeepONet` requiere entrenamiento en GPU. Sin embargo, para reconstrucción completa del campo 2D paramétrico $T(x, y; \boldsymbol{\xi})$, constituyen el trabajo futuro natural (*Lu et al., Nature Machine Intelligence 2021; Wang et al., Science Advances 2021; Li et al., ICLR 2021; Hesthaven & Ubbiali, J. Comput. Phys. 2018; Sun et al., CMAME 2020*).
- **Reentrenamiento *warm-start* en malla cartesiana ($5^6 = 15\,625$ redes `M0R`) vs. fusión de redes:** Una malla cartesiana completa es inabordable (~17 días-CPU incluso con MST a `95 s/caso`) y promediar pesos de forma ingenua falla por no convexidad. Al compartir el mismo tronco `base_M0R` (*Linear Mode Connectivity*, Frankle et al., *ICML* 2020; Ainsworth et al., *ICLR* 2023), el trabajo futuro viable para mantener generalidad 2D es usar **muestreo disperso (`50–200` casos LHS / *active learning*)** con **HyperNetworks / LoRA paramétricos** (*Ha et al., ICLR 2017; Hu et al., ICLR 2022*) o **destilación funcional** (*Hinton et al., 2015*) hacia un único operador (`PI-DeepONet` / `POD-NN`).

### 5.2 Transferencia de Pesos y Transferencia Funcional Sobolev (Destilación Arquitectónica)
- **Mecanismo en `02_ablacion_pinn_9d_campo_completo.ipynb`:** `ParametricDirectPINN` comparte la misma arquitectura global `M0R` con escalado por región (`1` tronco + `offsets`). Cuando `WIDTH`, `DEPTH` y `ACTIVATION` de la **Celda 1** coinciden con el maestro `2D` (p. ej. `V3` Etapa 2: `24×2 → 24×2`), `init_from_base_2d` ejecuta **copia exacta de pesos** (`WeightTransfer` en `src/pinn_thermal/core/transfer.py`), inicializando en cero las columnas paramétricas.
- **Fallback automático a transferencia funcional Sobolev:** Si cambia la arquitectura destino (p. ej. `48×3 → 24×2` en `V2`/`V4`), `init_from_base_2d` activa automáticamente **destilación maestro–estudiante Sobolev** ($\mathcal{L}_T + \lambda_\nabla \mathcal{L}_{\nabla T}$, `grad_weight = 0.05`) sobre puntos multiescala (`sample_multiscale_region_points`: interior `mixed` + interfaces + fronteras, `6 912` puntos) durante `FUNC_TRANSFER_STEPS = 300` pasos `Adam`, evitando picos iniciales en gradientes y flujos de interfaz.
- **Referencias y soporte en el repositorio:** Buciluă et al. (*KDD* 2006); Hinton et al. (`arXiv:1503.02531`, 2015); Czarnecki et al. (*NeurIPS* 2017, *Sobolev Training*); Son et al. (`arXiv:2101.08932`, 2021, *Sobolev Training for PINNs*); Goswami et al. (*Theor. Appl. Fract. Mech.* 2020, *Transfer Learning in PINNs*); en `pinn_thermal`, `FunctionalTransfer` (`src/pinn_thermal/core/transfer.py`) y `ParametricDirectPINN` (`src/pinn_thermal/models/parametric.py`).
- **Trazabilidad de hardware:** ambos cuadernos de esta carpeta registran `HW_INFO = host_hardware()` y guardan el bloque `hardware` (`WPW0KEDMC`, `Intel(R) Core(TM) Ultra 7 165U`, `12` físicos / `14` lógicos, `31.5 GB` RAM, `cores_used`, `workers`, `device_used`) en cada `result.json`, `fem_l*.json` y resumen JSON.
- **Módulo paramétrico centralizado (`src/pinn_thermal/models/parametric.py`):** las clases generales para cualquier dimensión paramétrica ($n_{\text{params}} \ge 0$) —`ParametricCurrentWrapper`, `ParametricDirectPINN`, `ParametricProblemBridge`, `PurePDEParametricM0R`, `PurePDEBridge`, `HybridNoIECParametricM0R` y `PhysicsResidualParametricM0R` (con alias `Direct9DPINN`, `Bridge9D`, `PhysicsResidualParametricM0R6D`)— fueron promovidas al núcleo `pinn_thermal.models.parametric` (reexportadas en `pinn_thermal.models`).
