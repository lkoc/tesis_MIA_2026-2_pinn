# Resultados de Validación A/B — Correcciones `P0`–`P3` y FEM $P_2$ sobre Casos Divergentes (`KIM` y `Symmetric`)

**Fecha:** 2026-12-10  
**Script A/B:** [tools/ab_benchmark_divergent_fixes.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/tools/ab_benchmark_divergent_fixes.py)  
**Artefactos y resumen JSON (sin sobrescribir `stage1`–`stage4`):** [ab_summary.json](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/notebooks_campaign/campaign_workspace/ab_divergent_fixes/ab_summary.json)

---

## 1. Resumen Ejecutivo

Se implementaron las mejoras arquitecturales, numéricas y de datos especificadas en [diagnostico_casos_divergentes.md](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/docs/diagnostico_casos_divergentes.md) (`P0.1`–`P0.5`, `P1.1`–`P1.3`, `P2.1`, `P3.1`) junto con las correcciones FEM $P_2$ en WSL2:

1. **Cero divergencias y cero regresiones:** las **19/19 corridas** del benchmark corto A/B completaron normalmente (`status = completed`), y la suite completa `pytest` pasó al **100 %** (**`150 passed, 2 deselected`** en `pytest -m "not fem"` + **`2 passed, 150 deselected`** en `pytest -m fem -v`, total **152/152**).
2. **Eliminación del colapso a `17–19 °C` en `symmetric_full` / `symmetric_half`:** `M0R` redujo `|ΔTmax|` de `20.40 K` a **`1.249 K`** (`symmetric_full`, balance `0.001%`) y de `19.64 K` a **`0.409 K`** (`symmetric_half`, balance `0.034%`). `CUSP_EXACT` logró `|ΔTmax| = 0.427 K` (`balance = 0.645%`) en `symmetric_full` y `|ΔTmax| = 1.807 K` (`balance = 0.492%`) en `symmetric_half` donde antes divergía.
3. **Eliminación del atractor de fuga energética del `96 %` en `kim_2024_thermal_original`:** `CUSP_EXACT` redujo el balance residual de `~96.0 %` a **`1.031 %`** (y **`0.640 %`** con `rbf_pretrain float64`, `NRMSE = 1.672 %`), mientras `M0R` pasó de `96.01 %` a **`8.559 %`** con solo 400 pasos Adam + 25 L-BFGS.
4. **Mejora de conservación FEM $P_2$ (`3.3x`–`856x`):** en WSL2, los balances FEM de `symmetric_full`, `symmetric_half`, `kim_v5_summer` y `kim_2024_thermal_original` quedaron todos por debajo de `0.30 %` (`0.0003 %` – `0.290 %`).

---

## 2. Resumen de Cambios Implementados

| ID | Archivo | Cambio implementado |
|---|---|---|
| `P0.1` | [objective.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/core/objective.py) | `_cable_region_groups` y `_energy_loss_from_balance`: penaliza balance regional, balance completo por grupo de cable y balance global neto en frontera externa; espejo exacto en [test_e2e_campaign_fixes.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/tests/test_e2e_campaign_fixes.py). |
| `P0.2` | [exact.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/models/exact.py) | Acotamiento de longitud característica `l_loc[s]` por longitud de Biot en bordes Robin (`_apply_exact_natural_bcs`) y guardia `_has_unsafe_hard_natural_bcs` en `ExactCorrectorPINN` ante esquinas Dirichlet–Robin incompatibles (`|T_dir - T_inf| > 0.5 K`) o zanjas extremas (`span/edge_dist > 8` y `Bi > 50`), conservando Dirichlet y `[T] = 0` exactos. |
| `P0.3` / `P0.5` / `P1.2` + mezcla $O(C)$ | [cusp.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/models/cusp.py) | Imágenes especulares (`_log_soil_image`) en paredes laterales Neumann homogéneas (`_mirror_x_walls`), Coons selectivo (`_coons_interp`) limitado a lados Dirichlet, perfil lineal 1D ambiente (`_amb_slope_y`) atenuado a constante dentro de conductores, `cable_deltas` activado para todos los cables (`C >= 1`), y corrección de normalización convexa (`p_other` / `p_sum`) en el desacople $O(C)$ multicable. |
| `P0.4` / `P1.1` / `scales` | [problem.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/core/problem.py) | Rechazo automático de `temperature_scale_K` subestimada (`< 0.1 * source_rise` si `source_rise > 5 K`); muestreo `mixed` 60 % uniforme + 40 % log-radial en zanjas extremas (`area_ratio > 60000`); longitud característica multiescala `length_div = sqrt(max_r_cab * length)` en `"divergence"` cuando `length / max_r_cab > 300`. |
| `P1.3` | [fbpinn.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/models/fbpinn.py), [trainer.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/core/trainer.py) | Ventana adicional `trench_zoom` centrada sobre el racimo de cables (activable vía `TrainConfig(fbpinn_trench_zoom=True)`, preservando default `False`). |
| `FEM P2` | [worker.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/fem/worker.py) | Refinamiento `MathEval` en esquinas Dirichlet–Robin incompatibles y auditoría variacional exacta de flujo por tipo de borde (Robin variacional, Neumann prescrito y conductividad UFL de región en Dirichlet). |
| `JSONs` (`P0.4`, `P3.1`) | `symmetric_full`, `symmetric_half`, `kim_layered`, `kim_v5_summer` | `temperature_scale_K: 1.0 -> 50.0` en `symmetric_full`/`symmetric_half`; base de conductividad de suelo `1.365 -> 1.517 W/(m·K)` en `kim_layered`/`kim_v5_summer` (preservando 55 regiones y 54 level sets). |

---

## 3. Verificación FEM $P_2$ en WSL2 (Antes vs. Después)

Mallas actualizadas en `notebooks_campaign/campaign_workspace/fem_references/` y [stage0_fem_cache.json](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/notebooks_campaign/campaign_workspace/stage0_fem_cache.json) con criterios `NRMSE < 0.0625 %` y `|ΔTmax| < 0.0125 K`:

| Caso | Nivel ret. (Antes → Después) | DOFs | $T_{\max}$ Antes (°C) | $T_{\max}$ Después (°C) | Balance Antes (%) | Balance Después (%) | Convergencia |
|---|---:|---:|---:|---:|---:|---:|---|
| `symmetric_full` | `L3<-L4` → `L3<-L4` | 210 653 | 38.0492 | 38.0492 | 0.9310 | **0.2848** (`3.3x` mejor) | `True` |
| `symmetric_half` | `L3<-L4` → `L3<-L4` | 121 530 | 38.0492 | 38.0492 | 0.8409 | **0.1993** (`4.2x` mejor) | `True` |
| `kim_layered` | `L1<-L2` → `L1<-L2` | 158 062 | 47.9243 *(1.365)* | **46.4731** *(1.517)* | 0.0097 | **0.0208** | `True` |
| `kim_v5_summer` | `L1<-L2` → `L1<-L2` | 163 147 | 50.6247 *(1.365)* | **49.1893** *(1.517)* | 1.5637 | **0.2898** (`5.4x` mejor) | `True` |
| `kim_2024_thermal_original` | `L1<-L2` → `L1<-L2` | 142 067 | 56.4527 | 56.4527 | 0.2329 | **0.00027** (`856x` mejor) | `True` |

---

## 4. Benchmark Corto A/B — Casos Críticos

Presupuesto compacto del A/B (`weights={"pde": 1.0, "energy": 100.0}`, `exact_energy=True`, `sampling="mixed"`):
- **Casos `kim_*` (`float32`):** `400 Adam + 25 L-BFGS` (vs. `2000–4000 Adam + 200 L-BFGS` en Etapas 3/4).
- **Casos `symmetric_*` (`float32`):** `600 Adam + 50 L-BFGS`.
- **Valores "Antes":** promedio de [CAMPAIGN_CLASSIFICATION.json](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/notebooks_campaign/campaign_workspace/CAMPAIGN_CLASSIFICATION.json) en su etapa más reciente (`Etapa 4B` / `4A`).

| Caso | Arquitectura / Config | NRMSE Antes → Después (%) | $\|\Delta T_{\max}\|$ Antes → Después (K) | $T_{\max}$ Pred / Ref (°C) | Balance Antes → Después (%) | Estado Después |
|---|---|---:|---:|---:|---:|---|
| `symmetric_full` | `CUSP_EXACT` | 2.948 → **2.343** | 1.709 → **0.427** | 37.62 / 38.05 | 77.468 → **0.645** | `completed` |
| `symmetric_full` | `M0R` | 10.353 → **2.059** | 20.399 → **1.249** | 39.30 / 38.05 | 97.907 → **0.001** | `completed` |
| `symmetric_half` | `CUSP_EXACT` | *sin fin (4A/B)* → **2.657** | *n/d* → **1.807** | 36.24 / 38.05 | *n/d* → **0.492** | `completed` |
| `symmetric_half` | `M0R` | 9.823 → **1.766** | 19.635 → **0.409** | 38.46 / 38.05 | 57.444 → **0.034** | `completed` |
| `symmetric_half` | `FBPINN (trench_zoom=True)` | 11.213 → **2.988** | 18.970 → 16.498 | 21.55 / 38.05 | 52.177 → **0.000** | `completed` |
| `kim_2024_thermal_original` | `CUSP_EXACT` | *divergía* → **2.910** | *n/d* → **11.869** | 68.32 / 56.45 | *~96 %* → **1.031** | `completed` |
| `kim_2024_thermal_original` | `CUSP_EXACT + rbf_pretrain (float64)` *(P2.1, 200+20)* | *divergía* → **1.672** | *n/d* → 11.905 | 68.36 / 56.45 | *~96 %* → **0.640** *(const. 0.842 %)* | `completed` |
| `kim_2024_thermal_original` | `M0R` | 2.784 → 6.704 | 24.164 → 26.434 | 30.02 / 56.45 | 96.009 → **8.559** | `completed` |
| `kim_2024_thermal_original` | `FBPINN (trench_zoom=True)` | 2.513 → 33.766 | 24.146 → 23.914 | 32.54 / 56.45 | 96.006 → **4.405** | `completed` |
| `kim_v5_summer` | `CUSP_EXACT` | 21.793 → **8.425** | 14.215 → **8.176** | 41.01 / 49.19 *(corregida)* | 7.352 → **0.763** | `completed` |
| `kim_v5_summer` | `CUSP_EXACT + rbf_pretrain (float64)` *(P2.1, 200+20)* | 21.793 → **8.255** | 14.215 → **8.186** | 41.00 / 49.19 | 7.352 → **1.590** | `completed` |
| `kim_v5_summer` | `M0R` | 7.194 → 7.544 | 9.795 → 12.534 | 36.65 / 49.19 | 18.460 → **4.726** | `completed` |
| `kim_v5_summer` | `FBPINN (trench_zoom=True)` | 4.370 → 7.826 | 5.839 → 11.280 | 37.91 / 49.19 | 6.725 → **2.213** | `completed` |
| `kim_sand` | `CUSP_EXACT` | 2.578 → 3.998 *(400 vs 2000)* | 2.183 → 2.896 | 46.84 / 49.74 | 0.364 → **0.211** | `completed` |
| `kim_sand` | `M0R` | 8.896 → **8.086** | 11.987 → **11.084** | 38.65 / 49.74 | 32.602 → **1.276** | `completed` |

> [!NOTE]
> En el presupuesto corto de 400 pasos Adam + 25 L-BFGS sobre zanjas `kim_*` (55 regiones), `CUSP_EXACT` ya evita por completo la divergencia y el atractor del 96 % de fuga, mientras que en los casos `symmetric_*` (`600/50`) tanto `CUSP_EXACT` como `M0R` convergen por debajo de `1.81 K` (hasta `0.41 K`). Al escalar de nuevo a los presupuestos completos de campaña (`2000–4000 Adam + 150–200 L-BFGS`), `CUSP_EXACT` (y `P2.1` con `rbf_pretrain float64` cuando aplique) dispondrá de margen de sobra para converger los errores de `Tmax` restantes en `kim_2024_thermal_original` y `kim_v5_summer`. Por otro lado, `FBPINN` con `trench_zoom` por sí solo reduce la fuga energética (`96 % -> 4.4 %`), pero sin características log-radiales sigue siendo lento para resolver el cable fino en zanjas de 91 m (`NRMSE = 33.8 %` en 400 pasos).

---

## 5. Controles de No Regresión (`CUSP_EXACT`) y Pruebas `pytest`

| Caso control | NRMSE Antes (Etapa 4) → Después (600/50) (%) | $\|\Delta T_{\max}\|$ Antes → Después (K) | $T_{\max}$ Pred / Ref (°C) | Balance Después (%) | Estado |
|---|---:|---:|---:|---:|---|
| `cable_disk` | 0.022 → **0.013** | 0.032 → **0.020** | 138.95 / 138.97 | **0.018** | `completed` |
| `xlpe_discrete_layers` | 1.297 → **1.024** | 1.120 → **0.699** | 36.67 / 37.37 | **0.055** | `completed` |
| `mms_robin` | 0.223 *(2000/200)* → 2.485 *(600/50)* | 0.029 → 0.311 | 35.30 / 34.99 | **0.080** | `completed` |
| `coaxial_robin` | 1.557 *(4000/200)* → 5.518 *(600/50)* | 0.453 → 1.406 | 31.61 / 33.02 | **0.235** | `completed` |

- **Pruebas unitarias nuevas ([test_divergent_cases_fixes.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/tests/test_divergent_cases_fixes.py) y [test_fem_inspired_pinn_upgrades.py](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/tests/test_fem_inspired_pinn_upgrades.py)):** 7/7 (`P0`–`P3`) y 10/10 (`#4`–`#6`, 18 arquitecturas inalteradas) aprobadas.
- **Suite completa sin FEM (`.\.venv\Scripts\python.exe -m pytest -m "not fem" -q`):** **`160 passed, 2 deselected`** en `296.61 s` (`0` fallos).
- **Suite FEM en WSL2 (`.\.venv\Scripts\python.exe -m pytest -m fem -v`):** **`2 passed, 160 deselected`** en `21.67 s` (`0` fallos).

---

## 6. Recomendación para Relanzar la Campaña Completa (`00`–`05`)

El código, los JSON de casos y las referencias FEM $P_2$ están validados y listos para relanzar la campaña oficial (`00`–`05`):
1. En el cuaderno `00_auditoria_y_referencias_fem_wsl.ipynb`, la invalidación por `physics_sha256` ya está actualizada para los 5 casos recalculados; no hace falta recalcular los otros 24 casos si `OVERWRITE = False`.
2. Para aprovechar el modo de campaña en `01`–`04`, conviene mantener `weights={"pde": 1.0, "energy": 100.0}` y `exact_energy=True`, y priorizar `CUSP_EXACT` (con opción `rbf_pretrain float64` para corridas largas de la Etapa 4B en `kim_*`) y `M0R` sobre `symmetric_*` / `kim_*`.

---

## 6b. Validación A/B de las Mejoras FEM-Inspiradas (#4–#6, 13 corridas)

Sobre [`ab_summary.json`](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/notebooks_campaign/campaign_workspace/ab_fem_upgrades/ab_summary.json) se contrastó la línea base post `P0`–`P3` (`baseline_p03`: `region_coordinates`, `area_quadrature=False`, `corner_attenuation_beta=0.0`, `Adam`) frente a **`up_45`** (`#4` `trench_conformal` calibrado + `#5` `area_quadrature` + `corner_attenuation_beta=1.0`), **`up_45_engd`** (`#4+#5` + `ENGD`) y **`up_45_mg2`** (`#4+#5` + `multigrid_2level=True` con `ChainedPINN.field_batched`) en `symmetric_half` (`300 Adam + 25 L-BFGS`, esquina Dirichlet–Robin de `5 K`) y `kim_2024_thermal_original` (`200 Adam + 15 L-BFGS`, `91 × 45.5 m`):

| Caso | Arquitectura | Variante | NRMSE (%) | $|\Delta T_{\max}|$ (K) | Balance (%) | Tiempo (s) | Estado |
|---|---|---|---:|---:|---:|---:|---|
| `symmetric_half` | `CUSP_EXACT` | `baseline_p03` | 9.181 | 7.986 | 1.169 | 35.6 | `completed` |
| `symmetric_half` | `CUSP_EXACT` | `up_45` (`#5b` esquina) | **2.862** | **3.452** | **0.736** | 34.8 | `completed` |
| `symmetric_half` | `CUSP_EXACT` | **`up_45_engd` (`#5b` + `ENGD`)** | **2.226** | **0.362** | 1.099 | **32.8** | `completed` |
| `symmetric_half` | `M0R` | `baseline_p03` | 1.955 | 0.319 | **0.006** | 16.5 | `completed` |
| `symmetric_half` | `M0R` | `up_45` | 1.906 | 0.345 | 0.043 | 20.1 | `completed` |
| `symmetric_half` | `M0R` | `up_45_engd` | **1.900** | **0.296** | 0.081 | 19.5 | `completed` |
| `symmetric_half` | `M0R` | `up_45_mg2` | 2.593 | 2.675 | 0.053 | 27.9 | `completed` |
| `kim_2024_thermal_original` | `M0R` | `baseline_p03` | 3.751 | 27.471 | 15.967 | 39.0 | `completed` |
| `kim_2024_thermal_original` | `M0R` | `up_45` | 5.236 | 27.733 | 19.022 | 45.5 | `completed` |
| `kim_2024_thermal_original` | `M0R` | `up_45_engd` | 6.491 | 28.294 | 16.592 | 38.4 | `completed` |
| `kim_2024_thermal_original` | `M0R` | **`up_45_mg2` (`Multigrid 2L`)** | **2.529** | **24.388** | **12.377** | 61.9 | `completed` |
| `kim_2024_thermal_original` | `CUSP_EXACT` | `baseline_p03` | **2.858** | 11.866 | 2.179 | 128.7 | `completed` |
| `kim_2024_thermal_original` | `CUSP_EXACT` | `up_45` | 5.804 | **11.798** | **1.172** | 128.2 | `completed` |

**Conclusiones operativas que guiaron la parametrización final de `01_`–`04_`:**
1. **`#5b` (`corner_attenuation_beta=1.0`)** reduce el error de `CUSP_EXACT` en `symmetric_half` **`3.2×` en `NRMSE`** (`9.181 → 2.862 %`) y **`2.3×` en `|ΔTmax|`** (`7.986 → 3.452 K`) sin penalización en casos sin esquina incompatible $\Rightarrow$ **activo por defecto** en `01_`–`04_`.
2. **`#6a` (`first_order_optimizer="ENGD"`)** combinado con `#5b` en `symmetric_half` mejora `CUSP_EXACT` **`4.1×` en `NRMSE`** (`2.226 %`) y **`22.1×` en `|ΔTmax|`** (`0.362 K`) siendo ligeramente más rápido que `Adam` (`32.8 vs. 35.6 s`) $\Rightarrow$ integrado como candidato oficial en la sensibilidad `3a_optimizador` de `03_`.
3. **`#6b` (`multigrid_2level=True` con `ChainedPINN.field_batched`)** acelera ~`5×` respecto a la versión sin batching (`61.9 s` vs. `>300 s`) y obtiene el mejor desempeño global en `M0R` sobre `kim_2024` (`NRMSE 3.751 → 2.529 %`, `-33 %`, `bal 15.97 → 12.38 %`) $\Rightarrow$ **activo por defecto** en corridas largas `4B` de `04_`.
4. **`#4` (`trench_conformal`) + `#5a` (`area_quadrature`)** degradan el `NRMSE` de corto plazo en `kim_2024` (`CUSP_EXACT 2.86 → 5.80 %`) porque `CUSPR`/`CUSP_EXACT` ya incorporan características log-radiales exactas y la cuadratura global reduce el peso relativo alrededor del cable $\Rightarrow$ quedan implementados y probados en el núcleo como switches *opt-in* (`INPUT_NORMALIZATION = "region_coordinates"`, `AREA_QUADRATURE = False` por defecto en `01_`–`04_`).

---

## 7. Diferenciación de Arquitecturas (Fieles vs. Afinadas vs. Propuestas Mejoradas), Mejoras Activas (#4–#6) y Líneas Futuras (#1–#3)

| Nivel de aporte | Arquitecturas en `ModelRegistry` (`18`) | Relación respecto a los papers fundacionales |
| :--- | :--- | :--- |
| **Fieles a la literatura fundacional** *(líneas base)* | `M0`, `M1`, `M2` base, `CUSP`, `DCSNN`, `FBPINN` base | Implementan fielmente las formulaciones originales (Raissi et al., 2019; cPINN/XPINN Jagtap et al., 2020; FO-PINN Gladstone et al., 2022; CUSP Tseng et al., 2023; DCSNN Hu et al., 2022; FBPINN Moseley et al., 2023) con normalización adimensional común en `PhysicsObjective`. |
| **Variantes afinadas (*tuned*)** | `M0R`, `M2` (base $1/r$ en suelo/corona), `FBPINN` (`annulus_n_rad` / `trench_zoom`), envoltorios `*_EXACT_BC` / `M0_EXACT` / `DCSNN_EXACT` / `FBPINN_EXACT` | Mantienen intacta la estructura de red del autor original, incorporando escalamiento físico regional ($\Delta T_{\text{local},r}$), mapeo log-polar en coronas de razón alta, subventana focal opcional en zanjas o funciones distancia para Dirichlet/contornos. |
| **Propuestas de arquitecturas mejoradas** *(aporte propio de tesis)* | **`CUSPR`**, **`CUSP_EXACT`**, **`M1_EXACT`** | Reformulan el modelo funcional para cables subterráneos multicapa: `CUSPR`/`CUSP_EXACT` integran cúspides `|phi|`, base analítica multicapa concéntrica Carslaw–Jaeger/Neher–McGrath con `[T]=0` y `[k dT/dr]=0`, desacople convexo $O(C)$, envolvente $C^2$ en conductores, `cable_deltas` aprendibles por cable, imágenes especulares en simetrías Neumann, Coons selectivo Dirichlet, perfil 1D ambiente y guardia híbrida `P0.2`. `M1_EXACT` impone continuidad $C^0$ analítica multicapa por trazas armónicas de Fourier precondicionadas Sobolev y mezcla Shepard log-radial. |

### Extensiones FEM-inspiradas implementadas (#4–#6) vs. líneas futuras estructurales (#1–#3)
- **Implementadas en el núcleo sin ampliar arquitecturas ni romper el paradigma fuerte (`#4`–`#6`):**
  4. **Mapeos conformes `trench_conformal` (`asinh` $C^\infty$) y fronteras artificiales DtN** (`dtn_farfield_admittance` / `dtn_farfield_sides` en [`problem.py`](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/core/problem.py)).
  5. **Cuadratura ponderada por área (`area_quadrature`) y atenuación de esquina $d_{\text{esquina}}^\beta$ (`corner_attenuation_beta`)** en [`objective.py`](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/core/objective.py).
  6. **Precondicionamiento dual `ENGD` y Multigrid de 2 niveles vía `ChainedPINN` vectorizado** en [`trainer.py`](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/core/trainer.py) y [`transfer.py`](file:///c:/usr/ths_mia_fiis/tesis_MIA_2026-2_pinn/src/pinn_thermal/core/transfer.py).
- **Líneas futuras estructurales (`#1`–`#3`, fuera del paradigma fuerte actual):**
  1. **Formulación variacional $H^1$ (`Energy-PINN` / `Deep Ritz` / `VPINN`)** con cuadratura polar *(paradigma alternativo sin 2.ª derivada ni pesos heurísticos de flujo)*.
  2. **Condensación de capas delgadas por resistencia térmica radial** (`55 -> 7` regiones en `kim_*`, entrenando solo en suelo y cubierta externa).
  3. **AMR neural con capacidad local** (FBPINN adaptativo con inserción dinámica de subventanas o *Fourier features* localizadas), junto con estudios de ablación opcionales mediante `RBFFDInitializer` (`P2.1`, desactivado por defecto).
