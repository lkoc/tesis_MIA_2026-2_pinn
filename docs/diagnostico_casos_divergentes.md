# Diagnóstico Técnico Exhaustivo de los Casos Divergentes y Críticos (`KIM` y `symmetric_full/half`)

> **Alcance del documento:** auditoría física, geométrica, numérica y algorítmica unificada de los dos únicos grupos responsables de todas las divergencias (`17 / 17`) y del colapso de precisión en las campañas `PINN_V4`:
> 1. **Grupo 1 — Familia `KIM` (`5` casos, `55` regiones):** `kim_2024_thermal_original`, `kim_layered`, `kim_pac`, `kim_sand`, `kim_v5_summer` (**`8/17 = 47.1 %`** de las divergencias).
> 2. **Grupo 2 — Controles de Simetría (`2` casos, `9` y `5` regiones):** `symmetric_full` y `symmetric_half` (**`9/17 = 52.9 %`** de las divergencias).
>
> Incluye verificación frente al solver **FEM $P_2$** de Etapa 0, análisis completo de las campañas **PINN** (Etapas 3, 4A y 4B), matriz unificada de mejoras **`P0`–`P3`** y síntesis para la tesis sobre **por qué los cables enterrados resultan tan difíciles para las PINN y cómo lidiar con ellos**.  
> **Nota:** este documento es estrictamente diagnóstico; no modifica código (`src/`), pruebas (`tests/`), cuadernos (`notebooks_campaign/`) ni archivos `problem.json` (`cases/`).

---

## 1. Resumen Ejecutivo Unificado

| Pregunta planteada | Respuesta directa respaldada por evidencia | Ver sección |
| :--- | :--- | :---: |
| **1. ¿Las mejoras planteadas para `KIM` (`P0.1`–`P0.3`) resuelven también `symmetric_full/half`?** | **Parcialmente sí, pero NO por completo.** `P0.2` (suprimir `_apply_exact_natural_bcs` singular) elimina **todas** las divergencias (`17/17`) de `CUSP_EXACT` tanto en `KIM` como en `symmetric_*`, y `P0.1` (energía global + por cable) rompe la fuga energética por capas (`96 %` en `kim_2024`, `56–100 %` en `symmetric_*`). Sin embargo, al auditar `symmetric_full/half` se descubrieron **2 causas críticas adicionales (`P0.4` y `P0.5`)** que impedirían su convergencia sin corregirlas: **`"temperature_scale_K": 1.0`** y el bug de **`_coons_boundary`** anulando el borde Neumann adiabático `x = 0`. | [§ 4](#4-diagn%C3%B3stico-del-grupo-2--controles-de-simetr%C3%ADa-symmetric_full-y-symmetric_half), [§ 5](#5-s%C3%ADntesis-de-causas-ra%C3%ADz-compartidas-vs-espec%C3%ADficas) |
| **2. ¿Están bien planteados ambos grupos respecto a sus fuentes?** | **Geometría de cables fiel en ambos**, pero se hallaron defectos reales en los JSON: **(a)** en `KIM`, `kim_layered` y `kim_v5_summer` desplazan la conductividad del suelo `-0.152 W/(m·K)` por base `1.365` en lugar de `1.517`, y `kim_v5_summer` genera esquina singular de `12 K`; **(b)** en `symmetric_full/half`, ambos JSON fijan **`temperature_scale_K: 1.0`** (los únicos `2/29` casos así del catálogo) más esquina singular de `5 K`. | [§ 3.1](#31-geometr%C3%ADa-conductividades-y-hallazgos-forenses-en-los-json-de-kim), [§ 4.1](#41-definici%C3%B3n-f%C3%ADsica-y-defecto-cr%C3%ADtico-de-escala-temperature_scale_k-10) |
| **3. ¿FEM $P_2$ resuelve bien ambos grupos?** | **Sí.** Los `5` casos `KIM` (`L1→L2`) y los `2` `symmetric_*` (`L3→L4`) convergen con `dT_pair ≤ 0.0119 K`, verificando simetría exacta $\lvert T_{\max}^{\text{full}} - T_{\max}^{\text{half}}\rvert = 0.0000\text{ K}$. Solo los casos con esquina Dirichlet-Robin retienen balance FEM ligeramente elevado (`1.56→1.07 %` en `kim_v5_summer`, `0.93 %` en `symmetric_full`, `0.84→0.70 %` en `symmetric_half`). | [§ 3.2](#32-verificaci%C3%B3n-de-fem-p_2-en-kim-etapa-0), [§ 4.2](#42-verificaci%C3%B3n-de-fem-p_2-y-simetr%C3%ADa-en-etapa-0) |
| **4. ¿Dónde ocurren exactamente todas las divergencias de la campaña?** | De `1,022` corridas, **`17 / 17 (100 %)` ocurren exclusivamente en `CUSP_EXACT`** con fronteras mixtas Robin/Neumann: **`8/17` en `KIM`** y **`9/17` en `symmetric_full/half`**. `M0R`, `FBPINN`, `M1` y `DCSNN` tienen `0` divergencias, y ningún caso Dirichlet puro diverge. | [§ 2](#2-mapa-global-de-divergencias-y-colapsos-en-la-campa%C3%B1a-1022-corridas) |
| **5. ¿Basta aumentar pasos (20,000) o cambiar de arquitectura sin parchear el código?** | **No.** En `kim_2024_thermal_original` (`8000+100` en 4B, `3.5 h`), `FBPINN/M0R/M1` siguen congelados en `ΔTmax ≈ 24.1 K / Bal ≈ 96.0 %`; en `symmetric_full/half`, `T_scale = 1.0` aplasta la salida de `M0R/FBPINN/M1/DCSNN` a `16–19 °C` (`ΔTmax = 18–22 K`) e infla la pérdida Robin `300,000×`. | [§ 3.4](#34-por-qu%C3%A9-solo-m%C3%A1s-pasos-p-ej-20000-no-funciona), [§ 4.3](#43-desempe%C3%B1o-pinn-en-etapas-3-y-4a-y-diagn%C3%B3stico-paso-0) |
| **6. ¿Cuál es el plan unificado recomendado?** | Implementar primero **`P0.1`–`P0.5`** (conservación energética global+cable, **`CUSP_EXACT_BC`** sin Hermite singular, descomposición 1D ambiental, guarda de `T_scale`, y `_coons_boundary` selectivo solo en Dirichlet), luego **`P1.1`–`P1.4`** (muestreo multiescala, `cable_deltas` multicable + `width=64`, zoom `FBPINN`) y culminar con flujo híbrido **`RBFFDInitializer`** o **`ChainedPINN`** en `float64`. | [§ 7](#7-hoja-de-ruta-unificada-de-cambios-propuestos-p0p3), [§ 9](#9-conclusiones-por-qu%C3%A9-los-cables-enterrados-son-dif%C3%ADciles-para-las-pinn-y-c%C3%B3mo-lidiar-con-ellos) |

---

## 2. Mapa Global de Divergencias y Colapsos en la Campaña (`1,022` corridas)

Según [`CAMPAIGN_REPORT.md`](../notebooks_campaign/campaign_workspace/CAMPAIGN_REPORT.md), la campaña completa ejecutó **`1,005` corridas completadas** (`222` calificadas `STRICT`, **`0` calificadas en `KIM` (`0/150`)** y **`0` calificadas en `symmetric_*` (`0/51`)**) más **`17` corridas divergidas** (`1,022` totales):

| Etapa | Fuente | Corridas totales | Divergidas | Grupo `KIM` | Grupo `symmetric_*` | Motivo y paso exacto de `DivergenceGuard` |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| Etapa 1 | `stage1_smoke_summary.json` | 40 | **0** | — | — | *(sin `KIM` ni `symmetric_*`)* |
| Etapa 2 | `stage2_selection_summary.json` | 80 | **0** | — | — | *(sin `KIM` ni `symmetric_*`)* |
| Etapa 3 | `stage3_multicase_smoke/summary.json` | 435 | **9** | `kim_2024_thermal_original:CUSP_EXACT` (`3/3` sem.) | `symmetric_full:CUSP_EXACT` (`3/3`), `symmetric_half:CUSP_EXACT` (`3/3`) | Adam paso `100`, pérdida `3.51e6 – 1.07e12 > 1e5` |
| Etapa 4A | `stage4_adaptive_campaign/summary.json` | 435 | **6** | `kim_2024_thermal_original:CUSP_EXACT` (`3/3` sem.) | `symmetric_half:CUSP_EXACT` (`3/3` sem.) | Adam paso `200` (`~4.2–5.2e11`) o `nan` en `lbfgs paso 0` |
| Etapa 4B | `stage4_long_focused/summary.json` | 32 | **2** | `kim_2024_thermal_original:CUSP_EXACT` (`1`), `kim_v5_summer:CUSP_EXACT` (`1`) | *(no incluido en 4B)* | Adam paso `100` (`1.225e12` y `4.559e4`) |
| **Total** | **Campaña completa** | **1,022** | **17** | **8 / 17 (47.1 %)** | **9 / 17 (52.9 %)** | **17 / 17 (100 %) ocurren únicamente en `CUSP_EXACT`** |

**Patrón global inequívoco:**
- **Cero (`0`) divergencias** en `M0R`, `FBPINN`, `M1` y `DCSNN` sobre `> 800` corridas.
- **Cero (`0`) divergencias** en ningún caso con fronteras **Dirichlet puras** (`kim_sand`, `kim_pac`, `kim_layered`, `xlpe_*`, `aras_*`, `cable_disk`).
- **Todas las divergencias (`17/17`)** ocurren en **`CUSP_EXACT` con fronteras mixtas Robin/Neumann**, aunque los casos restantes sin divergir de `KIM` y `symmetric_*` sufren **colapsos severos de precisión (`18–25 K`)** por causas numéricas y de formulación distintas que se desglosan a continuación.

---

## 3. Diagnóstico del Grupo 1 — Familia `KIM` (`5` casos, `55` regiones)

### 3.1 Geometría, conductividades y hallazgos forenses en los JSON de `KIM`

La familia `KIM` modela el sistema UPCS 154 kV de Kim et al. (2025, *Geothermics*, 125, 103151, DOI `10.1016/j.geothermics.2024.103151`; véase [`trazabilidad_29_casos_estudio.md`](./trazabilidad_29_casos_estudio.md#L110-L125)): **6 cables idénticos de 9 capas concéntricas** (`54` subregiones + `background` = `55` regiones, `54` interfaces circulares), dispuestos en `x ∈ {-0.4, 0.0, 0.4} m` e `y ∈ {-1.6, -1.2} m`, con $r_{\text{out}} = 0.110\text{ m}$ (`180.0 mm` de luz libre entre casings) y potencia DC a $20\,^\circ\text{C}$ de $15.8954\text{ W/m}$ por cable ($P_{\text{tot}} = 95.3724\text{ W/m}$).

| Capa | Tipo / Material | Radio int.–ext. `[mm]` | Espesor `[mm]` | Área `[m²]` | $k$ `[W/(m·K)]` | $Q$ `[W/m³]` | Escala `local_T` `[K]` | Escala `div` `[W/m³]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `layer_0` | Disco (Cu) | `0.0 – 21.2` | `21.2` | `1.412e-3` | `400.000` | `11,257.71` | `0.0126` | `11,257.7` |
| `layer_1..3` | Pantallas + XLPE (`3` capas) | `21.2 – 41.5` | `2.0 / 17.0 / 1.3` | `2.79e-4 .. 3.39e-3` | **`0.2857`** *(igual en las 3)* | `0.0` | `0.28 – 4.75` | `4,694 – 56,978` |
| `layer_4` | Corona (Cinta semi.) | `41.5 – 42.5` | **`1.0`** | **`2.639e-4`** | **`0.1670`** | `0.0` | `0.3607` | **`60,234.1`** |
| `layer_5` | Corona (Vaina Al) | `42.5 – 45.0` | `2.5` | `6.872e-4` | `237.000` | `0.0` | **`0.0006`** | `23,129.9` |
| `layer_6..8` | Cubierta + CLSM + Casing | `45.0 – 110.0` | `5.0 / 50.0 / 10.0` | `1.49e-3 .. 2.36e-2` | `0.2857 / 2.15 / 0.2857` | `0.0` | `0.78 – 0.93` | `674.6 – 10,652` |

Hallazgos forenses verificados directamente sobre los 5 JSON:
1. **Interfaces redundantes:** `layer_1`, `layer_2` y `layer_3` tienen idéntico $k = 0.2857$ y $Q = 0$, introduciendo **`12` interfaces ficticias** (`2 × 6` cables) donde $[\nabla T] = 0$.
2. **Defecto real de conductividad (`-0.152 W/(m·K)`) en [`kim_layered/problem.json`](../cases/thesis_curated/kim_layered/problem.json) y [`kim_v5_summer/problem.json`](../cases/thesis_curated/kim_v5_summer/problem.json):** la fórmula `tanh` de ambos JSON parte de la base `(1.365)` (arena) en lugar de `(1.517)` (Capa 3 CL), de modo que al evaluar en campo produce `L1(y=-0.1) = 1.6520`, `L2(y=-1.0) = 1.1991` y `L3(y=-3.0) = 1.3650` (todas desplazadas `-0.152 W/(m·K)` respecto a `1.804 / 1.351 / 1.517` del paper; el bloque PAC sí evalúa correctamente `2.0938`). Como FEM y PINN leen la misma expresión, esto **no explica** el error PINN-vs-FEM, pero conviene sanearlo para fidelidad física con el paper (`P3.1`).
3. **Singularidad de esquina de `12 K` en [`kim_v5_summer/problem.json`](../cases/thesis_curated/kim_v5_summer/problem.json):** los laterales `Dirichlet 15.2 °C` llegan hasta `y = 0` tocando `top` (`Robin h = 14.605, T_inf = 27.2 °C`), induciendo un flujo singular $|\nabla T| \sim r^{-1+\epsilon}$ en `(-4, 0)` y `(+4, 0)`.

### 3.2 Verificación de FEM $P_2$ en `KIM` (Etapa 0)

FEM $P_2$ (Gmsh + DOLFINx/MUMPS, [`stage0_fem_mesh_independence.md`](../notebooks_campaign/campaign_workspace/stage0_fem_mesh_independence.md)) **converge limpiamente en los 5 casos en el primer par `L1 → L2`** en `~10 s` gracias al mallado adaptativo milimétrico y al solver directo MUMPS:

| Caso `KIM` | Dominio `[m]` | Fronteras | $T_{\max}$ `L1` `[°C]` | Celdas / DOFs `L1` | Balance `L1 → L2` `[%]` | $\lvert\Delta T_{\max}\rvert$ par `[K]` | NRMSE par `[%]` | $\text{GCI}_{T_{\max}}$ `[K]` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kim_2024_thermal_original` | `91 × 45.5` | `bot` D `15.2`, `top` R `27.2`, `sides` N `0` | **56.4527** | `70,970 / 142,067` | `0.2329 → 0.0911` | `0.00151` | `0.00011` | `0.0085` |
| `kim_layered` | `8 × 4` | 4 bordes Dirichlet `20.0 °C` | **47.9243** | `78,985 / 158,062` | `0.0097 → 0.0008` | `0.01138` | `0.00809` | `0.0550` |
| `kim_pac` | `8 × 4` | 4 bordes Dirichlet `20.0 °C` | **47.8113** | `78,985 / 158,062` | `0.0257 → 0.0042` | `0.01131` | `0.00814` | `0.0547` |
| `kim_sand` | `8 × 4` | 4 bordes Dirichlet `20.0 °C` | **49.7382** | `78,985 / 158,062` | `0.0266 → 0.0045` | `0.01188` | `0.00779` | `0.0574` |
| `kim_v5_summer` | `8 × 4` | `bot/sides` D `15.2`, `top` R `27.2` | **50.6247** | `78,985 / 158,062` | **`1.5637 → 1.0695`** | `0.01128` | `0.04235` | `0.0545` |

### 3.3 Resultados PINN en `KIM` (Etapa 4A `seed_0` y Etapa 4B `8000 Adam + 100 L-BFGS`)

| Etapa | Caso (`Tref °C`) | Arquitectura | Estado | $T_{\text{pred}}$ `[°C]` | $\lvert\Delta T_{\max}\rvert$ `[K]` | NRMSE `[%]` | Bal. global `[%]` | Bal. `bg` `[%]` | RMSE `bg` `[K]` | RMSE cables med/máx `[K]` | Tiempo `[s]` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **4A** | `kim_2024_thermal_original` (`56.45`) | `CUSP_EXACT` | `diverged` | `39.50` | `16.95` | `195.11` | `5020.12` | `5019.52` | `80.49` | `16.34 / 17.25` | `~550` |
| **4A** | `kim_2024_thermal_original` (`56.45`) | `M0R` | `completed` | `32.31` | `24.15` | **`2.63`** | `96.03` | `0.03` | `1.08` | `21.31 / 24.16` | `1,300` |
| **4A** | `kim_2024_thermal_original` (`56.45`) | `FBPINN` | `completed` | `32.08` | `24.37` | `2.98` | `95.26` | `0.15` | `1.22` | `21.54 / 24.41` | `5,800` |
| **4A** | `kim_2024_thermal_original` (`56.45`) | `M1` / `DCSNN` | `completed` | `31.73 / 31.28` | `24.73 / 25.18` | `2.81 / 2.69` | `96.82 / 96.04` | `0.31 / 0.01` | `1.15 / 1.10` | `21.6 / 25.3` | `~5k / 3.8k` |
| **4A** | `kim_layered` (`47.92`) | `CUSP_EXACT` | `completed` | `41.21` | **`6.71`** | **`5.53`** | **`0.02`** | `0.14` | `1.46` | `6.09 / 6.74` | `5,883` |
| **4A** | `kim_layered` (`47.92`) | `M1` / `FBPINN` | `completed` | `38.83 / 37.61` | `9.10 / 10.32` | `7.19 / 8.48` | `24.88 / 10.37` | `0.08 / 0.15` | `1.91 / 2.25` | `7.7–9.2 / 10.5` | `~6k / 7k` |
| **4A** | `kim_pac` (`47.81`) | `CUSP_EXACT` | `completed` | `41.17` | **`6.64`** | **`5.50`** | **`0.24`** | `0.17` | `1.45` | `6.01 / 6.65` | `5,526` |
| **4A** | `kim_sand` (`49.74`) | `CUSP_EXACT` | `completed` | `47.56` | **`2.18`** | **`1.88`** | **`0.77`** | `0.03` | **`0.54`** | `1.62 / 2.23` | `4,451` |
| **4A** | `kim_v5_summer` (`50.62`) | `FBPINN` / `M1` | `completed` | `37.83 / 36.67` | `12.79 / 13.95` | `8.35 / 8.46` | `40.09 / 65.56` | `0.95 / 2.07` | `2.81 / 2.84` | `11.5–12.5 / 15.3` | `4.8k / 3.1k` |
| **4A** | `kim_v5_summer` (`50.62`) | `CUSP_EXACT` | `completed` | `36.41` | `14.21` | `42.54` | `11.40` | `11.32` | `15.08` | `13.73 / 14.23` | `7,314` |
| **4B** | `kim_2024_thermal_original` (`56.45`) | `CUSP_EXACT` | `diverged` | `39.50` | `16.95` | `108.40` | `2808.63` | `2809.24` | `44.72` | `16.34 / 17.25` | `627` |
| **4B** | `kim_2024_thermal_original` (`56.45`) | `FBPINN` | `completed` | `32.31` | `24.15` | **`2.51`** | **`96.05`** | `0.08` | **`1.03`** | `21.21 / 24.26` | **`12,589`** |
| **4B** | `kim_2024_thermal_original` (`56.45`) | `M0R` / `M1` | `completed` | `32.29 / 32.41` | `24.16 / 24.04` | `2.78 / 2.68` | **`95.99 / 96.09`** | `0.01 / 0.04` | `1.14 / 1.10` | `21.2 / 24.6` | `2.8k / 4.7k` |
| **4B** | `kim_v5_summer` (`50.62`) | `CUSP_EXACT` | `diverged` | `36.41` | `14.21` | `11.04` | `217.98` | `218.20` | `3.75` | `13.73 / 14.23` | `328` |
| **4B** | `kim_v5_summer` (`50.62`) | `FBPINN` | `completed` | `44.79` | **`5.84`** | **`4.37`** | **`7.91`** | `1.21` | **`1.49`** | `5.41 / 6.48` | **`11,849`** |
| **4B** | `kim_v5_summer` (`50.62`) | `M1` / `M0R` | `completed` | `41.62 / 40.83` | `9.00 / 9.80` | `7.13 / 7.19` | `17.78 / 20.42` | `2.47 / 2.01` | `2.43 / 2.44` | `8.5–9.0 / 10.2` | `4.9k / 2.8k` |

### 3.4 Diagnóstico específico de `KIM` y por qué «solo más pasos (20,000)» NO funciona

1. **Atractor espurio del `96 %` (`objective.py:1013`):** en Etapa 4B sobre `kim_2024_thermal_original`, `FBPINN`, `M0R` y `M1` convergen exactamente al **mismo estado térmico falso** ($T_{\text{pred}} \approx 32.3\,^\circ\text{C}$, `bg_bal = 0.01–0.08 %`) donde cada una de las `54` capas de los 6 cables fuga `~1.70 W/m` (`9.9–10.9 W/m` por nivel de capa × `9` capas = **`91.6 / 95.37 W/m = 96.0 %`**). Como `surf_parts["energy"]` suma cuadrados por región (`54 × (1.696 / 95.372)^2 = 0.01708`), ese fraude energético cuesta **`54×` menos** que el desbalance global real `(91.6/95.37)^2 = 0.922`!
2. **Ceguera espacial en el suelo `91 × 45.5 m`:** `sample_interior(background, 512, "mixed")` coloca **`0 / 512` (`0.0 %`)** puntos en la zanja `[-1, 1] × [-2.2, 0]` (`98.4 %` cae a `> 5 m`), y `FBPINN` construye ventanas `2×2` de **`56.9 × 28.4 m`** incapaces de resolver los `180 mm` entre ductos.
3. **Rigidez `91,000 : 1` y limitaciones multicable en `CUSPR`/`CUSP_EXACT`:** razón de áreas `1.57 × 10^7 : 1`, contraste de conductividad `2,395 : 1`, contraste `divergence` `1.61 × 10^6 : 1`, `cable_deltas` desactivado (`None`) cuando hay `> 1` cable ([`cusp.py:297–301`](../src/pinn_thermal/models/cusp.py#L297-L301)), `k_soil` muestreado en un único punto dentro del PAC (`2.094` en vez de `1.20–1.65` exterior, triplicando el error en `kim_pac/layered`), y `width=32` comprimiendo `62` entradas (`2 xy + 6 dist + 54 cusps`).
4. **Inutilidad de escalar a `20,000` pasos:** en `kim_2024_thermal_original`, pasar de Etapa 3 a Etapa 4B (`8000+100`, `12,589 s` en `FBPINN`) solo movió `ΔTmax` de `24.64` a `24.15 K`; `20,000` pasos tardarían **`~8–9 h/corrida`** atascados en el mismo atractor `96 %`.

---

## 4. Diagnóstico del Grupo 2 — Controles de Simetría `symmetric_full` y `symmetric_half`

### 4.1 Definición física y defecto crítico de escala (`"temperature_scale_K": 1.0`)

Los casos [`symmetric_full/problem.json`](../cases/thesis_curated/symmetric_full/problem.json) y [`symmetric_half/problem.json`](../cases/thesis_curated/symmetric_half/problem.json) implementan el ensayo de **simetría especular bilateral** sobre el cable XLPE monocore de 4 capas (`r = 5.5 / 12.0 / 13.0 / 15.0 mm`; $k = 400 / 0.286 / 380 / 0.45$, $Q = 148,050.4\text{ W/m}^3$, $P_c = 14.0697\text{ W/m}$):

- **`symmetric_full` (`9` regiones):** dominio `[-4, 4] × [-4, 0]` (`32 m²`), **2 cables** en `(-0.5, -1.5)` y `(0.5, -1.5)` ($P_{\text{tot}} = 28.1394\text{ W/m}$); `top`: **Robin** (`h=15.0, T_inf=20.0 °C`); `bottom/left/right`: **Dirichlet** `15.0 °C`.
- **`symmetric_half` (`5` regiones):** medio dominio `[0, 4] × [-4, 0]` (`16 m²`), **1 cable** en `(0.5, -1.5)` ($P_{\text{tot}} = 14.0697\text{ W/m}$); `top`: **Robin** (`h=15.0, T_inf=20.0 °C`); `bottom/right`: **Dirichlet** `15.0 °C`; `left (x = 0)`: **Neumann adiabático** `q_n = 0.0`.

Una **auditoría de escalas sobre los 29 casos del catálogo** reveló un defecto crítico exclusivo de estos dos archivos (línea 15 de ambos JSON):

| Grupo de casos (29 total) | `T_ref` `[°C]` | `T_scale` `[K]` | `bg_flux` `[W/m²]` | `bg_div` `[W/m³]` | Consecuencia física/numérica |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Resto de `27` casos (`KIM`, `XLPE`, `ARAS`, `MMS`, `coaxial_*`, `cable_disk`, `annulus`, etc.) | `15.2 – 20.0` | **`29.59 – 100.00 K`** | `1.70 – 931.2` | `0.037 – 931.2` | Amplitud del modelo funcional $\sim \Delta T_{\text{real}}$; residuos $\mathcal{O}(1\text{–}10^2)$. |
| **`symmetric_full` y `symmetric_half`** (`2 / 29`) | `15.00` | **`1.00 K`** *(forzado en JSON)* | **`0.2500`** | **`0.0625`** | Salida MLP comprimida `~30×`; pérdida Robin inflada **`~2,500×`**, PDE inflado **`~2,500×`**! |

*(Verificación en [`problem.py:612–645`](../src/pinn_thermal/core/problem.py#L612-L645): si se omitiera esa clave, `_temperature_scale()` estimaría automáticamente `~30–35 K` mediante Neher-McGrath, mientras que escribir `"temperature_scale_K": 1.0` en el JSON anula dicho cálculo y además queda fijado dentro de `physics_sha256` en [`problem.py:164–165`](../src/pinn_thermal/core/problem.py#L164-L165)).*

### 4.2 Verificación de FEM $P_2$ y simetría en Etapa 0

| Caso | Nivel | Celdas / DOFs $P_2$ | $T_{\min}$ / $T_{\max}$ `[°C]` | Potencia / Flujo borde `[W/m]` | Balance `[%]` | $\lvert\Delta T_{\max}\rvert$ par `[K]` | $\text{GCI}_{T_{\max}}$ `[K]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `symmetric_full` | `L3` *(ret.)* | `101,742 / 203,725` | `15.000 / 38.0492` | `28.1220 / 28.3897` | `0.9310 %` | `0.00662` | `0.0319` |
| `symmetric_full` | `L4` | `269,776 / 539,945` | `15.000 / 38.0558` | `28.1330 / 28.4245` | `0.9884 %` | — | — |
| `symmetric_half` | `L3` *(ret.)* | `60,807 / 121,940` | `15.000 / 38.0492` | `14.0610 / 14.1858` | `0.8409 %` | `0.00662` | `0.0317` |
| `symmetric_half` | `L4` | `163,067 / 326,668` | `15.000 / 38.0558` | `14.0665 / 14.1726` | `0.7046 %` | — | — |

FEM $P_2$ verifica la simetría bilateral al décimo de milikelvin ($\lvert T_{\max}^{\text{full}} - T_{\max}^{\text{half}}\rvert = 0.0000\text{ K}$), reflejando un balance residual de `0.84–0.99 %` causado únicamente por la **discontinuidad de esquina de `5 K`** (`top` Robin $T_\infty=20\,^\circ\text{C}$ vs. laterales Dirichlet $15\,^\circ\text{C}$).

### 4.3 Desempeño PINN en Etapas 3 y 4A y diagnóstico Paso 0

**Resumen cuantitativo en Etapa 3 (media 3 semillas) y Etapa 4A (`seed_0`, `lbfgs_4` o último paso):**

| Caso | Arquitectura | E3 estado / `ΔTmax` / `NRMSE` | 4A estado | $T_{\text{pred}}$ `[°C]` | $\lvert\Delta T_{\max}\rvert$ `[K]` | NRMSE `[%]` | Bal. global `[%]` | Paso 0 `pde` / `rob` (`hist[0]`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `symmetric_full` | `CUSP_EXACT` | **`diverged 3/3`** (`1.73 K / 466 %`) | `completed`* | `36.32` | **`1.71`** | `21.34` | **`750.90`** | `pde = 3.18e8` (`end pde = 1.54e5`) |
| `symmetric_full` | `DCSNN` | `completed` (`19.91 K / 10.4 %`) | `completed` | `17.74` | `20.29` | `10.28` | `87.89` | `9.45e3` / **`8.63e4`** |
| `symmetric_full` | `FBPINN` | `completed` (`21.55 K / 12.9 %`) | `completed` | `17.44` | `20.60` | `11.30` | `100.30` | `4.88e5` / **`9.17e4`** |
| `symmetric_full` | `M0R` | `completed` (`20.55 K / 10.6 %`) | `completed` | `17.72` | `20.31` | `10.13` | `113.38` | `3.10e4` / **`8.01e4`** |
| `symmetric_full` | `M1` | `completed` (`21.47 K / 13.0 %`) | `completed` | `16.22` | `21.81` | `13.85` | `171.88` | `3.62e5` / **`9.28e4`** |
| `symmetric_half` | `CUSP_EXACT` | **`diverged 3/3`** (`3.68 K / 273 %`) | **`diverged 3/3`** | `34.28` | **`3.77`** | `45.17` | **`1021.67`** | **`pde = 1.62e12`** (`nan` en L-BFGS) |
| `symmetric_half` | `DCSNN` | `completed` (`19.66 K / 10.6 %`) | `completed` | `18.74` | `19.29` | `11.01` | `57.38` | `5.23e3` / **`7.92e4`** |
| `symmetric_half` | `FBPINN` | `completed` (`20.47 K / 10.0 %`) | `completed` | `19.18` | `18.86` | `11.61` | `56.57` | `2.51e3` / **`9.55e4`** |
| `symmetric_half` | `M0R` | `completed` (`18.61 K / 10.0 %`) | `completed` | `18.28` | `19.75` | `9.77` | `51.56` | `1.32e4` / **`7.90e4`** |
| `symmetric_half` | `M1` | `completed` (`20.67 K / 10.2 %`) | `completed` | `17.27` | `20.77` | `10.63` | `68.48` | `1.53e6` / **`7.17e4`** |

*\*En `symmetric_full`, `CUSP_EXACT` no alcanzó el umbral de parada `1e5` en Etapa 4A solo porque el descenso desde `3.18e8` llegó a `1.54e5` con balance de `750.9 %` (`214.3 W/m` espurios en `background` frente a `28.14 W/m`).*

**Pruebas diagnósticas en Paso 0 (`n_interior=512`, semilla `0`, localización exacta de máximos):**

1. **Explosión de `_apply_exact_natural_bcs` (`CUSP_EXACT`):**
   - En `symmetric_full`: `pde = 1.83e6` (y `3.18e8` con `focused=True`), cuyo punto peor (`r2 = 1.46e8`) está exactamente en **`(-3.9827, -0.0441)`** — a solo `1.7 cm` de la esquina Dirichlet-Robin `(-4, 0)`, llevando la temperatura inicial a **`T_bg ∈ [-7.84, 24.36] °C`**.
   - En `symmetric_half`: `pde = 5.97e7` (y `1.62e12` con `focused=True`), con `worst_bg_r2 = 2.71e10` en **`(0.5088, -1.5389)`** (`3.99 cm` del centro del cable `(0.5, -1.5)`, justo en el halo de transición de `interior_zero_factor = psi`), llevando `T_bg` a **`-23.24 °C`**.
2. **Defecto oculto descubierto en `CUSPR` ([`cusp.py:404–427, 470–475`](../src/pinn_thermal/models/cusp.py#L404-L475)):**
   Al probar **`CUSPR`** *(sin `_apply_exact_natural_bcs`)* en `symmetric_half`, `pde` bajó respecto a `CUSP_EXACT`, **pero aún conservó un pico gigante de `pde = 8.86e5` con `worst_bg_r2 = 4.41e8` exactamente en `(0.5088, -1.5389)`**! ¿Por qué?
   - `CuspRegionScaledPINN` calcula `f_sub = f_xy - psi * _coons_boundary(xy, c)` **siempre que exista cualquier borde Dirichlet (`self._has_dirichlet`)**, anulando el potencial log-radial en **los 4 lados del rectángulo**, **incluso sobre bordes Neumann adiabáticos (`x = 0` en `symmetric_half`, `x = ±45.5` en `kim_2024_thermal_original`) y bordes Robin (`y = 0`)**.
   - En `symmetric_half`, como el cable `(0.5, -1.5)` dista apenas `0.5 m` del plano de simetría adiabático `x = 0`, imponer `f_sub = 0` en `x = 0` introduce una **fuente imagen negativa antífísica** (`T_cable` enfriado por el eje de simetría, cuando físicamente existe otro cable igual en `(-0.5, -1.5)`!) y obliga a `s_env` (`r_blend = 0.45 m`) a cancelar un salto enorme sobre `30 cm` alrededor del cable. Esto explica además el déficit `-3.77 K` (`34.28 °C` vs `38.05 °C`).
3. **Colapso por `T_scale = 1.0 K` en `M0R`, `FBPINN`, `M1`, `DCSNN`:**
   - Con `T_scale = 1.0 K`, la salida inicial de `M0R` está comprimida en `T_bg ∈ [14.79, 15.34] °C`, mientras el borde superior Robin busca $T_\infty = 20\,^\circ\text{C}$ con `h = 15.0`. El residuo Robin evaluado como `((q_r - 15*(t_r - 20)) / 0.25)^2` vale `~9.0 × 10^4` (y **`~9.0 × 10^5` ponderado por `w_robin = 10`**, **`300,000×` mayor que `pde = 2.97`**!).
   - Simultáneamente, la suma de desbalances por capas (`objective.py:1013`) permite que `background` solo transporte `0.019 W/m` en `symmetric_half:FBPINN` mientras las 4 capas del cable fugan `2.13 + 1.84 + 2.05 + 1.95 = 7.96 / 14.07 W/m` (`56.6 %`), congelando el conductor en `~18–19 °C` (`ΔTmax = 18–22 K`).

---

## 5. Síntesis de Causas Raíz Compartidas vs. Específicas

| ID | Causa raíz | Origen exacto en código / JSON | Grupo(s) afectados | Efecto cuantificado observado |
| :---: | :--- | :--- | :---: | :--- |
| **CR1** | **Laguna Cauchy-Schwarz en `energy`** (solo suma regional $1/N$, sin balance global ni por cable) | [`objective.py:1013`](../src/pinn_thermal/core/objective.py#L1013) | **`KIM`** + **`symmetric_*`** | `96.0 %` fuga en `kim_2024` (`Tpred=32.3 °C`); `56.6–100.3 %` fuga en `symmetric_*` (`Tpred=17–19 °C`). |
| **CR2** | **Explosión `_apply_exact_natural_bcs`** (`l_loc = 0.25 * span` + `interior_zero_factor = psi` cerca de `r_out`) | [`exact.py:303–370, 1016–1025`](../src/pinn_thermal/models/exact.py#L303-L370) | **`KIM` (Robin/Neu)** + **`symmetric_*`** | **`17 / 17 (100 %)` de las divergencias** (`pde ~ 10^6–10^{16}` en Paso 0, `T_bg = -386..+436 °C`). |
| **CR3** | **`"temperature_scale_K": 1.0`** forzado en los JSON de simetría | [`symmetric_full`](../cases/thesis_curated/symmetric_full/problem.json#L15), [`symmetric_half`](../cases/thesis_curated/symmetric_half/problem.json#L15) | **`symmetric_full` / `half`** | `flux_scale = 0.25` (`rob = 9e4`, **`300,000×` > `pde`**) y `div_scale = 0.0625` (`2,500×` amplificado); colapso a `17–19 °C`. |
| **CR4** | **`_coons_boundary` anula `f_sub` en bordes Neumann/Robin** cuando `_has_dirichlet=True` | [`cusp.py:404–427, 470–475`](../src/pinn_thermal/models/cusp.py#L404-L475) | **`symmetric_half`** + **`kim_2024`** *(y cualquier mixto)* | Fuente imagen negativa en `x = 0`: `worst_bg_r2 = 4.41e8` en `CUSPR` (`3.99 cm` del cable) y `-3.77 K` en `Tmax`. |
| **CR5** | **Rigidez multiescala extrema y 55 regiones** (`91,000:1`, `k` `2,395:1`, `12` interfaces ficticias) | Geometría [`kim_*/problem.json`](../cases/thesis_curated/kim_2024_thermal_original/problem.json) | **`KIM`** | `FBPINN` `132k` params (`3.5 h`), `M1` `125k` params; cuello `62 → 32` en `CUSP*`. |
| **CR6** | **Ceguera de muestreo (`0/512` en zanja)** + ventanas `56.9×28.4 m` en `FBPINN` | [`problem.py:768–806`](../src/pinn_thermal/core/problem.py#L768-L806), [`fbpinn.py:123–160`](../src/pinn_thermal/models/fbpinn.py#L123-L160) | **`KIM`** *(y menor grado `8×4 m`)* | Casi 0 puntos uniformes cerca de cables; ninguna ventana `FBPINN` dedicada a la zanja. |
| **CR7** | **`cable_deltas=None` multicable** y `k_soil` local en un solo punto del parche PAC | [`cusp.py:225–252, 297–301`](../src/pinn_thermal/models/cusp.py#L225-L301) | **`KIM` (`kim_sand/pac/layered`)** | Error residual de `2.18 K` (`kim_sand`) y `6.64–6.71 K` (`kim_pac/layered`) con balance ya `< 0.36 %`. |
| **CR8** | **Esquinas singulares Dirichlet–Robin (`12 K` / `5 K`)** + gradiente ambiental sin descomponer + `-0.152 W/(m·K)` en `kim_layered/v5` | JSONs `kim_v5_summer`, `kim_layered`, `symmetric_*` | **`kim_v5_summer`**, **`symmetric_*`** | Flujo singular de esquina en FEM (`0.70–1.56 %`) y pico `(-3.98, -0.04)` en PINN; sesgo suelo vs paper. |

---

## 6. Comparativa de Robustez por Arquitectura y Estrategia Híbrida / Encadenada

1. **Situación actual sin modificaciones:**
   - En **Dirichlet puro (`kim_sand`, `kim_pac`, `kim_layered`)**, `CUSP_EXACT` es claramente superior (`2.18–6.71 K`, balance `0.02–0.77 %`) frente a `M1`/`FBPINN` (`7.6–10.3 K`) y `M0R`/`DCSNN` (`11.3–18.8 K`).
   - En **fronteras mixtas Robin/Neumann (`kim_2024_thermal_original`, `kim_v5_summer`, `symmetric_*`)**, `FBPINN` y `M0R` son las más estables (`0` divergencias, `5.84 K` en `kim_v5_summer` 4B), mientras `CUSP_EXACT` explota en Paso 0–100.
2. **¿Conviene cambiar de arquitectura sin corregir `CR1`–`CR4`?**
   **No.** Cualquier arquitectura que optimice `objective.py:1013` en `kim_2024` volverá al atractor del `96 %`, cualquiera que corra sobre `symmetric_*` con `T_scale = 1.0` quedará aplastada en `16–19 °C`, y cualquiera que herede `_apply_exact_natural_bcs` explotará en Paso 0.
3. **Estrategia ganadora tras corregir `P0.1`–`P0.5`:**
   - **Arquitectura base principal recomendada:** **`CUSP_EXACT_BC`** (versión segura de `CUSP_EXACT` sin Hermite-Shepard singular + con `cable_deltas` multicable y `width=64`), pues combina continuidad exacta `[T] == 0`, fronteras Dirichlet exactas, base log-radial Carslaw-Jaeger de las 9 capas y solo `~12,000` parámetros (`10×` más rápida que `FBPINN`).
   - **Aceleración e inicialización híbrida (`P2.1`):** pre-inicializar con **`RBFFDInitializer`** ([`rbf_init.py`](../src/pinn_thermal/models/rbf_init.py), solucionador polar+Delaunay autocontenido sin depender de FEM externo) vía `FunctionalTransfer` (`rbf_pretrain`) para arrancar ya a pocos Kelvin del equilibrio real, seguido de refinamiento `Adam + L-BFGS float64`.
   - **Alternativa modular en dos etapas (`P2.2`):** **`CUSP_EXACT_BC`** (captura saltos radiales de los cables y cúspides) $\rightarrow$ **`ChainedPINN`** ([`transfer.py`](../src/pinn_thermal/core/transfer.py)) con corrector residual `M0R` o `FBPINN` zoom en `float64` para absorber acoplamientos multicable, parches PAC y convección Robin.

---

## 7. Hoja de Ruta Unificada de Cambios Propuestos (`P0`–`P3`)

### 7.1 Cambios críticos e estructurales (`P0`–`P3`)

| Prioridad | Cambio específico | Archivo y ubicación exacta | Riesgo y validación requerida |
| :---: | :--- | :--- | :--- |
| **`P0.1`** | **Conservación energética global + por cable:** sumar $\left(\sum_r \Delta B_r / P_{\text{tot}}\right)^2$ (flujo neto frontera externa vs $P_{\text{tot}}$) + término por `CableGroup` a la suma regional atenuada ($\alpha_{\text{reg}} \le 0.1$). | [`src/pinn_thermal/core/objective.py#L1013`](../src/pinn_thermal/core/objective.py#L1013) | Bajo; cancela flujos internos sin autograd extra. Probar no regresión en `cable_disk`, `xlpe_single`, `annulus`, `mms_robin`. |
| **`P0.2`** | **Suprimir `_apply_exact_natural_bcs` cuando hay fuentes internas / `l_loc` grande (`CUSP_EXACT_BC`):** mantener exactitud en `[T] == 0` y Dirichlet (`_dirichlet_exact_cuspr`), delegando Robin/Neumann a `PhysicsObjective` (y acotar `l_loc = min(0.25*span, 0.25*k_s/max(h,1e-12), 1.0)` cuando sí aplique en problemas sin cables como `mms_robin`). *(Aplica también a `M1_EXACT`.)* | [`src/pinn_thermal/models/exact.py#L973-L1030`](../src/pinn_thermal/models/exact.py#L973-L1030), [`#L303-L370`](../src/pinn_thermal/models/exact.py#L303-L370) | Nulo en casos Dirichlet puros; validar en `mms_robin`, `coaxial_robin`, `two_layer_slab`, `symmetric_*`, `KIM`. |
| **`P0.3`** | **Descomposición térmica ambiental 1D:** sumar al modelo funcional la rampa conductiva-convectiva exacta $T_{\text{amb}}(y)$ cuando $T_{\text{top}} \neq T_{\text{bot}}$. | [`src/pinn_thermal/models/cusp.py#L453-L533`](../src/pinn_thermal/models/cusp.py#L453-L533), [`exact.py#L999-L1013`](../src/pinn_thermal/models/exact.py#L999-L1013) | Bajo; acelera `kim_2024`, `kim_v5_summer` y `symmetric_*`. |
| **`P0.4`** | **Corregir `"temperature_scale_K": 1.0` en `symmetric_full/half` + guarda mínima en `_temperature_scale()`:** eliminar `temperature_scale_K: 1.0` de ambos JSON (permitiendo el cálculo automático Neher-McGrath `~30–35 K`, **regenerando la caché FEM Etapa 0** por cambio de `physics_sha256`), y añadir piso físico mínimo en `_temperature_scale()` para que ningún caso futuro con fuente activa quede con `T_scale <= 2.0 K`. | [`cases/thesis_curated/symmetric_full/problem.json#L15`](../cases/thesis_curated/symmetric_full/problem.json#L15), [`symmetric_half/problem.json#L15`](../cases/thesis_curated/symmetric_half/problem.json#L15), [`src/pinn_thermal/core/problem.py#L612-L645`](../src/pinn_thermal/core/problem.py#L612-L645) | Bajo en código; **exige recalcular FEM `L1–L4` de Etapa 0 para `symmetric_*`** (2 casos rápidos, `~4–7 s`). |
| **`P0.5`** | **Corregir `_coons_boundary` para bordes Neumann/Robin:** construir la interpolación de Coons únicamente sobre bordes Dirichlet activos (manteniendo derivada normal nula en bordes Neumann vía método de imágenes especulares cuando un borde `x=x0` o `x=x1` es adiabático `q_n = 0` — p. ej. añadiendo la imagen `(2*x0 - cx, cy)` en `symmetric_half`!), evitando anular `f_sub = 0` sobre fronteras no Dirichlet. | [`src/pinn_thermal/models/cusp.py#L404-L427`](../src/pinn_thermal/models/cusp.py#L404-L427), [`#L470-L475`](../src/pinn_thermal/models/cusp.py#L470-L475) | Impacto directo positivo en `symmetric_half`, `kim_2024` y `two_layer_slab`; invariante en Dirichlet puros. |
| **`P1.1`** | **Muestreo estratificado multiescala:** cuando `area(soil) / sum(area(cables)) > 100`, reservar cuotas fijas (`40 %` log-radial cercano $r\in[r_{\text{out}},4r_{\text{out}}]$, `30 %` intermedio, `30 %` uniforme) en `sample_interior` y retener anclaje cercano tras `resample()`. | [`src/pinn_thermal/core/problem.py#L768-L806`](../src/pinn_thermal/core/problem.py#L768-L806), [`objective.py#L824-L833`](../src/pinn_thermal/core/objective.py#L824-L833) | Bajo; desbloquea `91×45.5 m` y mejora `8×4 m`. |
| **`P1.2`** | **Habilitar `cable_deltas` multicable + `k_soil` efectivo + `width >= 64`:** activar `cable_deltas` para `len(cable_specs) >= 1`, promediar armónicamente `k_soil` en múltiples radios (en vez de un solo punto dentro del PAC), y escalar `width >= 64` si `in_features > 32`. | [`src/pinn_thermal/models/cusp.py#L225-L252`](../src/pinn_thermal/models/cusp.py#L225-L252), [`#L297-L301`](../src/pinn_thermal/models/cusp.py#L297-L301) | Bajo; corrige déficit de `2.18–6.71 K` en `kim_sand/pac/layered`. |
| **`P1.3`** | **Ventana anidada de zoom (`trench zoom`) en `FBPINN`:** añadir una ventana local superpuesta sobre el bounding box expandido de los cables en dominios amplios. | [`src/pinn_thermal/models/fbpinn.py#L123-L165`](../src/pinn_thermal/models/fbpinn.py#L123-L165) | Bajo; da resolución local real a `FBPINN`. |
| **`P1.4`** | **Consolidación física opcional de capas redundantes (`55 → 43`):** fusionar `layer_1..3` con igual $k=0.2857$ (`Q=0`), eliminando `12` interfaces ficticias y `24` cúspides sin alterar la PDE ni la solución FEM. | [`cases/thesis_curated/kim_*/problem.json`](../cases/thesis_curated/kim_sand/problem.json) / [`problem.py`](../src/pinn_thermal/core/problem.py) | Requiere recalcular caché FEM de `KIM` si se modifica el JSON. |
| **`P2.1`** | **Pre-inicialización híbrida `RBFFDInitializer` (`rbf_pretrain`) + `L-BFGS float64`:** arrancar cerca del equilibrio físico sin malla FEM externa y pulir en doble precisión. | [`src/pinn_thermal/models/rbf_init.py`](../src/pinn_thermal/models/rbf_init.py), campaña Etapa 4 | Medio en tiempo de preentrenamiento; evita mínimos locales desde Paso 0. |
| **`P2.2`** | **Encadenamiento `CUSP_EXACT_BC` $\rightarrow$ `ChainedPINN` residual en `float64`:** base analítica/cúspides congelada + corrector suave para acoplamiento y PAC. | [`src/pinn_thermal/core/transfer.py`](../src/pinn_thermal/core/transfer.py) | Modular y compatible con los artefactos existentes. |
| **`P3.1`** | **Saneamiento `kim_layered` / `kim_v5_summer` (`1.365 → 1.517`) y laterales sin singularidad `12 K` / `5 K`:** alinear la fórmula `tanh` con Kim et al. (2025) y evaluar perfil térmico lateral `T(y)` o adiabático `q_n = 0` en lugar de esquinas discontinuas. | [`kim_layered`](../cases/thesis_curated/kim_layered/problem.json), [`kim_v5_summer`](../cases/thesis_curated/kim_v5_summer/problem.json), [`symmetric_*`](../cases/thesis_curated/symmetric_half/problem.json) | Cambia `physics_sha256` $\Rightarrow$ obliga a re-ejecutar Etapa 0 FEM para los casos editados. |

### 7.2 Matriz de cobertura cruzada (qué requiere cada grupo de casos)

| Mejora | `kim_2024_thermal_original` | `kim_v5_summer` | `kim_sand / pac / layered` | `symmetric_full` | `symmetric_half` | `xlpe_* / cable_disk / mms_*` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P0.1` Energía global + por cable** | **Crítica** (rompe atractor `96 %`) | **Alta** | Útil | **Crítica** (rompe fuga `100 %`) | **Crítica** (rompe fuga `57 %`) | Beneficio en `xlpe_backfill/dry_*` |
| **`P0.2` `CUSP_EXACT_BC` (sin Hermite singular)** | **Crítica** (elimina `4/4` div.) | **Crítica** (elimina div. 4B) | — | **Crítica** (elimina `3/3` div. E3) | **Crítica** (elimina `6/6` div. E3/4A) | Elimina riesgo en `coaxial_robin` |
| **`P0.3` Base ambiental 1D** | **Alta** (`12 K` span) | **Alta** (`12 K` span) | — | **Media** (`5 K` span) | **Media** (`5 K` span) | Útil en `tabla_heterogenea` |
| **`P0.4` `T_scale` automático (`!= 1.0`)** | — | — | — | **Crítica** (corrige `300,000×` `rob`) | **Crítica** (corrige `300,000×` `rob`) | Sin cambio (`T_scale >= 29.6`) |
| **`P0.5` `_coons_boundary` + imagen en Neumann** | **Media-Alta** (laterales N `q_n=0`) | **Media** (top Robin) | — | **Media** (top Robin) | **Crítica** (quita imagen neg. `x=0`) | Sin cambio en Dirichlet puros |
| **`P1.1`–`P1.3` Muestreo, `cable_deltas`, `width=64`, zoom** | **Crítica** (`0/512` zanja) | **Alta** | **Crítica** (baja `2.2–6.7 K`) | **Media** | **Media** | Mejora `xlpe_*` (`0.2–2.9 K`) |
| **`P2.1`–`P2.2` `RBFFDInitializer` + `ChainedPINN f64`** | **Alta** (`STRICT < 0.05 K`) | **Alta** (`STRICT`) | **Alta** (`STRICT`) | **Alta** (`STRICT`) | **Alta** (`STRICT`) | Acelera convergencia a `STRICT` |

---

## 8. Protocolo Experimental A/B Unificado (Antes de Relanzar la Campaña)

Validar de forma incremental sobre los **5 casos pivote críticos** (`kim_2024_thermal_original`, `kim_v5_summer`, `kim_sand`, `symmetric_full`, `symmetric_half`) con presupuesto acotado (`2000 Adam + 150 L-BFGS`):

| Exp. | Cambios activos | Casos evaluados | Criterio explícito de éxito para pasar al siguiente paso |
| :---: | :--- | :--- | :--- |
| **Exp. 0** | Línea base actual | Los 5 casos pivote | Confirmado: `CUSP_EXACT` diverge (`10^4–10^{16}`); otros modelos `18–25 K` y `Bal 57–172 %`. |
| **Exp. 1** | **`P0.1`** + **`P0.4`** | `kim_2024`, `symmetric_full`, `symmetric_half` (`FBPINN`/`M0R`) | Desaparece el atractor de fuga por capas (`Bal < 5 %`) y `symmetric_*` deja de estar aplastado en `17–19 °C` (`ΔTmax < 3 K`). |
| **Exp. 2** | **`P0.2`** + **`P0.5`** | Los 5 casos pivote (`CUSP_EXACT_BC`) | **`0 / 5` divergencias**, pérdida en Paso 0 `< 1e4` en todos los casos, y desaparición del pico `4.41e8` cerca de `x=0` en `symmetric_half`. |
| **Exp. 3** | **`+ P0.3 + P1.1`** | `kim_2024`, `kim_v5_summer` (`CUSP_EXACT_BC`) | Cobertura densa de la zanja (`> 30 %` puntos en entorno cercano), `Bal < 1.0 %` y `ΔTmax < 1.5 K`. |
| **Exp. 4** | **`+ P1.2 (+ P1.3 en FBPINN)`** | Los 5 casos pivote | `kim_sand`, `symmetric_full` y `symmetric_half` alcanzan `ΔTmax < 0.25 K`, `NRMSE < 0.5 %`, `Bal < 0.5 %`. |
| **Exp. 5** | **`+ P2.1 / P2.2` (`RBFFDInitializer` + `ChainedPINN f64`)** | Los 5 casos pivote + `kim_pac`, `kim_layered` | Meta oficial **`STRICT`**: **$\lvert\Delta T_{\max}\rvert < 0.05\text{ K}$**, **`NRMSE < 0.25 %`** y **`Balance < 0.5 %`** sin divergencias. |
| **Exp. 6** | **Regresión completa de suite y controles** | `pytest` + `mms_sine`, `mms_robin`, `annulus`, `cable_disk`, `xlpe_discrete_layers`, `aras_flat`, `coaxial_robin` | `100 %` tests verdes y cero degradación frente a [`CAMPAIGN_REPORT.md`](../notebooks_campaign/campaign_workspace/CAMPAIGN_REPORT.md). |

---

## 9. Conclusiones: Por Qué los Cables Enterrados Son Difíciles para las PINN y Cómo Lidiar con Ellos

### 9.1 Síntesis de cambios concretos propuestos
Ninguna de las fallas críticas de la campaña obedece a falta de iteraciones (`20,000` pasos no rescatan `kim_2024` ni `symmetric_*`), sino a **5 fallas acopladas de formulación y acondicionamiento (`P0.1`–`P0.5`)** y **4 cuellos de botella de representación y muestreo multiescala (`P1.1`–`P1.4`)**, cuya corrección prepara el terreno para un flujo híbrido/encadenado de doble precisión (`P2.1`–`P2.2`) y un saneamiento menor de metadatos/contornos en 4 JSON (`P3.1`).

### 9.2 Dificultades intrínsecas de los problemas térmicos de cables subterráneos
A diferencia de los benchmarks académicos suaves en el cuadrado unitario $[0,1]^2$, los sistemas reales de cables subterráneos combinan simultáneamente seis patologías físicas:
1. **Separación extrema de escalas espaciales ($\sim 10^4\text{–}10^5 : 1$):** el dominio geotérmico abarca decenas de metros (`8–91 m`), mientras que pantallas semiconductoras, cintas higroscópicas y vainas metálicas miden **`1.0–2.5 mm`**; en un dominio amplio como `91 × 45.5 m`, toda la región activa donde nace el calor representa `< 0.1 %` del área total.
2. **Saltos severos de conductividad térmica ($\sim 10^3 : 1$) y quiebres de pendiente:** conviven conductores de cobre ($k = 400$), vainas de aluminio ($k = 237$), polímeros aislantes XLPE/PE ($k \approx 0.286$), cintas ($k = 0.167$) y suelos/rellenos heterogéneos ($k \approx 0.5\text{–}2.15$). El campo $T$ es continuo ($[T]=0$), pero $\nabla T$ presenta discontinuidades angulares pronunciadas en decenas de interfaces circulares concéntricas.
3. **Regiones metálicas casi isotermas acopladas con aislantes de alto gradiente:** en `layer_5` (Al, $k=237$) la caída radial teórica es apenas `0.0006 K`, pero su escala de divergencia es **`6.2 × 10^5` veces mayor** que la del suelo circundante, produciendo matrices hessianas profundamente mal condicionadas.
4. **Singularidad logarítmica $1/r$ en el entorno inmediato:** la física es fundamentalmente log-radial ($T \sim \frac{P}{2\pi k}\ln(R/r)$) cerca de cada conductor y difusiva cartesiana en el terreno lejano.
5. **Acoplamiento mutuo en bancos multicable y heterogeneidades de zanja:** 3 o 6 cables separados por `18–33 cm` interactúan dentro de bloques de relleno (`PAC`, `FTB`, zonas secas) embebidos en suelos estratificados (`tanh` o interfaces exactas).
6. **Fronteras mixtas con esquinas incompatibles:** la unión de superficie convectiva Robin ($T_\infty$ del aire de verano) con fronteras laterales o inferiores Dirichlet a distinta temperatura genera gradientes singulares en vértices que distorsionan la evaluación global de flujo.

### 9.3 Por qué las arquitecturas PINN estándar sufren ante estos escenarios
1. **Sesgo espectral (*spectral bias*) y suavidad excesiva:** las redes MLP con activación `tanh` aprenden primero frecuencias bajas globales en el dominio exterior y fallan al capturar singularidades logarítmicas $O(\ln r)$ o quiebres de derivada normal $[\partial_n T] \neq 0$ en `1 mm` de espesor sin enriquecimiento analítico o descomposición.
2. **Desbalance extremo entre residuos y escalas (`T_scale`, `divergence`, `flux`):** cuando `T_scale` está mal calibrado (`1.0 K` en `symmetric_*`) o una subcapa de `1 mm` tiene escala `60,234 W/m³` frente a `0.0374 W/m³` en el suelo, el término `rob` o las capas finas dominan en factores $10^5\text{–}10^6$, ahogando el gradiente del resto del dominio.
3. **Atajos de minimización (*shortcut learning*) en pérdidas locales $L^2$:** minimizar la suma de cuadrados de $N = 55$ balances regionales sin imponer el balance macro agregado permite al optimizador "esconder" el flujo térmico en $N-1$ capas internas a costo $1/N$, alcanzando una pérdida pequeña (`eng = 0.017`) con un error térmico físico catastrófico (`96 %` de fuga, `ΔTmax = 24 K`).
4. **Ceguera de muestreo por área:** el muestreo uniforme o semi-uniforme coloca `0 %` de los puntos en las vecindades milimétricas del ducto cuando el dominio mide decenas de metros, dejando sin supervisar exactamente la región donde ocurre el `> 80 %` de la caída térmica.
5. **Fragilidad algebraica de las funciones distancia (*exact BCs*) en fronteras mixtas:** multiplicar correcciones locales de Hermite o anulaciones de Coons por funciones de corte cercanas a los cables genera capas límite artificiales de $\nabla^2 T \sim 10^8\text{–}10^{10}$ (divergencia inmediata en Paso 0) o imágenes con signo invertido sobre ejes adiabáticos de simetría.
6. **Pobre convergencia de primer orden en redes multi-subdominio:** modelos como `M1` o `FBPINN` sobre 55 regiones acumulan `125k–132k` parámetros acoplados débilmente por términos de penalización en interfaces, haciendo cada paso L-BFGS muy costoso y lento.

### 9.4 Principios metodológicos recomendados para lidiar con cables enterrados en PINN
Los resultados experimentales de esta investigación demuestran que, frente a FEM $P_2$ (donde la malla no estructurada adaptativa y el solver directo MUMPS resuelven la multiescala de forma natural), las PINN requieren combinar **cinco principios de diseño físico-numérico**:

1. **Adimensionalización física rigurosa y libre de escalas degeneradas:** validar siempre `T_scale` mediante estimación analítica tipo Neher-McGrath / Carslaw-Jaeger (nunca `1.0 K` cuando $\Delta T \approx 20\text{–}50\text{ K}$) y separar el campo ambiental base ($T_{\text{amb}}(y)$) de la perturbación térmica de los cables.
2. **Conservación energética jerárquica (global + por cable + regional):** toda pérdida física en dominios particionados debe incluir explícitamente el **balance global agregado del sistema** (flujo en frontera externa = potencia total) y el **balance por grupo conductor** para hacer matemáticamente imposible la fuga distribuida entre capas.
3. **Modelo funcional híbrido con física analítica selectiva (`CUSP_EXACT_BC`):** inyectar explícitamente el perfil log-radial multicapa de Carslaw-Jaeger y las cúspides `|phi|` para garantizar `[T] = 0` exacto, manteniendo grados de libertad (`cable_deltas`) por cada cable, usando Coons **solo en bordes Dirichlet** (con imágenes especulares en planos de simetría Neumann), y evitando extensiones de Hermite-Shepard que interfieran con fuentes internas.
4. **Muestreo estratificado multiescala garantizado:** anclar siempre una fracción fija de puntos de colocación en coordenadas log-radiales alrededor de cada cable y en la zanja de backfill, independientemente de que el dominio exterior crezca a `50–100 m`.
5. **Inicialización variacional híbrida + refinamiento `float64` (`RBFFDInitializer` $\rightarrow$ `ChainedPINN` / `L-BFGS`):** utilizar un aproximador discreto rápido sin malla externa (`RBF-FD` polar+Delaunay) para colocar la red neuronal en la cuenca de atracción física correcta desde el inicio, reservando `Adam + L-BFGS` en doble precisión (`float64`) para el ajuste de alta exactitud `STRICT` (`|ΔTmax| < 0.05 K`, `NRMSE < 0.25 %`, `Balance < 0.5 %`).

### 9.5 Mejoras FEM-inspiradas implementadas (#4–#6) y opciones futuras estructurales (#1–#3)
De los seis aprendizajes estructurales derivados del análisis comparativo frente a FEM $P_2$, los **tres compatibles con la formulación fuerte *physics-only* y sin incrementar el catálogo congelado de 18 arquitecturas (`#4`–`#6`) fueron implementados** e integrados en el entrenador y en los cuadernos `01_`–`04_`:

- **(#4 — Implementada) Mapeos conformes `trench_conformal` y fronteras artificiales DtN ([`problem.py`](../src/pinn_thermal/core/problem.py), [`base_model.py`](../src/pinn_thermal/core/base_model.py), [`objective.py`](../src/pinn_thermal/core/objective.py)):** la política `input_normalization="trench_conformal"` expande la zanja $>2.1\times$ de forma suave ($C^\infty$, $\operatorname{asinh}$ calibrado) únicamente en dominios extensos multiescala (`area_ratio > 60000`, equivalente exactamente a lineal en MMS/compactos); `dtn_farfield_admittance` y `dtn_farfield_sides` añaden admitancia Robin local Kelvin/Kennelly en bordes artificiales.
- **(#5 — Implementada) Cuadratura ponderada por área (Radon-Nikodym / Jacobiano) y atenuación de esquina $d_{\text{esquina}}^\beta$ ([`objective.py`](../src/pinn_thermal/core/objective.py)):** `area_quadrature=True` corrige el sesgo volumétrico del muestreo mixto en coronas (`ro/ri > 4`) y zanjas grandes (`area_ratio > 60000`), y `corner_attenuation_beta > 0` atenúa suavemente $\prod_c \tanh(d_c/\ell_c)^\beta$ los vértices Dirichlet–Robin incompatibles.
- **(#6 — Implementada) Precondicionamiento dual `ENGD` y Multigrid de 2 niveles vía `ChainedPINN` ([`trainer.py`](../src/pinn_thermal/core/trainer.py), [`transfer.py`](../src/pinn_thermal/core/transfer.py)):** `_EnergyNaturalGradientPreconditioner` (`first_order_optimizer="ENGD"`) resuelve en `float64` la identidad dual de Woodbury sobre el Gramiano energético $\sqrt{k}\nabla T$; `multigrid_2level=True` encadena una red gruesa global con una corrección fina residual en la zanja preservando BCs exactas mediante combinación afín cuando ambas etapas son `exact_boundary`.

Permanecen como **líneas futuras de investigación post-campaña** únicamente las tres líneas que cambian el paradigma fuerte o la topología de subdominios del catálogo:

1. **Formulación variacional / débil $H^1$ (`Energy-PINN` / `Deep Ritz` / `VPINN`)** *(paradigma alternativo; cambiaría el objetivo respecto al residuo fuerte)*: minimizar el funcional de energía térmica $J(T) = \frac{1}{2}\int_\Omega k|\nabla T|^2\,dx - \int_\Omega Q T\,dx + \frac{1}{2}\int_{\Gamma_R} h(T - T_\infty)^2\,ds$ sobre modelos funcionales $C^0$ (`CUSPR`/`CUSP_EXACT`) con cuadratura polar estratificada eliminaría derivadas de segundo orden ($\nabla^2 T \sim 1/r^2$), absorbería de forma natural el salto $[k\,\partial_n T]=0$, las fronteras Robin/Neumann y las esquinas singulares $H^1 \setminus H^2$, y evitaría pesos arbitrarios entre términos.
2. **Condensación de capas delgadas por resistencia térmica radial (*Thin-Layer / Lumped Resistance*)** *(formulación alternativa de dominio)*: sustituir analíticamente el interior multicapa concéntrico (cables de hasta 9 capas) mediante resistencia equivalente o salto $[T] = R_{\text{th}} q_n$, entrenando la red únicamente sobre el suelo y la envolvente exterior del ducto (`55 -> 7` regiones en `kim_*`), eliminando interfaces metálicas rígidas y acelerando `~5–10×` por paso.
3. **Refinamiento adaptativo *a posteriori* (AMR) con capacidad local** *(extensión de `FBPINN`)*: generar dinámicamente subventanas nuevas o *Fourier features* localizadas donde un estimador residual tipo Dörfler detecte error alto (zanja, *bedding* PAC, esquinas), agregando grados de libertad locales más allá de redistribuir pesos (`RBA`) o puntos (`focused`).

> **Sobre la diferenciación de modelos actual:** dentro del catálogo vigente, `M0`, `M1`, `M2` base, `CUSP`, `DCSNN` y `FBPINN` base mantienen la formulación fiel a sus autores fundacionales; `M0R`, `M2` con base $1/r$ en coronas, `FBPINN` (`annulus_n_rad` / `trench_zoom`) y los envoltorios `*_EXACT_BC` representan variantes afinadas al dominio; mientras que **`CUSPR` / `CUSP_EXACT`** y **`M1_EXACT`** constituyen **propuestas de arquitecturas físico-híbridas mejoradas** desarrolladas en esta tesis para cables subterráneos multicapa.

### 9.6 Adenda de Estabilidad en Etapa 1 (`aras_flat` y `xlpe_single`, `2026-12`)
Durante el cribado inicial en Etapa 1 (`01_smoke_test_arquitecturas.ipynb`) se detectaron y resolvieron tres falsas divergencias tempranas en el paso 100 de Adam (`max_loss = 1e5`):
1. **`aras_flat:CUSPR` y `aras_flat:CUSP_EXACT` (`3.76e10 -> 1.12e4`):** el desacople multicable dividía por `p_sum` y `p_other` con `.clamp_min(1e-12)`, generando una singularidad `0/0` y picos de Laplaciano `~1e13` en $r = r_{\text{blend}}$. Se reemplazaron por los denominadores exactos de partición `denom_all = psi + sum(p_d) >= 1` y `denom_other = g_other + p_other >= 1` en [`cusp.py`](../src/pinn_thermal/models/cusp.py).
2. **`xlpe_single:FBPINN` (`4.46e8 -> 3.91e3`):** `trench_zoom=True` dividía la partición gruesa por una franja de transición de `2.25 cm` alrededor del cable delgado (`r = 15 mm`). Se convirtió en corrección aditiva de nivel fino (Dolean et al., 2024; última capa escalada `×1e-3`) en [`fbpinn.py`](../src/pinn_thermal/models/fbpinn.py).
3. **Guarda de calentamiento (`DivergenceGuard`):** `check_step` en [`trainer.py`](../src/pinn_thermal/core/trainer.py) reinicia la racha de `max_loss` cuando la pérdida cae `>= 50 %` entre chequeos dentro de `warmup_steps` en Adam, evitando abortar corridas que convergen rápidamente.
