# Criterio Unificado de Ranking Multicriterio (`Score_total`)

El proyecto `PINN_V4` evalúa arquitecturas y perfiles de sensibilidad con un motor determinista y homogéneo implementado en [`src/pinn_thermal/core/ranking.py`](../src/pinn_thermal/core/ranking.py) (`RankingConfig`, `score_run_record`, `aggregate_stage_ranking`), compartido de forma idéntica en los cuadernos de campaña `01` a `05`.

---

## 1. Regla fundamental de lectura

`Score_total` es una **función de costo / penalización adimensional** (`ranking_rows.sort(key=lambda r: (r["Score_total"], r["_sort_dtmax"], r["_sort_time"]))`):

- **Un menor `Score_total` representa un mejor modelo** (menor error térmico, mejor ajuste global de campo, menor desbalance energético, menor tiempo relativo y ausencia de fallos o divergencias).
- Un modelo ideal sin error ($\lvert\Delta T_{\max}\rvert = 0$, $\text{NRMSE} = 0$, $\text{Bal} = 0$) y tiempo despreciable tendría $S_{\text{run}} \to 0$.
- A medida que crecen los errores, el costo temporal o las fallas de convergencia, el puntaje aumenta.

---

## 2. Formulación por corrida ($S_{\text{run}}(r)$)

Para cada corrida $r$ evaluada sobre un caso $c$, se toma como referencia temporal $t_{\text{ref},c}$ la mediana del tiempo `elapsed_s` de las corridas completadas de ese caso (o `1.0` s si aún no hay corridas válidas).

### 2.1 Corrida completada con métricas finitas

Cuando el estado es `"completed"` y $\lvert\Delta T_{\max}\rvert$, $\text{NRMSE}$, $\text{Bal}$ (y `best_loss`, si está registrada) son números finitos, el puntaje por corrida suma cuatro componentes:

$$S_{\text{run}}(r) = C_{\text{base}} + C_{\text{exc}} + C_{\text{time}} + C_{\text{nonconv}}$$

1. **Precisión base normalizada contra `STRICT_CRITERIA`** (`0.05 K`, `0.25 %`, `0.5 %`):
   $$C_{\text{base}} = 2.5\,\ln\!\left(1 + \frac{\lvert\Delta T_{\max}\rvert}{0.05}\right) + 2.5\,\ln\!\left(1 + \frac{\text{NRMSE}}{0.25}\right) + 1.0\,\ln\!\left(1 + \frac{\text{Bal}}{0.5}\right)$$
   La transformación $\ln(1 + x)$ evita que errores puntuales moderados dominen linealmente y valora mejoras en varios órdenes de magnitud alrededor de la compuerta `STRICT`.

2. **Sobrecosto progresivo por error severo** (más allá de `1.0 K` y `2.0 %`, exponente sublineal $0.85$):
   $$C_{\text{exc}} = 3.0\left(\frac{\max(0, \lvert\Delta T_{\max}\rvert - 1.0)}{2.0}\right)^{0.85} + 3.0\left(\frac{\max(0, \text{NRMSE} - 2.0)}{2.0}\right)^{0.85}$$

3. **Costo computacional relativo normalizado por caso**:
   $$C_{\text{time}} = 3.0\,\ln\!\left(1 + \frac{t_r}{t_{\text{ref},c}}\right)$$

4. **Penalización suave de no convergencia y colapso físico**:
   $$C_{\text{nonconv}} = 3.0\,\ln(1 + \max(0, \ell - 1.0)) + 4.0\,\ln\!\left(1 + \frac{\max(0, \text{Bal} - 25.0)}{25.0}\right) + 15.0\,\mathbb{I}_{\text{colapso}}$$
   donde $\ell$ es `best_loss` (0 si no se registró) y $\mathbb{I}_{\text{colapso}} = 1$ cuando concurren $\lvert\Delta T_{\max}\rvert \ge 15\text{ K}$ y $\text{Bal} \ge 40\,\%$. Además se activa la bandera informativa `soft_nonconv` si hay colapso, $\ell > 5.0$ o $\text{Bal} \ge 40\,\%$.

### 2.2 Corrida no convergente, fallida o faltante (`hard_nonconv`)

Si el registro falta (`rec is None`), su estado no es `"completed"` (`diverged`, `failed`, `adam_completed` pendiente de L-BFGS) o presenta métricas no finitas, recibe un recargo duro fijo más tiempo para **impedir sesgo de supervivencia**:

$$S_{\text{run}}(r) = 120.0 + C_{\text{time}}$$

---

## 3. Agregación por semillas, casos y robustez entre casos físicos

1. **Promedio entre semillas por caso (`_aggregate_case_scores`)**: para cada par `(arquitectura/perfil a, caso c)`, se promedian los puntajes $S_{\text{run}}(r)$ de todas sus semillas, obteniendo $S_{a,c}$ (`Score_caso`).
2. **Promedio ponderado normalizado por tipo de caso + peor caso físico (`aggregate_stage_ranking`)**:

$$S_{\text{total}}(a) = \underbrace{\frac{\sum_{c} w_c\,S_{a,c}}{\sum_{c} w_c}}_{S_{\text{pond}}(a)} + 0.35\,\max_{c \in \mathcal{C}_{\text{fis}}} S_{a,c}, \qquad w_c = \begin{cases} 3.0 & c \text{ físico}, \\ 1.0 & c \text{ analítico/MMS}. \end{cases}$$

De acuerdo con `is_physical_case()` en `src/pinn_thermal/core/ranking.py`, tienen peso $w_c = 3.0$ los casos físicos (`cable_disk`, `aras_*`, `kim_*`, `xlpe_*`, `coaxial_*`, `symmetric_*`, `tabla_heterogenea_demo`) y peso $w_c = 1.0$ los casos analíticos/MMS (`mms_*`, `annulus`, `two_layer_slab`).

---

## 4. ¿Por qué dar peso `3×` a los casos físicos NO infla ni empeora injustamente el ranking?

Existe una duda frecuente al leer «peso `3×` en casos físicos»: si el puntaje mide costo/error (menor es mejor), ¿multiplicar los casos físicos por `3` no haría que un modelo parezca peor por tener más peso en lo físico?

**No**, porque en `aggregate_stage_ranking` la ponderación es un **promedio ponderado normalizado**:

$$S_{\text{pond}}(a) = \frac{\sum_{c} w_c\,S_{a,c}}{\sum_{c} w_c}$$

- Cada caso físico multiplica por $w_c = 3.0$ en el **numerador**, pero también aporta $3.0$ en el **denominador** $\sum_c w_c$ (que es **idéntico para todas las arquitecturas** evaluadas en la etapa).
- Por lo tanto, el factor `3` **no infla la escala global del puntaje**; únicamente define la **importancia relativa** de cada familia en el promedio (un caso físico influye 3 veces más que un caso MMS).

### Ejemplo numérico comparativo (2 casos físicos + 2 casos MMS)

En este escenario (el mismo de las sensibilidades de la Etapa 3), $\sum_c w_c = 3 + 3 + 1 + 1 = 8$ (**75 % físicos / 25 % MMS**). Supongamos dos modelos:

- **Modelo A** (preciso en físicos $S_{\text{fis}} = 2$, menos fino en MMS $S_{\text{MMS}} = 10$):
  $$S_{\text{pond}}(A) = \frac{3(2) + 3(2) + 1(10) + 1(10)}{8} = \frac{32}{8} = 4.0$$
- **Modelo B** (malo en físicos $S_{\text{fis}} = 10$, excelente en MMS $S_{\text{MMS}} = 2$):
  $$S_{\text{pond}}(B) = \frac{3(10) + 3(10) + 1(2) + 1(2)}{8} = \frac{64}{8} = 8.0$$

Si todos los casos pesaran lo mismo (`1:1`), ambos modelos empatarían en $\frac{2+2+10+10}{4} = 6.0$. Con la ponderación normalizada `3:1`, el puntaje sigue en la misma escala, pero el **Modelo A** ($4.0$) derrota claramente al **Modelo B** ($8.0$). El `Score_total` solo aumenta cuando un modelo **desempeña mal precisamente en los casos físicos reales**, que es el propósito ingenieril del ranking.

Adicionalmente, el término $+0.35\,\max_{c \in \mathcal{C}_{\text{fis}}} S_{a,c}$ evita que un modelo con buen promedio oculte una falla grave en un caso físico complejo particular.

---

## 5. Reparto efectivo de pesos por etapa de la campaña

| Etapa / Cuaderno | Casos físicos ($w_c = 3.0$) | Casos analíticos / MMS ($w_c = 1.0$) | Suma $\sum w_c$ | Participación física vs. MMS |
| :--- | :---: | :---: | :---: | :---: |
| **Etapa 1 (`01_smoke`)** | 3 (`cable_disk`, `xlpe_single`, `aras_flat`) | 1 (`mms_sine`) | `10.0` | **90.0 %** / **10.0 %** |
| **Etapa 2 (`02_screening`)** | 3 (`cable_disk`, `xlpe_discrete_layers`, `aras_flat`) | 1 (`mms_sine`) | `10.0` | **90.0 %** / **10.0 %** |
| **Etapa 3 sensibilidades (`03_`)** | 2 (`cable_disk`, `aras_single`) | 2 (`mms_constant`, `mms_layered_y`) | `8.0` | **75.0 %** / **25.0 %** |
| **Etapas 3 y 4A catálogo (`03_`, `04_`)** | 19 casos curados y físicos | 10 casos MMS / analíticos | `67.0` | **85.1 %** / **14.9 %** |
| **Etapa 4B corridas largas (`04_`)** | 7 casos físicos representativos | 1 (`mms_sine`) | `22.0` | **95.5 %** / **4.5 %** |

---

## 5.1 Ranking Acumulado Integrado (`Etapas 01 + 02 + 03 + 4A`) para Selección de Finalistas `4B`

Para elegir los `3` finalistas que avanzan a las corridas largas de la **Etapa 4B** sin depender únicamente de una etapa aislada ni de promedios lineales heredados, `aggregate_integrated_funnel_ranking()` en `src/pinn_thermal/core/ranking.py` combina las etapas cerradas (`Etapa 1`, `Etapa 2`, `Etapa 3` y `Etapa 4A`) ponderando cada etapa $e$ por su **peso efectivo caso × semilla**:

$$W_e = N_{\text{semillas},e} \sum_{c \in \mathcal{C}_{e,\text{cerr}}} w_c, \qquad S_{\text{acum}}(a) = \frac{\sum_{e \in \mathcal{E}_{\text{activas}}} W_e \, S_{\text{total},e}(a)}{\sum_{e \in \mathcal{E}_{\text{activas}}} W_e}$$

En campaña completa (`full_campaign`), esto asigna $W_{\text{E1}} = 10$, $W_{\text{E2}} = 10$, $W_{\text{E3}} = 3 \times 67 = 201$ y $W_{\text{E4A}} = 3 \times 67 = 201$, de modo que la generalización multicaso multi-semilla (`03` y `4A`) concentra el peso dominante mientras conserva la trazabilidad histórica desde `01` y `02`.

---

## 6. Parámetros exactos de `RankingConfig`

| Campo en `RankingConfig` | Valor por defecto | Rol en el cálculo |
| :--- | :---: | :--- |
| `weight_phys_case` | `3.0` | Peso $w_c$ en numerador y denominador para casos físicos |
| `weight_mms_case` | `1.0` | Peso $w_c$ en numerador y denominador para casos analíticos/MMS |
| `worst_phys_weight` | `0.35` | Factor sobre el peor `Score_caso` entre los casos físicos |
| `w_dtmax` | `2.5` | Peso de $\ln(1 + \lvert\Delta T_{\max}\rvert / 0.05)$ |
| `w_nrmse` | `2.5` | Peso de $\ln(1 + \text{NRMSE} / 0.25)$ |
| `w_balance` | `1.0` | Peso de $\ln(1 + \text{Bal} / 0.5)$ |
| `dtmax_excess_start_K`, `dtmax_excess_scale_K`, `w_dtmax_excess` | `1.0`, `2.0`, `3.0` | Sobrecosto progresivo (`** 0.85`) para $\lvert\Delta T_{\max}\rvert > 1.0\text{ K}$ |
| `nrmse_excess_start_pct`, `nrmse_excess_scale_pct`, `w_nrmse_excess` | `2.0`, `2.0`, `3.0` | Sobrecosto progresivo (`** 0.85`) para $\text{NRMSE} > 2.0\,\%$ |
| `w_time` | `3.0` | Peso de $\ln(1 + t_r / t_{\text{ref},c})$ frente a la mediana del caso |
| `hard_nonconv_penalty` | `120.0` | Penalización dura ante corrida `diverged`, `failed`, faltante o no finita |
| `loss_nonconv_start`, `w_nonconv_loss` | `1.0`, `3.0` | Penalización continua cuando `best_loss > 1.0` |
| `balance_nonconv_start_pct`, `w_nonconv_balance` | `25.0`, `4.0` | Penalización continua cuando $\text{Bal} > 25.0\,\%$ |
| `dtmax_collapse_K`, `balance_collapse_pct`, `collapse_penalty` | `15.0`, `40.0`, `15.0` | Recargo por colapso térmico-energético simultáneo |
| `alert_loss_threshold` | `5.0` | Umbral que activa la bandera informativa `soft_nonconv` |
