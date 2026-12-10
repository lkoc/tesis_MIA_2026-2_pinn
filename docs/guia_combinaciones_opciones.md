# Guía de Combinaciones de Opciones y Alertas de Configuración (`PINN_V4`)

## 1. Propósito y Alcance

Esta guía consolida qué combinaciones de parámetros en `TrainConfig`, `PhysicsObjective`, `ThermalProblem2D`, `ParallelRunner`, `evaluate_model`, `PhysicsAuditor` y `GridSampler` producen soluciones físicamente consistentes y qué combinaciones deben evitarse porque degradan el entrenamiento, introducen incompatibilidades duras (`ValueError`) o distorsionan la evaluación y visualización de resultados.

Se distingue explícitamente entre:
- **Impacto en la solución / entrenamiento**: convergencia de la EDP, balance de flujo térmico, estabilidad de L-BFGS / `ENGD` y fidelidad en esquinas o dominios multiescala.
- **Impacto en la evaluación / visualización**: validez de la comparación frente a FEniCSx (`NRMSE`, `|\Delta Tmax|`, `balance_pct`), lectura real de `Tmax` en conductores pequeños y vigencia de cachés.

---

## 2. Matriz de Combinaciones Recomendadas por Escenario

| Escenario | Arquitecturas recomendadas | Combinación de opciones validada (`TrainConfig` / cuadernos) | Notas clave de uso y evidencia |
| :--- | :--- | :--- | :--- |
| **MMS y casos analíticos (1 región)** (`mms_*`, `two_layer_slab`) | Cualquiera de las 18 arquitecturas (`M0R`, `M1`, `CUSPR`, `CUSP_EXACT`, `FBPINN`, `DCSNN`, ...) | `sampling="mixed"`, `focused=False` (o `focused=True` con `focus_surfaces=False`), `input_normalization="region_coordinates"`, `area_quadrature=False`, `corner_attenuation_beta=1.0`, `Adam + CosineAnnealingLR -> L-BFGS (strong_wolfe)` | `corner_attenuation_beta=1.0` es un *no-op* seguro si no existen vértices Dirichlet–Robin incompatibles; los casos MMS sirven de compuerta de sanidad antes de promover modelos. |
| **Cables subterráneos estándar y suelos estratificados** (`xlpe_discrete_layers`, `xlpe_backfill`, `cable_disk`, `aras_*`, `coaxial_*`) | `M1_EXACT`, `CUSP_EXACT`, `CUSPR`, `M0R`, `M1`, `FBPINN`, `DCSNN` | `sampling="mixed"`, `focused=True`, **`focus_surfaces=False`**, `resample_every=50..100`, `weights={"pde": 1.0, "energy": 100.0, "interface_flux": 100.0}`, `exact_energy=True`, `input_normalization="region_coordinates"`, `area_quadrature=False`, `corner_attenuation_beta=1.0`, `fbpinn_trench_zoom=True` (para `FBPINN`).<br>Para **`M1_EXACT` en `xlpe_discrete_layers`** (con soporte multi-estrato continuo): `width=32`, `adam_steps=4000`, `lbfgs_steps=200`, `dtype="float64"`, `engd_preconditioner=True`, **`initializer=None`** | **Crítico:** mantener **`focus_surfaces=False`** siempre que `weights["energy"] > 0` o `exact_energy=True` para conservar cuadratura uniforme exacta sobre fronteras e interfaces. `ExactInterfaceCablePINN` (`M1_EXACT`) ya soporta suelos multi-estrato rectangulares manteniendo $[T]=0$ analítico en interfaces de cable y suelo; usar `initializer=None` en el entrenamiento principal evita el sesgo observado con `rbf_readout`. |
| **Casos con esquinas Dirichlet–Robin incompatibles** (`symmetric_full`, `symmetric_half`, `kim_v5_summer`) | `CUSP_EXACT`, `M0R`, `M1_EXACT`, `FBPINN` | Igual al perfil estándar, asegurando **`corner_attenuation_beta=1.0`** y opcionalmente **`first_order_optimizer="ENGD"`** con **`engd_probe_points=16`**, **`engd_update_every=25`** | En `symmetric_half` (`CUSP_EXACT`, `300 Adam + 25 L-BFGS`), `corner_attenuation_beta=1.0` mejoró el `NRMSE` `3.2×` (`9.181% -> 2.862%`) y `|\Delta Tmax|` `2.3×` (`7.986 K -> 3.452 K`); al añadir `ENGD (16, 25)` alcanzó `2.226%` (`4.1×`) y `0.362 K` (`22.1×`) en `32.8 s`. |
| **Dominios multiescala extensos (`kim_*`, `91 × 45.5 m`) — Corridas largas (Etapa 4B)** | `CUSP_EXACT`, `CUSPR`, `M0R` | **Opción A (`CUSP_EXACT` / `CUSPR`):** `focus_surfaces=False`, `weights={"energy": 100.0}`, `exact_energy=True`, `dtype="float64"` (o ablación híbrida `rbf_pretrain` aparte).<br>**Opción B (`M0R`):** igual + **`multigrid_2level=True`** | `multigrid_2level=True` entrena primero una etapa gruesa uniforme y promueve a un `ChainedPINN` fino vectorizado con `field_batched`. En `kim_2024_thermal_original` (`M0R`, `200+15`), redujo el `NRMSE` en `-33%` (`3.751% -> 2.529%`) en `61.9 s`. |
| **Evaluación numérica y visualización (`evaluate_model`, `PhysicsAuditor`, `GridSampler`)** | Todas | Usar **`ev["Tmax_pred_C"]`** como `Tmax` oficial; graficar **zoom 2D** con paso `< r_conductor` (ej. `±0.25 m` a `120×120` → `4.2 mm < 5.5 mm`); inyectar `(cx, cy)` en cortes 1D; mostrar corriente `I` y potencia `W` originales en el título | Una malla global uniforme `120×120` sobre `8 × 4 m` tiene paso `dx = 67.2 mm`, más de `12×` mayor que el radio del conductor (`5.5 mm`), por lo que no captura el pico real del cable. |

> **Nota sobre inicializadores híbridos (`RBFFDInitializer`, `FEMInitializer`):** permanecen desactivados por defecto (`TrainConfig.initializer = None`) para preservar la campaña principal 100 % *physics-only*; deben evaluarse en ablaciones separadas (`rbf_pretrain` en `float64`) y nunca mezclarse como línea base equivalente en los rankings sin etiqueta explícita.

---

## 3. Alertas Críticas: Combinaciones No Óptimas, Problemáticas o Incompatibles

| # | Combinación de opciones | Severidad | Ámbito | Síntoma / problema observado | Acción recomendada |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `focused=True` + **`focus_surfaces=True`** + `weights["energy"] > 0` (o `exact_energy=True`) | **`[CRÍTICA]`** | Solución y balance | Sesga los puntos de frontera/interfaz por residual mientras `piece.weight` asume muestreo uniforme; la pérdida `energy` cae artificialmente a `~0.00000` pero el balance uniforme auditado en `PhysicsAuditor` sube a `20–40 %` | Fijar siempre **`focus_surfaces=False`** cuando `weights["energy"] > 0` o `exact_energy=True` |
| 2 | `attention in {"rba", "sa"}` + **`lbfgs_steps > 0`** (o `attention` + `initial_fraction`/`point_schedule_stages > 0`) | **`[ERROR / ValueError]`** | Entrenamiento | L-BFGS requiere un paisaje de pérdida fijo; RBA/SA modifica pesos por punto en cada iteración. El entrenador lanza `ValueError` al validar | Poner **`lbfgs_steps=0`** al activar RBA/SA y no combinarlo con currículo progresivo de puntos |
| 3 | `focused=True` + **`resample_every=0`** | **`[ERROR / ValueError]`** | Entrenamiento | El muestreo focalizado requiere periodicidad de remuestreo > 0; el entrenador rechaza la configuración con `ValueError` | Usar `resample_every >= 50` (típicamente `50`–`100`) |
| 4 | **`input_normalization="trench_conformal"` + `area_quadrature=True`** sobre `CUSP_EXACT`/`CUSPR`/`M0R` en presupuestos cortos/medios (`kim_2024`) | **`[SUBÓPTIMA]`** | Solución | Estas arquitecturas ya integran características log-radiales (`_source_distance_features`) y base analítica; añadir deformación `asinh` + atenuación de pesos Radon-Nikodym duplica el `NRMSE` de `CUSP_EXACT` (`2.86% -> 5.80%`) y empeora `M0R` (`3.75% -> 5.24%`) | Mantener ambos switches en *opt-in* (`"region_coordinates"`, `area_quadrature=False`) salvo ablaciones dedicadas |
| 5 | **`multigrid_2level=True`** en presupuestos muy cortos (`<= 300` pasos Adam) o dominios compactos | **`[SUBÓPTIMA]`** | Solución | Partir un presupuesto mínimo (p. ej. `75` grueso + `225` fino en `symmetric_half M0R`) subentrena ambas etapas (`NRMSE 1.96% -> 2.59%`, `|\Delta Tmax| 0.32 -> 2.68 K`) | Reservar `multigrid_2level=True` para presupuestos medios/largos (`>= 1000` Adam, Etapa 4B) o dominios `kim_*` |
| 6 | `first_order_optimizer="ENGD"` con **`engd_probe_points >= 32`** o **`engd_update_every <= 10`** en casos de `17`–`55` regiones | **`[SUBÓPTIMA]`** | Velocidad / CPU | Evaluar `2m` filas de autograd cada 10 pasos en geometrías multirregión introduce sobrecarga severa de CPU (`+9–15 s` por refresco) | Usar los valores calibrados **`engd_probe_points=16`**, **`engd_update_every=25`** (`32.8 s` totales en `symmetric_half`) |
| 7 | **`USE_PARALLEL=True`** + **`intra_case_workers > 1`** | **`[SUBÓPTIMA]`** | Rendimiento | Múltiples procesos en `ParallelRunner` compitiendo por hilos internos producen sobre-suscripción de CPU y degradación `3–5×` | Mantener **`intra_case_workers=1`** cuando haya múltiples procesos activos (`ParallelRunner` lo fuerza automáticamente) |
| 8 | **`dtn_farfield_sides` activado** en casos del catálogo comparados contra referencias FEM | **`[CRÍTICA / EVALUACIÓN]`** | Evaluación | Reemplaza bordes Dirichlet/Neumann del JSON por admitancia Robin DtN, alterando la BVP respecto al FEM resuelto sobre el JSON | Usar `dtn_farfield_sides` solo en estudios específicos de truncamiento de dominio, nunca en comparación directa vs. FEM estándar |
| 9 | Reportar `Tmax` desde una **malla global gruesa/par** (`PLOT_GRID_NX=120` en `8 × 4 m`) o corte 1D sin `(cx, cy)` | **`[CRÍTICA / EVALUACIÓN]`** | Visualización / Evaluación | Una malla global `120×120` tiene paso `67.2 mm` y omite conductores de `r ≈ 5.5 mm`, subestimando `Tmax` en `8–10 °C` (`28.01 °C` vs. `36.60 °C`) | Mostrar **`ev["Tmax_pred_C"]`**, usar zoom 2D fino e inyectar `(cx, cy)` en la línea de corte |
| 10 | **`OVERWRITE=False`** con resúmenes/cachés obsoletos (`stage1`–`stage4`, `promoted_models.json`) tras cambiar hiperparámetros o código | **`[CRÍTICA / EVALUACIÓN]`** | Reproducibilidad | Reutiliza silenciosamente corridas previas incompatibles mezclando configuraciones antiguas y nuevas | Limpiar resúmenes `stage1`–`stage4` o activar **`OVERWRITE=True`** (conservar siempre `fem_references/` y `stage0_fem_cache.json`) |
| 11 | Mezclar **`resume_from`**, **`warm_start_from`** y **`chain_from`** (o usar `resume_from` con distinto `physics_sha256`) | **`[ERROR / ValueError]`** | Continuación | Las rutas de continuación son mutuamente excluyentes y `resume_from` exige idéntica firma física (`physics_sha256`) | Usar una sola ruta de continuación por corrida; si cambió la física, usar `warm_start_from` o `chain_from` |
| 12 | **`temperature_scale_K: 1.0`** en JSONs físicos con salto térmico real `\Delta T >> 5 K` | **`[ALERTA JSON]`** | Estabilidad inicial | Provoca explosión de la pérdida inicial (`~10^7`). Aunque `ThermalProblem2D._temperature_scale()` aplica una guarda automática, el JSON debe ser explícito | Declarar una escala realista en el JSON (p. ej. `temperature_scale_K: 50.0`) |
| 13 | **`M1_EXACT` + `initializer="rbf_readout"`** en cables en suelo estratificado (`xlpe_discrete_layers`) | **`[CRÍTICA]`** | Solución | El readout discreto previo sobreescribe los pesos suaves iniciales con residuos elevados (`~10^8`), atrapando al optimizador en un mínimo local con sesgo térmico (`NRMSE 23.24%` y `ΔTmax +4.33 K` vs. `2.74%` y `-0.040 K` sin `rbf_readout` en A/B `300+30`) | Usar **`initializer=None`** en el entrenamiento principal de `M1_EXACT` y reservar `"rbf_readout"` únicamente para evaluadores rápidos de ampacidad (`adam_steps=0`) |

---

## 4. Detalle Técnico de las Combinaciones Críticas

### 4.1 Por qué `focused=True` + `focus_surfaces=True` + `energy > 0` rompe el balance energético
En `PhysicsObjective`, el término `energy` compara la potencia total generada en el dominio contra el flujo integral neto saliente por las fronteras exteriores:
$$E_{\text{bal}} = \int_{\partial\Omega} \mathbf{q}\cdot\mathbf{n}\,ds - \int_{\Omega} Q\,d\Omega.$$
Cada pieza superficial posee pesos de cuadratura `piece.weight` proporcionales a su longitud uniforme de segmento. Cuando `focus_surfaces=True` activa el remuestreo adaptativo sobre superficies (`_surface_clouds`), concentra muestras en las zonas de mayor residual (p. ej. cerca del vértice o del conductor) mientras mantiene pesos uniformes; en consecuencia, la integral discreta dentro de `PhysicsObjective` deja de ser un estimador insesgado de $\int_{\partial\Omega}\mathbf{q}\cdot\mathbf{n}\,ds$: la pérdida `energy` durante el entrenamiento puede caer a `0.00000`, pero al auditar en `PhysicsAuditor` con cuadratura uniforme real aparece un desbalance del `20–40 %` (agravado históricamente antes de corregir en `_surface_clouds` el recorte `base.xy[:uniform_count]` hacia muestreo espaciado en todo el segmento). **Solución:** mantener `focus_surfaces=False` en todos los cuadernos cuando `weights["energy"] > 0` o `exact_energy=True`.

### 4.2 Por qué `trench_conformal` + `area_quadrature` no conviene por defecto en `CUSP_EXACT` / `M0R`
Las arquitecturas específicas para cables en `PINN_V4` (`CUSPR`, `CUSP_EXACT`, `M0R`, `M1_EXACT`) ya inyectan características log-radiales respecto a cada conductor (`_source_distance_features`) y/o una base analítica multicapa Carslaw–Jaeger sobre coordenadas normalizadas. Superponer adicionalmente la compresión/expansión `asinh` de `input_normalization="trench_conformal"` junto con la atenuación Radon-Nikodym de `area_quadrature=True` reduce el peso relativo de la zona cercana al conductor y altera el perfil de entrada al `MLP`, degradando el `NRMSE` en `kim_2024_thermal_original` durante el benchmark A/B controlado (`resultados_ab_mejoras_pinn.md`). Por ello ambas opciones quedan disponibles exclusivamente como switches *opt-in* para investigación o arquitecturas sin características log-radiales.

### 4.3 Presupuesto mínimo y BCs en `multigrid_2level=True` y `dtn_farfield_sides`
- **`multigrid_2level=True`**: la división de iteraciones entre Nivel 1 (malla gruesa uniforme) y Nivel 2 (`ChainedPINN` fino) solo rinde beneficio cuando ambos niveles disponen de suficientes pasos para estabilizarse. En corridas cortas (`<= 300` Adam) resulta contraproducente frente a entrenar una sola red con todo el presupuesto. Además, `ChainedPINN` combina afínmente ambos niveles (`exact_boundary`) para no romper las BCs exactas al encadenar, y utiliza `field_batched` para evitar cuellos de botella en L-BFGS y evaluación.
- **`dtn_farfield_sides`**: la condición Dirichlet-to-Neumann (Kelvin/Kennelly 2D) transforma los lados exteriores especificados en fronteras Robin equivalentes a un medio semi-infinito. Es físicamente legítima para evaluar dominios truncados, pero **cambia las condiciones de frontera del BVP**; si la referencia FEM de Etapa 0 fue resuelta con las condiciones originales del JSON (`dirichlet` / `neumann`), los errores `NRMSE` y `|\Delta Tmax|` dejarán de ser comparables.

### 4.4 Lectura correcta de `Tmax` y prevención de errores visuales
Un cable XLPE subterráneo típico tiene radio de conductor del orden de `5–15 mm` inmerso en un dominio de suelo de `8 × 4 m` (o `91 × 45.5 m` en `kim_*`). Sobre una grilla de graficado global uniforme de `120 × 120` puntos en `8 × 4 m`, el espaciamiento horizontal es `67.2 mm`, por lo que ningún nodo de visualización cae dentro del núcleo caliente del conductor y `np.nanmax(T_grid)` reporta valores `8–10 °C` inferiores a la temperatura real del conductor (por ejemplo `28.01 °C` en el panel global frente a `36.60 °C` en el zoom local). La regla operativa es:
1. Leer siempre la métrica oficial `ev["Tmax_pred_C"]` obtenida por `evaluate_model` sobre la evaluación densa del problema.
2. Incluir un zoom 2D alrededor del cable con paso de grilla menor al radio del conductor.
3. En perfiles 1D verticales u horizontales, inyectar explícitamente la coordenada exacta `(cx, cy)` del conductor en el vector de muestreo.

---

## 5. Checklist Rápido Antes de Lanzar un Cuaderno o Campaña

1. **Balance energético y muestreo:** si `weights["energy"] > 0` o `exact_energy=True`, verificar que `FOCUS_SURFACES = False` (con `RESAMPLE_EVERY >= 50` si `FOCUSED = True`).
2. **RBA/SA y L-BFGS:** si `ATTENTION in ("rba", "sa")`, confirmar `LBFGS_STEPS = 0`.
3. **Switches avanzados `#4`–`#6`:** confirmar que `INPUT_NORMALIZATION = "region_coordinates"` y `AREA_QUADRATURE = False` (salvo ablación deliberada), `CORNER_ATTENUATION_BETA = 1.0`, `DTN_FARFIELD_SIDES = ()` en comparaciones contra FEM, y `MULTIGRID_2LEVEL = True` únicamente en corridas medianas/largas (`>= 1000` Adam, p. ej. Etapa 4B).
4. **Paralelismo sin contención:** si `USE_PARALLEL = True`, verificar `intra_case_workers = 1` (automático en `ParallelRunner`).
5. **Cachés limpios al cambiar código o hiperparámetros:** limpiar resúmenes `stage1`–`stage4` o activar `OVERWRITE = True`, **sin borrar** `fem_references/` ni `stage0_fem_cache.json`.
6. **Evaluación de `Tmax`:** comparar siempre contra `ev["Tmax_pred_C"]` y zoom fino, nunca solo contra el máximo de una grilla global gruesa.

---

## 6. Referencias Internas Relacionadas

- [Resultados del benchmark A/B de mejoras FEM-inspiradas (`#4`–`#6`)](./resultados_ab_mejoras_pinn.md)
- [Diagnóstico de casos divergentes (`kim_*` y `symmetric_*`)](./diagnostico_casos_divergentes.md)
- [Detalle técnico de implementaciones PINN y auditoría M1–M3](./detalle_tecnico_implementaciones_pinn.md)
- [Estrategia de paralelización multi-caso e intra-caso](./estrategia_paralelizacion.md)
- [Transferencia de conocimiento, `WeightTransfer` y `ChainedPINN`](./transferencia_y_compatibilidad.md)
- [Criterio de ranking multicriterio (`Score_total`)](./criterio_ranking_multicriterio.md)
- [Enfoque metodológico completo de la campaña (`Etapas 00–05`)](../notebooks_campaign/enfoque_metodologico_campana.md)
