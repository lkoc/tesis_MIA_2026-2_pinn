# Cuadernos Jupyter Reproducibles — `PINN_V4`

Estos cinco cuadernos interactivos siguen el flujo completo de trabajo importando directamente la librería `pinn_thermal` y compartiendo casos/artefactos con la interfaz Streamlit a través de `frontend/workspace/`.

1. **`01_introduccion_y_formato_json.ipynb`**: exploración del catálogo, construcción guiada de problemas heterogéneos (`table` 1D/2D, `piecewise`, expresiones `(x, y)`), anotaciones y visor Plotly.
2. **`02_entrenamiento_modelos_pinn_y_fem.ipynb`**: entrenamiento comparativo (`M1`, `CUSPR`), detección automática de aceleradores (`CPU`/`CUDA`/`XPU`) e integración FEniCSx WSL2/nativo.
3. **`03_transferencia_continuacion_y_encadenamiento.ipynb`**: perturbación de fuente térmica en `1.5×`, comparación justa en un mismo dispositivo frente a entrenar desde cero (tabla de ahorro/*speedup* y figura comparativa `2×2`), transferencia de pesos (`WeightTransfer`), transferencia funcional cruzada entre arquitecturas distintas (`FunctionalTransfer`), encadenamiento (`ChainedPINN` que conserva ambas subredes `source_model` + `target_model`) y verificación multi-arquitectura (`M1`, `CUSPR`, `FBPINN`, `M0R`, `M2`).
4. **`04_casos_curados_tesis_y_ampacidad.ipynb`**: cables XLPE multicapa en suelos estratificados (`xlpe_discrete_layers`), inicialización RBF-FD y cálculo de ampacidad admisible.
5. **`05_paralelismo_y_campana_multicaso.ipynb`**: campañas multi-caso y multi-modelo en paralelo mediante `ParallelRunner`.

## Configuración Centralizada y Aceleración Automática

- **Parámetros centralizados en la Celda 1**: todos los cuadernos tutoriales (`01` a `05`) agrupan y documentan en su primera celda ejecutable los parámetros principales (`DEVICE`, pasos `Adam`/`L-BFGS`, `OVERWRITE`, `RETRY_DIVERGED`, `DIVERGENCE_PATIENCE`, `DIVERGENCE_CHECK_EVERY_ADAM`, `DIVERGENCE_CHECK_EVERY_LBFGS` y `ADAM_EARLY_SWITCH` para salto condicional Adam → L-BFGS ante estancamiento con `patience=5`; además de `USE_PARALLEL` y `MAX_WORKERS` en el cuaderno `05`).
- **Aceleración automática según modo de ejecución**: las corridas individuales (`02`–`04` o `05` con `USE_PARALLEL = False`) activan automáticamente los **3 niveles de aceleración intra-caso** (`intra_case_workers="auto"` + `torch.set_num_threads(1)` en CPU, `_surf_slices` preordenado + `torch.bmm` en `FBPINN`/`M1`/`M2`, y *streams* CUDA / `torch.compile` selectivo en GPU). En campañas paralelas (`05` con `USE_PARALLEL = True`), `ParallelRunner` desactiva automáticamente el Nivel 1 por trabajador (`intra_case_workers=1`) para evitar sobre-suscripción y mantiene activos los Niveles 2 y 3.
- Consulte [`../docs/aceleracion_y_paralelismo.md`](../docs/aceleracion_y_paralelismo.md), [`../docs/transferencia_y_compatibilidad.md`](../docs/transferencia_y_compatibilidad.md) y el reporte detallado [`../docs/estrategia_paralelizacion.md`](../docs/estrategia_paralelizacion.md).
