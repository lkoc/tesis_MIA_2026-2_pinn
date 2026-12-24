# Compatibilidad entre Modelos, Transferencia, Continuación y Encadenamiento

Uno de los objetivos centrales de `PINN_V4` es garantizar que ninguna solución quede aislada ni dependa de cómo o dónde fue entrenada (Jupyter, Streamlit o CLI) ni del modelo exacto empleado.

## 1. Formato Único de Artefacto (`SolutionArtifact`, `pinn-v4-artifact-1`)

Toda corrida guardada contiene:
- `problem.json`: especificación completa y autocontenida del problema.
- `specification.json`: arquitectura, hiperparámetros, semillas, dispositivo y `compatibility_profile`.
- `model.pt`: pesos finales, mejor estado de entrenamiento, estado del optimizador/scheduler/RNG/atención para reanudación.
- `result.json` y `evaluation.npz`: historial de pérdidas, auditoría de balance energético y métricas.
- En corridas FEM/RBF: `fem_l*.json` / `fem_l*.npz` o `field.npz` con interpolación por subregión respetando discontinuidades materiales.

Los cuadernos Jupyter y la UI Streamlit leen y escriben sobre `frontend/workspace/runs/`, por lo que una red entrenada en Jupyter puede inspeccionarse, reanudarse o transferirse inmediatamente en Streamlit (y viceversa).

---

## 2. Cuatro Estrategias de Continuación y Reutilización

### A. Reanudación Exacta (`resume_from`)
Reanuda la optimización exactamente donde se detuvo: mismo `physics_sha256`, misma arquitectura, estados de `Adam`/`L-BFGS`, `CosineAnnealingLR`, generadores aleatorios y nubes de colocación.

### B. Transferencia de Pesos entre Modelos Compatibles (`WeightTransfer`)
`CompatibilityChecker.check(source_artifact, target_model)` verifica las **características críticas** sin exigir que el archivo JSON sea idéntico:
- Misma partición (`global` vs `region`), misma formulación (`strong` vs `mixed`), misma `width`, `depth`, `activation`, `input_normalization` y `domain_shape`.
- Subredes emparejadas por nombre (`region:soil`, `region:conductor`) o por tipo funcional de región (`soil`, `conductor`, `material`) con dimensiones tensoriales coincidentes.

Permite, por ejemplo, entrenar un cable con conductividad base $k = 1.0$, modificar el JSON a $k(x, y)$ heterogéneo o cambiar la potencia del conductor, y continuar el entrenamiento aprovechando los pesos ya convergidos mediante `transfer_mode="weights"`.

### C. Transferencia Funcional Universal (`FunctionalTransfer`)
Cuando cambian la arquitectura, las dimensiones (`width`/`depth`) o la estructura de regiones (e.g. `M0 -> CUSPR`, `FBPINN -> M1_EXACT`, `M1 -> M2`, o desde una malla discreta **`FEM -> PINN`** / **`RBF-FD -> PINN`**), `FunctionalTransfer` muestrea el campo origen $\mathbf{x} \mapsto (T, \mathbf{q})$ en el dominio físico y proyecta al modelo destino mediante:
- `functional_readout`: mínimos cuadrados ordinarios sobre la última capa lineal (`0` iteraciones).
- `functional_readout_gls`: mínimos cuadrados generalizados ajustando simultáneamente valores y gradientes $\nabla T$.
- `functional_pretrain`: ajuste supervisado rápido (temperatura y flujo en modelos mixtos `M2`, o **destilación Sobolev** $\mathcal{L}_T + \lambda_\nabla \mathcal{L}_{\nabla T}$ con `sobolev_weight = 0.05` sobre puntos multiescala `sample_multiscale_region_points`: interior `mixed` + interfaces + fronteras), aplicable a absolutamente **cualquier** par origen-destino.

Con `transfer_mode="auto"`, el entrenador intenta transferencia directa de pesos si son compatibles y recurre automáticamente a transferencia funcional si no lo son.

### D. Encadenamiento Activo (`ChainedPINN`)

[`ChainedPINN`](../src/pinn_thermal/core/transfer.py) es un **módulo compuesto (`nn.Module`) que encapsula ambas redes dentro del mismo artefacto (`model.pt`)**:

1. **`self.source_model`**: la red original ya entrenada (por defecto **congelada**, `freeze_source=True`), encargada de proveer el campo base $(T_{\text{prev}}, \mathbf{q}_{\text{prev}})$ mediante mapeo directo por nombre de región o por propietario geométrico.
2. **`self.target_model`**: una segunda subred entrenable dedicada exclusivamente a aprender la corrección ante la nueva física/fuente. Por defecto utiliza inicialización residual escalada (`warm_init_target=True`, `residual_scale=0.05`: hereda pesos compatibles si la arquitectura coincide y atenúa su capa de salida al $5\,\%$ para evitar picos iniciales de pérdida).

Operación matemática en cada punto $(x, y)$:
- **`chain_mode="residual"` (predeterminado)**:
  $$T_{\text{total}}(\mathbf{x}) = T_{\text{prev}}(\mathbf{x}) + g\,\bigl(T_{\text{tgt}}(\mathbf{x}) - T_{\text{ref}}\bigr), \qquad \mathbf{q}_{\text{total}}(\mathbf{x}) = \mathbf{q}_{\text{prev}}(\mathbf{x}) + g\,\mathbf{q}_{\text{tgt}}(\mathbf{x})$$
  donde $g$ (`correction_gain`) es un escalar aprendible y el término de flujo $\mathbf{q}_{\text{total}}$ se propaga también en formulaciones mixtas de primer orden como `M2` (o mediante $-k\nabla T_{\text{prev}}$ cuando se encadena un origen fuerte con un destino mixto).
- **`chain_mode="feature"`**: combina $(T_{\text{prev}} - T_{\text{ref}})/T_{\text{scale}}$ y $(T_{\text{tgt}} - T_{\text{ref}})/T_{\text{scale}}$ (y sus flujos respectivos en formulaciones mixtas) mediante una compuerta lineal entrenable (`feature_gate`).

Las derivadas respecto de $(x, y)$ se propagan íntegramente por `autograd` sobre el campo total para que todas las pérdidas físicas PDE y constitutivas actúen sobre la temperatura y flujo reales.

#### Comparativa práctica entre estrategias de continuación

| Estrategia | Redes almacenadas en `model.pt` | Ventaja principal | Costo / Compromiso |
| :--- | :--- | :--- | :--- |
| **`WeightTransfer` (*Warm-Start*)** | **1 sola red** (la red destino) | Misma velocidad de inferencia que entrenar desde cero; excelente ahorro al variar fuentes o conductividades con geometría compatible | Requiere compatibilidad estructural (`CompatibilityChecker`); reajusta los pesos previos |
| **`FunctionalTransfer`** | **1 sola red** (de **otra** arquitectura o desde FEM/RBF) | Permite cambiar libremente de arquitectura (p. ej. `M1 -> CUSPR`, `CUSPR -> FBPINN`, `FEM -> PINN`) | Requiere breve preentrenamiento supervisado (`functional_pretrain`) o proyección `readout` |
| **`ChainedPINN` (`residual` / `feature`)** | **2 redes completas** (`source_model` + `target_model`) | Conserva íntegro el campo base $T_{\text{prev}}$ sin olvido catastrófico; permite encadenar incluso cambios fuertes de fuente o dominio | Cada evaluación ejecutada durante entrenamiento/inferencia atraviesa ambas redes y ocupa el tamaño combinado de ambas |

---

## 3. Referencias Bibliográficas

- **Buciluă, C., Caruana, R., & Niculescu-Mizil, A. (2006).** Model compression. *Proceedings of the 12th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 535–541. DOI: `10.1145/1150402.1150464`.
- **Hinton, G., Vinyals, O., & Dean, J. (2015).** Distilling the Knowledge in a Neural Network. *arXiv preprint arXiv:1503.02531*.
- **Czarnecki, W. M., Osindero, S., Jaderberg, M., Świrszcz, G., & Pascanu, R. (2017).** Sobolev Training for Neural Networks. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4278–4287 (`arXiv:1706.04859`).
- **Son, H., Jang, J. W., Han, W. J., & Hwang, H. J. (2021).** Sobolev Training for Physics Informed Neural Networks. *arXiv preprint arXiv:2101.08932*.
- **Goswami, S., Anitescu, C., Chakraborty, S., & Rabczuk, T. (2020).** Transfer learning enhanced physics informed neural network for phase-field modeling of fracture. *Theoretical and Applied Fracture Mechanics*, 106, 102447. DOI: `10.1016/j.tafmec.2019.102447`.
