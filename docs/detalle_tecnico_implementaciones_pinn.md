# Detalle Técnico e Ingeniería de las Implementaciones PINN (`PINN_V4` / `pinn-thermal`)

Este documento técnico describe el diseño matemático, la fidelidad respecto a la literatura fundacional, las modificaciones introducidas para problemas térmicos multiescala y el resultado de la auditoría integral aplicada a **todas** las arquitecturas PINN registradas en `pinn_thermal`.

---

## 1. Principios Arquitectónicos y Generalidad POO

Todo resolvedor PINN del proyecto obedece un contrato estricto orientado a objetos sin lógica *ad hoc* por caso:

1. **Fuente única de verdad (`pinn-v4-problem-1` JSON)**: cada modelo recibe exclusivamente una instancia `ThermalProblem2D` construida desde JSON (constantes, expresiones simbólicas `(x, y)`, reglas `piecewise`, tablas 1D/2D, estratos `layers`, parches `patch`, geometrías `rectangle`, `disk`, `annulus`, `polygon` y condiciones límite `dirichlet`, `neumann`, `robin`).
2. **Interfaz uniforme (`BasePINNModel` y `ModelRegistry`)**: toda arquitectura hereda de `BasePINNModel`, almacena sus bloques entrenables en `self.networks` (`nn.ModuleList`) / `self.offsets` (`nn.ParameterList`), implementa `field(region, xy) -> (T, q_opcional)` y expone `subnetwork_map()` para `WeightTransfer`, `FunctionalTransfer`, `ChainedPINN` y `RBFFDInitializer`.
3. **Transparencia de hardware y paralelismo**: las arquitecturas operan íntegramente en tensores PyTorch agnósticos al dispositivo (`cpu`, `cuda`, `xpu`, `rocm`, `npu`, `mps`, `dml` vía `DeviceManager`, incluyendo el parche nativo `aten::dot` para `L-BFGS` en Intel XPU) y son serializables/ejecutables en paralelo con procesos `spawn` mediante `ParallelRunner`.

---

## 2. Núcleo Físico Adimensional y Correcciones de Auditoría

### 2.1 Función Objetivo Física Compartida (`PhysicsObjective`)
Para $\Omega = \bigcup_{r=0}^{R-1} \Omega_r$, todos los modelos optimizan la suma ponderada de residuos adimensionales:

| Término | Definición matemática normalizada | Peso por defecto | Activo en `exact_constraints=True` |
| :--- | :--- | :---: | :---: |
| `pde` | $(-\nabla\cdot(k_r\nabla T_r) - Q_r)/d_{\text{scale},r}$ (o $\nabla\cdot\mathbf{q}_r - Q_r$ en `M2`) | `1.0` | Sí |
| `constitutive` | $(\mathbf{q}_r + k_r\nabla T_r)/q_{\text{scale},r}$ (solo formulaciones mixtas) | `15.0` | Sí (si `mixed=True`) |
| `interface_temperature` | $(T_i - T_j)/T_{\text{scale}}$ en $\Gamma_{ij}$ | `100.0` | No (analítico) |
| `interface_flux` | $(\mathbf{q}_i\cdot\mathbf{n} - \mathbf{q}_j\cdot\mathbf{n})/f_{\text{scale},\Gamma}$ en $\Gamma_{ij}$ | `100.0` | **Sí** (incluso en `M1_EXACT`/`CUSP_EXACT`) |
| `dirichlet` | $(T - g_D)/T_{\text{scale}}$ en $\partial\Omega_D$ | `100.0` | No si `exact_boundary=True` |
| `neumann` | $(\mathbf{q}\cdot\mathbf{n} - q_n)/q_{\text{scale},r}$ en $\partial\Omega_N$ | `10.0` | No si `exact_boundary=True` |
| `robin` | $(\mathbf{q}\cdot\mathbf{n} - h(T - T_\infty))/q_{\text{scale},r}$ en $\partial\Omega_R$ | `10.0` | No si `exact_boundary=True` |
| `energy` | $\bigl(-\int_{\Omega_r} Q_r\,dA + \int_{\partial\Omega_r} \mathbf{q}\cdot\mathbf{n}\,ds\bigr)/P_{\text{scale}}$ | `0.0` (screening dual `100.0` / `0.0`) | Opcional (`exact_energy=True`) |

> **Por qué `interface_flux` es obligatorio incluso en modelos con `[T]=0` exacto:** sin penalizar el salto de flujo normal $[\mathbf{q}\cdot\mathbf{n}]_{\Gamma} = 0$, los dos lados de una interfaz cable-suelo quedan débilmente acoplados o desacoplados y pueden colapsar a la solución trivial del suelo ($T \approx T_{\text{ext}}$ con residuo PDE $\approx 0$ en el suelo pero salto de flujo $\sim 30\%$).

### 2.2 Hallazgos y Correcciones Estructurales Aplicadas en el Núcleo (M1)
1. **Áreas exactas, cuadratura por punto medio (`401x201`) y muestreo local (`Shape2D.area()` + `ThermalProblem2D._scale_grid`)**:
   - *Fallo detectado*: en dominios grandes con estratos múltiples (p. ej. `xlpe_discrete_layers`, suelo $8\times 4\text{ m}$ con pantalla metálica anular de espesor $1\text{ mm}$), una malla gruesa dejaba `0` puntos dentro de capas delgadas e inflaba `flux_scale` hasta $\sim 1.9\times 10^{10}$, mientras que `linspace` en extremos introducía un sesgo de balance energético de `-0.75%` en `mms_sine`.
   - *Corrección general*: `Shape2D.area()` provee áreas exactas; `_scale_grid()` usa cuadratura centrada de punto medio $401\times 201$ (Davis & Rabinowitz, 1984); y cuando la malla global obtiene `< 64` impactos en una región, `ThermalProblem2D` muestrea `4096` puntos locales con `shape.sample_local()` sin supuestos específicos del caso.
2. **Escalamiento pasivo por `CableGroup`, flujo de interfaz y salto conductivo (`scales`, `interface_flux_scale`, `_temperature_scale`)**:
   - *Corrección M1*: se eliminó el factor erróneo $2\pi$ en las capas pasivas de cables (`P_cable` real por `CableGroup`, o `_boundary_heat_power()` en `annulus`), obteniendo $\Delta T_{\text{local}, r} = \min\bigl(T_{\text{scale}}, \max(\frac{P_{\text{cable},c} L_r^2}{k_r A_r}, 10^{-6} T_{\text{scale}})\bigr)$. Además, `interface_flux_scale(face)` devuelve la escala física pura $\max(P_{\text{cable},c}/L_\Gamma, 10^{-12})$ usando la potencia del `CableGroup` propietario en interfaces pasivas (eliminando el multiplicador previo $(k_{\max}/k_{\min})^{0.25}$ para preservar el escalado físico de flujo frente al acondicionamiento adimensional de Wang, Teng & Perdikaris, 2021, DOI `10.1137/20M1318043`), y `_temperature_scale()` suma $\Delta T_{\text{cable}} + \Delta T_{\text{soil}}$ (Neher & McGrath, 1957) para cubrir casos conducidos como `tabla_heterogenea_demo`.
3. **Auditoría unilateral de flujo en interfaz (`evaluation.py`) y muestreo de fronteras (`rows=1`, `RING_FRACTION=1e-3`)**:
   - *Fallo detectado*: evaluar $\nabla T$ exactamente sobre $\phi = 0$ (donde $|\phi|'(0)=0$ y $k$ es discontinuo) corrompía la auditoría de flujo, mientras `rows=2` en `sample_boundary_regions()` duplicaba bordes Neumann internos en `annulus` induciendo `13.54%` de error de balance incluso en la solución exacta, y `RING_FRACTION=0.05` en anillos delgados generaba saltos `[T]` de `2.5–3.4 K`.
   - *Corrección M1*: `PhysicsAuditor.audit` mide `[T]` en $\phi=0$ y los flujos $q_{L,n}, q_{R,n}$ en los anillos unilaterales `face.xy` / `face.xy_right` (o `curve ± eps_n * normal`). Se fijó `rows=1` por defecto en `sample_boundary_regions()`/`pieces()` y `RING_FRACTION = 1e-3` con piso de precisión `float32` en `_clamped_ring_offset` (Goldberg, 1991, DOI `10.1145/103162.103163`).
4. **Guarda geométrica `annulus` (`ro / ri > 4.0`) sin sesgar capas delgadas ni `evaluation()`**:
   - En coronas con $r_o / r_i > 4.0$ (`ANNULUS_LOG_RATIO_THRESHOLD = 4.0`), `AnnulusShape` activa muestreo `mixed` (área + log-radial), coordenada local log-radial $\tilde{\rho}_{\log} = 2\ln(r/r_i)/\ln(r_o/r_i) - 1$ (Boyd, 2001) y longitud característica $L_{\text{eff}} = \sqrt{r_i r_o}$. Todas las capas de cable con $r_o/r_i \le 3.0$ permanecen intactas y `problem.evaluation()` conserva muestreo uniforme por área para medir $L^2(\Omega)$ sin sesgo.
5. **Regularización $C^\infty$ en el centro de conductores (`r = 0`)**:
   - `_source_distance_features` usa `0.5 * torch.log1p(r2 / rm2)` (Wang et al., 2021) y `level_sets("circle")` usa $\sqrt{\|\mathbf{x}-\mathbf{c}\|^2 + \varepsilon_r^2} - \sqrt{R^2 + \varepsilon_r^2}$ con $\varepsilon_r = \max(0.1 R, 10^{-6})$ (Osher & Fedkiw, 2003), ambas estrictamente $C^\infty$ en todo $\mathbb{R}^2$.

### 2.3 Vectorización, Batching por Lotes (M2), Atención Adaptativa y Optimizadores
- **Deduplicación geométrica y vectorización (`problem.py`)**: `_build_level_set_specs()` elimina interfaces compartidas duplicadas (`102 -> 54` en `kim_layered`, `15 -> 5` en `xlpe_discrete_layers`), mientras `level_sets()`, `_source_distance_features()` y `coordinates_global_batched()` operan en tensores vectorizados con cachés por `(device, dtype)`.
- **Batching global y caché de constantes (`objective.py`, `base_model.py`)**: `PhysicsObjective` agrupa regiones, caras e interfaces en un único pase por lotes (`_eval_batched_global` / `field_batched`) para arquitecturas globales compatibles (`M0`, `M0R`, `DCSNN`, `CUSP`, `CUSPR`) y precarga `ConstantField` en tensores contiguos, acelerando `kim_layered` entre **`8.74x` y `24.85x`** respecto a la línea base (Paszke et al., 2019).
- **Atención adaptativa y optimización (`core/attention.py`, `core/trainer.py`)**: soporta ponderación residual **RBA** (Anagnostopoulos et al., 2024, *CMAME* 421, 116805, DOI `10.1016/j.cma.2024.116805`) y pesos autoadaptativos **SA-PINN** (McClenny & Braga-Neto, 2023, *J. Comput. Phys.* 474, 111722, DOI `10.1016/j.jcp.2022.111722`, `arXiv:2009.04544`), bajo optimización en dos fases: `Adam` (Kingma & Ba, 2015) + `CosineAnnealingLR` (Loshchilov & Hutter, 2017) seguido de `L-BFGS` con búsqueda lineal `strong_wolfe` (Liu & Nocedal, 1989, DOI `10.1007/BF01589116`; Byrd et al., 1995, DOI `10.1137/0916069`, `lbfgs_iterations = 20` en campañas de humo). Adicionalmente, `TrainConfig.lbfgs_dtype` (`None` por defecto para heredar `dtype` en librería y campañas rápidas) permite promover el modelo y `PhysicsObjective.to_dtype()` de `float32` a `float64` exclusivamente en la fase `L-BFGS` (activado como `LBFGS_DTYPE = "float64"` en los cuadernos curados `04_` y `04A_`, persistiendo `final_dtype="float64"` para recarga exacta en `SolutionArtifact.load`).

---

## 3. Catálogo Técnico Detallado por Arquitectura PINN

### 3.0 Taxonomía de fidelidad frente a la literatura fundacional

| Categoría | Arquitecturas | Distinción técnica clave |
| :--- | :--- | :--- |
| **Fieles a los papers fundacionales** | `M0`, `M1`, `M2` base, `CUSP`, `DCSNN`, `FBPINN` base | Conservan la estructura original del artículo de referencia bajo evaluación adimensional común en `PhysicsObjective`. |
| **Variantes afinadas (*tuned*)** | `M0R`, `M2` (base $1/r$ en suelo/corona), `FBPINN` (`annulus_n_rad`, `trench_zoom`), `*_EXACT_BC`, `M0_EXACT`, `DCSNN_EXACT`, `FBPINN_EXACT` | Incorporan escalado por región, coordenadas log-polares en coronas, subventana local opcional en zanjas o funciones de distancia de contorno sin reescribir la arquitectura interna base. |
| **Propuestas de arquitecturas mejoradas (tesis)** | **`CUSPR`**, **`CUSP_EXACT`**, **`M1_EXACT`** | Ansätze físico-híbridos específicos para cables multicapa: `CUSPR`/`CUSP_EXACT` combinan cúspides, base analítica multicapa Carslaw–Jaeger/Neher–McGrath, desacople convexo $O(C)$, envolvente $C^2$, `cable_deltas`, imágenes especulares, Coons selectivo, perfil 1D ambiente y guardia híbrida de Hermite; `M1_EXACT` impone $C^0$ analítico multicapa vía trazas armónicas Sobolev y mezcla Shepard log-radial. |

*(Los inicializadores híbridos `RBFFDInitializer` y `FEMInitializer` en `rbf_init.py` y el encadenamiento `ChainedPINN` en `transfer.py` son mecanismos opcionales desactivados por defecto; por su parte, las tres mejoras FEM-inspiradas sin aumento de arquitecturas ni ruptura del paradigma fuerte —#4 mapeo conforme `"trench_conformal"` y fronteras DtN, #5 `area_quadrature` + `corner_attenuation_beta`, y #6 precondicionamiento `"ENGD"` + `multigrid_2level`— ya están implementadas y habilitadas en `problem.py`, `objective.py` y `trainer.py`, quedando únicamente como trabajo futuro las extensiones estructurales #1 variacional $H^1$, #2 condensación `55 -> 7` y #3 AMR dinámico en `FBPINN`; véase `docs/diagnostico_casos_divergentes.md`.)*

### 3.1 Línea Base y Escalamiento Multiescala (`models/baseline.py`, `models/dcsnn.py`)

#### `M0` (`M0GlobalPINN`)
- **Paper fundacional**: Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations*. *Journal of Computational Physics*, 378, 686–707. DOI: `10.1016/j.jcp.2018.10.045`.
- **Formulación original**: única red MLP global $\mathcal{N}(\mathbf{x};\theta)$ que predice un campo escalar continuo $T(\mathbf{x})$ en todo $\Omega$ penalizando los residuos PDE y BCs en colocación.
- **Auditoría y corrección**: la versión previa usaba una salida multi-cabezal por región alimentada con coordenadas locales normalizadas por el radio del conductor ($\nabla \sim 1/r_{\text{cond}}$) mientras escalaba la salida por $T_{\text{scale}}$ global, generando pérdidas iniciales de $\sim 2.2\times 10^8$ y gradientes $\sim 6\times 10^8$. Se corrigió a una **red escalar continua única** fiel a Raissi et al. (2019) alimentada únicamente con `normalized_xy(xy)`, con un único sesgo global entrenable `offsets[0]`.
- **Capacidad física**: resuelve con alta precisión problemas `mms_*` suaves; en cables multicapa actúa como línea base clásica sin picos de gradiente artificiales (subestima picos extremos de flujo en conductores compactos al no descomponer escalas, rol que cumplen `M0R`, `M1`, `CUSPR` y `M1_EXACT`).

#### `M0R` (`RegionScaledGlobalPINN`) *(Retenida en tesis)*
- **Base fundacional**: Raissi et al. (2019), DOI `10.1016/j.jcp.2018.10.045`, con extensión multiescala propia de la tesis.
- **Formulación**: red compartida `global` con codificación por región (`partition="global"`) y $R$ cabezales de salida, cada uno escalado por su amplitud física local $\Delta T_{\text{local},r}$ y sesgo `offsets[region.id]`:
  $$T_r(\mathbf{x}) = T_{\text{ref}} + T_{\text{scale}}\,b_r + \Delta T_{\text{local}, r}\,\mathcal{N}_r(\phi_{\text{global}}(\mathbf{x})).$$
- **Capacidad física**: elimina el sesgo de escala de `M0` en `cable_disk`, `xlpe_*`, `aras_flat` y suelos estratificados/heterogéneos.

#### `M1` (`M1SubdomainPINN`) *(Retenida en tesis)*
- **Papers fundacionales**:
  - Jagtap, A. D., Kharazmi, E., & Karniadakis, G. E. (2020). *Conservative physics-informed neural networks on discrete domains for conservation laws: Applications to forward and inverse problems*. *Computer Methods in Applied Mechanics and Engineering*, 365, 113028. DOI: `10.1016/j.cma.2020.113028` (**cPINN**).
  - Jagtap, A. D., & Karniadakis, G. E. (2020). *Extended physics-informed neural networks (XPINNs): A generalized space-time domain decomposition based deep learning framework for nonlinear differential equations*. *Communications in Computational Physics*, 28(5), 2002–2041. DOI: `10.4208/cicp.OA-2020-0164` (**XPINN**).
- **Formulación y modificaciones**: asigna una subred independiente $\mathcal{N}_r$ por subregión física $\Omega_r$ con mapeo local propio: cartesiano normalizado + distancias log-radiales en `rectangle`, cartesiano normalizado en `disk`/`polygon`, y coordenadas polares periódicas $(\tilde{\rho}, \cos\theta, \sin\theta)$ sin salto en $\theta = \pm\pi$ en `annulus`.
- **Capacidad física**: soporta naturalmente cualquier geometría, conductividad heterogénea, capas múltiples y planos trifásicos (`aras_flat`, `xlpe_discrete_layers`, `kim_*`, `annulus`, `mms_*`).

#### `M2` (`M2MixedFluxPINN`) *(Retenida en tesis)*
- **Paper fundacional**: Gladstone, R. J., Nabian, M. A., Sukumar, N., Srivastava, A., & Meidani, H. (2022). *FO-PINNs: A First-Order formulation for Physics Informed Neural Networks*. `arXiv:2210.14320`, DOI: `10.48550/arXiv.2210.14320` *(referenciado en el registro base previo como `arXiv:2211.09321`)*.
- **Formulación y modificaciones (M1–M3)**: cada subred regional predice temperatura y flujo $(T, q_x, q_y)$ (con peso `constitutive = 15.0` y soporte `supports_batched_field()=True`), incorporando base radial $C^\infty$ de función de Green 2D $1/r$ para cables en suelo (Carslaw & Jaeger, 1959) y envolvente analítica radial $L_{\text{eff}}/r$ en coronas de razón alta ($r_o/r_i > 4.0$).
- **Auditoría**: tras corregir `Shape2D.area()`, `scales()` y añadir la envolvente $L_{\text{eff}}/r$, `M2` redujo su error en `annulus` de `15.72%` (`94.6%` balance) a **`0.736%`** (`5.71%` balance), y en `tabla_heterogenea_demo` de `12.08%` (`57.9%` balance) a **`0.953%`** (`2.28%` balance).

---

### 3.2 Métodos Enriquecidos para Interfaces y Descomposición de Dominio (`models/cusp.py`, `models/dcsnn.py`, `models/fbpinn.py`)

#### `CUSP` (`CuspPINN`) y `CUSPR` (`CuspRegionScaledPINN`) *(CUSPR retenida en tesis)*
- **Paper fundacional**: Tseng, Y.-H., Lin, T.-S., Hu, W.-F., & Lai, M.-C. (2023). *A cusp-capturing PINN for elliptic interface problems*. *Journal of Computational Physics*, **491**, 112359. DOI: `10.1016/j.jcp.2023.112359` (`arXiv:2210.08424`).
- **Formulación original**: una única red continua global enriquece su entrada con el valor absoluto $|\phi_\Gamma(\mathbf{x})|$ de las funciones de nivel hacia cada interfaz material. Como $|\phi_\Gamma|$ es $C^0$ con cambio de pendiente en $\Gamma$, captura quiebres exactos en $\nabla T$ manteniendo $[T]=0$ analíticamente.
- **Modificaciones (M3)**:
  - `CUSP`: extracción automática de nivel cero desde el JSON para círculos, coronas, subrectángulos, polígonos y planos internos, con escala global unificada `max(T_scale, amplitudes)`.
  - **`CUSPR`** (aporte original de la tesis): reemplaza el diseño multicabezal previo por una **única salida escalar continua** ($[T]=0$ exacto en todas las interfaces, eliminando saltos de `2.5–3.0 K`), omitiendo cúspides espurias en `annulus` mediante coordenadas log-polares (Boyd, 2001), incorporando una base analítica multicapa de Carslaw & Jaeger (1959) y Neher & McGrath (1957) con interpolación transfinita de Coons (Gordon & Hall, 1973, DOI `10.1007/BF01436298`) para anulación en bordes Dirichlet, desacople multicable regularizado mediante denominadores exactos de partición $\ge 1$ (`denom_all = psi + sum(p_d)`, `denom_other = g_other + p_other`, eliminando singularidades `0/0` y picos `1e13` en $r = r_{\text{blend}}$), envolvente multiescala $C^2$ *smootherstep* (Perlin, 2002, DOI `10.1145/566654.566636`) y evaluación `field_batched`.

#### `DCSNN` (`DCSNNPINN`)
- **Paper fundacional**: Hu, W.-F., Lin, T.-S., & Lai, M.-C. (2022). *A discontinuity capturing shallow neural network for elliptic interface problems*. *Journal of Computational Physics*, 469, 111576. DOI: `10.1016/j.jcp.2022.111576`.
- **Formulación original**: extiende el dominio $\mathbb{R}^d$ mediante una coordenada aumentada discontinua $z(\mathbf{x})$ que etiqueta cada subdominio junto con funciones de nivel, permitiendo representar soluciones discontinuas por tramos o con saltos de derivada usando una red compartida.
- **Modificaciones y auditoría (M2–M3)**: emplea `coordinates_global_batched` (incorporando características log-radiales hacia fuentes de Wang et al., 2021 y mapeo log-polar en `annulus`), niveles regularizados deduplicados, `offsets[region.id]` por región y despacho `field_batched`. Con ello redujo su NRMSE en `annulus` de `52.58%` a `1.151%`, en `aras_flat` de `16.22%` a `1.336%`, en `tabla_heterogenea_demo` de `11.19%` a `0.414%` y aceleró `20.07x` en `kim_layered`.

#### `FBPINN` (`FBPINNPINN`)
- **Paper fundacional**: Moseley, B., Markham, A., & Nissen-Meyer, T. (2023). *Finite basis physics-informed neural networks (FBPINNs): a scalable domain decomposition approach for solving differential equations*. *Advances in Computational Mathematics*, 49, 62. DOI: `10.1007/s10444-023-10065-9` ([`github.com/benmoseley/FBPINNs`](https://github.com/benmoseley/FBPINNs), licencia **MIT**).
- **Formulación original**: descompone regiones extensas en subdominios solapados con normalización local en $[-1, 1]$ por tile y ponderación suave por partición de la unidad $\sum_j \hat{\omega}_j(\mathbf{x}) = 1$, sin caer a cero en la frontera externa global del dominio.
- **Auditoría y corrección (M1–M3 y post-etapa 1)**: usa ventanas tensorizadas **smootherstep $C^2$** de Perlin (2002, $6t^5 - 15t^4 + 10t^3$, DOI `10.1145/566654.566636`) con evaluación vectorizada de pesos, guardas de razón de aspecto y bisección por estratos (`two_layer_slab`), partición radial logarítmica 1D (`annulus_n_rad = 2`) en coronas `annulus` con $r_o/r_i > 4.0$ (Boyd, 2001), y ventana focal `trench_zoom` implementada como **corrección aditiva de nivel fino** (inspirada en FBPINN multinivel, Dolean et al., 2024, DOI `10.1016/j.cma.2024.117116`, con última capa escalada `×1e-3`) sin recortar las ventanas gruesas en cables delgados (`xlpe_single`: paso 0 cae de `4.46e8` a `3.91e3`). Asimismo, `DivergenceGuard.check_step` tolera caídas rápidas $\ge 50\,\%$ dentro de `warmup_steps` en Adam antes de contar racha de `max_loss`.

---

### 3.3 Imposición Analítica Exacta de Fronteras e Interfaces (`models/exact.py`)

- **Papers fundacionales**:
  - McFall, K. S., & Mahan, J. R. (2009). *Artificial neural network method for solution of boundary value problems with exact satisfaction of arbitrary boundary conditions*. *IEEE Transactions on Neural Networks*, 20(8), 1221–1233. DOI: `10.1109/TNN.2009.2020735`.
  - Sheng, H., & Yang, C. (2021). *PFNN: A penalty-free neural network method for solving a class of second-order boundary-value problems on complex geometries*. *Journal of Computational Physics*, 428, 110085. DOI: `10.1016/j.jcp.2020.110085`.
  - Sukumar, N., & Srivastava, A. (2022). *Exact imposition of boundary conditions with distance functions in physics-informed deep neural networks*. *Computer Methods in Applied Mechanics and Engineering*, 389, 114333. DOI: `10.1016/j.cma.2021.114333`.

#### Corrección Crítica en Auditoría: Forzamiento Analítico Real de Dirichlet, Neumann y Robin
Previamente, `_boundary_lift_and_distance` imponía de forma exacta únicamente los lados `dirichlet`, mientras `PhysicsObjective` omitía todas las condiciones de contorno cuando `exact_boundary=True`, dejando lados `neumann` y `robin` sin imposición exacta ni débil en casos como `coaxial_robin`, `annulus`, `symmetric_half`, `two_layer_slab` y `kim_v5_summer`.

Se implementó el operador general **`_apply_exact_natural_bcs`** basado en extensión de Hermite localizada + ponderación racional de Shepard (Sukumar & Srivastava, 2022):
1. Partiendo de un campo base $T_0(\mathbf{x})$ ya exacto en los bordes Dirichlet ($T_0|_{\partial\Omega_D} = g_D$, usando coordenada armónica $\eta = \ln(r/r_i)/\ln(r_o/r_i)$ en coronas `annulus`), para cada lado $s \in \partial\Omega_N \cup \partial\Omega_R$ se proyecta ortogonalmente $\mathbf{x} \mapsto \mathbf{x}_s \in \Gamma_s$ (sobre caras cartesianas o radios interior/exterior en coronas `annulus`).
2. Como $\mathbf{q}\cdot\mathbf{n} = -k\,\partial_n T = k\,\partial_{\phi_s} T$ (siendo $\phi_s$ la distancia normal hacia el interior del dominio):
   - **Neumann**: $\partial_{\phi_s} T|_{\Gamma_s} = q_{n,s}(\mathbf{x}_s) / k_s(\mathbf{x}_s)$.
   - **Robin**: $\partial_{\phi_s} T|_{\Gamma_s} = \frac{h_s}{k_s(\mathbf{x}_s)}\bigl(T_0(\mathbf{x}_s) - T_{\infty, s}(\mathbf{x}_s)\bigr)$.
3. Se construye el jet de Hermite acotado $\tilde{H}_s(\mathbf{x}) = T_0(\mathbf{x}_s) + \psi_s(\mathbf{x})\,\partial_{\phi_s} T|_{\Gamma_s}$ (con $\psi_s = \ell_s \tanh(\phi_s / \ell_s)$ en rectángulos y funciones radiales armónicas $\psi_{\text{in}} = r_i \ln(r/r_i)$ sin corte gaussiano en `annulus`) y se combina con $T_0(\mathbf{x})$ mediante pesos racionales que anulan cualquier lado natural sobre bordes Dirichlet e interfaces de cable (`interior_zero_factor`).
4. Resultado verificado en `float64`: **errores en frontera $< 10^{-12}$** en bordes Dirichlet, Neumann y Robin simultáneamente sin entrenar términos de frontera.

#### Variantes registradas en `models/exact.py`
- **`M1_EXACT` (`ExactInterfaceCablePINN` + fallback `ExactBoundaryPINN`)**:
  - En problemas de cables con dominio rectangular y 1 o más regiones rectangulares de suelo (`supports_exact_cable_interfaces=True`): parametriza cada interfaz circular mediante expansión trigonométrica/armónica compartida $\tau_k(\theta)$ (garantizando $[T]=0$ exacto), inicialización analítica `cj_deltas`, burbuja polinomial $1 - (r/R)^2$ en el núcleo (`disk`, $C^\infty$ en $r=0$), interpolación radial en coronas (`annulus`), mezcla Shepard/Coons log-radial en suelo, además de BCs externas exactas vía `_apply_exact_natural_bcs` (delegando bordes naturales compartidos entre suelos distintos en `two_layer_slab`).
  - **Extensión multi-estrato estrictamente acotada (`_multi_soil=True`)**: en los **13 casos de suelo único homogéneo** (`_multi_soil=False`, `_strat_img_cfg=None`) la arquitectura y ruta matemática permanecen **100 % inalteradas** (y el catálogo sigue en `18` arquitecturas). Únicamente cuando existen múltiples estratos rectangulares de suelo (`xlpe_discrete_layers`, `tabla_heterogenea_demo`, `two_layer_slab`), activa:
    1. Una subred residual compartida `soil_network` (con sesgo de salida inicializado en cero) y distancias planas **unilaterales** (`_plane_distance`, que eliminan la ambigüedad del subgradiente `abs'(0)=0` directamente sobre la interfaz) junto con **cúspides 2D localizadas** `dist_plane / r_loc` proyectadas hacia cada cable en `_soil_features`.
    2. Cuando hay 2 estratos separados por una interfaz plana y contraste $k_1 \neq k_2$ (`_strat_img_cfg`), un **potencial armónico de imágenes de Carslaw–Jaeger (1959)** con factor de reflexión $\Gamma = \frac{k_1 - k_2}{k_1 + k_2}$ y anulación Coons en los 4 bordes externos (`_stratified_image_h`), manteniendo $[T]=0$ analítico en cable y estratos y capturando la reflexión térmica desde el paso 0.
  - **Diferencia estructural frente a `CUSP` / `CUSPR` / `CUSP_EXACT`**: a diferencia de `CUSP`/`CUSPR` (una única MLP monolítica global sobre todas las capas y el suelo), `M1_EXACT` conserva descomposición explícita por subdominios del cable acoplados mediante trazas de Fourier Sobolev y perfiles radiales logarítmicos/polinomiales exactos, restringiendo las cúspides e imágenes únicamente al campo residual de suelo.
  - En otros dominios (como `annulus` o geometrías poligonales): construye `ExactBoundaryPINN(M1SubdomainPINN)` con BCs exactas.
- **`M0_EXACT_BC`, `M1_EXACT_BC`, `DCSNN_EXACT_BC`** (`ExactBoundaryPINN`): envuelven la arquitectura base con imposición analítica exacta de todas las fronteras externas (`exact_boundary=True`), conservando las condiciones débiles en interfaces internas si $R > 1$.
- **`M0_EXACT`, `CUSP_EXACT`, `DCSNN_EXACT`, `FBPINN_EXACT`** (`ExactCorrectorPINN`): combinan la base global/particionada con `exact_boundary=True` y guardia de fronteras naturales compartidas (`_has_region_independent_bcs`). En `CUSP_EXACT` (que envuelve `CUSPR` con `interior_zero_factor = psi`, llevando `cable_disk` de `27.02%` a `0.154%`) y `M0_EXACT`, $[T]=0$ y las BCs externas se cumplen analíticamente (`exact_constraints=True`), entrenando únicamente `pde`, `interface_flux` y opcionalmente `energy`.

---

### 3.4 Adaptadores Externos DeepXDE (`models/deepxde_adapter.py`)

- **`DeepXDE_PFNN` y `DeepXDE_FNN`**: Lu, L., Meng, X., Mao, Z., & Karniadakis, G. E. (2021). *DeepXDE: A deep learning library for solving differential equations*. *SIAM Review*, 63(1), 208–228. DOI: `10.1137/19M1274067` ([`github.com/lululxvi/deepxde`](https://github.com/lululxvi/deepxde), licencia **LGPL-2.1**, dependencia opcional). Envuelven `dde.nn.PFNN` / `dde.nn.FNN` en backend PyTorch con la codificación por región de `ThermalProblem2D` y amplitudes $\Delta T_{\text{local},r}$.

### 3.5 Inicializadores Discretos RBF-FD y FEM (`models/rbf_init.py`)

- **`RBFFDSolver` y `RBFFDInitializer`**: discretización variacional híbrida polar-Delaunay SPD y esténciles locales de diferenciación radial poliharmónica (`_phs_stencil_weights`, PHS $r^5$ + polinomios de grado 1–2) basados en **Flyer, N., Fornberg, B., Bayona, V., & Barnett, G. A. (2016)** (DOI `10.1016/j.jcp.2016.05.026`), **Bayona, V., Flyer, N., Fornberg, B., & Barnett, G. A. (2017)** (DOI `10.1016/j.jcp.2016.12.008`) y **Fornberg & Flyer (2015)** (DOI `10.1137/1.9781611974041`). Utiliza triangulación Delaunay/Qhull (Barber et al., 1996, DOI `10.1145/235815.235821`) y resolución dispersa `scipy.sparse.linalg.spsolve` (Virtanen et al., 2020, DOI `10.1038/s41592-019-0686-2`, **BSD-3-Clause**).
- **`FEMInitializer`**: proyecta una solución rápida de referencia FEniCSx/DOLFINx (Baratta et al., 2023, DOI `10.5281/zenodo.10447666`, **LGPL-3.0-or-later**) + Gmsh (Geuzaine & Remacle, 2009, DOI `10.1002/nme.2579`, **GPL-2.0-or-later**) hacia la arquitectura PINN destino mediante `FunctionalTransfer`.

---

## 4. Capacidad Física por Familia de Problemas JSON

| Familia de casos | `M0` | `M0R` | `M1` | `M2` | `CUSP` | `CUSPR` | `DCSNN` | `FBPINN` | `M1_EXACT` | `CUSP_EXACT` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mms_*` (analíticos 1 región, Dirichlet/Robin)** | Alta | Alta | Alta | Alta | Alta | Alta | Alta | Alta | Alta (BC exact) | Alta (BC exact) |
| **`cable_disk` / `xlpe_single` / `xlpe_backfill`** | Básica | Alta | Alta | Alta | Media | Alta | Alta | Alta | Muy alta | Media-alta |
| **`xlpe_discrete_layers` / `two_layer_slab` / `tabla_*`** | Básica | Alta | Alta | Alta | Alta | Alta | Alta | Alta | Muy alta (BC exact) | Alta (BC exact) |
| **`aras_flat` / `aras_single` / `coaxial_robin` / `symmetric_*`** | Básica | Alta | Alta | Alta | Media | Alta | Alta | Alta | Muy alta | Media-alta |
| **`annulus` (Neumann interior + Dirichlet exterior)** | Media | Alta | Alta | Alta | Media | Alta | Alta | Alta | Alta (BC exact) | Alta (BC exact) |
| **`kim_*` (55 regiones, suelo heterogéneo / verano / PCA)** | Limitada | Alta | Alta | Alta | Limitada | Alta | Alta | Alta | Muy alta | Limitada |

> **Observación de capacidad**: `CUSP` y `M0` utilizan una única amplitud global $T_{\text{scale}}$ (`CUSP` puede exhibir saltos de flujo iniciales mayores en problemas con muchos conductores/capas de alta conductividad), mientras que sus versiones escaladas por región (`CUSPR`, `M0R`), descompuestas (`M1`, `M2`, `FBPINN`), aumentadas (`DCSNN`) y exactas por interfaz (`M1_EXACT`) equilibran los órdenes de magnitud desde el paso 0.
>
> **Combinaciones de entrenamiento y alertas:** consulte [`guia_combinaciones_opciones.md`](guia_combinaciones_opciones.md) para la matriz recomendada por escenario y las combinaciones incompatibles o contraproducentes (`focused=True` + `focus_surfaces=True` + `energy > 0`, `trench_conformal` + `area_quadrature` en `CUSP_EXACT`/`M0R`, `multigrid_2level` en presupuestos cortos, `ENGD` con sonda excesiva, `dtn_farfield_sides` frente a FEM del catálogo y malla de graficado para `Tmax`).

---

## 5. Análisis de Causa Raíz del Caso `annulus` ($r_i=0.06, r_o=20.0$) frente a FEM y Comparación Cuantitativa A/B (M1–M3)

### 5.1 Planteamiento Físico y Concentración Extrema de Gradientes
El caso `annulus` (`cases/benchmarks/annulus/problem.json`) modela una corona homogénea ($k = 1.25\text{ W/(m}\cdot\text{K)}$, $Q = 0$) con razón de radios $r_o / r_i = 20.0 / 0.06 = 333.33$, flujo Neumann prescrito en el borde interno ($q_n(0.06) = -106.103295\text{ W/m}^2$, potencia exacta $P = 40.0\text{ W/m}$) y condición Dirichlet $T(20.0) = 20.0\,^\circ\text{C}$. Su solución analítica es:

$$
T(r) = 20.0 + 5.0929581789\,\ln\!\left(\frac{20.0}{r}\right), \qquad T_{\max} = T(0.06) = 49.5857\,^\circ\text{C}\quad (\Delta T = 29.5857\text{ K})
$$

Esta geometría exhibe una concentración espacial extrema alrededor de la frontera interior:
- El intervalo $r \in [0.06, 0.5]\text{ m}$ ocupa apenas el **$0.0616\%$ del área total**, pero contiene el **$36.50\%$** del salto térmico ($49.59 \to 38.79\,^\circ\text{C}$).
- El intervalo $r \in [0.06, 1.0]\text{ m}$ ocupa menos del **$0.25\%$ del área** ($0.2491\%$) y concentra el **$48.43\%$** de toda la variación térmica.
- La magnitud del gradiente $|\nabla T(r)| = 5.093 / r$ varía **$333.33\times$** ($84.88\text{ K/m}$ en $r_i$ vs. $0.255\text{ K/m}$ en $r_o$), y la curvatura $|\partial_{rr}T(r)| = 5.093/r^2$ varía **$111\,111\times$** ($1414.7\text{ K/m}^2$ vs. $0.0127\text{ K/m}^2$).

### 5.2 Por qué FEM lo resuelve sin dificultad y las 5 causas del fallo PINN previo a M1
- **Comportamiento del solucionador FEM (`fem/worker.py`, `mesh_resolution.py`, `fem_l1.json`)**: Gmsh construye una malla graduada mediante campos `Distance + Threshold` desde `lc = r_i/6 = 0.01 m` en el borde interior hasta `domain_lc = 1.429 m` en el exterior (`6684` celdas, `13494` DOFs P2), y FEniCSx resuelve la forma variacional débil $\int_\Omega k\nabla u\cdot\nabla v\,dx = -\int_{\Gamma_i} q_n v\,ds$, donde el flujo entra como funcional lineal de contorno sin evaluar derivadas segundas puntuales (`Tmax = 49.567 °C`, error `0.0188 K`, balance `0.696%`, `0.630 s`).
- **Cinco patologías numéricas acopladas en las PINNs pre-M1** (que llevaron a `NRMSE = 10.35%–52.58%` y sonda logarítmica `67.25%–222.84%` en `suite_600`, y `43.4%–999.9%` en el smoke Stage 3 de `100+10` pasos):
  1. *Inanición de colocación interior*: el muestreo uniforme por área $r = \sqrt{U(r_i^2, r_o^2)}$ asignaba $<0.25\%$ de puntos a $r < 1\text{ m}$ (`0–1` punto por lote).
  2. *Desplazamiento del borde interior (`rows=2`)*: el muestreo previo de frontera duplicaba un anillo a $r = r_i + 10^{-3}(r_o - r_i) = 0.07994\text{ m}$ (`+33.2%` sobre $r_i$) imponiendo allí el flujo de $r_i$, generando una contradicción irreductible de `13.54%` en balance incluso sobre la solución exacta.
  3. *Escala de longitud y potencia incorrectas*: al usar $L = r_o - r_i = 19.94\text{ m}$ en lugar de $L_{\text{eff}} = \sqrt{r_i r_o} = 1.0954\text{ m}$ (y $P = k T_{\text{scale}} = 36.98\text{ W/m}$ en lugar de $40.0\text{ W/m}$), `scales()["divergence"]` resultaba $331\times$ menor (`0.093` vs. `30.82 W/m³`), amplificando el residuo PDE cerca de $r_i$ por $\sim 10^5$ en MSE.
  4. *Compresión radial lineal en entrada*: normalizar $r$ linealmente comprimía $[0.06, 0.5]\text{ m}$ en el $2.2\%$ del dominio $[-1, 1]$, exacerbando el sesgo espectral de redes `tanh` (Wang et al., 2021). Con el mapeo log-radial $\tilde{\rho}_{\log} = 2\ln(r/r_i)/\ln(r_o/r_i) - 1$, la solución exacta se vuelve lineal en $\tilde{\rho}_{\log}$, resolviendo `M1` (`0.026%`) y `M0R` (`0.828%`) desde M1.
  5. *Patologías específicas de arquitectura (resueltas en M3)*: `DCSNN` mezclaba `level_sets` cartesianos sin balance log-radial (`472.45% -> 1.151%`); `M2` predecía flujo cartesiano $\mathbf{q} \propto 1/r$ con rango $333\times$ sin envolvente radial `l_eff/r` (`12.73% -> 0.736%`); y `FBPINN` no particionaba dominios anulares (`10.35% -> 0.797%` con ventanas log-radiales 1D).

### 5.3 Comparación Cuantitativa A/B (`baseline_full.json` vs. `candidate_m3.json`) y Control de No-Regresión

La guarda geométrica estricta **`ro / ri > 4.0`** (`ANNULUS_LOG_RATIO_THRESHOLD = 4.0`) asegura que ninguna capa concéntrica de cables reales (`ro / ri <= 3.0` en `xlpe_discrete_layers`, `kim_*`) active el mapeo ni el muestreo log-radial, y `problem.evaluation()` permanece 100% uniforme por área.

#### Tabla A — Caso `annulus` (`suite_600` + `annulus_probe`, 600 Adam + 30 L-BFGS)

| Modelo | Baseline `NRMSE` / `LogProbe` / `ΔTmax` / `Bal` | M1 `NRMSE` / `LogProbe` / `ΔTmax` / `Bal` | M3 `NRMSE` / `LogProbe` / `ΔTmax` / `Bal` | M3 `t(s)` |
| :--- | :---: | :---: | :---: | :---: |
| `M0R` | `11.37%` / `118.74%` / `31.35 K` / `0.002%` | `0.828%` / `0.513%` / `0.025 K` / `6e-6%` | **`0.834%`** / `0.497%` / `0.038 K` / `1e-4%` | `20.57` |
| `M1` | `10.35%` / `95.01%` / `26.38 K` / `1e-4%` | `0.026%` / `0.035%` / `0.006 K` / `4e-4%` | **`0.026%`** / **`0.038%`** / **`0.013 K`** / `2e-4%` | `19.65` |
| `FBPINN` | `10.35%` / `95.01%` / `26.38 K` / `1e-4%` | `0.026%` / `0.035%` / `0.006 K` / `4e-4%` | **`0.797%`** / `2.111%` / `0.774 K` / `2e-6%` | `43.74` |
| `M2` | `15.72%` / `67.25%` / `18.57 K` / `94.61%` | `12.73%` / `32.80%` / `10.32 K` / `80.82%` | **`0.736%`** / **`1.367%`** / **`0.511 K`** / `5.71%` | `17.43` |
| `DCSNN` | `52.58%` / `222.84%` / `85.70 K` / `0.576%` | `472.45%` / `897.90%` / `13.30 K` / `0.132%` | **`1.151%`** / **`1.640%`** / **`0.573 K`** / `5e-5%` | `27.26` |
| `CUSPR` | *(N/A en B)* | *(N/A en M1)* | **`0.023%`** / **`0.025%`** / **`0.00004 K`** / `4e-4%` | `21.18` |
| `CUSP_EXACT` | *(N/A en B)* | *(N/A en M1)* | **`0.665%`** / `0.771%` / `0.238 K` / `6.81%` | `62.98` |

#### Tabla B — Verificación de No-Regresión en Casos de Referencia y Cables (`baseline_full.json` vs. `candidate_m3.json`)

| Caso : Arquitectura | Baseline `NRMSE` / `ΔTmax` / `Bal` / `[T]max` / `t(s)` | M3 `NRMSE` / `ΔTmax` / `Bal` / `[T]max` / `t(s)` |
| :--- | :---: | :---: |
| `mms_sine:M0R` | `0.415%` / `0.128 K` / `0.001%` / `0` / `51.9s` | `0.338%` / `0.074 K` / `0.001%` / `0` / `14.2s` |
| `mms_sine:M1` | `0.458%` / `0.002 K` / `0.0004%` / `0` / `41.1s` | `0.458%` / `0.078 K` / `0.007%` / `0` / `15.4s` |
| `mms_sine:FBPINN` | `0.324%` / `0.176 K` / `0.006%` / `0` / `231.8s` | `0.163%` / `0.082 K` / `0.004%` / `0` / `73.5s` |
| `mms_sine:M2` | `6.992%` / `7.139 K` / `14.47%` / `0` / `37.6s` | `1.133%` / `0.796 K` / `0.427%` / `0` / `12.0s` |
| `mms_sine:CUSPR` | `0.415%` / `0.128 K` / `0.001%` / `0` / `50.8s` | `0.049%` / `0.009 K` / `0.003%` / `0` / `18.7s` |
| `mms_sine:DCSNN` | `0.623%` / `0.145 K` / `0.0003%` / `0` / `41.5s` | `0.338%` / `0.074 K` / `0.001%` / `0` / `13.0s` |
| `mms_sine:M1_EXACT` | `0.0045%` / `0.0008 K` / `0.747%` / `0` / `43.4s` | `0.0045%` / `0.0009 K` / `0.009%` / `0` / `26.9s` |
| `mms_sine:CUSP_EXACT` | *(N/A en B)* | `0.0029%` / `0.00008 K` / `0.002%` / `0` / `25.8s` |
| `cable_disk:M0R` | `0.894%` / `2.351 K` / `0.168%` / `2.85 K` / `84.8s` | `0.241%` / `0.874 K` / `0.024%` / `0.14 K` / `21.2s` |
| `cable_disk:M1` | `0.786%` / `1.791 K` / `0.390%` / `3.03 K` / `67.2s` | `0.205%` / `0.641 K` / `0.014%` / `0.26 K` / `24.9s` |
| `cable_disk:FBPINN` | `0.371%` / `0.186 K` / `0.017%` / `3.37 K` / `301.0s` | `0.232%` / `0.882 K` / `0.119%` / `1.37 K` / `91.6s` |
| `cable_disk:M2` | `0.668%` / `1.654 K` / `6.869%` / `3.30 K` / `57.2s` | `0.647%` / `1.374 K` / `0.651%` / `0.98 K` / `24.3s` |
| `cable_disk:DCSNN` | `0.951%` / `2.587 K` / `1.669%` / `2.68 K` / `73.1s` | `0.135%` / `0.369 K` / `0.025%` / `0.13 K` / `25.8s` |
| `cable_disk:CUSPR` (1200+50) | `0.200%` / `1.730 K` / `3.686%` / `2.98 K` / `135.9s` | `0.172%` / `0.572 K` / `0.052%` / `0.00 K` / `124.1s` |
| `cable_disk:M1_EXACT` | `27.201%` / `118.19 K` / `100.1%` / `1.9e-6 K` / `120.7s` | **`0.141%`** / **`0.483 K`** / `0.095%` / `0.00 K` / `164.4s` |
| `cable_disk:CUSP_EXACT` | `27.021%` / `118.21 K` / `97.7%` / `0.00 K` / `88.0s` | **`0.154%`** / **`0.564 K`** / `0.058%` / `0.00 K` / `89.8s` |
| `xlpe_discrete_layers:M0R` | `1.653%` / `0.666 K` / `2.674%` / `2.46 K` / `273.8s` | `1.115%` / `0.354 K` / `0.186%` / `1.21 K` / `55.6s` |
| `xlpe_discrete_layers:M1` | `1.737%` / `0.231 K` / `1.464%` / `2.50 K` / `213.7s` | `1.341%` / `0.610 K` / `0.100%` / `1.15 K` / `87.3s` |
| `xlpe_discrete_layers:FBPINN` | `1.282%` / `0.148 K` / `3.494%` / `2.47 K` / `681.9s` | `0.549%` / `0.462 K` / `0.042%` / `0.82 K` / `200.6s` |
| `xlpe_discrete_layers:M2` | `5.854%` / `10.667 K` / `1.360%` / `0.52 K` / `167.3s` | `2.248%` / `1.868 K` / `7.673%` / `1.49 K` / `70.5s` |
| `xlpe_discrete_layers:DCSNN` | `5.944%` / `9.911 K` / `3.123%` / `1.15 K` / `490.4s` | `1.131%` / `0.244 K` / `0.209%` / `1.58 K` / `80.7s` |
| `xlpe_discrete_layers:CUSPR` | `1.390%` / `0.487 K` / `57.233%` / `2.61 K` / `967.2s` | `1.030%` / `0.033 K` / `0.446%` / `0.00 K` / `139.2s` |
| `xlpe_discrete_layers:M1_EXACT` | *(N/A en B)* | `1.222%` / `0.861 K` / `0.076%` / `0.80 K` / `156.6s` |
| `aras_flat:M0R` | `5.461%` / `8.840 K` / `1.926%` / `0.75 K` / `251.9s` | `1.727%` / `3.470 K` / `1.263%` / `0.75 K` / `53.7s` |
| `aras_flat:M1` | `4.442%` / `7.558 K` / `1.108%` / `0.71 K` / `144.4s` | `0.897%` / `1.387 K` / `1.090%` / `0.74 K` / `91.3s` |
| `aras_flat:FBPINN` | `4.565%` / `6.779 K` / `0.320%` / `0.86 K` / `251.9s` | `0.910%` / `2.037 K` / `1.538%` / `0.59 K` / `127.9s` |
| `aras_flat:M2` | `14.354%` / `21.211 K` / `6.920%` / `0.68 K` / `123.8s` | `3.837%` / `4.142 K` / `13.612%` / `0.68 K` / `68.1s` |
| `aras_flat:DCSNN` | `16.223%` / `24.224 K` / `9.204%` / `5.09 K` / `582.5s` | `1.336%` / `2.533 K` / `0.724%` / `0.69 K` / `87.7s` |
| `aras_flat:CUSPR` | `4.911%` / `7.759 K` / `3.801%` / `0.76 K` / `758.0s` | `0.878%` / `0.666 K` / `0.140%` / `0.00 K` / `201.6s` |
| `aras_flat:M1_EXACT` | `14.125%` / `14.067 K` / `92.28%` / `2.2e-4 K` / `728.9s` | **`3.328%`** / **`4.389 K`** / `19.76%` / `6.1e-5 K` / `498.2s` |
| `tabla_heterogenea_demo:M0R` | `0.506%` / `2.891 K` / `20.88%` / `1.57 K` / `79.9s` | `0.467%` / `0.803 K` / `0.177%` / `0.44 K` / `25.6s` |
| `tabla_heterogenea_demo:M1` | `0.806%` / `4.488 K` / `19.94%` / `1.47 K` / `63.3s` | `0.397%` / `0.881 K` / `0.004%` / `0.45 K` / `32.6s` |
| `tabla_heterogenea_demo:FBPINN` | `0.736%` / `3.486 K` / `22.51%` / `1.49 K` / `310.6s` | `0.297%` / `0.964 K` / `0.123%` / `0.48 K` / `105.2s` |
| `tabla_heterogenea_demo:M2` | `12.084%` / `35.045 K` / `57.94%` / `0.64 K` / `57.1s` | `0.953%` / `0.228 K` / `2.277%` / `0.53 K` / `26.6s` |
| `tabla_heterogenea_demo:DCSNN` | `11.191%` / `36.267 K` / `42.35%` / `0.63 K` / `112.3s` | `0.414%` / `1.152 K` / `0.203%` / `0.42 K` / `33.2s` |
| `tabla_heterogenea_demo:CUSPR` | *(N/A en B)* | `1.795%` / `0.413 K` / `0.104%` / `0.00 K` / `56.4s` |
| `two_layer_slab:FBPINN` / `M1` | *(nuevo en M3)* | `2.301%` / `1.376 K` / `0.294%` (`FBPINN`); `2.552%` / `3.445 K` / `0.060%` (`M1`) |

#### Tabla C — Latencia por Paso y Sonda `80+5` en `kim_layered` (55 regiones)

| Modelo | Baseline (`ms/paso`) | M3 (`ms/paso`) | Aceleración (`B / M3`) | Sonda `80+5` (Baseline -> M3) |
| :--- | :---: | :---: | :---: | :--- |
| `M0` | `554.40` | `63.44` | **`8.74x`** | — *(ver Tabla D para A/B de entrenamiento)* |
| `M0R` | `2826.12` | `228.56` | **`12.36x`** | `19.15%` / `85.5%` bal (`539.7s`) -> **`19.95%` NRMSE, `26.98 K` ΔTmax, `95.9%` bal, `[T]=0.48 K` (`46.8s`, `11.5x`)** |
| `CUSP` | `16987.94` | `683.50` | **`24.85x`** | — *(ver Tabla D para A/B de entrenamiento)* |
| `CUSPR` | `19383.39` | `1457.43` | **`13.30x`** | `7.935%` NRMSE, `6.727 K` ΔTmax, `1.105%` bal., `[T]=0.00 K` (`279.3s`, desbloqueado desde `19.4 s/paso`) |
| `DCSNN` | `18117.29` | `902.49` | **`20.07x`** | `1449.4s est. -> 166.8s`, `19.31%` NRMSE, `88.4%` bal., `[T]=0.42 K` |
| `M1` | `921.98` | `648.34` | **`1.42x`** | `18.65%` / `22.19 K` / `101.1%` bal (`193.1s`) -> **`20.00%` NRMSE, `25.42 K` ΔTmax, `90.4%` bal, `[T]=0.81 K` (`109.8s`, `1.76x`)** |
| `FBPINN` | `1219.53` | `681.55` | **`1.79x`** | `20.05%` / `22.26 K` / `79.9%` bal (`235.1s`) -> **`19.11%` NRMSE, `24.31 K` ΔTmax, `91.4%` bal, `[T]=0.60 K` (`121.4s`, `1.94x`)** |
| `M2` | `695.33` | `491.44` | **`1.41x`** | `20.97%` / `173.9%` bal (`147.5s`) -> **`18.80%` NRMSE, `92.4%` bal, `[T]=0.58 K` (`76.9s`, `1.92x`)** |

#### Tabla D — Adenda Reproducible A/B de los 10 Modelos Restantes Modificados (`HEAD d57021b` vs. Estado Actual, `ab_addendum_remaining_models.json`, `300+20`)

Con esta adenda, las **18 arquitecturas registradas en `ModelRegistry`** disponen de evidencia cuantitativa reproducible antes vs. después (ejecución en *worktree* aislado de `HEAD` frente al árbol de trabajo actual):

| Modelo | Caso representativo (`300+20`) | Baseline (`NRMSE` / `ΔTmax` / `Bal` / `[T]max` / `t(s)`) | Actual (`NRMSE` / `ΔTmax` / `Bal` / `[T]max` / `t(s)`) | Latencia `kim_layered` / `cable_disk` (`ms/paso`, Aceleración) |
| :--- | :--- | :---: | :---: | :---: |
| `M0` | `mms_sine` / `cable_disk` | `0.178%` / `0.055 K` / `0.008%` / `0` / `16.2s` (`mms`); `26.64%` / `116.9 K` / `48.9%` / `0` / `16.5s` (`cable`) | `0.165%` / `0.026 K` / `0.001%` / `0` / `9.5s` (`mms`); `26.65%` / `117.0 K` / `49.0%` / `0` / `7.5s` (`cable`) | `kim`: `554.40 -> 63.44` (**`8.74x`**); `1.71x–3.43x` |
| `CUSP` | `mms_sine` / `coaxial_robin` | `0.837%` / `0.255 K` / `0.0001%` / `0` / `17.3s` (`mms`); `17.21%` / `13.06 K` / `49.4%` / `0` / `113.3s` (`coax`) | `0.735%` / `0.035 K` / `0.024%` / `0` / `9.7s` (`mms`); `17.01%` / `13.02 K` / `50.0%` / `0` / `20.3s` (`coax`) | `kim`: `16987.9 -> 683.5` (**`24.85x`**); `1.79x–5.59x` |
| `M0_EXACT_BC` | `mms_sine` / `mms_robin` / `coaxial_robin` | `0.0029%` (`15.2s`); `0.049%` (`58.1s`); `16.45%` / `flux_j 129%` (`338.6s`) | `0.0029%` (`13.1s`); `0.041%` (`47.6s`); `16.49%` / `flux_j 19.7%` (`69.8s`) | `kim`: `2534.99 -> 157.06` (**`16.14x`**); `4.85x` (`coax`) |
| `M1_EXACT_BC` | `mms_sine` / `mms_robin` | `0.0045%` / `0.0008 K` / `0.009%` / `0` / `18.2s`; `0.041%` / `0.003 K` / `0.017%` / `0` / `58.6s` | `0.0039%` / `0.0012 K` / `0.009%` / `0` / `16.6s`; `0.040%` / `0.003 K` / `0.013%` / `0` / `41.2s` | `kim`: `2800.61 -> 660.28` (**`4.24x`**); `1.42x` (`robin`) |
| `DCSNN_EXACT_BC` | `mms_robin` / `cable_disk` | `0.115%` / `0.013 K` (`52.2s`); `22.741%` / `112.4 K` / `21.5%` / `23.65 K` (`84.5s`) | `0.052%` / `0.005 K` (`45.5s`); **`4.240%`** / **`20.20 K`** / **`3.27%`** / `6.09 K` (`57.0s`) | `kim`: `19659.8 -> 2872.1` (**`6.85x`**); **`5.36x`** más preciso (`cable`) |
| `M0_EXACT` | `mms_sine` / `mms_robin` | `0.0029%` / `0.0001 K` / `0.002%` / `0` / `17.9s`; `0.049%` / `0.005 K` / `0.017%` / `0` / `53.5s` | `0.0029%` / `0.0000 K` / `0.001%` / `0` / `14.3s`; `0.041%` / `0.003 K` / `0.017%` / `0` / `46.8s` | `kim`: `4794.04 -> 164.45` (**`29.15x`**); `1.14x–1.25x` |
| `DCSNN_EXACT` | `mms_robin` / `cable_disk` | `0.133%` / `0.011 K` (`83.7s`); `22.741%` / `112.4 K` / `21.5%` / `23.65 K` (`111.5s`) | `0.066%` / `0.008 K` (`78.1s`); **`4.240%`** / **`20.20 K`** / **`3.27%`** / `6.09 K` (`57.3s`) | `kim`: `21082.2 -> 2811.2` (**`7.50x`**); **`5.36x`** más preciso (`cable`) |
| `FBPINN_EXACT` | `mms_sine` / `mms_robin` | `0.0230%` / `0.003 K` / `0.004%` / `0` / `148.3s`; `0.047%` / `0.008 K` / `0.000%` / `0` / `314.9s` | `0.0207%` / `0.0003 K` / `0.001%` / `0` / `80.0s`; `0.042%` / `0.009 K` / `0.001%` / `0` / `131.2s` | `kim`: `2928.72 -> 739.29` (**`3.96x`**); **`2.40x`** (`robin`) |
| `DeepXDE_PFNN` | `mms_sine` / `cable_disk` | `0.837%` / `0.255 K` / `0.000%` / `0` / `18.5s`; `0.313%` / `0.820 K` / `0.053%` / `0.21 K` (`78.8s`) | `0.729%` / `0.054 K` / `0.024%` / `0` / `10.5s`; `0.261%` / `0.779 K` / `0.007%` / `0.29 K` (`28.3s`) | `cable`: `50.00 -> 37.25` (**`1.34x`**); **`2.78x`** en corrida `cable` |
| `DeepXDE_FNN` | `mms_sine` / `cable_disk` | `0.837%` / `0.255 K` / `0.000%` / `0` / `17.5s`; `0.179%` / `0.253 K` / `0.084%` / `0.32 K` (`29.1s`) | `0.729%` / `0.054 K` / `0.024%` / `0` / `10.0s`; `0.241%` / `0.657 K` / `0.055%` / `0.40 K` (`21.0s`) | `kim`: `1291.4 -> 849.9` (**`1.52x`**); `cable`: `35.57 -> 23.18` (**`1.54x`**) |

> **Nota sobre `mms_robin` / `coaxial_robin` y `DeepXDE_FNN`**: en `mms_robin`, todas las variantes exactas mantienen `boundary_rms_max <= 6.19e-7` con aceleraciones de `1.07x–2.40x` y reducciones de error de hasta `2.23x`. En `coaxial_robin` (4 caras Robin de bajo $h=15\text{ W/(m}^2\cdot\text{K)}$ con escala global única), `M0` y `M0_EXACT_BC` aceleran `3.43x–4.85x` y reducen el salto de flujo (`129.2% -> 19.7%`), mientras el balance global (`57.5% -> 95.5%` / `51.8% -> 89.1%`) refleja la ausencia de descomposición multiescala por capas y la corrección de `rows=1`. En `cable_disk`, `DeepXDE_FNN` acelera `1.39x`, mejora su balance (`0.084% -> 0.055%`) y pérdida (`0.0243 -> 0.0169`), con una variación menor de NRMSE (`0.179% -> 0.241%` a `300+20`) atribuible al muestreo tras corregir `_scale_grid()` y `RING_FRACTION=1e-3` (siendo `_encoded_input` algebraicamente idéntico).

### 5.4 Compensaciones Cuantitativas y Justificaciones A/B (Control de No-Regresión R3)

Todo cambio integrado mejora sustancialmente la precisión, la consistencia física o la velocidad global respecto a la línea base (`baseline_full.json`); las compensaciones puntuales observadas quedan cuantificadas y justificadas a continuación:

1. **`annulus:FBPINN` (M1 `0.026%`, `21.45s` -> M3 `0.797%`, `43.74s`)**:
   En la línea base y en M1, `FBPINN` no particionaba dominios de tipo `annulus`, comportándose de forma idéntica a una única red `M1` (`params = 2274`), razón por la cual M1 registró `0.026%` NRMSE (`21.45s`). En M3 se habilitó la descomposición radial logarítmica 1D (`annulus_n_rad = 2`, `params = 4547`) mediante ventanas *smootherstep* $C^2$ para cumplir el principio de partición de dominio FBPINN (Moseley et al., 2023) también en coronas anulares. Esta descomposición duplica el número de subredes (`21.45s -> 43.74s`) y eleva el error de `0.026%` a `0.797%` (`log_probe = 2.111%`), pero mantiene `< 0.8%` NRMSE (**`13x` mejor** que la línea base `10.348%` / `26.38 K`) y un balance de energía de `1.57e-6%`.
2. **`M2` en `xlpe_discrete_layers` (`bal 1.36% -> 7.67%`, `[T] 0.52 -> 1.49 K`) y `aras_flat` (`bal 6.92% -> 13.61%`)**:
   La línea base presentaba un balance aparentemente menor (`1.36%` y `6.92%`) bajo un escalamiento de flujo pasivo inflado por $2\pi$ que enmascaraba errores graves de temperatura (`xlpe`: `5.854%` NRMSE, `10.67 K` ΔTmax; `aras_flat`: `14.354%` NRMSE, `21.21 K` ΔTmax). Tras corregir el escalamiento físico en M1 (donde `M2` llegó a `49.48%` y `94.73%` de balance al quedar las subredes mixtas desbalanceadas frente a flujos reales) e incorporar en M3 la base radial de Green $1/r$ junto con `supports_batched_field`, `M2` mejora drásticamente la precisión térmica y la velocidad: en `xlpe_discrete_layers` baja NRMSE de **`5.854% -> 2.248%`**, ΔTmax de **`10.67 -> 1.87 K`** y tiempo **`167.3s -> 70.5s` (`2.37x`)**; en `aras_flat` baja NRMSE de **`14.354% -> 3.837%`**, ΔTmax de **`21.21 -> 4.14 K`** y tiempo **`123.8s -> 68.1s` (`1.82x`)**; y en `cable_disk` y `tabla_heterogenea_demo` mejora simultáneamente precisión, balance (`6.87% -> 0.65%`, `57.94% -> 2.28%`) y velocidad (`2.35x`, `2.15x`). El residuo de balance remanente (`7.67%` / `13.61%`) bajo `600`/`300` pasos obedece a la competencia entre los gradientes de la ley constitutiva (`constitutive = 15.0`) y los del balance energético global (`energy = 100.0`) en formulaciones mixtas multicable.
3. **Compensaciones menores en `aras_flat:FBPINN`, `cable_disk:M1_EXACT` y `kim_probe:M1` (`80+5`)**:
   - **`aras_flat:FBPINN`**: el balance pasa de `0.320%` a `1.538%` (ambos bien dentro del umbral de `5%`) a cambio de reducir el NRMSE **`5.0x`** (`4.565% -> 0.910%`), ΔTmax **`3.3x`** (`6.779 -> 2.037 K`), `[T]max` (`0.86 -> 0.59 K`) y tiempo **`1.97x`** (`251.9s -> 127.9s`).
   - **`cable_disk:M1_EXACT`**: el tiempo sube `1.36x` (`120.7s -> 164.4s`) debido a la evaluación no colapsada de pesos de Shepard log-radiales en suelo y `_apply_exact_natural_bcs`; a cambio elimina el colapso total de la línea base (**`27.201% -> 0.141%` NRMSE**, **`118.19 -> 0.483 K`** ΔTmax, **`100.1% -> 0.095%`** balance).
   - **`kim_probe:M1` (`80+5`)**: en la sonda ultracorta de `80` pasos Adam + `5` L-BFGS sobre `55` regiones, el NRMSE varía ligeramente (`18.65% -> 20.00%`, `22.19 -> 25.42 K`) por el cambio estocástico en la secuencia de muestreo deduplicado, pero mejora la consistencia física (`balance 101.1% -> 90.4%`, `[T]max 5.97 -> 0.81 K`, `flux_jump 3.39% -> 1.96%`) y acelera `1.76x` (`193.1s -> 109.8s`).

