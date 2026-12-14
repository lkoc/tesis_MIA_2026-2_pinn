# Fundamento Teórico de los Modelos PINN, Autores Originales y Modificaciones

## 1. Planteamiento Físico General

Todos los modelos de `PINN_V4` resuelven el problema estacionario de conducción térmica 2D en medios compuestos $\Omega = \bigcup_{r=0}^{R-1} \Omega_r \subset \mathbb{R}^2$:

$$
-\nabla \cdot \bigl( k_r(\mathbf{x}) \nabla T_r(\mathbf{x}) \bigr) = Q_r(\mathbf{x}), \qquad \mathbf{x} \in \Omega_r
$$

sujeto en la frontera externa $\partial\Omega$ a condiciones:
- **Dirichlet**: $T(\mathbf{x}) = g_D(\mathbf{x})$.
- **Neumann** (flujo prescrito respecto a la normal exterior $\mathbf{n}$): $-k(\mathbf{x})\,\nabla T(\mathbf{x})\cdot\mathbf{n} = q_n(\mathbf{x})$.
- **Robin** (convección): $-k(\mathbf{x})\,\nabla T(\mathbf{x})\cdot\mathbf{n} = h \bigl(T(\mathbf{x}) - T_\infty(\mathbf{x})\bigr)$.

Y en toda interfaz interna $\Gamma_{ij} = \partial\Omega_i \cap \partial\Omega_j$ entre materiales distintos:

$$
[T]_{\Gamma_{ij}} = T_i - T_j = 0, \qquad [q_n]_{\Gamma_{ij}} = (-k_i \nabla T_i + k_j \nabla T_j)\cdot\mathbf{n} = 0
$$

> **Acoplamiento obligatorio de flujo en interfaz (`interface_flux`) y auditoría unilateral**: `PhysicsObjective` incluye con peso `100.0` el término adimensional $[q_n]_{\Gamma_{ij}} / f_{\text{scale}, \Gamma}$ en **todas** las arquitecturas (incluidas `M1_EXACT` y `CUSP_EXACT` que ya satisfacen $[T]=0$ analíticamente), evitando el colapso de problemas multiregión hacia la solución espuria del suelo exterior. Asimismo, `PhysicsAuditor.audit` evalúa los flujos normales $q_{L,n}$ y $q_{R,n}$ sobre anillos unilaterales desplazados (`face.xy`, `face.xy_right`, o `curve ± eps_n * normal` con `RING_FRACTION = 1e-3` y piso ULP `float32`, Goldberg, 1991) mientras mide $[T]$ exactamente sobre la interfaz $\phi=0$.

### Escalamiento Físico Adimensional, Geometría General y Vectorización (`ThermalProblem2D`)

En cables subterráneos, un conductor de cobre de radio $r \sim 0.005{-}0.01\text{ m}$ genera $Q \sim 10^5\text{ W/m}^3$ con $k \approx 380{-}400\text{ W/(m}\cdot\text{K)}$, mientras las pantallas delgadas tienen espesores milimétricos sin generación ($Q=0$) y el suelo exterior tiene extensión métrica con $k \approx 0.5{-}1.5\text{ W/(m}\cdot\text{K)}$. Para acondicionar cualquier geometría JSON sin soluciones *ad hoc*:

1. `Shape2D.area()` provee áreas exactas y `ThermalProblem2D._scale_grid()` emplea cuadratura centrada por punto medio ($401\times 201$, Davis & Rabinowitz, 1984) junto con muestreo local de respaldo (`4096` puntos) en regiones delgadas. El muestreo de contorno usa por defecto `rows=1` para no desplazar las condiciones de Neumann/Robin hacia el interior.
2. Con $L_r = \min\bigl(\sqrt{A_r}, L_{\text{car}, r}\bigr)$ (y $L_{\text{eff}} = \sqrt{r_i r_o}$ en anillos de razón geométrica alta $r_o / r_i > 4.0$, activando muestreo mixto área+log-radial y coordenada local $\tilde{\rho}_{\log} = 2\ln(r/r_i)/\ln(r_o/r_i) - 1$ sin alterar `evaluation()` uniforme ni las capas delgadas de cable con $r_o/r_i \le 3.0$), se define la escala térmica local:

$$
\Delta T_{\text{local}, r} = \begin{cases}
|Q_r| L_r^2 / k_{\text{ref}, r} & \text{si } |Q_r| > 0 \\
\min\Bigl(T_{\text{scale}},\, \max\Bigl(\frac{P_{\text{cable}, c} L_r^2}{k_{\text{ref}, r} A_r},\, 10^{-6} T_{\text{scale}}\Bigr)\Bigr) & \text{si } Q_r = 0 \text{ y } P_{\text{cable}, c} > 0 \\
T_{\text{scale}} & \text{en otro caso}
\end{cases}
$$

donde $P_{\text{cable}, c}$ es la potencia real del `CableGroup` propietario (sin el factor erróneo $2\pi$ de versiones previas) o la potencia integral de frontera `_boundary_heat_power()` en dominios anulares sin fuente interna (`annulus`). La escala de salto térmico global `_temperature_scale()` suma además el salto conductivo $\Delta T_{\text{cond}} = \Delta T_{\text{cable}} + \Delta T_{\text{soil}}$ (Neher & McGrath, 1957), y `interface_flux_scale(face)` devuelve directamente la escala física $\max(P_{\text{cable},c}/L_\Gamma, 10^{-12})$ usando la potencia del `CableGroup` propietario en interfaces pasivas (sin el factor previo $(k_{\max}/k_{\min})^{0.25}$ para conservar el escalado físico frente al balance por gradiente de Wang, Teng & Perdikaris, 2021, DOI `10.1137/20M1318043`).

$$
q_{\text{scale}, r} = \frac{k_{\text{ref}, r} \Delta T_{\text{local}, r}}{L_r}, \qquad
d_{\text{scale}, r} = \frac{k_{\text{ref}, r} \Delta T_{\text{local}, r}}{L_r^2}
$$

3. Las distancias log-radiales a discos fuente (`0.5 * log1p(r^2 / r_m^2)`) y las funciones de nivel circulares ($\sqrt{\|\mathbf{x}-\mathbf{c}\|^2 + \varepsilon_r^2} - \sqrt{R^2 + \varepsilon_r^2}$, Osher & Fedkiw, 2003) son estrictamente $C^\infty$ incluso en $r = 0$, deduplicadas geométricamente (`102 -> 54` en `kim_layered`, `15 -> 5` en `xlpe_discrete_layers`) y evaluadas de forma vectorizada por lotes (`coordinates_global_batched` + caché de constantes en `PhysicsObjective`).

---

## 2. Descripción de Arquitecturas, Autores Originales y Modificaciones

Para la auditoría matemática completa, tablas comparativas y parámetros por modelo consulte [`docs/detalle_tecnico_implementaciones_pinn.md`](detalle_tecnico_implementaciones_pinn.md).

### Clasificación según grado de innovación respecto a los papers fundacionales
- **Fieles a los autores originales (líneas base de literatura):** `M0` (Raissi et al., 2019), `M1` (cPINN/XPINN, Jagtap et al., 2020), `M2` base (FO-PINN, Gladstone et al., 2022), `CUSP` (Tseng et al., 2023), `DCSNN` (Hu et al., 2022) y `FBPINN` base (Moseley et al., 2023).
- **Variantes afinadas (*tuned*) para dominio multiescala:** `M0R` (escalamiento térmico por región $\Delta T_{\text{local},r}$), `M2` con base radial $1/r$ en coronas, `FBPINN` con partición log-radial en `annulus` y subventana opcional `trench_zoom`, y los envoltorios de frontera exacta `*_EXACT_BC` / `M0_EXACT` / `DCSNN_EXACT` / `FBPINN_EXACT`.
- **Propuestas de arquitecturas mejoradas (aporte físico-híbrido propio para cables subterráneos):** **`CUSPR` / `CUSP_EXACT`** (cúspides `|phi|` + base particular analítica multicapa Carslaw–Jaeger/Neher–McGrath + desacople convexo $O(C)$ + envolvente $C^2$ en conductores + `cable_deltas` + imágenes especulares en simetrías Neumann + Coons selectivo en bordes Dirichlet + perfil 1D ambiente + guardia híbrida de Hermite) y **`M1_EXACT`** (continuidad $C^0$ analítica multicapa mediante trazas armónicas de Fourier con precondicionamiento Sobolev $1/(1+k)^2$ y mezcla Shepard log-radial).

### `M0` — PINN Global Clásica (`M0GlobalPINN`)
- **Autores originales**: Raissi, Perdikaris & Karniadakis (2019), *"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations"*, *Journal of Computational Physics*, DOI `10.1016/j.jcp.2018.10.045`.
- **Fundamento y modificaciones**: red MLP escalar continua única sobre coordenadas globales normalizadas `(x, y)` del dominio, con escala uniforme $T_{\text{scale}}$ y sesgo global único `offsets[0]`, fiel a la formulación clásica de Raissi et al. (2019).

### `M0R` — PINN Global Escalada por Región (`RegionScaledGlobalPINN`) *(Retenida en tesis)*
- **Base original**: Raissi et al. (2019), DOI `10.1016/j.jcp.2018.10.045`.
- **Modificación implementada**: conserva una red compartida global `partition="global"`, pero escala cada cabezal regional por su temperatura característica $\Delta T_{\text{local}, r}$ y sesgo `offsets[region.id]`, eliminando la subestimación de puntos calientes en conductores compactos.

### `M1` — Descomposición por Subdominios (`M1SubdomainPINN`) *(Retenida en tesis)*
- **Autores originales**: Jagtap, Kharazmi & Karniadakis (2020, cPINN, DOI `10.1016/j.cma.2020.113028`) y Jagtap & Karniadakis (2020, XPINN, DOI `10.4208/cicp.OA-2020-0164`).
- **Fundamento y modificaciones**: asigna una subred independiente $\mathcal{N}_r$ por región $\Omega_r$ acoplada en $\Gamma_{ij}$ mediante $[T]=0$ y $[q_n]=0$. En coronas circulares (`annulus`) utiliza $(\tilde{\rho}, \cos\theta, \sin\theta)$ periódicas y en el suelo incorpora características log-radiales hacia los cables.

### `M2` — Formulación Mixta de Primer Orden (`M2MixedFluxPINN`) *(Retenida en tesis)*
- **Autores originales**: Gladstone, Nabian, Sukumar, Srivastava & Meidani (2022), *"FO-PINNs: A First-Order formulation for Physics Informed Neural Networks"*, `arXiv:2210.14320`, DOI `10.48550/arXiv.2210.14320` *(referenciado en el registro base previo como `arXiv:2211.09321`)*.
- **Fundamento y modificaciones**: predice $(T, q_x, q_y)$ en primer orden minimizando simultáneamente $\mathbf{q} + k\nabla T = 0$ (peso `constitutive = 15.0`) y $\nabla\cdot\mathbf{q} = Q$, con adimensionalización conjunta por subregión, base radial $C^\infty$ de función de Green 2D $1/r$ (Carslaw & Jaeger, 1959) en suelo y envolvente radial $L_{\text{eff}}/r$ en anillos de razón alta ($r_o / r_i > 4.0$).

### `CUSP` y `CUSPR` — Enriquecimiento Cúspide (`CuspPINN`, `CuspRegionScaledPINN`) *(CUSPR retenida en tesis)*
- **Autores originales**: Tseng, Lin, Hu & Lai (2023), *"A cusp-capturing PINN for elliptic interface problems"*, *Journal of Computational Physics*, **491**, 112359, DOI `10.1016/j.jcp.2023.112359`.
- **Fundamento y modificaciones**: incorpora $|\phi_\Gamma(\mathbf{x})|$ hacia cada interfaz (extraída automáticamente del JSON para círculos, coronas, subrectángulos, polígonos y planos). En **`CUSPR`** (aporte original de la tesis), la arquitectura mantiene una **única salida escalar continua** ($[T]=0$ exacto en todas las interfaces) combinada con coordenadas log-polares sin cúspides en `annulus`, base particular analítica multicapa de Carslaw & Jaeger (1959) y Neher & McGrath (1957), interpolación transfinita de Coons (Gordon & Hall, 1973, DOI `10.1007/BF01436298`) para anulación en fronteras Dirichlet externas, envolvente multiescala $C^2$ *smootherstep* (Perlin, 2002, DOI `10.1145/566654.566636`) hacia $\Delta T_{\text{local}, r}$ y evaluación vectorizada `field_batched`.

### `DCSNN` — Red Capturadora de Discontinuidades (`DCSNNPINN`)
- **Autores originales**: Hu, Lin & Lai (2022), *"A discontinuity capturing shallow neural network for elliptic interface problems"*, *Journal of Computational Physics*, **469**, 111576, DOI `10.1016/j.jcp.2022.111576`.
- **Fundamento y modificaciones**: extiende la entrada espacial con coordenadas globales/log-polares vectorizadas (`coordinates_global_batched`), características log-radiales hacia fuentes (Wang et al., 2021) y funciones de nivel regularizadas deduplicadas, manteniendo amplitudes y sesgos `offsets[region.id]` propios con despacho `field_batched`.

### `FBPINN` — Redes Neuronales de Base Finita (`FBPINNPINN`)
- **Autores originales**: Moseley, Markham & Nissen-Meyer (2023), *"Finite basis physics-informed neural networks (FBPINNs): a scalable domain decomposition approach for solving differential equations"*, *Advances in Computational Mathematics*, **49**, 62, DOI `10.1007/s10444-023-10065-9` (repositorio de referencia [`benmoseley/FBPINNs`](https://github.com/benmoseley/FBPINNs), licencia **MIT**).
- **Fundamento y modificaciones**: particiona regiones rectangulares en grilla solapada $2\times 2$ con guardas de razón de aspecto y bisección por estratos (`two_layer_slab`), normalización local $[-1, 1]$ por tile, ventanas log-radiales 1D en coronas `annulus` de razón alta ($r_o/r_i > 4.0$, Boyd, 2001) y cálculo vectorizado de pesos. Utiliza ventanas tensorizadas **smootherstep $C^2$** de Perlin (2002, $6t^5 - 15t^4 + 10t^3$, DOI `10.1145/566654.566636`) que valen `1.0` en los bordes globales del dominio, formando una partición de la unidad exacta ($\sum_j w_j = 1$).

### `M1_EXACT`, `*_EXACT_BC` y `*_EXACT` — Imposición Analítica Exacta de Fronteras e Interfaces
- **Autores originales**:
  - McFall & Mahan (2009), *IEEE Transactions on Neural Networks*, DOI `10.1109/TNN.2009.2020735`.
  - Sheng & Yang (2021, *PFNN*), *Journal of Computational Physics*, DOI `10.1016/j.jcp.2020.110085`.
  - Sukumar & Srivastava (2022), *Computer Methods in Applied Mechanics and Engineering*, DOI `10.1016/j.cma.2021.114333`.
- **Fundamento y modificaciones**:
  1. **Imposición exacta unificada de Dirichlet, Neumann y Robin (`_boundary_lift_and_distance` + `_apply_exact_natural_bcs`)**: garantiza $T|_{\partial\Omega_D} = g_D$, $-k\nabla T\cdot\mathbf{n}|_{\partial\Omega_N} = q_n$ y $-k\nabla T\cdot\mathbf{n}|_{\partial\Omega_R} = h(T - T_\infty)$ a precisión de máquina mediante extensión de Hermite localizada ($\psi_s = \ell_s \tanh(\phi_s/\ell_s)$ en rectángulos y coordenadas armónicas logarítmicas $\eta = \ln(r/r_i)/\ln(r_o/r_i)$, $\psi_{\text{in}} = r_i\ln(r/r_i)$ en coronas `annulus`) y ponderación racional tipo Shepard.
  2. **`ExactInterfaceCablePINN` (`M1_EXACT`) y `CUSP_EXACT`**: `M1_EXACT` parametriza cada interfaz circular mediante trazas armónicas compartidas $\tau_k(\theta)$ (con $[T]=0$ exacto), inicialización analítica `cj_deltas`, burbuja polinomial $1 - (r/R)^2$ en el núcleo (`disk`, $C^\infty$ en $r = 0$), interpolación radial en coronas y mezcla Shepard/Coons log-radial en el suelo con bucles vectorizados. En los **13 casos de cable con suelo homogéneo** (`_multi_soil=False`) no cambia nada y el total de arquitecturas permanece en `18`; únicamente en suelos rectangulares multi-estrato (`xlpe_discrete_layers`, `tabla_heterogenea_demo`, `two_layer_slab`) activa una subred compartida de suelo con cúspides planas **unilaterales** (evitando `abs'(0)=0`) + cúspides 2D localizadas hacia cada cable y, para 2 estratos planos ($k_1 \neq k_2$), el **término armónico de imágenes de Carslaw–Jaeger (1959)** con $\Gamma = \frac{k_1 - k_2}{k_1 + k_2}$ y anulación Coons (`_stratified_image_h`). A diferencia de `CUSP`/`CUSPR` (MLP monolítica global), `M1_EXACT` mantiene descomposición por subdominios con trazas de Fourier en el cable. `CUSP_EXACT` envuelve `CUSPR` con `interior_zero_factor` y guardia de fronteras naturales compartidas.

### Métodos Complementarios Integrados
- **Atención adaptativa RBA**: Anagnostopoulos, Toscano, Stergiopulos & Karniadakis (2024), *CMAME*, **421**, 116805, DOI `10.1016/j.cma.2024.116805`.
- **Atención autoadaptativa SA**: McClenny & Braga-Neto (2023), *J. Comput. Phys.*, **474**, 111722, DOI `10.1016/j.jcp.2022.111722` (`arXiv:2009.04544`).
- **Adaptador DeepXDE**: Lu, Meng, Mao & Karniadakis (2021), *SIAM Review*, DOI `10.1137/19M1274067` (licencia **LGPL-2.1**).
- **Inicialización discreta RBF-FD (`models/rbf_init.py`)**: esténciles radiales poliharmónicos (PHS $r^5$) aumentados con polinomios cuadráticos completos por región según **Flyer, Fornberg, Bayona & Barnett (2016)** (DOI `10.1016/j.jcp.2016.05.026`), **Bayona, Flyer, Fornberg & Barnett (2017)** (DOI `10.1016/j.jcp.2016.12.008`) y **Fornberg & Flyer (2015)** (DOI `10.1137/1.9781611974041`), junto con triangulación Delaunay/Qhull (Barber et al., 1996, DOI `10.1145/235815.235821`) y resolución dispersa `scipy.sparse.linalg.spsolve` (Virtanen et al., 2020, DOI `10.1038/s41592-019-0686-2`).
- **Referencia FEM (`fem/worker.py`, `FEMInitializer`)**: DOLFINx (Baratta et al., 2023, DOI `10.5281/zenodo.10447666`) + Gmsh P2 adaptativo (Geuzaine & Remacle, 2009, DOI `10.1002/nme.2579`).
- **Referencia geotérmica/cables heterogéneos (`kim_*`)**: casos adaptados a partir de Kim et al. (2025), *Geothermics*, DOI `10.1016/j.geothermics.2024.103151`.
- **Posicionamiento en el estado del arte PINN para cables (2026)**: estudios recientes ya aplican PINNs a cables de potencia —**He et al. (2026)** (*Energies*, 19(16), 3788, DOI `10.3390/en19163788`, *layer-aware PINN* con *condition embedding* dentro de la sección de un cable XLPE HVDC) y **Musoke (2026)** (*GridForge*, `arXiv:2611.23241`, *surrogate* PINN sobre balances algebraicos IEC 60287/60853)—, pero ninguno aborda zanjas 2D multicable en suelos heterogéneos/estratificados con saltos $1400\times$ bajo física pura ($w_d=0$) ni modelos físico-híbridos exactos (`CUSPR`/`CUSP_EXACT`, `M1_EXACT` multi-estrato) con auditoría FEM $P_2$ sistemática sobre 29 casos.
- **Cálculo de ampacidad acoplada y modo inverso (`core/ampacity.py`)**: además de Newton-FD/bisección desacoplada (`solve_with_pinn`, `solve_with_fem`) con acoplamiento $R(T) = R_{20}[1+\alpha_{20}(\bar{T}-20)]$, incorpora el modo PINN inverso (`solve_inverse_pinn`), que promueve $\ln I$ a parámetro entrenable conjunto $(\theta, \ln I)$ escalando diferenciablemente las fuentes (`PhysicsObjective.source_scale`) y la base Carslaw–Jaeger (`ExactInterfaceCablePINN.power_scale_factor`) mediante $W(I,\bar{T})/W_0$, con normalización invariante a escala $\mathcal{L}_{\text{fis}} / (W/W_0)^2 + \lambda_{\text{obj}}\bigl((T_{\max}-T_{\text{lim}})/\Delta T_{\text{obj}}\bigr)^2$. Véase la comparativa experimental en [`../notebooks/04A_ampacidad_inversa_y_parametrica.ipynb`](../notebooks/04A_ampacidad_inversa_y_parametrica.ipynb).

---

## 3. Trazabilidad de Librerías Open Source y Cumplimiento R4

Para garantizar la trazabilidad académica y el cumplimiento de licencias de código abierto en la tesis y en el paquete `pinn-thermal` (licencia **MIT**), la siguiente tabla registra cada dependencia y código de referencia reutilizado:

| Proyecto / Librería | Uso en `PINN_V4` | Referencia / Enlace | Licencia |
| :--- | :--- | :--- | :--- |
| **PyTorch** | Autograd, MLPs, `L-BFGS`, `Adam`, batching y caché tensorial | Paszke et al. (2019), *NeurIPS* 32; [`github.com/pytorch/pytorch`](https://github.com/pytorch/pytorch) | **BSD-3-Clause** |
| **NumPy** | Muestreo geométrico, cuadraturas y arreglos `Problem2D` | Harris et al. (2020), *Nature* 585; [`numpy.org`](https://numpy.org) | **BSD-3-Clause** |
| **SciPy** | `spsolve`, `Delaunay` (Qhull), `cKDTree` en `rbf_init.py` y `transfer.py` | Virtanen et al. (2020), DOI `10.1038/s41592-019-0686-2` | **BSD-3-Clause** |
| **benmoseley/FBPINNs** | Inspiración arquitectónica de ventanas solapadas y partición de la unidad | Moseley et al. (2023), DOI `10.1007/s10444-023-10065-9`; [`github.com/benmoseley/FBPINNs`](https://github.com/benmoseley/FBPINNs) | **MIT** |
| **FEniCSx / DOLFINx** | Solucionador FEM P2 de referencia y `FEMInitializer` | Baratta et al. (2023), DOI `10.5281/zenodo.10447666` | **LGPL-3.0-or-later** |
| **Gmsh** | Geometría OpenCASCADE y mallado adaptativo `Distance+Threshold` | Geuzaine & Remacle (2009), DOI `10.1002/nme.2579` | **GPL-2.0-or-later** |
| **DeepXDE** | Adaptador opcional en tiempo de ejecución (`DeepXDE_PFNN`, `DeepXDE_FNN`) | Lu et al. (2021), DOI `10.1137/19M1274067`; [`github.com/lululxvi/deepxde`](https://github.com/lululxvi/deepxde) | **LGPL-2.1** |
| **Matplotlib** | Gráficos estáticos en `visualization/plots.py` | Hunter (2007), DOI `10.1109/MCSE.2007.55` | **PSF-based** |
| **Plotly** | Visor interactivo en `visualization/` y notebooks | [`github.com/plotly/plotly.py`](https://github.com/plotly/plotly.py) | **MIT** |
| **Streamlit** | Interfaz web multipágina en `frontend/` | [`github.com/streamlit/streamlit`](https://github.com/streamlit/streamlit) | **Apache-2.0** |

---

## 4. Resumen del Análisis `annulus` ($r_i=0.06, r_o=20.0$) frente a FEM y Control de No-Regresión

El caso de referencia `annulus` ($r_o / r_i = 333.33$, solución exacta $T(r) = 20 + 5.092958\ln(20/r)$) concentra el **$48.43\%$ del salto térmico en $<0.25\%$ del área** ($r \in [0.06, 1.0]\text{ m}$), donde $|\nabla T| \propto 1/r$ y $|\partial_{rr}T| \propto 1/r^2$ varían $333\times$ y $1.11\times 10^5\times$. Mientras Gmsh+FEniCSx P2 resuelve naturalmente la forma débil con malla adaptativa graduada (`0.01 m` en $r_i$ hasta `1.43 m` en $r_o$, error `0.019 K` en `0.63 s`), las PINNs previas a M1 fallaban (`NRMSE = 10.35%–52.58%`, sonda logarítmica `67.25%–222.84%`) por cinco causas acopladas: inanición de puntos de colocación en $r < 1\text{ m}$ por muestreo uniforme, desplazamiento de frontera interior (`rows=2` a $r=0.07994\text{ m}$, error irreductible `13.54%`), escala de longitud/potencia errónea ($L=19.94\text{ m}$ vs $L_{\text{eff}}=\sqrt{r_i r_o}=1.0954\text{ m}$), compresión lineal de entrada y ausencias de base radial $1/r$ (`M2`) o partición radial (`FBPINN`). Al activar el escalamiento y muestreo log-radial únicamente bajo la guarda geométrica $r_o / r_i > 4.0$, todas las arquitecturas recuperan precisión sub-porcentual en `annulus` (`M1` `0.026%`, `CUSPR` `0.023%`, `M2` `0.736%`, `FBPINN` `0.797%`, `M0R` `0.834%`, `DCSNN` `1.151%`) sin degradar las capas delgadas de cables ($r_o/r_i \le 3.0$) ni otros casos. Las tablas cuantitativas A/B completas se detallan en [`docs/detalle_tecnico_implementaciones_pinn.md`](detalle_tecnico_implementaciones_pinn.md).

---

## 5. Mejoras FEM-Inspiradas Activas (#4–#6) y Opciones Futuras (#1–#3)

Sin alterar el paradigma de residuo fuerte *physics-only* ni incrementar las 18 arquitecturas registradas en `ModelRegistry`, se integraron directamente tres extensiones inspiradas en el análisis FEM $P_2$:
- **#4 Mapeo conforme $C^\infty$ de zanja y fronteras artificiales DtN (`problem.py`, `base_model.py`, `objective.py`):** la política `input_normalization="trench_conformal"` aplica un mapeo monótono $\operatorname{asinh}$ centrado en el clúster de cables sobre dominios rectangulares extensos (equivale exactamente al mapeo lineal en casos MMS/compactos), mientras que `PhysicsObjective(..., dtn_farfield_sides=...)` habilita condiciones de admitancia local Dirichlet-to-Neumann (Kelvin/Kennelly 2D vía `dtn_farfield_admittance`).
- **#5 Cuadratura ponderada por área y atenuación de esquinas singulares (`objective.py`):** `area_quadrature=True` pondera los residuos del muestreo mixto por pesos Radon-Nikodym/Jacobianos normalizados a media unitaria; `corner_attenuation_beta > 0` atenúa suavemente vértices Dirichlet–Robin incompatibles ($\prod_c \tanh(d_c / \ell_c)^\beta$).
- **#6 Precondicionamiento ENGD y Multigrid de 2 niveles (`trainer.py`, `transfer.py`):** `first_order_optimizer="ENGD"` (`engd_preconditioner=True`) aplica gradiente natural de energía dual vía identidad de Woodbury/Cholesky sobre $\sqrt{k}\nabla T$; `multigrid_2level=True` ejecuta un entrenamiento grueso-a-fino de dos niveles encapsulado automáticamente en `ChainedPINN` (con combinación afín exacta cuando ambas etapas cumplen contornos exactos).

Permanecen documentadas como **líneas futuras estructurales** las tres extensiones que sí alteran el paradigma fuerte o la descomposición del catálogo (detalle en [`docs/diagnostico_casos_divergentes.md`](diagnostico_casos_divergentes.md)):
1. **Formulación variacional débil $H^1$ (`Energy-PINN` / `Deep Ritz` / `VPINN`)** con cuadratura polar (sin derivadas de 2.º orden).
2. **Condensación de capas delgadas por resistencia térmica radial** (`55 -> 7` regiones en `kim_*`).
3. **AMR neural en `FBPINN`** con inserción dinámica de subventanas o *Fourier features* localizadas, junto con estudios de ablación opcionales mediante `RBFFDInitializer` (`P2.1`, desactivado por defecto).
