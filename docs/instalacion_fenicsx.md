# Configuración de FEniCSx (DolfinX + Gmsh P2)

Las soluciones de referencia por elementos finitos de `PINN_V4` emplean **Gmsh + DolfinX + PETSc MUMPS** con elementos cuadráticos de Lagrange (**P2**).

> **Trazabilidad académica y licencias (R4)**:
> - **FEniCSx / DOLFINx** (licencia `LGPL-3.0-or-later`): Baratta, I. A., Dean, J. P., Dokken, J. S., Habera, M., Hale, J. S., Richardson, C. N., Rognes, M. E., Scroggs, M. W., Sime, N., & Wells, G. N. (2023). *DOLFINx: The next generation FEniCS problem solving environment*. Zenodo, DOI `10.5281/zenodo.10447666`.
> - **Gmsh** (licencia `GPL-2.0-or-later`): Geuzaine, C., & Remacle, J.-F. (2009). *Gmsh: A 3-D finite element mesh generator with built-in pre- and post-processing facilities*. *Int. J. Numer. Methods Eng.*, 79(11), 1309–1331, DOI `10.1002/nme.2579`.

## 1. Diseño Libre de PyTorch en el Trabajador FEM

El paquete separa intencionalmente:
- `pinn_thermal.core.{expressions,fields,shapes,schema,problem,manifest}` + `pinn_thermal.fem.worker`: **no importan `torch`**.
- `pinn_thermal.fem.runner.FEniCSxAdapter`: orquesta el lanzamiento desde el entorno principal (donde sí corre PyTorch).

Gracias a esta separación, el entorno `fenicsx` no necesita tener instalado PyTorch ni acceso GPU.

---

## 2. Operación Actual en Windows mediante WSL2 (Configuración por Defecto)

En esta máquina la referencia FEM funciona mediante la instalación existente en WSL2 (`Ubuntu`):
- Distribución: `Ubuntu`
- Intérprete Python WSL: `/home/lkoc/miniforge3/envs/fenicsx/bin/python`

Al invocar `FEniCSxAdapter().solve(problem, output_dir, level=2)` o `pinn-thermal fem ...`, `PINN_V4` traduce automáticamente las rutas Windows (`C:\...` -> `/mnt/c/...`), apunta `PYTHONPATH` hacia `PINN_V4/src` y ejecuta `python -m pinn_thermal.fem.worker` dentro de WSL2 de manera totalmente autocontenida.

Si su instalación WSL usa otro nombre de distribución o ruta de Conda/Mamba, puede sobreescribirla mediante variables de entorno:

```powershell
$env:PINN_V4_FEM_MODE = "wsl"
$env:PINN_V4_WSL_DISTRO = "Ubuntu"
$env:PINN_V4_FEM_PYTHON = "/home/usuario/miniforge3/envs/fenicsx/bin/python"
```

---

## 3. Opciones Alternativas para Otras Máquinas (Linux Nativo o Docker)

Al trasladar `PINN_V4` a otro computador puede elegir cualquiera de estos backends vía `PINN_V4_FEM_MODE`:

1. **Linux / macOS Nativo (`PINN_V4_FEM_MODE=native`)**:
   Instale el entorno completo desde Conda-Forge (`mamba create -n pinn-fenicsx -c conda-forge fenics-dolfinx mpich pyvista python-gmsh petsc4py`) e instale `PINN_V4` dentro con `pip install -e . --no-deps`. En modo `auto`, `FEniCSxAdapter` detectará `dolfinx` y `gmsh` locales automáticamente sin usar WSL.
2. **Contenedor Docker (`PINN_V4_FEM_MODE=docker`)**:
   Con Docker Desktop o Docker Engine operativo y la imagen `dolfinx/dolfinx:stable`, el adaptador monta `PINN_V4/src` y la carpeta de salida directamente en el contenedor y ejecuta `pinn_thermal.fem.worker` sin instalaciones adicionales en el sistema anfitrión.

---

## 4. Detección Multiplataforma y Solucionador FEM Alternativo en Puro Python (`PythonP2FEMSolver`)

`FEniCSxAdapter` (`src/pinn_thermal/fem/runner.py`) incorpora `detect_runtime_environment()`, que distingue **Windows**, **WSL**, **Linux nativo** y **macOS**, descubre automáticamente distribuciones WSL2 o intérpretes Conda/Mamba con `dolfinx` + `gmsh` (`native`, `native_subprocess`, `wsl`, `docker`) y, en ausencia de FEniCSx, realiza *fallback* automático al solucionador orientado a objetos **`PythonP2FEMSolver`** (`src/pinn_thermal/fem/python_solver.py`).

- **Dependencias:** únicamente `numpy` (Harris et al., 2020) y `scipy` (Virtanen et al., 2020), con soporte opcional a `gmsh` (Geuzaine & Remacle, 2009) si está instalado.
- **Capacidades y origen metodológico:** `PythonP2FEMSolver` es una **implementación propia en puro Python** de elementos finitos cuadráticos Lagrange $P_2$ (Zienkiewicz et al., 2013) con cuadratura simétrica de Dunavant de 6 puntos (Dunavant, 1985), triangulación de Delaunay vía Qhull/SciPy (Barber et al., 1996; Virtanen et al., 2020), refinamiento adaptativo *a posteriori* por gradiente de flujo y marcado de Dörfler (Kelly et al., 1983; Dörfler, 1996) y factorización dispersa SuperLU (Li, 2005). Acepta `problem.json` (`ThermalProblem2D`), soporta dominios `rectangle` y `annulus`, todos los `FieldSpec` y contornos `dirichlet`/`neumann`/`robin`.
- **Validación sobre 29 casos (`notebooks_campaign/00B_FEM_interno.ipynb`):** frente a las referencias FEniCSx de mayor resolución cacheadas en `fem_references/`, obtuvo mediana $|\Delta T_{\max}| = 0{,}0192\;\mathrm{K}$ (máx. $0{,}2253\;\mathrm{K}$), mediana $\mathrm{NRMSE} = 0{,}0794\,\%$ (máx. $0{,}2643\,\%$) y mediana de balance energético $0{,}0132\,\%$ (máx. $0{,}5819\,\%$).

### Comparativa de Desempeño al Mismo Nivel (`L2` y `L3`)

| Caso | Nivel | Backend | Enmallador | DOFs | $t_{\text{malla}}$ [s] | $t_{\text{solver}}$ [s] | $t_{\text{interno}}$ [s] | $t_{\text{pared}}$ [s] |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `mms_constant` | L2 | FEniCSx (WSL2) | Gmsh (OCC) | 10\,421 | 0,288 | 0,247 | 0,599 | 0,599 |
| `mms_constant` | L2 | Python P2 | Delaunay (SciPy) + Adapt. | 61\,333 | 2,955 | 2,179 | 5,137 | 5,137 |
| `xlpe_discrete_layers` | L2 | FEniCSx (WSL2) | Gmsh (OCC) | 40\,921 | 0,368 | 0,417 | 0,826 | 0,826 |
| `xlpe_discrete_layers` | L2 | Python P2 | Delaunay (SciPy) + Adapt. | 86\,260 | 2,948 | 3,760 | 6,713 | 6,713 |
| `kim_sand` | L2 | FEniCSx (WSL2) | Gmsh (OCC) | 416\,461 | 15,290 | 7,315 | 22,703 | 22,703 |
| `kim_sand` | L2 | Python P2 | Delaunay (SciPy) + Adapt. | 210\,801 | 20,347 | 13,576 | 33,928 | 33,928 |
| `xlpe_discrete_layers` | L3 | FEniCSx (WSL2) | Gmsh (OCC) | 106\,328 | 1,023 | 0,984 | 2,037 | 2,037 |
| `xlpe_discrete_layers` | L3 | Python P2 | Delaunay (SciPy) + Adapt. | 99\,726 | 6,095 | 5,183 | 11,281 | 11,281 |
| `kim_sand` | L3 | FEniCSx (WSL2) | Gmsh (OCC) | 1\,153\,400 | 30,047 | 14,482 | 44,623 | 44,623 |
| `kim_sand` | L3 | Python P2 | Delaunay (SciPy) + Adapt. | 236\,557 | 28,469 | 16,031 | 44,506 | 44,506 |

> **Nota:** En `FEniCSx (WSL2)`, los tiempos de pared reportados corresponden al tiempo interno registrado en caché (sin sobrecosto de arranque en frío de WSL2).

---

## Referencias

- Baratta, I. A., Dean, J. P., Dokken, J. S., Habera, M., Hale, J. S., Richardson, C. N., Rognes, M. E., Scroggs, M. W., Sime, N., & Wells, G. N. (2023). *DOLFINx: The next generation FEniCS problem solving environment*. Zenodo. https://doi.org/10.5281/zenodo.10447666
- Barber, C. B., Dobkin, D. P., & Huhdanpaa, H. (1996). The Quickhull algorithm for convex hulls. *ACM Transactions on Mathematical Software*, 22(4), 469–483. https://doi.org/10.1145/235815.235821
- Dörfler, W. (1996). A convergent adaptive algorithm for Poisson's equation. *SIAM Journal on Numerical Analysis*, 33(3), 1106–1124. https://doi.org/10.1137/0733054
- Dunavant, D. A. (1985). High degree efficient symmetrical Gaussian quadrature rules for the triangle. *International Journal for Numerical Methods in Engineering*, 21(6), 1129–1148. https://doi.org/10.1002/nme.1620210612
- Geuzaine, C., & Remacle, J.-F. (2009). Gmsh: A 3-D finite element mesh generator with built-in pre- and post-processing facilities. *International Journal for Numerical Methods in Engineering*, 79(11), 1309–1331. https://doi.org/10.1002/nme.2579
- Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2
- Kelly, D. W., Gago, J. P. de S. R., Zienkiewicz, O. C., & Babuška, I. (1983). A posteriori error analysis and adaptive processes in the finite element method: Part I—Error analysis. *International Journal for Numerical Methods in Engineering*, 19(11), 1593–1619. https://doi.org/10.1002/nme.1620191103
- Li, X. S. (2005). An overview of SuperLU: Algorithms, implementation, and user interface. *ACM Transactions on Mathematical Software*, 31(3), 302–325. https://doi.org/10.1145/1089014.1089017
- Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. https://doi.org/10.1038/s41592-019-0686-2
- Zienkiewicz, O. C., Taylor, R. L., & Zhu, J. Z. (2013). *The Finite Element Method: Its Basis and Fundamentals* (7th ed.). Butterworth-Heinemann.
