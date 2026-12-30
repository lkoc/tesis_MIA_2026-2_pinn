"""Vista 5: Ayuda extensa, catálogo de modelos, metodología OE1-OE5 y referencias."""

from __future__ import annotations

from pathlib import Path
import streamlit as st  # type: ignore

import pinn_thermal.models  # noqa: F401
from pinn_thermal.core.base_model import ModelRegistry


def render_docs_view(root_dir: Path) -> None:
    st.caption("Guía de uso de la plataforma, metodología científica OE1-OE5, manual JSON y referencias.")

    t1, t2, t3, t4, t5 = st.tabs(
        [
            "Guía de uso",
            "Catálogo de 18 modelos",
            "Fundamento teórico",
            "Manual JSON",
            "Referencias",
        ]
    )

    with t1:
        st.markdown(
            """
### Flujo recomendado en la interfaz
1. **Resumen y campaña:** Verifique el hardware (`CPU`/`CUDA`), el estado de `FEniCSx` + `PythonP2FEMSolver`, y agregue carpetas externas si desea explorar corridas fuera de `frontend/workspace/`.
2. **1. Editor de casos y geometría:** Cargue un caso oficial o plantilla, revise el **Asesor de configuración** (que detecta contrastes altos y sugiere arquitectura/hiperparámetros), edite regiones gráfica o textualmente y guarde en `user_cases/` (o clone si parte de un caso oficial de tesis).
3. **2. Entrenamiento, inferencia y FEM:**
   - **Entrenamiento PINN 2D `(x, y)`:** Configure cualquiera de las 18 arquitecturas y opciones de `TrainConfig` (precisión mixta `float32 -> float64`, `focus_surfaces=False`, `exact_energy=True`, `area_quadrature`, `ENGD`, `Multigrid`), y previsualice la nube de colocación.
   - **Modo Inverso $(\\theta, I)$ y Ampacidad:** Calcule $I_{\\max}$ en una sola corrida o compare contra `IEC 60287` / `IEC 60502-2`.
   - **PINN Paramétrica (3D / 9D):** Explore campos 2D $T(x, y; \\xi)$ y sensibilidad 1D/420 casos CYMCAP sobre checkpoints `V1..V4`, entrene $T(x, y; I)$ en 3D con `ParametricCurrentWrapper`, o entrene/reanude modelos 9D con `ParametricPINNTrainer`.
   - **FEM $P_2$ y Visualizador de Mallas:** Ejecute `FEniCSx` o `PythonP2FEMSolver` y visualice la malla inicial, el refinamiento adaptativo y el zoom cable/zanja.
   - **Inferencia Rápida:** Consulte $T(x,y)$, audite la física y grafique mapas 2D completos de cualquier modelo ya resuelto sin reentrenar.
4. **3. Visor y comparación:** Contraste campos 2D, errores frente a FEM, perfiles 1D, curvas de convergencia y comparativa multi-método (FEM + IEC 60287/60502-2 + PINNs).
5. **4. Optimización CAPEX+OPEX (9D):** Suite OE5 con 4 estudios: (a) zanja y backfill óptimo, (b) calibres `600–1600 mm²` (`1c/2c`, `plana/trifoliada`), (c) carga óptima (Ley de Kelvin 2D) y (d) frontera de Pareto + robustez Monte Carlo, comparando `SLSQP`, `COBYLA`, `GA`, `DE` y `PSO`.
            """
        )

    with t2:
        st.dataframe(ModelRegistry.describe_all(), width="stretch")

    with t3:
        theory_file = root_dir / "docs" / "teoria_modelos_pinn.md"
        if theory_file.is_file():
            st.markdown(theory_file.read_text(encoding="utf-8-sig"))
        else:
            st.info("Consulte `docs/teoria_modelos_pinn.md`.")

    with t4:
        json_file = root_dir / "docs" / "formato_json.md"
        if json_file.is_file():
            st.markdown(json_file.read_text(encoding="utf-8-sig"))
        else:
            st.info("Consulte `docs/formato_json.md`.")

    with t5:
        st.markdown(
            """
### Referencias principales
- **Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).** Physics-informed neural networks. *Journal of Computational Physics*, 378, 686–707.
- **Baratta, I. A., et al. (2023).** *DOLFINx: The next generation FEniCS problem solving environment*. Zenodo.
- **Geuzaine, C., & Remacle, J.-F. (2009).** Gmsh: A 3-D finite element mesh generator. *Int. J. Numer. Methods Eng.*, 79(11), 1309–1331.
- **Zienkiewicz, O. C., Taylor, R. L., & Zhu, J. Z. (2013).** *The Finite Element Method: Its Basis and Fundamentals* (7th ed.).
- **IEC 60287 (2023) & IEC 60287-3-2 (2020).** *Electric cables — Calculation of the current rating & Economic optimization of power cable size*.
- **Araujo, J. M., et al. (2026).** *Dataset of Ampacity Prediction in Underground 231 kV Cables (CYMCAP)*.
            """
        )
