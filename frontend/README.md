# Interfaz Web Interactiva Streamlit — `PINN_V4`

Ejecutar desde la raíz del repositorio:

```bash
streamlit run frontend/app.py
```

## Vistas disponibles

1. **Resumen y campaña**: KPIs del entorno, hardware disponible, estado de `FEniCSx` + `PythonP2FEMSolver`, carpetas externas y ranking unificado de campaña.
2. **1. Editor de casos y geometría**: creación desde cero, edición gráfica/tabular/JSON, asesor de configuración y protección no bloqueante de casos oficiales de tesis.
3. **2. Entrenamiento, inferencia y FEM**: entrenamiento PINN 2D `(x, y)` con todas las opciones de `TrainConfig`, visualizador de puntos de colocación, modo inverso $(\theta, I)$, PINN paramétrica 3D/9D, solucionador FEM $P_2$ con visualizador de mallas e inferencia rápida sobre modelos resueltos.
4. **3. Visor y comparación**: comparación multi-fuente (`workspace`, `campaign`, `fem_cache`), mapas 2D, errores, cortes 1D, convergencia y exportación.
5. **4. Optimización CAPEX+OPEX (9D)**: suite OE5 de 4 estudios (zanja/backfill, calibres/circuitos/disposición, Ley de Kelvin 2D, Pareto + Monte Carlo) acoplada a `V4_Warm9D_Hybrid_NoIEC` (o IEC/FEM), con costos unitarios editables, rangos continuos/pasos fijos/discretos, 5 optimizadores (`SLSQP`, `COBYLA`, `GA`, `DE`, `PSO`) y verificación FEM $P_2$.
6. **5. Ayuda, metodología y referencias**: guía de uso, catálogo de 18 modelos, teoría, manual JSON y bibliografía.
