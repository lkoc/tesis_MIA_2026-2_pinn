# Optimización Técnico-Económica (CAPEX + OPEX a 25 años) en Cables Subterráneos de 231 kV: PINN Paramétrica 9D (`V4_Warm9D_Hybrid_NoIEC`) vs. FEM $P_2$

**Cuaderno:** [`optimization_capex_opex_231kv_pinn_vs_fem.ipynb`](optimization_capex_opex_231kv_pinn_vs_fem.ipynb)  
**Resumen JSON:** `frontend/workspace/runs/nb07_cymcap_231kv_v2/opt_231kv_summary.json`  
**Hardware de ejecución:** `WPW0KEDMC` — `Intel(R) Core(TM) Ultra 7 165U` (`12` núcleos físicos / `14` lógicos, `31.5 GB RAM`, PyTorch CPU).

---

## 1. Supuestos Técnicos y Costos Unitarios Asumidos

### 1.1 Parámetros físicos, operativos y económicos (IEC 60287-3-2)
| Parámetro | Símbolo | Valor | Unidad | Referencia / Criterio |
|---|---|---:|---|---|
| Vida útil del proyecto | $N$ | `25` | años | Horizonte estándar de transmisión |
| Tasa de descuento anual | $r$ | `8.0` | `%` | Factor VPN $\mathrm{PVF} = 10.675$ |
| Precio de energía de pérdidas | $C_{\mathrm{elec}}$ | `0.08` | `USD/kWh` | Costo marginal de pérdidas Joule |
| Factor de carga diario / LLF | $\mathrm{LF}$ / $\mathrm{LLF}$ | `0.85` / `0.7608` | — | $\mathrm{LLF}=0.3\,\mathrm{LF}+0.7\,\mathrm{LF}^2$ (IEC 60287-3-2) |
| Factor cíclico térmico | $f_{\mathrm{cyc}}$ | `0.808` | — | IEC 60853-2 / CYMCAP |
| Tensión nominal / FP | $V_{LL}$ / $\cos\phi$ | `231` / `0.95` | `kV` / — | Sistema trifásico 231 kV |
| Límite térmico / Ambiente | $T_{\lim}$ / $T_{\mathrm{amb}}$ | `90.0` / `20.0` | `°C` | XLPE continuo |
| Resistividad suelo nativo | $\rho_{\mathrm{soil}}$ | `1.20` | `K·m/W` | Suelo de diseño |

### 1.2 Costos unitarios de obra civil y catálogo de cables Cu XLPE 231 kV
- **Excavación:** `45.0 USD/m³`
- **Relleno térmico (*backfill*):** `75.0 USD/m³` base + prima de conductividad `95.0 · max(0, 1/ρ_bf − 1/1.2) USD/m³`
- **Banco de concreto:** `180.0 USD/m³` base + prima de conductividad `120.0 · max(0, 1/ρ_conc − 1/1.2) USD/m³`
- **2 circuitos en paralelo:** ancho de zanja $w_{\mathrm{zanja},2c} = 2 w_{1c} + 0.50\;\mathrm{m}$ y factor térmico mutuo $+18\,\%$ en $R_{\mathrm{th},2\mathrm{D}}$.
- **Disposición trifoliada (`trefoil`):** reducción del ancho de zanja ($0.65\,w_b$, mínimo `0.65 m`), reducción del $6\,\%$ en $R_{20,\mathrm{AC}}$ por menor pérdida en pantalla ($\lambda_1$, IEC 60287-1-1) y $+12\,\%$ en acoplamiento térmico interno.

| Calibre Cu XLPE [mm²] | $R_{20,\mathrm{AC}}$ [$\Omega/\mathrm{m}$] | $r_{\mathrm{cond}}$ [m] | $T_{\mathrm{int}}$ [K·m/W] | CAPEX Cable [USD/km] |
|---:|---:|---:|---:|---:|
| `600` | `4.5500e-5` | `0.0155` | `0.768` | `380 000` |
| `800` | `3.4500e-5` | `0.0178` | `0.740` | `450 000` |
| `1000` | `2.8000e-5` | `0.0195` | `0.718` | `520 000` |
| `1400` | `2.1200e-5` | `0.0231` | `0.690` | `680 000` |
| `1600` (calibrado `problem.json`) | `1.9046e-5` | `0.0247` | `0.677` | `760 000` |

---

## 2. Algoritmos Comparados y Métrica `FEM Equiv. 1w / 6w`

- **Clásicos (no-IA):** `SLSQP` (Kraft, 1988; Nocedal & Wright, 2006) y `COBYLA` (Powell, 1994), ambos con *multi-start* LHS (McKay et al., 1979).
- **Computación evolutiva / enjambre:** Algoritmo Genético Real `GA` (Holland, 1975; Goldberg, 1989; Deb & Agrawal, 1995), Evolución Diferencial `DE/rand/1/bin` (Storn & Price, 1997) y `PSO` (Kennedy & Eberhart, 1995; Shi & Eberhart, 1998).
- **¿Por qué son apropiados los algoritmos evolutivos y cuándo coinciden con los clásicos?** En problemas suaves/unimodales (Caso a), ambos convergen al mismo óptimo global (`1 522.00 kUSD/km`). En problemas no convexos o con gradientes ruidosos (Caso c), los métodos poblacionales exploran múltiples cuencas en paralelo sin derivadas y evitan mínimos locales (`3 904.1` vs. `4 007.6 USD/(MVA·km)`).
- **`FEM Equiv. 1w / 6w`:** tiempo equivalente real en horas calculado a partir de **`t_fem_per_eval_real = 8.05 s/caso`** medido directamente con `FEniCSx` FEM $P_2$ L3 en esta máquina (`6w = 1w / 3.83`).

---

## 3. Resultados Consolidados

| Estudio | Evaluaciones | Tiempo PINN `V4` [s] | FEM Equiv. 1w [h] | FEM Equiv. 6w [h] | Speedup vs. FEM 6w |
|---|---:|---:|---:|---:|---:|
| **Caso (a)** Backfill `1200 A` (5 optimizadores) | `15 844` | `1.97 s` | `35.45 h` | `9.25 h` | **`16 912×`** |
| **Caso (b)** 11 Configs Calibre/Circ./Disp. (5 opt.) | `189 902` | `30.37 s` | `424.84 h` | `110.92 h` | **`13 149×`** |
| **Caso (c)** Carga Óptima Kelvin 2D (5 opt.) | `16 131` | `1.91 s` | `36.09 h` | `9.42 h` | **`17 759×`** |
| **Caso (d)** Pareto `5k` + Robustez `10k` MC | `28 050` | `0.56 s` | `62.75 h` | `16.38 h` | **`105 328×`** |
| **Total acumulado** | **`249 927`** | **`34.81 s`** | **`559.13 h`** | **`145.97 h`** | **`15 095×`** |

- **Caso (b) — Hallazgo clave:** `600 mm²` y `800 mm²` en `1` circuito superan `90 °C` (`159.5 °C` y `110.8 °C`), pero con **2 circuitos por fase** operan por debajo de `60 °C` (`1 880.8` y `1 841.3 kUSD/km` en zanja de `3.08 m`); la disposición **trifoliada** en `1` circuito reduce el ancho de zanja a `0.65 m` y convierte a **`1400 mm² (1c, trifoliada)`** en el óptimo global (**`1 368.81 kUSD/km`**, $T_{\max} = 68.97\,^\circ\mathrm{C}$).

---

## 4. Ventaja Masiva de la PINN Paramétrica vs. FEM Directo y FEM Avanzado (Análisis No-«Naive»)

Incluso frente a un motor FEM altamente optimizado en C++/PETSc (`FEniCSx`/`MUMPS` en paralelo `6w`, `~2.1 s/caso`), o un **FEM avanzado hipotético `5×` más rápido que `6w`** (incorporando *warm-start* iterativo CG/AMG y *mesh morphing* ALE), la variación de geometría de zanja y cables impone un piso de remallado y ensamblaje. Para `249 927` evaluaciones, ese FEM avanzado requeriría **`~29.2 h`** frente a **`34.81 s`** de `V4_Warm9D_Hybrid_NoIEC` (**speedup `~3 019×`**; y **`15 095×`** frente a `FEM 6w` real). La literatura documenta ampliamente este cuello de botella de los solucionadores FEM en optimización masiva (*many-query*), motivando el paradigma *offline–online* de sustitutos (Forrester, Sóbester & Keane, 2008; Queipo et al., *Prog. Aerosp. Sci.* 2005; Benner, Gugercin & Willcox, *SIAM Rev.* 2015; Hesthaven, Rozza & Stamm, 2016; CIGRÉ TB 963, 2025).
