# Paper 4 Blueprint — 25-Year CAPEX+OPEX Optimization (`PINN V4` vs. FEM)

## 1. Metadata & Target Journals
- **Working Title:** *25-Year Techno-Economic CAPEX+OPEX Optimization of 231 kV Underground Cables Coupling 9D Parametric PINNs with Classical and Evolutionary Solvers*
- **Target Journals:**
  1. **Primary:** *Applied Energy* (Elsevier, Q1) or *Energy* (Elsevier, Q1).
  2. **Backup 1:** *Swarm and Evolutionary Computation* (Elsevier, Q1) — if emphasizing the 5-optimizer (`SLSQP`, `COBYLA`, `GA`, `DE`, `PSO`) comparative benchmark.
  3. **Backup 2:** *IEEE Access* (IEEE, Q1/Q2).
- **Source Notebook:** `notebooks_CYME/Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP/optimization_capex_opex_231kv_pinn_vs_fem.ipynb` (and `README_optimizacion_capex_opex_231kv.md`).

---

## 2. Core Novelty & Key Quantitative Claims
1. **IEC 60287-3-2 25-Year NPV Formulation Coupled to 9D Full-Field PINN (`V4_Warm9D_Hybrid_NoIEC`):** Exact geometric repair ($w_b \ge 2S + 0.30\;\mathrm{m}$) and AC resistance calibrated to `problem.json` (`1.9046e-5 Ω/m` at `1600 mm²`).
2. **5-Optimizer Benchmark (`SLSQP`, `COBYLA`, `GA`, `DE/rand/1/bin`, `PSO`) Across 4 Studies:**
   - **Case (a) Backfill Sizing (`1200 A`, `1600 mm²`):** All 5 optimizers converge to `1,522.00 kUSD/km` (`SLSQP`: `1,522.01`), proving landscape consistency.
   - **Case (b) 11 Configurations (`600–1600 mm²`, `1c`/`2c`, Flat/Trefoil):** `600`/`800 mm²` (`1c`) exceed `90°C`; `2c` rescues them (`55.8°C`/`58.1°C`, `3.08 m` trench); **`1400 mm²` (`1c`, trefoil)** is the global optimum (**`1,368.81 kUSD/km`**, `68.97°C`, `0.65 m` trench).
   - **Case (c) 2D Kelvin's Law:** `GA`/`DE`/`PSO` find **`I* = 1298.0 A`** (**`3,904.1 USD/(MVA·km)`**), escaping `SLSQP`'s local minimum (`4,007.6`).
   - **Case (d) Pareto (`5,000` LHS) + Monte Carlo (`10,000` soil scenarios):** Cuts thermal failure probability from `7.72%` to `5.88%` in `0.25 s`.
3. **Massive Speedup vs. Non-Naive FEM:** **`249,927` evaluations in `34.81 s`** vs. **`559.13 h`** (`1w`), **`145.97 h`** (`6w`, **`15,095×`**), and **`29.19 h`** (**`3,019×`**) even against a hypothetical **5× accelerated FEM** (with iterative warm-start + mesh morphing).

---

## 3. Manuscript Structure (IMRaD)
- **1. Introduction:** Why many-query cable trench optimization is intractable with FEM (remeshing/reassembly bottlenecks; Forrester et al., 2008; Benner et al., 2015).
- **2. Techno-Economic & Optimization Methodology:** IEC 60287-3-2 NPV, 2D Kelvin's Law, 9D PINN surrogate, and mathematical summary of `SLSQP`, `COBYLA`, `GA` (SBX), `DE/rand/1/bin`, and `PSO`.
- **3. Results & Comparative Analysis:**
  - **Primary Figures:** `documento_tesis_borrador/imagenes/cymcap/opt_231kv_convergencia_5algs.png`, `opt_231kv_tiempos_log_pinn_vs_fem.png`.
  - **Primary Tables:** `tab:opt-capex-opex` + 11-configuration Case (b) table (`anexo_8_optimizacion_capex_opex.tex`).
- **4. Discussion:** Non-naive FEM comparison, when classical vs. evolutionary solvers agree or diverge, and generalizable design rules for buried HV cables.
- **5. Conclusions:** Quantitative summary of cost savings, reliability gains, and `> 3,000×–15,000×` speedup.
