# Paper 3 Blueprint — 9D Parametric PINN & Sobolev Transfer (CYMCAP 231 kV)

## 1. Metadata & Target Journals
- **Working Title:** *Sobolev-Distilled 9D Parametric Physics-Informed Neural Networks for Full-Field Thermal Surrogate Modeling of 231 kV Underground Cables: External Validation on 420 CYMCAP Cases*
- **Target Journals:**
  1. **Primary:** *Applied Energy* (Elsevier, Q1) — strong fit for energy infrastructure surrogates validated against commercial/public benchmarks.
  2. **Backup 1:** *IEEE Transactions on Neural Networks and Learning Systems (TNNLS)* (IEEE, Q1).
  3. **Backup 2:** *Neural Networks* (Elsevier, Q1) or *Journal of Machine Learning for Modeling and Computing*.
- **Source Notebooks:** `notebooks_CYME/Dataset_Ampacity_Prediction_Underground_Cable_CYMCAP/cymcap_231kv_pinn_m0r_vs_fem.ipynb` and `ablation_cold9d_vs_warm_vs_noiec.ipynb`.

---

## 2. Core Novelty & Key Quantitative Claims
1. **External Validation on 420 Public 231 kV Cases (Araújo et al., 2026):** Audited against FEM $P_2$ L3 (`8.05 s/case`) and `IEC 60287` (`11.20%` MAPE due to homogeneous assumptions).
2. **Sobolev Functional Distillation + Affine-Additive 9D Decomposition:** Transfers spatial knowledge from a pre-trained 2D `base_M0R` (`48x3 tanh`) into a compact 9D surrogate (`24x2 tanh` per region, `2D` space + `7D` physical $\boldsymbol{\xi}$: $I, S, Y_c, \rho_{\mathrm{soil}}, k_{\mathrm{bf}}, w_{\mathrm{bf}}, h_{\mathrm{bf}}$) by matching both $T$ and $\nabla T$ on multiscale collocation clouds.
3. **4-Variant 9D Ablation (`V1`–`V4`) & Statistical Selection:**
   - Pure-PDE 9D (`V1`–`V3`) stalls at `MAPE_val = 8.68–11.74%` (`V1` overfits `1,000` L-BFGS steps on 6 fixed geometries, $R^2_{420} = -0.0761$).
   - **Hybrid `V4_Warm9D_Hybrid_NoIEC`** (PDE + Sobolev warm-start + **80 sparse FEM anchors**, **0 IEC formulas**) achieves **`MAPE_val = 0.95%`**, **`R^2_val = 0.9936`** (`MAPE_420 = 0.91%`, `R^2_420 = 0.9926`), reconstructing **420 full 2D fields in `86.5 ms`** (`~0.21 ms/field`).
   - **Friedman test:** $p = 3.62 \times 10^{-14}$; **TOPSIS:** $C^* = 0.7668$ (Monte Carlo Dirichlet weight robustness).
4. **Scalar IEC-Free Surrogate (`Param6D-NoIEC`):** Achieves `MAPE = 1.35%`, `R^2 = 0.9788`, **`3.5 ms` batch inference** for 420 cases (vs. `21.77%` for `Param6D-PurePDE`).

---

## 3. Manuscript Structure (IMRaD)
- **1. Introduction:** Why commercial CYMCAP/FEM solvers are too slow for 10,000+ many-query evaluations; why purely data-driven ML lacks physics and why pure-PDE 9D PINNs hit spectral/gradient stiffness.
- **2. Methodology:** 9D parameterization, affine-additive regional decomposition, Sobolev functional distillation (Czarnecki et al., 2017; Son et al., 2021), 80-anchor LHS + farthest-point sampling, and `M0R-MST` parallel frontier baseline.
- **3. Experimental Setup & Statistical Protocol:** `374` train / `46` unseen val split; Friedman, Wilcoxon-Holm, bootstrap CI, and TOPSIS.
- **4. Results & Discussion:**
  - **Figures:** `documento_tesis_borrador/imagenes/cymcap/ablation_9d_convergencia_y_metricas.png`, `ablation_9d_campos_y_errores.png`, `ablation_9d_seleccion_topsis.png`, `cymcap_420_escalamiento_pinn_vs_fem.png`.
  - Honest discussion of `V1`–`V3` pure-PDE limitations and future `DeepONet`/`FNO`/`LoRA` pathways.
- **5. Conclusions:** `V4_Warm9D_Hybrid_NoIEC` delivers `< 1%` full-field accuracy at `> 39,000×` inference speedup.
