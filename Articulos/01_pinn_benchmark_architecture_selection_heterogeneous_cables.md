# Paper 1 Blueprint — Benchmark & Architecture Selection (`PINN_V4` Campaign)

## 1. Metadata & Target Journals
- **Working Title:** *Energy-Conserving Physics-Informed Neural Networks for High-Contrast 2D Underground Cable Heat Conduction: A 29-Case Mesh-Independent Benchmark*
- **Target Journals:**
  1. **Primary:** *Journal of Computational Physics* (Elsevier, Q1) — ideal for numerical PDE benchmarks, MMS/FEM $P_2$ verification, and mixed-precision energy-conserving PINNs.
  2. **Backup 1:** *Computer Methods in Applied Mechanics and Engineering (CMAME)* (Elsevier, Q1).
  3. **Backup 2:** *Applied Thermal Engineering* (Elsevier, Q1) or *Engineering Applications of Artificial Intelligence* (Elsevier, Q1).
- **Source Notebooks:** `notebooks_campaign/00_auditoria_y_referencias_fem_wsl.ipynb` through `05_clasificacion_resultados_y_reporte_tesis.ipynb`.

---

## 2. Core Novelty & Key Quantitative Claims
1. **29-Case Verified Benchmark (`29/29` converged):** 9 manufactured/analytical solutions (`NRMSE <= 0.0469%`) + 20 real/curated cable-trench cases audited with quadratic FEM $P_2$ (`FEniCSx`/`Gmsh`) under a strict **$4\times$ mesh-independence margin** ($\mathrm{NRMSE}_{\mathrm{par}} < 0.0625\%$, $|\Delta T_{\max}|_{\mathrm{par}} < 0.0125\;\mathrm{K}$).
2. **10 PINN Families (18 Variants) Across 1,014 Runs (`0` Divergences):** Systematic physical selection funnel (Stages 1–4B) with **zero FEM error feedback** during hyperparameter selection.
3. **Physics-Hybrid Formulations:** Novel `CUSPR` (regularized multi-cable cusp $\psi + \sum p_d \ge 1$), `CUSP_EXACT` (ADF hard boundary + interface cusp), and `M1_EXACT` (Sobolev harmonic traces + Carslaw–Jaeger multi-stratum thermal images).
4. **Numerical Protocol Breakthrough:** Activating **integral energy conservation** (`energy = 100.0`, `focus_surfaces = False`) + **mixed precision** (`float32` Adam/NAdam $\to$ `float64` L-BFGS Strong Wolfe) cuts global energy imbalance from `30–100%` down to `< 0.5%`.
5. **Architectural Winners:** `M0R` leads overall multi-criteria score (`Score = 29.31` in Stage 4B, $|\Delta T_{\max}| = 1.727\;\mathrm{K}$), while `CUSP_EXACT` achieves the highest `STRICT` gate pass rate (`32.2%` in Stage 3).

---

## 3. Manuscript Structure (IMRaD)

### Abstract (~200 words)
- State the `1400:1` conductivity contrast and `L/r_c > 10^3` multiscale challenge in buried cables.
- Summarize the 29-case FEM $P_2$ benchmark, 10 PINN families, 1,014 runs, energy-conservation ablation, and `M0R` / `CUSP_EXACT` results.

### 1. Introduction
- **Gap:** Standard PINNs fail or suffer severe energy imbalance on multi-material interfaces (`Cu`/`XLPE`/`soil`) without labeled data (`w_d = 0`).
- **Contributions:** (i) 29-case mesh-independent benchmark; (ii) `CUSPR`, `CUSP_EXACT`, `M1_EXACT`; (iii) 4-stage physical selection funnel (`1,014` runs, `0` divergences).

### 2. Governing Equations & PINN Formulations
- 2D steady-state heat conduction $\nabla \cdot (k(x,y)\nabla T) + Q(x,y) = 0$ with Dirichlet, Neumann, Robin, and interface continuity ($T^+ = T^-$, $k^+\partial_n T^+ = k^-\partial_n T^-$).
- Taxonomy of the 10 families: `M0`, `M1`, `M2`, `DCSNN`, `CUSP`, `FBPINN`, `M0R`, `CUSPR`, `CUSP_EXACT`, `M1_EXACT`.
- Integral energy balance term $\varepsilon_E$ and mixed-precision `float32 -> float64` protocol.

### 3. Benchmark & Experimental Protocol
- Stage 0: FEM $P_2$ mesh-independence (`L1 -> L6`, GCI).
- Stages 1–4B funnel: Stage 1 (`40` runs), Stage 2 (`80` runs, energy ablation), Stage 3 (`435` runs, 29 cases $\times$ 5 archs $\times$ 3 seeds), Stage 4A (`435` runs), Stage 4B (`24` long `8,000`-step runs).

### 4. Results & Discussion
- **Primary Figures:** `documento_tesis_borrador/imagenes/campana/stage1_preliminary_ranking.png`, `stage2_preliminary_ranking_breakdown.png`, `stage2_preliminary_pareto_and_heatmap.png`, `campaign_stage3_sensitivity_ranking_impact.png`.
- **Primary Tables:** `pinnv4_stage3_ranking.tex`, `pinnv4_stage4_ranking.tex` (converted to English `booktabs`).
- Discuss why `M0R` wins on smooth/2-layer/6-cable trenches, `M1` wins on 3-cable flat HV (`aras_flat`), and `M2` ($1/r$) helps on `L/r_c > 10^3` (`kim_*`).

### 5. Conclusions
- Concrete guidelines for selecting `M0R` vs. `CUSP_EXACT` vs. `M1_EXACT` in data-free (`w_d = 0`) multi-material thermal PDEs.

---

## 4. Drafting & Reviewer-Anticipation Checklist
- **Key Citations:** Raissi et al. (2019), Jagtap & Karniadakis (2020), Hu et al. (2022), Tseng et al. (2023), Moseley et al. (2023), Müller & Zeinhofer (2023, ENGD), Roache (1994, GCI).
- **Anticipated Reviewer Question:** *"Why not use DeepONet or FNO?"* $\to$ Answer: This paper benchmarks **data-free (`w_d = 0`) single-instance PDE solvers**; operator learning requires pre-generated FEM datasets and is addressed in Paper 3.
