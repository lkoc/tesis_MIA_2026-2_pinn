# Scientific Publication Portfolio — `PINN_V4` (`pinn_thermal`)

This directory contains the complete English-language publication blueprint for the research outputs generated in the **`PINN_V4`** project (`tesis_MIA_2026-2_pinn`). Based on a full audit of the repository (`src/pinn_thermal/`, `notebooks_campaign/`, `notebooks/`, `notebooks_CYME/`, and `documento_tesis_borrador/`), the project supports **5 distinct, non-overlapping, publishable peer-reviewed papers**: **4 original research articles** and **1 open-source software paper**.

---

## 1. Why 5 Papers (and Zero Salami Slicing)

Each manuscript addresses a **distinct scientific question**, targets a **different research community and journal tier**, and uses **non-overlapping primary tables, figures, and notebooks**:

| ID | Working Title | Core Scientific Question | Source Notebooks | Primary Target Journal (Backup) | Order |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Paper 1** | *Energy-Conserving Physics-Informed Neural Networks for High-Contrast 2D Underground Cable Heat Conduction: A 29-Case Mesh-Independent Benchmark* | Which PINN formulation and numerical protocol solves `1400:1` multi-material cable conduction without labeled data (`w_d = 0`) and zero divergences? | `notebooks_campaign/00_` to `05_` | **Journal of Computational Physics** (Elsevier, Q1) / *CMAME* (Q1) / *Applied Thermal Engineering* (Q1) | **2nd** |
| **Paper 2** | *Quantifying IEC 60287 Ampacity Overestimation in Heterogeneous Soils via Mesh-Independent FEM and Joint Inverse PINNs* | How much does area-averaged homogenization (`k_eq`) overestimate ampacity under localized soil dry-out, and can a single-run joint inverse PINN $(\theta, I)$ replace Picard/Newton-FD loops? | `notebooks_campaign/06_`, `notebooks/04_`, `04A_`, `06_` | **IEEE Transactions on Power Delivery** (IEEE, Q1) / *Electric Power Systems Research* (Q1) / *IJEPES* (Q1) | **3rd** |
| **Paper 3** | *Sobolev-Distilled 9D Parametric PINNs for Full-Field Thermal Surrogate Modeling of 231 kV Underground Cables: External Validation on 420 CYMCAP Cases* | Can Sobolev functional distillation + 80 sparse FEM anchors generalize a 9D full-field PINN across 420 unseen 231 kV configurations with `< 1%` error and sub-millisecond inference? | `cymcap_231kv_pinn_m0r_vs_fem.ipynb`, `ablation_cold9d_vs_warm_vs_noiec.ipynb` | **Applied Energy** (Elsevier, Q1) / *IEEE TNNLS* (Q1) / *Neural Networks* (Q1) | **4th** |
| **Paper 4** | *25-Year Techno-Economic CAPEX+OPEX Optimization of 231 kV Underground Cables Coupling 9D Parametric PINNs with Classical and Evolutionary Solvers* | How do classical (`SLSQP`, `COBYLA`) and evolutionary (`GA`, `DE`, `PSO`) optimizers perform on 25-year IEC 60287-3-2 design, 2D Kelvin's Law, Pareto, and Monte Carlo when powered by a 9D PINN vs. non-naive FEM? | `optimization_capex_opex_231kv_pinn_vs_fem.ipynb` | **Applied Energy** (Elsevier, Q1) / *Energy* (Q1) / *Swarm and Evolutionary Computation* (Q1) | **5th** |
| **Paper 5** | *`pinn_thermal`: An Open-Source Python/PyTorch Framework for Heterogeneous Thermal Field Modeling, Coupled Ampacity, and Parametric Surrogates* | Software architecture, JSON problem contract, 3-level CPU/CUDA acceleration, `WeightTransfer`/`FunctionalTransfer`/`ChainedPINN`, and `FEniCSx` $P_2$ verification suite. | `src/pinn_thermal/`, `notebooks/01_`–`06_`, `tests/` (`180` pytest) | **SoftwareX** (Elsevier, Q1/Q2) / *Journal of Open Source Software (JOSS)* | **1st** |

> **Recommended Submission Strategy:** Submit **Paper 5 (SoftwareX / JOSS)** first (or alongside **Paper 1**) so that Papers 2, 3, and 4 can cleanly cite the archived Zenodo DOI of `pinn_thermal` and the verified 29-case benchmark without repeating software engineering details.

---

## 2. Anti-Overlap & Cross-Citation Map

- **Paper 1** owns the **29-case FEM $P_2$ mesh-independence audit**, the **1,014-run campaign funnel** (Stages 1–4B), the **integral energy balance** (`energy=100.0`, `focus_surfaces=False`), mixed precision (`float32 -> float64`), and the architectural selection of **`M0R`** and **`CUSP_EXACT`**.
- **Paper 2** owns the **paired heterogeneous vs. homogeneous (`k_eq`, `k_harm`, `IEC 60287`) ampacity study** (`+6.02` to `+8.00 K` temperature rise; `12.77–15.24%` ampacity overestimation), **`M1_EXACT`** multi-stratum validation, and **single-run joint inverse $(\theta, I)$** vs. 3D parametric $T(x,y;I)$ ampacity.
- **Paper 3** owns the **420-case external 231 kV CYMCAP validation**, **Sobolev functional distillation** from `base_M0R`, **affine-additive 9D decomposition**, **4-variant 9D ablation (`V1`–`V4`)**, **Friedman/Wilcoxon/Holm + TOPSIS** selection (`V4_Warm9D_Hybrid_NoIEC`), and **honest failure analysis of pure-PDE 9D**.
- **Paper 4** owns the **IEC 60287-3-2 25-year NPV (`CAPEX + OPEX`)** formulation, **5-optimizer comparison** (`SLSQP`, `COBYLA`, `GA`, `DE/rand/1/bin`, `PSO`), **11-configuration `600–1600 mm²` (`1c`/`2c`, flat/trefoil)** study, **2D Kelvin's Law**, **5k Pareto + 10k Monte Carlo**, and **non-naive FEM speedup (`15,095×` / `3,019×`)**.
- **Paper 5** owns the **software design**, `pinn-v4-problem-1` JSON schema, `ModelRegistry`, 3-level CPU/CUDA parallelization, `ParametricPINNTrainer`, and `180`-test `pytest` suite.

---

## 3. Universal Writing & Formatting Guidelines (English)

1. **Templates:** Use `elsarticle` (`5p`, `times`) for Elsevier journals (*JCP*, *Applied Energy*, *EPSR*, *SoftwareX*) and `IEEEtran` (`journal`) for IEEE journals (*TPWRD*, *TNNLS*).
2. **Academic Prose:** Write in crisp, active or passive third-person scientific English. Avoid AI filler (*"It is worth noting that..."*, *"In conclusion, it can be stated..."*), avoid unnecessary apologies, and place citations inline where each claim occurs.
3. **Units & Notation:** Use SI units (`\SI{}{\kelvin}`, `\SI{}{\ampere}`, `\SI{}{\watt\per\metre\per\kelvin}`) consistently; use decimal points (`.`) in English manuscripts (convert Spanish commas `,` from the thesis draft).
4. **Figures:** Export all figures at `300 DPI` (PNG/PDF) with legible axis labels (`>= 9 pt` at final column width), colorblind-safe palettes, and zero overlapping text.
5. **Reproducibility & CRediT:** Include a *Data & Code Availability* statement pointing to `https://github.com/lkoc/tesis_MIA_2026-2_pinn` (and Zenodo DOI upon acceptance) and a standard CRediT authorship contribution statement.
