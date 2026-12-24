# Paper 2 Blueprint — Heterogeneous Soil Ampacity (`IEC 60287` vs. Joint Inverse PINN)

## 1. Metadata & Target Journals
- **Working Title:** *Quantifying IEC 60287 Ampacity Overestimation in Heterogeneous Soils via Mesh-Independent FEM and Joint Inverse Physics-Informed Neural Networks*
- **Target Journals:**
  1. **Primary:** *IEEE Transactions on Power Delivery* (IEEE, Q1) — flagship journal for underground cable ampacity, IEC 60287, and thermal rating.
  2. **Backup 1:** *Electric Power Systems Research* (Elsevier, Q1).
  3. **Backup 2:** *International Journal of Electrical Power & Energy Systems* (Elsevier, Q1).
- **Source Notebooks:** `notebooks_campaign/06_comparacion_pareada_iec_resistencias_y_factores.ipynb`, `notebooks/04_casos_curados_tesis_y_ampacidad.ipynb`, `notebooks/04A_ampacidad_inversa_y_parametrica.ipynb`, `notebooks/06_comparacion_iec60287_y_factores_correccion.ipynb`.

---

## 2. Core Novelty & Key Quantitative Claims
1. **Failure of Area-Averaged Homogenization (`k_eq`):** Paired cases with identical $k_{eq} \approx 0.963\;\mathrm{W/(m\cdot K)}$ (`xlpe_dry_near` vs. `xlpe_dry_far`) differ by **`+5.98 K`** in $T_{\max}$ due to proximity to the radial thermal gradient (`+6.02 K` vs. `+0.04 K` over `xlpe_single`). An extended dry zone (`xlpe_dry_large`) raises $T_{\max}$ by **`+8.00 K`**, while thermal backfill (`xlpe_backfill`) lowers it by **`-3.34 K`**.
2. **IEC 60287 Ampacity Overestimation:** Using area-averaged $k_{eq}$ in `IEC 60287` overestimates ampacity by **`+12.77%`** (`xlpe_dry_near`) and **`+15.24%`** (`xlpe_dry_large`), creating a direct thermal-runaway/insulation-aging risk.
3. **Multi-Stratum Exact PINN (`M1_EXACT`):** Achieves `0.006%` global energy balance and `0.0 K` interface discontinuity on `xlpe_discrete_layers`.
4. **Single-Run Joint Inverse PINN $(\theta, I)$:** Simultaneously optimizes network weights $\theta$ and conductor current $I$ to satisfy $T_{\max} = 90^\circ\mathrm{C}$ with $R(T)$ coupling in **one training run**, achieving **`+1.57%` error** vs. FEM $P_2$ (`478.87 A` vs. `471.49 A`), outperforming decoupled Newton-FD (`+4.95%`) and matching 3D parametric $T(x,y;I)$ (`+1.69%`, `11.09 ms` inference).

---

## 3. Manuscript Structure (IMRaD)

### Abstract (~200 words)
- Highlight the danger of homogeneous soil assumptions in `IEC 60287` under localized dry-out.
- Report the `+5.98 K` to `+8.00 K` temperature bias, `12.77–15.24%` ampacity overestimation, and `+1.57%` accuracy of the single-run joint inverse PINN $(\theta, I)$.

### 1. Introduction
- **Engineering Problem:** `IEC 60287` relies on Kennelly's image formula for homogeneous semi-infinite soil; real trenches have layered soils, PAC/thermal backfill, and localized dry zones.
- **Limitation of Prior PINN Ampacity:** He et al. (2026) use external Picard loops; we introduce **single-run joint inverse $(\theta, I)$** optimization.

### 2. Methodology
- Paired heterogeneous vs. homogeneous (`k_eq` arithmetic, `k_harm` harmonic, `IEC 60287`) experimental design.
- Coupled electro-thermal formulation: $R(\bar{T}) = R_{20}[1 + \alpha_{20}(\bar{T} - 20)]$.
- Three PINN ampacity solvers: Newton-FD outer loop, **joint inverse $(\theta, I)$**, and 3D parametric $T(x,y;I)$.

### 3. Results & Engineering Analysis
- **Primary Figures:** `documento_tesis_borrador/imagenes/curados/nb04_campo_y_corte_xlpe_discrete_layers_M1_EXACT.png`, `nb04A_comparativa_ampacidad_xlpe_discrete_layers.png`.
- **Primary Tables:** `pinnv4_oe3_escenarios_pareados.tex`, `pinnv4_ampacidad_comparativa.tex`, `pinnv4_oe4_ampacidad_pareada.tex`.

### 4. Conclusions & Practical Recommendations
- Replace area-averaged $k_{eq}$ with 2D heterogeneous modeling or conservative harmonic bounds when dry pockets occur near the cable.

---

## 4. Drafting & Reviewer-Anticipation Checklist
- **Key Citations:** IEC 60287-1-1, Neher & McGrath (1957), Anders (2005), Enescu et al. (2021), CIGRÉ TB 963 (2025), Khumalo et al. (2025), Kim et al. (2025), He et al. (2026).
- **Anticipated Reviewer Question:** *"Why not just run FEM for every ampacity query?"* $\to$ Answer: FEM $P_2$ is used as the ground-truth reference here; the joint inverse PINN solves the **inverse** problem $I^*(T_{\lim})$ in a single pass without outer bisection/Newton loops.
