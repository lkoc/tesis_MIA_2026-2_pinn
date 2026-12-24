# Paper 5 Blueprint — Open-Source Software Paper (`pinn_thermal` / `PINN_V4`)

## 1. Metadata & Target Journals
- **Working Title:** *`pinn_thermal`: An Open-Source Python/PyTorch Framework for Heterogeneous Thermal Field Modeling, Coupled Ampacity, and Parametric Surrogates*
- **Target Journals:**
  1. **Primary:** *SoftwareX* (Elsevier, Q1/Q2) — ideal for modular scientific Python/PyTorch packages with external solver (`FEniCSx`) integration and UI.
  2. **Backup:** *Journal of Open Source Software (JOSS)* — fast, developer-focused peer review of the GitHub repository and `pytest` suite.
- **Source Code & Docs:** `src/pinn_thermal/`, `tests/` (`180` pytest cases), `docs/arquitectura.md`, `docs/estrategia_paralelizacion.md`, `docs/transferencia_y_compatibilidad.md`, `notebooks/01_`–`06_`.

---

## 2. Core Software Contributions
1. **Declarative JSON Contract (`pinn-v4-problem-1`):** PyTorch-free geometry/material/BC layer (`core/schema.py`, `problem.py`, `fields.py`) shared identically by `FEniCSx` FEM $P_2$, `IEC60287Solver`, and all PINN models.
2. **Extensible `ModelRegistry`:** 10 PINN families (18 variants) + general $n_{\text{params}} \ge 0$ parametric models (`models/parametric.py`).
3. **3-Level Parallelism & Mixed Precision:** `ParallelRunner` (`spawn` + `BrokenProcessPool` recovery), Level 1 intra-case `ThreadPoolExecutor` (`_cpu_thread_scope`), Level 2 `torch.bmm` + `_surf_slices`, Level 3 dual CUDA streams, and `ParametricPINNTrainer` with atomic `model_post_adam.pt` checkpointing.
4. **Transfer & Chaining (`core/transfer.py`):** `WeightTransfer`, `FunctionalTransfer` (Sobolev distillation), and `ChainedPINN`.
5. **Quality Assurance:** `180` automated `pytest` tests across `14` modules + Streamlit multipage workspace UI (`frontend/`).

---

## 3. Manuscript Structure (*SoftwareX* Format)
1. **Motivation and Significance:** Need for a unified, reproducible benchmark-to-surrogate framework for heterogeneous underground power cables.
2. **Software Description:**
   - *Software Architecture:* Layered diagram (`core_geom` $\to$ `core_torch` $\to$ `models`/`fem` $\to$ `visualization` $\to$ `frontend`).
   - *Software Functionalities:* JSON contract, `PINNTrainer`, `ParametricPINNTrainer`, `ampacity.py`, `iec60287.py`.
3. **Illustrative Examples:** Concise Python snippets from `notebooks/02_`, `04A_`, and `anexo_5_libreria_pinn_thermal.tex`.
4. **Impact:** Enables `> 15,000×` speedup in 25-year cable optimization and reproducible `0`-divergence PINN benchmarking.
5. **Conclusions & Submission Checklist:** Archive release tag on Zenodo for permanent DOI, verify `LICENSE` and `pyproject.toml`, and ensure `pytest` passes cleanly on CI.
