"""Pruebas unitarias del solucionador normativo IEC 60287 y homogeneización pareada."""

from __future__ import annotations

import math
from pathlib import Path

from pinn_thermal.core.iec60287 import (
    IEC60287Solver,
    IEC60502CorrectionFactorSolver,
    compare_iec_formulations,
    compute_equivalent_soil_conductivity,
    compute_exact_linear_2d_ampacity,
    homogenize_problem_2d,
)
from pinn_thermal.core.problem import ThermalProblem2D

CASES_DIR = Path(__file__).resolve().parents[1] / "cases" / "thesis_curated"


def test_iec60287_single_cable_fixed_power_and_ampacity_consistency() -> None:
    prob = ThermalProblem2D.from_json(CASES_DIR / "xlpe_single" / "problem.json")
    solver = IEC60287Solver()
    res_p = solver.solve_temperature_fixed_power(prob, k_soil_W_mK=1.0)
    # A 270 A (14.07 W/m) en suelo k=1.0, Kennelly + capas XLPE da ~36.8-37.0 C
    assert 35.5 <= res_p.Tmax_C <= 38.5
    assert res_p.resistances.T4_mutual_K_m_W == 0.0

    res_i = solver.solve_ampacity(prob, T_limit_C=90.0, k_soil_W_mK=1.0)
    assert 440.0 <= res_i.current_A <= 520.0
    # Consistencia exacta entre IEC60287 y escalamiento lineal con la misma R_th
    i_lin, w_lin = compute_exact_linear_2d_ampacity(
        Tmax_base_C=res_p.Tmax_C,
        Tmean_base_C=res_p.Tmean_conductor_C,
        power_base_W_m=res_p.power_W_m,
        T_amb_C=res_p.T_ambient_C,
        T_limit_C=90.0,
        R20_ohm_m=1.93e-4,
        alpha20_1_K=0.00393,
    )
    assert math.isclose(res_i.current_A, i_lin, rel_tol=1e-6)
    assert math.isclose(res_i.power_W_m, w_lin, rel_tol=1e-6)


def test_iec60287_mutual_heating_reduces_ampacity_in_flat_trefoil() -> None:
    p_single = ThermalProblem2D.from_json(CASES_DIR / "aras_single" / "problem.json")
    p_flat = ThermalProblem2D.from_json(CASES_DIR / "aras_flat" / "problem.json")
    solver = IEC60287Solver()
    r_single = solver.solve_ampacity(p_single, T_limit_C=90.0, k_soil_W_mK=1.0)
    r_flat = solver.solve_ampacity(p_flat, T_limit_C=90.0, k_soil_W_mK=1.0)
    assert r_flat.resistances.T4_mutual_K_m_W > 0.0
    assert r_flat.current_A < r_single.current_A


def test_equivalent_conductivity_and_homogenize_problem_2d() -> None:
    p_near = ThermalProblem2D.from_json(CASES_DIR / "xlpe_dry_near" / "problem.json")
    p_far = ThermalProblem2D.from_json(CASES_DIR / "xlpe_dry_far" / "problem.json")
    eq_near = compute_equivalent_soil_conductivity(p_near)
    eq_far = compute_equivalent_soil_conductivity(p_far)
    # Ambos tienen un parche de 0.5x0.5 m con k=0.5 dentro de la misma ventana de influencia
    assert math.isclose(eq_near.k_eq_arithmetic, eq_far.k_eq_arithmetic, rel_tol=0.02)
    assert eq_near.k_eq_harmonic < eq_near.k_eq_arithmetic < 1.0

    p_hom = homogenize_problem_2d(p_near, eq_near.k_eq_arithmetic)
    assert math.isclose(p_hom.k_ref[0], eq_near.k_eq_arithmetic, rel_tol=1e-12)


def test_iec60502_correction_factors_and_double_comparison() -> None:
    p_xlpe = ThermalProblem2D.from_json(CASES_DIR / "xlpe_single" / "problem.json")
    fc_solver = IEC60502CorrectionFactorSolver()
    # En condiciones de referencia: k = 1/1.5 (rho = 1.5), T_amb = 20 C, L = 0.7 m -> f_soil = 1.00
    f_ref = fc_solver.compute_factors(p_xlpe, k_soil_W_mK=1.0 / 1.5)
    assert f_ref.S_nominal_mm2 == 95
    assert math.isclose(f_ref.f_temp, 1.0, rel_tol=1e-6)
    assert math.isclose(f_ref.f_soil, 1.0, rel_tol=1e-6)

    # En k = 1.0 (rho = 1.0), f_soil de Tabla B.14 para 95 mm2 es 1.18
    res_cat = fc_solver.solve(p_xlpe, k_soil_W_mK=1.0, base_mode="catalog_table_b2")
    assert math.isclose(res_cat.factors.f_soil, 1.18, rel_tol=1e-4)
    assert res_cat.I_rated_A > 300.0

    comp = compare_iec_formulations(CASES_DIR / "xlpe_dry_near" / "problem.json")
    assert comp["iec60287_I_A"] > 0.0
    assert comp["iec60502_matched_I_A"] > 0.0
    assert comp["iec60502_catalog_I_A"] > 0.0


def test_iec60502_multicircuit_no_double_group_penalty_and_fixed_w() -> None:
    import numpy as np

    p_kim = ThermalProblem2D.from_json(CASES_DIR / "kim_sand" / "problem.json")
    fc_solver = IEC60502CorrectionFactorSolver()
    comp = compare_iec_formulations(p_kim, T_limit_C=90.0)
    # Con 2 circuitos (f_group < 1), matched_reference no debe penalizar f_group dos veces
    assert comp["factors"].n_circuits == 2
    assert comp["iec60502_matched_I_A"] > comp["iec60287_I_A"] * 0.90

    res_fc = fc_solver.solve(p_kim, k_soil_W_mK=comp["k_eq_arithmetic"], T_limit_C=90.0, base_mode="matched_reference")
    curves = fc_solver.estimate_temperature_curve(res_fc, np.array([1026.0]), alpha20_1_K=0.00393)
    assert "T_fixed_W_C" in curves
    assert float(curves["T_fixed_W_C"][0]) < float(curves["T_alpha_corr_C"][0])
