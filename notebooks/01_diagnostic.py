"""Diagnostic de démarrage — tourne sur `02_donnees/donnees_secondaires_compilees.csv`.

Exécution :
    python3 03_analyses/notebooks/01_diagnostic.py

Produit : tables dans 03_analyses/out/, figures dans 04_figures/, rapport Markdown.
Ce script sert aussi de trame au notebook 01_diagnostic.ipynb (mêmes cellules).
"""
from __future__ import annotations

import sys
from pathlib import Path

# Rendre le paquet importable sans installation
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from biorestauration_cocody import config, preprocessing, indices, viz, report  # noqa: E402
from biorestauration_cocody.io import load_compiled_data  # noqa: E402
from biorestauration_cocody.models.streeter_phelps import SPParams, simulate, critical_summary  # noqa: E402
from biorestauration_cocody.scenarios import run_scenarios, default_scenario_set  # noqa: E402


def main() -> None:
    config.ensure_dirs()
    print("=== 1. Chargement des données secondaires compilées ===")
    df = load_compiled_data()
    df = preprocessing.add_numeric_columns(df)
    print(f"  Lignes totales : {len(df)} | numériques : {int(df['est_numerique'].sum())}")

    print("\n=== 2. Résumé par paramètre ===")
    summ = preprocessing.summarize_by_parameter(df)
    print(summ.to_string(index=False))
    summ.to_csv(config.OUT_DIR / "resume_parametres.csv", sep=";", index=False)

    print("\n=== 3. O2 à saturation (Benson-Krause) ===")
    for T in (26.0, 28.0, 30.0):
        print(f"  T={T}°C, S=15‰ -> O2_sat = {float(indices.o2_saturation(T, 15.0)):.2f} mg/L")

    print("\n=== 4. Simulation Streeter-Phelps (coefficients littérature) ===")
    # L0 indicatif (DBO ultime) : à remplacer par une valeur locale dès données disponibles
    base = SPParams(L0=20.0, D0=1.0, T=28.0, S=15.0, ka=0.40, kd=0.23)
    sim = simulate(base, t_max_days=30)
    cs = critical_summary(base)
    print("  " + " | ".join(f"{k}={v:.3f}" for k, v in cs.items()))
    sim.to_csv(config.OUT_DIR / "simulation_reference.csv", sep=";", index=False)

    print("\n=== 5. Scénarios de biorestauration ===")
    scen = run_scenarios(base, default_scenario_set(base))
    print(scen.round(3).to_string(index=False))
    scen.to_csv(config.OUT_DIR / "scenarios.csv", sep=";", index=False)

    print("\n=== 6. Figures ===")
    figs = [
        viz.plot_parameter_summary(summ),
        viz.plot_do_sag(sim),
        viz.plot_scenarios(scen),
    ]
    for f in figs:
        print(f"  figure -> {f}")

    rep = report.build_markdown_report(summ, scen, figs)
    print(f"\n=== 7. Rapport -> {rep} ===")
    print("OK.")


if __name__ == "__main__":
    main()
