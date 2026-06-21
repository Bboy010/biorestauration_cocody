"""Analyse de sensibilité globale (Morris, SALib) et incertitude Monte-Carlo du modèle A2O/ASM2d.

Sorties analysées : rendements d'élimination DCO, N total, P total.
Paramètres explorés : cinétiques/stœchiométriques clés (± autour des valeurs IWA).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .asm2d_scenarios import baseline_params
from .models.asm2d import A2OTrain, simulate_a2o, removal_efficiencies

# Paramètre : (valeur de référence, borne basse, borne haute)
PARAM_RANGES = {
    "mu_H":      (6.0, 4.2, 7.8),
    "b_H":       (0.4, 0.28, 0.52),
    "mu_AUT":    (1.0, 0.7, 1.3),
    "eta_NO3_H": (0.8, 0.56, 1.0),
    "Y_H":       (0.625, 0.50, 0.72),
    "mu_PAO":    (1.0, 0.7, 1.3),
    "q_PP":      (1.5, 1.05, 1.95),
    "K_MAX":     (0.65, 0.45, 0.85),
}
OUTPUTS = ["DCO_%", "N_total_%", "P_total_%"]


def _problem():
    names = list(PARAM_RANGES.keys())
    bounds = [[PARAM_RANGES[n][1], PARAM_RANGES[n][2]] for n in names]
    return {"num_vars": len(names), "names": names, "bounds": bounds}


def evaluate(param_values: dict, Cin: np.ndarray, t_end: float = 350.0) -> dict:
    """Évalue les rendements pour un jeu de paramètres (config A2O de conception)."""
    p = replace(baseline_params(), **param_values)
    train = A2OTrain(HRT_total=8.0, kLa_aer=100.0, r_IR=3.0, r_RAS=1.0, Q_w=0.10, params=p)
    _, _, eff = simulate_a2o(train, Cin, t_end=t_end, n_out=2)
    return removal_efficiencies(Cin, eff, p)


def _run_matrix(X: np.ndarray, names: list[str], Cin: np.ndarray) -> np.ndarray:
    Y = np.zeros((X.shape[0], len(OUTPUTS)))
    for i, row in enumerate(X):
        e = evaluate(dict(zip(names, row)), Cin)
        Y[i] = [e[o] for o in OUTPUTS]
    return Y


def morris_screening(Cin: np.ndarray, N: int = 8, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Criblage de Morris : mu_star (influence) et sigma (interactions/non-linéarité)."""
    from SALib.sample import morris as morris_sample
    from SALib.analyze import morris as morris_analyze

    problem = _problem()
    X = morris_sample.sample(problem, N=N, num_levels=4, seed=seed)
    Y = _run_matrix(X, problem["names"], Cin)
    results = {}
    for j, out in enumerate(OUTPUTS):
        Si = morris_analyze.analyze(problem, X, Y[:, j], num_levels=4, seed=seed)
        results[out] = (
            pd.DataFrame({"parametre": problem["names"], "mu_star": Si["mu_star"],
                          "sigma": Si["sigma"]})
            .sort_values("mu_star", ascending=False).reset_index(drop=True)
        )
    return results


def monte_carlo(Cin: np.ndarray, n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Propagation d'incertitude par échantillonnage Latin Hypercube (SALib)."""
    from SALib.sample import latin

    problem = _problem()
    X = latin.sample(problem, n, seed=seed)
    Y = _run_matrix(X, problem["names"], Cin)
    df = pd.DataFrame(Y, columns=OUTPUTS)
    summary = df.describe(percentiles=[0.05, 0.5, 0.95]).T[["mean", "std", "5%", "50%", "95%"]]
    return summary, df
