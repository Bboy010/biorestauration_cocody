"""Scénarios de biorestauration appliqués au train A2O (ASM2d).

Leviers : biostimulation (aération), bioaugmentation (souches plus actives),
temps de séjour, phytoremédiation (absorption N/P), et combinaisons.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .models.asm2d import (
    ASM2dParams, A2OTrain, simulate_a2o, removal_efficiencies, IDX,
)


def baseline_params() -> ASM2dParams:
    """Paramètres de conception (capacité de stockage du P réaliste)."""
    return replace(ASM2dParams(), K_MAX=0.65)


def baseline_train(p: ASM2dParams | None = None) -> A2OTrain:
    p = p or baseline_params()
    return A2OTrain(HRT_total=8.0, kLa_aer=100.0, r_IR=3.0, r_RAS=1.0, Q_w=0.10, params=p)


def scenario_set() -> dict[str, A2OTrain]:
    """Construit les trains A2O pour chaque scénario de biorestauration."""
    p = baseline_params()
    # bioaugmentation : ↑ vitesses de croissance (hétérotrophes, nitrifiants, PAO)
    p_bioaug = replace(p, mu_H=p.mu_H * 1.5, mu_AUT=p.mu_AUT * 1.5, mu_PAO=p.mu_PAO * 1.5)
    return {
        "Référence A2O": baseline_train(p),
        "Biostimulation (aération x2)": A2OTrain(HRT_total=8.0, kLa_aer=200.0, r_IR=3.0, r_RAS=1.0, Q_w=0.10, params=p),
        "Bioaugmentation (µ x1.5)": A2OTrain(HRT_total=8.0, kLa_aer=100.0, r_IR=3.0, r_RAS=1.0, Q_w=0.10, params=p_bioaug),
        "Temps de séjour (HRT 12 j)": A2OTrain(HRT_total=12.0, kLa_aer=100.0, r_IR=3.0, r_RAS=1.0, Q_w=0.10, params=p),
        "Phytoremédiation (N/P)": A2OTrain(HRT_total=8.0, kLa_aer=100.0, r_IR=3.0, r_RAS=1.0, Q_w=0.10,
                                           k_phyto_N=0.5, k_phyto_P=0.3, params=p),
        "Combiné (bioaug + phyto + HRT12)": A2OTrain(HRT_total=12.0, kLa_aer=100.0, r_IR=3.0, r_RAS=1.0, Q_w=0.10,
                                                     k_phyto_N=0.5, k_phyto_P=0.3, params=p_bioaug),
    }


def run_scenarios(Cin: np.ndarray, t_end: float = 500.0) -> pd.DataFrame:
    """Simule chaque scénario à l'état stationnaire et renvoie les rendements + effluent."""
    rows = []
    for name, train in scenario_set().items():
        _, _, eff = simulate_a2o(train, Cin, t_end=t_end)
        e = removal_efficiencies(Cin, eff, train.params)
        rows.append({
            "scenario": name,
            "DCO_%": round(e["DCO_%"], 1),
            "N_total_%": round(e["N_total_%"], 1),
            "P_total_%": round(e["P_total_%"], 1),
            "NH4_%": round(e["NH4_%"], 1),
            "NH4_eff": round(eff[IDX["S_NH4"]], 2),
            "NO3_eff": round(eff[IDX["S_NO3"]], 2),
            "PO4_eff": round(eff[IDX["S_PO4"]], 2),
        })
    return pd.DataFrame(rows)
