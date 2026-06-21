"""Caractérisation de l'influent ASM2d : fractionnement DCO/N/P en variables d'état.

Sans mesures locales détaillées, on utilise les **fractions standard** de DCO d'eaux usées
domestiques (à citer / ajuster pour le mémoire). La DCO totale et N/P sont à renseigner depuis
les données secondaires (`02_donnees/`) ou des valeurs typiques d'eaux urbaines lagunaires.
"""
from __future__ import annotations

import numpy as np

from .models.asm2d import IDX, N_STATES

# Fractions de DCO (somme = 1.0) — eaux usées domestiques typiques
DEFAULT_FRACTIONS = {
    "S_I": 0.05,   # inerte soluble
    "S_F": 0.16,   # fermentescible rapidement biodégradable
    "S_A": 0.04,   # produits de fermentation (acétate)
    "X_I": 0.13,   # inerte particulaire
    "X_S": 0.62,   # lentement biodégradable
}


def make_influent(COD: float = 400.0, S_NH4: float = 30.0, S_PO4: float = 6.0,
                  S_NO3: float = 0.5, S_O2: float = 0.0,
                  fractions: dict | None = None) -> np.ndarray:
    """Construit le vecteur d'état influent ASM2d (g/m³).

    Paramètres par défaut = eaux urbaines moyennement chargées (à ajuster/sourcer).
    """
    f = fractions or DEFAULT_FRACTIONS
    C = np.zeros(N_STATES)
    C[IDX["S_I"]] = f["S_I"] * COD
    C[IDX["S_F"]] = f["S_F"] * COD
    C[IDX["S_A"]] = f["S_A"] * COD
    C[IDX["X_I"]] = f["X_I"] * COD
    C[IDX["X_S"]] = f["X_S"] * COD
    C[IDX["S_NH4"]] = S_NH4
    C[IDX["S_PO4"]] = S_PO4
    C[IDX["S_NO3"]] = S_NO3
    C[IDX["S_O2"]] = S_O2
    return C
