"""Indices et grandeurs dérivées : O2 à saturation, état trophique (Carlson/OCDE), WQI simple."""
from __future__ import annotations

import numpy as np


def o2_saturation(T: float | np.ndarray, S: float | np.ndarray = 0.0) -> float | np.ndarray:
    """Concentration d'O2 à saturation (mg/L) — équation de Benson & Krause (APHA).

    T : température (°C) ; S : salinité (g/kg ≈ ‰). Valide ~0–40 °C.
    """
    Tk = np.asarray(T, dtype=float) + 273.15
    ln_cs = (
        -139.34411
        + 1.575701e5 / Tk
        - 6.642308e7 / Tk**2
        + 1.243800e10 / Tk**3
        - 8.621949e11 / Tk**4
    )
    # Correction de salinité
    ln_cs = ln_cs - np.asarray(S, dtype=float) * (
        0.017674 - 10.754 / Tk + 2140.7 / Tk**2
    )
    return np.exp(ln_cs)


# --- État trophique : indice de Carlson (TSI, 1977) ---
def tsi_secchi(sd_m: float | np.ndarray) -> float | np.ndarray:
    """TSI à partir de la transparence Secchi (m)."""
    return 60.0 - 14.41 * np.log(np.asarray(sd_m, dtype=float))


def tsi_chla(chla_ug_l: float | np.ndarray) -> float | np.ndarray:
    """TSI à partir de la chlorophylle a (µg/L)."""
    return 9.81 * np.log(np.asarray(chla_ug_l, dtype=float)) + 30.6


def tsi_tp(tp_ug_l: float | np.ndarray) -> float | np.ndarray:
    """TSI à partir du phosphore total (µg/L)."""
    return 14.42 * np.log(np.asarray(tp_ug_l, dtype=float)) + 4.15


def classify_tsi(tsi: float) -> str:
    """Classe trophique selon le TSI de Carlson."""
    if tsi < 40:
        return "oligotrophe"
    if tsi < 50:
        return "mésotrophe"
    if tsi < 70:
        return "eutrophe"
    return "hypereutrophe"


def classify_oecd_tp(tp_ug_l: float) -> str:
    """Classe trophique OCDE (1982) d'après le phosphore total (µg/L)."""
    if tp_ug_l < 10:
        return "oligotrophe"
    if tp_ug_l < 35:
        return "mésotrophe"
    if tp_ug_l < 100:
        return "eutrophe"
    return "hypertrophe"


def simple_wqi(values: dict[str, float], weights: dict[str, float],
               ideals: dict[str, float], standards: dict[str, float]) -> float:
    """Indice de qualité de l'eau (forme pondérée simple, à la Coulibaly Naga 2018).

    Squelette : à enrichir avec la pondération AHP réelle quand les données station×date
    seront disponibles. Renvoie un indice 0–100 (plus haut = meilleure qualité).
    """
    num, den = 0.0, 0.0
    for p, w in weights.items():
        if p not in values:
            continue
        qi = 100.0 * (values[p] - ideals.get(p, 0.0)) / (standards[p] - ideals.get(p, 0.0))
        qi = max(0.0, min(100.0, qi))
        num += w * qi
        den += w
    return num / den if den else float("nan")
