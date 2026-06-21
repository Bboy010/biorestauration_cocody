"""Simulateur Streeter-Phelps : bilan oxygène dissous (OD) / DBO.

Mode « plan B » : paramétré par la littérature (coefficients_modele.csv) et utilisé en
**scénarios / analyse de sensibilité**, non en prédiction calibrée sur séries locales.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config
from ..indices import o2_saturation


def temp_correct(k20: float, theta: float, T: float) -> float:
    """Correction de température d'un coefficient cinétique : k(T) = k20 · θ^(T-20)."""
    return k20 * theta ** (T - 20.0)


@dataclass
class SPParams:
    """Paramètres du modèle Streeter-Phelps."""
    kd: float = config.DEFAULT_COEFFS["kd"]      # désoxygénation (1/j)
    ka: float = config.DEFAULT_COEFFS["ka"]      # réaération (1/j)
    L0: float = 20.0                              # DBO ultime initiale (mg/L)
    D0: float = 0.0                               # déficit initial d'OD (mg/L)
    T: float = 28.0                               # température (°C)
    S: float = 15.0                               # salinité (‰)
    u: float = 0.05                               # vitesse d'écoulement (m/s)

    def kd_T(self) -> float:
        return temp_correct(self.kd, config.DEFAULT_COEFFS["theta_kd"], self.T)

    def ka_T(self) -> float:
        return temp_correct(self.ka, config.DEFAULT_COEFFS["theta_ka"], self.T)

    def os(self) -> float:
        return float(o2_saturation(self.T, self.S))


def deficit(t: np.ndarray, p: SPParams) -> np.ndarray:
    """Déficit d'OD D(t) (mg/L) — solution analytique de Streeter-Phelps (t en jours)."""
    kd, ka = p.kd_T(), p.ka_T()
    t = np.asarray(t, dtype=float)
    if abs(ka - kd) < 1e-9:  # cas limite ka ≈ kd
        return (kd * p.L0 * t + p.D0) * np.exp(-ka * t)
    term = (kd * p.L0) / (ka - kd) * (np.exp(-kd * t) - np.exp(-ka * t))
    return term + p.D0 * np.exp(-ka * t)


def critical_time(p: SPParams) -> float:
    """Temps critique t_c (j) où le déficit d'OD est maximal."""
    kd, ka = p.kd_T(), p.ka_T()
    if abs(ka - kd) < 1e-9:
        return 1.0 / ka
    ratio = (ka / kd) * (1.0 - p.D0 * (ka - kd) / (kd * p.L0))
    if ratio <= 0:
        return float("nan")
    return 1.0 / (ka - kd) * np.log(ratio)


def simulate(p: SPParams, t_max_days: float = 30.0, n: int = 300) -> pd.DataFrame:
    """Simule l'évolution temporelle du déficit et de l'OD le long de l'écoulement.

    Renvoie un DataFrame : temps (j), distance (km, via u), DBO restante, déficit, OD.
    """
    t = np.linspace(0.0, t_max_days, n)
    D = deficit(t, p)
    os = p.os()
    do = np.clip(os - D, 0.0, None)
    bod = p.L0 * np.exp(-p.kd_T() * t)
    dist_km = p.u * t * 86400.0 / 1000.0  # m/s · s/j → km
    return pd.DataFrame({
        "temps_j": t,
        "distance_km": dist_km,
        "DBO_mg_L": bod,
        "deficit_mg_L": D,
        "OD_mg_L": do,
        "OD_sat_mg_L": os,
    })


def critical_summary(p: SPParams) -> dict[str, float]:
    """Indicateurs clés : t critique, déficit max, OD minimal, O2 saturation."""
    tc = critical_time(p)
    dmax = float(deficit(np.array([tc]), p)[0]) if np.isfinite(tc) else float("nan")
    os = p.os()
    return {
        "t_critique_j": tc,
        "deficit_max_mg_L": dmax,
        "OD_min_mg_L": os - dmax if np.isfinite(dmax) else float("nan"),
        "OD_sat_mg_L": os,
    }
