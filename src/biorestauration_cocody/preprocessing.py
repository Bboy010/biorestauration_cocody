"""Nettoyage et harmonisation des valeurs (gestion des intervalles, NA, typage)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# "12.3-45.6" ou "12-45" (intervalle de valeurs positives)
_RANGE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*$")
_NUM_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*$")


def parse_value_bounds(raw: str | float | None) -> tuple[float, float, float]:
    """Retourne (min, milieu, max) pour une valeur numérique ou un intervalle 'a-b'.

    Renvoie (nan, nan, nan) si la valeur est qualitative (ex. 'eutrophe', 'mauvaise').
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return (np.nan, np.nan, np.nan)
    s = str(raw).strip()
    m = _RANGE_RE.match(s)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        return (lo, (lo + hi) / 2.0, hi)
    m = _NUM_RE.match(s)
    if m:
        v = float(m.group(1))
        return (v, v, v)
    return (np.nan, np.nan, np.nan)


def parse_value(raw) -> float:
    """Valeur numérique représentative (milieu d'intervalle), sinon NaN."""
    return parse_value_bounds(raw)[1]


def add_numeric_columns(df: pd.DataFrame, col: str = "valeur") -> pd.DataFrame:
    """Ajoute `valeur_min`, `valeur_num`, `valeur_max` et `est_numerique`."""
    out = df.copy()
    bounds = out[col].apply(parse_value_bounds)
    out["valeur_min"] = bounds.apply(lambda t: t[0])
    out["valeur_num"] = bounds.apply(lambda t: t[1])
    out["valeur_max"] = bounds.apply(lambda t: t[2])
    out["est_numerique"] = out["valeur_num"].notna()
    return out


def numeric_table(df: pd.DataFrame) -> pd.DataFrame:
    """Sous-table des seules valeurs numériques (après add_numeric_columns)."""
    if "valeur_num" not in df.columns:
        df = add_numeric_columns(df)
    return df[df["est_numerique"]].copy()


def summarize_by_parameter(df: pd.DataFrame) -> pd.DataFrame:
    """Résumé (n, min, moyenne, max) par paramètre pour les valeurs numériques."""
    num = numeric_table(df)
    g = (
        num.groupby("parametre")["valeur_num"]
        .agg(n="count", minimum="min", moyenne="mean", maximum="max")
        .reset_index()
        .sort_values("parametre")
    )
    return g
