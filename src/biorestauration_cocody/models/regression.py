"""Modèle statistique : régression linéaire multiple + validation (small-data).

Livrable central du plan B. Fonctionnel dès qu'une table tidy station×date est fournie
(colonnes = descripteurs + cible). En attendant les données, utilisable sur tout DataFrame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# --- Métriques ---
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot else float("nan")


def nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Nash-Sutcliffe Efficiency (équivalent au R² pour 1:1)."""
    return r2(y_true, y_pred)  # même formule (1 - SSres/SStot)


@dataclass
class FitResult:
    model: object
    predictors: list[str]
    target: str
    coefficients: dict[str, float]
    metrics: dict[str, float]


def fit_multiple_regression(df: pd.DataFrame, target: str,
                            predictors: list[str]) -> FitResult:
    """Ajuste une régression linéaire multiple (OLS via statsmodels)."""
    import statsmodels.api as sm

    data = df[[target, *predictors]].dropna()
    X = sm.add_constant(data[predictors])
    y = data[target]
    model = sm.OLS(y, X).fit()
    y_pred = model.predict(X)
    return FitResult(
        model=model,
        predictors=predictors,
        target=target,
        coefficients=model.params.to_dict(),
        metrics={"R2": r2(y, y_pred), "RMSE": rmse(y, y_pred), "n": len(data)},
    )


def cross_validate(df: pd.DataFrame, target: str, predictors: list[str],
                   k: int = 5, seed: int = 42) -> dict[str, float]:
    """Validation croisée k-fold d'une régression linéaire (small-data friendly)."""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold

    data = df[[target, *predictors]].dropna()
    X, y = data[predictors].to_numpy(), data[target].to_numpy()
    k = min(k, len(data)) if len(data) > 1 else 2
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    r2s, rmses = [], []
    for tr, te in kf.split(X):
        m = LinearRegression().fit(X[tr], y[tr])
        pred = m.predict(X[te])
        r2s.append(r2(y[te], pred))
        rmses.append(rmse(y[te], pred))
    return {"R2_cv_moyen": float(np.mean(r2s)), "RMSE_cv_moyen": float(np.mean(rmses)),
            "k": k, "n": len(data)}


def bootstrap_ci(df: pd.DataFrame, target: str, predictors: list[str],
                 n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Intervalles de confiance bootstrap (2,5–97,5 %) des coefficients."""
    import statsmodels.api as sm

    rng = np.random.default_rng(seed)
    data = df[[target, *predictors]].dropna().reset_index(drop=True)
    coefs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(data), len(data))
        d = data.iloc[idx]
        X = sm.add_constant(d[predictors])
        m = sm.OLS(d[target], X).fit()
        coefs.append(m.params)
    cdf = pd.DataFrame(coefs)
    return pd.DataFrame({
        "moyenne": cdf.mean(),
        "ic_2.5": cdf.quantile(0.025),
        "ic_97.5": cdf.quantile(0.975),
    })
