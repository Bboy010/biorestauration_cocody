"""Lecture et validation des fichiers de données (CSV ';')."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config

_COMPILED_COLS = {
    "source_id", "zone_station", "periode", "parametre",
    "valeur", "unite", "type_valeur", "note", "reference", "doi_ou_statut",
}


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    return pd.read_csv(path, sep=config.CSV_SEP, dtype=str).rename(columns=str.strip)


def load_compiled_data(path: Path | None = None, validate: bool = True) -> pd.DataFrame:
    """Charge `donnees_secondaires_compilees.csv` (valeurs publiées sourcées)."""
    df = _read(path or config.COMPILED_CSV)
    if validate:
        missing = _COMPILED_COLS - set(df.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes dans les données compilées : {sorted(missing)}")
    return df


def load_thresholds(path: Path | None = None) -> pd.DataFrame:
    """Charge `seuils_reference.csv` (grilles trophiques + valeurs guides)."""
    return _read(path or config.THRESHOLDS_CSV)


def load_coefficients(path: Path | None = None) -> pd.DataFrame:
    """Charge `coefficients_modele.csv` (coefficients-types du modèle)."""
    return _read(path or config.COEFFS_CSV)
