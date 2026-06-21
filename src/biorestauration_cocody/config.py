"""Configuration : chemins du projet, coefficients et seuils par defaut."""
from __future__ import annotations

from pathlib import Path

# Racine du depot :  <ROOT>/src/biorestauration_cocody/config.py
#   parents[0] = src/biorestauration_cocody/
#   parents[1] = src/
#   parents[2] = ROOT/
ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = ROOT / "data"
FIG_DIR:  Path = ROOT / "figures"
OUT_DIR:  Path = ROOT / "out"

# Fichiers d'entree
COMPILED_CSV:   Path = DATA_DIR / "donnees_secondaires_compilees.csv"
THRESHOLDS_CSV: Path = DATA_DIR / "seuils_reference.csv"
COEFFS_CSV:     Path = DATA_DIR / "coefficients_modele.csv"

CSV_SEP: str = ";"

# Coefficients par defaut (Chapra 2008 / litterature)
DEFAULT_COEFFS: dict[str, float] = {
    "kd":       0.23,   # desoxygénation (1/j)
    "ka":       0.40,   # reaeration (1/j)
    "kr":       0.23,   # elimination DBO (1/j)
    "theta_kd": 1.047,
    "theta_ka": 1.024,
    "T_ref":    20.0,
}


def ensure_dirs() -> None:
    """Cree les dossiers de sortie si absents."""
    for d in (FIG_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
