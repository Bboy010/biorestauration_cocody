"""Tests unitaires de base du paquet biorestauration_cocody."""
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from biorestauration_cocody import preprocessing, indices  # noqa: E402
from biorestauration_cocody.models import streeter_phelps as sp  # noqa: E402
from biorestauration_cocody.models import regression as reg  # noqa: E402


def test_parse_value_bounds():
    assert preprocessing.parse_value("28.6-29.0") == 28.8
    assert preprocessing.parse_value("5.75") == 5.75
    assert np.isnan(preprocessing.parse_value("eutrophe"))


def test_o2_saturation_decroit_avec_T():
    # O2 à saturation diminue quand la température augmente
    assert indices.o2_saturation(25, 0) > indices.o2_saturation(30, 0)
    # et diminue avec la salinité
    assert indices.o2_saturation(28, 0) > indices.o2_saturation(28, 35)


def test_tsi_classification():
    assert indices.classify_tsi(35) == "oligotrophe"
    assert indices.classify_tsi(60) == "eutrophe"


def test_streeter_phelps_deficit_positif():
    p = sp.SPParams(L0=20, D0=0, T=28, ka=0.4, kd=0.23)
    t = np.linspace(0, 20, 50)
    D = sp.deficit(t, p)
    assert (D >= -1e-9).all()
    assert np.isfinite(sp.critical_time(p))


def test_metrics_parfait():
    y = np.array([1.0, 2.0, 3.0])
    assert reg.r2(y, y) == 1.0
    assert reg.rmse(y, y) == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("Tous les tests OK.")
