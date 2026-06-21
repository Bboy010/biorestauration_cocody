"""Simulation ASM2d de référence — unité de biorestauration (CSTR) traitant l'eau de la baie.

Exécution :
    python3 03_analyses/notebooks/02_asm2d_reference.py

Produit : sorties dans 03_analyses/out/ et figures dans 04_figures/.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from biorestauration_cocody import config  # noqa: E402
from biorestauration_cocody.influent import make_influent  # noqa: E402
from biorestauration_cocody.models import asm2d  # noqa: E402
from biorestauration_cocody.models.asm2d import (  # noqa: E402
    ASM2dParams, Reactor, simulate, removal_efficiencies, IDX, COMPONENTS,
)


def main() -> None:
    config.ensure_dirs()
    p = ASM2dParams()

    # --- Influent : eau de baie urbaine (valeurs par défaut à sourcer) ---
    Cin = make_influent(COD=400.0, S_NH4=30.0, S_PO4=6.0)
    print("=== Influent ASM2d (g/m³) ===")
    for k in ["S_F", "S_A", "S_I", "X_S", "X_I", "S_NH4", "S_PO4"]:
        print(f"  {k:6s} = {Cin[IDX[k]]:.2f}")
    print(f"  DCO_tot = {asm2d.total_COD(Cin):.1f} | N_tot = {asm2d.total_N(Cin, p):.1f} | "
          f"P_tot = {asm2d.total_P(Cin, p):.1f}")

    # --- Réacteur de référence : unité aérée, HRT = 5 j ---
    reactor = Reactor(HRT=5.0, kLa=100.0, SO2_sat=8.0, params=p)
    t, C = simulate(reactor, Cin, t_end=200.0)
    Cout = C[:, -1]

    print("\n=== Sortie à l'état stationnaire (g/m³) ===")
    for k in ["S_O2", "S_F", "S_A", "S_NH4", "S_NO3", "S_PO4", "X_H", "X_AUT", "X_PAO"]:
        print(f"  {k:6s} = {Cout[IDX[k]]:.3f}")

    eff = removal_efficiencies(Cin, Cout, p)
    print("\n=== Rendements d'élimination ===")
    for k, v in eff.items():
        print(f"  {k:16s} = {v:.2f}")

    # --- Sensibilité opérationnelle : aération et temps de séjour ---
    print("\n=== Réponse à l'aération (kLa) et au temps de séjour (HRT) ===")
    rows = []
    for kLa in (0.0, 20.0, 100.0):
        for HRT in (2.0, 5.0, 10.0):
            r = Reactor(HRT=HRT, kLa=kLa, SO2_sat=8.0, params=p)
            _, Cs = simulate(r, Cin, t_end=200.0)
            e = removal_efficiencies(Cin, Cs[:, -1], p)
            rows.append({"kLa": kLa, "HRT": HRT, **{k: round(v, 1) for k, v in e.items()}})
    grid = pd.DataFrame(rows)
    print(grid.to_string(index=False))

    # --- Sauvegardes ---
    df_t = pd.DataFrame(C.T, columns=COMPONENTS); df_t.insert(0, "temps_j", t)
    df_t.to_csv(config.OUT_DIR / "asm2d_reference_timeseries.csv", sep=";", index=False)
    grid.to_csv(config.OUT_DIR / "asm2d_grille_kLa_HRT.csv", sep=";", index=False)
    pd.DataFrame([eff]).to_csv(config.OUT_DIR / "asm2d_reference_rendements.csv", sep=";", index=False)

    # --- Figure : dynamique des principales variables ---
    fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for k in ["S_NH4", "S_NO3", "S_PO4"]:
        ax[0].plot(t, C[IDX[k]], label=k)
    ax[0].set_ylabel("N, P (g/m³)"); ax[0].legend(); ax[0].set_title("ASM2d — nutriments (CSTR aéré, HRT=5 j)")
    for k in ["S_O2", "S_F", "S_A"]:
        ax[1].plot(t, C[IDX[k]], label=k)
    ax[1].set_ylabel("O2, DCO soluble (g/m³)"); ax[1].set_xlabel("temps (j)"); ax[1].legend()
    fig.savefig(config.FIG_DIR / "asm2d_reference_dynamique.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigures -> {config.FIG_DIR / 'asm2d_reference_dynamique.png'}")
    print("OK.")


if __name__ == "__main__":
    main()
