"""Simulation ASM2d — configuration A2O (anaérobie -> anoxie -> aérobie).

Démontre l'élimination simultanée de DCO, N (dénitrification) et P (EBPR),
impossible en mono-réacteur aéré. Comparaison mono-CSTR vs A2O.

Exécution : python3 03_analyses/notebooks/03_asm2d_a2o.py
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
from biorestauration_cocody.models.asm2d import (  # noqa: E402
    ASM2dParams, Reactor, simulate, A2OTrain, simulate_a2o,
    removal_efficiencies, IDX,
)


def main() -> None:
    config.ensure_dirs()
    p = ASM2dParams()
    Cin = make_influent(COD=400.0, S_NH4=30.0, S_PO4=6.0)

    # --- Référence : mono-CSTR aéré ---
    r1 = Reactor(HRT=5.0, kLa=100.0, params=p)
    _, Csingle = simulate(r1, Cin, t_end=200.0)
    eff_single = removal_efficiencies(Cin, Csingle[:, -1], p)

    # --- A2O ---
    train = A2OTrain(HRT_total=8.0, kLa_aer=100.0, r_IR=3.0, r_RAS=1.0, Q_w=0.03, params=p)
    t, C, eff_out = simulate_a2o(train, Cin, t_end=400.0)
    eff_a2o = removal_efficiencies(Cin, eff_out, p)

    print("=== Comparaison des rendements (%) : mono-CSTR vs A2O ===")
    comp = pd.DataFrame({"mono_CSTR": eff_single, "A2O": eff_a2o})
    print(comp.round(2).to_string())

    print("\n=== Concentrations par bassin A2O (état stationnaire, g/m³) ===")
    zones = ["Anaérobie", "Anoxie", "Aérobie"]
    show = ["S_O2", "S_F", "S_A", "S_NH4", "S_NO3", "S_PO4", "X_PAO", "X_PP", "X_AUT", "X_H"]
    tbl = pd.DataFrame(
        {z: {k: round(float(C[i, IDX[k], -1]), 2) for k in show} for i, z in enumerate(zones)}
    )
    print(tbl.to_string())

    print("\n=== Effluent A2O (sortie clarificateur, g/m³) ===")
    for k in ["S_F", "S_A", "S_I", "S_NH4", "S_NO3", "S_PO4"]:
        print(f"  {k:6s} = {eff_out[IDX[k]]:.3f}")

    # --- Config A2O « de conception » (capacité PP réaliste + purge accrue) ---
    p_design = ASM2dParams(); p_design.K_MAX = 0.65
    train_d = A2OTrain(HRT_total=8.0, kLa_aer=100.0, r_IR=3.0, r_RAS=1.0, Q_w=0.10, params=p_design)
    _, _, eff_d = simulate_a2o(train_d, Cin, t_end=500.0)
    eff_design = removal_efficiencies(Cin, eff_d, p_design)
    print("\n=== Config A2O de conception (K_MAX=0.65, Q_w=0.10) ===")
    print({k: round(v, 1) for k, v in eff_design.items()})

    # --- Sensibilité : SRT (purge Q_w) x capacité de stockage du P (K_MAX) ---
    print("\n=== Sensibilité de l'élimination du P (Q_w x K_MAX) ===")
    rows = []
    for Qw in (0.02, 0.05, 0.10):
        for Kmax in (0.34, 0.65):
            pp = ASM2dParams(); pp.K_MAX = Kmax
            tr = A2OTrain(HRT_total=8.0, kLa_aer=100.0, r_IR=3.0, r_RAS=1.0, Q_w=Qw, params=pp)
            _, _, ef = simulate_a2o(tr, Cin, t_end=500.0)
            e = removal_efficiencies(Cin, ef, pp)
            rows.append({"Q_w": Qw, "K_MAX": Kmax, "DCO_%": round(e["DCO_%"], 1),
                         "N_total_%": round(e["N_total_%"], 1), "P_total_%": round(e["P_total_%"], 1),
                         "NH4_%": round(e["NH4_%"], 1), "PO4_eff": round(ef[IDX["S_PO4"]], 2)})
    sweep = pd.DataFrame(rows)
    print(sweep.to_string(index=False))

    # --- Sauvegardes ---
    comp.to_csv(config.OUT_DIR / "asm2d_a2o_vs_mono.csv", sep=";")
    tbl.to_csv(config.OUT_DIR / "asm2d_a2o_par_bassin.csv", sep=";")
    sweep.to_csv(config.OUT_DIR / "asm2d_a2o_sensibilite_P.csv", sep=";", index=False)
    pd.DataFrame([eff_design]).to_csv(config.OUT_DIR / "asm2d_a2o_design.csv", sep=";", index=False)

    # --- Figure : dynamique des nutriments dans le bassin aérobie + effluent ---
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for k in ["S_NH4", "S_NO3", "S_PO4"]:
        ax[0].plot(t, C[2, IDX[k], :], label=k)
    ax[0].set_title("A2O — nutriments dans le bassin aérobie")
    ax[0].set_xlabel("temps (j)"); ax[0].set_ylabel("g/m³"); ax[0].legend()

    labels = ["DCO", "N total", "P total", "NH4", "PO4"]
    keys = ["DCO_%", "N_total_%", "P_total_%", "NH4_%", "PO4_%"]
    x = np.arange(len(labels)); w = 0.38
    ax[1].bar(x - w/2, [eff_single[k] for k in keys], w, label="mono-CSTR")
    ax[1].bar(x + w/2, [eff_a2o[k] for k in keys], w, label="A2O")
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels, rotation=20)
    ax[1].set_ylabel("élimination (%)"); ax[1].set_title("Rendements : mono-CSTR vs A2O")
    ax[1].axhline(0, color="k", lw=0.6); ax[1].legend()
    fig.savefig(config.FIG_DIR / "asm2d_a2o_comparaison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure -> {config.FIG_DIR / 'asm2d_a2o_comparaison.png'}")
    print("OK.")


if __name__ == "__main__":
    main()
