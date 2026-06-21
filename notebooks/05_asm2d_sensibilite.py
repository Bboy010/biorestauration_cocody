"""Sensibilité globale (Morris) + incertitude Monte-Carlo du modèle A2O/ASM2d.

Exécution : python3 03_analyses/notebooks/05_asm2d_sensibilite.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biorestauration_cocody import config  # noqa: E402
from biorestauration_cocody.influent import make_influent  # noqa: E402
from biorestauration_cocody import sensitivity as sa  # noqa: E402


def main() -> None:
    config.ensure_dirs()
    Cin = make_influent(COD=400.0, S_NH4=30.0, S_PO4=6.0)

    t0 = time.time()
    print("=== Criblage de Morris (mu_star = influence ; sigma = interactions) ===")
    morris = sa.morris_screening(Cin, N=8)
    for out, df in morris.items():
        print(f"\n-- {out} --")
        print(df.round(2).to_string(index=False))
        df.to_csv(config.OUT_DIR / f"asm2d_morris_{out.strip('%_')}.csv", sep=";", index=False)

    print(f"\n=== Incertitude Monte-Carlo (Latin Hypercube) ===")
    summary, draws = sa.monte_carlo(Cin, n=200)
    print(summary.round(2).to_string())
    summary.to_csv(config.OUT_DIR / "asm2d_montecarlo_resume.csv", sep=";")
    draws.to_csv(config.OUT_DIR / "asm2d_montecarlo_tirages.csv", sep=";", index=False)

    # Figure 1 : Morris mu_star par sortie
    _labels = {"DCO_%": "DCO (%)", "N_total_%": "N total (%)", "P_total_%": "P total (%)"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (out, df) in zip(axes, morris.items()):
        ax.barh(df["parametre"], df["mu_star"], color="tab:purple")
        ax.invert_yaxis()
        ax.set_title(f"Morris µ* — {_labels.get(out, out)}")
        ax.set_xlabel("µ* (influence)")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "asm2d_morris.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 2 : distributions Monte-Carlo (incertitude)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([draws["DCO_%"], draws["N_total_%"], draws["P_total_%"]],
               tick_labels=["DCO", "N total", "P total"])
    ax.set_ylabel("élimination (%)")
    ax.set_title("Incertitude Monte-Carlo des rendements (A2O / ASM2d)")
    fig.savefig(config.FIG_DIR / "asm2d_montecarlo.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nFigures -> {config.FIG_DIR / 'asm2d_morris.png'} ; {config.FIG_DIR / 'asm2d_montecarlo.png'}")
    print(f"Temps total : {time.time() - t0:.1f} s")
    print("OK.")


if __name__ == "__main__":
    main()
