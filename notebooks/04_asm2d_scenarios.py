"""Scénarios de biorestauration (A2O / ASM2d) — comparaison des leviers.

Exécution : python3 03_analyses/notebooks/04_asm2d_scenarios.py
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

from biorestauration_cocody import config  # noqa: E402
from biorestauration_cocody.influent import make_influent  # noqa: E402
from biorestauration_cocody.asm2d_scenarios import run_scenarios  # noqa: E402


def main() -> None:
    config.ensure_dirs()
    Cin = make_influent(COD=400.0, S_NH4=30.0, S_PO4=6.0)
    df = run_scenarios(Cin)
    print("=== Scénarios de biorestauration (rendements % et effluent g/m³) ===")
    print(df.to_string(index=False))

    df.to_csv(config.OUT_DIR / "asm2d_scenarios.csv", sep=";", index=False)

    # Figure : rendements DCO/N/P par scénario
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(df)); w = 0.26
    ax.bar(x - w, df["DCO_%"], w, label="DCO")
    ax.bar(x, df["N_total_%"], w, label="N total")
    ax.bar(x + w, df["P_total_%"], w, label="P total")
    ax.set_xticks(x); ax.set_xticklabels(df["scenario"], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("élimination (%)"); ax.set_ylim(0, 100)
    ax.set_title("Scénarios de biorestauration (A2O / ASM2d) — baie de Cocody")
    ax.legend()
    fig.savefig(config.FIG_DIR / "asm2d_scenarios.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure -> {config.FIG_DIR / 'asm2d_scenarios.png'}")
    print("OK.")


if __name__ == "__main__":
    main()
