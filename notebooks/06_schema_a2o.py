"""Génère le schéma du procédé A²O (Figure 2.1 du mémoire).

Exécution : python3 03_analyses/notebooks/06_schema_a2o.py
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from biorestauration_cocody import config

FIG = config.FIG_DIR


def draw_box(ax, x, y, w, h, color, label, sublabel=""):
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                   facecolor=color, edgecolor="black", linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2 + (0.06 if sublabel else 0), label,
            ha="center", va="center", fontsize=10, fontweight="bold")
    if sublabel:
        ax.text(x + w / 2, y + h / 2 - 0.06, sublabel,
                ha="center", va="center", fontsize=8, color="#444444")


def arrow(ax, x1, y1, x2, y2, label="", color="black", lw=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.04, label, ha="center", va="bottom", fontsize=7.5, color=color)


def main():
    config.ensure_dirs()
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.5)
    ax.axis("off")
    ax.set_facecolor("#f8f8f8"); fig.patch.set_facecolor("#f8f8f8")

    # ── Influent ──
    ax.text(0.15, 2.75, "Influent\n(eaux de\nla baie)", ha="center", va="center",
            fontsize=9, bbox=dict(boxstyle="round", fc="#EEEEEE", ec="gray"))

    # ── Bassins ──
    draw_box(ax, 1.0, 1.5, 2.2, 2.5, "#C8E6C9", "ANAÉROBIE", "15 % V")
    draw_box(ax, 4.0, 1.5, 2.2, 2.5, "#BBDEFB", "ANOXIQUE",  "35 % V")
    draw_box(ax, 7.0, 1.5, 2.2, 2.5, "#B3E5FC", "AÉROBIE",   "50 % V")

    # ── Clarificateur ──
    draw_box(ax, 10.2, 1.5, 1.8, 2.5, "#FFF9C4", "CLARIF.", "")

    # ── Effluent ──
    ax.text(12.5, 2.75, "Effluent\ntraité", ha="center", va="center",
            fontsize=9, bbox=dict(boxstyle="round", fc="#E8F5E9", ec="#388E3C"))

    # ── Flux principaux ──
    arrow(ax, 0.55, 2.75, 1.0,  2.75, "Q_in")                        # influent → B1
    arrow(ax, 3.2,  2.75, 4.0,  2.75, "Q1")                          # B1 → B2
    arrow(ax, 6.2,  2.75, 7.0,  2.75, "Q2")                          # B2 → B3
    arrow(ax, 9.2,  2.75, 10.2, 2.75, "Qc")                          # B3 → clarif.
    arrow(ax, 12.0, 2.75, 12.5, 2.75)                                 # clarif. → effluent

    # ── Recirculation interne IR (B3 → B2) ──
    ax.annotate("", xy=(6.2, 3.4), xytext=(9.2, 3.4),
                arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=1.8,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(7.7, 4.3, "IR = 3 × Q_in  |  NO₃⁻ → zone anoxique",
            ha="center", va="center", fontsize=7.5, color="#1565C0")

    # ── Recirculation des boues RAS (sous-verse → B1) ──
    ax.annotate("", xy=(1.5, 1.5), xytext=(10.7, 1.5),
                arrowprops=dict(arrowstyle="-|>", color="#6A1B9A", lw=1.8,
                                connectionstyle="arc3,rad=0.3"))
    ax.text(6.1, 0.55, "Recirculation des boues RAS (r_RAS = 1 × Q_in)",
            ha="center", va="center", fontsize=7.5, color="#6A1B9A")

    # ── Purge ──
    arrow(ax, 10.7, 1.5, 10.7, 0.85, "Purge\nQ_w = 0,10 Q_in", color="#B71C1C", lw=1.2)

    # ── Aération ──
    for xc in [8.1, 8.6, 9.0]:
        ax.annotate("", xy=(xc, 1.5), xytext=(xc, 1.1),
                    arrowprops=dict(arrowstyle="-|>", color="#0288D1", lw=1.2))
    ax.text(8.6, 0.88, "Aération (kLa = 100 j⁻¹)", ha="center", va="top",
            fontsize=7.5, color="#0288D1")

    # ── Macrophytes (phytoremédiation) ──
    ax.text(8.1, 5.1, "Macrophytes (phytoremédiation)\nk_phyto_N = 0,5 j⁻¹  |  k_phyto_P = 0,3 j⁻¹",
            ha="center", va="center", fontsize=7.5, color="#2E7D32",
            bbox=dict(boxstyle="round", fc="#F1F8E9", ec="#66BB6A", alpha=0.9))
    # flèche macrophytes vers bassin aérobie
    ax.annotate("", xy=(8.1, 4.0), xytext=(8.1, 4.85),
                arrowprops=dict(arrowstyle="-|>", color="#2E7D32", lw=1.2))

    # ── Recirculation interne IR (B3 → B2) — libellé séparé ──
    legend_items = [
        mpatches.Patch(fc="#C8E6C9", ec="black", label="Anaérobie : fermentation, déstockage PP (EBPR)"),
        mpatches.Patch(fc="#BBDEFB", ec="black", label="Anoxique : dénitrification (NO₃⁻ → N₂)"),
        mpatches.Patch(fc="#B3E5FC", ec="black", label="Aérobie : nitrification, restockage PP, croissance PAO"),
    ]
    ax.legend(handles=legend_items, loc="upper left", fontsize=7.5,
              framealpha=0.9, bbox_to_anchor=(0.0, 1.0))

    ax.set_title("Figure 2.1 — Schéma du procédé A²O (train de biorestauration ASM2d)",
                 fontsize=11, fontweight="bold", pad=10)

    out = FIG / "schema_a2o.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure generee -> {out}")


if __name__ == "__main__":
    main()
