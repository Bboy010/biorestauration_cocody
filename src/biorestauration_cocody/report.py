"""Génération d'un rapport de diagnostic automatique (Markdown)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from . import config


def _to_table(df: pd.DataFrame) -> str:
    """Table Markdown si `tabulate` est dispo, sinon repli en texte monospace."""
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def build_markdown_report(param_summary: pd.DataFrame,
                          scenario_summary: pd.DataFrame,
                          figures: list[Path],
                          filename: str = "rapport_diagnostic.md") -> Path:
    """Écrit un rapport Markdown synthétique dans 03_analyses/out/."""
    config.ensure_dirs()
    path = config.OUT_DIR / filename
    lines = [
        f"# Rapport de diagnostic automatique — {date.today().isoformat()}",
        "",
        "> Généré par `biorestauration_cocody` (mode plan B, données secondaires).",
        "",
        "## 1. Couverture des données numériques (par paramètre)",
        "",
        _to_table(param_summary),
        "",
        "## 2. Scénarios de biorestauration (simulateur Streeter-Phelps)",
        "",
        _to_table(scenario_summary.round(3)),
        "",
        "## 3. Figures générées",
        "",
    ]
    for f in figures:
        rel = f.name
        lines.append(f"- ![{rel}](../../04_figures/{rel})")
    lines += [
        "",
        "## 4. Avertissement",
        "Données secondaires agrégées + coefficients de littérature : résultats **illustratifs / "
        "sensibilité**, à interpréter avec prudence (cf. PIPELINE.md §6).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
