# biorestauration_cocody

**ASM2d/A²O mechanistic bioremediation model — Cocody Bay, Ébrié Lagoon (Abidjan)**

![Tests](https://github.com/VOTRE_NOM_GITHUB/biorestauration_cocody/actions/workflows/tests.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## Overview

This repository contains the Python implementation of a **mechanistic bioremediation model**
for Cocody Bay (Ébrié Lagoon, Abidjan, Côte d'Ivoire), developed as part of a Master
in Hydrobiology / Water Engineering at Université Nangui Abrogoua (2026).

The model is based on **ASM2d** (Activated Sludge Model No. 2d, IWA — Henze et al., 2000)
configured as an **A²O train** (anaerobic → anoxic → aerobic), parameterized from IWA
reference values and validated by plausibility against published ranges for the Ébrié Lagoon.

---

## Key Results

| Metric | Mono-CSTR (reference) | A²O design |
|--------|----------------------|------------|
| COD removal | 47.0 % | **94.9 %** |
| Total N removal | 3.3 % | **81.4 %** |
| Total P removal | ≈ 0 % | **69.8 %** |

**Best bioremediation scenario:** Phytoremediation (aquatic macrophytes as polishing stage)
→ N: 86.7 %, P: 90.2 %, effluent PO₄: 0.94 mg/L (meets Ivorian standard ≤ 2 mg/L).

**Key finding:** Non-targeted bioaugmentation *degrades* phosphorus removal (46.2 %)
due to competition between heterotrophs and PAO for acetate in the anaerobic zone.

---

## Installation

```bash
git clone https://github.com/VOTRE_NOM_GITHUB/biorestauration_cocody.git
cd biorestauration_cocody
pip install -r requirements.txt
pip install -e .          # installe le paquet en mode editable
```

Python 3.11+ required.

---

## Reproducing the Results

Run the notebooks in this order (each takes seconds, except notebook 05 ~3 min):

```bash
python notebooks/02_asm2d_reference.py    # Reference mono-CSTR simulation
python notebooks/03_asm2d_a2o.py          # A2O design results
python notebooks/04_asm2d_scenarios.py    # 6 bioremediation scenarios
python notebooks/05_asm2d_sensibilite.py  # Morris + Monte-Carlo sensitivity (~3 min)
python notebooks/06_schema_a2o.py         # A2O process diagram (Figure 2.1)
```

Outputs (CSV tables + PNG figures) are written to `out/` and `figures/`.

Notebook `01_diagnostic.py` runs a general water quality diagnostic
(Streeter-Phelps, Carlson TSI index) on the compiled secondary data.

---

## Repository Structure

```
biorestauration_cocody/
├── src/
│   └── biorestauration_cocody/   # Python package
│       ├── models/
│       │   └── asm2d.py          # ASM2d core model (15 state variables)
│       ├── influent.py           # Influent characterization (COD fractionation)
│       ├── asm2d_scenarios.py    # 6 bioremediation scenarios
│       ├── sensitivity.py        # Morris screening + Monte-Carlo LHS
│       ├── config.py             # Paths and default coefficients
│       └── [other modules]
├── notebooks/                    # Executable scripts (run in order 01→06)
├── tests/
│   └── test_basic.py             # 5 unit tests
├── data/                         # Compiled secondary data (CSV)
│   ├── donnees_secondaires_compilees.csv
│   ├── coefficients_modele.csv
│   └── seuils_reference.csv
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── CITATION.cff
```

---

## Model Description

The model implements **15 ASM2d state variables** and **17 biokinetic processes** covering:
- Heterotrophic aerobic/anoxic growth and endogenous decay
- Autotrophic nitrification (Nitrosomonas/Nitrobacter)
- Enhanced Biological Phosphorus Removal (EBPR) via PAO/PP/PHA cycle
- First-order phytoremediation kinetics (k_phyto_N = 0.5 d⁻¹, k_phyto_P = 0.3 d⁻¹)

The A²O train is configured as 3 CSTRs in series:
- **Anaerobic** (15 % V): fermentation, PP release, EBPR initiation
- **Anoxic** (35 % V): denitrification, internal recycle (IR = 3×Q_in)
- **Aerobic** (50 % V): nitrification, PP uptake, biomass growth
- **Clarifier**: sludge return (RAS = 1×Q_in), waste sludge (Q_w = 0.10×Q_in)

ODEs are solved with `scipy.integrate.solve_ivp` (BDF method for stiff systems).

---

## Sensitivity Analysis

Global sensitivity analysis over 8 parameters (±30% around IWA defaults):
- **COD removal**: robust (σ = 0.03 %) — μ_H dominant
- **N removal**: robust (σ = 0.47 %) — μ_AUT dominant (nitrification bottleneck)
- **P removal**: uncertain (σ = 13.3 %, range [40–84 %]) — q_PP, μ_PAO, K_MAX

Phosphorus uncertainty is irreducible without local PAO measurements.

---

## Citation

If you use this model, please cite:

> SANGARE A., OUATTARA K. N. et Hongo K. A. (2026). *Développement d'un modèle de biorestauration des eaux
> de la baie de Cocody (lagune Ébrié, Abidjan)*. Mémoire de Master en Hydrobiologie /
> Génie de l'eau, Université Nangui Abrogoua, Abidjan, Côte d'Ivoire.
> Code disponible : https://github.com/Bboy010/biorestauration_cocody

Also cite the underlying model:

> Henze, M., Gujer, W., Mino, T., & van Loosdrecht, M. C. M. (2000).
> *Activated Sludge Models ASM1, ASM2, ASM2d and ASM3*. IWA Publishing.
> https://doi.org/10.2166/9781780402000

---

## License

MIT © 2026 SANGARE & [Hongo](https://github.com/Bboy010/), Université Nangui Abrogoua
