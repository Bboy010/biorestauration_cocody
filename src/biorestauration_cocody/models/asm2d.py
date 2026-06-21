"""ASM2d — Activated Sludge Model No. 2d (Henze et al., 1999/2000), implémentation Python.

Modèle mécaniste C/N/P pour la biorestauration : croissance hétérotrophe (aérobie + anoxie),
hydrolyse, fermentation, nitrification (autotrophes), élimination biologique du phosphore (PAO/PP/PHA),
lyses. Réacteur **CSTR** (complètement mélangé) avec aération optionnelle (kLa).

⚠️ Paramètres par défaut ≈ IWA 20 °C (à citer depuis Henze et al., 2000 et à vérifier pour le mémoire).
Mode « plan B » : utilisé en simulation de scénarios + analyse de sensibilité (pas de calibration locale).

Unités : COD/biomasses en g COD/m³ ; N en g N/m³ ; P en g P/m³ ; O2 en g O2/m³ ; temps en jours.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

# --- Indices des variables d'état ---
COMPONENTS = [
    "S_O2", "S_F", "S_A", "S_I", "S_NH4", "S_NO3", "S_N2", "S_PO4",
    "X_I", "X_S", "X_H", "X_PAO", "X_PP", "X_PHA", "X_AUT",
]
IDX = {name: i for i, name in enumerate(COMPONENTS)}
N_STATES = len(COMPONENTS)


@dataclass
class ASM2dParams:
    """Paramètres stœchiométriques, de composition et cinétiques (défauts ≈ IWA, 20 °C)."""
    # --- Composition (g N ou g P / g COD) ---
    iN_SF: float = 0.03; iN_SI: float = 0.01; iN_XS: float = 0.04; iN_XI: float = 0.03; iN_BM: float = 0.07
    iP_SF: float = 0.01; iP_SI: float = 0.0; iP_XS: float = 0.01; iP_XI: float = 0.01; iP_BM: float = 0.02
    # --- Stœchiométrie ---
    f_SI: float = 0.0       # fraction de S_I produite à l'hydrolyse
    Y_H: float = 0.625      # rendement hétérotrophe (g COD/g COD)
    f_XI: float = 0.10      # fraction inerte produite à la lyse
    Y_PAO: float = 0.625    # rendement PAO
    Y_PO4: float = 0.40     # P libéré par PHA stocké (g P/g COD)
    Y_PHA: float = 0.20     # PHA requis pour stocker PP (g COD/g P)
    Y_A: float = 0.24       # rendement autotrophe (g COD/g N)
    # --- Cinétique : hydrolyse ---
    K_h: float = 3.0; eta_NO3_hyd: float = 0.6; eta_fe_hyd: float = 0.4
    K_O2_hyd: float = 0.2; K_NO3_hyd: float = 0.5; K_X: float = 0.1
    # --- Cinétique : hétérotrophes ---
    mu_H: float = 6.0; q_fe: float = 3.0; eta_NO3_H: float = 0.8; b_H: float = 0.4
    K_O2_H: float = 0.2; K_F: float = 4.0; K_fe: float = 4.0; K_A_H: float = 4.0
    K_NO3_H: float = 0.5; K_NH4_H: float = 0.05; K_P_H: float = 0.01; K_ALK_H: float = 0.1
    # --- Cinétique : PAO (EBPR) ---
    q_PHA: float = 3.0; q_PP: float = 1.5; mu_PAO: float = 1.0
    b_PAO: float = 0.2; b_PP: float = 0.2; b_PHA: float = 0.2
    K_O2_PAO: float = 0.2; K_A_PAO: float = 4.0; K_NH4_PAO: float = 0.05; K_P_PAO: float = 0.01
    K_PS: float = 0.2; K_PP: float = 0.01; K_MAX: float = 0.34; K_IPP: float = 0.02; K_PHA: float = 0.01
    # --- Cinétique : autotrophes (nitrification) ---
    mu_AUT: float = 1.0; b_AUT: float = 0.15
    K_O2_AUT: float = 0.5; K_NH4_AUT: float = 1.0; K_P_AUT: float = 0.01
    # --- Divers ---
    i_COD_NO3: float = 2.86  # g COD/g N (équivalent O2 du nitrate)


def _M(S, K):
    """Terme de Monod S/(K+S), robuste aux valeurs négatives transitoires."""
    S = np.maximum(S, 0.0)
    return S / (K + S + 1e-12)


def _I(K, S):
    """Terme d'inhibition K/(K+S)."""
    S = np.maximum(S, 0.0)
    return K / (K + S + 1e-12)


def derivatives(C: np.ndarray, p: ASM2dParams) -> np.ndarray:
    """Terme de réaction dC/dt (sans transport), en g/m³/j."""
    C = np.maximum(C, 0.0)
    (SO2, SF, SA, SI, SNH4, SNO3, SN2, SPO4,
     XI, XS, XH, XPAO, XPP, XPHA, XAUT) = C
    d = np.zeros(N_STATES)

    SF_SA = SF + SA + 1e-12
    XS_XH = XS / (XH + 1e-12)
    XPP_PAO = XPP / (XPAO + 1e-12)
    XPHA_PAO = XPHA / (XPAO + 1e-12)

    # ---------------- Hydrolyse ----------------
    common_h = _M(XS_XH, p.K_X) * XH
    rho1 = p.K_h * _M(SO2, p.K_O2_hyd) * common_h
    rho2 = p.K_h * p.eta_NO3_hyd * _I(p.K_O2_hyd, SO2) * _M(SNO3, p.K_NO3_hyd) * common_h
    rho3 = p.K_h * p.eta_fe_hyd * _I(p.K_O2_hyd, SO2) * _I(p.K_NO3_hyd, SNO3) * common_h
    rho_hyd = rho1 + rho2 + rho3
    # XS -> (1-fSI) SF + fSI SI ; libération N, P
    d[IDX["X_S"]] -= rho_hyd
    d[IDX["S_F"]] += (1 - p.f_SI) * rho_hyd
    d[IDX["S_I"]] += p.f_SI * rho_hyd
    d[IDX["S_NH4"]] += (p.iN_XS - (1 - p.f_SI) * p.iN_SF - p.f_SI * p.iN_SI) * rho_hyd
    d[IDX["S_PO4"]] += (p.iP_XS - (1 - p.f_SI) * p.iP_SF - p.f_SI * p.iP_SI) * rho_hyd

    # ------------- Hétérotrophes -------------
    nut_H = _M(SNH4, p.K_NH4_H) * _M(SPO4, p.K_P_H)
    # croissance aérobie sur S_F et S_A
    rho4 = p.mu_H * _M(SO2, p.K_O2_H) * _M(SF, p.K_F) * (SF / SF_SA) * nut_H * XH
    rho5 = p.mu_H * _M(SO2, p.K_O2_H) * _M(SA, p.K_A_H) * (SA / SF_SA) * nut_H * XH
    # croissance anoxie (dénitrification)
    rho6 = p.mu_H * p.eta_NO3_H * _I(p.K_O2_H, SO2) * _M(SNO3, p.K_NO3_H) * _M(SF, p.K_F) * (SF / SF_SA) * nut_H * XH
    rho7 = p.mu_H * p.eta_NO3_H * _I(p.K_O2_H, SO2) * _M(SNO3, p.K_NO3_H) * _M(SA, p.K_A_H) * (SA / SF_SA) * nut_H * XH
    # fermentation S_F -> S_A
    rho8 = p.q_fe * _I(p.K_O2_H, SO2) * _I(p.K_NO3_H, SNO3) * _M(SF, p.K_fe) * XH
    # lyse
    rho9 = p.b_H * XH

    invY = 1.0 / p.Y_H
    # aérobie SF
    d[IDX["X_H"]] += rho4; d[IDX["S_F"]] -= invY * rho4
    d[IDX["S_O2"]] -= (1 - p.Y_H) / p.Y_H * rho4
    d[IDX["S_NH4"]] += (p.iN_SF * invY - p.iN_BM) * rho4
    d[IDX["S_PO4"]] += (p.iP_SF * invY - p.iP_BM) * rho4
    # aérobie SA
    d[IDX["X_H"]] += rho5; d[IDX["S_A"]] -= invY * rho5
    d[IDX["S_O2"]] -= (1 - p.Y_H) / p.Y_H * rho5
    d[IDX["S_NH4"]] += (-p.iN_BM) * rho5
    d[IDX["S_PO4"]] += (-p.iP_BM) * rho5
    # anoxie SF
    d[IDX["X_H"]] += rho6; d[IDX["S_F"]] -= invY * rho6
    dn6 = (1 - p.Y_H) / (p.i_COD_NO3 * p.Y_H) * rho6
    d[IDX["S_NO3"]] -= dn6; d[IDX["S_N2"]] += dn6
    d[IDX["S_NH4"]] += (p.iN_SF * invY - p.iN_BM) * rho6
    d[IDX["S_PO4"]] += (p.iP_SF * invY - p.iP_BM) * rho6
    # anoxie SA
    d[IDX["X_H"]] += rho7; d[IDX["S_A"]] -= invY * rho7
    dn7 = (1 - p.Y_H) / (p.i_COD_NO3 * p.Y_H) * rho7
    d[IDX["S_NO3"]] -= dn7; d[IDX["S_N2"]] += dn7
    d[IDX["S_NH4"]] += (-p.iN_BM) * rho7
    d[IDX["S_PO4"]] += (-p.iP_BM) * rho7
    # fermentation
    d[IDX["S_F"]] -= rho8; d[IDX["S_A"]] += rho8
    d[IDX["S_NH4"]] += p.iN_SF * rho8; d[IDX["S_PO4"]] += p.iP_SF * rho8
    # lyse hétérotrophe
    d[IDX["X_H"]] -= rho9
    d[IDX["X_S"]] += (1 - p.f_XI) * rho9; d[IDX["X_I"]] += p.f_XI * rho9
    d[IDX["S_NH4"]] += (p.iN_BM - (1 - p.f_XI) * p.iN_XS - p.f_XI * p.iN_XI) * rho9
    d[IDX["S_PO4"]] += (p.iP_BM - (1 - p.f_XI) * p.iP_XS - p.f_XI * p.iP_XI) * rho9

    # ----------------- PAO (EBPR) -----------------
    # stockage de PHA (anaérobie) : S_A -> X_PHA, libère P depuis PP
    rho10 = p.q_PHA * _M(SA, p.K_A_PAO) * _M(XPP_PAO, p.K_PP) * XPAO
    d[IDX["X_PHA"]] += rho10; d[IDX["S_A"]] -= rho10
    d[IDX["X_PP"]] -= p.Y_PO4 * rho10; d[IDX["S_PO4"]] += p.Y_PO4 * rho10
    # stockage aérobie de PP : S_PO4 -> X_PP (consomme PHA + O2)
    rho11 = (p.q_PP * _M(SO2, p.K_O2_PAO) * _M(SPO4, p.K_PS) * _M(XPHA_PAO, p.K_PHA)
             * _M(max(p.K_MAX - XPP_PAO, 0.0), p.K_IPP) * XPAO)
    d[IDX["X_PP"]] += rho11; d[IDX["S_PO4"]] -= rho11
    d[IDX["X_PHA"]] -= p.Y_PHA * rho11; d[IDX["S_O2"]] -= p.Y_PHA * rho11
    # croissance aérobie des PAO sur PHA
    rho12 = (p.mu_PAO * _M(SO2, p.K_O2_PAO) * _M(SNH4, p.K_NH4_PAO) * _M(SPO4, p.K_P_PAO)
             * _M(XPHA_PAO, p.K_PHA) * XPAO)
    d[IDX["X_PAO"]] += rho12; d[IDX["X_PHA"]] -= (1.0 / p.Y_PAO) * rho12
    d[IDX["S_O2"]] -= (1 - p.Y_PAO) / p.Y_PAO * rho12
    d[IDX["S_NH4"]] -= p.iN_BM * rho12; d[IDX["S_PO4"]] -= p.iP_BM * rho12
    # lyses PAO / PP / PHA
    rho13 = p.b_PAO * XPAO; rho14 = p.b_PP * XPP; rho15 = p.b_PHA * XPHA
    d[IDX["X_PAO"]] -= rho13
    d[IDX["X_S"]] += (1 - p.f_XI) * rho13; d[IDX["X_I"]] += p.f_XI * rho13
    d[IDX["S_NH4"]] += (p.iN_BM - (1 - p.f_XI) * p.iN_XS - p.f_XI * p.iN_XI) * rho13
    d[IDX["S_PO4"]] += (p.iP_BM - (1 - p.f_XI) * p.iP_XS - p.f_XI * p.iP_XI) * rho13
    d[IDX["X_PP"]] -= rho14; d[IDX["S_PO4"]] += rho14
    d[IDX["X_PHA"]] -= rho15; d[IDX["S_A"]] += rho15

    # --------------- Autotrophes (nitrification) ---------------
    rho16 = p.mu_AUT * _M(SO2, p.K_O2_AUT) * _M(SNH4, p.K_NH4_AUT) * _M(SPO4, p.K_P_AUT) * XAUT
    d[IDX["X_AUT"]] += rho16
    d[IDX["S_NH4"]] -= (p.iN_BM + 1.0 / p.Y_A) * rho16
    d[IDX["S_NO3"]] += (1.0 / p.Y_A) * rho16
    d[IDX["S_O2"]] -= (4.57 - p.Y_A) / p.Y_A * rho16
    d[IDX["S_PO4"]] -= p.iP_BM * rho16
    rho17 = p.b_AUT * XAUT
    d[IDX["X_AUT"]] -= rho17
    d[IDX["X_S"]] += (1 - p.f_XI) * rho17; d[IDX["X_I"]] += p.f_XI * rho17
    d[IDX["S_NH4"]] += (p.iN_BM - (1 - p.f_XI) * p.iN_XS - p.f_XI * p.iN_XI) * rho17
    d[IDX["S_PO4"]] += (p.iP_BM - (1 - p.f_XI) * p.iP_XS - p.f_XI * p.iP_XI) * rho17

    return d


@dataclass
class Reactor:
    """Réacteur CSTR : transport (dilution) + aération + réactions ASM2d."""
    HRT: float = 5.0            # temps de séjour hydraulique (j)
    kLa: float = 0.0            # coefficient d'aération (1/j) ; 0 = pas d'aération
    SO2_sat: float = 8.0        # O2 à saturation (g/m³)
    params: ASM2dParams = field(default_factory=ASM2dParams)

    def rhs(self, t, C, Cin):
        Q_V = 1.0 / self.HRT
        dC = Q_V * (Cin - C) + derivatives(C, self.params)
        # aération : apport d'O2
        dC[IDX["S_O2"]] += self.kLa * (self.SO2_sat - C[IDX["S_O2"]])
        return dC


def simulate(reactor: Reactor, Cin: np.ndarray, C0: np.ndarray | None = None,
             t_end: float = 200.0, n_out: int = 400):
    """Intègre le CSTR jusqu'à t_end (j). Renvoie (t, C[t]) ; dernier point ≈ état stationnaire."""
    if C0 is None:
        C0 = Cin.copy()
        # amorcer un peu de biomasse pour démarrer
        C0[IDX["X_H"]] = max(C0[IDX["X_H"]], 50.0)
        C0[IDX["X_AUT"]] = max(C0[IDX["X_AUT"]], 5.0)
        C0[IDX["X_PAO"]] = max(C0[IDX["X_PAO"]], 20.0)
        C0[IDX["X_PP"]] = max(C0[IDX["X_PP"]], 5.0)
        C0[IDX["X_PHA"]] = max(C0[IDX["X_PHA"]], 5.0)
    sol = solve_ivp(reactor.rhs, (0, t_end), C0, args=(Cin,), method="BDF",
                    t_eval=np.linspace(0, t_end, n_out), rtol=1e-6, atol=1e-8)
    return sol.t, np.maximum(sol.y, 0.0)


# --- Agrégats analytiques (DCO, N, P totaux) ---
def total_COD(C):
    return sum(C[IDX[k]] for k in ["S_F", "S_A", "S_I", "X_I", "X_S", "X_H", "X_PAO", "X_PHA", "X_AUT"])


def total_N(C, p: ASM2dParams):
    # Azote total « polluant » = N organique + NH4 + NO3.
    # Le N2 (diazote gazeux issu de la dénitrification) quitte l'eau -> azote ÉLIMINÉ, donc exclu.
    org = (p.iN_SF * C[IDX["S_F"]] + p.iN_SI * C[IDX["S_I"]] + p.iN_XS * C[IDX["X_S"]]
           + p.iN_XI * C[IDX["X_I"]] + p.iN_BM * (C[IDX["X_H"]] + C[IDX["X_PAO"]] + C[IDX["X_AUT"]]))
    return C[IDX["S_NH4"]] + C[IDX["S_NO3"]] + org


def total_P(C, p: ASM2dParams):
    org = (p.iP_SF * C[IDX["S_F"]] + p.iP_XS * C[IDX["X_S"]] + p.iP_XI * C[IDX["X_I"]]
           + p.iP_BM * (C[IDX["X_H"]] + C[IDX["X_PAO"]] + C[IDX["X_AUT"]]))
    return C[IDX["S_PO4"]] + C[IDX["X_PP"]] + org


def removal_efficiencies(Cin, Cout, p: ASM2dParams) -> dict:
    """Rendements d'élimination (%) DCO/N/P entre influent et sortie stationnaire."""
    def eff(fin, fout):
        return 100.0 * (fin - fout) / fin if fin > 1e-9 else float("nan")
    return {
        "DCO_%": eff(total_COD(Cin), total_COD(Cout)),
        "N_total_%": eff(total_N(Cin, p), total_N(Cout, p)),
        "P_total_%": eff(total_P(Cin, p), total_P(Cout, p)),
        "NH4_%": eff(Cin[IDX["S_NH4"]], Cout[IDX["S_NH4"]]),
        "PO4_%": eff(Cin[IDX["S_PO4"]], Cout[IDX["S_PO4"]]),
        "OD_sortie_mg_L": Cout[IDX["S_O2"]],
    }


# ======================================================================
#  Train A2O : Anaérobie -> Anoxie -> Aérobie + recirculations + clarificateur
# ======================================================================
# Soluble (transporté librement) vs particulaire (retenu par le clarificateur)
SOLUBLE_IDX = list(range(0, 8))     # S_O2..S_PO4
PARTICULATE_IDX = list(range(8, 15))  # X_I..X_AUT


@dataclass
class A2OTrain:
    """Train A2O à 3 bassins (anaérobie, anoxie, aérobie) avec clarificateur idéal.

    Recirculations : interne (IR, nitrate, aérobie -> anoxie) et boues (RAS, sous-verse -> anaérobie).
    Débits normalisés par Q_in = 1. Le clarificateur retient les particulaires (capture parfaite)
    -> découple le temps de séjour des boues (SRT) du temps de séjour hydraulique (HRT).
    """
    HRT_total: float = 8.0                       # temps de séjour hydraulique total (j)
    frac_V: tuple = (0.15, 0.35, 0.50)           # répartition des volumes (anaé, anox, aér)
    kLa_aer: float = 100.0                        # aération du bassin aérobie (1/j)
    SO2_sat: float = 8.0
    r_IR: float = 3.0                             # recirculation interne (× Q_in)
    r_RAS: float = 1.0                            # recirculation des boues (× Q_in)
    Q_w: float = 0.03                             # purge des boues (× Q_in) -> contrôle le SRT
    k_phyto_N: float = 0.0                        # absorption phyto. de l'azote (1/j) — bassin aérobie
    k_phyto_P: float = 0.0                        # absorption phyto. du phosphore (1/j) — bassin aérobie
    params: ASM2dParams = field(default_factory=ASM2dParams)

    def rhs(self, t, y, Cin):
        p = self.params
        C = np.maximum(y.reshape(3, N_STATES), 0.0)
        C1, C2, C3 = C[0], C[1], C[2]
        Q_in = 1.0
        V = np.array(self.frac_V) * self.HRT_total * Q_in
        Q1 = Q_in + self.r_RAS
        Q2 = Q1 + self.r_IR
        Qc = Q_in + self.r_RAS                    # flux vers le clarificateur (= Q3 - IR)

        # Clarificateur idéal : solubles inchangés ; particulaires concentrés à la sous-verse
        f_conc = Qc / (self.r_RAS + self.Q_w + 1e-12)
        C_under = C3.copy()
        for i in PARTICULATE_IDX:
            C_under[i] = C3[i] * f_conc           # boues concentrées (RAS + purge)

        dC = np.zeros((3, N_STATES))
        # Bassin 1 — anaérobie : influent + RAS
        dC[0] = (Q_in * Cin + self.r_RAS * C_under - Q1 * C1) / V[0] + derivatives(C1, p)
        # Bassin 2 — anoxie : sortie B1 + recirculation interne (nitrate)
        dC[1] = (Q1 * C1 + self.r_IR * C3 - Q2 * C2) / V[1] + derivatives(C2, p)
        # Bassin 3 — aérobie : sortie B2 ; aération
        dC[2] = (Q2 * C2 - Q2 * C3) / V[2] + derivatives(C3, p)
        dC[2][IDX["S_O2"]] += self.kLa_aer * (self.SO2_sat - C3[IDX["S_O2"]])
        # Phytoremédiation (radeaux végétalisés sur le bassin aérobie) : absorption N et P
        dC[2][IDX["S_NH4"]] -= self.k_phyto_N * C3[IDX["S_NH4"]]
        dC[2][IDX["S_NO3"]] -= self.k_phyto_N * C3[IDX["S_NO3"]]
        dC[2][IDX["S_PO4"]] -= self.k_phyto_P * C3[IDX["S_PO4"]]
        return dC.ravel()

    def effluent(self, C3: np.ndarray) -> np.ndarray:
        """Qualité de l'effluent (sortie clarificateur) : solubles de C3, particulaires ~0."""
        eff = C3.copy()
        for i in PARTICULATE_IDX:
            eff[i] = 0.0
        return eff


def simulate_a2o(train: A2OTrain, Cin: np.ndarray, t_end: float = 300.0, n_out: int = 600):
    """Intègre le train A2O. Renvoie (t, C[3,15,t], effluent_final)."""
    C0 = np.tile(Cin, (3, 1)).astype(float)
    for k, v in (("X_H", 80.0), ("X_AUT", 8.0), ("X_PAO", 40.0),
                 ("X_PP", 15.0), ("X_PHA", 5.0)):
        C0[:, IDX[k]] = v
    sol = solve_ivp(train.rhs, (0, t_end), C0.ravel(), args=(Cin,), method="BDF",
                    t_eval=np.linspace(0, t_end, n_out), rtol=1e-6, atol=1e-8)
    C = np.maximum(sol.y, 0.0).reshape(3, N_STATES, -1)
    eff_final = train.effluent(C[2, :, -1])
    return sol.t, C, eff_final
