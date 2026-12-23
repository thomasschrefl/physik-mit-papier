#!/usr/bin/env python3
"""
weltraum_faltung_sim.py — Simulation zu Experiment Nr. 7: Die schnelle Weltraum-Faltung (Miura-Ori)
Modelliert:
  1. Starre 1-DOF-Origami-Kinematik des Miura-Ori-Parallelogrammgitters (N_x × N_y Felder,
     1:1-Vorlage Anhang B1: 5 × 5 Felder, W_0 = 136,0 mm, H_0 = 120,0 mm, b = 26,0 mm,
     h_y = 24,0 mm, Δx = 6,0 mm, Schrägwinkel β = arctan(1/4) = 14,04°, α = 75,96°):
       - Isometriebedingung cos(φ) * cos(η) = cos(α) für Facetten-Neigungswinkel φ in [0, α]
       - Gekoppelte Außenmaße L_X(φ), L_Y(φ), Strukturhöhe H_Z(φ) = b * sin(φ) und
         diagonaler Zieh-Ecken-Abstand D_AB(φ) zwischen Ecke A und Ecke B
       - Analytische auxetische Querkontraktionszahl ν_XY(φ) = -tan²(η(φ)) < 0
  2. Exakte Dieder-/Falzwinkel ψ_Z(φ) und ψ_H(φ) (Wei et al., PRL 2013), geometrische
     Falz-Frustration U_Falz(φ) mit Lechenault-Falzsteifigkeit κ_c = D / L* (Ruhewinkel ψ_0),
     Eck-Entfaltungskraft F_AB(φ) sowie Traglast & Steiner-Verstärkung I_Miura / I_flach
     der Miura-Ori-Faltwerkbrücke über L_Spann = 80 mm (1-Cent-Münzentest).

Aufruf:
  pixi run sim-weltraum-faltung              # Interaktive Visualisierung / Zusammenfassung
  pixi run sim-weltraum-faltung --save-svg   # Exportiert Buch-Grafik nach assets/svg/student/
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-physik-mit-papier")
import matplotlib

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Physikalische Konstanten & Standard-Geometrie (1:1-Vorlage Anhang B: 136,0 × 120,0 mm, 5 × 5 Felder)
G_ACC = 9.81                 # Erdbeschleunigung [m/s^2]
E_PAPER_PA = 4.0e9           # Elastizitätsmodul Papier [Pa]
NU_PAPER = 0.30              # Querkontraktionszahl Papier [-]
GAMMA_CREASE = 450.0         # Dimensionslose Lechenault-Falzskala L* / h [-]
PSI0_DEG_DEF = 90.0          # Plastischer Ruhe-Falzwinkel ψ_0 nach 180°-Flachfaltung [Grad]
MU_BOOK_DEF = 0.30           # Haft-/Gleitreibwert Papier auf Buchdeckel [-]
ETA_FRIC_LEVER = 0.25        # Mittlerer Quer-Gleitfaktor der Tal-Auflagerkanten bzgl. Brückenmitte [-]

NX_DEF = 5                   # Anzahl Spalten N_x [-]
NY_DEF = 5                   # Anzahl Streifen N_y [-]
B_MM_DEF = 26.0              # Gerade Quer-Segmentlänge b [mm]
HY_MM_DEF = 24.0             # Streifenhöhe h_y = a * sin(α) [mm]
DX_MM_DEF = 6.0              # Schrägversatz Δx = a * cos(α) -> β = arctan(6/24) = 14,036° [mm]
BETA_DEG_DEF = float(np.rad2deg(np.arctan2(DX_MM_DEF, HY_MM_DEF)))

SPAN_BRIDGE_MM = 80.0        # Brücken-Spannweite zwischen zwei Büchern (8 cm Buchlücke) [mm]
GRAMMAGE_COPY_DEF = 80.0     # Kopierpapier [g/m^2] (h = 0,10 mm)
GRAMMAGE_TON = 130.0         # Dünnes Tonpapier [g/m^2] (h = 0,16 mm)
MASS_1CENT_G = 2.30          # Masse einer 1-Cent-Münze [g]


def thickness_from_grammage_m(grammage_gm2: float) -> float:
    """Blattdicke h [m] konsistent mit Experiment Nr. 6 (Papier-Spiralfeder)."""
    if abs(grammage_gm2 - 130.0) < 1e-6:
        return 0.16e-3
    if abs(grammage_gm2 - 90.0) < 1e-6:
        return 0.11e-3
    if abs(grammage_gm2 - 80.0) < 1e-6:
        return 0.10e-3
    return (grammage_gm2 * 1e-3) / 812.5


def miura_kinematics_and_mechanics(
    nx: int = NX_DEF,
    ny: int = NY_DEF,
    b_mm: float = B_MM_DEF,
    hy_mm: float = HY_MM_DEF,
    beta_deg: float = BETA_DEG_DEF,
    grammage_gm2: float = GRAMMAGE_COPY_DEF,
    psi0_deg: float = PSI0_DEG_DEF,
    mu_book: float = MU_BOOK_DEF,
    n_pts: int = 2001,
) -> dict[str, float | int | np.ndarray]:
    """
    Berechnet die 1-DOF-Kinematik, die auxetische Querkontraktionszahl ν_XY(φ),
    das frustrierte Falzpotenzial U_Falz(φ), die Eck-Zugkraft F_AB(φ) sowie
    die Steiner-Biegesteifigkeit und Spreiz-Grenzlast der Miura-Ori-Brücke.
    """
    beta = float(np.deg2rad(np.clip(beta_deg, 1.0, 80.0)))
    alpha = 0.5 * np.pi - beta  # Spitzer Parallelogrammwinkel α = 90° - β

    b = b_mm * 1e-3
    hy = hy_mm * 1e-3
    a = hy / np.sin(alpha)      # Schräge Kantenlänge a [m]
    dx = a * np.cos(alpha)      # Schrägversatz Δx = h_y * tan(β) [m]

    w0 = nx * b + dx            # Rechteckbreite W_0 [m]
    h0 = ny * hy                # Rechteckhöhe H_0 [m]
    area0 = w0 * h0             # Ausgangsfläche A_0 [m^2]

    h = thickness_from_grammage_m(grammage_gm2)
    rho_a = grammage_gm2 * 1e-3
    mass_kg = rho_a * area0

    d_bend = (E_PAPER_PA * (h ** 3)) / (12.0 * (1.0 - NU_PAPER ** 2))
    l_star = GAMMA_CREASE * h
    kappa_c = d_bend / l_star

    # Gesamte Falzlängen auf dem N_x × N_y-Rechteckbogen
    l_horiz = (ny - 1) * w0
    l_zigzag = (nx - 1) * ny * a

    # Facetten-Neigungswinkel φ in [0, α] (leicht gekürzt am singulären Rand α für Ableitungen)
    phi = np.linspace(0.0, alpha * (1.0 - 1e-6), n_pts)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    cos_alpha = np.cos(alpha)
    sin_alpha = np.sin(alpha)

    # Isometriebedingung cos(φ) * cos(η) = cos(α)
    cos_eta = np.clip(cos_alpha / cos_phi, 0.0, 1.0)
    sin_eta = np.sqrt(np.maximum(0.0, sin_alpha ** 2 - sin_phi ** 2)) / cos_phi
    eta = np.arctan2(sin_eta, cos_eta)

    # Außenmaße L_X(φ), L_Y(φ), Strukturhöhe H_Z(φ) und diagonaler Zieh-Ecken-Abstand D_AB(φ)
    lx = nx * b * cos_phi + a * cos_eta
    ly = ny * a * sin_eta
    hz = b * sin_phi
    dz_ab = (nx % 2) * hz
    d_ab = np.sqrt(lx ** 2 + ly ** 2 + dz_ab ** 2)

    # Flach zusammengefalteter Grenzzustand (φ = α, η = 0)
    lx_fold = nx * b * cos_alpha + a
    hz_fold = b * sin_alpha
    area_pack = lx_fold * hz_fold
    pack_ratio_area = area0 / area_pack

    # Auxetische Querkontraktionszahl der periodischen Einheitszelle: ν_XY = -tan²(η) < 0
    tan_eta = sin_eta / np.maximum(cos_eta, 1e-12)
    nu_xy = -(tan_eta ** 2)

    # Exakte Faltwinkel ψ_Z(φ) und ψ_H(φ) in [0, π] (Schenk & Guest, PNAS 110, 3276; Wei et al., PRL 110, 215501)
    psi_z = 2.0 * np.arcsin(np.clip(sin_phi / sin_alpha, 0.0, 1.0))
    rad_diff = np.sqrt(np.maximum(1e-16, sin_alpha ** 2 - sin_phi ** 2))
    psi_h = 2.0 * np.arctan2(cos_alpha * sin_phi, rad_diff)

    # Frustriertes elastisches Falzpotenzial U_Falz(φ)
    psi0 = np.deg2rad(psi0_deg)
    u_z = 0.5 * kappa_c * l_zigzag * ((psi_z - psi0) ** 2)
    u_h = 0.5 * kappa_c * l_horiz * ((psi_h - psi0) ** 2)
    u_tot = u_z + u_h

    idx_eq = int(np.argmin(u_tot))
    phi_eq = float(phi[idx_eq])
    u_eq = float(u_tot[idx_eq])

    # Numerische Ableitungen nach φ für Eck-Zugkraft F_AB = (dU/dφ) / (dD_AB/dφ)
    du_dphi = np.gradient(u_tot, phi)
    ddab_dphi = np.gradient(d_ab, phi)
    dlx_dphi = np.gradient(lx, phi)

    # F_AB > 0 bedeutet Ziehen nach außen (Aufklappen zu kleinerem φ < φ_eq)
    f_ab = np.where(np.abs(ddab_dphi) > 1e-9, du_dphi / ddab_dphi, 0.0)

    # Steiner-Flächenträgheitsmoment im Ruhezustand φ_eq vs. flaches Blatt
    i_flat = (w0 * (h ** 3)) / 12.0
    i_miura_eq = nx * (h * (b ** 3) * (np.sin(phi_eq) ** 2)) / 12.0
    steiner_ratio_eq = i_miura_eq / i_flat

    # Durchbiegung eines glatten Blatts (L_Spann = 80 mm) unter Eigengewicht + 1 Stück 1-Cent-Münze
    l_span = SPAN_BRIDGE_MM * 1e-3
    f_1coin = (MASS_1CENT_G * 1e-3) * G_ACC
    f_self_span = mass_kg * (l_span / h0) * G_ACC
    w_flat_1coin_m = (5.0 * f_self_span * (l_span ** 3)) / (384.0 * E_PAPER_PA * i_flat) + (
        f_1coin * (l_span ** 3)
    ) / (48.0 * E_PAPER_PA * i_flat)
    # Spreiz-Kollapsgrenze der 1-DOF-Miura-Brücke unter vertikaler Dachlast F_Brücke(φ) für φ in (5°, φ_eq)
    mask_bridge = (phi >= np.deg2rad(5.0)) & (phi <= phi_eq) & (ly >= l_span)
    denom_bridge = b * cos_phi - ETA_FRIC_LEVER * mu_book * np.abs(dlx_dphi)
    f_bridge = np.where((denom_bridge > 1e-6) & (phi <= phi_eq), -du_dphi / np.maximum(denom_bridge, 1e-6), 0.0)

    if np.any(mask_bridge):
        f_bridge_crit_n = float(np.max(f_bridge[mask_bridge]))
        idx_b_crit = int(np.where(mask_bridge)[0][int(np.argmax(f_bridge[mask_bridge]))])
        phi_bridge_crit_deg = float(np.rad2deg(phi[idx_b_crit]))
    else:
        f_bridge_crit_n = 0.0
        phi_bridge_crit_deg = 0.0

    m_bridge_crit_g = max(0.0, (f_bridge_crit_n / G_ACC - mass_kg) * 1e3)
    n_coins_bridge = int(np.floor(m_bridge_crit_g / MASS_1CENT_G))
    w_miura_beam_crit_mm = ((max(1, n_coins_bridge) * f_1coin) * (l_span ** 3)) / (48.0 * E_PAPER_PA * i_miura_eq) * 1e3

    # Gummiband-Vergleich aus dem Forscher-Labor: L_X von 60 mm auf 110 mm aufziehen
    # (Da L_X streng monoton mit φ fällt, kehren wir für np.interp um)
    lx_rev = lx[::-1] * 1e3
    ly_rev = ly[::-1] * 1e3
    ly_at_60_mm = float(np.interp(60.0, lx_rev, ly_rev))
    ly_at_110_mm = float(np.interp(110.0, lx_rev, ly_rev))

    return {
        "nx": nx,
        "ny": ny,
        "b_mm": b_mm,
        "hy_mm": hy_mm,
        "dx_mm": dx * 1e3,
        "a_mm": a * 1e3,
        "beta_deg": float(np.rad2deg(beta)),
        "alpha_deg": float(np.rad2deg(alpha)),
        "w0_mm": w0 * 1e3,
        "h0_mm": h0 * 1e3,
        "area0_cm2": area0 * 1e4,
        "grammage_gm2": grammage_gm2,
        "h_mm": h * 1e3,
        "mass_g": mass_kg * 1e3,
        "d_bend_mJ": d_bend * 1e3,
        "kappa_c_mN": kappa_c * 1e3,
        "l_horiz_m": l_horiz,
        "l_zigzag_m": l_zigzag,
        "lx_fold_mm": lx_fold * 1e3,
        "hz_fold_mm": hz_fold * 1e3,
        "thick_pack_mm": (nx * ny) * h * 1e3,
        "area_pack_cm2": area_pack * 1e4,
        "pack_ratio_area": pack_ratio_area,
        "nu_xy_flat": -(np.tan(alpha) ** 2),
        "nu_xy_45": float(np.interp(45.0, np.rad2deg(phi), nu_xy)),
        "phi_eq_deg": float(np.rad2deg(phi_eq)),
        "psi_z_eq_deg": float(np.rad2deg(psi_z[idx_eq])),
        "psi_h_eq_deg": float(np.rad2deg(psi_h[idx_eq])),
        "lx_eq_mm": float(lx[idx_eq] * 1e3),
        "ly_eq_mm": float(ly[idx_eq] * 1e3),
        "hz_eq_mm": float(hz[idx_eq] * 1e3),
        "dab_fold_mm": float(np.sqrt(lx_fold ** 2 + ((nx % 2) * hz_fold) ** 2) * 1e3),
        "dab_eq_mm": float(d_ab[idx_eq] * 1e3),
        "dab_flat_mm": float(d_ab[0] * 1e3),
        "u_eq_mJ": u_eq * 1e3,
        "u_flat_mJ": float(u_tot[0] * 1e3),
        "f_pull_open_20deg_mN": float(np.interp(20.0, np.rad2deg(phi), f_ab) * 1e3),
        "f_pull_open_5deg_mN": float(np.interp(5.0, np.rad2deg(phi), f_ab) * 1e3),
        "i_flat_m4": i_flat,
        "i_miura_eq_m4": i_miura_eq,
        "steiner_ratio_eq": steiner_ratio_eq,
        "w_flat_1coin_mm": w_flat_1coin_m * 1e3,
        "w_miura_beam_crit_mm": w_miura_beam_crit_mm,
        "phi_bridge_crit_deg": phi_bridge_crit_deg,
        "f_bridge_crit_mN": f_bridge_crit_n * 1e3,
        "m_bridge_crit_g": m_bridge_crit_g,
        "n_coins_bridge": n_coins_bridge,
        "ly_at_60_mm": ly_at_60_mm,
        "ly_at_110_mm": ly_at_110_mm,
        "dly_60_to_110_mm": ly_at_110_mm - ly_at_60_mm,
        "phi_deg": np.rad2deg(phi),
        "eta_deg": np.rad2deg(eta),
        "lx_mm": lx * 1e3,
        "ly_mm": ly * 1e3,
        "hz_mm": hz * 1e3,
        "dab_mm": d_ab * 1e3,
        "nu_xy": nu_xy,
        "psi_z_deg": np.rad2deg(psi_z),
        "psi_h_deg": np.rad2deg(psi_h),
        "u_tot_mJ": u_tot * 1e3,
        "u_z_mJ": u_z * 1e3,
        "u_h_mJ": u_h * 1e3,
        "f_ab_mN": f_ab * 1e3,
        "f_bridge_mN": f_bridge * 1e3,
    }


def save_book_svg(out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.0,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    # 1. Links: Auxetische 1-DOF-Entfaltungskurve L_Y(L_X) für verschiedene Schrägwinkel β vs. Gummiband (ν > 0)
    m_14 = miura_kinematics_and_mechanics(beta_deg=BETA_DEG_DEF)
    m_25 = miura_kinematics_and_mechanics(beta_deg=25.0)
    m_08 = miura_kinematics_and_mechanics(beta_deg=8.0)

    p14 = f"{m_14['pack_ratio_area']:.1f}".replace(".", ",")
    p25 = f"{m_25['pack_ratio_area']:.1f}".replace(".", ",")
    p08 = f"{m_08['pack_ratio_area']:.1f}".replace(".", ",")
    ax1.set_facecolor("#ffffff")
    ax1.plot(
        m_14["lx_mm"],
        m_14["ly_mm"],
        color="#059669",
        lw=2.2,
        label=f"Vorlage β = 14° (α = 76°, Packfaktor {p14}×)",
    )
    ax1.plot(
        m_25["lx_mm"],
        m_25["ly_mm"],
        "--",
        color="#2563eb",
        lw=1.7,
        label=f"Stärker schräg β = 25° (α = 65°, Packfaktor {p25}×)",
    )
    ax1.plot(
        m_08["lx_mm"],
        m_08["ly_mm"],
        "-.",
        color="#0891b2",
        lw=1.5,
        label=f"Schwach schräg β = 8° (α = 82°, Packfaktor {p08}×)",
    )

    # Zum Kontrast: konventionelles Material (Gummiband, ν = +0,45 -> Höhe schrumpft beim Ziehen!)
    lx_rub = np.linspace(60.0, 136.0, 200)
    ly_rub = 95.0 * ((lx_rub / 60.0) ** (-0.45))
    ax1.plot(lx_rub, ly_rub, ":", color="#ea580c", lw=1.9, label="Gummiband (ν = +0,45 > 0: wird schmaler!)")

    # Markiere Paket (φ = α), Ruhelage (φ_eq) und offenes Segel (φ = 0)
    ax1.plot([m_14["lx_fold_mm"]], [0.0], "s", color="#dc2626", ms=4.5, zorder=6)
    ax1.plot([m_14["lx_eq_mm"]], [m_14["ly_eq_mm"]], "o", color="#059669", ms=4.8, zorder=6)
    ax1.plot([m_14["w0_mm"]], [m_14["h0_mm"]], "^", color="#1d4ed8", ms=4.8, zorder=6)

    ax1.annotate(
        f"Mini-Paket\n({m_14['lx_fold_mm']:.0f}×{m_14['hz_fold_mm']:.0f} mm)",
        xy=(m_14["lx_fold_mm"], 1.0),
        xytext=(15.0, 28.0),
        fontsize=5.6,
        fontweight="bold",
        color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.85),
    )
    ax1.annotate(
        f"Ruhelage φ_eq = {m_14['phi_eq_deg']:.0f}°\n(ν_XY < 0: wächst überall!)",
        xy=(m_14["lx_eq_mm"], m_14["ly_eq_mm"]),
        xytext=(88.0, 43.0),
        fontsize=5.6,
        fontweight="bold",
        color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.85),
    )

    ax1.set_title("1. Auxetische 1-DOF-Kinematik L_Y(L_X)", fontweight="bold", color="#0f172a", fontsize=8.1)
    ax1.set_xlabel("Breite L_X(φ) [mm]")
    ax1.set_ylabel("Höhe L_Y(φ) [mm]")
    ax1.set_xlim(13.0, 148.0)
    ax1.set_ylim(-4.0, 134.0)
    ax1.grid(True, color="#e2e8f0", lw=0.6)
    ax1.legend(loc="lower right", fontsize=5.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # 2. Rechts: Frustriertes Falzpotenzial U_Falz(φ) & Diederwinkel-Aufspaltung / Brücken-Stabilität
    m_b1 = miura_kinematics_and_mechanics(grammage_gm2=90.0)
    m_ton = miura_kinematics_and_mechanics(grammage_gm2=GRAMMAGE_TON)

    ax2.set_facecolor("#ffffff")
    ax2.plot(
        m_14["phi_deg"],
        m_14["u_tot_mJ"],
        color="#2563eb",
        lw=2.0,
        label=f"Kopierpapier 80 g/m² (trägt {m_14['n_coins_bridge']}× 1-Cent)",
    )
    ax2.plot(
        m_b1["phi_deg"],
        m_b1["u_tot_mJ"],
        color="#7c3aed",
        lw=1.7,
        label=f"Anhang B1 90 g/m² (trägt {m_b1['n_coins_bridge']}× 1-Cent)",
    )
    ax2.plot(
        m_14["phi_deg"],
        m_14["u_z_mJ"],
        "--",
        color="#059669",
        lw=1.35,
        label="Zickzack-Falze U_Z(φ) (80 g/m²)",
    )
    ax2.plot(
        m_14["phi_deg"],
        m_14["u_h_mJ"],
        "-.",
        color="#d97706",
        lw=1.35,
        label="Quer-Falze U_H(φ) (80 g/m²)",
    )
    ax2.plot(
        m_ton["phi_deg"],
        m_ton["u_tot_mJ"],
        color="#0f172a",
        lw=1.7,
        alpha=0.82,
        label=f"Tonpapier 130 g/m² (trägt {m_ton['n_coins_bridge']}× 1-Cent)",
    )

    ax2.plot([m_14["phi_eq_deg"]], [m_14["u_eq_mJ"]], "o", color="#2563eb", ms=4.8, zorder=6)
    ax2.axvline(m_14["phi_eq_deg"], color="#94a3b8", lw=0.9, ls=":")

    phi_eq_str = f"{m_14['phi_eq_deg']:.1f}".replace(".", ",")
    ax2.annotate(
        f"Energieminimum\nφ_eq = {phi_eq_str}° (H_Z = {m_14['hz_eq_mm']:.0f} mm)",
        xy=(m_14["phi_eq_deg"], m_14["u_eq_mJ"]),
        xytext=(35.0, 11.8),
        fontsize=5.7,
        fontweight="bold",
        color="#1d4ed8",
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=0.85),
    )

    ax2.set_title("2. Elastische Falzenergie U_Falz(φ) (ψ_0 = 90°)", fontweight="bold", color="#0f172a", fontsize=8.1)
    ax2.set_xlabel("Facetten-Neigungswinkel φ [Grad]")
    ax2.set_ylabel("Elastische Falzenergie U [mJ]")
    ax2.set_xlim(0.0, 76.5)
    ax2.set_ylim(-0.4, 24.0)
    ax2.grid(True, color="#e2e8f0", lw=0.6)
    ax2.legend(loc="upper right", fontsize=5.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(pad=0.85)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"[OK] SVG gespeichert unter: {out_path}")


def print_summary(beta_deg: float, grammage_gm2: float, psi0_deg: float, mu_book: float) -> None:
    m = miura_kinematics_and_mechanics(
        beta_deg=beta_deg, grammage_gm2=grammage_gm2, psi0_deg=psi0_deg, mu_book=mu_book
    )
    m_copy = miura_kinematics_and_mechanics(grammage_gm2=80.0)
    m_b1 = miura_kinematics_and_mechanics(grammage_gm2=90.0)
    m_ton = miura_kinematics_and_mechanics(grammage_gm2=130.0)

    print("=== 1. 1-DOF-KINEMATIK & AUXETIK DER MIURA-ORI-WELTRAUMFALTUNG ===")
    print(
        f"Bogen {m['nx']}×{m['ny']} Felder: W_0 = {m['w0_mm']:.1f} mm, H_0 = {m['h0_mm']:.1f} mm "
        f"(A_0 = {m['area0_cm2']:.2f} cm²), b = {m['b_mm']:.1f} mm, h_y = {m['hy_mm']:.1f} mm, "
        f"Δx = {m['dx_mm']:.2f} mm, a = {m['a_mm']:.2f} mm"
    )
    print(
        f"Winkel: Schrägwinkel β = {m['beta_deg']:.2f}°, Parallelogrammwinkel α = 90° − β = {m['alpha_deg']:.2f}°"
    )
    print(
        f"Mini-Paket (φ = α): L_X(α) = {m['lx_fold_mm']:.2f} mm, H_Z(α) = {m['hz_fold_mm']:.2f} mm "
        f"=> A_Paket = {m['area_pack_cm2']:.2f} cm², Flächen-Packfaktor A_0 / A_Paket = {m['pack_ratio_area']:.2f}× "
        f"(Dicke 25·h = {m['thick_pack_mm']:.2f} mm)"
    )
    print(
        f"Auxetik: ν_XY(φ→0) = -tan²(α) = {m['nu_xy_flat']:.2f}, ν_XY(45°) = {m['nu_xy_45']:.2f} < 0"
    )
    print(
        f"Gummiband-Test (L_X: 60,0 mm -> 110,0 mm): L_Y wächst von {m['ly_at_60_mm']:.1f} mm auf "
        f"{m['ly_at_110_mm']:.1f} mm (ΔL_Y = +{m['dly_60_to_110_mm']:.1f} mm)"
    )

    print("\n=== 2. FALZ-FRUSTRATION, ZUGKRAFT & ZICKZACK-BRÜCKENTEST ===")
    print(
        f"Papier ({m['grammage_gm2']:.0f} g/m², h = {m['h_mm']:.2f} mm, m = {m['mass_g']:.2f} g): "
        f"D = {m['d_bend_mJ']:.3f} mJ, κ_c = {m['kappa_c_mN']:.2f} mN/rad, L_H = {m['l_horiz_m']:.3f} m, L_Z = {m['l_zigzag_m']:.3f} m"
    )
    print(
        f"Frustrierte Ruhelage (ψ_0 = {psi0_deg:.0f}°): φ_eq = {m['phi_eq_deg']:.1f}° "
        f"(ψ_H = {m['psi_h_eq_deg']:.1f}° < ψ_0 < ψ_Z = {m['psi_z_eq_deg']:.1f}°, U_min = {m['u_eq_mJ']:.2f} mJ)"
    )
    print(
        f"Maße in Ruhelage: L_X = {m['lx_eq_mm']:.1f} mm, L_Y = {m['ly_eq_mm']:.1f} mm (> 80 mm Spannweite!), "
        f"Bauhöhe H_Z = {m['hz_eq_mm']:.1f} mm, D_AB = {m['dab_eq_mm']:.1f} mm (Paket: {m['dab_fold_mm']:.1f} mm -> offen: {m['dab_flat_mm']:.1f} mm)"
    )
    print(
        f"Eck-Zugkraft: bei 94% Öffnung (φ = 20°): F_AB = {m['f_pull_open_20deg_mN']:.1f} mN | "
        f"fast ganz flach (φ = 5°): F_AB = {m['f_pull_open_5deg_mN']:.1f} mN"
    )
    print(
        f"Steiner-Verstärkung (φ_eq): I_Miura / I_flach = {m['steiner_ratio_eq']:.0f}× "
        f"(1 Münze flach: w = {m['w_flat_1coin_mm']:.1f} mm [rutscht durch!]; "
        f"{m['n_coins_bridge']} Münzen Miura-Balkenbiegung: {m['w_miura_beam_crit_mm']:.4f} mm)"
    )
    print(
        f"Spreiz-Grenzlast der Faltwerkbrücke (μ = {mu_book:.2f}, Krit. Winkel φ_krit = {m['phi_bridge_crit_deg']:.1f}°): "
        f"F_Brücke,krit = {m['f_bridge_crit_mN']:.1f} mN => m_Last,krit = {m['m_bridge_crit_g']:.1f} g "
        f"= {m['n_coins_bridge']}× 1-Cent-Münzen stabil"
    )
    print(
        f"Vergleich Brückentest: 80 g/m² -> {m_copy['n_coins_bridge']}× 1-Cent ({m_copy['f_bridge_crit_mN']:.0f} mN) | "
        f"90 g/m² (B1) -> {m_b1['n_coins_bridge']}× 1-Cent ({m_b1['f_bridge_crit_mN']:.0f} mN) | "
        f"130 g/m² -> {m_ton['n_coins_bridge']}× 1-Cent ({m_ton['f_bridge_crit_mN']:.0f} mN)"
    )


def run_interactive(beta_deg: float, grammage_gm2: float, psi0_deg: float, mu_book: float) -> None:
    print_summary(beta_deg, grammage_gm2, psi0_deg, mu_book)
    if matplotlib.get_backend().lower() == "agg":
        return

    m = miura_kinematics_and_mechanics(
        beta_deg=beta_deg, grammage_gm2=grammage_gm2, psi0_deg=psi0_deg, mu_book=mu_book
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.6))
    ax1.plot(m["lx_mm"], m["ly_mm"], color="#059669", lw=2.1)
    ax1.set_title(f"Miura-Ori L_Y(L_X) (β = {beta_deg:.1f}°, Packfaktor {m['pack_ratio_area']:.1f}×)")
    ax1.set_xlabel("Breite L_X [mm]")
    ax1.set_ylabel("Höhe L_Y [mm]")
    ax1.grid(True, alpha=0.35)

    ax2.plot(m["phi_deg"], m["u_tot_mJ"], color="#2563eb", lw=2.1, label="U_ges")
    ax2.plot(m["phi_deg"], m["u_z_mJ"], "--", color="#059669", lw=1.4, label="U_Zickzack")
    ax2.plot(m["phi_deg"], m["u_h_mJ"], "-.", color="#d97706", lw=1.4, label="U_Quer")
    ax2.set_title(f"Falzenergie ({grammage_gm2:.0f} g/m², φ_eq = {m['phi_eq_deg']:.1f}°)")
    ax2.set_xlabel("φ [Grad]")
    ax2.set_ylabel("U_Falz [mJ]")
    ax2.legend()
    ax2.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Die schnelle Weltraum-Faltung (Miura-Ori)")
    parser.add_argument("--beta", type=float, default=BETA_DEG_DEF, help="Zickzack-Schrägwinkel β in Grad (Standard: 14.04)")
    parser.add_argument("--grammage", type=float, default=GRAMMAGE_COPY_DEF, help="Flächenmasse in g/m² (Standard: 80.0)")
    parser.add_argument("--psi0", type=float, default=PSI0_DEG_DEF, help="Plastischer Ruhe-Falzwinkel ψ_0 in Grad (Standard: 90.0)")
    parser.add_argument("--mu", type=float, default=MU_BOOK_DEF, help="Reibwert Papier/Buchdeckel beim Brückentest (Standard: 0.30)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert SVG für den Physik-Anhang")
    args = parser.parse_args()

    svg_out = Path(__file__).resolve().parent.parent / "assets/svg/student/weltraum_faltung_sim.svg"
    if args.save_svg:
        save_book_svg(svg_out)
        print_summary(args.beta, args.grammage, args.psi0, args.mu)
    else:
        run_interactive(args.beta, args.grammage, args.psi0, args.mu)


if __name__ == "__main__":
    main()
