#!/usr/bin/env python3
"""
spiralfeder_sim.py — Simulation zu Experiment Nr. 6: Hüpfende Papier-Spiralfeder (Hexentreppe)
Modelliert:
  1. Origami-Faltkantenmechanik (Lechenault-Modell) zweier orthogonal verflochtener Papierstreifen
     der Gesamtlänge L, Breite w, Dicke h und Flächenmasse rho_A mit n = floor(L/w) - 3 aktiven
     Stufen pro Streifen (Startfeld + 2 verklebte Endfelder, N = 2*n Faltkanten gesamt):
       D = E * h^3 / (12 * (1 - nu^2)),  L* = gamma * h,  kappa_c = D / L*,  k_theta = w * kappa_c
       H(theta) = H_min + n * w * sin(theta / 2),  U_el(theta) = n * w * kappa_c * (theta - theta_0)^2
       F(theta) = 4 * kappa_c * (theta_0 - theta) / cos(theta / 2)
  2. Diskrete (n+1)-Massen-Kette mit nichtlinearen Faltkanten-Federn, viskoelastischer
     Kelvin-Voigt-Falzdämpfung und unilateralem Tischkontakt (z_0 >= 0, F_N >= 0):
     Simuliert Entspannungswelle, Mitzieh-Abheben (Liftoff bei F_N -> 0) und Freiflug-Schwingung
     sowie Parameterstudien über Streifenbreite w, Papiergrammatur und Kopf-Zusatzlast m_Last.

Aufruf:
  pixi run sim-spiralfeder              # Interaktive Visualisierung / Zusammenfassung
  pixi run sim-spiralfeder --save-svg   # Exportiert Buch-Grafik nach assets/svg/student/
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-physik-mit-papier")
import matplotlib

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Physikalische Konstanten & Standard-Parameter (1:1-Vorlage Anhang B)
G_ACC = 9.81                 # Erdbeschleunigung [m/s^2]
E_PAPER_PA = 4.0e9           # Elastizitätsmodul Papier [Pa]
NU_PAPER = 0.30              # Querkontraktionszahl [-]
GAMMA_CREASE = 450.0         # Dimensionslose Lechenault-Falzskala L* / h [-]
THETA0_DEG_DEF = 38.0        # Plastischer Ruhe-Öffnungswinkel der Falze [Grad]
THETA_INIT_DEG_DEF = 2.0     # Anfangswinkel im flachgedrückten Zustand [Grad]
ZETA_FUND = 0.08             # Viskoelastisches Dämpfungsmaß ζ₁ der Grund-Entspannungsmode [-]
RHO_AIR = 1.20               # Luftdichte [kg/m^3]
CD_SQUARE = 1.15             # Luftwiderstandsbeiwert des w×w-Stirnquadrats [-]

L_STRIP_MM_DEF = 297.0       # Gesamtlänge je Streifen (DIN-A4-Längsseite 29,7 cm) [mm]
W_STRIP_MM_DEF = 15.0        # Standard-Streifenbreite w = 1,5 cm (Schablone Anhang B1) [mm]
GRAMMAGE_TON_DEF = 130.0     # Tonpapier-Flächenmasse [g/m^2] (Dicke h ≈ 0,16 mm)
GRAMMAGE_COPY = 90.0         # Dünnes 90-g/m²-Papier (Anhang B1, Dicke h ≈ 0,11 mm)


def thickness_from_grammage_m(grammage_gm2: float) -> float:
    """Typische Blattdicke h [m] für Papier/Tonpapier (Dichte rho_Papier ≈ 800..820 kg/m^3)."""
    if abs(grammage_gm2 - 130.0) < 1e-6:
        return 0.16e-3
    if abs(grammage_gm2 - 90.0) < 1e-6:
        return 0.11e-3
    if abs(grammage_gm2 - 80.0) < 1e-6:
        return 0.10e-3
    return (grammage_gm2 * 1e-3) / 812.5


def spring_static_properties(
    length_mm: float = L_STRIP_MM_DEF,
    width_mm: float = W_STRIP_MM_DEF,
    grammage_gm2: float = GRAMMAGE_TON_DEF,
    theta0_deg: float = THETA0_DEG_DEF,
    theta_min_deg: float = THETA_INIT_DEG_DEF,
) -> dict[str, float | int]:
    """Berechnet alle analytischen Geometriewerte, Steifigkeiten und Energien der Papier-Spiralfeder."""
    l_m = length_mm * 1e-3
    w_m = width_mm * 1e-3
    h_m = thickness_from_grammage_m(grammage_gm2)
    rho_a = grammage_gm2 * 1e-3  # [kg/m^2]

    n_total_sq = max(5, int(np.floor(length_mm / width_mm)))
    n_stages = max(2, n_total_sq - 3)  # n aktive Stufen pro Streifen (Start- + 2 verklebte Endfelder, N = 2*n Falze)
    l_eff_m = (n_stages + 3) * w_m     # Aktive Streifenlänge nach Abschneiden des Überstands

    d_bend = (E_PAPER_PA * (h_m ** 3)) / (12.0 * (1.0 - NU_PAPER ** 2))
    l_star = GAMMA_CREASE * h_m
    kappa_c = d_bend / l_star
    k_theta = w_m * kappa_c

    th0 = np.deg2rad(theta0_deg)
    th_min = np.deg2rad(theta_min_deg)

    # Stapeldicke im ganz flachgedrückten Zustand (2*(n+3) Lagen mit effektivem Falzfaktor 1,15)
    h_stack_m = 2.0 * (n_stages + 3) * (1.15 * h_m)
    h_init_m = h_stack_m + n_stages * w_m * float(np.sin(0.5 * th_min))
    h0_m = h_stack_m + n_stages * w_m * float(np.sin(0.5 * th0))

    # Linearisierte axiale Federkonstante K um theta_0 und maximale Rückstellkraft bei theta_min
    k_axial = (8.0 * kappa_c) / (n_stages * w_m * (float(np.cos(0.5 * th0)) ** 2))
    f_max = (4.0 * kappa_c * (th0 - th_min)) / float(np.cos(0.5 * th_min))
    u_el_j = n_stages * k_theta * ((th0 - th_min) ** 2)

    mass_kg = 2.0 * rho_a * l_eff_m * w_m

    return {
        "n_stages": n_stages,
        "n_creases": 2 * n_stages,
        "l_eff_mm": l_eff_m * 1e3,
        "w_mm": width_mm,
        "h_mm": h_m * 1e3,
        "grammage_gm2": grammage_gm2,
        "mass_g": mass_kg * 1e3,
        "mass_kg": mass_kg,
        "d_bend_mJ": d_bend * 1e3,
        "l_star_mm": l_star * 1e3,
        "kappa_c_N": kappa_c,
        "k_theta_uNm": k_theta * 1e6,
        "k_axial_Nm": k_axial,
        "f_max_mN": f_max * 1e3,
        "u_el_mJ": u_el_j * 1e3,
        "h_stack_mm": h_stack_m * 1e3,
        "h_init_mm": h_init_m * 1e3,
        "h0_mm": h0_m * 1e3,
        "theta0_rad": float(th0),
        "theta_min_rad": float(th_min),
    }


def simulate_spring_jump(
    length_mm: float = L_STRIP_MM_DEF,
    width_mm: float = W_STRIP_MM_DEF,
    grammage_gm2: float = GRAMMAGE_TON_DEF,
    load_mass_g: float = 0.0,
    theta0_deg: float = THETA0_DEG_DEF,
    theta_init_deg: float = THETA_INIT_DEG_DEF,
    t_max_s: float = 0.30,
) -> dict[str, float | bool | np.ndarray]:
    """
    Integriert die nichtlineare (n+1)-Knoten-Origamikette mit unilateralem Tischkontakt:
      Knoten j = 0 (Fußpunkt auf Tisch z_0 >= 0) bis j = n (Kopfende + Zusatzlast m_Last).
    """
    props = spring_static_properties(
        length_mm=length_mm,
        width_mm=width_mm,
        grammage_gm2=grammage_gm2,
        theta0_deg=theta0_deg,
        theta_min_deg=theta_init_deg,
    )
    n = int(props["n_stages"])
    w_m = width_mm * 1e-3
    kappa_c = float(props["kappa_c_N"])
    th0 = float(props["theta0_rad"])
    dz_stack = (float(props["h_stack_mm"]) * 1e-3) / n

    # Exakte Knotenmassen (Summe = 2*(n+3)*m_sq + m_Last)
    m_sq = (grammage_gm2 * 1e-3) * (w_m ** 2)
    m_nodes = np.full(n + 1, 2.0 * m_sq, dtype=float)
    m_nodes[0] = 3.0 * m_sq
    m_nodes[-1] = 5.0 * m_sq + (load_mass_g * 1e-3)
    m_tot = float(np.sum(m_nodes))

    # Linearisierte Einzelstufen-Steifigkeit k_stage = n * K und Kelvin-Voigt-Dämpfer c_stage = n * C_eff
    k_axial = float(props["k_axial_Nm"])
    k_stage_lin = n * k_axial
    c_eff = 2.0 * ZETA_FUND * float(np.sqrt(k_axial * float(props["mass_kg"])))
    c_stage = n * c_eff

    # Starre aber glatte Tisch-Kontaktfeder (Penalty-Kontakt F_N = max(0, -k_table*z_0 - c_table*v_0))
    k_table = 8000.0 * k_stage_lin
    c_table = 2.0 * float(np.sqrt(k_table * m_nodes[0]))

    def stage_forces(dz: np.ndarray, dv: np.ndarray) -> np.ndarray:
        """Nichtlineare Rückstellkraft f_s(dz) + viskoelastische Dämpfung je Stufe (positiv = Druck)."""
        ext = dz - dz_stack
        u = np.clip(ext / w_m, 0.0, 0.992)
        half_th = np.arcsin(u)
        th = 2.0 * half_th
        cos_half = np.sqrt(np.maximum(1.0 - u * u, 1e-4))
        f_origami = (4.0 * kappa_c * (th0 - th)) / cos_half
        # Glatter Papierstapel-Anschlag falls ext < 0 (verhindert Durchdringung der Papierlagen)
        f_contact = np.where(ext < 0.0, -40.0 * k_stage_lin * ext, 0.0)
        return f_origami + f_contact - c_stage * dv

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        z = y[: n + 1]
        v = y[n + 1 :]
        dz = z[1:] - z[:-1]
        dv = v[1:] - v[:-1]
        f_s = stage_forces(dz, dv)

        f_net = -m_nodes * G_ACC
        f_net[:-1] -= f_s
        f_net[1:] += f_s
        # Aerodynamischer Stirnwiderstand verteilt auf die (n+1) Stufenflächen
        f_drag_tot = -0.5 * RHO_AIR * CD_SQUARE * (w_m ** 2) * v * np.abs(v) / (n + 1)
        f_net += f_drag_tot

        # Unilateraler Tischkontakt am Fußknoten j = 0
        if z[0] < 0.0:
            fn = -k_table * z[0] - c_table * v[0]
            if fn > 0.0:
                f_net[0] += fn

        return np.concatenate([v, f_net / m_nodes])

    # Anfangszustand bei t = 0 (auf H_init flachgedrückt, auf dem Tisch ruhend)
    z0_arr = np.linspace(0.0, float(props["h_init_mm"]) * 1e-3, n + 1)
    # Leichte statische Vorsenkung z_0 <= 0 für ruckfreien Tischkontaktstart
    dz0 = z0_arr[1] - z0_arr[0]
    f0_init = float(stage_forces(np.array([dz0]), np.array([0.0]))[0])
    z0_arr -= (f0_init + m_nodes[0] * G_ACC) / k_table
    y0 = np.concatenate([z0_arr, np.zeros(n + 1)])

    t_eval = np.linspace(0.0, t_max_s, 900)
    sol = solve_ivp(rhs, (0.0, t_max_s), y0, t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)

    z_hist = sol.y[: n + 1]
    v_hist = sol.y[n + 1 :]
    z_bot_mm = np.maximum(0.0, z_hist[0] * 1e3)
    z_top_mm = z_hist[-1] * 1e3
    z_cm_mm = ((m_nodes @ z_hist) / m_tot) * 1e3
    v_cm_ms = (m_nodes @ v_hist) / m_tot

    # Abhebezeitpunkt (Liftoff: z_0 überschreitet 0 dauerhaft nach der Entspannungsphase)
    lifted_mask = (sol.t > 0.005) & (z_hist[0] > 0.15e-3)
    if np.any(lifted_mask):
        idx_lo = int(np.argmax(lifted_mask))
        t_lo_ms = float(sol.t[idx_lo] * 1e3)
        v_cm_lo = float(v_cm_ms[idx_lo])
        e_kin_cm_lo_mj = 0.5 * m_tot * (v_cm_lo ** 2) * 1e3
        e_kin_tot_lo_mj = 0.5 * float(np.sum(m_nodes * (v_hist[:, idx_lo] ** 2))) * 1e3
        max_jump_mm = float(np.max(z_bot_mm[idx_lo:]))
        lifted = max_jump_mm >= 1.0
    else:
        t_lo_ms = float("nan")
        v_cm_lo = 0.0
        e_kin_cm_lo_mj = 0.0
        e_kin_tot_lo_mj = 0.0
        max_jump_mm = 0.0
        lifted = False

    return {
        "props": props,
        "t_ms": sol.t * 1e3,
        "z_bot_mm": z_bot_mm,
        "z_cm_mm": z_cm_mm,
        "z_top_mm": z_top_mm,
        "lifted": lifted,
        "t_liftoff_ms": t_lo_ms,
        "v_cm_liftoff_ms": v_cm_lo,
        "e_kin_cm_lo_mJ": e_kin_cm_lo_mj,
        "e_kin_tot_lo_mJ": e_kin_tot_lo_mj,
        "max_jump_mm": max_jump_mm,
        "max_cm_mm": float(np.max(z_cm_mm)),
        "max_top_mm": float(np.max(z_top_mm)),
    }


def save_book_svg(out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.1,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    # 1. Links: Zeitverlauf z(t) beim Sprung (130 g/m² Tonpapier vs. 90 g/m² Papier)
    sim_ton = simulate_spring_jump(
        length_mm=L_STRIP_MM_DEF, width_mm=W_STRIP_MM_DEF, grammage_gm2=GRAMMAGE_TON_DEF, t_max_s=0.28
    )
    sim_copy = simulate_spring_jump(
        length_mm=L_STRIP_MM_DEF, width_mm=W_STRIP_MM_DEF, grammage_gm2=GRAMMAGE_COPY, t_max_s=0.28
    )

    ax1.set_facecolor("#ffffff")
    ax1.axhline(0.0, color="#64748b", lw=1.1)
    ax1.plot(sim_ton["t_ms"], sim_ton["z_top_mm"], color="#059669", lw=1.9, label="Oberkante z_top (130 g/m²)")
    ax1.plot(sim_ton["t_ms"], sim_ton["z_cm_mm"], "--", color="#2563eb", lw=1.7, label="Schwerpunkt z_CM (130 g/m²)")
    ax1.plot(sim_ton["t_ms"], sim_ton["z_bot_mm"], color="#ea580c", lw=2.1, label="Fußpunkt z_bot (130 g/m²)")
    ax1.plot(sim_copy["t_ms"], sim_copy["z_bot_mm"], ":", color="#dc2626", lw=1.6, label="Fußpunkt z_bot (90 g/m²)")

    if sim_ton["lifted"]:
        t_lo = float(sim_ton["t_liftoff_ms"])
        idx_pk = int(np.argmax(sim_ton["z_bot_mm"]))
        t_pk = float(sim_ton["t_ms"][idx_pk])
        h_pk = float(sim_ton["z_bot_mm"][idx_pk])
        ax1.axvline(t_lo, color="#94a3b8", lw=0.9, ls=":")
        ax1.plot([t_pk], [h_pk], "o", color="#ea580c", ms=4.5, zorder=6)
        h_lbl = f"{h_pk:.0f}"
        tlo_lbl = f"{t_lo:.0f}"
        ax1.annotate(
            f"Liftoff\n({tlo_lbl} ms)",
            xy=(t_lo, 3.0),
            xytext=(7.0, 114.0),
            fontsize=6.0,
            fontweight="bold",
            color="#475569",
            arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.8),
        )
        ax1.annotate(
            f"Δh = {h_lbl} mm",
            xy=(t_pk, h_pk),
            xytext=(t_pk - 24.0, h_pk + 19.0),
            fontsize=6.3,
            fontweight="bold",
            color="#c2410c",
            arrowprops=dict(arrowstyle="->", color="#ea580c", lw=0.85),
        )

    ax1.set_title("1. Sprungdynamik & Freiflug-Schwingung", fontweight="bold", color="#0f172a", fontsize=8.3)
    ax1.set_xlabel("Zeit t [ms]")
    ax1.set_ylabel("Höhe z über Tisch [mm]")
    ax1.set_xlim(0.0, 265.0)
    ax1.set_ylim(-5.0, 165.0)
    ax1.grid(True, color="#e2e8f0", lw=0.6)
    ax1.legend(loc="upper right", fontsize=5.4, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # 2. Rechts: Maximale Sprunghöhe Δh_jump über Streifenbreite w (bei DIN-A4-Länge L = 297 mm)
    widths_mm = np.array([10.0, 12.0, 15.0, 18.0, 21.0, 25.0, 30.0, 35.0])
    jumps_ton = []
    jumps_copy = []
    for w_val in widths_mm:
        s_t = simulate_spring_jump(length_mm=L_STRIP_MM_DEF, width_mm=float(w_val), grammage_gm2=GRAMMAGE_TON_DEF, t_max_s=0.35)
        s_c = simulate_spring_jump(length_mm=L_STRIP_MM_DEF, width_mm=float(w_val), grammage_gm2=GRAMMAGE_COPY, t_max_s=0.35)
        jumps_ton.append(float(s_t["max_jump_mm"]))
        jumps_copy.append(float(s_c["max_jump_mm"]))

    ax2.set_facecolor("#ffffff")
    ax2.plot(widths_mm, jumps_ton, "o-", color="#059669", lw=2.0, ms=4.0, label="Tonpapier 130 g/m² (h = 0,16 mm)")
    ax2.plot(widths_mm, jumps_copy, "s--", color="#2563eb", lw=1.8, ms=3.8, label="Papier 90 g/m² (h = 0,11 mm)")

    # Markiere Standard-Feder (15 mm) und Turbo-Feder (10 mm)
    j_std = jumps_ton[2]
    j_turbo = jumps_ton[0]
    ax2.axvline(15.0, color="#94a3b8", lw=0.9, ls=":")
    ax2.annotate(
        f"Turbo (10 mm):\nΔh = {j_turbo:.0f} mm",
        xy=(10.0, j_turbo),
        xytext=(13.5, j_turbo - 12.0),
        fontsize=6.1,
        fontweight="bold",
        color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.85),
    )
    ax2.annotate(
        f"Standard (15 mm):\nΔh = {j_std:.0f} mm",
        xy=(15.0, j_std),
        xytext=(18.5, j_std + 16.0),
        fontsize=6.1,
        fontweight="bold",
        color="#0f172a",
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.85),
    )
    ax2.annotate(
        "Breit (30 mm):\nkaum/kein Sprung",
        xy=(30.0, jumps_copy[6]),
        xytext=(23.5, 44.0),
        fontsize=5.9,
        fontweight="bold",
        color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.8),
    )

    ax2.set_title("2. Sprunghöhe Δh über Streifenbreite w", fontweight="bold", color="#0f172a", fontsize=8.3)
    ax2.set_xlabel("Streifenbreite w [mm] (bei L = 29,7 cm)")
    ax2.set_ylabel("Freie Sprunghöhe Δh [mm]")
    ax2.set_xlim(8.8, 37.2)
    ax2.set_ylim(-4.0, 128.0)
    ax2.grid(True, color="#e2e8f0", lw=0.6)
    ax2.legend(loc="upper right", fontsize=5.5, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(pad=0.85)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"[OK] SVG gespeichert unter: {out_path}")


def print_summary(length_mm: float, width_mm: float, grammage_gm2: float, load_mass_g: float) -> None:
    sim_cur = simulate_spring_jump(
        length_mm=length_mm, width_mm=width_mm, grammage_gm2=grammage_gm2, load_mass_g=load_mass_g, t_max_s=0.35
    )
    p = sim_cur["props"]

    sim_copy = simulate_spring_jump(length_mm=297.0, width_mm=15.0, grammage_gm2=90.0, t_max_s=0.35)
    sim_turbo = simulate_spring_jump(length_mm=297.0, width_mm=10.0, grammage_gm2=130.0, t_max_s=0.35)
    sim_wide_ton = simulate_spring_jump(length_mm=297.0, width_mm=30.0, grammage_gm2=130.0, t_max_s=0.35)
    sim_wide = simulate_spring_jump(length_mm=297.0, width_mm=30.0, grammage_gm2=90.0, t_max_s=0.35)
    sim_frog = simulate_spring_jump(length_mm=297.0, width_mm=15.0, grammage_gm2=130.0, load_mass_g=0.04, t_max_s=0.35)
    sim_coin = simulate_spring_jump(length_mm=297.0, width_mm=15.0, grammage_gm2=130.0, load_mass_g=2.30, t_max_s=0.35)

    print("=== 1. ORIGAMI-FALZMECHANIK & STATIK DER PAPIER-SPIRALFEDER ===")
    print(
        f"Geometrie: L_eff = {p['l_eff_mm']:.1f} mm, w = {p['w_mm']:.1f} mm -> n = {p['n_stages']} Stufen/Streifen "
        f"(N = {p['n_creases']} Falze), Masse m = {p['mass_g']:.3f} g (+ Last {load_mass_g:.2f} g)"
    )
    print(
        f"Papier ({p['grammage_gm2']:.0f} g/m², h = {p['h_mm']:.2f} mm): D = {p['d_bend_mJ']:.3f} mJ, "
        f"L* = {p['l_star_mm']:.1f} mm -> kappa_c = {p['kappa_c_N']*1e3:.2f} mN/rad, k_theta = {p['k_theta_uNm']:.1f} µNm/rad"
    )
    print(
        f"Höhen & Kennlinie: H_init = {p['h_init_mm']:.1f} mm -> H_0 = {p['h0_mm']:.1f} mm | "
        f"K = {p['k_axial_Nm']:.3f} N/m, F_max = {p['f_max_mN']:.1f} mN, U_el = {p['u_el_mJ']:.3f} mJ"
    )

    print("\n=== 2. WELLENDYNAMIK, LIFTOFF & SPRUNGHÖHE ===")
    if sim_cur["lifted"]:
        ratio_wave = 100.0 * float(sim_cur["e_kin_cm_lo_mJ"]) / max(1e-9, float(sim_cur["e_kin_tot_lo_mJ"]))
        print(
            f"Aktuelle Feder: Liftoff bei t_LO = {sim_cur['t_liftoff_ms']:.1f} ms mit v_CM = {sim_cur['v_cm_liftoff_ms']:.2f} m/s "
            f"(E_kin,CM / E_kin,ges = {ratio_wave:.1f} %) -> Freie Sprunghöhe Δh = {sim_cur['max_jump_mm']:.1f} mm "
            f"(z_top,max = {sim_cur['max_top_mm']:.1f} mm)"
        )
    else:
        print("Aktuelle Feder: KEIN ABHEBEN (Eigengewicht + Last größer als nutzbare Entspannungsenergie!)")

    print("\n=== 3. VERGLEICHSWERTE FÜR DAS FORSCHER-LABOR ===")
    print(
        f"• Dünnes Papier (90 g/m², 15 mm): m = {sim_copy['props']['mass_g']:.3f} g, K = {sim_copy['props']['k_axial_Nm']:.3f} N/m, "
        f"U_el = {sim_copy['props']['u_el_mJ']:.3f} mJ -> Δh = {sim_copy['max_jump_mm']:.1f} mm (t_LO = {sim_copy['t_liftoff_ms']:.1f} ms)"
    )
    print(
        f"• Turbo-Feder schmal (130 g/m², 10 mm, L=297 mm): m = {sim_turbo['props']['mass_g']:.3f} g, N = {sim_turbo['props']['n_creases']} Falze, "
        f"U_el = {sim_turbo['props']['u_el_mJ']:.3f} mJ -> Δh = {sim_turbo['max_jump_mm']:.1f} mm"
    )
    print(
        f"• Breite Feder (30 mm): 90 g/m² -> Δh = {sim_wide['max_jump_mm']:.1f} mm | "
        f"130 g/m² -> Δh = {sim_wide_ton['max_jump_mm']:.1f} mm"
    )
    print(
        f"• Lastentest (130 g/m², 15 mm): Papier-Froschkopf (0,04 g) -> Δh = {sim_frog['max_jump_mm']:.1f} mm | "
        f"1-Cent-Münze (2,30 g) -> Δh = {sim_coin['max_jump_mm']:.1f} mm"
    )


def run_interactive(length_mm: float, width_mm: float, grammage_gm2: float, load_mass_g: float) -> None:
    print_summary(length_mm, width_mm, grammage_gm2, load_mass_g)
    if matplotlib.get_backend().lower() == "agg":
        return

    sim = simulate_spring_jump(
        length_mm=length_mm, width_mm=width_mm, grammage_gm2=grammage_gm2, load_mass_g=load_mass_g, t_max_s=0.30
    )
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.axhline(0.0, color="#64748b", lw=1.2)
    ax.plot(sim["t_ms"], sim["z_top_mm"], color="#059669", lw=2.0, label="Oberkante z_top(t)")
    ax.plot(sim["t_ms"], sim["z_cm_mm"], "--", color="#2563eb", lw=1.8, label="Schwerpunkt z_CM(t)")
    ax.plot(sim["t_ms"], sim["z_bot_mm"], color="#ea580c", lw=2.2, label="Fußpunkt z_bot(t)")
    ax.set_title(
        f"Experiment 6: Papier-Spiralfeder ({grammage_gm2:.0f} g/m², w = {width_mm:.1f} mm, Last = {load_mass_g:.2f} g) → Δh = {sim['max_jump_mm']:.1f} mm",
        fontweight="bold",
    )
    ax.set_xlabel("Zeit t [ms]")
    ax.set_ylabel("Höhe z [mm]")
    ax.grid(True, alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Hüpfende Papier-Spiralfeder (Hexentreppe)")
    parser.add_argument("--length", type=float, default=L_STRIP_MM_DEF, help="Streifenlänge L in mm (Standard: 297.0)")
    parser.add_argument("--width", type=float, default=W_STRIP_MM_DEF, help="Streifenbreite w in mm (Standard: 15.0)")
    parser.add_argument("--grammage", type=float, default=GRAMMAGE_TON_DEF, help="Flächenmasse in g/m² (Standard: 130.0)")
    parser.add_argument("--load", type=float, default=0.0, help="Zusatzmasse oben in g (z. B. 0.04 Frosch, 2.30 für 1 Cent)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert SVG für den Physik-Anhang")
    args = parser.parse_args()

    svg_out = Path(__file__).resolve().parent.parent / "assets/svg/student/spiralfeder_sim.svg"
    if args.save_svg:
        save_book_svg(svg_out)
        print_summary(args.length, args.width, args.grammage, args.load)
    else:
        run_interactive(args.length, args.width, args.grammage, args.load)


if __name__ == "__main__":
    main()
