#!/usr/bin/env python3
"""
papierbruecke_sim.py — Simulation zu Experiment Nr. 3: Bücher-Papierbrücke & Säulentest
Modelliert:
  1. Faltwerk- & Sandwich-Papierbrücke (Flächenträgheitsmoment I_y(H), lokales Stegbeulen
     unter Biegedruck vs. Materialdruckfestigkeit und Durchbiegungsgrenze).
  2. Dünnwandige Papiersäulen gleichen Umfangs U (Plattenbeulen & mittragende Breite
     nach von Kármán für n-Eck-Prismen vs. Zylinderschalen-Beulen mit NASA-SP-8007-Knockdown
     und Last-Exzentrizität e).

Aufruf:
  pixi run sim-papierbruecke              # Interaktive Visualisierung / Animation
  pixi run sim-papierbruecke --save-svg   # Exportiert Buch-Grafik nach assets/svg/student/
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import matplotlib

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# Standard-Materialparameter für 80 g/m² Kopierpapier (DIN A4: 297 mm x 210 mm)
E_PAPER = 4.0e9          # Elastizitätsmodul [Pa]
NU_PAPER = 0.30          # Querkontraktionszahl [-]
T_PAPER = 0.10e-3        # Blattdicke t = 0,10 mm [m]
B_SHEET = 0.210          # Ungefaltete Breite B = 210 mm [m]
SPAN_DEFAULT = 0.180     # Freie Spannweite L = 180 mm [m]
U_COL = 0.280            # Aktiver Säulenumfang U = 280 mm (+ 17 mm Klebelasche) [m]
H_COL = 0.210            # Säulenhöhe H_S = 210 mm [m]
SIGMA_C = 15.0e6         # Druckfestigkeit glattes Papier [Pa]
SIGMA_CREASE = 5.0e6     # Kanten-Stauchfestigkeit entlang scharfer Faltknicke [Pa]


def bridge_properties(
    n_folds: int,
    alpha_deg: float = 59.0,
    span_m: float = SPAN_DEFAULT,
    t_m: float = T_PAPER,
    b_m: float = B_SHEET,
    e_pa: float = E_PAPER,
    nu: float = NU_PAPER,
    sandwich: bool = False,
) -> dict[str, float]:
    """
    Berechnet Querschnittswerte, Biegesteifigkeit EI, Durchbiegung und kritische Mittellast F_krit
    einer Zickzack-Papierbrücke (optional als Sandwich mit Ober- und Unterdeckblatt).
    """
    alpha = np.deg2rad(alpha_deg)
    c_web = b_m / n_folds
    h_prof = c_web * np.sin(alpha)
    b_folded = b_m * np.cos(alpha)

    # Exaktes Flächenträgheitsmoment von N geneigten Stegen (Länge c, Dicke t, Höhe H = c sin(alpha))
    i_flat = b_m * (t_m**3) / 12.0
    i_zz = (b_m * t_m * (h_prof**2)) / 12.0 + i_flat * (np.cos(alpha) ** 2)

    # Lokales Biegebeulen eines gelenkig gelagerten Zickzack-Stegs (k_b = 23,9)
    k_bend = 23.9
    sigma_buck = (k_bend * (np.pi**2) * e_pa / (12.0 * (1.0 - nu**2))) * (
        (t_m / c_web) ** 2
    )
    sigma_lim = min(sigma_buck, SIGMA_C)

    if sandwich:
        # Zwei Deckblätter der Breite B_falt im Abstand +-(H + t)/2 (Steiner-Anteil)
        i_deck = 2.0 * (
            b_folded * (t_m**3) / 12.0 + b_folded * t_m * (0.5 * (h_prof + t_m)) ** 2
        )
        i_total = i_zz + i_deck
        # Gedrücktes oberes Deckblatt zwischen benachbarten Scheiteln (Abstand s = 2 c cos(alpha)):
        # Mittragende Breite nach von Kármán addiert das Gurtmoment zum Kernmoment
        s_pitch = 2.0 * c_web * max(np.cos(alpha), 0.15)
        sigma_deck_cr = (4.0 * (np.pi**2) * e_pa / (12.0 * (1.0 - nu**2))) * (
            (t_m / s_pitch) ** 2
        )
        eta_eff = min(1.0, float(np.sqrt(sigma_deck_cr / sigma_lim)))
        m_crit = sigma_lim * t_m * h_prof * (b_m / 6.0 + eta_eff * b_folded)
    else:
        i_total = i_zz
        z_max = max(0.5 * h_prof, 0.5 * t_m)
        w_sec = i_total / z_max
        m_crit = sigma_lim * w_sec

    # Mittige Einzellast (M_max = F * L / 4) sowie Durchbiegungsbegrenzung w_zul = L / 20
    f_strength = 4.0 * m_crit / span_m
    w_allow = span_m / 20.0
    f_deflect = 48.0 * e_pa * i_total * w_allow / (span_m**3)
    f_crit = min(f_strength, f_deflect)

    return {
        "c_mm": c_web * 1e3,
        "h_mm": h_prof * 1e3,
        "b_falt_mm": b_folded * 1e3,
        "i_mm4": i_total * 1e12,
        "gain": i_total / i_flat,
        "sigma_buck_mpa": sigma_buck * 1e-6,
        "f_strength_n": f_strength,
        "f_deflect_n": f_deflect,
        "f_crit_n": f_crit,
    }


def polygon_column_loads(
    n_sides: int,
    u_m: float = U_COL,
    t_m: float = T_PAPER,
    e_pa: float = E_PAPER,
    nu: float = NU_PAPER,
    sigma_crease: float = SIGMA_CREASE,
) -> tuple[float, float]:
    """
    Berechnet (F_Beul, F_ult) eines n-seitigen regulären Papierprismas mit Umfang U:
      - F_Beul: Beginn des elastischen Plattenbeulens der flachen Seitenwände b_n = U / n (k_p = 4)
      - F_ult:  Traglast der Faltkanten über die mittragende Breite nach von Kármán
    """
    b_n = u_m / n_sides
    sigma_cr = (4.0 * (np.pi**2) * e_pa / (12.0 * (1.0 - nu**2))) * ((t_m / b_n) ** 2)
    f_beul = (u_m * t_m) * sigma_cr

    b_eff = min(b_n, b_n * np.sqrt(sigma_cr / sigma_crease))
    f_ult = n_sides * b_eff * t_m * sigma_crease
    return float(f_beul), float(f_ult)


def cylinder_column_loads(
    ecc_m: float = 0.0,
    u_m: float = U_COL,
    t_m: float = T_PAPER,
    e_pa: float = E_PAPER,
    nu: float = NU_PAPER,
) -> tuple[float, float, float, float]:
    """
    Berechnet für die Kreiszylinderschale (R = U / 2π):
      - R [m], NASA-SP-8007-Knockdown-Faktor gamma, klassische Beullast F_kl [N], reale Traglast F_real(e) [N].
    """
    r_cyl = u_m / (2.0 * np.pi)
    sigma_cl = (e_pa / np.sqrt(3.0 * (1.0 - nu**2))) * (t_m / r_cyl)
    f_cl = (2.0 * np.pi * r_cyl * t_m) * sigma_cl

    phi = (1.0 / 16.0) * np.sqrt(r_cyl / t_m)
    gamma = 1.0 - 0.901 * (1.0 - np.exp(-phi))

    sigma_real = min(gamma * sigma_cl, SIGMA_C)
    f_real = (2.0 * np.pi * r_cyl * t_m * sigma_real) / (1.0 + 2.0 * ecc_m / r_cyl)
    return float(r_cyl), float(gamma), float(f_cl), float(f_real)


def save_book_svg(out_path: Path, alpha_deg: float, span_m: float) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.4,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    # 1. Links: Traglast der Zickzack- und Sandwich-Brücke über der Rippenzahl N
    n_vals = np.arange(4, 56, 1)
    zz_strength = np.array([bridge_properties(int(n), alpha_deg, span_m, sandwich=False)["f_strength_n"] for n in n_vals])
    zz_deflect = np.array([bridge_properties(int(n), alpha_deg, span_m, sandwich=False)["f_deflect_n"] for n in n_vals])
    zz_crit = np.minimum(zz_strength, zz_deflect)
    sw_crit = np.array([bridge_properties(int(n), alpha_deg, span_m, sandwich=True)["f_crit_n"] for n in n_vals])

    ax1.set_facecolor("#ffffff")
    ax1.plot(n_vals, sw_crit, color="#059669", lw=2.0, label="Sandwich-Brücke (3 Blatt)")
    ax1.plot(n_vals, zz_crit, color="#d97706", lw=2.2, label="Zickzack-Brücke (1 Blatt)")
    ax1.plot(n_vals, zz_deflect, ":", color="#2563eb", lw=1.3, label=r"Steifigkeitsgrenze ($w_B \leq L/20$)")

    # Referenzpunkt aus dem Kinderteil: N = 10 Streifen (c = 2,1 cm, H ≈ 1,8 cm)
    ref10 = bridge_properties(10, alpha_deg, span_m, sandwich=False)
    ref10_str = f"{ref10['f_crit_n']:.1f}".replace(".", ",")
    ax1.plot([10], [ref10["f_crit_n"]], "o", color="#dc2626", ms=5.5, zorder=5)
    ax1.annotate(
        f"Kinderteil N=10:\n{ref10_str} N (H=1,8 cm)",
        xy=(10, ref10["f_crit_n"]),
        xytext=(15, 1.3),
        fontsize=7.1,
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9),
    )

    ax1.set_title("1. Faltwerk-Brücke: Optimale Rippenzahl", fontweight="bold", color="#0f172a", fontsize=8.9)
    ax1.set_xlabel(r"Anzahl der Zickzack-Stege $N$ (bei $\alpha$ = 59°)")
    ax1.set_ylabel(r"Traglast Mittellast $F_{\mathrm{krit}}$ [N]")
    ax1.set_xlim(4, 54)
    ax1.set_ylim(0, 22.0)
    ax1.grid(True, color="#e2e8f0", lw=0.6)
    ax1.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # 2. Rechts: Säulentest — Eckige Prismen vs. Kreiszylinder (inkl. Exzentrizität)
    labels = ["3-Eck", "4-Eck", "6-Eck", "Zyl.\n(e=1,5cm)", "Zylinder\n(mittig)"]
    f_3 = polygon_column_loads(3)[1]
    f_4 = polygon_column_loads(4)[1]
    f_6 = polygon_column_loads(6)[1]
    _, _, _, f_cyl_ecc = cylinder_column_loads(ecc_m=0.015)
    _, gamma_cyl, _, f_cyl_mid = cylinder_column_loads(ecc_m=0.0)

    vals = [f_3, f_4, f_6, f_cyl_ecc, f_cyl_mid]
    colors = ["#f59e0b", "#d97706", "#b45309", "#38bdf8", "#059669"]

    ax2.set_facecolor("#ffffff")
    bars = ax2.bar(labels, vals, color=colors, edgecolor="#1e293b", linewidth=0.8, width=0.58)
    for bar, v in zip(bars, vals):
        lbl_str = f"{v:.1f} N\n({v/9.81:.1f} kg)".replace(".", ",")
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 1.4,
            lbl_str,
            ha="center",
            va="bottom",
            fontsize=6.7,
            color="#0f172a",
            fontweight="bold",
        )

    gam_str = f"{gamma_cyl:.2f}".replace(".", ",")
    ax2.set_title(f"2. Säulentest (U = 28 cm, γ = {gam_str})", fontweight="bold", color="#0f172a", fontsize=8.9)
    ax2.set_ylabel(r"Kollapslast $F_{\mathrm{max}}$ [N]")
    ax2.set_ylim(0, 64)
    ax2.grid(True, axis="y", color="#e2e8f0", lw=0.6)

    fig.tight_layout(pad=0.85)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"[OK] SVG gespeichert unter: {out_path}")


def print_summary(n_folds: int, alpha_deg: float, span_m: float, ecc_mm: float) -> None:
    i_flat_mm4 = (B_SHEET * (T_PAPER**3) / 12.0) * 1e12
    q_self = 0.080 * B_SHEET * 9.81
    w_self_mm = (5.0 * q_self * (span_m**4) / (384.0 * E_PAPER * (B_SHEET * T_PAPER**3 / 12.0))) * 1e3

    zz = bridge_properties(n_folds, alpha_deg, span_m, sandwich=False)
    sw = bridge_properties(n_folds, alpha_deg, span_m, sandwich=True)
    opt = bridge_properties(28, alpha_deg, span_m, sandwich=False)

    print("=== 1. PAPIERBRÜCKE ===")
    print(f"Glattes Blatt: I_flach = {i_flat_mm4:.4f} mm^4, Durchhang allein unter Eigengewicht = {w_self_mm:.1f} mm")
    print(
        f"Zickzack (N={n_folds}, c={zz['c_mm']:.1f} mm, H={zz['h_mm']:.1f} mm, B_falt={zz['b_falt_mm']:.1f} mm): "
        f"I = {zz['i_mm4']:.1f} mm^4 (Faktor {zz['gain']:.0f}x), "
        f"sigma_lokal = {zz['sigma_buck_mpa']:.2f} MPa, F_krit = {zz['f_crit_n']:.2f} N ({zz['f_crit_n']/9.81*1e3:.0f} g)"
    )
    print(
        f"Optimum Zickzack (N=28, c={opt['c_mm']:.2f} mm, H={opt['h_mm']:.2f} mm): "
        f"F_krit = {opt['f_crit_n']:.2f} N ({opt['f_crit_n']/9.81*1e3:.0f} g)"
    )
    print(
        f"Sandwich (N={n_folds}): I = {sw['i_mm4']:.1f} mm^4 (Faktor {sw['gain']:.0f}x), "
        f"F_krit = {sw['f_crit_n']:.2f} N ({sw['f_crit_n']/9.81:.2f} kg)"
    )

    print("\n=== 2. SÄULENTEST (U = 280 mm, H_S = 210 mm) ===")
    for n_s in (3, 4, 6):
        fb, fu = polygon_column_loads(n_s)
        print(f"  {n_s}-Eck-Säule: Wandbeulen ab F_Beul = {fb:.2f} N, Kantenkollaps F_ult = {fu:.2f} N ({fu/9.81:.2f} kg)")
    r_m, gam, f_cl, f_mid = cylinder_column_loads(0.0)
    _, _, _, f_ecc = cylinder_column_loads(ecc_mm * 1e-3)
    print(
        f"  Kreiszylinder (R = {r_m*1e3:.1f} mm, R/t = {r_m/T_PAPER:.0f}, gamma = {gam:.3f}): "
        f"F_kl = {f_cl:.1f} N, F_real(e=0) = {f_mid:.1f} N ({f_mid/9.81:.2f} kg), "
        f"F_real(e={ecc_mm:.1f} mm) = {f_ecc:.1f} N ({f_ecc/9.81:.2f} kg)"
    )


def run_interactive(n_folds: int, alpha_deg: float, span_m: float, ecc_mm: float) -> None:
    print_summary(n_folds, alpha_deg, span_m, ecc_mm)
    if matplotlib.get_backend().lower() == "agg":
        return

    fig, (ax_prof, ax_curve) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    _, _, _, f_ecc = cylinder_column_loads(ecc_mm * 1e-3)
    fig.suptitle(
        f"Experiment 3: Bücher-Papierbrücke (N = {n_folds}) & Säule (e = {ecc_mm:.0f} mm → {f_ecc:.1f} N)",
        fontweight="bold",
    )

    n_list = np.arange(4, 56, 2)
    f_list = [bridge_properties(int(n), alpha_deg, span_m)["f_crit_n"] for n in n_list]
    f_defl = [bridge_properties(int(n), alpha_deg, span_m)["f_deflect_n"] for n in n_list]
    f_sw = [bridge_properties(int(n), alpha_deg, span_m, sandwich=True)["f_crit_n"] for n in n_list]
    f_sel = bridge_properties(n_folds, alpha_deg, span_m)["f_crit_n"]
    ax_curve.plot(n_list, f_sw, color="#059669", lw=1.8, label="Sandwich-Brücke (3 Blatt)")
    ax_curve.plot(n_list, f_list, color="#d97706", lw=2.2, label="Zickzack-Brücke (1 Blatt)")
    ax_curve.plot(n_list, f_defl, ":", color="#2563eb", lw=1.4, label=r"Steifigkeitsgrenze ($w_B \leq L/20$)")
    ax_curve.set_ylim(0, max(22.0, max(f_sw) * 1.12))
    ax_curve.axvline(n_folds, color="#2563eb", ls=":", lw=1.4, label=f"Gewählt N = {n_folds} ({f_sel:.1f} N)")
    dot, = ax_curve.plot([n_list[0]], [f_list[0]], "o", color="#dc2626", ms=8)
    ax_curve.set_xlabel("Anzahl Zickzack-Stege $N$")
    ax_curve.set_ylabel(r"Kritische Mittellast $F_{\mathrm{krit}}$ [N]")
    ax_curve.grid(True, alpha=0.4)
    ax_curve.legend()

    def update(frame: int):
        n_curr = int(n_list[frame % len(n_list)])
        props = bridge_properties(n_curr, alpha_deg, span_m)
        dot.set_data([n_curr], [props["f_crit_n"]])

        ax_prof.clear()
        xs = np.linspace(0.0, props["b_falt_mm"], n_curr + 1)
        zs = np.array([(-0.5 if k % 2 == 0 else 0.5) * props["h_mm"] for k in range(n_curr + 1)])
        ax_prof.plot(xs, zs, color="#0f172a", lw=2.0)
        ax_prof.axhline(0.0, color="#94a3b8", ls="--", lw=0.9)
        ax_prof.set_xlim(-5, 130)
        ax_prof.set_ylim(-28, 28)
        ax_prof.set_aspect("equal", adjustable="box")
        ax_prof.set_title(
            f"N = {n_curr} Stege (H = {props['h_mm']:.1f} mm) → $I/I_{{\\mathrm{{flach}}}}$ = {props['gain']:.0f}x, $F_{{\\mathrm{{krit}}}}$ = {props['f_crit_n']:.2f} N"
        )
        ax_prof.set_xlabel("Querschnitt y [mm]")
        ax_prof.set_ylabel("Höhe z [mm]")
        ax_prof.grid(True, alpha=0.3)
        return (dot,)

    _anim = FuncAnimation(fig, update, frames=len(n_list), interval=220, blit=False)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Bücher-Papierbrücke & Säulentest")
    parser.add_argument("--folds", type=int, default=10, help="Anzahl der Zickzack-Stege N (Standard: 10)")
    parser.add_argument("--angle", type=float, default=59.0, help="Steigungswinkel alpha in Grad (Standard: 59°)")
    parser.add_argument("--span", type=float, default=0.18, help="Brücken-Spannweite L in m (Standard: 0.18)")
    parser.add_argument("--eccentricity", type=float, default=15.0, help="Last-Exzentrizität e der Säule in mm")
    parser.add_argument("--save-svg", action="store_true", help="Speichert SVG für den Physik-Anhang")
    args = parser.parse_args()

    svg_out = Path(__file__).resolve().parent.parent / "assets/svg/student/papierbruecke_sim.svg"
    if args.save_svg:
        save_book_svg(svg_out, args.angle, args.span)
        print_summary(args.folds, args.angle, args.span, args.eccentricity)
    else:
        run_interactive(args.folds, args.angle, args.span, args.eccentricity)


if __name__ == "__main__":
    main()
