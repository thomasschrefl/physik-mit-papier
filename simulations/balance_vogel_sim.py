#!/usr/bin/env python3
"""
balance_vogel_sim.py — Simulation zu Experiment Nr. 4: Schwebender Balance-Vogel
Modelliert:
  1. Exakte 3D-Schwerpunkt- und Trägheitstensor-Berechnung des gefalteten Tonkarton-Vogels
     (1:1-Polygongeometrie aus Anhang B, Spannweite 150 mm, Rumpf-Faltkanten y = +-10 mm,
     Hängeflügel-Knickwinkel alpha) mit zwei untergeklebten 1-Cent-Münzen (je 2,30 g).
  2. Nichtlineare 2D-Pendeldynamik um das Punktlager O = (0, 0, 0) an der Schnabelspitze
     für Nickwinkel theta(t) (schnelles Nicken) und Rollwinkel phi(t) (langsames Schaukeln)
     sowie den labilen Absturz bei flachen/aufgebogenen Flügeln (z_S >= 0).

Aufruf:
  pixi run sim-balance-vogel              # Interaktive Visualisierung / Animation
  pixi run sim-balance-vogel --save-svg   # Exportiert Buch-Grafik nach assets/svg/student/
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# Naturkonstanten & Standardparameter der 1:1-Vorlage (Tonkarton 250 g/m² + 2x 1-Cent)
G_ACC = 9.81             # Erdbeschleunigung [m/s²]
RHO_A_DEF = 0.250        # Flächenmasse Tonkarton (250 g/m²) [kg/m²]
B_FOLD_MM = 10.0         # Halbe Rumpfbreite bis zur Bergfalte b_R = 10,0 mm
M_COIN_DEF_G = 2.30      # Masse einer 1-Cent-Münze [g]
R_COIN_MM = 8.125        # Radius einer 1-Cent-Münze (Ø 16,25 mm) [mm]
X_COIN_DEF_MM = 8.0      # Münzposition vor der Schnabelspitze x_M = +8,0 mm
Y_COIN_FLAT_MM = 60.0    # Flache Spannweiten-Koordinate der Münze y_M,flach = 60,0 mm

# Exakte Polygon-Eckpunkte (in mm, Ursprung (0, 0) = Schnabelspitze, +x nach vorn)
BODY_RIGHT_MM = [
    (0.0, 0.0),
    (-14.0, 6.0),
    (-14.0, 10.0),
    (-40.0, 10.0),
    (-64.0, 8.0),
    (-100.0, 26.0),
    (-92.0, 0.0),
]
BODY_POLY_MM = (
    BODY_RIGHT_MM[:-1]
    + [BODY_RIGHT_MM[-1]]
    + [(x, -y) for (x, y) in reversed(BODY_RIGHT_MM[1:-1])]
)

WING_LEFT_FLAT_MM = [
    (-14.0, 10.0),
    (16.0, 45.0),
    (22.0, 58.0),
    (18.0, 71.0),
    (2.0, 75.0),
    (-10.0, 66.0),
    (-40.0, 10.0),
]


def _ear_clip_2d(pts_2d: list[tuple[float, float]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Trianguliert ein einfaches 2D-Polygon exakt per Ear-Clipping."""
    pts = [np.array(p, dtype=float) for p in pts_2d]
    area2 = sum(
        pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
        for i in range(len(pts))
    )
    if area2 < 0.0:
        pts = pts[::-1]

    rem = list(pts)
    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    while len(rem) > 3:
        n = len(rem)
        clipped = False
        for i in range(n):
            a, b, c = rem[(i - 1) % n], rem[i], rem[(i + 1) % n]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-9:
                continue
            inside = False
            for j in range(n):
                if j in ((i - 1) % n, i, (i + 1) % n):
                    continue
                p = rem[j]
                c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
                c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
                c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
                if c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9:
                    inside = True
                    break
            if not inside:
                tris.append((a, b, c))
                rem.pop(i)
                clipped = True
                break
        if not clipped:
            raise RuntimeError("Polygon-Triangulierung fehlgeschlagen.")
    tris.append((rem[0], rem[1], rem[2]))
    return tris


def _tri_moments_3d(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fläche, Schwerpunkt und exakter Tensor 2. Ordnung int (r r^T) dA eines 3D-Dreiecks."""
    area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
    centroid = (p0 + p1 + p2) / 3.0
    sec = (area / 12.0) * (
        np.outer(p0, p0) + np.outer(p1, p1) + np.outer(p2, p2) + 9.0 * np.outer(centroid, centroid)
    )
    return area, centroid, sec


BODY_TRIS_MM = _ear_clip_2d(BODY_POLY_MM)
WING_TRIS_MM = _ear_clip_2d(WING_LEFT_FLAT_MM)


def compute_bird_properties(
    alpha_deg: float = 30.0,
    m_coin_g: float = M_COIN_DEF_G,
    x_coin_mm: float = X_COIN_DEF_MM,
    rho_a: float = RHO_A_DEF,
) -> dict[str, float | np.ndarray]:
    """
    Berechnet Gesamtmasse M, Kartonschwerpunkt r_K, Gesamtschwerpunkt r_S(alpha),
    Trägheitstensor I_O bez. Schnabelspitze O=(0,0,0), Gleichgewichts-Nickwinkel theta_eq
    sowie die Eigenperioden T_theta (Nicken) und T_phi (Rollen).
    """
    alpha = np.radians(alpha_deg)
    b_r = B_FOLD_MM * 1e-3

    area_k = 0.0
    fm_k = np.zeros(3)
    sec_tot = np.zeros((3, 3))
    wing_d_int = 0.0  # Integral rho_A * d dA über beide Flügel
    wing_d2_int = 0.0  # Integral rho_A * d^2 dA über beide Flügel

    # 1. Flacher Rumpf + Schnabel + Schwanz in Ebene z = 0
    for t2 in BODY_TRIS_MM:
        p3 = [np.array([p[0] * 1e-3, p[1] * 1e-3, 0.0]) for p in t2]
        area, cent, sec = _tri_moments_3d(*p3)
        area_k += area
        fm_k += rho_a * area * cent
        sec_tot += rho_a * sec

    # 2. Beide um Winkel alpha nach unten geknickte Flügel
    for sgn in (+1.0, -1.0):
        for t2 in WING_TRIS_MM:
            p3 = []
            for p in t2:
                d_m = (p[1] - B_FOLD_MM) * 1e-3
                p3.append(np.array([
                    p[0] * 1e-3,
                    sgn * (b_r + d_m * np.cos(alpha)),
                    -d_m * np.sin(alpha),
                ]))
            area, cent, sec = _tri_moments_3d(*p3)
            area_k += area
            fm_k += rho_a * area * cent
            sec_tot += rho_a * sec

            # Flache d- und d^2-Momente für die analytischen Parameter h_max und J_w
            p_flat = [np.array([p[0] * 1e-3, (p[1] - B_FOLD_MM) * 1e-3, 0.0]) for p in t2]
            af, cf, sf = _tri_moments_3d(*p_flat)
            wing_d_int += rho_a * af * cf[1]
            wing_d2_int += rho_a * sf[1, 1]

    m_k = rho_a * area_k
    r_k = fm_k / m_k

    # 3. Zwei symmetrisch untergeklebte Münzen (geneigte dünne Kreisscheiben)
    m_c = m_coin_g * 1e-3
    r_c = R_COIN_MM * 1e-3
    d_coin = (Y_COIN_FLAT_MM - B_FOLD_MM) * 1e-3
    fm_tot = fm_k.copy()

    for sgn in (+1.0, -1.0):
        c_coin = np.array([
            x_coin_mm * 1e-3,
            sgn * (b_r + d_coin * np.cos(alpha)),
            -d_coin * np.sin(alpha),
        ])
        fm_tot += m_c * c_coin
        e1 = np.array([1.0, 0.0, 0.0])
        e2 = np.array([0.0, sgn * np.cos(alpha), -np.sin(alpha)])
        sec_disk = 0.25 * m_c * (r_c ** 2) * (np.outer(e1, e1) + np.outer(e2, e2))
        sec_tot += m_c * np.outer(c_coin, c_coin) + sec_disk

    m_tot = m_k + 2.0 * m_c
    r_s = fm_tot / m_tot
    inertia_o = np.trace(sec_tot) * np.eye(3) - sec_tot

    h_max = (wing_d_int + 2.0 * m_c * d_coin) / m_tot
    j_w = wing_d2_int + 2.0 * m_c * (d_coin ** 2 + 0.25 * r_c ** 2)
    i_yy_0 = float(inertia_o[1, 1] - j_w * (np.sin(alpha) ** 2))
    alpha_min_deg = float(np.degrees(np.arcsin(np.sqrt(min(1.0, i_yy_0 / j_w)))))

    z_depth = -float(r_s[2])
    stable = bool(z_depth > 1e-6)
    theta_eq_rad = float(np.arctan2(r_s[0], z_depth)) if stable else np.pi / 2.0

    r_perp = float(np.hypot(r_s[0], z_depth))
    if stable:
        i_roll_eq = float(
            inertia_o[0, 0] * (np.cos(theta_eq_rad) ** 2)
            + inertia_o[2, 2] * (np.sin(theta_eq_rad) ** 2)
            + 2.0 * inertia_o[0, 2] * np.sin(theta_eq_rad) * np.cos(theta_eq_rad)
        )
        t_pitch = float(2.0 * np.pi * np.sqrt(inertia_o[1, 1] / (m_tot * G_ACC * r_perp)))
        t_roll = float(2.0 * np.pi * np.sqrt(max(i_roll_eq, 1e-12) / (m_tot * G_ACC * r_perp)))
    else:
        t_pitch = float("inf")
        t_roll = float("inf")

    return {
        "area_cm2": area_k * 1e4,
        "m_k_g": m_k * 1e3,
        "m_tot_g": m_tot * 1e3,
        "r_k_mm": r_k * 1e3,
        "r_s_mm": r_s * 1e3,
        "h_max_mm": h_max * 1e3,
        "i_xx": float(inertia_o[0, 0]),
        "i_yy": float(inertia_o[1, 1]),
        "i_zz": float(inertia_o[2, 2]),
        "i_xz": float(inertia_o[0, 2]),
        "i_yy_0": i_yy_0,
        "j_w": j_w,
        "alpha_min_deg": alpha_min_deg,
        "stable": stable,
        "theta_eq_deg": float(np.degrees(theta_eq_rad)),
        "t_pitch_s": t_pitch,
        "t_roll_s": t_roll,
    }


def simulate_motion(
    alpha_deg: float = 30.0,
    m_coin_g: float = M_COIN_DEF_G,
    x_coin_mm: float = X_COIN_DEF_MM,
    theta0_deg: float = 18.0,
    phi0_deg: float = 18.0,
    t_max: float = 2.5,
    z_offset_mm: float = 0.0,
) -> dict[str, np.ndarray | float | bool]:
    """
    Integriert die nichtlinearen Nick- und Roll-Bewegungsgleichungen aus V(theta, phi) =
    M g (z_S cos(theta) - x_S sin(theta)) cos(phi) inkl. viskoser Luft-/Lagerdämpfung.
    """
    props = compute_bird_properties(alpha_deg=alpha_deg, m_coin_g=m_coin_g, x_coin_mm=x_coin_mm)
    m_tot = float(props["m_tot_g"]) * 1e-3
    x_s = float(props["r_s_mm"][0]) * 1e-3
    z_s = float(props["r_s_mm"][2]) * 1e-3 + z_offset_mm * 1e-3
    i_xx = float(props["i_xx"])
    i_yy = float(props["i_yy"])

    # Schwache Luftwiderstands- und Kontakt-Dämpfung (Q ≈ 10..14)
    zeta_pitch = 0.042
    zeta_roll = 0.036
    scale_g = m_tot * G_ACC * max(abs(z_s), 5.0e-3)
    c_theta = 2.0 * zeta_pitch * np.sqrt(i_yy * scale_g)
    c_phi = 2.0 * zeta_roll * np.sqrt(i_xx * scale_g)

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        th, th_d, ph, ph_d = y
        # Exakte negative Gradienten -dV/dtheta und -dV/dphi
        tau_theta = m_tot * G_ACC * (z_s * np.sin(th) + x_s * np.cos(th)) * np.cos(ph)
        tau_phi = m_tot * G_ACC * (z_s * np.cos(th) - x_s * np.sin(th)) * np.sin(ph)
        th_dd = (tau_theta - c_theta * th_d) / i_yy
        ph_dd = (tau_phi - c_phi * ph_d) / i_xx
        return [th_d, th_dd, ph_d, ph_dd]

    def crashed(_t: float, y: np.ndarray) -> float:
        return 65.0 - max(abs(np.degrees(y[0])), abs(np.degrees(y[2])))

    crashed.terminal = True
    crashed.direction = -1

    y0 = [
        np.radians(float(props["theta_eq_deg"]) + theta0_deg if props["stable"] else theta0_deg),
        0.0,
        np.radians(phi0_deg),
        0.0,
    ]
    t_eval = np.linspace(0.0, t_max, 600)
    sol = solve_ivp(rhs, (0.0, t_max), y0, t_eval=t_eval, events=crashed, rtol=1e-8, atol=1e-10)

    return {
        "t": sol.t,
        "theta_deg": np.degrees(sol.y[0]),
        "phi_deg": np.degrees(sol.y[2]),
        "crashed": len(sol.t_events[0]) > 0,
        "props": props,
    }


def save_book_svg(out_path: Path, alpha_demo: float = 30.0) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.2,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.70), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    # 1. Links: Zeitverlauf Nicken theta(t) vs. Rollen phi(t) vs. flacher Vogel (Absturz)
    sim_ok = simulate_motion(alpha_deg=alpha_demo, theta0_deg=18.0, phi0_deg=18.0, t_max=2.4)
    # Flacher Vogel mit Münzen leicht oberhalb/auf Fingerkuppen-Krümmung (z_S = +2,0 mm -> labil)
    sim_flat = simulate_motion(alpha_deg=0.0, theta0_deg=4.0, phi0_deg=6.0, t_max=2.4, z_offset_mm=2.0)
    pr = sim_ok["props"]

    ax1.set_facecolor("#ffffff")
    ax1.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax1.plot(
        sim_ok["t"], sim_ok["theta_deg"],
        color="#2563eb", lw=1.8,
        label=f"Nicken θ(t) (T = {pr['t_pitch_s']:.2f} s)".replace(".", ","),
    )
    ax1.plot(
        sim_ok["t"], sim_ok["phi_deg"],
        color="#059669", lw=2.1,
        label=f"Rollen φ(t) (T = {pr['t_roll_s']:.2f} s)".replace(".", ","),
    )
    ax1.plot(
        sim_flat["t"], sim_flat["phi_deg"],
        "--", color="#ea580c", lw=1.8,
        label="Flach (α = 0°, kippt ab!)",
    )

    if len(sim_flat["t"]) > 0:
        ax1.plot(sim_flat["t"][-1], sim_flat["phi_deg"][-1], "X", color="#dc2626", ms=6.0, zorder=6)
        ax1.annotate(
            "Absturz!\n" + r"($z_S \geq 0$)",
            xy=(sim_flat["t"][-1], sim_flat["phi_deg"][-1]),
            xytext=(sim_flat["t"][-1] + 0.22, 30.0),
            fontsize=6.7,
            color="#c2410c",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#ea580c", lw=0.9),
        )

    ax1.set_title(f"1. Nick- vs. Roll-Dynamik (α = {alpha_demo:.0f}°)", fontweight="bold", color="#0f172a", fontsize=8.6)
    ax1.set_xlabel("Zeit t nach Anstupsen [s]")
    ax1.set_ylabel("Auslenkungswinkel [°]")
    ax1.set_xlim(0.0, 2.4)
    ax1.set_ylim(-24.0, 48.0)
    ax1.grid(True, color="#e2e8f0", lw=0.6)
    ax1.legend(loc="lower right", fontsize=6.1, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # 2. Rechts: Periodendauern T_phi(alpha), T_theta(alpha) & Schwerpunkt-Tiefe |z_S(alpha)|
    alphas = np.linspace(3.5, 60.0, 180)
    t_rolls, t_pitches, depths = [], [], []
    for a_val in alphas:
        p_a = compute_bird_properties(alpha_deg=float(a_val))
        t_rolls.append(float(p_a["t_roll_s"]))
        t_pitches.append(float(p_a["t_pitch_s"]))
        depths.append(-float(p_a["r_s_mm"][2]))

    ax2.set_facecolor("#ffffff")
    ax2.axvspan(0.0, 3.5, color="#fee2e2", alpha=0.85, label="Labil / Grenzbereich")
    l1, = ax2.plot(alphas, t_rolls, color="#059669", lw=2.1, label=r"Rollperiode $T_\phi(\alpha)$")
    l2, = ax2.plot(alphas, t_pitches, color="#2563eb", lw=2.0, label=r"Nickperiode $T_\theta(\alpha)$")

    # Minimum von T_theta markieren
    a_min = float(pr["alpha_min_deg"])
    p_min = compute_bird_properties(alpha_deg=a_min)
    ax2.plot([a_min], [p_min["t_pitch_s"]], "o", color="#1d4ed8", ms=5.2, zorder=6)
    a_min_lbl = f"{a_min:.1f}".replace(".", ",")
    ax2.annotate(
        r"Minimum $T_\theta$" + f"\n({a_min_lbl}°)",
        xy=(a_min, float(p_min["t_pitch_s"])),
        xytext=(a_min + 7.0, 0.22),
        fontsize=6.5,
        color="#1e40af",
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=0.8),
    )

    # Zweite Achse: Schwerpunkt-Tiefe |z_S(alpha)| in mm (Skala bis 54 mm hält Legende oben rechts komplett frei)
    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_color("#d97706")
    l3, = ax2_r.plot(alphas, depths, "--", color="#d97706", lw=1.6, label=r"Tiefe $|z_S(\alpha)|$ [mm]")
    ax2_r.plot([alpha_demo], [-float(pr["r_s_mm"][2])], "s", color="#b45309", ms=5.0, zorder=6)
    ax2_r.set_ylabel(r"Schwerpunkt-Tiefe $|z_S|$ [mm]", color="#b45309", fontsize=7.8)
    ax2_r.tick_params(axis="y", colors="#b45309", labelsize=7.5)
    ax2_r.set_ylim(0.0, 54.0)

    ax2.set_title("2. Einfluss des Hängeflügel-Winkels α", fontweight="bold", color="#0f172a", fontsize=8.6)
    ax2.set_xlabel("Knickwinkel α nach unten [°]")
    ax2.set_ylabel("Schwingungsdauer T [s]")
    ax2.set_xlim(0.0, 60.0)
    ax2.set_ylim(0.15, 1.80)
    ax2.grid(True, color="#e2e8f0", lw=0.6)
    ax2.legend(
        handles=[l1, l2, l3],
        loc="upper right",
        fontsize=5.9,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
    )

    fig.tight_layout(pad=0.85)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"[OK] SVG gespeichert unter: {out_path}")


def print_summary(alpha_deg: float, m_coin_g: float, x_coin_mm: float) -> None:
    pr = compute_bird_properties(alpha_deg=alpha_deg, m_coin_g=m_coin_g, x_coin_mm=x_coin_mm)
    print("=== 1. GEOMETRIE & SCHWERPUNKT DES BALANCE-VOGELS (URSPRUNG O = SCHNABELSPITZE) ===")
    print(
        f"Kartonfläche A = {pr['area_cm2']:.2f} cm² -> Kartonmasse m_K = {pr['m_k_g']:.3f} g, "
        f"Gesamtmasse M = {pr['m_tot_g']:.3f} g"
    )
    print(
        f"Kartonschwerpunkt r_K = ({pr['r_k_mm'][0]:+.2f}, {pr['r_k_mm'][1]:+.2f}, {pr['r_k_mm'][2]:+.2f}) mm"
    )
    print(
        f"Gesamtschwerpunkt r_S = ({pr['r_s_mm'][0]:+.2f}, {pr['r_s_mm'][1]:+.2f}, {pr['r_s_mm'][2]:+.2f}) mm "
        f"(h_max = {pr['h_max_mm']:.2f} mm)"
    )

    print(f"\n=== 2. TRÄGHEITSTENSOR BEZ. SCHNABELSPITZE O & SCHWINGUNGSDYNAMIK (alpha = {alpha_deg:.1f}°) ===")
    print(
        f"I_xx = {pr['i_xx']*1e6:.2f}e-6 kg*m²,  I_yy = {pr['i_yy']*1e6:.2f}e-6 kg*m² "
        f"(I_yy^(0) = {pr['i_yy_0']*1e6:.2f}e-6, J_w = {pr['j_w']*1e6:.2f}e-6),  "
        f"I_zz = {pr['i_zz']*1e6:.2f}e-6 kg*m²,  I_xz = {pr['i_xz']*1e6:.2f}e-6 kg*m²"
    )
    if pr["stable"]:
        ratio = pr["t_roll_s"] / pr["t_pitch_s"]
        print(f"Stabil: JA (z_S < 0) -> Gleichgewichts-Nickwinkel theta_eq = {pr['theta_eq_deg']:+.2f}°")
        print(
            f"Nickperiode T_theta = {pr['t_pitch_s']:.3f} s (Minimum bei alpha_min = {pr['alpha_min_deg']:.1f}°) | "
            f"Rollperiode T_phi = {pr['t_roll_s']:.3f} s (Faktor {ratio:.2f}x langsamer!)"
        )
    else:
        print("Stabil: NEIN (z_S >= 0 -> indifferentes oder labiles Gleichgewicht, Vogel kippt ab!)")

    print(f"\n=== 3. FORSCHER-LABOR: NASEN-STEUERUNG (Münzverschiebung bei alpha = {alpha_deg:.1f}°) ===")
    for dx in (-5.0, 0.0, +5.0):
        p_shift = compute_bird_properties(alpha_deg=alpha_deg, m_coin_g=m_coin_g, x_coin_mm=x_coin_mm + dx)
        print(
            f"  x_M = {x_coin_mm + dx:+.1f} mm (Delta = {dx:+.1f} mm): "
            f"x_S = {p_shift['r_s_mm'][0]:+.2f} mm -> theta_eq = {p_shift['theta_eq_deg']:+.1f}°"
        )


def run_interactive(alpha_deg: float, m_coin_g: float, x_coin_mm: float) -> None:
    print_summary(alpha_deg, m_coin_g, x_coin_mm)
    if matplotlib.get_backend().lower() == "agg":
        return

    pr = compute_bird_properties(alpha_deg=alpha_deg, m_coin_g=m_coin_g, x_coin_mm=x_coin_mm)
    sim = simulate_motion(alpha_deg=alpha_deg, m_coin_g=m_coin_g, x_coin_mm=x_coin_mm, t_max=3.0)
    t_arr = sim["t"]
    th_arr = sim["theta_deg"]
    ph_arr = sim["phi_deg"]

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    fig.suptitle(
        f"Experiment 4: Balance-Vogel (α = {alpha_deg:.1f}°, x_M = {x_coin_mm:+.1f} mm → θ_eq = {pr['theta_eq_deg']:+.1f}°)",
        fontweight="bold",
    )
    l_th, = ax.plot([], [], color="#2563eb", lw=2.0, label="Nicken θ(t) [°]")
    l_ph, = ax.plot([], [], color="#059669", lw=2.1, label="Rollen φ(t) [°]")
    ax.set_xlim(0.0, float(t_arr[-1]))
    y_lim = max(25.0, float(np.max(np.abs(np.concatenate([th_arr, ph_arr])))) * 1.15)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel("Zeit t [s]")
    ax.set_ylabel("Winkel [°]")
    ax.grid(True, alpha=0.35)
    ax.legend()

    stride = max(1, len(t_arr) // 90)

    def update(frame: int):
        idx = min(len(t_arr), (frame + 1) * stride)
        l_th.set_data(t_arr[:idx], th_arr[:idx])
        l_ph.set_data(t_arr[:idx], ph_arr[:idx])
        return l_th, l_ph

    _anim = FuncAnimation(fig, update, frames=92, interval=35, blit=True)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Schwebender Balance-Vogel")
    parser.add_argument("--fold-angle", type=float, default=30.0, help="Hängeflügel-Winkel alpha nach unten in Grad (Standard: 30.0)")
    parser.add_argument("--coin-mass", type=float, default=2.30, help="Masse einer Münze in g (Standard: 2.30 für 1 Cent)")
    parser.add_argument("--coin-x", type=float, default=8.0, help="Münzposition x_M vor der Schnabelspitze in mm (Standard: 8.0)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert SVG für den Physik-Anhang")
    args = parser.parse_args()

    svg_out = Path(__file__).resolve().parent.parent / "assets/svg/student/balance_vogel_sim.svg"
    if args.save_svg:
        save_book_svg(svg_out, alpha_demo=args.fold_angle)
        print_summary(args.fold_angle, args.coin_mass, args.coin_x)
    else:
        run_interactive(args.fold_angle, args.coin_mass, args.coin_x)


if __name__ == "__main__":
    main()
