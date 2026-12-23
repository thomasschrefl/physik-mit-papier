#!/usr/bin/env python3
"""
papierkreisel_sim.py — Simulation zu Experiment Nr. 9: Der Ein-Blatt-Papierkreisel (Manpei Arai)

Berechnet zunächst aus der exakten stückweise isometrischen Origami-Abbildung P_arai(x, y)
des 144 x 144 mm Quadrats (6x6-Raster, c = 24 mm, 8 mm tiefe Pyramidenspitze) Masse,
Schwerpunkthöhe h und den Trägheitstensor (I1 = I2, I3) und integriert anschließend
singularitätsfrei die 3D-Euler-Poisson-Gleichungen des symmetrischen schweren Kreisels
inklusive quadratischem Luftwiderstand und Spitzenreibung.

Aufruf:
  pixi run sim-papierkreisel              # Interaktive 3D-/Draufsicht-Simulation
  pixi run sim-papierkreisel --save-svg   # Exportiert Buch-Grafik nach assets/svg/student/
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
from scipy.integrate import solve_ivp


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def p_east_locked(x: float, y: float) -> np.ndarray:
    """Exakte stückweise lineare C4-Isometrie (Windmühlen-Schloss flach verriegelt), Maße in mm."""
    if x + abs(y) <= 48.0:
        return np.array([x, y, 0.0])
    if x <= 48.0:
        if y >= 0.0:
            return np.array([48.0 - y, 48.0 - x, 0.0])
        return np.array([48.0 + y, x - 48.0, 0.0])
    z0 = x - 48.0
    r = 48.0 - abs(y)
    if z0 <= r:
        return np.array([r, -z0, 0.0])
    s = (r + z0) / np.sqrt(2.0)
    t = (z0 - r) / np.sqrt(2.0)
    return np.array([s / np.sqrt(2.0), -s / np.sqrt(2.0), t])


def p_east_paddles(x: float, y: float) -> np.ndarray:
    """Vergleichsgeometrie 'Luft-Bremse': 4 Plus-Flügel stehen senkrecht nach oben (Schaufelrad)."""
    ay = abs(y)
    sy = 1.0 if y >= 0.0 else -1.0
    if x + ay <= 48.0:
        return np.array([x, y, 0.0])
    if x <= 48.0:
        return np.array([48.0 - ay, sy * (48.0 - x), 0.0])
    if ay <= 48.0:
        return np.array([48.0 - ay, 0.0, x - 48.0])
    s = (ay - 48.0) / np.sqrt(2.0)
    return np.array([s, sy * s, x - 48.0])


def rot90_z(v: np.ndarray, k: int) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    k_mod = k % 4
    if k_mod == 0:
        return np.array([x, y, z])
    if k_mod == 1:
        return np.array([-y, x, z])
    if k_mod == 2:
        return np.array([-x, -y, z])
    return np.array([y, -x, z])


def map_origami_point(x: float, y: float, paddles: bool = False) -> np.ndarray:
    fn = p_east_paddles if paddles else p_east_locked
    if abs(y) <= x and x > 0.0:
        return fn(x, y)
    if abs(x) <= y and y > 0.0:
        return rot90_z(fn(y, -x), 1)
    if abs(y) <= -x and x < 0.0:
        return rot90_z(fn(-x, -y), 2)
    if abs(x) <= -y and y < 0.0:
        return rot90_z(fn(-y, x), 3)
    return np.zeros(3)


def compute_top_properties(gsm: float = 80.0, paddles: bool = False) -> dict[str, float]:
    """Berechnet m, h_cm, I1 (um Aufstandspunkt P), I3, Omega_krit und Luftwiderstand k_aero."""
    g = 9.81
    rho_s = gsm * 1e-3  # kg / m^2
    side_m = 0.144
    mass = rho_s * (side_m ** 2)
    h_tip_mm = 8.0

    n_grid = 120
    xs = np.linspace(-71.4, 71.4, n_grid)
    dx_m = (144.0 / n_grid) * 1e-3

    # Vektorisierte Quadratur über das gesamte 144 x 144 mm Blatt (nutzt C4-Symmetrie: 4 identische Quadranten)
    xg, yg = np.meshgrid(xs, xs, indexing="ij")
    mask_east = (np.abs(yg) <= xg) & (xg > 0.0)
    xe = xg[mask_east].ravel()
    ye = yg[mask_east].ravel()

    pts = np.array([p_east_paddles(float(x), float(y)) if paddles else p_east_locked(float(x), float(y)) for x, y in zip(xe, ye)])
    manh = np.minimum(48.0, np.abs(pts[:, 0]) + np.abs(pts[:, 1]))
    z_mm = h_tip_mm * (manh / 48.0) + pts[:, 2]

    xm = pts[:, 0] * 1e-3
    ym = pts[:, 1] * 1e-3
    zm = z_mm * 1e-3
    r2 = xm * xm + ym * ym
    mult = np.where(np.isclose(np.abs(ye), xe), 2.0, 4.0)
    dm = mult * rho_s * (dx_m ** 2)

    h_cm = float(np.sum(dm * zm)) / mass
    i3_piv = float(np.sum(dm * r2))
    i1_piv = float(np.sum(dm * (0.5 * r2 + zm * zm)))
    omega_crit = 2.0 * np.sqrt(i1_piv * mass * g * h_cm) / i3_piv

    # Quadratischer Luftwiderstand k_aero = 0.5 * rho_air * C_D * 4 * int_0^R h(r) r^3 dr
    # plus laminare Grenzschichtreibung der rotierenden Rautenscheibe:
    rho_air = 1.20
    if paddles:
        # 4 senkrechte Schaufelflügel (Höhe 24 mm bis Radius 48 mm)
        k_aero = 0.5 * rho_air * 1.25 * 4.0 * 0.024 * (0.048 ** 4) / 4.0 + 2.4e-9
    else:
        # Nur der schmale verdrillte Mittel-Griff (Basisradius ~17 mm, dreieckig zulaufend auf 33,9 mm)
        k_aero = 0.5 * rho_air * 1.10 * 4.0 * (0.0339 * (0.017 ** 4) / 20.0) + 2.4e-9

    # Spitzenreibung am gefalteten Papier-Aufstandspunkt (r_piv ~ 0,62 mm, mu_piv ~ 0,15):
    tau_piv = 0.15 * 0.62e-3 * mass * g

    return {
        "mass": mass,
        "h_cm": h_cm,
        "I1": i1_piv,
        "I3": i3_piv,
        "omega_crit": omega_crit,
        "k_aero": k_aero,
        "tau_piv": tau_piv,
    }


def simulate_top(
    spin0: float = 65.0,
    theta0_deg: float = 2.5,
    gsm: float = 80.0,
    paddles: bool = False,
    t_end: float = 18.0,
) -> dict[str, np.ndarray | float]:
    """
    Singularitätsfreie 3D-Integration des symmetrischen schweren Kreisels mit festem Fußpunkt P(0,0,0).
    """
    g = 9.81
    props = compute_top_properties(gsm=gsm, paddles=paddles)
    mass = props["mass"]
    h_cm = props["h_cm"]
    i1, i3 = props["I1"], props["I3"]
    k_aero, tau_piv = props["k_aero"], props["tau_piv"]

    i_mat = np.diag([i1, i1, i3])
    i_inv = np.diag([1.0 / i1, 1.0 / i1, 1.0 / i3])
    r_cm_body = np.array([0.0, 0.0, h_cm])
    g_world = np.array([0.0, 0.0, -g])

    # Dämpfung der Kipp-/Nutationsmoden durch Luft- und Kontaktverluste
    gamma_perp = (4.5e-8 if paddles else 1.2e-8) * (gsm / 80.0)

    def rhs(_t: float, st: np.ndarray) -> np.ndarray:
        rot = st[:9].reshape(3, 3)
        w = st[9:12]
        e3_world = rot[:, 2]

        # Boden-Kontaktanschlag, sobald Scheibenrand den Tisch berührt (cos(theta) <= h_tip / R_rim => theta ~ 80.5 deg)
        g_body = rot.T @ g_world
        tau_grav = np.cross(r_cm_body, mass * g_body)

        tau_z = -tau_piv * np.tanh(w[2] / 1.5) - k_aero * abs(w[2]) * w[2]
        tau_damp = np.array([-gamma_perp * w[0], -gamma_perp * w[1], tau_z])

        # Tischrand-Anschlag bei theta_max = arccos(8 mm / 48 mm) = 80,4 deg
        cos_rim = 8.0 / 48.0
        if e3_world[2] < cos_rim:
            n_tilt = np.cross(e3_world, np.array([0.0, 0.0, 1.0]))
            n_norm = np.linalg.norm(n_tilt)
            if n_norm > 1e-9:
                pen = cos_rim - e3_world[2]
                tau_rim_world = (2.5e-3 * pen) * (n_tilt / n_norm)
                tau_damp += rot.T @ tau_rim_world - 2.5e-6 * np.array([w[0], w[1], 0.0])

        dw = i_inv @ (tau_grav + tau_damp - np.cross(w, i_mat @ w))
        drot = rot @ skew(w)
        return np.concatenate([drot.ravel(), dw])

    th0 = np.deg2rad(theta0_deg)
    rot0 = np.array([
        [np.cos(th0), 0.0, np.sin(th0)],
        [0.0, 1.0, 0.0],
        [-np.sin(th0), 0.0, np.cos(th0)],
    ])
    # Stationäre Anfangs-Präzessionsrate + leichte Anfangs-Nutationsstörung
    phi_dot0 = (mass * g * h_cm) / (i3 * max(spin0, 5.0))
    w_world0 = np.array([0.0, 0.18, phi_dot0])
    w_body0 = (rot0.T @ w_world0) + np.array([0.0, 0.0, spin0 - phi_dot0 * np.cos(th0)])

    y0 = np.concatenate([rot0.ravel(), w_body0])
    t_eval = np.linspace(0.0, t_end, 1100)
    sol = solve_ivp(rhs, (0.0, t_end), y0, t_eval=t_eval, rtol=1e-8, atol=1e-10)

    omega3 = sol.y[11, :]
    theta_deg = np.zeros(len(sol.t))
    tip_x_mm = np.zeros(len(sol.t))
    tip_y_mm = np.zeros(len(sol.t))
    h_top_mm = 8.0 + 24.0 * np.sqrt(2.0)  # Griffspitze 41,94 mm über Aufstandspunkt P

    for i in range(len(sol.t)):
        rot = sol.y[:9, i].reshape(3, 3)
        e3 = rot[:, 2]
        theta_deg[i] = float(np.rad2deg(np.arccos(np.clip(e3[2], -1.0, 1.0))))
        tip_x_mm[i] = float(e3[0]) * h_top_mm
        tip_y_mm[i] = float(e3[1]) * h_top_mm

    return {
        "t": sol.t,
        "omega3": omega3,
        "theta_deg": theta_deg,
        "tip_x_mm": tip_x_mm,
        "tip_y_mm": tip_y_mm,
        "omega_crit": props["omega_crit"],
        "mass_g": props["mass"] * 1e3,
        "h_cm_mm": props["h_cm"] * 1e3,
        "I1_gcm2": props["I1"] * 1e7,
        "I3_gcm2": props["I3"] * 1e7,
    }


def save_book_svg(out_path: Path, spin0: float = 65.0) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.4,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    s80 = simulate_top(spin0=spin0, gsm=80.0, paddles=False, t_end=18.0)
    s120 = simulate_top(spin0=spin0, gsm=120.0, paddles=False, t_end=18.0)
    spad = simulate_top(spin0=spin0, gsm=80.0, paddles=True, t_end=18.0)

    w_crit = float(s80["omega_crit"])
    below80 = np.where(np.asarray(s80["omega3"]) < w_crit)[0]
    t_wake80 = float(np.asarray(s80["t"])[below80[0]]) if len(below80) > 0 else 18.0
    below120 = np.where(np.asarray(s120["omega3"]) < w_crit)[0]
    t_wake120 = float(np.asarray(s120["t"])[below120[0]]) if len(below120) > 0 else 18.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    # Plot 1: Drehrate Omega(t) & Schlaf-Schwelle
    w_crit_str = f"{w_crit:.1f}".replace(".", ",")
    ax1.set_facecolor("#ffffff")
    ax1.axhline(w_crit, color="#64748b", lw=1.1, ls=":", label=rf"$\Omega_{{\mathrm{{krit}}}} \approx \mathrm{{{w_crit_str}}}$ rad/s")
    ax1.plot(s80["t"], np.maximum(0.0, s80["omega3"]), color="#2563eb", lw=2.1, label="80 g/m² (flach verriegelt)")
    ax1.plot(s120["t"], np.maximum(0.0, s120["omega3"]), "--", color="#059669", lw=1.8, label="120 g/m² (Tonpapier)")
    ax1.plot(spad["t"], np.maximum(0.0, spad["omega3"]), color="#ea580c", lw=1.9, label="Luft-Bremse (Flügel offen)")
    ax1.plot(t_wake80, w_crit, "o", color="#2563eb", ms=5.2)
    ax1.plot(t_wake120, w_crit, "o", color="#059669", ms=5.2)

    ax1.set_title(r"1. Drehrate $\Omega(t)$ & Schlaf-Schwelle", fontweight="bold", color="#0f172a", fontsize=8.9)
    ax1.set_xlabel("Zeit t [s]")
    ax1.set_ylabel(r"Drehrate $\Omega$ [rad/s]")
    ax1.set_xlim(0.0, 18.0)
    ax1.set_ylim(0.0, 70.0)
    ax1.grid(True, color="#e2e8f0", lw=0.6)
    ax1.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # Plot 2: Kippwinkel theta(t) — Erwachen aus dem schlafenden Kreisel
    ax2.set_facecolor("#ffffff")
    ax2.axvline(t_wake80, color="#93c5fd", lw=1.1, ls=":")
    ax2.plot(s80["t"], s80["theta_deg"], color="#2563eb", lw=2.0, label=f"80 g/m² (wach ab {t_wake80:.1f}".replace(".", ",") + " s)")
    ax2.plot(s120["t"], s120["theta_deg"], "--", color="#059669", lw=1.7, label=f"120 g/m² (wach ab {t_wake120:.1f}".replace(".", ",") + " s)")
    ax2.plot(spad["t"], spad["theta_deg"], color="#ea580c", lw=1.8, label="Luft-Bremse (kippt bei ~1 s)")

    ax2.set_title(r"2. Kippwinkel $\theta(t)$: Schlaf $\rightarrow$ Taumeln", fontweight="bold", color="#0f172a", fontsize=8.9)
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel(r"Kippwinkel $\theta$ [°]")
    ax2.set_xlim(0.0, 18.0)
    ax2.set_ylim(0.0, 86.0)
    ax2.grid(True, color="#e2e8f0", lw=0.6)
    ax2.legend(
        loc="center left",
        bbox_to_anchor=(0.09, 0.52),
        fontsize=6.4,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
    )

    fig.tight_layout(pad=0.9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(
        f"[OK] SVG gespeichert unter: {out_path} | "
        f"m={s80['mass_g']:.2f} g, h={s80['h_cm_mm']:.2f} mm, "
        f"I1={s80['I1_gcm2']:.2f} g*cm^2, I3={s80['I3_gcm2']:.2f} g*cm^2, "
        f"Omega_krit={w_crit:.1f} rad/s, t_wake(80g)={t_wake80:.2f} s, t_wake(120g)={t_wake120:.2f} s"
    )


def run_interactive(spin0: float, gsm: float, paddles: bool) -> None:
    res = simulate_top(spin0=spin0, gsm=gsm, paddles=paddles, t_end=18.0)
    w_crit = float(res["omega_crit"])
    below = np.where(res["omega3"] < w_crit)[0]
    t_wake = float(res["t"][below[0]]) if len(below) > 0 else float("nan")

    print(
        f"Experiment 9 (Papierkreisel, gsm={gsm:.0f} g/m², paddles={paddles}, spin0={spin0:.1f} rad/s): "
        f"m={res['mass_g']:.2f} g, h={res['h_cm_mm']:.2f} mm, I1={res['I1_gcm2']:.2f} g*cm^2, "
        f"I3={res['I3_gcm2']:.2f} g*cm^2, Omega_krit={w_crit:.2f} rad/s, t_wake={t_wake:.2f} s."
    )
    if matplotlib.get_backend().lower() == "agg":
        return

    fig, (ax_xy, ax_t) = plt.subplots(1, 2, figsize=(10.0, 4.3))
    mode_str = "Luft-Bremse (Flügel offen)" if paddles else f"Windmühlen-Schloss ({gsm:.0f} g/m²)"
    fig.suptitle(f"Experiment 9: Ein-Blatt-Papierkreisel (144 × 144 mm) — {mode_str}", fontweight="bold")

    ax_xy.set_xlim(-45, 45)
    ax_xy.set_ylim(-45, 45)
    ax_xy.set_aspect("equal")
    ax_xy.grid(True, alpha=0.35)
    ax_xy.set_xlabel("X_Griff [mm]")
    ax_xy.set_ylabel("Y_Griff [mm]")
    trail, = ax_xy.plot([], [], color="#2563eb", lw=1.4, alpha=0.8)
    head, = ax_xy.plot([0], [0], "o", color="#ea580c", ms=7)

    ax_t.plot(res["t"], res["omega3"], color="#2563eb", lw=2, label="Ω(t) [rad/s]")
    ax_t.plot(res["t"], res["theta_deg"], color="#059669", lw=1.8, label="θ(t) [°]")
    ax_t.axhline(w_crit, color="#64748b", ls=":", label="Ω_krit")
    cursor = ax_t.axvline(0.0, color="#ea580c", lw=1.2)
    ax_t.set_xlabel("Zeit t [s]")
    ax_t.grid(True, alpha=0.35)
    ax_t.legend()

    t_arr = np.asarray(res["t"])
    tx = np.asarray(res["tip_x_mm"])
    ty = np.asarray(res["tip_y_mm"])
    th = np.asarray(res["theta_deg"])
    om = np.asarray(res["omega3"])

    def update(frame: int):
        i = min(frame * 3, len(t_arr) - 1)
        i0 = max(0, i - 180)
        trail.set_data(tx[i0 : i + 1], ty[i0 : i + 1])
        head.set_data([tx[i]], [ty[i]])
        cursor.set_xdata([t_arr[i], t_arr[i]])
        ax_xy.set_title(f"t = {t_arr[i]:.2f} s | Ω = {om[i]:.1f} rad/s | Kippwinkel θ = {th[i]:.1f}°")
        return trail, head, cursor

    _anim = FuncAnimation(fig, update, frames=len(t_arr) // 3, interval=25, blit=False)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="3D-Kreiselsimulation: Der Ein-Blatt-Papierkreisel")
    parser.add_argument("--spin", type=float, default=65.0, help="Start-Drehrate in rad/s (Standard: 65.0)")
    parser.add_argument("--gsm", type=float, default=80.0, help="Papier-Flächengewicht in g/m² (z. B. 80 oder 120)")
    parser.add_argument("--paddles", action="store_true", help="Luft-Bremse aktivieren (4 Flügel offen hochgestellt)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert SVG für den Physik-Anhang")
    args = parser.parse_args()

    svg_out = Path(__file__).resolve().parent.parent / "assets/svg/student/papierkreisel_sim.svg"
    if args.save_svg:
        save_book_svg(svg_out, spin0=args.spin)
    else:
        run_interactive(args.spin, args.gsm, args.paddles)


if __name__ == "__main__":
    main()
