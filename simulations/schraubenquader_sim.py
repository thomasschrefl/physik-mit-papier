#!/usr/bin/env python3
"""
schraubenquader_sim.py — Simulation zu Experiment Nr. 10: Der Salto-Schraubenquader (Dschanibekow)

Berechnet aus der exakten Hohlquader-Geometrie (90 x 52 x 20 mm, Tonkarton 250 g/m^2)
und zwei 2-Cent-Münzen (m_c = 3,06 g, Ø 18,75 mm) den Hauptträgheitstensor für
  - Modus A ('front-back'): Münzen auf Vorder-/Rückwand (x = +-45 mm) -> I1 < I2 < I3 (Salto kippt!)
  - Modus B ('left-right'): Münzen auf Seitenwänden (y = +-26 mm)     -> I2 < I1 < I3 (Salto stabil, Rolle kippt!)
  - Modus 0 ('none')      : Leerer Kartonquader ohne Münzen           -> I1 < I2 < I3
und integriert singularitätsfrei die kräftefreien 3D-Euler-Poisson-Gleichungen
(R(t) in SO(3), omega(t) in R^3) im Vergleich zur exakten elliptischen Lösung K(k^2).

Aufruf:
  pixi run sim-schraubenquader              # Interaktive 3D-Animation des Salto-Wurfs
  pixi run sim-schraubenquader --save-svg   # Exportiert Buch-Grafik nach assets/svg/student/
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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.integrate import solve_ivp
from scipy.special import ellipk


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def compute_box_inertia(
    a_mm: float = 90.0,
    b_mm: float = 52.0,
    c_mm: float = 20.0,
    gsm: float = 250.0,
    coins: str = "front-back",
    coin_mass_g: float = 3.06,
    coin_diam_mm: float = 18.75,
) -> dict[str, float]:
    """
    Berechnet Masse m und Hauptträgheitsmomente (I1, I2, I3) des D_2h-symmetrischen
    Karton-Hohlquaders um den Schwerpunkt S = (0, 0, 0).
    Achse 1: x (Länge a), Achse 2: y (Breite b, Salto-Achse), Achse 3: z (Höhe c, Flächennormale).
    """
    a = a_mm * 1e-3
    b = b_mm * 1e-3
    c = c_mm * 1e-3
    sigma = gsm * 1e-3  # kg/m^2

    m_xy = 2.0 * sigma * a * b
    m_xz = 2.0 * sigma * a * c
    m_yz = 2.0 * sigma * b * c
    m_box = m_xy + m_xz + m_yz

    i1 = m_xy * (b**2 / 12.0 + c**2 / 4.0) + m_xz * (c**2 / 12.0 + b**2 / 4.0) + m_yz * (b**2 + c**2) / 12.0
    i2 = m_xy * (a**2 / 12.0 + c**2 / 4.0) + m_xz * (a**2 + c**2) / 12.0 + m_yz * (c**2 / 12.0 + a**2 / 4.0)
    i3 = m_xy * (a**2 + b**2) / 12.0 + m_xz * (a**2 / 12.0 + b**2 / 4.0) + m_yz * (b**2 / 12.0 + a**2 / 4.0)

    mc = coin_mass_g * 1e-3
    rc = (coin_diam_mm * 1e-3) / 2.0

    if coins == "front-back":
        m_tot = m_box + 2.0 * mc
        i1 += mc * rc**2
        i2 += 2.0 * mc * ((a / 2.0) ** 2 + 0.25 * rc**2)
        i3 += 2.0 * mc * ((a / 2.0) ** 2 + 0.25 * rc**2)
    elif coins == "left-right":
        m_tot = m_box + 2.0 * mc
        i1 += 2.0 * mc * ((b / 2.0) ** 2 + 0.25 * rc**2)
        i2 += mc * rc**2
        i3 += 2.0 * mc * ((b / 2.0) ** 2 + 0.25 * rc**2)
    elif coins == "none":
        m_tot = m_box
    else:
        raise ValueError(f"Unbekannter Münz-Modus: {coins}")

    # Sortierte Hauptträgheitsmomente I_min < I_mid < I_max zur Identifikation der Mittelachse
    moments = np.array([i1, i2, i3])
    order = np.argsort(moments)
    i_min, i_mid, i_max = moments[order]
    kappa = float(np.sqrt((i_max - i_mid) * (i_mid - i_min) / (i_min * i_max)))
    mid_axis = int(order[1]) + 1  # 1, 2 oder 3

    return {
        "m_box_g": m_box * 1e3,
        "m_tot_g": m_tot * 1e3,
        "I1": i1,
        "I2": i2,
        "I3": i3,
        "I1_gcm2": i1 * 1e7,
        "I2_gcm2": i2 * 1e7,
        "I3_gcm2": i3 * 1e7,
        "kappa": kappa,
        "mid_axis": mid_axis,
    }


def exact_flip_time_elliptic(
    I_min: float, I_mid: float, I_max: float, omega0: float, delta_deg: float
) -> tuple[float, float]:
    """
    Exakte halbe Dschanibekow-Periode t_flip = T_Dzh / 2 über das vollständige elliptische
    Integral 1. Art K(k^2) sowie logarithmische Separatrix-Asymptotik für Anfangsstörung
    in der (e_min, e_mid)-Ebene: omega(0) = (omega0 * sin(delta), omega0 * cos(delta), 0).
    """
    d = np.deg2rad(delta_deg)
    w_min = omega0 * np.sin(d)
    w_mid = omega0 * np.cos(d)

    two_e = I_min * w_min**2 + I_mid * w_mid**2
    l_sq = (I_min * w_min) ** 2 + (I_mid * w_mid) ** 2

    # Fall L^2 < 2 E I_mid:
    k_sq = ((I_max - I_mid) * (l_sq - two_e * I_min)) / ((I_mid - I_min) * (two_e * I_max - l_sq))
    scale = np.sqrt((I_mid - I_min) * (two_e * I_max - l_sq) / (I_min * I_mid * I_max))
    t_exact = float(2.0 * ellipk(k_sq) / scale)

    kappa = np.sqrt((I_max - I_mid) * (I_mid - I_min) / (I_min * I_max))
    c_log = 4.0 * np.sqrt(I_mid * (I_max - I_mid) / (I_min * (I_max - I_min)))
    t_asymp = float((2.0 / (kappa * omega0)) * np.log(c_log / np.sin(d)))
    return t_exact, t_asymp


def simulate_quader(
    omega0: float = 18.0,
    delta_deg: float = 4.5,
    coins: str = "front-back",
    axis: int = 2,
    gsm: float = 250.0,
    t_end: float = 1.45,
    n_steps: int = 700,
) -> dict[str, np.ndarray | float]:
    """Integriert die kräftefreien 3D-Euler-Poisson-Gleichungen (R in SO(3), omega in R^3)."""
    props = compute_box_inertia(gsm=gsm, coins=coins)
    J = np.array([props["I1"], props["I2"], props["I3"]])

    d = np.deg2rad(delta_deg)
    if axis == 2:
        w0 = np.array([omega0 * np.sin(d), omega0 * np.cos(d), 0.0])
    elif axis == 1:
        w0 = np.array([omega0 * np.cos(d), omega0 * np.sin(d), 0.0])
    elif axis == 3:
        w0 = np.array([omega0 * np.sin(d), 0.0, omega0 * np.cos(d)])
    else:
        raise ValueError("axis muss 1, 2 oder 3 sein.")

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        R = y[:9].reshape(3, 3)
        w = y[9:]
        dw = np.array([
            (J[1] - J[2]) * w[1] * w[2] / J[0],
            (J[2] - J[0]) * w[2] * w[0] / J[1],
            (J[0] - J[1]) * w[0] * w[1] / J[2],
        ])
        dR = R @ skew(w)
        return np.concatenate([dR.ravel(), dw])

    y0 = np.concatenate([np.eye(3).ravel(), w0])
    t_eval = np.linspace(0.0, t_end, n_steps)
    sol = solve_ivp(rhs, (0.0, t_end), y0, t_eval=t_eval, method="DOP853", rtol=1e-10, atol=1e-12)

    Rs = sol.y[:9].T.reshape(-1, 3, 3)
    ws = sol.y[9:].T

    # Erhaltungsgrößen-Check (relativer Fehler von E und |L|)
    E = 0.5 * np.sum(J * ws**2, axis=1)
    L_norm = np.linalg.norm(J * ws, axis=1)
    rel_err = float(max(np.max(np.abs(E - E[0])) / E[0], np.max(np.abs(L_norm - L_norm[0])) / L_norm[0]))

    return {
        "t": sol.t,
        "R": Rs,
        "omega": ws,
        "e1_X": Rs[:, 0, 0],
        "e2_Y": Rs[:, 1, 1],
        "e3_Z": Rs[:, 2, 2],  # +1 = Blau (OBEN) zeigt im Labor nach oben, -1 = Orange (UNTEN) oben!
        "rel_err": rel_err,
        **props,
    }


def measure_ode_flip_time(
    I_min: float, I_mid: float, I_max: float, omega0: float, delta_deg: float
) -> float:
    """Bestimmt den ersten 180°-Umkehrpunkt (Minimum von omega_mid) numerisch per ODE."""
    d = np.deg2rad(delta_deg)
    w0 = np.array([omega0 * np.sin(d), omega0 * np.cos(d), 0.0])

    def rhs(_t: float, w: np.ndarray) -> list[float]:
        return [
            (I_mid - I_max) * w[1] * w[2] / I_min,
            (I_max - I_min) * w[2] * w[0] / I_mid,
            (I_min - I_mid) * w[0] * w[1] / I_max,
        ]

    sol = solve_ivp(rhs, (0.0, 2.5), w0, method="DOP853", max_step=1e-3, rtol=1e-10, atol=1e-12)
    w_mid = sol.y[1]
    idx_candidates = np.where(
        (w_mid[1:-1] < w_mid[:-2]) & (w_mid[1:-1] < w_mid[2:]) & (w_mid[1:-1] < -0.5 * omega0)
    )[0]
    return float(sol.t[idx_candidates[0] + 1])


def save_book_svg(out_path: Path, omega0: float = 18.0, delta_deg: float = 4.5) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.3,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    sim_a = simulate_quader(omega0=omega0, delta_deg=delta_deg, coins="front-back", axis=2, t_end=1.45)
    sim_b = simulate_quader(omega0=omega0, delta_deg=delta_deg, coins="left-right", axis=2, t_end=1.45)

    p_a = compute_box_inertia(coins="front-back")
    p_0 = compute_box_inertia(coins="none")
    p_b = compute_box_inertia(coins="left-right")

    t_flip_a, _ = exact_flip_time_elliptic(p_a["I1"], p_a["I2"], p_a["I3"], omega0, delta_deg)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.58), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    # -------------------------------------------------------------------------
    # Plot 1: Zeitverlauf der normierten Winkelgeschwindigkeiten omega_i(t) / Omega_0
    # -------------------------------------------------------------------------
    t = np.asarray(sim_a["t"])
    w = np.asarray(sim_a["omega"]) / omega0
    wb = np.asarray(sim_b["omega"]) / omega0

    ax1.set_facecolor("#ffffff")
    ax1.axhline(0.0, color="#cbd5e1", lw=0.8)
    ax1.axvline(0.70, color="#94a3b8", lw=1.0, ls=":", label="Fang nach 2 Saltos (0,70 s)")
    ax1.plot(t, w[:, 1], color="#2563eb", lw=2.1, label=r"Modus A: $\omega_2/\Omega_0$ (Salto-Flip)")
    ax1.plot(t, w[:, 0], color="#ea580c", lw=1.7, label=r"Modus A: $\omega_1/\Omega_0$ (Schrauben-Puls)")
    ax1.plot(t, wb[:, 1], "--", color="#059669", lw=1.8, label=r"Modus B: $\omega_2/\Omega_0$ (stabil!)")
    ax1.plot(t_flip_a, -float(np.cos(np.deg2rad(delta_deg))), "o", color="#2563eb", ms=5.0)

    ax1.set_title(r"1. Dschanibekow-Flip ($\Omega_0 = 18$ rad/s, $\delta_0 = 4{,}5^\circ$)", fontweight="bold", color="#0f172a", fontsize=8.7)
    ax1.set_xlabel("Flugzeit t [s]")
    ax1.set_ylabel(r"Normierte Drehrate $\omega_i / \Omega_0$")
    ax1.set_xlim(0.0, 1.45)
    ax1.set_ylim(-1.16, 1.72)
    ax1.grid(True, color="#e2e8f0", lw=0.6)
    ax1.legend(
        loc="upper center",
        ncol=2,
        fontsize=5.55,
        columnspacing=0.8,
        handlelength=1.45,
        handletextpad=0.4,
        borderpad=0.28,
        labelspacing=0.24,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
    )

    # -------------------------------------------------------------------------
    # Plot 2: Flip-Dauer t_flip(delta_0) — Elliptisches Integral vs. Asymptotik & ODE
    # -------------------------------------------------------------------------
    deltas = np.linspace(0.6, 14.0, 120)
    tf_a_ex = np.array([exact_flip_time_elliptic(p_a["I1"], p_a["I2"], p_a["I3"], omega0, d)[0] for d in deltas])
    tf_a_as = np.array([exact_flip_time_elliptic(p_a["I1"], p_a["I2"], p_a["I3"], omega0, d)[1] for d in deltas])
    tf_0_ex = np.array([exact_flip_time_elliptic(p_0["I1"], p_0["I2"], p_0["I3"], omega0, d)[0] for d in deltas])
    tf_b_ex = np.array([exact_flip_time_elliptic(p_b["I2"], p_b["I1"], p_b["I3"], omega0, d)[0] for d in deltas])

    sample_d = np.array([1.0, 2.5, 4.5, 7.5, 11.0, 14.0])
    tf_a_ode = np.array([measure_ode_flip_time(p_a["I1"], p_a["I2"], p_a["I3"], omega0, float(d)) for d in sample_d])

    kap_a_str = f"{p_a['kappa']:.3f}".replace(".", ",")
    kap_0_str = f"{p_0['kappa']:.3f}".replace(".", ",")
    kap_b_str = f"{p_b['kappa']:.3f}".replace(".", ",")
    ax2.set_facecolor("#ffffff")
    ax2.axhspan(0.55, 0.78, color="#dbeafe", alpha=0.45, label="Zimmer-Wurfzeit (0,55–0,78 s)")
    ax2.plot(deltas, tf_a_ex, color="#2563eb", lw=2.0, label=rf"Modus A ($\kappa_A = {kap_a_str}$, exakt)")
    ax2.plot(deltas, tf_a_as, ":", color="#1e293b", lw=1.3, label="Log. Separatrix-Näherung")
    ax2.plot(sample_d, tf_a_ode, "o", color="#ea580c", ms=4.3, label="3D-ODE-Umkehrpunkte")
    ax2.plot(deltas, tf_0_ex, "--", color="#059669", lw=1.6, label=rf"Ohne Münzen ($\kappa_0 = {kap_0_str}$)")
    ax2.plot(deltas, tf_b_ex, "-.", color="#7c3aed", lw=1.5, label=rf"Modus B um $\hat{{e}}_1$ ($\kappa_B = {kap_b_str}$)")

    ax2.set_title(r"2. Flip-Dauer $t_{\mathrm{flip}}(\delta_0)$ bei $\Omega_0 = 18$ rad/s", fontweight="bold", color="#0f172a", fontsize=8.7)
    ax2.set_xlabel(r"Anfangs-Schiefwinkel der Hand $\delta_0$ [°]")
    ax2.set_ylabel(r"Zeit bis 1. Flip $t_{\mathrm{flip}}$ [s]")
    ax2.set_xlim(0.5, 14.0)
    ax2.set_ylim(0.32, 1.45)
    ax2.grid(True, color="#e2e8f0", lw=0.6)
    ax2.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(pad=0.85)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)

    idx_catch = int(np.argmin(np.abs(t - 0.70)))
    print(
        f"[OK] SVG gespeichert unter: {out_path} | "
        f"Modus A: m={p_a['m_tot_g']:.2f} g, I=({p_a['I1_gcm2']:.2f}, {p_a['I2_gcm2']:.2f}, {p_a['I3_gcm2']:.2f}) g*cm^2, "
        f"kappa_A={p_a['kappa']:.3f}, t_flip={t_flip_a:.3f} s, "
        f"Catch(0.70s): e1_X={sim_a['e1_X'][idx_catch]:+.2f}, e3_Z(BlueUp)={sim_a['e3_Z'][idx_catch]:+.2f}, "
        f"rel_err={sim_a['rel_err']:.2e}"
    )


def run_interactive(omega0: float, delta_deg: float, coins: str, axis: int, gsm: float) -> None:
    res = simulate_quader(omega0=omega0, delta_deg=delta_deg, coins=coins, axis=axis, gsm=gsm, t_end=1.6, n_steps=320)
    idx_catch = int(np.argmin(np.abs(np.asarray(res["t"]) - 0.70)))
    i_sorted = sorted([float(res["I1"]), float(res["I2"]), float(res["I3"])])
    t_flip_ex, t_flip_as = exact_flip_time_elliptic(i_sorted[0], i_sorted[1], i_sorted[2], omega0, max(delta_deg, 0.05))
    flip_note = f", t_flip = {t_flip_ex:.3f} s (log-Näherung {t_flip_as:.3f} s)" if axis == int(res["mid_axis"]) else " (stabile Hauptachse -> kein Flip!)"

    print(
        f"Experiment 10 (Schraubenquader, coins={coins}, axis={axis}, gsm={gsm:.0f} g/m², "
        f"Omega0={omega0:.1f} rad/s, delta0={delta_deg:.1f}°): "
        f"m={res['m_tot_g']:.2f} g, I=({res['I1_gcm2']:.1f}, {res['I2_gcm2']:.1f}, {res['I3_gcm2']:.1f}) g*cm^2, "
        f"Mittelachse=e_{int(res['mid_axis'])}, kappa={res['kappa']:.3f}{flip_note} | "
        f"Bei t=0.70 s: e3_Z(BlauOben)={res['e3_Z'][idx_catch]:+.2f}"
    )
    if matplotlib.get_backend().lower() == "agg":
        return

    fig = plt.figure(figsize=(10.2, 4.6))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    axt = fig.add_subplot(1, 2, 2)
    fig.suptitle(
        f"Experiment 10: Salto-Schraubenquader (90 × 52 × 20 mm) — Münzen: {coins}, Startachse: e_{axis}",
        fontweight="bold",
    )

    hx, hy, hz = 45.0, 26.0, 10.0
    verts0 = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ])
    faces_idx = [
        [4, 5, 6, 7],  # Oben: BLAU
        [0, 3, 2, 1],  # Unten: ORANGE
        [1, 2, 6, 5],  # Vorn (+x)
        [0, 4, 7, 3],  # Hinten (-x)
        [3, 7, 6, 2],  # Rechts (+y)
        [0, 1, 5, 4],  # Links (-y)
    ]
    face_colors = ["#3b82f6", "#f97316", "#e2e8f0", "#e2e8f0", "#f1f5f9", "#f1f5f9"]

    ax3d.set_xlim(-60, 60)
    ax3d.set_ylim(-60, 60)
    ax3d.set_zlim(-60, 60)
    ax3d.set_xlabel("X (vorn) [mm]")
    ax3d.set_ylabel("Y (quer) [mm]")
    ax3d.set_zlabel("Z (oben) [mm]")
    poly = Poly3DCollection([], facecolors=face_colors, edgecolors="#1e293b", linewidths=1.2)
    ax3d.add_collection3d(poly)

    t = np.asarray(res["t"])
    w = np.asarray(res["omega"])
    axt.plot(t, w[:, 0], color="#ea580c", lw=1.5, label=r"$\omega_1$ (Bohrer/Schraube)")
    axt.plot(t, w[:, 1], color="#2563eb", lw=2.0, label=r"$\omega_2$ (Salto)")
    axt.plot(t, w[:, 2], color="#059669", lw=1.5, label=r"$\omega_3$ (Frisbee)")
    cursor = axt.axvline(0.0, color="#0f172a", ls="--", lw=1.1)
    axt.set_xlabel("Zeit t [s]")
    axt.set_ylabel("Winkelgeschwindigkeit [rad/s]")
    axt.grid(True, alpha=0.35)
    axt.legend(loc="lower left", fontsize=8)

    Rs = np.asarray(res["R"])

    def update(frame: int):
        v_rot = (Rs[frame] @ verts0.T).T
        poly.set_verts([[v_rot[idx] for idx in face] for face in faces_idx])
        cursor.set_xdata([t[frame], t[frame]])
        return poly, cursor

    _anim = FuncAnimation(fig, update, frames=len(t), interval=25, blit=False)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="3D-Dschanibekow-Simulation des Salto-Schraubenquaders.")
    parser.add_argument("--spin", type=float, default=18.0, help="Start-Drehrate Omega_0 [rad/s] (Standard: 18.0)")
    parser.add_argument("--delta", type=float, default=4.5, help="Anfangs-Schiefwinkel delta_0 [Grad] (Standard: 4.5)")
    parser.add_argument(
        "--coins",
        choices=["front-back", "left-right", "none"],
        default="front-back",
        help="Münz-Position: 'front-back' (Feld A), 'left-right' (Feld B), 'none' (leer)",
    )
    parser.add_argument("--axis", type=int, choices=[1, 2, 3], default=2, help="Start-Hauptachse 1, 2 oder 3")
    parser.add_argument("--gsm", type=float, default=250.0, help="Flächenmasse Tonkarton [g/m^2] (Standard: 250)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert die Buch-Grafik als SVG")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        out_svg = repo_root / "assets" / "svg" / "student" / "schraubenquader_sim.svg"
        save_book_svg(out_svg, omega0=args.spin, delta_deg=args.delta)
    else:
        run_interactive(
            omega0=args.spin,
            delta_deg=args.delta,
            coins=args.coins,
            axis=args.axis,
            gsm=args.gsm,
        )


if __name__ == "__main__":
    main()
