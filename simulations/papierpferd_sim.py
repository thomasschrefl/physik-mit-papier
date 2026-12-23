#!/usr/bin/env python3
"""
papierpferd_sim.py — Simulation zu Experiment Nr. 8: Das selbstlaufende Papierpferd
Modelliert den gekoppelten Schaukel-Schwung-Grenzzyklus (Passive Dynamic Ramp Walker)
nach McGeer (1990) und Coleman & Ruina (1998).

Aufruf:
  pixi run sim-papierpferd                          # Interaktive Live-Animation
  pixi run python simulations/papierpferd_sim.py --scale 0.5  # Mini-Fohlen (7,5 cm)!
  pixi run sim-papierpferd --save-svg               # Exportiert Buch-Grafik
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


def simulate_walker(
    phi0_deg: float = 9.0,
    slope_deg: float = 11.5,
    scale: float = 1.0,
    t_end: float = 3.2,
) -> dict[str, np.ndarray]:
    """
    Integriert die gekoppelte Roll-Schaukelbewegung phi(t) und den Pendel-Vorschwung
    psi_L(t), psi_R(t) der Beine mit Fußwechsel-Ereignissen bei phi = 0.
    Alle Längen (150 x 45 mm Vorlage, Beinlänge L = 50 mm) skalieren mit `scale`
    (z. B. scale = 0.5 für das 7,5-cm-Mini-Fohlen aus dem Forscher-Labor -> sqrt(2) schneller!).
    """
    g = 9.81
    L = 0.050 * scale          # Beinlänge 50 mm * scale
    Rf = 0.078 * scale         # Effektiver Krümmungsradius der Schaukelfüße [m]
    h = 0.042 * scale          # Schwerpunkthöhe [m] (h < Rf => statisch kippstabil!)
    b0 = 0.00055 * scale       # Effektiver Kufen-Offset an der Innenkante [m]
    m = 0.00169 * (scale**2)   # Masse des 150 x 45 mm Bogens bei 250 g/m² Karton (Anhang B2: ~1,7 g)
    I_roll = m * ((0.018 * scale) ** 2 + h**2)

    gamma = np.deg2rad(slope_deg)
    omega_p = np.sqrt(1.5 * g / L)  # Eigenfrequenz Papierstreifen-Pendel (~ 1/sqrt(scale))
    zeta_p = 0.18
    c_roll = 0.095 * 2.0 * np.sqrt(I_roll * m * g * (Rf - h))
    restitution = 0.78
    eta_pump = 0.34            # Anteil (< 1) von Delta E_pot = m*g*ds*sin(gamma), der in die Schaukelmode koppelt
    v_thresh_sq = 0.010 * (g / L)  # Reib-/Falzschwelle am Fußwechsel (stoppt auf zu flacher Rampe)

    state = np.array([np.deg2rad(phi0_deg), 0.0, -0.3 * gamma, 0.0, 0.8 * gamma, 0.0])
    t_curr = 0.0
    s_curr = 0.0
    step_times: list[float] = []

    ts, phis, dphis, psi_ls, psi_rs, ss = [], [], [], [], [], []

    def ode(_t: float, y: np.ndarray) -> np.ndarray:
        phi, dphi, psi_l, dpsi_l, psi_r, dpsi_r = y
        ddphi = (
            -m * g * (Rf - h) * np.sin(phi)
            - m * g * b0 * np.tanh(phi / 0.020)
            - c_roll * dphi
        ) / I_roll

        # Skaleninvariante Rückstell-/Dämpfungsrate des haftenden Standbeins (~ omega_p); Schwungbein pendelt um Lot (+gamma)
        if phi >= 0.0:
            ddpsi_l = -1.05 * omega_p * dpsi_l - 0.27 * (omega_p**2) * (psi_l + 0.35 * gamma)
            ddpsi_r = -(omega_p**2) * (psi_r - gamma) - 2.0 * zeta_p * omega_p * dpsi_r
        else:
            ddpsi_r = -1.05 * omega_p * dpsi_r - 0.27 * (omega_p**2) * (psi_r + 0.35 * gamma)
            ddpsi_l = -(omega_p**2) * (psi_l - gamma) - 2.0 * zeta_p * omega_p * dpsi_l

        return np.array([dphi, ddphi, dpsi_l, ddpsi_l, dpsi_r, ddpsi_r])

    def foot_switch(_t: float, y: np.ndarray) -> float:
        return float(y[0])

    foot_switch.terminal = True  # type: ignore[attr-defined]
    foot_switch.direction = 0    # type: ignore[attr-defined]

    while t_curr < t_end - 1e-4:
        t_eval = np.linspace(t_curr, t_end, max(20, int((t_end - t_curr) * 350 / np.sqrt(scale))))
        sol = solve_ivp(
            ode,
            (t_curr, t_end),
            state,
            events=foot_switch,
            t_eval=t_eval,
            max_step=0.005 * np.sqrt(scale),
            rtol=1e-7,
            atol=1e-9,
        )

        ts.extend(sol.t.tolist())
        phis.extend(sol.y[0].tolist())
        dphis.extend(sol.y[1].tolist())
        psi_ls.extend(sol.y[2].tolist())
        psi_rs.extend(sol.y[4].tolist())
        ss.extend([s_curr * 1000.0] * len(sol.t))

        t_curr = float(sol.t[-1])
        state = sol.y[:, -1].copy()

        if sol.status == 1 and len(sol.t_events[0]) > 0:
            t_curr = float(sol.t_events[0][0])
            state = sol.y_events[0][0].copy()
            dphi_pre = state[1]
            if dphi_pre < 0.0:
                delta_psi = max(0.0, state[4] - state[2])
            else:
                delta_psi = max(0.0, state[2] - state[4])

            ds = L * delta_psi
            if ds > 1e-5:
                step_times.append(t_curr)
            s_curr += ds
            de_pot = m * g * ds * np.sin(gamma)
            v_sq = (restitution * dphi_pre) ** 2 + (2.0 * eta_pump * de_pot / I_roll) - v_thresh_sq
            if v_sq <= 1e-5:
                break
            sgn = -1.0 if dphi_pre < 0.0 else 1.0
            state[1] = sgn * np.sqrt(v_sq)
            state[0] = sgn * 1e-4

    # Mittlere Schrittfrequenz im eingeschwungenen Zustand
    steady_steps = [t for t in step_times if t > 0.5 * t_end]
    step_freq = (len(steady_steps) - 1) / (steady_steps[-1] - steady_steps[0]) if len(steady_steps) >= 3 else 0.0

    return {
        "t": np.array(ts),
        "phi_deg": np.rad2deg(np.array(phis)),
        "dphi_deg": np.rad2deg(np.array(dphis)),
        "psi_l_deg": np.rad2deg(np.array(psi_ls)),
        "psi_r_deg": np.rad2deg(np.array(psi_rs)),
        "s_mm": np.array(ss),
        "step_freq_hz": np.array([step_freq]),
    }


def save_book_svg(out_path: Path, slope_deg: float) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    sim_small = simulate_walker(phi0_deg=3.5, slope_deg=slope_deg, t_end=3.4)
    sim_large = simulate_walker(phi0_deg=15.0, slope_deg=slope_deg, t_end=3.4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    ax1.set_facecolor("#ffffff")
    ax1.plot(sim_large["phi_deg"], sim_large["dphi_deg"], color="#93c5fd", lw=1.1, label="Start groß (15°)")
    ax1.plot(sim_small["phi_deg"], sim_small["dphi_deg"], color="#fdba74", lw=1.2, label="Start klein (3,5°)")
    mask_lc = sim_small["t"] > 2.3
    ax1.plot(
        sim_small["phi_deg"][mask_lc],
        sim_small["dphi_deg"][mask_lc],
        color="#059669",
        lw=2.2,
        label="Stabiler Grenzzyklus",
    )
    ax1.set_title("1. Phasenraum: Stabiler Grenzzyklus", fontweight="bold", color="#0f172a", fontsize=9.0)
    ax1.set_xlabel(r"Schaukelwinkel $\phi$ [Grad]")
    ax1.set_ylabel(r"Winkelgeschw. $\dot{\phi}$ [Grad/s]")
    ax1.grid(True, color="#e2e8f0", lw=0.6)
    ax1.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    ax2.set_facecolor("#ffffff")
    t = sim_small["t"]
    m2 = t <= 2.2
    slope_str = f"{slope_deg:.1f}".replace(".", ",")
    ax2.plot(t[m2], sim_small["phi_deg"][m2], color="#2563eb", lw=1.8, label=r"Schaukeln $\phi(t)$")
    ax2.plot(t[m2], sim_small["psi_r_deg"][m2], color="#ea580c", lw=1.5, label=r"Rechtes Bein $\psi_R(t)$")
    ax2.plot(t[m2], sim_small["psi_l_deg"][m2], "--", color="#059669", lw=1.4, label=r"Linkes Bein $\psi_L(t)$")
    ax2.set_title(f"2. Watschel-Takt (Hang {slope_str}°)", fontweight="bold", color="#0f172a", fontsize=9.0)
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("Winkel [Grad]")
    ax2.grid(True, color="#e2e8f0", lw=0.6)
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(pad=0.9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"[OK] SVG gespeichert unter: {out_path}")


def run_interactive(slope_deg: float, scale: float) -> None:
    sim = simulate_walker(phi0_deg=6.0, slope_deg=slope_deg, scale=scale, t_end=4.0)
    freq = float(sim["step_freq_hz"][0])
    print(
        f"Experiment 8 (Papierpferd, scale={scale:.2f}, Hang={slope_deg:.1f}°): "
        f"Schrittfrequenz = {freq:.2f} Hz, Strecke in 4,0 s = {sim['s_mm'][-1]:.1f} mm."
    )
    if matplotlib.get_backend().lower() == "agg":
        return

    fig, (ax_front, ax_ramp) = plt.subplots(1, 2, figsize=(10, 4.3))
    fig.suptitle(
        f"Experiment 8: Selbstlaufendes Papierpferd (Maßstab {scale:.2f}x, Hang {slope_deg:.1f}°, Takt {freq:.2f} Hz)",
        fontweight="bold",
    )

    step_idx = np.linspace(0, len(sim["t"]) - 1, 160, dtype=int)

    def update(k: int):
        i = step_idx[k]
        phi = np.deg2rad(sim["phi_deg"][i])
        s_mm = sim["s_mm"][i]

        ax_front.clear()
        ax_front.set_xlim(-38, 38)
        ax_front.set_ylim(-5, 65)
        ax_front.axhline(0, color="#475569", lw=2)
        ax_front.set_title(f"Frontalansicht (45 mm Breite): Rollwinkel φ = {sim['phi_deg'][i]:+.1f}°")
        c, s = np.cos(phi), np.sin(phi)
        lift = abs(15.0 * s)
        # Zwei 15 mm breite Papierbeine ([-22.5, -7.5] und [+7.5, +22.5]) + 45 mm flacher Rücken
        for x_in, x_out, col in ((-7.5, -22.5, "#2563eb"), (7.5, 22.5, "#059669")):
            pts_x = [x_out, x_in, x_in, x_out, x_out]
            pts_y = [3.0, 0.0, 50.0, 50.0, 3.0]
            rx = [px * c - py * s for px, py in zip(pts_x, pts_y)]
            ry = [lift + px * s + py * c for px, py in zip(pts_x, pts_y)]
            ax_front.fill(rx, ry, color="#fdfaf2", edgecolor=col, lw=2.0)
        ax_front.plot(
            [-22.5 * c - 50 * s, 22.5 * c - 50 * s],
            [lift - 22.5 * s + 50 * c, lift + 22.5 * s + 50 * c],
            color="#1e293b",
            lw=3.5,
        )

        ax_ramp.clear()
        ax_ramp.plot(sim["t"][:i+1], sim["s_mm"][:i+1], color="#059669", lw=2.2)
        ax_ramp.set_xlim(0, sim["t"][-1])
        ax_ramp.set_ylim(0, max(50.0, sim["s_mm"][-1] * 1.1))
        ax_ramp.set_title(f"Laufstrecke bergab: s = {s_mm:.1f} mm")
        ax_ramp.set_xlabel("Zeit t [s]")
        ax_ramp.set_ylabel("Weg s [mm]")
        ax_ramp.grid(True, alpha=0.4)
        return ()

    _anim = FuncAnimation(fig, update, frames=len(step_idx), interval=45, blit=False)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Selbstlaufendes Papierpferd")
    parser.add_argument("--slope", type=float, default=11.5, help="Rampenneigung in Grad (Standard: 11.5)")
    parser.add_argument("--scale", type=float, default=1.0, help="Längenmaßstab (1.0 = Pferd 15 cm, 0.5 = Fohlen 7,5 cm)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert SVG für den Physik-Anhang")
    args = parser.parse_args()

    svg_out = Path(__file__).resolve().parent.parent / "assets/svg/student/papierpferd_sim.svg"
    if args.save_svg:
        save_book_svg(svg_out, args.slope)
    else:
        run_interactive(args.slope, args.scale)


if __name__ == "__main__":
    main()
