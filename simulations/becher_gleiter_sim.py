#!/usr/bin/env python3
"""
becher_gleiter_sim.py — Simulation zu Experiment Nr. 13: Rollender Becher-Gleiter (Magnus)

Modelliert den Gummiband-Katapultstart (exakte Impuls-Drehimpuls-Kopplung zwischen
Abwurfgeschwindigkeit v0 und Start-Winkelgeschwindigkeit omega0) sowie die nichtlineare
2D-Magnus-Flugdynamik eines rotierenden Doppel-Kegelstumpfs endlicher Streckung inkl.
viskoser Totwasser-Verengung, Helmholtz-Randwirbelverlusten, geschlossenen 9-cm-Endscheiben
(Turbo-Deckelscheiben aus 250 g/m² Karton) und aerodynamischer Rotationsdämpfung.

Aufruf:
  pixi run sim-becher-gleiter
  pixi run python simulations/becher_gleiter_sim.py --speed 6.5 --angle -12 --endplates
  pixi run python simulations/becher_gleiter_sim.py --speed 9.6 --angle 0
  pixi run python simulations/becher_gleiter_sim.py --save-svg
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import solve_ivp

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


@dataclass
class MagnusCupParams:
    d_waist: float = 0.050        # Boden-/Taillendurchmesser d1 [m] (5,0 cm)
    d_rim: float = 0.072          # Öffnungsdurchmesser d2 [m] (7,2 cm)
    cup_height: float = 0.080     # Einzelbecherhöhe h [m] -> Spannweite B = 2h = 16,0 cm
    cup_mass_g: float = 4.10      # Masse eines 200-ml-Papierbechers [g]
    tape_mass_g: float = 0.60     # Klebeband + Start-Markierband in der Mitte [g]
    endplates: bool = False       # Geschlossene Turbo-Deckelscheiben (Ø De = 9,0 cm) montiert?
    d_endplate: float = 0.090     # Außendurchmesser De der Turbo-Deckelscheiben [m] (9,0 cm)
    endplate_mass_g: float = 3.40 # Zusatzmasse beider 250-g/m²-Vollscheiben (3,18 g) + Klebestreifen [g]
    launch_height: float = 1.35   # Abwurfhöhe z0 [m]
    launch_speed: float = 6.50    # Startgeschwindigkeit v0 [m/s]
    launch_angle_deg: float = -12.0  # Startwinkel gamma0 [Grad] (-12° = leicht flach abwärts)
    spin_mode: str = "backspin"   # "backspin" (Gummi unten), "topspin" (Gummi oben), "nospin", "custom"
    custom_omega: float = 190.0   # Eigene Start-Drehrate omega0 [rad/s] falls spin_mode == "custom"


@dataclass
class RotorGeometry:
    span_b: float
    d_mean: float
    r_mean: float
    r_waist: float
    s_proj: float
    mantle_area: float
    aspect_ratio: float
    ke_factor: float
    aspect_eff: float
    mass_kg: float
    inertia_kgm2: float
    r_gyr: float
    alpha0_coupled: float


@dataclass
class MagnusFlightResult:
    params: MagnusCupParams
    geom: RotorGeometry
    t: np.ndarray
    x: np.ndarray
    z: np.ndarray
    vx: np.ndarray
    vz: np.ndarray
    speed: np.ndarray
    omega: np.ndarray
    alpha_spin: np.ndarray
    cl: np.ndarray
    cd: np.ndarray
    looped: bool


def compute_geometry(p: MagnusCupParams) -> RotorGeometry:
    """Berechnet exakte Geometrie, Masse, axiales Trägheitsmoment und Katapult-Spin-Kopplung."""
    r1 = 0.5 * p.d_waist
    r2 = 0.5 * p.d_rim
    span_b = 2.0 * p.cup_height
    d_mean = 0.5 * (p.d_waist + p.d_rim)
    r_mean = 0.5 * d_mean
    s_proj = span_b * d_mean
    slant = np.hypot(p.cup_height, r2 - r1)
    mantle_area = 2.0 * np.pi * (r1 + r2) * slant
    aspect_ratio = span_b / d_mean

    # Masseaufteilung je Becher: Boden (~20,7 %), Kegelstumpfmantel (~64,6 %), Rollrand (~14,6 %)
    f_bot, f_man, f_rim = 0.85 / 4.10, 2.65 / 4.10, 0.60 / 4.10
    m_cup = p.cup_mass_g * 1e-3
    m_bot = f_bot * m_cup
    m_man = f_man * m_cup
    m_rim = f_rim * m_cup
    m_tape = p.tape_mass_g * 1e-3

    # Exaktes Trägheitsmoment I um die Rotationsachse
    inertia = (
        2.0 * (0.5 * m_bot * r1**2 + 0.5 * m_man * (r1**2 + r2**2) + m_rim * r2**2)
        + m_tape * r1**2
    )
    mass = 2.0 * m_cup + m_tape

    if p.endplates:
        dm_e = p.endplate_mass_g * 1e-3
        r_out = 0.5 * p.d_endplate
        mass += dm_e
        inertia += 0.5 * dm_e * (r_out**2)  # Geschlossene Vollscheiben (r_in = 0)
        ke_factor = 1.0 + 1.90 * max(0.0, (p.d_endplate - p.d_rim) / d_mean)
    else:
        ke_factor = 1.0

    aspect_eff = ke_factor * aspect_ratio
    r_gyr = np.sqrt(inertia / mass)
    # Exakte Impuls-Drehimpuls-Kopplung beim Gummiband-Abrollen an r1:
    # m * v0 = J_imp, I * omega0 = r1 * J_imp  =>  alpha0 = (omega0 * R_quer) / v0 = m * r1 * R_quer / I
    alpha0_coupled = (mass * r1 * r_mean) / inertia

    return RotorGeometry(
        span_b=span_b,
        d_mean=d_mean,
        r_mean=r_mean,
        r_waist=r1,
        s_proj=s_proj,
        mantle_area=mantle_area,
        aspect_ratio=aspect_ratio,
        ke_factor=ke_factor,
        aspect_eff=aspect_eff,
        mass_kg=mass,
        inertia_kgm2=inertia,
        r_gyr=r_gyr,
        alpha0_coupled=alpha0_coupled,
    )


def magnus_coeffs(alpha: float | np.ndarray, aspect_eff: float, endplates: bool = False) -> tuple:
    """
    Liefert (C_L, C_D) als Funktion des Spin-Parameters alpha = omega * R_quer / v
    für einen Magnus-Rotor endlicher Streckung bei Re ~ 2,5e4 (nach Reid 1924, Prandtl 1925,
    Swanson 1961 und Badalamenti & Prince 2008).
    """
    a0_2d = 2.80
    oswald_e = 0.80
    alpha_sat = 2.60
    alpha_wake = 0.85

    cl_slope_3d = a0_2d / (1.0 + a0_2d / (np.pi * oswald_e * aspect_eff))
    cl = cl_slope_3d * alpha_sat * np.tanh(alpha / alpha_sat)

    cd0 = 0.92 if endplates else 0.90
    cd_min = 0.40 if endplates else 0.38
    cd_prof = cd_min + (cd0 - cd_min) * np.exp(-((alpha / alpha_wake) ** 2))
    cd_ind = (cl**2) / (np.pi * oswald_e * aspect_eff)
    cd = cd_prof + cd_ind
    return cl, cd


def simulate_magnus_flight(p: MagnusCupParams, t_max: float = 6.0) -> MagnusFlightResult:
    """Integriert die gekoppelten 2D-Schwerpunkts- und Spindämpfungs-Gleichungen bis Bodenkontakt."""
    geom = compute_geometry(p)
    rho_air = 1.204
    g_acc = 9.81
    cm_spin = 0.011 * (1.16 if p.endplates else 1.0)

    k_coup = geom.mass_kg * geom.r_waist / geom.inertia_kgm2
    if p.spin_mode == "backspin":
        omega0 = +k_coup * p.launch_speed
    elif p.spin_mode == "topspin":
        omega0 = -k_coup * p.launch_speed
    elif p.spin_mode == "nospin":
        omega0 = 0.0
    else:
        omega0 = p.custom_omega

    gamma0 = np.radians(p.launch_angle_deg)
    vx0 = p.launch_speed * np.cos(gamma0)
    vz0 = p.launch_speed * np.sin(gamma0)

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        _x, _z, vx, vz, om = y
        v = float(np.hypot(vx, vz))
        if v < 1e-6:
            return [vx, vz, 0.0, -g_acc, 0.0]

        alpha = (om * geom.r_mean) / v
        cl, cd = magnus_coeffs(alpha, geom.aspect_eff, p.endplates)
        qs = 0.5 * rho_air * v * geom.s_proj  # 1/2 * rho * v^2 * S / v

        # Widerstand entgegen v = (vx, vz), Magnus-Kraft entlang (-e_y x v) = (-vz, +vx) für om > 0
        fx = qs * (-cd * vx - cl * vz)
        fz = qs * (-cd * vz + cl * vx) - geom.mass_kg * g_acc

        v_surf = abs(om) * geom.r_mean
        m_spin = (
            0.5
            * rho_air
            * cm_spin
            * geom.mantle_area
            * (geom.r_mean**2)
            * om
            * float(np.hypot(v, v_surf))
        )
        return [vx, vz, fx / geom.mass_kg, fz / geom.mass_kg, -m_spin / geom.inertia_kgm2]

    def hit_ground(_t: float, y: np.ndarray) -> float:
        return float(y[1])

    hit_ground.terminal = True  # type: ignore[attr-defined]
    hit_ground.direction = -1   # type: ignore[attr-defined]

    sol = solve_ivp(
        rhs,
        [0.0, t_max],
        [0.0, p.launch_height, vx0, vz0, omega0],
        events=hit_ground,
        max_step=0.004,
        rtol=1e-7,
        atol=1e-9,
    )

    t = sol.t
    x, z, vx, vz, omega = sol.y
    speed = np.hypot(vx, vz)
    alpha_spin = (omega * geom.r_mean) / np.maximum(speed, 1e-5)
    cl, cd = magnus_coeffs(alpha_spin, geom.aspect_eff, p.endplates)

    neg_vx = np.where(vx < -0.15)[0]
    looped = bool(len(neg_vx) > 0 and np.any(vx[neg_vx[-1] :] > 0.30))

    return MagnusFlightResult(
        params=p,
        geom=geom,
        t=t,
        x=x,
        z=z,
        vx=vx,
        vz=vz,
        speed=speed,
        omega=omega,
        alpha_spin=alpha_spin,
        cl=cl,
        cd=cd,
        looped=looped,
    )


def save_publication_svg(svg_path: Path) -> None:
    """Erzeugt die zweigeteilte Buch-Grafik (Flugbahnen + Magnus-Polaren) für Anhang A."""
    res_std = simulate_magnus_flight(
        MagnusCupParams(launch_speed=6.5, launch_angle_deg=-12.0, spin_mode="backspin", endplates=False)
    )
    res_turbo = simulate_magnus_flight(
        MagnusCupParams(launch_speed=6.5, launch_angle_deg=-12.0, spin_mode="backspin", endplates=True)
    )
    res_loop = simulate_magnus_flight(
        MagnusCupParams(launch_speed=9.6, launch_angle_deg=0.0, spin_mode="backspin", endplates=False)
    )
    res_nospin = simulate_magnus_flight(
        MagnusCupParams(launch_speed=6.5, launch_angle_deg=0.0, spin_mode="nospin", endplates=False)
    )
    res_top = simulate_magnus_flight(
        MagnusCupParams(launch_speed=6.5, launch_angle_deg=0.0, spin_mode="topspin", endplates=False)
    )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.4,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.4,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 2.98), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # --- PLOT A: Vergleich der 5 Flugbahnen z(x) ---
    def _c(val: float, fmt: str = ".2f") -> str:
        return format(val, fmt).replace(".", ",")

    ax1.set_facecolor("#f8fafc")
    ax1.plot(
        res_turbo.x,
        res_turbo.z,
        color="#059669",
        lw=2.3,
        label=f"Backspin + Turbo-Deckel ({_c(res_turbo.x[-1])} m, {_c(res_turbo.t[-1])} s)",
    )
    ax1.plot(
        res_std.x,
        res_std.z,
        color="#10b981",
        lw=2.0,
        ls="--",
        label=f"Backspin Standard ({_c(res_std.x[-1])} m, {_c(res_std.t[-1])} s)",
    )
    ax1.plot(
        res_loop.x,
        res_loop.z,
        color="#2563eb",
        lw=2.1,
        label="Power-Start v₀ = 9,6 m/s: 360°-Looping!",
    )
    ax1.plot(
        res_nospin.x,
        res_nospin.z,
        color="#64748b",
        lw=1.8,
        ls=":",
        label=f"Handwurf ohne Spin ({_c(res_nospin.x[-1])} m, {_c(res_nospin.t[-1])} s)",
    )
    ax1.plot(
        res_top.x,
        res_top.z,
        color="#ea580c",
        lw=2.1,
        ls="-.",
        label=f"Gummi oben / Topspin ({_c(res_top.x[-1], '+.2f')} m, Sturz!)",
    )

    # Startpunkt und Looping-Scheitel markieren
    ax1.scatter([0.0], [1.35], color="#0f172a", s=24, zorder=5)
    idx_top = int(np.argmax(res_loop.z))
    ax1.annotate(
        f"Looping-Scheitel (z = {_c(res_loop.z[idx_top])} m)",
        xy=(res_loop.x[idx_top], res_loop.z[idx_top]),
        xytext=(1.28, 2.13),
        fontsize=7.3,
        fontweight="bold",
        color="#1d4ed8",
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.05},
    )

    ax1.set_title("A. Flugbahnen z(x) aus z₀ = 1,35 m Start-Höhe", fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Horizontale Distanz x [m]")
    ax1.set_ylabel("Höhe z [m]")
    ax1.set_xlim(-0.70, 4.90)
    ax1.set_ylim(0.0, 2.42)
    ax1.axvline(0.0, color="#cbd5e1", lw=0.8, ls=":")
    ax1.grid(True, color="#e2e8f0", lw=0.8)
    ax1.legend(loc="lower right", fontsize=6.85, framealpha=0.95, edgecolor="#cbd5e1")

    # --- PLOT B: Magnus-Auftrieb C_L(alpha) und Gleitzahl E = C_L / C_D ---
    ax2.set_facecolor("#f8fafc")
    alphas = np.linspace(0.0, 2.6, 200)
    cl_bare, cd_bare = magnus_coeffs(alphas, res_std.geom.aspect_eff, endplates=False)
    cl_end, cd_end = magnus_coeffs(alphas, res_turbo.geom.aspect_eff, endplates=True)
    ld_bare = cl_bare / cd_bare
    ld_end = cl_end / cd_end

    ln1 = ax2.plot(alphas, cl_end, color="#059669", lw=2.1, label=r"$C_L$ mit Turbo-Deckeln ($\Lambda_{\mathrm{eff}} = 4{,}09$)")
    ln2 = ax2.plot(alphas, cl_bare, color="#10b981", lw=1.8, ls="--", label=r"$C_L$ ohne Deckel ($\Lambda = 2{,}62$)")
    ax2.axvline(res_std.geom.alpha0_coupled, color="#64748b", lw=1.1, ls=":")
    ax2.text(
        res_std.geom.alpha0_coupled + 0.05,
        0.22,
        f"Start α₀ = {_c(res_std.geom.alpha0_coupled)}",
        fontsize=7.3,
        color="#334155",
        fontweight="bold",
    )

    ax2.set_title("B. Magnus-Beiwerte & Endscheiben-Gewinn", fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Spin-Parameter α = ω · R̄ / v [-]")
    ax2.set_ylabel("Auftriebsbeiwert C_L [-]", color="#059669")
    ax2.tick_params(axis="y", labelcolor="#059669")
    ax2.set_xlim(0.0, 2.6)
    ax2.set_ylim(0.0, 4.95)
    ax2.grid(True, color="#e2e8f0", lw=0.8)

    ax2b = ax2.twinx()
    ln3 = ax2b.plot(alphas, ld_end, color="#2563eb", lw=2.0, label=r"Gleitzahl $E$ (mit Deckeln)")
    ln4 = ax2b.plot(alphas, ld_bare, color="#ea580c", lw=1.7, ls="-.", label=r"Gleitzahl $E$ (Standard)")
    ax2b.set_ylabel(r"Gleitzahl $E = C_L / C_D$ [-]", color="#2563eb")
    ax2b.tick_params(axis="y", labelcolor="#2563eb")
    ax2b.set_ylim(0.0, 3.05)

    lines = ln1 + ln2 + ln3 + ln4
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper left", fontsize=6.75, framealpha=0.94, edgecolor="#cbd5e1")

    fig.tight_layout(pad=0.85)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    print(f"SVG gespeichert unter: {svg_path}")


def print_variant_table() -> None:
    """Gibt alle numerischen Kennwerte der 5 Buch-Varianten für die Konsistenzprüfung aus."""
    variants = [
        ("1. Handwurf ohne Spin (v0=6.5, 0°)", MagnusCupParams(launch_speed=6.5, launch_angle_deg=0.0, spin_mode="nospin")),
        ("2. Topspin / Gummi OBEN (v0=6.5, 0°)", MagnusCupParams(launch_speed=6.5, launch_angle_deg=0.0, spin_mode="topspin")),
        ("3. Backspin Standard (v0=6.5, -12°)", MagnusCupParams(launch_speed=6.5, launch_angle_deg=-12.0, spin_mode="backspin")),
        ("4. Backspin + Turbo-Deckel (v0=6.5, -12°)", MagnusCupParams(launch_speed=6.5, launch_angle_deg=-12.0, spin_mode="backspin", endplates=True)),
        ("5. Power-Schuss Looping (v0=9.6, 0°)", MagnusCupParams(launch_speed=9.6, launch_angle_deg=0.0, spin_mode="backspin")),
    ]
    for name, p in variants:
        r = simulate_magnus_flight(p)
        g = r.geom
        f0_hz = abs(r.omega[0]) / (2.0 * np.pi)
        f_end_hz = abs(r.omega[-1]) / (2.0 * np.pi)
        ld_max = float(np.max(np.abs(r.cl) / np.maximum(r.cd, 1e-6)))
        print(
            f"{name:40s} | m={g.mass_kg*1e3:5.2f}g, I={g.inertia_kgm2*1e6:4.2f}kg*mm², "
            f"Lam_eff={g.aspect_eff:4.2f}, alpha0={r.alpha_spin[0]:+5.2f}, f0={f0_hz:5.1f}Hz->f_end={f_end_hz:4.1f}Hz | "
            f"x_end={r.x[-1]:+5.2f}m, z_max={r.z.max():4.2f}m, T={r.t[-1]:4.2f}s, (L/D)_max={ld_max:4.2f}, loop={r.looped}"
        )


def run_interactive(p: MagnusCupParams) -> None:
    """Startet eine interaktive Live-Animation der Flugbahn samt rotierendem Becher."""
    if matplotlib.get_backend().lower() == "agg":
        return
    res = simulate_magnus_flight(p)
    res_ref = simulate_magnus_flight(
        MagnusCupParams(
            launch_speed=p.launch_speed,
            launch_angle_deg=p.launch_angle_deg,
            spin_mode="nospin",
            launch_height=p.launch_height,
        )
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    fig.suptitle("Experiment 13: Rollender Becher-Gleiter (Magnus-Effekt)", fontweight="bold")

    ax1.plot(res_ref.x, res_ref.z, color="#94a3b8", ls=":", lw=1.6, label="Vergleich: ohne Spin")
    ax1.plot(res.x, res.z, color="#bbf7d0", lw=2.0, label="Gesamtbahn")
    (trail_line,) = ax1.plot([], [], color="#059669", lw=2.4, label="Aktueller Flug")
    (cup_dot,) = ax1.plot([], [], "o", color="#ea580c", markersize=11)

    ax1.set_xlim(min(-0.6, float(res.x.min()) - 0.2), max(4.6, float(res.x.max()) + 0.4))
    ax1.set_ylim(0.0, max(2.4, float(res.z.max()) + 0.25))
    ax1.set_xlabel("Distanz x [m]")
    ax1.set_ylabel("Höhe z [m]")
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="upper right")

    ax2.plot(res.t, np.abs(res.omega) / (2.0 * np.pi), color="#2563eb", lw=2.0, label="Drehfrequenz f(t) [Hz]")
    ax2.plot(res.t, res.speed, color="#059669", lw=2.0, ls="--", label="Bahngeschwindigkeit v(t) [m/s]")
    (time_cursor,) = ax2.plot([0, 0], [0, max(50.0, float(np.max(np.abs(res.omega) / (2 * np.pi))))], color="#dc2626", lw=1.4)
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("f [Hz] bzw. v [m/s]")
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="upper right")

    step = max(1, len(res.t) // 140)
    frames = list(range(0, len(res.t), step)) + [len(res.t) - 1]

    def update(idx: int):
        trail_line.set_data(res.x[: idx + 1], res.z[: idx + 1])
        cup_dot.set_data([res.x[idx]], [res.z[idx]])
        time_cursor.set_xdata([res.t[idx], res.t[idx]])
        return trail_line, cup_dot, time_cursor

    _anim = FuncAnimation(fig, update, frames=frames, interval=25, blit=True, repeat=True)
    fig.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Magnus-Flugsimulation des rollenden Becher-Gleiters")
    parser.add_argument("--speed", type=float, default=6.50, help="Startgeschwindigkeit v0 [m/s] (Standard: 6.5)")
    parser.add_argument("--angle", type=float, default=-12.0, help="Startwinkel gamma0 [Grad] (Standard: -12.0)")
    parser.add_argument(
        "--spin-mode",
        choices=["backspin", "topspin", "nospin", "custom"],
        default="backspin",
        help="Drehmodus beim Abschuss (Standard: backspin = Gummiband unten)",
    )
    parser.add_argument("--omega", type=float, default=190.0, help="Eigene Drehrate [rad/s] bei --spin-mode custom")
    parser.add_argument("--endplates", action="store_true", help="Geschlossene Turbo-Deckelscheiben (Ø 9,0 cm) aktivieren")
    parser.add_argument("--height", type=float, default=1.35, help="Abwurfhöhe z0 [m] (Standard: 1.35)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Buch-Grafik unter assets/svg/student/")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_publication_svg(repo_root / "assets" / "svg" / "student" / "becher_gleiter_sim.svg")
        print_variant_table()
        return

    params = MagnusCupParams(
        launch_speed=args.speed,
        launch_angle_deg=args.angle,
        spin_mode=args.spin_mode,
        custom_omega=args.omega,
        endplates=args.endplates,
        launch_height=args.height,
    )
    res = simulate_magnus_flight(params)
    print(
        f"Flugweite x = {res.x[-1]:+.2f} m | Scheitelhöhe z_max = {res.z.max():.2f} m | "
        f"Flugzeit T = {res.t[-1]:.2f} s | Start-Drehfrequenz f0 = {abs(res.omega[0])/(2*np.pi):.1f} Hz | "
        f"Looping = {res.looped}"
    )
    run_interactive(params)


if __name__ == "__main__":
    main()
