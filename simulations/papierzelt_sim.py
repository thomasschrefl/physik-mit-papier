#!/usr/bin/env python3
"""
papierzelt_sim.py — Simulation zu Experiment Nr. 11: Das störrische Papierzelt (Bernoulli)

Modelliert die gekoppelte Aerodynamik (1D-Venturi-Strahlpumpe / Kontrollvolumen-Impulsbilanz
mit viskoser Spaltdrosselung) und nichtlineare Faltzelt-Mechanik (konstante Ellipsenzirkel-
Trägheit J = 1/3 m s^2, Lechenault-Falzscharnier, 45°-Volumen-Bifurkation dV/dtheta = L s^2 cos(2 theta)
und exakte Coulomb-Stick-Slip-Reibung auf der Tischplatte).

Aufruf:
  pixi run sim-papierzelt
  pixi run python simulations/papierzelt_sim.py --angle 34 --speed 16 --diameter 13 --mu 0.22
  pixi run python simulations/papierzelt_sim.py --save-svg
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


@dataclass
class TentParams:
    length_l: float = 0.210       # First-/Tunnellänge L [m] (DIN A5 längs: 21,0 cm)
    wing_s: float = 0.07425       # Dachschrägen-Breite s [m] (14,85 cm / 2 = 7,425 cm)
    grammage: float = 80.0        # Flächenmasse rho_A [g/m^2]
    theta_rest_deg: float = 34.0  # Spannungsfreier Dachwinkel theta_r [Grad] (Phi_0 = 180° - 2*theta_r)
    mu_table: float = 0.22        # Reibungskoeffizient Papier–Tisch [-]
    jet_diam_mm: float = 13.0     # Effektiver Düsendurchmesser d_0 [mm] (gespitzte Lippen / Trinkhalm)
    jet_speed: float = 16.0       # Ausströmgeschwindigkeit u_0 [m/s]
    t_blow_start: float = 0.15    # Beginn des Pustens [s]
    t_blow_end: float = 1.05      # Ende des Pustens [s]
    t_total: float = 1.60         # Gesamtsimulationsdauer [s]


@dataclass
class TentResult:
    params: TentParams
    t: np.ndarray
    u_jet: np.ndarray
    theta_deg: np.ndarray
    height_cm: np.ndarray
    width_cm: np.ndarray
    dp_mean_pa: np.ndarray
    w_bend_mm: np.ndarray
    mass_g: float
    kappa_c_mn: float
    d_plate_mj: float
    theta_init_deg: float
    theta_min_blow_deg: float
    theta_max_blow_deg: float
    theta_final_deg: float


def paper_properties(grammage: float) -> tuple[float, float, float, float]:
    """Liefert (rho_A [kg/m^2], Dicke h [m], Plattensteifigkeit D [N*m], Falzsteifigkeit kappa_c [N/rad])."""
    rho_a = grammage * 1e-3
    h = (grammage / 80.0) * 0.10e-3
    e_mod = 4.0e9
    nu = 0.30
    d_plate = e_mod * h**3 / (12.0 * (1.0 - nu**2))
    l_star = 450.0 * h  # Lechenault-Falzlängenskala L* = gamma * h
    kappa_c = d_plate / l_star
    return rho_a, h, d_plate, kappa_c


def mean_tunnel_underpressure(
    theta_rad: float,
    u_jet: float,
    length_l: float,
    wing_s: float,
    jet_area_a0: float,
    rho_air: float = 1.20,
    nu_air: float = 1.52e-5,
    c_mix: float = 0.72,
) -> float:
    """
    Berechnet den räumlich gemittelten Unterdruck Delta p_quer = p_0 - p_quer(theta) [Pa]
    im Zelt-Tunnel mittels 1D-Strahlpumpen-Impulsbilanz (Venturi-Ejektor) inkl. viskoser
    Darcy-Weisbach-Spaltdrosselung für theta -> 0 bzw. theta -> pi/2.
    """
    if u_jet <= 1e-3 or theta_rad <= np.radians(0.8) or theta_rad >= np.radians(89.2):
        return 0.0

    # Dreiecks-Tunnelquerschnitt A_T(theta) = 1/2 s^2 sin(2 theta) & benetzter Umfang U_T
    a_t = 0.5 * wing_s**2 * np.sin(2.0 * theta_rad)
    perim_u = 2.0 * wing_s * (1.0 + np.cos(theta_rad))
    d_hyd = 4.0 * a_t / max(perim_u, 1e-6)

    # Erfasstes Flächenverhältnis (Mund/Halm 5 cm vor dem Zelt: bei engem Spalt strömt Überschuss außen vorbei)
    eps = jet_area_a0 / (jet_area_a0 + a_t)

    # Viskoser Rohrreibungsverlust zeta_R = lambda * L / D_h im flachen Spalt
    u_est = max(0.5, eps * u_jet)
    re_dh = max(10.0, u_est * d_hyd / nu_air)
    lam = 64.0 / re_dh + 0.03
    zeta_r = lam * length_l / max(d_hyd, 1e-5)

    # Exakte Strahlpumpen-Lösung mit Eintrittsverlust zeta_e = 0.08 und Wandreibung:
    # 1/2 (1 + zeta_e) u_1^2 + 1/2 zeta_R [eps u_0 + (1-eps) u_1]^2 = eps (1-eps) (u_0 - u_1)^2
    # Für kleines zeta_R geschlossen lösbar über effektiven Dämpfungsfaktor:
    c_ej = np.sqrt(2.0 * eps * (1.0 - eps) / (1.08 + 0.65 * zeta_r))
    u1 = u_jet * c_ej / (1.0 + c_ej)
    dp_inlet = 0.5 * rho_air * u1**2 / (1.0 + 0.25 * zeta_r)
    return float(c_mix * dp_inlet)


def find_initial_equilibrium(params: TentParams) -> float:
    """Bestimmt den statischen Aufstellwinkel theta_start [rad] beim sanften Absetzen aus theta_r."""
    rho_a, _, _, kappa_c = paper_properties(params.grammage)
    m = 2.0 * rho_a * params.length_l * params.wing_s
    g = 9.81
    th_r = np.radians(params.theta_rest_deg)

    for th_deg in np.linspace(params.theta_rest_deg, 2.5, 1500):
        th = np.radians(th_deg)
        q_grav = 0.5 * m * g * params.wing_s * np.cos(th)
        q_crease = 4.0 * params.length_l * kappa_c * (th_r - th)
        q_fric_max = params.mu_table * m * g * params.wing_s * np.sin(th)
        if q_grav - q_crease <= q_fric_max:
            return float(th)
    return float(np.radians(2.5))


def simulate_tent(params: TentParams, dt: float = 0.0005) -> TentResult:
    """Integriert die Lagrange-Bewegungsgleichung mit exaktem Coulomb-Stick-Slip-Übergang."""
    g = 9.81
    rho_a, _, d_plate, kappa_c = paper_properties(params.grammage)
    L = params.length_l
    s = params.wing_s
    m = 2.0 * rho_a * L * s
    j_eff = (1.0 / 3.0) * m * s**2  # Konstante verallgemeinerte Trägheit!
    th_r = np.radians(params.theta_rest_deg)
    a0 = np.pi * (params.jet_diam_mm * 1e-3) ** 2 / 4.0

    th = find_initial_equilibrium(params)
    th_init = th
    om = 0.0

    t_arr = np.arange(0.0, params.t_total + 0.5 * dt, dt)
    u_arr = np.zeros_like(t_arr)
    th_arr = np.zeros_like(t_arr)
    dp_arr = np.zeros_like(t_arr)
    wb_arr = np.zeros_like(t_arr)

    th_min_stop = np.radians(2.0)
    th_max_stop = np.radians(88.0)
    t_ramp = 0.05

    for i, t in enumerate(t_arr):
        ramp_up = np.clip((t - params.t_blow_start) / t_ramp, 0.0, 1.0)
        ramp_dn = np.clip((params.t_blow_end - t) / t_ramp, 0.0, 1.0)
        u = params.jet_speed * ramp_up * ramp_dn
        u_arr[i] = u

        dp = mean_tunnel_underpressure(th, u, L, s, a0)
        dp_arr[i] = dp
        # Elastische Platten-Durchbiegung einer Dachseite unter Querlast dp
        wb_arr[i] = min(0.65 * s * np.sin(th), 5.0 * dp * s**4 / (384.0 * d_plate)) * 1e3

        # Verallgemeinertes Antriebsmoment (Schwerkraft + Falzscharnier + 45°-Volumenterm + Luft-/Falzdämpfung)
        q_drive = (
            -0.5 * m * g * s * np.cos(th)
            + 4.0 * L * kappa_c * (th_r - th)
            - dp * L * s**2 * np.cos(2.0 * th)
            - 16.0 * j_eff * om
        )

        # Gesamte Tisch-Normalkraft 2*F_N und maximales Coulomb-Haftreibungsmoment
        two_fn = max(0.0, m * g + 2.0 * dp * L * s * np.cos(th))
        q_fmax = params.mu_table * two_fn * s * np.sin(th)

        # Exakte Stick-Slip-Verzweigung inkl. einseitiger Anschläge bei 2° (Tisch) und 88° (Zuklappen)
        at_floor = th <= th_min_stop + 1e-7 and q_drive <= 0.0
        at_ceil = th >= th_max_stop - 1e-7 and q_drive >= 0.0

        if (at_floor or at_ceil) and abs(om) < 1e-4:
            om = 0.0
        elif abs(om) < 1e-4 and abs(q_drive) <= q_fmax:
            om = 0.0
        else:
            slip_dir = np.sign(om) if abs(om) >= 1e-4 else np.sign(q_drive)
            q_fric = -q_fmax * slip_dir
            om_new = om + ((q_drive + q_fric) / j_eff) * dt
            # Nulldurchgang der Winkelgeschwindigkeit -> Haftprüfung (kein numerisches Rattern)
            if om * om_new < 0.0 and abs(q_drive) <= q_fmax:
                om = 0.0
            else:
                om = om_new
                th = th + om * dt
                if th <= th_min_stop:
                    th = th_min_stop
                    om = max(0.0, om)
                elif th >= th_max_stop:
                    th = th_max_stop
                    om = min(0.0, om)

        th_arr[i] = th

    th_deg = np.degrees(th_arr)
    blow_mask = (t_arr >= params.t_blow_start) & (t_arr <= params.t_blow_end)

    return TentResult(
        params=params,
        t=t_arr,
        u_jet=u_arr,
        theta_deg=th_deg,
        height_cm=100.0 * s * np.sin(th_arr),
        width_cm=200.0 * s * np.cos(th_arr),
        dp_mean_pa=dp_arr,
        w_bend_mm=wb_arr,
        mass_g=m * 1e3,
        kappa_c_mn=kappa_c * 1e3,
        d_plate_mj=d_plate * 1e3,
        theta_init_deg=float(np.degrees(th_init)),
        theta_min_blow_deg=float(th_deg[blow_mask].min()),
        theta_max_blow_deg=float(th_deg[blow_mask].max()),
        theta_final_deg=float(th_deg[-1]),
    )


def save_book_figure(svg_path: Path) -> None:
    """Erzeugt die zweigeteilte Publikationsgrafik für den Physik-Anhang (Seite 2)."""
    res_flat = simulate_tent(TentParams(theta_rest_deg=34.0, jet_diam_mm=13.0, jet_speed=16.0, mu_table=0.22))
    res_straw = simulate_tent(TentParams(theta_rest_deg=34.0, jet_diam_mm=6.0, jet_speed=24.0, mu_table=0.22))
    res_steep = simulate_tent(TentParams(theta_rest_deg=62.0, jet_diam_mm=13.0, jet_speed=16.0, mu_table=0.22))
    res_card = simulate_tent(TentParams(theta_rest_deg=34.0, grammage=220.0, jet_diam_mm=13.0, jet_speed=16.0, mu_table=0.22))
    res_cloth = simulate_tent(TentParams(theta_rest_deg=34.0, jet_diam_mm=13.0, jet_speed=16.0, mu_table=0.75))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.6,
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.8,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.55), dpi=150)
    fig.patch.set_facecolor("white")

    # --- LINKS: Zeitverlauf Dachwinkel theta(t) für alle Varianten + 45°-Separatrix ---
    ax1.axvspan(0.15, 1.05, color="#ffedd5", alpha=0.65, label="Puste-Intervall (0,15–1,05 s)")
    ax1.axhline(45.0, color="#64748b", linestyle=":", linewidth=1.2, label="45°-Volumenmaximum (dV/dθ = 0)")

    ax1.plot(res_flat.t, res_flat.theta_deg, color="#ea580c", linewidth=2.2, label="Flaches Zelt (80 g/m², Mund)")
    ax1.plot(res_straw.t, res_straw.theta_deg, color="#2563eb", linestyle="--", linewidth=1.8, label="Trinkhalm-Düse (d₀ = 6 mm, 24 m/s)")
    ax1.plot(res_steep.t, res_steep.theta_deg, color="#059669", linewidth=2.1, label="Steiles Turm-Zelt (θ₀ = 61° > 45°)")
    ax1.plot(res_card.t, res_card.theta_deg, color="#7c3aed", linestyle="-.", linewidth=1.7, label="Tonkarton (220 g/m², κ_c ∝ h²)")
    ax1.plot(res_cloth.t, res_cloth.theta_deg, color="#94a3b8", linestyle=":", linewidth=1.9, label="Tischdecke (μ = 0,75: Selbsthemmung)")

    ax1.annotate(
        "duckt sich flach\n(θ → 2°)",
        xy=(0.40, 2.5),
        xytext=(0.43, 12.5),
        fontsize=7.6,
        color="#c2410c",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.0),
    )
    th_fin_str = f"{res_flat.theta_final_deg:.1f}".replace(".", ",")
    ax1.annotate(
        f"federt hoch\n({th_fin_str}°)",
        xy=(1.30, res_flat.theta_final_deg),
        xytext=(1.17, 10.5),
        fontsize=7.6,
        color="#c2410c",
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.0),
    )
    ax1.annotate(
        "klappt nach\ninnen zu (88°)",
        xy=(0.45, 87.5),
        xytext=(0.48, 73.5),
        fontsize=7.6,
        color="#047857",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0),
    )

    ax1.set_title("A. Zeltdynamik θ(t): 45°-Bifurkation & Stehauf-Effekt", fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Zeit t [s]")
    ax1.set_ylabel("Dachneigungswinkel θ [Grad]")
    ax1.set_xlim(0.0, 1.60)
    ax1.set_ylim(0.0, 93.0)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.78), fontsize=6.6, framealpha=0.93)

    # --- RECHTS: Phasendiagramm Aerodynamisches Moment Q_p(theta) & Unterdruck Delta p(theta) ---
    th_grid_deg = np.linspace(2.0, 88.0, 350)
    th_grid = np.radians(th_grid_deg)
    p0 = TentParams()
    a0_mouth = np.pi * (13.0e-3) ** 2 / 4.0
    a0_straw = np.pi * (6.0e-3) ** 2 / 4.0
    a0_hauch = np.pi * (28.0e-3) ** 2 / 4.0  # Offener Mund: gleiches Volumen Q ~ 2.1 L/s -> u0 = 3.45 m/s

    dp_mouth = np.array([mean_tunnel_underpressure(th, 16.0, p0.length_l, p0.wing_s, a0_mouth) for th in th_grid])
    dp_straw = np.array([mean_tunnel_underpressure(th, 24.0, p0.length_l, p0.wing_s, a0_straw) for th in th_grid])
    dp_hauch = np.array([mean_tunnel_underpressure(th, 3.45, p0.length_l, p0.wing_s, a0_hauch) for th in th_grid])

    # Aerodynamisches Antriebsmoment Q_p(theta) = -dp * L * s^2 * cos(2*theta) (negativ = drückt flach, positiv = klappt zu)
    qp_mouth_mnm = -dp_mouth * p0.length_l * p0.wing_s**2 * np.cos(2.0 * th_grid) * 1e3
    qp_straw_mnm = -dp_straw * p0.length_l * p0.wing_s**2 * np.cos(2.0 * th_grid) * 1e3
    qp_hauch_mnm = -dp_hauch * p0.length_l * p0.wing_s**2 * np.cos(2.0 * th_grid) * 1e3

    ax2.axhline(0.0, color="#334155", linewidth=1.0)
    ax2.axvline(45.0, color="#64748b", linestyle=":", linewidth=1.2)
    ax2.axvspan(2.0, 45.0, color="#fff7ed", alpha=0.55)
    ax2.axvspan(45.0, 88.0, color="#ecfdf5", alpha=0.50)

    ax2.plot(th_grid_deg, qp_mouth_mnm, color="#ea580c", linewidth=2.2, label="Gespitzte Lippen (13 mm, 16 m/s)")
    ax2.plot(th_grid_deg, qp_straw_mnm, color="#2563eb", linestyle="--", linewidth=1.9, label="Trinkhalm-Düse (6 mm, 24 m/s)")
    ax2.plot(th_grid_deg, qp_hauch_mnm, color="#64748b", linestyle="-.", linewidth=1.7, label="Offener Hauch (28 mm, 3,5 m/s)")

    # Reibungs-Selbsthemmungsgrenzen markieren
    th_lock_smooth = 0.5 * np.degrees(np.arctan(1.0 / 0.22))
    th_lock_cloth = 0.5 * np.degrees(np.arctan(1.0 / 0.75))
    ax2.axvline(th_lock_cloth, color="#94a3b8", linestyle="--", linewidth=1.1)
    ax2.text(th_lock_cloth - 1.1, 10.6, "θ_lock (Tuch 26,6°)", rotation=90, va="top", ha="right", fontsize=7.0, color="#475569")
    ax2.axvline(th_lock_smooth, color="#d97706", linestyle="--", linewidth=1.1)
    ax2.text(th_lock_smooth - 1.1, 10.6, "θ_lock (Tisch 38,8°)", rotation=90, va="top", ha="right", fontsize=7.0, color="#b45309")

    ax2.text(23.5, -8.3, "θ < 45°: Sog drückt\nflach (Q_p < 0)", fontsize=7.5, color="#c2410c", fontweight="bold", ha="center")
    ax2.text(60.5, 6.6, "θ > 45°: Sog klappt\ninnen zu (Q_p > 0)", fontsize=7.5, color="#047857", fontweight="bold", ha="center")

    ax2.set_title("B. Aerodynamisches Moment Q_p(θ) & Selbsthemmung", fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Dachneigungswinkel θ [Grad]")
    ax2.set_ylabel("Sog-Drehmoment Q_p(θ) [mN·m]")
    ax2.set_xlim(2.0, 88.0)
    ax2.set_ylim(-9.4, 11.4)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=7.0, framealpha=0.92)

    fig.tight_layout()
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"SVG gespeichert: {svg_path}")


def run_interactive(params: TentParams) -> None:
    """Interaktive Echtzeit-Animation des Papierzelts (Querschnitt + Zeitverlauf)."""
    res = simulate_tent(params)
    print(
        f"Papierzelt ({params.grammage:.0f} g/m², m = {res.mass_g:.2f} g, kappa_c = {res.kappa_c_mn:.2f} mN/rad):\n"
        f"  Startwinkel:        theta_start = {res.theta_init_deg:.1f}° (Breite {200*params.wing_s*np.cos(np.radians(res.theta_init_deg)):.1f} cm, "
        f"Höhe {100*params.wing_s*np.sin(np.radians(res.theta_init_deg)):.1f} cm)\n"
        f"  Während des Pustens: min = {res.theta_min_blow_deg:.1f}°, max = {res.theta_max_blow_deg:.1f}°, "
        f"max. Unterdruck = {res.dp_mean_pa.max():.2f} Pa\n"
        f"  Nach dem Pusten:    theta_ende  = {res.theta_final_deg:.1f}°"
    )

    if matplotlib.get_backend().lower() == "agg":
        return

    fig, (ax_tent, ax_plot) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    s_cm = params.wing_s * 100.0
    ax_tent.set_xlim(-s_cm * 1.15, s_cm * 1.15)
    ax_tent.set_ylim(-1.0, s_cm * 1.15)
    ax_tent.set_aspect("equal")
    ax_tent.axhline(0.0, color="#475569", lw=2.5)
    ax_tent.set_title("Papierzelt im Querschnitt")
    ax_tent.set_xlabel("x [cm]")
    ax_tent.set_ylabel("z [cm]")

    (line_roof,) = ax_tent.plot([], [], color="#0f172a", lw=3.0)
    txt_state = ax_tent.text(0.03, 0.92, "", transform=ax_tent.transAxes, fontsize=9.5, va="top")

    ax_plot.plot(res.t, res.theta_deg, color="#ea580c", lw=2.0, label="θ(t) [Grad]")
    ax_plot.axhline(45.0, color="#64748b", ls=":", lw=1.0)
    (cursor,) = ax_plot.plot([], [], "o", color="#2563eb", ms=7)
    ax_plot.set_xlim(0.0, params.t_total)
    ax_plot.set_ylim(0.0, 92.0)
    ax_plot.set_xlabel("Zeit t [s]")
    ax_plot.set_ylabel("Dachwinkel θ [Grad]")
    ax_plot.grid(True, alpha=0.3)

    step = max(1, len(res.t) // 160)
    frames = range(0, len(res.t), step)

    def update(idx: int):
        th = np.radians(res.theta_deg[idx])
        a = s_cm * np.cos(th)
        h = s_cm * np.sin(th)
        # Leichte elastische Durchbiegung nach innen visualisieren
        wb_cm = res.w_bend_mm[idx] * 0.1
        s_grid = np.linspace(0.0, 1.0, 25)
        sag = wb_cm * np.sin(np.pi * s_grid)
        xr = a * (1.0 - s_grid) - sag * np.sin(th)
        zr = h * s_grid - sag * np.cos(th)
        zr = np.maximum(0.0, zr)
        x_full = np.concatenate([-xr[::-1], xr[1:]])
        z_full = np.concatenate([zr[::-1], zr[1:]])
        line_roof.set_data(x_full, z_full)
        cursor.set_data([res.t[idx]], [res.theta_deg[idx]])
        txt_state.set_text(f"t = {res.t[idx]:.2f} s\nu₀ = {res.u_jet[idx]:.1f} m/s\nΔp = {res.dp_mean_pa[idx]:.1f} Pa")
        return line_roof, cursor, txt_state

    _anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=True)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Das störrische Papierzelt (Bernoulli)")
    parser.add_argument("--angle", type=float, default=34.0, help="Falz-Ruhewinkel theta_r in Grad (Standard: 34)")
    parser.add_argument("--speed", type=float, default=16.0, help="Blasgeschwindigkeit u_0 in m/s (Standard: 16)")
    parser.add_argument("--diameter", type=float, default=13.0, help="Düsendurchmesser d_0 in mm (Standard: 13)")
    parser.add_argument("--mu", type=float, default=0.22, help="Reibungskoeffizient Tisch (Standard: 0.22)")
    parser.add_argument("--grammage", type=float, default=80.0, help="Flächenmasse Papier in g/m^2 (Standard: 80)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Buch-Plot unter assets/svg/student/")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_book_figure(repo_root / "assets" / "svg" / "student" / "papierzelt_sim.svg")
        # Zusätzlich Kennzahlen aller Varianten für Konsistenzprüfung ausgeben
        for lbl, kw in [
            ("Flach (80g, Mund 13mm, 16m/s)", dict(theta_rest_deg=34.0, jet_diam_mm=13.0, jet_speed=16.0, mu_table=0.22)),
            ("Trinkhalm (80g, 6mm, 24m/s)", dict(theta_rest_deg=34.0, jet_diam_mm=6.0, jet_speed=24.0, mu_table=0.22)),
            ("Offener Hauch (28mm, 3.45m/s)", dict(theta_rest_deg=34.0, jet_diam_mm=28.0, jet_speed=3.45, mu_table=0.22)),
            ("Steiles Zelt (theta_r=62°)", dict(theta_rest_deg=62.0, jet_diam_mm=13.0, jet_speed=16.0, mu_table=0.22)),
            ("Tonkarton (220 g/m²)", dict(theta_rest_deg=34.0, grammage=220.0, jet_diam_mm=13.0, jet_speed=16.0, mu_table=0.22)),
            ("Tischdecke (mu=0.75)", dict(theta_rest_deg=34.0, jet_diam_mm=13.0, jet_speed=16.0, mu_table=0.75)),
        ]:
            r = simulate_tent(TentParams(**kw))
            print(
                f"{lbl:30s}: start={r.theta_init_deg:5.1f}° (2a={r.width_cm[0]:4.1f}cm, H={r.height_cm[0]:3.1f}cm) "
                f"| min={r.theta_min_blow_deg:4.1f}°, max={r.theta_max_blow_deg:4.1f}°, end={r.theta_final_deg:4.1f}° "
                f"| dp_0={mean_tunnel_underpressure(np.radians(r.theta_init_deg), r.params.jet_speed, r.params.length_l, r.params.wing_s, np.pi*(r.params.jet_diam_mm*1e-3)**2/4):5.2f} Pa, "
                f"dp_max={r.dp_mean_pa.max():5.2f} Pa, w_bend_max={r.w_bend_mm.max():4.1f} mm"
            )
        return

    params = TentParams(
        theta_rest_deg=args.angle,
        jet_speed=args.speed,
        jet_diam_mm=args.diameter,
        mu_table=args.mu,
        grammage=args.grammage,
    )
    run_interactive(params)


if __name__ == "__main__":
    main()
