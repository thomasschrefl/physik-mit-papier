#!/usr/bin/env python3
"""
papiertaenzer_sim.py — Simulation zu Experiment Nr. 18: Elektro-Papiertänzer

Modelliert die Elektrostatik, Influenz-Aufrichtmechanik und den Kontaktladungs-Hüpfzyklus
der 1:1-Papierfiguren aus dem Ausschneidebogen:
  1. Triboelektrisch geladener Ballon (R_B = 9,0 cm, Q_B = -240 nC) über einer geerdeten /
     dielektrischen Tischebene (z = 0) mittels Spiegelladungspotential Phi_ext(x, y, z),
  2. Exakte 1:1-Silhouette der 3er-La-Ola-Gelenktänzer (Höhe L = 40,0 mm, A_d = 7,12 cm²,
     Abstand b = 38,0 mm) mit thermodynamisch konsistenter elektrostatischer Ko-Energie
     U_e*(theta) = 1/2 * int c'(s, z(s)) * Phi_ext(r(s))² ds, die für theta -> 0 exakt in
     den Maxwellschen Zugspannungstensor 1/2 * eps_0 * E_z² übergeht und für aufgerichtete
     Tänzer die logarithmische Antennen-Feldüberhöhung abbildet,
  3. Freier Mini-Springer (Vorlage B1, A_s = 2,40 cm²) als Volta-Hagelschlag- /
     Relaxationsoszillator z(t), q(t) mit Influenzaufladung am Tisch (Holz vs. Alu-Backblech)
     und Kontaktladungs-Umkehr am Ballon.

Aufruf:
  pixi run sim-papiertaenzer
  pixi run python simulations/papiertaenzer_sim.py --mode wave --height 5.5
  pixi run python simulations/papiertaenzer_sim.py --mode jumper --surface metal
  pixi run python simulations/papiertaenzer_sim.py --mode curve --paper copy
  pixi run python simulations/papiertaenzer_sim.py --save-svg
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-physik-mit-papier")

import matplotlib
import numpy as np
from scipy.integrate import solve_ivp

def _is_headless() -> bool:
    if os.environ.get("DISPLAY"):
        return False
    wayland = os.environ.get("WAYLAND_DISPLAY")
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if wayland and xdg and os.path.isdir(xdg):
        return False
    return True


if "--save-svg" in os.sys.argv or _is_headless():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

G_ACC = 9.81
EPS_0 = 8.854187817e-12             # Elektrische Feldkonstante [F/m]
K_COULOMB = 1.0 / (4.0 * np.pi * EPS_0)
RHO_AIR = 1.204                     # Luftdichte bei 20 °C [kg/m³]
ETA_AIR = 1.825e-5                  # Dynamische Viskosität Luft [Pa*s]


@dataclass
class DancerParams:
    paper: str = "tissue"           # "tissue" (1 Lage 16 g/m²) oder "copy" (Kopierpapier 80 g/m²)
    grammage_gm2: float = 16.0      # Flächengewicht sigma_P [g/m²]
    length_l: float = 0.040         # Körperhöhe über Faltgelenk L [m] (40,0 mm)
    spacing_b: float = 0.038        # Mittenabstand in der 3er-Reihe b [m] (38,0 mm)
    theta0_deg: float = 10.0        # Natürlicher Falt-Ruhewinkel theta_0 [°]
    crease_kappa: float = 1.80e-6   # Falz-Drehfedersteifigkeit kappa_h [N*m/rad]
    rot_damping: float = 2.60e-7    # Viskose Gelenk-/Luftdämpfung gamma_rot [N*m*s/rad]
    balloon_radius: float = 0.090   # Ballonradius R_B [m] (9,0 cm)
    balloon_charge_nc: float = -240.0  # Triboelektrische Ballonladung Q_B [nC]
    image_factor: float = 1.0       # Spiegelladungsfaktor kappa_t der Unterlage [-]


def make_dancer_preset(paper: str = "tissue", charge_nc: float = -240.0) -> DancerParams:
    """Erzeugt Parameter für 1 Lage Taschentuch (16 g/m²) bzw. Kopierpapier (80 g/m²)."""
    if paper == "copy":
        return DancerParams(
            paper="copy",
            grammage_gm2=80.0,
            theta0_deg=10.0,
            crease_kappa=28.0e-6,
            rot_damping=9.0e-7,
            balloon_charge_nc=charge_nc,
        )
    return DancerParams(
        paper="tissue",
        grammage_gm2=16.0,
        theta0_deg=10.0,
        crease_kappa=1.80e-6,
        rot_damping=2.60e-7,
        balloon_charge_nc=charge_nc,
    )


@dataclass
class DancerGeometry:
    s_grid: np.ndarray              # Stützstellen entlang der Körperhöhe s in [0, L] [m]
    ds: float                       # Schrittweite ds [m]
    w_grid: np.ndarray              # Exakte Breite w(s) der 1:1-Silhouette [m]
    area_m2: float                  # Körperfläche A_d [m²]
    s_cm: float                     # Schwerpunktabstand vom Faltgelenk s_CM [m]
    mass_kg: float                  # Masse m_d [kg]
    i0_kgm2: float                  # Massenträgheitsmoment um Gelenk I_0 [kg*m²]
    i_add_kgm2: float               # Aerodynamisches Zusatz-Trägheitsmoment I_add [kg*m²]
    aero_quad_coeff: float          # Quadratischer Luftwiderstands-Drehmomentfaktor [kg*m²]


def dancer_width_profile(s: np.ndarray) -> np.ndarray:
    """
    Exakte Breitenfunktion w(s) der 1:1-Tänzer aus Vorlage A (L = 40,0 mm):
      - Beine/Rock:   0,0 <= s < 14,5 mm  -> w_1 = 16,0 mm
      - Arme/Brust:  14,5 <= s < 26,5 mm  -> w_2 = 26,0 mm
      - Kopf (Kreis): 26,5 <= s <= 40,0 mm -> R_h = 7,5 mm um s_c = 32,5 mm (Hals 9,0 mm)
    """
    w = np.zeros_like(s)
    m1 = (s >= 0.0) & (s < 0.0145)
    m2 = (s >= 0.0145) & (s < 0.0265)
    m3 = (s >= 0.0265) & (s <= 0.040)
    w[m1] = 0.016
    w[m2] = 0.026
    rh = 0.0075
    sc = 0.0325
    w[m3] = 2.0 * np.sqrt(np.maximum(0.0, rh**2 - (s[m3] - sc) ** 2))
    return w


def compute_dancer_geometry(p: DancerParams, n_quad: int = 400) -> DancerGeometry:
    """Integriert Fläche, Schwerpunkt und Trägheitsmoment der 1:1-Tänzersilhouette."""
    ds = p.length_l / n_quad
    s_grid = (np.arange(n_quad) + 0.5) * ds
    w_grid = dancer_width_profile(s_grid)

    area_m2 = float(np.sum(w_grid) * ds)
    s_cm = float(np.sum(w_grid * s_grid) * ds / area_m2)
    sigma_kgm2 = p.grammage_gm2 * 1e-3
    mass_kg = sigma_kgm2 * area_m2
    i0_kgm2 = float(sigma_kgm2 * np.sum(w_grid * (s_grid**2)) * ds)
    i_add_kgm2 = float((np.pi / 8.0) * RHO_AIR * np.sum((w_grid**2) * (s_grid**2)) * ds)
    aero_quad = float(0.5 * RHO_AIR * 1.25 * np.sum(w_grid * (s_grid**3)) * ds)

    return DancerGeometry(
        s_grid=s_grid,
        ds=ds,
        w_grid=w_grid,
        area_m2=area_m2,
        s_cm=s_cm,
        mass_kg=mass_kg,
        i0_kgm2=i0_kgm2,
        i_add_kgm2=i_add_kgm2,
        aero_quad_coeff=aero_quad,
    )


def external_potential(
    x: np.ndarray | float,
    y: np.ndarray | float,
    z: np.ndarray | float,
    xb: float,
    yb: float,
    hb: float,
    p: DancerParams,
) -> np.ndarray | float:
    """Spiegelladungs-Potential Phi_ext(x, y, z) des Ballons über der Tischebene z = 0."""
    qb = p.balloon_charge_nc * 1e-9
    zb = hb + p.balloon_radius
    dx2 = (x - xb) ** 2 + (y - yb) ** 2
    r_real = np.sqrt(dx2 + (z - zb) ** 2)
    r_img = np.sqrt(dx2 + (z + zb) ** 2)
    return K_COULOMB * qb * (1.0 / r_real - p.image_factor / r_img)


def vertical_field_axis(z: np.ndarray | float, hb: float, p: DancerParams) -> np.ndarray | float:
    """Vertikales elektrisches Feld E_z(0, 0, z) > 0 auf der Ballonachse (x = x_B, y = y_B)."""
    qb_abs = abs(p.balloon_charge_nc) * 1e-9
    zb = hb + p.balloon_radius
    return K_COULOMB * qb_abs * (1.0 / ((zb - z) ** 2) + p.image_factor / ((zb + z) ** 2))


def critical_maxwell_field(grammage_gm2: float, edge_factor: float = 1.0) -> float:
    """Analytische Maxwell-Abhebefeldstärke E_crit = sqrt(2 * sigma_P * g / (f_edge * eps_0))."""
    sigma_kgm2 = grammage_gm2 * 1e-3
    return float(np.sqrt(2.0 * sigma_kgm2 * G_ACC / (edge_factor * EPS_0)))


def coenergy_and_torque(
    theta_rad: float,
    xk: float,
    xb: float,
    yb: float,
    hb: float,
    p: DancerParams,
    g: DancerGeometry,
) -> tuple[float, float, float]:
    """
    Berechnet elektrostatische Ko-Energie U_e*(theta), Drehmoment tau_e = dU_e*/dtheta
    und gesamte influenzierte Gegenladung q_ind(theta) > 0 mittels zentraler Differenz.
    """
    th = float(np.clip(theta_rad, 1e-4, np.pi - 1e-4))
    dth = 1e-5

    def eval_u_q(ang: float) -> tuple[float, float]:
        y_pts = g.s_grid * np.cos(ang)
        z_pts = np.maximum(1e-6, g.s_grid * np.sin(ang))
        c_per_m = (2.0 * np.pi * EPS_0) / np.log(1.0 + (2.0 * np.pi * z_pts) / g.w_grid)
        phi = external_potential(xk, y_pts, z_pts, xb, yb, hb, p)
        u_star = 0.5 * float(np.sum(c_per_m * (phi**2)) * g.ds)
        q_ind = float(np.sum(-c_per_m * phi) * g.ds)
        return u_star, q_ind

    u_mid, q_mid = eval_u_q(th)
    u_plus, _ = eval_u_q(min(np.pi - 5e-5, th + dth))
    u_minus, _ = eval_u_q(max(5e-5, th - dth))
    tau_e = (u_plus - u_minus) / (2.0 * dth)
    return u_mid, tau_e, q_mid


def equilibrium_angle_curve(
    heights_m: np.ndarray,
    p: DancerParams,
    yb_offset: float = 0.008,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Berechnet den statischen Gleichgewichtswinkel theta_eq(h_B) [°] bei Annäherung des
    Ballons von oben (vektorisierte Ko-Energie-Auswertung entlang des stabilen Zweigs).
    """
    g = compute_dancer_geometry(p)
    th0 = np.radians(p.theta0_deg)
    angles_deg = np.zeros_like(heights_m)
    q_ind_nc = np.zeros_like(heights_m)

    th_scan = np.linspace(th0, np.radians(89.5), 450)
    dth = 1e-5
    s_row = g.s_grid[None, :]
    w_row = g.w_grid[None, :]

    def eval_grid(ang_col: np.ndarray, hb: float) -> tuple[np.ndarray, np.ndarray]:
        y_mat = np.cos(ang_col) * s_row
        z_mat = np.maximum(1e-6, np.sin(ang_col) * s_row)
        c_mat = (2.0 * np.pi * EPS_0) / np.log(1.0 + (2.0 * np.pi * z_mat) / w_row)
        phi_mat = external_potential(0.0, y_mat, z_mat, 0.0, yb_offset, hb, p)
        u_vec = 0.5 * np.sum(c_mat * (phi_mat**2), axis=1) * g.ds
        q_vec = np.sum(-c_mat * phi_mat, axis=1) * g.ds
        return u_vec, q_vec

    ang_p = np.minimum(np.pi - 5e-5, th_scan + dth)[:, None]
    ang_m = np.maximum(5e-5, th_scan - dth)[:, None]
    t_rest_vec = g.mass_kg * G_ACC * g.s_cm * np.cos(th_scan) + p.crease_kappa * (th_scan - th0)

    order = np.argsort(heights_m)[::-1]
    prev_th = th0

    for idx in order:
        hb = float(heights_m[idx])
        up, _ = eval_grid(ang_p, hb)
        um, _ = eval_grid(ang_m, hb)
        te_vec = (up - um) / (2.0 * dth)
        net_tau = te_vec - t_rest_vec

        cross = np.where((net_tau[:-1] >= 0.0) & (net_tau[1:] < 0.0))[0]
        if len(cross) > 0:
            frac = net_tau[cross] / (net_tau[cross] - net_tau[cross + 1])
            roots = th_scan[cross] + frac * (th_scan[cross + 1] - th_scan[cross])
            candidates = [float(r) for r in roots if r >= prev_th - np.radians(4.0)]
            chosen = min(candidates, key=lambda r: abs(r - prev_th)) if candidates else float(roots[-1])
        else:
            chosen = float(th_scan[-1]) if net_tau[-1] > 0.0 else float(th0)

        prev_th = chosen
        _, _, q_val = coenergy_and_torque(chosen, 0.0, 0.0, yb_offset, hb, p, g)
        angles_deg[idx] = np.degrees(chosen)
        q_ind_nc[idx] = q_val * 1e9

    return angles_deg, q_ind_nc


@dataclass
class WaveSimResult:
    t: np.ndarray
    xb_cm: np.ndarray
    theta_deg: np.ndarray           # Form (3, N): Winkel der 3 Tänzer [°]
    q_ind_nc: np.ndarray            # Form (3, N): Influenzladung der 3 Tänzer [nC]


def simulate_la_ola_wave(
    p: DancerParams,
    hb_m: float = 0.072,
    t_max: float = 2.4,
    n_pts: int = 360,
) -> WaveSimResult:
    """Simuliert die dynamische 3er-La-Ola-Welle beim horizontalen Ballon-Überflug."""
    g = compute_dancer_geometry(p)
    th0 = np.radians(p.theta0_deg)
    x_pos = np.array([-p.spacing_b, 0.0, p.spacing_b])
    i_tot = g.i0_kgm2 + g.i_add_kgm2
    yb_off = 0.008

    def balloon_x(t: float) -> float:
        # Gleichmäßiger Schwenk über die Bühne von x_B = -15,0 cm nach +15,0 cm
        return -0.150 + 0.300 * (t / t_max)

    def rhs(t: float, state: np.ndarray) -> np.ndarray:
        xb = balloon_x(t)
        deriv = np.zeros_like(state)
        for k in range(3):
            th = float(np.clip(state[2 * k], th0 * 0.5, np.radians(89.5)))
            om = float(state[2 * k + 1])
            _, tau_e, _ = coenergy_and_torque(th, float(x_pos[k]), xb, yb_off, hb_m, p, g)
            tau_g = g.mass_kg * G_ACC * g.s_cm * np.cos(th)
            tau_k = p.crease_kappa * (th - th0)
            tau_d = p.rot_damping * om + g.aero_quad_coeff * abs(om) * om

            domega = (tau_e - tau_g - tau_k - tau_d) / i_tot
            if th <= th0 and om <= 0.0 and domega < 0.0:
                domega = 0.0
            deriv[2 * k] = om
            deriv[2 * k + 1] = domega
        return deriv

    y0 = np.array([th0, 0.0, th0, 0.0, th0, 0.0])
    t_eval = np.linspace(0.0, t_max, n_pts)
    sol = solve_ivp(rhs, (0.0, t_max), y0, t_eval=t_eval, method="RK45", rtol=1e-6, atol=1e-8)

    th_deg = np.degrees(sol.y[0::2, :])
    xb_arr = np.array([balloon_x(float(tt)) for tt in sol.t])
    q_arr = np.zeros_like(th_deg)
    for idx, tt in enumerate(sol.t):
        for k in range(3):
            _, _, qv = coenergy_and_torque(
                float(sol.y[2 * k, idx]), float(x_pos[k]), float(xb_arr[idx]), yb_off, hb_m, p, g
            )
            q_arr[k, idx] = qv * 1e9

    return WaveSimResult(
        t=sol.t,
        xb_cm=xb_arr * 100.0,
        theta_deg=th_deg,
        q_ind_nc=q_arr,
    )


@dataclass
class JumperResult:
    t: np.ndarray
    z_cm: np.ndarray
    vz_cms: np.ndarray
    q_pc: np.ndarray                # Nettoladung des Mini-Springers [pC]
    n_bounces: int
    freq_hz: float


def simulate_free_jumper(
    surface: str = "metal",
    grammage_gm2: float = 16.0,
    hb_m: float = 0.045,
    charge_nc: float = -240.0,
    t_max: float = 2.0,
    dt: float = 0.0004,
) -> JumperResult:
    """
    Simuliert den freien Mini-Springer (Vorlage B1: A_s = 2,40 cm², m_s = 3,84 mg bei 16 g/m²)
    zwischen Tisch/Backblech (z = 0) und Ballonunterseite (z = h_B = 4,5 cm).
    """
    p = make_dancer_preset("tissue" if grammage_gm2 < 40.0 else "copy", charge_nc=charge_nc)
    p.grammage_gm2 = grammage_gm2
    p.image_factor = 1.0 if surface == "metal" else 0.72

    area_s = 2.40e-4                # Exakte Fünfeck-Fläche Vorlage B1: 240,0 mm² = 2,40 cm²
    mass_s = (grammage_gm2 * 1e-3) * area_s
    m_eff = mass_s + (8.0 / 3.0) * RHO_AIR * (np.sqrt(area_s / np.pi) ** 3)
    f_edge = 1.18                   # Randfeld-Überhöhung des 22×16-mm-Zuschnitts

    # Relaxationszeiten der Ladungsübertragung an Tisch/Backblech vs. Gummi-Ballon
    tau_table = 0.006 if surface == "metal" else 0.160
    tau_balloon = 0.085
    eta_transfer = 0.36             # Lokaler Kontaktladungs-Übertragungsgrad am Isolator-Ballon
    f_pol_0 = 62.0e-6               # Kurzreichweitige Dielektrikums-/Patch-Polarisationshaftung [N]
    ell_pol = 0.0022                # Abklinglänge der lokalen Patch-Gradientenkraft [m]

    ez_table = float(vertical_field_axis(0.0, hb_m, p))
    ez_bal = float(vertical_field_axis(hb_m, hb_m, p))
    q_table_eq = f_edge * EPS_0 * area_s * ez_table       # > 0 (Influenz am Tisch)
    q_bal_eq = -eta_transfer * EPS_0 * area_s * ez_bal    # < 0 (Kontaktladung am Ballon)

    r_eq = float(np.sqrt(area_s / np.pi))
    c_stokes = 16.0 * ETA_AIR * r_eq
    c_quad = 0.5 * RHO_AIR * 1.18 * area_s

    n_steps = int(round(t_max / dt)) + 1
    t_arr = np.linspace(0.0, t_max, n_steps)
    z_arr = np.zeros(n_steps)
    v_arr = np.zeros(n_steps)
    q_arr = np.zeros(n_steps)

    z = 0.0
    v = 0.0
    q = 0.0                         # Startet ungeladen beim Heranführen des Ballons
    bounces = 0
    touch_times: list[float] = []

    for i in range(n_steps):
        z_arr[i] = z
        v_arr[i] = v
        q_arr[i] = q

        if i == n_steps - 1:
            break

        ez = float(vertical_field_axis(z, hb_m, p))
        f_self_img = -p.image_factor * (q**2) / (2.0 * f_edge * EPS_0 * area_s + 16.0 * np.pi * EPS_0 * (z**2))
        f_pol = f_pol_0 / (1.0 + ((hb_m - z) / ell_pol) ** 2)
        f_elec = q * ez + f_self_img + f_pol
        f_grav = -mass_s * G_ACC
        f_drag = -(c_stokes * v + c_quad * abs(v) * v)

        if z <= 1e-7 and v <= 0.0:
            # Kontakt mit Tisch / Alu-Backblech: Influenz-Nachladung auf +q_table_eq
            q += (q_table_eq - q) * (1.0 - np.exp(-dt / tau_table))
            f_net = f_elec + f_grav
            if f_net > 0.0:
                a = f_net / m_eff
                v = a * dt
                z = max(0.0, 0.5 * a * (dt**2))
            else:
                z = 0.0
                v = 0.0
        elif z >= hb_m - 1e-7 and v >= 0.0:
            # Kontakt mit der negativ geladenen Ballonunterseite: negative Ladung klettert über
            q += (q_bal_eq - q) * (1.0 - np.exp(-dt / tau_balloon))
            f_net = f_elec + f_grav
            if f_net < 0.0:
                a = f_net / m_eff
                v = a * dt
                z = min(hb_m, hb_m + 0.5 * a * (dt**2))
            else:
                z = hb_m
                v = 0.0
        else:
            # Freier Flug zwischen Tisch und Ballon
            a = (f_elec + f_grav + f_drag) / m_eff
            v_new = v + a * dt
            z_new = z + 0.5 * (v + v_new) * dt
            if z_new >= hb_m:
                z_new = hb_m
                v_new = 0.0
                bounces += 1
                touch_times.append(float(t_arr[i + 1]))
            elif z_new <= 0.0:
                z_new = 0.0
                v_new = 0.0
            z, v = z_new, v_new

    if len(touch_times) >= 2:
        periods = np.diff(touch_times)
        freq = float(1.0 / np.mean(periods))
    else:
        freq = 0.0

    return JumperResult(
        t=t_arr,
        z_cm=z_arr * 100.0,
        vz_cms=v_arr * 100.0,
        q_pc=q_arr * 1e12,
        n_bounces=bounces,
        freq_hz=freq,
    )


def save_publication_svg(svg_path: Path) -> None:
    """Erzeugt die zweigeteilte Publikations-SVG für den Physik-Anhang (Anhang A)."""
    heights_m = np.linspace(0.008, 0.135, 130)
    p_tis = make_dancer_preset("tissue", charge_nc=-240.0)
    p_cop = make_dancer_preset("copy", charge_nc=-240.0)
    p_hum = make_dancer_preset("tissue", charge_nc=-110.0)

    th_tis, _ = equilibrium_angle_curve(heights_m, p_tis)
    th_cop, _ = equilibrium_angle_curve(heights_m, p_cop)
    th_hum, _ = equilibrium_angle_curve(heights_m, p_hum)

    wave = simulate_la_ola_wave(p_tis, hb_m=0.072, t_max=2.4)
    jmp_met = simulate_free_jumper(surface="metal", hb_m=0.045, t_max=1.8)
    jmp_wod = simulate_free_jumper(surface="wood", hb_m=0.045, t_max=1.8)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.0,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.04), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    def fmt1(val: float) -> str:
        return f"{val:.1f}".replace(".", ",")

    # --- PLOT A: Statische Aufricht-Kurve theta_eq(h_B) + Inset La-Ola-Welle ---
    ax1.set_facecolor("#f8fafc")
    h_cm = heights_m * 100.0
    ax1.plot(
        h_cm,
        th_tis,
        color="#0891b2",
        lw=2.25,
        label=r"1 Lage Taschentuch (16 g/m², $|Q_B|=240\,$nC)",
    )
    ax1.plot(
        h_cm,
        th_hum,
        color="#059669",
        lw=1.85,
        ls="-.",
        label=r"Schwache Ladung / feucht (16 g/m², $|Q_B|=110\,$nC)",
    )
    ax1.plot(
        h_cm,
        th_cop,
        color="#ea580c",
        lw=2.1,
        ls="--",
        label=r"Kopierpapier 5× schwerer (80 g/m², $|Q_B|=240\,$nC)",
    )

    ax1.set_title(r"A. Aufrichtwinkel $\theta_{\mathrm{eq}}(h_B)$ & 3er-La-Ola-Welle", fontweight="bold", color="#0f172a")
    ax1.set_xlabel(r"Ballon-Abstand über dem Tisch $h_B$ [cm]")
    ax1.set_ylabel(r"Aufrichtwinkel $\theta_{\mathrm{eq}}$ [°]")
    ax1.set_xlim(13.5, 0.8)  # Links = weit weg (13,5 cm), rechts = Ballon nähert sich (0,8 cm)
    ax1.set_ylim(0.0, 114.0)
    ax1.set_yticks([0, 15, 30, 45, 60, 75, 90])
    ax1.grid(True, color="#e2e8f0", lw=0.8)
    ax1.legend(loc="upper left", fontsize=5.8, framealpha=0.95, edgecolor="#cbd5e1")

    # Inset in Plot A (im freien Fenster h_B = 5,3..9,4 cm zwischen 10°-Basis und >67°-Taschentuchkurve)
    ax_in = ax1.inset_axes([0.32, 0.22, 0.33, 0.25])
    ax_in.set_facecolor("#ecfeff")
    ax_in.plot(wave.t, wave.theta_deg[0], color="#2563eb", lw=1.3, label="T1")
    ax_in.plot(wave.t, wave.theta_deg[1], color="#059669", lw=1.45, label="T2")
    ax_in.plot(wave.t, wave.theta_deg[2], color="#d97706", lw=1.3, label="T3")
    ax_in.set_xlim(0.0, 2.4)
    ax_in.set_ylim(8.0, 92.0)
    ax_in.set_title(r"La-Ola-Überflug ($h_B = 7{,}2\,$cm)", fontsize=5.7, fontweight="bold", pad=1.6)
    ax_in.set_xlabel("t [s]", fontsize=5.5, labelpad=0.6)
    ax_in.set_ylabel(r"$\theta_k$ [°]", fontsize=5.5, labelpad=0.6)
    ax_in.tick_params(labelsize=5.2, pad=0.9)
    ax_in.grid(True, color="#bae6fd", lw=0.5)
    ax_in.legend(loc="upper right", fontsize=4.9, ncol=3, handlelength=0.9, columnspacing=0.45, framealpha=0.88)

    # --- PLOT B: Volta-Hüpfzyklus z(t) & Ladungsumkehr q(t) des freien Mini-Springers ---
    ax2.set_facecolor("#f8fafc")
    ax2.axhline(4.5, color="#dc2626", lw=1.2, ls=":", alpha=0.85)
    ax2.text(0.04, 4.62, r"Ballonunterseite $h_B = 4{,}5\,$cm", fontsize=6.3, fontweight="bold", color="#b91c1c")

    ax2.plot(
        jmp_met.t,
        jmp_met.z_cm,
        color="#0284c7",
        lw=2.0,
        label=f"Alu-Backblech: z(t) ({fmt1(jmp_met.freq_hz)} Hz)",
    )
    ax2.plot(
        jmp_wod.t,
        jmp_wod.z_cm,
        color="#64748b",
        lw=1.45,
        ls="--",
        alpha=0.88,
        label=f"Holztisch: z(t) ({fmt1(jmp_wod.freq_hz)} Hz)",
    )

    ax2_r = ax2.twinx()
    ax2_r.axhline(0.0, color="#94a3b8", lw=0.7, ls=":")
    ax2_r.plot(
        jmp_met.t,
        jmp_met.q_pc,
        color="#ea580c",
        lw=1.45,
        ls="-.",
        alpha=0.88,
        label="Ladung q(t) [pC]",
    )
    ax2_r.set_ylabel("Springer-Ladung q(t) (Backblech) [pC]", color="#c2410c", fontsize=7.4)
    ax2_r.tick_params(axis="y", labelcolor="#c2410c", labelsize=6.9)
    ax2_r.set_ylim(-140.0, 310.0)

    ax2.set_title("B. Freier Mini-Springer: Hüpf-Oszillator z(t) & q(t)", fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("Flughöhe z(t) [cm]")
    ax2.set_xlim(0.0, 1.8)
    ax2.set_ylim(-0.25, 5.4)
    ax2.grid(True, color="#e2e8f0", lw=0.8)
    ax2.legend(loc="lower right", fontsize=6.1, framealpha=0.94, edgecolor="#cbd5e1")

    fig.tight_layout(pad=0.82)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    print(f"SVG gespeichert unter: {svg_path}")


def print_summary_table() -> None:
    """Gibt alle physikalischen Kennwerte für den Abgleich mit Anhang A aus."""
    for label, preset in [
        ("Taschentuch 16 g/m² (-240 nC)", make_dancer_preset("tissue", -240.0)),
        ("Taschentuch 16 g/m² (-110 nC)", make_dancer_preset("tissue", -110.0)),
        ("Kopierpapier 80 g/m² (-240 nC)", make_dancer_preset("copy", -240.0)),
    ]:
        g = compute_dancer_geometry(preset)
        ecrit_1 = critical_maxwell_field(preset.grammage_gm2, edge_factor=1.0)
        ecrit_edge = critical_maxwell_field(preset.grammage_gm2, edge_factor=1.18)
        # Kritischer Ballonabstand h_B,lift auf der Achse (E_z(0) = 2*k*|Q|/z_B² = E_crit)
        zb_lift_flat = np.sqrt(2.0 * K_COULOMB * abs(preset.balloon_charge_nc) * 1e-9 / ecrit_1)
        hb_lift_flat = max(0.0, zb_lift_flat - preset.balloon_radius)
        zb_lift_edge = np.sqrt(2.0 * K_COULOMB * abs(preset.balloon_charge_nc) * 1e-9 / ecrit_edge)
        hb_lift_edge = max(0.0, zb_lift_edge - preset.balloon_radius)

        hs = np.linspace(0.008, 0.14, 133)
        ths, q_nc = equilibrium_angle_curve(hs, preset)
        idx_45 = np.where(ths >= 45.0)[0]
        h_45 = float(hs[idx_45[-1]] * 100.0) if len(idx_45) > 0 else 0.0
        idx_70 = np.where(ths >= 70.0)[0]
        h_70 = float(hs[idx_70[-1]] * 100.0) if len(idx_70) > 0 else 0.0
        th_at_6cm = float(np.interp(0.06, hs, ths))
        q_at_6cm = float(np.interp(0.06, hs, q_nc))
        print(
            f"{label:31s} | A_d={g.area_m2*1e4:4.2f}cm², m_d={g.mass_kg*1e6:5.2f}mg, "
            f"s_CM={g.s_cm*1e3:5.2f}mm, I0={g.i0_kgm2*1e9:4.2f}g*mm² | "
            f"E_crit={ecrit_1*1e-3:5.1f}kV/m (h_flat={hb_lift_flat*100:4.2f}cm, h_edge={hb_lift_edge*100:4.2f}cm) | "
            f"h(45°)={h_45:4.2f}cm, h(70°)={h_70:4.2f}cm, th(6cm)={th_at_6cm:4.1f}°, q(6cm)={q_at_6cm*1e3:5.1f}pC"
        )

    wave = simulate_la_ola_wave(make_dancer_preset("tissue", -240.0), hb_m=0.072, t_max=2.4)
    peaks_t = [float(wave.t[np.argmax(wave.theta_deg[k])]) for k in range(3)]
    peaks_th = [float(np.max(wave.theta_deg[k])) for k in range(3)]
    print(
        f"La-Ola-Welle (h_B=7,2 cm)       | Peak-Zeiten t = {[round(x, 2) for x in peaks_t]} s | "
        f"Max-Winkel = {[round(x, 1) for x in peaks_th]}°"
    )

    for surf in ["metal", "wood"]:
        jr = simulate_free_jumper(surface=surf, hb_m=0.045, t_max=2.0)
        print(
            f"Mini-Springer ({surf:5s}, h_B=4,5cm) | m_s={16e-3*2.4e-4*1e6:.2f}mg | "
            f"Sprünge={jr.n_bounces:2d} in 2,0s | f={jr.freq_hz:4.2f}Hz | "
            f"q_max=+{np.max(jr.q_pc):4.1f}pC, q_min={np.min(jr.q_pc):5.1f}pC, "
            f"v_up_max={np.max(jr.vz_cms):5.1f}cm/s, v_dn_max={np.min(jr.vz_cms):6.1f}cm/s"
        )


def run_interactive(mode: str, p: DancerParams, hb_cm: float, surface: str) -> None:
    """Interaktive Visualisierung der Aufrichtkurve, La-Ola-Welle oder des Mini-Springers."""
    if mode == "curve":
        hs_m = np.linspace(0.008, 0.16, 153)
        th_deg, q_nc = equilibrium_angle_curve(hs_m, p)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
        fig.suptitle(
            f"Experiment 18: Aufrichtkurve ({p.paper}, Q_B = {p.balloon_charge_nc:.0f} nC)",
            fontweight="bold",
        )
        ax1.plot(hs_m * 100.0, th_deg, color="#0891b2", lw=2.2, label="θ_eq(h_B) [°]")
        ax1.axhline(45.0, color="#64748b", ls="--", lw=1.1, label="45°-Schwelle")
        ax1.axvline(hb_cm, color="#ea580c", ls=":", lw=1.3, label=f"h_B = {hb_cm:.1f} cm")
        ax1.set_xlabel("Ballonabstand h_B [cm]")
        ax1.set_ylabel("Aufrichtwinkel θ_eq [°]")
        ax1.set_xlim(0.8, 16.0)
        ax1.set_ylim(0.0, 90.0)
        ax1.grid(True, alpha=0.35)
        ax1.legend(loc="upper right")

        ax2.plot(hs_m * 100.0, q_nc * 1e3, color="#059669", lw=2.0, label="Influenzladung q_ind [pC]")
        ax2.axvline(hb_cm, color="#ea580c", ls=":", lw=1.3)
        ax2.set_xlabel("Ballonabstand h_B [cm]")
        ax2.set_ylabel("Kopfladung q_ind [pC]")
        ax2.set_xlim(0.8, 16.0)
        ax2.grid(True, alpha=0.35)
        ax2.legend(loc="upper right")
        fig.tight_layout()
        plt.show()
        return

    if mode == "jumper":
        jr = simulate_free_jumper(surface=surface, grammage_gm2=p.grammage_gm2, hb_m=hb_cm / 100.0, t_max=2.0)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
        fig.suptitle(f"Experiment 18: Freier Mini-Springer ({surface}, h_B = {hb_cm:.1f} cm)", fontweight="bold")
        ax1.set_xlim(-4.0, 4.0)
        ax1.set_ylim(-0.5, hb_cm + 2.5)
        ax1.axhline(0.0, color="#334155", lw=2.2)
        ax1.add_patch(plt.Circle((0.0, hb_cm + 9.0), 9.0, color="#ef4444", alpha=0.88))
        (pt,) = ax1.plot([0.0], [0.0], "D", ms=11, color="#059669")
        ax1.set_ylabel("Höhe z [cm]")
        ax1.set_title("Live-Sprungbahn")

        ax2.plot(jr.t, jr.z_cm, color="#0284c7", lw=1.8, label="z(t) [cm]")
        ax2.plot(jr.t, jr.q_pc / 20.0, color="#ea580c", lw=1.4, ls="--", label="q(t) / 20 [pC]")
        (cur,) = ax2.plot([0, 0], [-3, hb_cm + 1], color="#0f172a")
        ax2.legend(loc="upper right")
        ax2.set_xlabel("Zeit t [s]")
        ax2.grid(True, alpha=0.3)

        frames = list(range(0, len(jr.t), 12))

        def upd_j(idx: int):
            pt.set_data([0.0], [jr.z_cm[idx]])
            pt.set_color("#059669" if jr.q_pc[idx] >= 0 else "#ea580c")
            cur.set_xdata([jr.t[idx], jr.t[idx]])
            return pt, cur

        _anim = FuncAnimation(fig, upd_j, frames=frames, interval=30, blit=False)
        fig.tight_layout()
        plt.show()
        return

    wave = simulate_la_ola_wave(p, hb_m=hb_cm / 100.0, t_max=2.4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    fig.suptitle(f"Experiment 18: 3er-La-Ola-Tanzreihe ({p.paper}, h_B = {hb_cm:.1f} cm)", fontweight="bold")

    ax1.set_xlim(-12.0, 12.0)
    ax1.set_ylim(-0.8, 12.0)
    ax1.axhline(0.0, color="#334155", lw=2.2)
    bal_circle = plt.Circle((wave.xb_cm[0], hb_cm + 9.0), 9.0, color="#ef4444", alpha=0.85)
    ax1.add_patch(bal_circle)
    x_bases = [-3.8, 0.0, 3.8]
    bars = [ax1.plot([], [], lw=5.0, solid_capstyle="round")[0] for _ in range(3)]
    ax1.set_xlabel("Position x [cm]")
    ax1.set_ylabel("Kopfhöhe L sin(θ) [cm]")
    ax1.set_title("Frontansicht der 3er-Tanzbühne")
    ax1.grid(True, alpha=0.3)

    colors = ["#2563eb", "#059669", "#d97706"]
    for k in range(3):
        ax2.plot(wave.t, wave.theta_deg[k], color=colors[k], lw=1.9, label=f"Tänzer {k+1}")
    (cur,) = ax2.plot([0, 0], [0, 90], color="#0f172a")
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("Aufrichtwinkel θ_k(t) [°]")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    frames = list(range(0, len(wave.t), 3))

    def upd_w(idx: int):
        bal_circle.center = (wave.xb_cm[idx], hb_cm + 9.0)
        for k in range(3):
            h_tip = 4.0 * np.sin(np.radians(wave.theta_deg[k, idx]))
            bars[k].set_data([x_bases[k], x_bases[k]], [0.0, h_tip])
            bars[k].set_color(colors[k])
        cur.set_xdata([wave.t[idx], wave.t[idx]])
        return (*bars, bal_circle, cur)

    _anim = FuncAnimation(fig, upd_w, frames=frames, interval=35, blit=False)
    fig.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Elektrostatik-Simulation der Elektro-Papiertänzer")
    parser.add_argument("--mode", choices=["wave", "jumper", "curve"], default="wave")
    parser.add_argument("--paper", choices=["tissue", "copy"], default="tissue")
    parser.add_argument("--surface", choices=["metal", "wood"], default="metal")
    parser.add_argument("--height", type=float, default=5.5, help="Ballonabstand h_B [cm]")
    parser.add_argument("--charge", type=float, default=-240.0, help="Ballonladung Q_B [nC]")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Buch-Grafik unter assets/svg/student/")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_publication_svg(repo_root / "assets" / "svg" / "student" / "papiertaenzer_sim.svg")
        print_summary_table()
        return

    preset = make_dancer_preset(args.paper, charge_nc=args.charge)
    if args.mode == "jumper":
        jr = simulate_free_jumper(
            surface=args.surface,
            grammage_gm2=preset.grammage_gm2,
            hb_m=args.height / 100.0,
            charge_nc=args.charge,
        )
        print(
            f"Mini-Springer ({args.surface}, {preset.grammage_gm2:.0f} g/m², h_B={args.height:.1f} cm) | "
            f"Sprünge={jr.n_bounces} in 2,0 s | Frequenz f={jr.freq_hz:.2f} Hz | "
            f"q in [{np.min(jr.q_pc):.1f}, +{np.max(jr.q_pc):.1f}] pC"
        )
    elif args.mode == "curve":
        hs_scan = np.linspace(0.008, 0.18, 173)
        th_scan, _ = equilibrium_angle_curve(hs_scan, preset)
        idx45 = np.where(th_scan >= 45.0)[0]
        idx70 = np.where(th_scan >= 70.0)[0]
        h45_cm = float(hs_scan[idx45[-1]] * 100.0) if len(idx45) > 0 else 0.0
        h70_cm = float(hs_scan[idx70[-1]] * 100.0) if len(idx70) > 0 else 0.0
        hs_pt = np.array([args.height / 100.0])
        th, q_nc = equilibrium_angle_curve(hs_pt, preset)
        print(
            f"Aufricht-Kurve ({args.paper}, Q_B={args.charge:.0f} nC) | "
            f"h_B(45°)={h45_cm:.2f} cm, h_B(70°)={h70_cm:.2f} cm | "
            f"bei h_B={args.height:.1f} cm: theta_eq={th[0]:.1f}°, q_ind=+{q_nc[0]*1e3:.1f} pC"
        )
    else:
        wv = simulate_la_ola_wave(preset, hb_m=args.height / 100.0)
        print(
            f"3er-La-Ola-Welle ({args.paper}, h_B={args.height:.1f} cm) | "
            f"Max-Winkel T1..T3 = {[round(float(np.max(wv.theta_deg[k])), 1) for k in range(3)]}°"
        )

    if _is_headless():
        return
    run_interactive(args.mode, preset, args.height, args.surface)


if __name__ == "__main__":
    main()
