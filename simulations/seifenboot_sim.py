#!/usr/bin/env python3
"""
seifenboot_sim.py — Simulation zu Experiment Nr. 17: Das Raketen-Seifenboot (Marangoni)

Modelliert den kapillaren Marangoni-Antrieb und die planare 3-DOF-Hydrodynamik der vier
1:1-Papierboote aus dem Ausschneidebogen (L = 50,0 mm, B = 30,0 mm, Kammer-Ø = 10,0 mm):
  - Exakte 1:1-Rumpfgeometrie (Fünfeck mit Schlüsselloch-Kammer) inkl. analytischer Fläche,
    Schwerpunktlage r_CM und Gier-Trägheitsmoment I_zz über 2D-Gebietsintegration,
  - Geschlossener Kontursatz der Grenzflächenspannung: Kraft F_M = w_n * Delta_gamma * (-n_exit)
    und Drehmoment tau_M = [(r_exit - r_CM) x F_M]_z am Düsenaustritt r_exit,
  - Langmuir-Szyszkowski-Zustandsgleichung gamma(a) mit Mizellgrenze gamma_CMC = 30,0 mN/m
    sowie strenger Tensid-Stoffmengenerhaltung N_in(t) + N_out(t) = N_0 bei Marangoni-
    Ausbreitungsgeschwindigkeit u_s = (Delta_gamma² / (rho_w * eta_w * l_n))^(1/3),
  - Planare 3-DOF-Bewegungsgleichungen (Surge u, Sway v, Yaw omega) mit laminarer
    Blasius-Grenzschichtreibung (~ u^(3/2)), Bug-Formwiderstand (~ u²), Stokes-Gleitboden
    und analytisch streifenintegriertem Rotationswiderstand.

Aufruf:
  pixi run sim-seifenboot
  pixi run python simulations/seifenboot_sim.py --boat standard
  pixi run python simulations/seifenboot_sim.py --boat wide
  pixi run python simulations/seifenboot_sim.py --boat narrow
  pixi run python simulations/seifenboot_sim.py --boat spinner
  pixi run python simulations/seifenboot_sim.py --pre-contaminated
  pixi run python simulations/seifenboot_sim.py --save-svg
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

G_ACC = 9.81
RHO_WATER = 998.0
ETA_WATER = 1.002e-3               # Dynamische Viskosität bei 20 °C [Pa*s]
NU_WATER = ETA_WATER / RHO_WATER   # Kinematische Viskosität [m²/s]
GAMMA_CLEAN = 0.0728               # Oberflächenspannung sauberes Wasser (20 °C) [N/m]
GAMMA_CMC = 0.0300                 # Oberflächenspannung ab Mizellgrenze (CMC) [N/m]
RG_T_GAMMA_INF = 0.00780           # Szyszkowski-Skala R_g * T * Gamma_inf [N/m] (293,15 K)
GAMMA_INF_MOL = 3.20e-6            # Maximale Monolagen-Belegung Gamma_inf [mol/m²]
A_CMC = float(np.exp((GAMMA_CLEAN - GAMMA_CMC) / RG_T_GAMMA_INF) - 1.0)  # ~ 240.5


THETA_CMC = A_CMC / (1.0 + A_CMC)  # ~ 0.99586 (Sättigungs-Bedeckungsgrad an der CMC)


@dataclass
class BoatParams:
    variant: str = "standard"          # "standard" (4 mm), "wide" (8 mm), "narrow" (2 mm), "spinner" (4 mm seitlich)
    length_l: float = 0.050            # Gesamtlänge L [m] (50,0 mm)
    body_length_lb: float = 0.032      # Rechteck-Rumpflänge L_b [m] (32,0 mm)
    width_b: float = 0.030             # Rumpfbreite B [m] (30,0 mm)
    chamber_xc: float = 0.011          # Kammerzentrum x_c ab Heck [m] (11,0 mm)
    chamber_rc: float = 0.005          # Kammerradius R_c [m] (5,0 mm -> Ø 10,0 mm)
    nozzle_width_wn: float = 0.004     # Düsenbreite w_n [m]
    side_nozzle: bool = False          # True = Boot 4 (Seitendüse rechts/Steuerbord bei y = -B/2)
    grammage: float = 250.0            # Flächengewicht gewachster Tonkarton sigma_P [g/m²]
    bowl_diameter_m: float = 0.30      # Durchmesser der Wasserschüssel / äquiv. Rinne [m]
    initial_soap_mol: float = 3.2e-7   # Aktive Tensidmenge am Zahnstocher N_0 [mol] (~0,09 mg)
    plume_entrainment: float = 5.5     # Mizellarer Sublayer-Transportfaktor lambda_p [-]
    pre_contaminated: bool = False     # Zweitstart ohne Wasserwechsel ("Totes Wasser")


def make_boat_preset(
    variant: str = "standard",
    bowl_diameter_m: float = 0.30,
    pre_contaminated: bool = False,
) -> BoatParams:
    """Erzeugt die vier exakt zum 1:1-Ausschneidebogen passenden Bootsvarianten."""
    if variant == "wide":
        p = BoatParams(variant="wide", nozzle_width_wn=0.008, side_nozzle=False)
    elif variant == "narrow":
        p = BoatParams(variant="narrow", nozzle_width_wn=0.002, side_nozzle=False)
    elif variant == "spinner":
        p = BoatParams(variant="spinner", nozzle_width_wn=0.004, side_nozzle=True)
    elif variant == "overdose":
        # Zu viel Spülmittel ("Schuss aus der Flasche"): überflutet das ganze Heck
        p = BoatParams(
            variant="overdose",
            nozzle_width_wn=0.004,
            plume_entrainment=45.0,
            initial_soap_mol=5.0e-6,
        )
    else:
        p = BoatParams(variant="standard", nozzle_width_wn=0.004, side_nozzle=False)

    p.bowl_diameter_m = bowl_diameter_m
    p.pre_contaminated = pre_contaminated
    return p


@dataclass
class BoatGeometry:
    pentagon_area_m2: float
    cutout_area_m2: float
    net_area_m2: float
    cavity_length_ln: float
    mass_kg: float
    draft_m: float
    x_cm: float
    y_cm: float
    izz_kgm2: float
    r_exit: np.ndarray
    n_exit: np.ndarray
    lever_arm_m: float


def compute_geometry(p: BoatParams) -> BoatGeometry:
    """Berechnet analytische Fläche und hochgenaue Schwerpunkt-/Trägheitsintegrale."""
    nose_len = p.length_l - p.body_length_lb
    a_pent = p.width_b * p.body_length_lb + 0.5 * p.width_b * nose_len

    alpha = float(np.arcsin(np.clip(p.nozzle_width_wn / (2.0 * p.chamber_rc), 0.0, 1.0)))
    rc = p.chamber_rc
    if not p.side_nozzle:
        slot_reach = p.chamber_xc
        ln_channel = p.chamber_xc - rc * float(np.cos(alpha))
        r_exit = np.array([0.0, 0.0])
        n_exit = np.array([-1.0, 0.0])
    else:
        slot_reach = 0.5 * p.width_b
        ln_channel = 0.5 * p.width_b - rc * float(np.cos(alpha))
        r_exit = np.array([p.chamber_xc, -0.5 * p.width_b])
        n_exit = np.array([0.0, -1.0])

    a_cut = (
        np.pi * rc**2
        + p.nozzle_width_wn * slot_reach
        - rc**2 * (alpha + np.sin(alpha) * np.cos(alpha))
    )
    a_net = float(a_pent - a_cut)
    sigma_kgm2 = p.grammage * 1e-3
    mass_kg = sigma_kgm2 * a_net
    draft_m = mass_kg / (RHO_WATER * a_net)

    # 2D-Quadratur auf feinem Gitter (dx = dy = 0,1 mm) für Schwerpunkt & Trägheitsmoment I_zz
    nx, ny = 500, 300
    dx = p.length_l / nx
    dy = p.width_b / ny
    xs = (np.arange(nx) + 0.5) * dx
    ys = -0.5 * p.width_b + (np.arange(ny) + 0.5) * dy
    XX, YY = np.meshgrid(xs, ys, indexing="xy")

    half_w_hull = np.where(
        XX <= p.body_length_lb,
        0.5 * p.width_b,
        0.5 * p.width_b * np.maximum(0.0, (p.length_l - XX) / nose_len),
    )
    in_pent = np.abs(YY) <= half_w_hull
    in_chamber = (XX - p.chamber_xc) ** 2 + YY**2 <= rc**2
    if not p.side_nozzle:
        in_slot = (XX <= p.chamber_xc) & (np.abs(YY) <= 0.5 * p.nozzle_width_wn)
    else:
        in_slot = (YY <= 0.0) & (np.abs(XX - p.chamber_xc) <= 0.5 * p.nozzle_width_wn)

    solid = in_pent & (~(in_chamber | in_slot))
    da = dx * dy
    area_num = float(np.sum(solid) * da)
    x_cm = float(np.sum(XX[solid]) * da / area_num)
    y_cm = float(np.sum(YY[solid]) * da / area_num)
    izz_kgm2 = float(
        sigma_kgm2 * np.sum((XX[solid] - x_cm) ** 2 + (YY[solid] - y_cm) ** 2) * da
    )

    # Vorzeichenbehafteter Hebelarm d_perp = [(r_exit - r_CM) x (-n_exit)]_z
    thrust_dir = -n_exit
    rel = r_exit - np.array([x_cm, y_cm])
    lever_signed = float(rel[0] * thrust_dir[1] - rel[1] * thrust_dir[0])

    return BoatGeometry(
        pentagon_area_m2=a_pent,
        cutout_area_m2=float(a_cut),
        net_area_m2=a_net,
        cavity_length_ln=ln_channel,
        mass_kg=mass_kg,
        draft_m=draft_m,
        x_cm=x_cm,
        y_cm=y_cm,
        izz_kgm2=izz_kgm2,
        r_exit=r_exit,
        n_exit=n_exit,
        lever_arm_m=abs(lever_signed),
    )


def frumkin_langmuir_gamma(theta_norm: np.ndarray | float) -> np.ndarray | float:
    """
    Exakte Langmuir-Szyszkowski-/Frumkin-Zustandsgleichung in normierter Oberflächenbelegung
    Theta_tilde = Gamma / Gamma_CMC in [0, 1]:
      Theta = Gamma / Gamma_inf = a / (1 + a)  ==>  1 + a = 1 / (1 - Theta_CMC * Theta_tilde)
      gamma(Theta_tilde) = gamma_0 + R_g * T * Gamma_inf * ln(1 - Theta_CMC * min(1, Theta_tilde))
    """
    th = np.clip(np.asarray(theta_norm, dtype=float), 0.0, 1.0)
    gamma_val = GAMMA_CLEAN + RG_T_GAMMA_INF * np.log(1.0 - THETA_CMC * th)
    res = np.maximum(GAMMA_CMC, gamma_val)
    return float(res) if np.ndim(theta_norm) == 0 else res


@dataclass
class SimResult:
    params: BoatParams
    geom: BoatGeometry
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    psi_deg: np.ndarray
    u: np.ndarray
    v: np.ndarray
    speed: np.ndarray
    omega_deg_s: np.ndarray
    distance_s: np.ndarray
    theta_out: np.ndarray
    gamma_out: np.ndarray
    delta_gamma: np.ndarray
    thrust_mn: np.ndarray
    u_marangoni: np.ndarray
    peak_speed_cms: float
    total_dist_cm: float
    t_active_s: float


def simulate_seifenboot(p: BoatParams, t_max: float = 12.0, n_pts: int = 600) -> SimResult:
    """Integriert gekoppelte Tensid-Bilanz und planare 3-DOF-Hydrodynamik."""
    g = compute_geometry(p)
    a_bowl = 0.25 * np.pi * p.bowl_diameter_m**2
    n_sat_bowl = (GAMMA_INF_MOL * THETA_CMC) * a_bowl
    n_sat_cav = (GAMMA_INF_MOL * THETA_CMC) * g.cutout_area_m2

    # Hydrodynamische Trägheits- und Widerstandskoeffizienten
    m_x = g.mass_kg * (1.0 + 0.30)
    m_y = g.mass_kg * (1.0 + 0.85)
    i_z = g.izz_kgm2 * (1.0 + 0.65)

    alpha_bow = np.arctan((0.5 * p.width_b) / (p.length_l - p.body_length_lb))
    cd_x = float(np.sin(alpha_bow) ** 2)  # ~ 0.410
    cd_y = 1.25
    ell_cap = float(np.sqrt(GAMMA_CLEAN / (RHO_WATER * G_ACC)))  # ~ 2.73 mm
    d_eff_y = g.draft_m + 0.5 * ell_cap

    # Einseitige Lamb-Stokes-Scheibenreibung (Re << 1) glatt verknüpft mit Blasius (Re >> 1)
    c_st_x = float((16.0 / 3.0) * ETA_WATER * np.sqrt(g.net_area_m2 / np.pi))
    c_st_y = 1.25 * c_st_x
    c_bl_x = float(0.664 * RHO_WATER * g.net_area_m2 * np.sqrt(NU_WATER / p.length_l))
    c_bl_y = float(0.664 * RHO_WATER * g.net_area_m2 * np.sqrt(NU_WATER / p.width_b))
    c_fm_x = float(0.5 * RHO_WATER * cd_x * p.width_b * g.draft_m)
    c_fm_y = float(0.5 * RHO_WATER * cd_y * p.length_l * d_eff_y)

    # Analytische Streifenintegrale des Gier-Rotationswiderstands über [-L/2, L/2]
    L = p.length_l
    c_rot_st = c_st_y * (L**2) / 12.0
    c_rot_bl = c_bl_y * (L**2.5) / (7.0 * np.sqrt(8.0))
    c_rot_fm = (0.5 * RHO_WATER * cd_y * d_eff_y) * (L**4) / 32.0

    thrust_dir = -g.n_exit
    rel_exit = g.r_exit - np.array([g.x_cm, g.y_cm])

    n_in_0 = p.initial_soap_mol
    n_out_0 = n_sat_bowl if p.pre_contaminated else 0.0

    def rhs(_t: float, state: np.ndarray) -> np.ndarray:
        _x, _y, psi, u, v, omega, n_in, n_out = state

        theta_in = max(0.0, n_in / n_sat_cav)
        theta_out = max(0.0, n_out / n_sat_bowl)
        gam_in = frumkin_langmuir_gamma(theta_in) if n_in > 1e-14 else GAMMA_CLEAN
        gam_out = frumkin_langmuir_gamma(theta_out)
        d_gam = max(0.0, gam_out - gam_in)

        # Kapillare Marangoni-Kraft und Drehmoment am Düsenaustritt
        f_mag = p.nozzle_width_wn * d_gam
        fx = f_mag * thrust_dir[0]
        fy = f_mag * thrust_dir[1]
        tau_z = rel_exit[0] * fy - rel_exit[1] * fx

        # Marangoni-Grenzschichtgeschwindigkeit & molarer Tensid-Austrag
        if d_gam > 1e-9 and n_in > 0.0:
            u_s = (d_gam**2 / (RHO_WATER * ETA_WATER * g.cavity_length_ln)) ** (1.0 / 3.0)
            gamma_eff = (GAMMA_INF_MOL * THETA_CMC) * min(1.0, n_in / n_sat_cav) * p.plume_entrainment
            dn_flux = p.nozzle_width_wn * u_s * gamma_eff
        else:
            dn_flux = 0.0

        # Churchill-Usagi-Übergang zwischen Stokes- und Blasius-Scherreibung + Formwiderstand
        visc_x = np.hypot(c_st_x * u, c_bl_x * np.sqrt(abs(u)) * u)
        visc_y = np.hypot(c_st_y * v, c_bl_y * np.sqrt(abs(v)) * v)
        visc_psi = np.hypot(c_rot_st * omega, c_rot_bl * np.sqrt(abs(omega)) * omega)

        drag_x = np.copysign(visc_x, u) + c_fm_x * abs(u) * u
        drag_y = np.copysign(visc_y, v) + c_fm_y * abs(v) * v
        drag_psi = np.copysign(visc_psi, omega) + c_rot_fm * abs(omega) * omega

        du = (fx - drag_x + m_y * v * omega) / m_x
        dv = (fy - drag_y - m_x * u * omega) / m_y
        domega = (tau_z - drag_psi) / i_z

        dx_lab = u * np.cos(psi) - v * np.sin(psi)
        dy_lab = u * np.sin(psi) + v * np.cos(psi)

        return np.array([dx_lab, dy_lab, omega, du, dv, domega, -dn_flux, dn_flux])

    y0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, n_in_0, n_out_0])
    t_eval = np.linspace(0.0, t_max, n_pts)
    sol = solve_ivp(rhs, (0.0, t_max), y0, t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)

    x, y, psi, u, v, omega, n_in, n_out = sol.y
    speed = np.hypot(u, v)
    dt = np.diff(sol.t, prepend=sol.t[0])
    dist_s = np.cumsum(speed * dt)

    theta_in_arr = np.maximum(0.0, n_in / n_sat_cav)
    theta_out_arr = np.maximum(0.0, n_out / n_sat_bowl)
    gam_in_arr = np.where(n_in > 1e-14, frumkin_langmuir_gamma(theta_in_arr), GAMMA_CLEAN)
    gam_out_arr = frumkin_langmuir_gamma(theta_out_arr)
    d_gam_arr = np.maximum(0.0, gam_out_arr - gam_in_arr)
    thrust_mn = p.nozzle_width_wn * d_gam_arr * 1e3
    u_marangoni = np.where(
        d_gam_arr > 1e-9,
        (d_gam_arr**2 / (RHO_WATER * ETA_WATER * g.cavity_length_ln)) ** (1.0 / 3.0),
        0.0,
    )

    active_idx = np.where(d_gam_arr > 0.05 * (GAMMA_CLEAN - GAMMA_CMC))[0]
    t_active = float(sol.t[active_idx[-1]]) if len(active_idx) > 0 else 0.0

    return SimResult(
        params=p,
        geom=g,
        t=sol.t,
        x=x,
        y=y,
        psi_deg=np.degrees(psi),
        u=u,
        v=v,
        speed=speed,
        omega_deg_s=np.degrees(omega),
        distance_s=dist_s,
        theta_out=theta_out_arr,
        gamma_out=gam_out_arr,
        delta_gamma=d_gam_arr,
        thrust_mn=thrust_mn,
        u_marangoni=u_marangoni,
        peak_speed_cms=float(np.max(speed) * 100.0),
        total_dist_cm=float(dist_s[-1] * 100.0),
        t_active_s=t_active,
    )


def save_publication_svg(svg_path: Path) -> None:
    """Erzeugt die zweigeteilte Publikations-SVG für den Physik-Anhang (Anhang A)."""
    t_end = 12.0
    r_std = simulate_seifenboot(make_boat_preset("standard"), t_max=t_end)
    r_wide = simulate_seifenboot(make_boat_preset("wide"), t_max=t_end)
    r_nar = simulate_seifenboot(make_boat_preset("narrow"), t_max=t_end)
    r_dead = simulate_seifenboot(make_boat_preset("standard", pre_contaminated=True), t_max=t_end)
    r_spin = simulate_seifenboot(make_boat_preset("spinner"), t_max=t_end)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.1,
            "axes.titlesize": 8.9,
            "axes.labelsize": 8.1,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.02), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    def fmt1(val: float) -> str:
        return f"{val:.1f}".replace(".", ",")

    def fmt1m(val: float) -> str:
        return f"{val:.1f}".replace(".", "{,}")

    # --- PLOT A: Geschwindigkeit U(t) der Düsen-Varianten + Schüssel-Oberflächenspannung ---
    ax1.set_facecolor("#f8fafc")
    ax1.plot(
        r_wide.t,
        r_wide.speed * 100.0,
        color="#0284c7",
        lw=2.2,
        label=rf"Boot 2: Breit $w_n = 8\,$mm ($U_{{\max}} = {fmt1m(r_wide.peak_speed_cms)}$ cm/s)",
    )
    ax1.plot(
        r_std.t,
        r_std.speed * 100.0,
        color="#059669",
        lw=2.2,
        label=rf"Boot 1: Standard $w_n = 4\,$mm ($U_{{\max}} = {fmt1m(r_std.peak_speed_cms)}$ cm/s)",
    )
    ax1.plot(
        r_nar.t,
        r_nar.speed * 100.0,
        color="#d97706",
        lw=2.0,
        ls="-.",
        label=rf"Boot 3: Schmal $w_n = 2\,$mm ($U_{{\max}} = {fmt1m(r_nar.peak_speed_cms)}$ cm/s)",
    )
    ax1.plot(
        r_dead.t,
        r_dead.speed * 100.0,
        color="#64748b",
        lw=1.7,
        ls="--",
        label="2. Start ohne Wasserwechsel (Δγ = 0)",
    )

    ax1_r = ax1.twinx()
    ax1_r.plot(
        r_std.t,
        r_std.delta_gamma * 1e3,
        color="#dc2626",
        lw=1.45,
        ls=":",
        alpha=0.82,
    )
    ax1_r.set_ylabel("Antrieb Δγ(t) (Boot 1) [mN/m]", color="#b91c1c", fontsize=7.5)
    ax1_r.tick_params(axis="y", labelcolor="#b91c1c", labelsize=7.0)
    ax1_r.set_ylim(0.0, 48.0)

    ax1.set_title("A. Sprint vs. Ausdauer (Schüssel Ø 30 cm)", fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Zeit nach Spülmittel-Kontakt t [s]")
    ax1.set_ylabel("Bootsgeschwindigkeit U(t) [cm/s]")
    ax1.set_xlim(0.0, t_end)
    ax1.set_ylim(-0.5, 22.5)
    ax1.grid(True, color="#e2e8f0", lw=0.8)
    ax1.legend(loc="upper right", fontsize=6.2, framealpha=0.94, edgecolor="#cbd5e1")

    # --- PLOT B: links zurückgelegte Wegstrecke s(t), rechts Inset-Bahnkurve Boot 4 ---
    ax2.set_facecolor("#f8fafc")
    ax2.plot(
        r_nar.t,
        r_nar.distance_s * 100.0,
        color="#d97706",
        lw=2.1,
        ls="-.",
        label=f"Boot 3 (2 mm): s = {fmt1(r_nar.total_dist_cm)} cm",
    )
    ax2.plot(
        r_std.t,
        r_std.distance_s * 100.0,
        color="#059669",
        lw=2.2,
        label=f"Boot 1 (4 mm): s = {fmt1(r_std.total_dist_cm)} cm",
    )
    ax2.plot(
        r_wide.t,
        r_wide.distance_s * 100.0,
        color="#0284c7",
        lw=2.1,
        label=f"Boot 2 (8 mm): s = {fmt1(r_wide.total_dist_cm)} cm",
    )

    ax2.set_title("B. Gesamtweg s(t) & Pirouetten-Bahn (Boot 4)", fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("Gleitstrecke s(t) [cm]")
    ax2.set_xlim(0.0, t_end)
    ax2.set_ylim(0.0, 96.0)
    ax2.grid(True, color="#e2e8f0", lw=0.8)
    ax2.legend(loc="upper left", fontsize=6.3, framealpha=0.94, edgecolor="#cbd5e1")

    # Inset rechts unten in Plot B: 2D-Draufsicht der Uhrzeigersinn-Kreisbahn von Boot 4
    ax_in = ax2.inset_axes([0.60, 0.12, 0.37, 0.39])
    ax_in.set_facecolor("#ecfeff")
    x_cm_tr = r_spin.x * 100.0
    y_cm_tr = r_spin.y * 100.0
    ax_in.plot(x_cm_tr, y_cm_tr, color="#ea580c", lw=1.6)
    ax_in.plot(x_cm_tr[0], y_cm_tr[0], "o", color="#059669", ms=3.8)
    arr_idx = 22
    ax_in.annotate(
        "",
        xy=(x_cm_tr[arr_idx + 4], y_cm_tr[arr_idx + 4]),
        xytext=(x_cm_tr[arr_idx], y_cm_tr[arr_idx]),
        arrowprops={"arrowstyle": "->", "color": "#c2410c", "lw": 1.3},
    )
    n_turns = abs(r_spin.psi_deg[-1]) / 360.0
    cx_mid = 0.5 * (np.min(x_cm_tr) + np.max(x_cm_tr))
    cy_mid = 0.5 * (np.min(y_cm_tr) + np.max(y_cm_tr))
    span = max(np.ptp(x_cm_tr), np.ptp(y_cm_tr), 2.0) * 0.72
    ax_in.set_xlim(cx_mid - span, cx_mid + span)
    ax_in.set_ylim(cy_mid - span, cy_mid + span * 1.24)
    ax_in.text(
        0.5,
        0.95,
        f"Boot 4 (im Uhrz., {fmt1(n_turns)} Umdr.)",
        transform=ax_in.transAxes,
        ha="center",
        va="top",
        fontsize=6.2,
        fontweight="bold",
        color="#c2410c",
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.88},
    )
    ax_in.set_aspect("equal")
    ax_in.tick_params(labelsize=5.7, pad=1.2)
    ax_in.set_xlabel("X [cm]", fontsize=5.9, labelpad=1.0)
    ax_in.set_ylabel("Y [cm]", fontsize=5.9, labelpad=1.0)
    ax_in.grid(True, color="#bae6fd", lw=0.5)

    fig.tight_layout(pad=0.82)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    print(f"SVG gespeichert unter: {svg_path}")


def print_variant_table() -> None:
    """Gibt alle numerischen Kennwerte zur exakten Abstimmung mit Anhang A aus."""
    variants = [
        ("1. Boot 1 Standard (w=4 mm)", make_boat_preset("standard")),
        ("2. Boot 2 Breit    (w=8 mm)", make_boat_preset("wide")),
        ("3. Boot 3 Schmal   (w=2 mm)", make_boat_preset("narrow")),
        ("4. Boot 4 Spinner  (w=4 mm S)", make_boat_preset("spinner")),
        ("5. Totes Wasser (2. Start)", make_boat_preset("standard", pre_contaminated=True)),
        ("6. Überdosis Spülmittel", make_boat_preset("overdose")),
    ]
    for name, p in variants:
        r = simulate_seifenboot(p, t_max=12.0)
        g = r.geom
        f0_mn = r.thrust_mn[0]
        us0 = r.u_marangoni[0] * 100.0
        om_max = float(np.max(np.abs(r.omega_deg_s)))
        turns = abs(r.psi_deg[-1]) / 360.0
        rad_cm = 0.5 * max(np.ptp(r.x), np.ptp(r.y)) * 100.0
        print(
            f"{name:30s} | A={g.net_area_m2*1e4:5.2f}cm², m={g.mass_kg*1e3:5.3f}g, "
            f"x_CM={g.x_cm*1e3:5.2f}mm, Izz={g.izz_kgm2*1e9:5.2f}g*mm² | "
            f"F0={f0_mn:5.3f}mN, us0={us0:4.1f}cm/s | "
            f"U_max={r.peak_speed_cms:5.2f}cm/s, s_12={r.total_dist_cm:5.1f}cm, "
            f"t_act={r.t_active_s:4.2f}s | om_max={om_max:5.1f}°/s, turns={turns:4.2f}, R={rad_cm:4.2f}cm"
        )


def boat_polygon_body(p: BoatParams) -> np.ndarray:
    """Erzeugt den geschlossenen 2D-Umriss des Bootes in Körperkoordinaten [m]."""
    L, Lb, hw = p.length_l, p.body_length_lb, 0.5 * p.width_b
    return np.array(
        [
            [0.0, -hw],
            [Lb, -hw],
            [L, 0.0],
            [Lb, hw],
            [0.0, hw],
            [0.0, -hw],
        ]
    )


def run_interactive(p: BoatParams) -> None:
    """Interaktive Live-Draufsicht des Seifenbootes auf dem Wasser."""
    res = simulate_seifenboot(p, t_max=10.0, n_pts=400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.4))
    fig.suptitle(f"Experiment 17: Das Raketen-Seifenboot ({p.variant})", fontweight="bold")

    ax1.set_facecolor("#ecfeff")
    (trail_line,) = ax1.plot([], [], color="#0284c7", lw=1.6, ls="--")
    (boat_patch,) = ax1.fill([], [], color="#fef3c7", ec="#1e293b", lw=1.6)

    poly_local = boat_polygon_body(p) - np.array([[res.geom.x_cm, res.geom.y_cm]])
    margin = 0.06
    xmin, xmax = float(np.min(res.x)) - margin, float(np.max(res.x)) + margin
    ymin, ymax = float(np.min(res.y)) - margin, float(np.max(res.y)) + margin
    span = max(xmax - xmin, ymax - ymin, 0.16)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    ax1.set_xlim((cx - 0.5 * span) * 100.0, (cx + 0.5 * span) * 100.0)
    ax1.set_ylim((cy - 0.5 * span) * 100.0, (cy + 0.5 * span) * 100.0)
    ax1.set_aspect("equal")
    ax1.set_title("Draufsicht auf die Wasseroberfläche [cm]")
    ax1.set_xlabel("X [cm]")
    ax1.set_ylabel("Y [cm]")
    ax1.grid(True, alpha=0.35)

    ax2.plot(res.t, res.speed * 100.0, color="#059669", lw=2.0, label="Geschwindigkeit U(t) [cm/s]")
    ax2.plot(res.t, res.delta_gamma * 1e3, color="#dc2626", lw=1.5, ls="--", label="Δγ(t) [mN/m]")
    (cursor,) = ax2.plot([0, 0], [0, 45], color="#0f172a", lw=1.3)
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 46.0)
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("U [cm/s]  bzw.  Δγ [mN/m]")
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    frames = list(range(0, len(res.t), 3))

    def update(idx: int):
        psi = np.radians(res.psi_deg[idx])
        c, s = np.cos(psi), np.sin(psi)
        rot = np.array([[c, -s], [s, c]])
        pts = (poly_local @ rot.T) + np.array([res.x[idx], res.y[idx]])
        boat_patch.set_xy(pts * 100.0)
        trail_line.set_data(res.x[: idx + 1] * 100.0, res.y[: idx + 1] * 100.0)
        cursor.set_xdata([res.t[idx], res.t[idx]])
        return boat_patch, trail_line, cursor

    _anim = FuncAnimation(fig, update, frames=frames, interval=35, blit=False, repeat=True)
    fig.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Marangoni-Antriebssimulation des Raketen-Seifenboots")
    parser.add_argument(
        "--boat",
        choices=["standard", "wide", "narrow", "spinner", "overdose"],
        default="standard",
        help="Bootsvariante aus dem 1:1-Ausschneidebogen",
    )
    parser.add_argument("--bowl-diameter", type=float, default=0.30, help="Schüsseldurchmesser [m]")
    parser.add_argument("--pre-contaminated", action="store_true", help="Zweitstart ohne Wasserwechsel")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Buch-Grafik unter assets/svg/student/")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_publication_svg(repo_root / "assets" / "svg" / "student" / "seifenboot_sim.svg")
        print_variant_table()
        return

    params = make_boat_preset(
        args.boat,
        bowl_diameter_m=args.bowl_diameter,
        pre_contaminated=args.pre_contaminated,
    )
    res = simulate_seifenboot(params, t_max=12.0)
    print(
        f"Boot={params.variant} (w_n={params.nozzle_width_wn*1e3:.1f} mm) | "
        f"m={res.geom.mass_kg*1e3:.3f} g | F_M0={res.thrust_mn[0]:.3f} mN | "
        f"U_max={res.peak_speed_cms:.2f} cm/s | Weg s={res.total_dist_cm:.1f} cm | "
        f"Schubdauer={res.t_active_s:.2f} s"
    )
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return
    run_interactive(params)


if __name__ == "__main__":
    main()
