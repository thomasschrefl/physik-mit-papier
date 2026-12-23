#!/usr/bin/env python3
"""
ringfluegel_sim.py — Simulation zu Experiment Nr. 12: Der Ringflügel-Gleiter (Hoop Glider)

Modelliert die Längsdynamik und Aerodynamik eines Tandem-Ringflügel-Gleiters (Hoop Glider):
  - Ribner-Weissinger-Ringflügeltheorie: C_{L,alpha}(Lambda) = pi^2 / (1 + pi / Lambda)
    bezogen auf S_proj = D * c, geschlossener Ring-Oswald-Faktor e_ring = 2,0 (halbierter
    induzierter Widerstand gegenüber ebenem elliptischem Flügel gleicher Spannweite D).
  - Elliptische Querschnittsverformung (Halbachsen a horizontal, b vertikal bei festem Umfang U):
    exaktes n_z^2-Streifenintegral S_lift(a, b) = c * oint n_z^2 ds.
  - Vollständige nichtlineare 360°-Aerodynamik (inkl. Polhamus-Kantensogfaktor eta_s bei
    Re_c ~ 5000, Stall bei ~14° und 180°-Umschlag beim Rückwärts-Wurf), Tandem-Abwindkopplung,
    Munk-Rumpfmoment, Hochdecker-Widerstandspaar M_{0,drag} > 0 (z_2 = 2 * z_1 > z_CG) sowie
    effektive Halm-Asymmetrie-Einstellwinkeldifferenz Delta i_eff.
  - Zeitintegration der gekoppelten Starrkörper-Flugbahn (x, z, u_E, w_E, theta, q) via RK45.

Aufruf:
  pixi run sim-ringfluegel
  pixi run python simulations/ringfluegel_sim.py --trim-mass 0.13 --speed 4.5 --ellipse 1.0
  pixi run python simulations/ringfluegel_sim.py --backward
  pixi run python simulations/ringfluegel_sim.py --save-svg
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
from scipy.integrate import solve_ivp


G_ACCEL = 9.81
RHO_AIR = 1.20
NU_AIR = 1.52e-5


@dataclass
class HoopGliderParams:
    straw_len: float = 0.200       # Trinkhalm-Länge L [m] (20,0 cm)
    straw_diam: float = 0.006      # Trinkhalm-Durchmesser d_s [m] (6,0 mm)
    straw_mass_g: float = 0.52     # Trinkhalm-Masse m_s [g] (gerader Standardhalm 20 cm)
    grammage: float = 130.0        # Tonpapier-Flächenmasse rho_A [g/m^2]
    perim_front: float = 0.140     # Umfang Frontring U_1 [m] (14,0 cm -> D_1 = 4,46 cm)
    perim_rear: float = 0.280      # Umfang Heckring U_2 [m] (28,0 cm -> D_2 = 8,91 cm)
    chord_front: float = 0.025     # Tiefe Frontring c_1 [m] (2,5 cm)
    chord_rear: float = 0.025      # Tiefe Heckring c_2 [m] (2,5 cm)
    overlap_tab: float = 0.010     # Klebelasche pro Streifen [m] (1,0 cm)
    tape_front_g: float = 0.04     # Klebebandmasse am Frontring [g]
    tape_rear_g: float = 0.07      # Klebebandmasse am Heckring [g]
    trim_mass_g: float = 0.13      # Nasen-Trimmband T1 (7,2 x 1,4 cm @ 130 g/m^2 = 0,13 g) an x = 1,0 cm
    ellipse_ab: float = 1.0        # Achsenverhältnis a/b beider Ringe (1.0 = Kreis, >1 breit-oval, <1 hoch-oval)
    decalage_deg: float = 1.8      # Effektive Einstellwinkeldifferenz Delta i_eff [Grad] (Halm-Störkörper d_s/D_i)
    suction_eta: float = 0.72      # Polhamus-Vorderkantensog-Faktor eta_s [-] bei Re_c ~ 5500
    backward: bool = False         # True: Rückwärts-Wurf (großer Ring nach vorn!)
    launch_height: float = 1.50    # Abwurfhöhe h_0 [m]
    launch_speed: float = 4.50     # Abwurfgeschwindigkeit V_0 [m/s]
    launch_angle_deg: float = 0.0  # Bahnwinkel gamma_0 beim Abwurf [Grad]
    launch_pitch_deg: float = 2.0  # Anfangs-Nickwinkel theta_0 beim Abwurf [Grad]
    t_max: float = 4.5             # Maximale Simulationsdauer [s]


@dataclass
class AeroGeometry:
    mass_kg: float
    m1_g: float
    m2_g: float
    x_cg: float          # Schwerpunkt von der aktuellen Nase [m]
    z_cg: float          # Schwerpunkt über Halm-Oberkante [m]
    iy_kgm2: float       # Nick-Trägheitsmoment um CG [kg*m^2]
    x_np: float          # Aerodynamischer Neutralpunkt von der aktuellen Nase [m]
    static_margin_cm: float
    a1_semi: float       # Horizontale Halbachse vorn [m]
    b1_semi: float       # Vertikale Halbachse vorn [m]
    a2_semi: float       # Horizontale Halbachse hinten [m]
    b2_semi: float       # Vertikale Halbachse hinten [m]
    s1_proj: float       # Projizierte Fläche 2*a1*c1 [m^2]
    s2_proj: float       # Projizierte Fläche 2*a2*c2 [m^2]
    s1_lift: float       # Effektive Streifen-Auftriebsfläche c1 * oint n_z^2 ds [m^2]
    s2_lift: float       # Effektive Streifen-Auftriebsfläche c2 * oint n_z^2 ds [m^2]
    cla1: float          # Auftriebsanstieg C_{L,alpha,1} bezogen auf S_1 [1/rad]
    cla2: float          # Isolierter Auftriebsanstieg C_{L,alpha,2} bezogen auf S_2 [1/rad]
    deps_dalpha: float   # Effektiver Tandem-Abwindfaktor d(epsilon)/d(alpha) [-]
    x_a1: float          # Viertelpunkt Ring vorn von aktueller Nase [m]
    x_a2: float          # Viertelpunkt Ring hinten von aktueller Nase [m]
    z_a1: float          # Ringmittelpunkt vorn über Halm-Oberkante [m]
    z_a2: float          # Ringmittelpunkt hinten über Halm-Oberkante [m]


@dataclass
class FlightResult:
    params: HoopGliderParams
    geom: AeroGeometry
    t: np.ndarray
    x: np.ndarray
    z: np.ndarray
    speed: np.ndarray
    alpha_deg: np.ndarray
    theta_deg: np.ndarray
    gamma_deg: np.ndarray
    alpha_trim_deg: float
    v_trim: float
    ld_trim: float
    cm0: float


def ellipse_axes_from_perimeter(perim: float, ratio_ab: float) -> tuple[float, float]:
    """
    Bestimmt die Halbachsen (a horizontal, b vertikal) mit a / b = ratio_ab
    bei festem Ringumfang U mittels numerisch exakter Bogenlängen-Integration.
    """
    th = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    dth = th[1] - th[0]
    ds_unit = np.sqrt((ratio_ab * np.cos(th)) ** 2 + np.sin(th) ** 2)
    perim_unit = float(np.sum(ds_unit) * dth)
    b = perim / perim_unit
    a = ratio_ab * b
    return a, b


def elliptic_ring_lift_slope(a_semi: float, b_semi: float, chord: float) -> tuple[float, float, float]:
    """
    Berechnet für einen elliptischen Ringflügel (horizontale Spannweite B = 2*a, Höhe H = 2*b, Tiefe c):
      1. S_proj = B * c [m^2]
      2. S_lift = c * oint n_z^2 ds [m^2] (für Kreis: pi/2 * D * c)
      3. C_{L,alpha} bezogen auf S_proj:
         (C_{L,alpha} * S_proj) = 2*pi * S_lift / (1 + 2 * S_lift / B^2)
         -> Für den Kreis (a = b = D/2, Lambda = D/c) exakt Ribner-Weissinger:
            C_{L,alpha}(Lambda) = pi^2 / (1 + pi / Lambda).
    """
    th = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    dth = th[1] - th[0]
    ds = np.sqrt((a_semi * np.cos(th)) ** 2 + (b_semi * np.sin(th)) ** 2)
    nz_sq_ds = ((a_semi * np.cos(th)) ** 2) / np.maximum(ds, 1e-12)
    s_lift = float(chord * np.sum(nz_sq_ds) * dth)

    span_b = 2.0 * a_semi
    s_proj = span_b * chord
    cla_s = (2.0 * np.pi * s_lift) / (1.0 + 2.0 * s_lift / max(span_b**2, 1e-12))
    cla = cla_s / max(s_proj, 1e-12)
    return s_proj, s_lift, cla


def build_geometry(p: HoopGliderParams) -> AeroGeometry:
    """Berechnet Massenverteilung, Schwerpunkt, Trägheitsmoment und Neutralpunkt."""
    rho_a = p.grammage * 1e-3

    n_tabs_front = 1
    n_tabs_rear = 2 if p.perim_rear > 0.20 else 1
    m_front_kg = rho_a * (p.perim_front + n_tabs_front * p.overlap_tab) * p.chord_front + p.tape_front_g * 1e-3
    m_rear_kg = rho_a * (p.perim_rear + n_tabs_rear * p.overlap_tab) * p.chord_rear + p.tape_rear_g * 1e-3
    m_straw_kg = p.straw_mass_g * 1e-3
    m_trim_kg = p.trim_mass_g * 1e-3

    a_f, b_f = ellipse_axes_from_perimeter(p.perim_front, p.ellipse_ab)
    a_r, b_r = ellipse_axes_from_perimeter(p.perim_rear, p.ellipse_ab)

    if not p.backward:
        m1, m2 = m_front_kg, m_rear_kg
        c1, c2 = p.chord_front, p.chord_rear
        a1, b1, a2, b2 = a_f, b_f, a_r, b_r
        x_trim = 0.010
    else:
        m1, m2 = m_rear_kg, m_front_kg
        c1, c2 = p.chord_rear, p.chord_front
        a1, b1, a2, b2 = a_r, b_r, a_f, b_f
        x_trim = p.straw_len - 0.010

    L = p.straw_len
    x1_cm, x2_cm = 0.5 * c1, L - 0.5 * c2
    xs_cm = 0.5 * L

    z1_cm = 0.91 * b1
    z2_cm = 0.91 * b2
    zs_cm = -0.5 * p.straw_diam
    z_trim = -0.5 * p.straw_diam

    m_tot = m1 + m2 + m_straw_kg + m_trim_kg
    x_cg = (m1 * x1_cm + m2 * x2_cm + m_straw_kg * xs_cm + m_trim_kg * x_trim) / m_tot
    z_cg = (m1 * z1_cm + m2 * z2_cm + m_straw_kg * zs_cm + m_trim_kg * z_trim) / m_tot

    iy_straw = (1.0 / 12.0) * m_straw_kg * L**2 + m_straw_kg * ((xs_cm - x_cg) ** 2 + (zs_cm - z_cg) ** 2)
    iy_1 = m1 * (0.5 * b1**2 + (1.0 / 12.0) * c1**2) + m1 * ((x1_cm - x_cg) ** 2 + (z1_cm - z_cg) ** 2)
    iy_2 = m2 * (0.5 * b2**2 + (1.0 / 12.0) * c2**2) + m2 * ((x2_cm - x_cg) ** 2 + (z2_cm - z_cg) ** 2)
    iy_trim = m_trim_kg * ((x_trim - x_cg) ** 2 + (z_trim - z_cg) ** 2)
    iy_tot = iy_straw + iy_1 + iy_2 + iy_trim

    s1_proj, s1_lift, cla1 = elliptic_ring_lift_slope(a1, b1, c1)
    s2_proj, s2_lift, cla2 = elliptic_ring_lift_slope(a2, b2, c2)

    lam1_eff = (2.0 * a1) / max(c1, 1e-6)
    deps_core = (2.0 * cla1) / (np.pi * 2.0 * lam1_eff)
    overlap_frac = min(1.0, (a1 * b1) / max(a2 * b2, 1e-9))
    wake_weight = 0.35 + 0.55 * overlap_frac
    deps_dalpha = float(np.clip(wake_weight * deps_core, 0.08, 0.62))

    eta_tail = 0.93
    a1_dim = cla1 * s1_proj
    a2_dim_eff = eta_tail * cla2 * s2_proj * (1.0 - deps_dalpha)

    x_a1 = 0.25 * c1
    x_a2 = L - 0.75 * c2
    z_a1 = b1
    z_a2 = b2

    munk_vol = 2.0 * (0.25 * np.pi * p.straw_diam**2 * L)
    x_np = (a1_dim * x_a1 + a2_dim_eff * x_a2 - munk_vol) / (a1_dim + a2_dim_eff)
    sm_cm = (x_np - x_cg) * 100.0

    return AeroGeometry(
        mass_kg=m_tot,
        m1_g=m1 * 1e3,
        m2_g=m2 * 1e3,
        x_cg=x_cg,
        z_cg=z_cg,
        iy_kgm2=iy_tot,
        x_np=x_np,
        static_margin_cm=sm_cm,
        a1_semi=a1,
        b1_semi=b1,
        a2_semi=a2,
        b2_semi=b2,
        s1_proj=s1_proj,
        s2_proj=s2_proj,
        s1_lift=s1_lift,
        s2_lift=s2_lift,
        cla1=cla1,
        cla2=cla2,
        deps_dalpha=deps_dalpha,
        x_a1=x_a1,
        x_a2=x_a2,
        z_a1=z_a1,
        z_a2=z_a2,
    )


def ring_cl_cd_360(
    alpha_rad: float,
    speed: float,
    cla: float,
    s_proj: float,
    perim: float,
    chord: float,
    span_b: float,
    suction_eta: float,
) -> tuple[float, float]:
    """
    Periodische, glatte 360°-Aerodynamik eines dünnwandigen Ringflügels für alle Anstellwinkel
    alpha in [-pi, pi] (Blasius-Reibung innen + außen, geschlossener Ring-Oswald-Faktor e_ring = 2,
    partieller Vorderkantensog eta_s, Stall bei ~14° und Queranströmung bei +-90°).
    """
    re_c = max(350.0, speed * chord / NU_AIR)
    cf = 1.328 / np.sqrt(re_c)
    s_wet = 2.0 * perim * chord
    cd0 = cf * (s_wet / max(s_proj, 1e-9)) + 0.008

    sin_a = np.sin(alpha_rad)
    sin_2a = np.sin(2.0 * alpha_rad)
    alpha_s = np.radians(16.0)
    sigma = np.exp(-((sin_a / np.sin(alpha_s)) ** 2))

    cn_post = 0.95
    cl = (0.5 * cla * sigma + cn_post * (1.0 - sigma)) * sin_2a

    lam_eff = span_b / max(chord, 1e-6)
    cd_ind = (cl**2) / (2.0 * np.pi * max(lam_eff, 0.30))
    cd_sharp_edge = (1.0 - suction_eta) * abs(cl * sin_a)
    cd_att = cd0 + cd_ind + cd_sharp_edge
    cd90 = 1.35
    cd = cd_att * sigma + cd90 * (1.0 - sigma) * (sin_a**2)
    return float(cl), float(cd)


def aero_forces_body(
    u_b: float,
    w_b: float,
    q_rate: float,
    p: HoopGliderParams,
    g: AeroGeometry,
) -> tuple[float, float, float, float, float]:
    """
    Berechnet Luftkräfte (Fx_b entlang +X_vorne, Fz_b entlang +Z_oben) und Nickmoment My
    (positiv = Nase hoch) im körperfesten System um den Gesamtschwerpunkt (x_CG, z_CG).
    """
    perim1 = p.perim_front if not p.backward else p.perim_rear
    perim2 = p.perim_rear if not p.backward else p.perim_front
    c1 = p.chord_front if not p.backward else p.chord_rear
    c2 = p.chord_rear if not p.backward else p.chord_front

    sign_dir = 1.0 if not p.backward else -1.0
    di1 = np.radians(0.5 * p.decalage_deg) * sign_dir
    di2 = np.radians(-0.5 * p.decalage_deg) * sign_dir

    X1, Z1 = g.x_cg - g.x_a1, g.z_a1 - g.z_cg
    X2, Z2 = g.x_cg - g.x_a2, g.z_a2 - g.z_cg
    Xs, Zs = g.x_cg - 0.5 * p.straw_len, -0.5 * p.straw_diam - g.z_cg

    u1, w1 = u_b - q_rate * Z1, w_b + q_rate * X1
    u2, w2 = u_b - q_rate * Z2, w_b + q_rate * X2
    us, ws = u_b - q_rate * Zs, w_b + q_rate * Xs

    v1 = float(np.hypot(u1, w1))
    v2 = float(np.hypot(u2, w2))
    vs = float(np.hypot(us, ws))

    alpha1_raw = (float(np.arctan2(-w1, u1)) + di1) if v1 > 1e-5 else 0.0
    alpha2_raw = (float(np.arctan2(-w2, u2)) + di2) if v2 > 1e-5 else 0.0

    if u_b >= 0.0:
        downwash_2 = g.deps_dalpha * 0.5 * np.sin(2.0 * alpha1_raw)
        alpha1_eff = alpha1_raw
        alpha2_eff = alpha2_raw - downwash_2
        q_dyn1 = 0.5 * RHO_AIR * v1**2
        q_dyn2 = 0.93 * 0.5 * RHO_AIR * v2**2
    else:
        lam2_eff = (2.0 * g.a2_semi) / max(c2, 1e-6)
        deps_rev = float(np.clip(0.55 * (2.0 * g.cla2) / (np.pi * 2.0 * lam2_eff), 0.10, 0.55))
        downwash_1 = deps_rev * 0.5 * np.sin(2.0 * alpha2_raw)
        alpha2_eff = alpha2_raw
        alpha1_eff = alpha1_raw - downwash_1
        q_dyn2 = 0.5 * RHO_AIR * v2**2
        q_dyn1 = 0.93 * 0.5 * RHO_AIR * v1**2

    cl1, cd1 = ring_cl_cd_360(alpha1_eff, v1, g.cla1, g.s1_proj, perim1, c1, 2.0 * g.a1_semi, p.suction_eta)
    cl2, cd2 = ring_cl_cd_360(alpha2_eff, v2, g.cla2, g.s2_proj, perim2, c2, 2.0 * g.a2_semi, p.suction_eta)

    def elem_force(u_loc: float, w_loc: float, v_loc: float, lift: float, drag: float) -> tuple[float, float]:
        if v_loc < 1e-6:
            return 0.0, 0.0
        fx = (-drag * u_loc - lift * w_loc) / v_loc
        fz = (-drag * w_loc + lift * u_loc) / v_loc
        return fx, fz

    f1x, f1z = elem_force(u1, w1, v1, q_dyn1 * g.s1_proj * cl1, q_dyn1 * g.s1_proj * cd1)
    f2x, f2z = elem_force(u2, w2, v2, q_dyn2 * g.s2_proj * cl2, q_dyn2 * g.s2_proj * cd2)

    alpha_s = float(np.arctan2(-ws, us)) if vs > 1e-5 else 0.0
    q_dyns = 0.5 * RHO_AIR * vs**2
    s_straw_wet = np.pi * p.straw_diam * p.straw_len
    s_straw_plan = p.straw_diam * p.straw_len
    re_s = max(300.0, vs * p.straw_len / NU_AIR)
    cf_s = 1.328 / np.sqrt(re_s)
    drag_s = q_dyns * (cf_s * s_straw_wet * np.cos(alpha_s) ** 2 + 1.10 * s_straw_plan * abs(np.sin(alpha_s)) ** 3)
    lift_s = q_dyns * (1.10 * s_straw_plan * np.sin(alpha_s) * abs(np.sin(alpha_s)) * np.cos(alpha_s))
    fsx, fsz = elem_force(us, ws, vs, lift_s, drag_s)

    munk_vol = 2.0 * (0.25 * np.pi * p.straw_diam**2 * p.straw_len)
    m_munk = q_dyns * munk_vol * 0.5 * np.sin(2.0 * alpha_s)

    my = (X1 * f1z - Z1 * f1x) + (X2 * f2z - Z2 * f2x) + (Xs * fsz - Zs * fsx) + m_munk
    fx_tot = f1x + f2x + fsx
    fz_tot = f1z + f2z + fsz
    return fx_tot, fz_tot, my, cl1, cl2


def find_trim_state(p: HoopGliderParams, g: AeroGeometry) -> tuple[float, float, float, float]:
    """
    Sucht den stationären Gleitzustand (My(alpha_trim) = 0 mit d(My)/d(alpha) < 0).
    Liefert (alpha_trim_deg, v_trim [m/s], glide_ratio L/D, C_m0).
    """
    v_ref = 3.8
    s_ref = g.s1_proj + g.s2_proj
    _, _, my0, _, _ = aero_forces_body(v_ref, 0.0, 0.0, p, g)
    cm0 = float(my0 / (0.5 * RHO_AIR * v_ref**2 * s_ref * p.straw_len))

    if g.static_margin_cm <= -0.05:
        return float("nan"), float("nan"), float("nan"), cm0

    alphas = np.linspace(np.radians(0.2), np.radians(24.0), 600)
    mys = np.empty_like(alphas)
    v_trim = v_ref
    alpha_trim = float("nan")
    ld_trim = float("nan")

    for _ in range(6):
        for i, a in enumerate(alphas):
            ub = v_trim * np.cos(a)
            wb = -v_trim * np.sin(a)
            _, _, mys[i], _, _ = aero_forces_body(ub, wb, 0.0, p, g)
        alpha_trim = float("nan")
        for i in range(len(alphas) - 1):
            if mys[i] >= 0.0 and mys[i + 1] < 0.0:
                frac = mys[i] / (mys[i] - mys[i + 1])
                alpha_trim = float(alphas[i] + frac * (alphas[i + 1] - alphas[i]))
                break
        if np.isnan(alpha_trim):
            return float("nan"), float("nan"), float("nan"), cm0

        ub = v_trim * np.cos(alpha_trim)
        wb = -v_trim * np.sin(alpha_trim)
        fx_b, fz_b, _, _, _ = aero_forces_body(ub, wb, 0.0, p, g)
        lift = fz_b * np.cos(alpha_trim) + fx_b * np.sin(alpha_trim)
        drag = -fx_b * np.cos(alpha_trim) + fz_b * np.sin(alpha_trim)
        f_res = np.hypot(lift, drag)
        if f_res <= 1e-9 or lift <= 0.0:
            return float("nan"), float("nan"), float("nan"), cm0
        v_trim = float(v_trim * np.sqrt((g.mass_kg * G_ACCEL) / f_res))
        ld_trim = float(lift / max(drag, 1e-9))

    _, _, my0_final, _, _ = aero_forces_body(v_trim, 0.0, 0.0, p, g)
    cm0 = float(my0_final / (0.5 * RHO_AIR * v_trim**2 * s_ref * p.straw_len))
    return float(np.degrees(alpha_trim)), v_trim, ld_trim, cm0


def simulate_flight(p: HoopGliderParams) -> FlightResult:
    """Integriert die ebene 3-DOF-Starrkörper-Flugbahn bis zur Bodenlandung z = 0."""
    g = build_geometry(p)
    alpha_trim_deg, v_trim, ld_trim, cm0 = find_trim_state(p, g)

    gam0 = np.radians(p.launch_angle_deg)
    th0 = np.radians(p.launch_pitch_deg)
    ue0 = p.launch_speed * np.cos(gam0)
    we0 = p.launch_speed * np.sin(gam0)
    y0 = np.array([0.0, p.launch_height, ue0, we0, th0, 0.0], dtype=float)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        _x, _z, ue, we, th, q = y
        ct, st = np.cos(th), np.sin(th)
        ub = ue * ct + we * st
        wb = -ue * st + we * ct
        fx_b, fz_b, my, _, _ = aero_forces_body(ub, wb, q, p, g)

        fx_e = fx_b * ct - fz_b * st
        fz_e = fx_b * st + fz_b * ct

        due = fx_e / g.mass_kg
        dwe = fz_e / g.mass_kg - G_ACCEL
        dq = my / g.iy_kgm2
        return np.array([ue, we, due, dwe, q, dq], dtype=float)

    def hit_ground(_t: float, y: np.ndarray) -> float:
        return y[1]

    hit_ground.terminal = True  # type: ignore[attr-defined]
    hit_ground.direction = -1   # type: ignore[attr-defined]

    sol = solve_ivp(
        rhs,
        (0.0, p.t_max),
        y0,
        method="RK45",
        events=hit_ground,
        max_step=0.006,
        rtol=1e-6,
        atol=1e-8,
    )

    t = sol.t
    x, z, ue, we, th, _q = sol.y
    z = np.maximum(z, 0.0)
    speed = np.hypot(ue, we)
    gamma = np.arctan2(we, ue)
    alpha = (th - gamma + np.pi) % (2.0 * np.pi) - np.pi

    return FlightResult(
        params=p,
        geom=g,
        t=t,
        x=x,
        z=z,
        speed=speed,
        alpha_deg=np.degrees(alpha),
        theta_deg=np.degrees(th),
        gamma_deg=np.degrees(gamma),
        alpha_trim_deg=alpha_trim_deg,
        v_trim=v_trim,
        ld_trim=ld_trim,
        cm0=cm0,
    )


def save_publication_svg(svg_path: Path) -> None:
    """Erzeugt die zweigeteilte Simulationsgrafik für den Physik-Anhang."""
    res_std = simulate_flight(HoopGliderParams(trim_mass_g=0.13))
    res_wave = simulate_flight(HoopGliderParams(trim_mass_g=0.0))
    res_heavy = simulate_flight(HoopGliderParams(trim_mass_g=0.55))
    res_back = simulate_flight(HoopGliderParams(trim_mass_g=0.13, backward=True, launch_pitch_deg=1.5))

    # Rechts: Variation des Ellipsen-Achsenverhältnisses a/b beider Ringe bei festem Umfang U1, U2
    ratios = np.unique(np.append(np.linspace(0.60, 1.75, 44), 1.0))
    lds = np.empty_like(ratios)
    ranges = np.empty_like(ratios)
    for i, r in enumerate(ratios):
        rr = simulate_flight(HoopGliderParams(trim_mass_g=0.13, ellipse_ab=float(r)))
        lds[i] = rr.ld_trim
        ranges[i] = rr.x[-1]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.5,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.5,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 2.95), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # --- PLOT A: Flugbahnen z(x) für 4 Varianten ---
    x_std = f"{res_std.x[-1]:.2f}".replace(".", ",")
    x_wav = f"{res_wave.x[-1]:.2f}".replace(".", ",")
    x_hvy = f"{res_heavy.x[-1]:.2f}".replace(".", ",")
    x_bck = f"{res_back.x[-1]:.2f}".replace(".", ",")
    ax1.set_facecolor("#f8fafc")
    ax1.plot(
        res_std.x,
        res_std.z,
        color="#059669",
        lw=2.3,
        label=f"Standard + Trimmband T1 ({x_std} m)",
    )
    ax1.plot(
        res_wave.x,
        res_wave.z,
        color="#2563eb",
        lw=1.9,
        ls="--",
        label=f"Ohne Trimmband T1 ({x_wav} m, Wellen)",
    )
    ax1.plot(
        res_heavy.x,
        res_heavy.z,
        color="#64748b",
        lw=1.8,
        ls="-.",
        label=f"Büroklammer +0,55 g vorn ({x_hvy} m)",
    )
    ax1.plot(
        res_back.x,
        res_back.z,
        color="#ea580c",
        lw=2.2,
        label=f"Rückwärts-Wurf: 180°-Flip ({x_bck} m)",
    )

    idx_flip = int(np.argmax(np.abs(res_back.theta_deg) > 90.0))
    if idx_flip > 0:
        ax1.scatter([res_back.x[idx_flip]], [res_back.z[idx_flip]], color="#ea580c", s=28, zorder=5)
        ax1.annotate(
            "180°-Überschlag!",
            xy=(res_back.x[idx_flip], res_back.z[idx_flip]),
            xytext=(0.16, 0.42),
            fontsize=7.7,
            fontweight="bold",
            color="#c2410c",
            arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.1},
        )

    ax1.set_title("A. Flugbahnen z(x) aus h₀ = 1,50 m Abwurfhöhe", fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Flugweite x [m]")
    ax1.set_ylabel("Höhe z [m]")
    ax1.set_xlim(0.0, max(7.4, float(res_std.x[-1]) * 1.07))
    ax1.set_ylim(0.0, 2.32)
    ax1.grid(True, color="#e2e8f0", lw=0.8)
    ax1.legend(loc="upper right", fontsize=7.15, framealpha=0.95, edgecolor="#cbd5e1")

    # --- PLOT B: Einfluss der elliptischen Ringform (a/b) auf Flugweite & Gleitzahl ---
    ax2.set_facecolor("#f8fafc")
    color_r = "#ea580c"
    color_e = "#2563eb"

    ln1 = ax2.plot(ratios, ranges, color=color_r, lw=2.3, label=r"Flugweite $x_{\mathrm{max}}$ [m]")
    ax2.axvline(1.0, color="#64748b", lw=1.1, ls=":")
    idx_circ = int(np.argmin(np.abs(ratios - 1.0)))
    ax2.scatter([1.0], [ranges[idx_circ]], color="#0f172a", s=26, zorder=5)
    x_circ_str = f"{ranges[idx_circ]:.2f}".replace(".", ",")
    ax2.annotate(
        f"Kreisringe (a/b = 1)\nx = {x_circ_str} m",
        xy=(1.0, ranges[idx_circ]),
        xytext=(1.10, ranges[idx_circ] - 0.80),
        fontsize=7.5,
        color="#0f172a",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0},
    )

    ax2.set_title("B. Elliptische Ring-Verformung (Umfänge U₁, U₂ fest)", fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Achsenverhältnis a / b (hoch-oval < 1 < breit-oval)")
    ax2.set_ylabel(r"Flugweite $x_{\mathrm{max}}$ [m]", color=color_r)
    ax2.tick_params(axis="y", labelcolor=color_r)
    ax2.set_xlim(0.60, 1.75)
    ax2.grid(True, color="#e2e8f0", lw=0.8)

    ax2b = ax2.twinx()
    ln2 = ax2b.plot(ratios, lds, color=color_e, lw=1.9, ls="--", label=r"Stationäre Gleitzahl $E$")
    ax2b.set_ylabel(r"Gleitzahl $E$ (Auftrieb / Widerstand) [-]", color=color_e)
    ax2b.tick_params(axis="y", labelcolor=color_e)

    lines = ln1 + ln2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="lower right", fontsize=7.4, framealpha=0.94, edgecolor="#cbd5e1")

    fig.tight_layout(pad=0.9)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    print(f"SVG gespeichert unter: {svg_path}")


def print_summary(res: FlightResult, label: str = "SIMULATION") -> None:
    g = res.geom
    print(f"=== {label} ===")
    print(
        f"Masse m = {g.mass_kg*1e3:.2f} g (Ring 1: {g.m1_g:.2f} g, Ring 2: {g.m2_g:.2f} g), "
        f"I_y = {g.iy_kgm2*1e6:.2f} kg*mm^2"
    )
    print(
        f"x_CG = {g.x_cg*100:.2f} cm, z_CG = {g.z_cg*100:.2f} cm | "
        f"x_NP = {g.x_np*100:.2f} cm -> Stabilitätsmaß (x_NP - x_CG) = {g.static_margin_cm:+.2f} cm"
    )
    print(
        f"C_L,alpha: vorn = {g.cla1:.2f} /rad (S1 = {g.s1_proj*1e4:.2f} cm^2), "
        f"hinten = {g.cla2:.2f} /rad (S2 = {g.s2_proj*1e4:.2f} cm^2), d(eps)/d(alpha) = {g.deps_dalpha:.2f}, C_m0 = {res.cm0:+.4f}"
    )
    if not np.isnan(res.alpha_trim_deg):
        print(
            f"Trimmzustand: alpha_trim = {res.alpha_trim_deg:.2f}°, "
            f"V_trim = {res.v_trim:.2f} m/s, Gleitzahl L/D = {res.ld_trim:.2f}"
        )
    else:
        print("Trimmzustand: KEIN stabiler Trimmpunkt (statisch instabil / Hecklastig)!")
    idx_flip = int(np.argmax(np.abs(res.theta_deg) > 90.0))
    flip_info = (
        f", 90°-Überschlag bei t = {res.t[idx_flip]:.2f} s (x = {res.x[idx_flip]:.2f} m)"
        if idx_flip > 0
        else ""
    )
    print(
        f"Flugergebnis: T = {res.t[-1]:.2f} s, x_max = {res.x[-1]:.2f} m, "
        f"z_max = {np.max(res.z):.2f} m, theta_Ende = {res.theta_deg[-1]:.1f}°{flip_info}"
    )


def run_interactive_or_headless(p: HoopGliderParams) -> None:
    res = simulate_flight(p)
    print_summary(res, "RINGFLÜGEL-GLEITER (HOOP GLIDER)")

    if matplotlib.get_backend().lower() == "agg":
        return

    fig, (ax_traj, ax_ang) = plt.subplots(2, 1, figsize=(8.5, 5.8))
    ax_traj.plot(res.x, res.z, color="#cbd5e1", lw=1.5, label="Gesamtbahn")
    (line_trail,) = ax_traj.plot([], [], color="#059669", lw=2.2, label="Flugspur")
    (fuselage_ln,) = ax_traj.plot([], [], color="#0369a1", lw=3.0)
    ax_traj.set_xlim(-0.2, max(4.0, float(res.x[-1]) + 0.5))
    ax_traj.set_ylim(0.0, max(1.9, float(np.max(res.z)) + 0.25))
    ax_traj.set_xlabel("Weite x [m]")
    ax_traj.set_ylabel("Höhe z [m]")
    ax_traj.set_title("Ringflügel-Gleiter — Live-Flugbahnsimulation")
    ax_traj.grid(True, alpha=0.35)
    ax_traj.legend(loc="upper right")

    ax_ang.plot(res.t, res.alpha_deg, color="#ea580c", lw=1.8, label="Anstellwinkel α(t) [°]")
    ax_ang.plot(res.t, res.theta_deg, color="#2563eb", lw=1.5, ls="--", label="Nickwinkel θ(t) [°]")
    (time_marker,) = ax_ang.plot([], [], "ko", ms=5)
    ax_ang.set_xlabel("Zeit t [s]")
    ax_ang.set_ylabel("Winkel [°]")
    ax_ang.grid(True, alpha=0.35)
    ax_ang.legend(loc="upper right")

    vis_scale = 2.0

    def update(frame: int):
        xc, zc = res.x[frame], res.z[frame]
        th = np.radians(res.theta_deg[frame])
        half_l = 0.5 * p.straw_len * vis_scale
        xs = [xc - half_l * np.cos(th), xc + half_l * np.cos(th)]
        zs = [zc - half_l * np.sin(th), zc + half_l * np.sin(th)]
        fuselage_ln.set_data(xs, zs)
        line_trail.set_data(res.x[: frame + 1], res.z[: frame + 1])
        time_marker.set_data([res.t[frame]], [res.alpha_deg[frame]])
        return line_trail, fuselage_ln, time_marker

    step = max(1, len(res.t) // 160)
    frames = list(range(0, len(res.t), step))
    _anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=True)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation des Tandem-Ringflügel-Gleiters (Hoop Glider)")
    parser.add_argument(
        "--trim-mass",
        type=float,
        default=None,
        help="Nasen-Trimmbandmasse [g] (Standard: T1 passend zu --grammage, 0.13 g bei 130 g/m²)",
    )
    parser.add_argument(
        "--straw-mass",
        type=float,
        default=None,
        help="Strohhalmmasse [g] (Standard: 0.52 g bei 130 g/m², skaliert auf 1.00 g Papierhalm bei 250 g/m²)",
    )
    parser.add_argument("--grammage", type=float, default=130.0, help="Papier-Flächenmasse [g/m^2] (Standard: 130)")
    parser.add_argument("--rear-perim", type=float, default=0.280, help="Umfang Heckring [m] (Standard: 0.28; Test V2: 0.14)")
    parser.add_argument("--speed", type=float, default=None, help="Abwurfgeschwindigkeit V_0 [m/s] (Standard: 4.5 bei 130 g/m²)")
    parser.add_argument("--height", type=float, default=1.50, help="Abwurfhöhe h_0 [m] (Standard: 1.50)")
    parser.add_argument("--ellipse", type=float, default=1.00, help="Ellipsen-Achsenverhältnis a/b (Standard: 1.0)")
    parser.add_argument("--backward", action="store_true", help="Rückwärts-Wurf (großer Ring nach vorn!)")
    parser.add_argument("--save-svg", action="store_true", help="Erzeugt assets/svg/student/ringfluegel_sim.svg")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        svg_out = repo_root / "assets" / "svg" / "student" / "ringfluegel_sim.svg"
        save_publication_svg(svg_out)
        print_summary(simulate_flight(HoopGliderParams(trim_mass_g=0.13)), "1. STANDARD + TRIMMBAND T1")
        print_summary(
            simulate_flight(HoopGliderParams(trim_mass_g=0.0)),
            "2. OHNE TRIMMBAND T1 (PHUGOIDE / WELLENFLUG)",
        )
        print_summary(simulate_flight(HoopGliderParams(trim_mass_g=0.55)), "3. BÜROKLAMMER VORN (+0,55 g)")
        print_summary(
            simulate_flight(HoopGliderParams(trim_mass_g=0.13, backward=True, launch_pitch_deg=1.5)),
            "4. RÜCKWÄRTS-WURF (GROSSER RING VORN)",
        )
        print_summary(
            simulate_flight(HoopGliderParams(trim_mass_g=0.13, ellipse_ab=1.50)),
            "5. BREIT-OVALE RINGE (a/b = 1,50)",
        )
        print_summary(
            simulate_flight(HoopGliderParams(trim_mass_g=0.13, ellipse_ab=0.67)),
            "6. HOCH-OVALE RINGE (a/b = 0,67)",
        )
        return

    scale_g = args.grammage / 130.0
    trim_mass = args.trim_mass if args.trim_mass is not None else 0.13 * scale_g
    straw_mass = args.straw_mass if args.straw_mass is not None else 0.52 * scale_g
    speed = args.speed if args.speed is not None else 4.50 * np.sqrt(scale_g)

    params = HoopGliderParams(
        trim_mass_g=trim_mass,
        straw_mass_g=straw_mass,
        grammage=args.grammage,
        perim_rear=args.rear_perim,
        launch_speed=speed,
        launch_height=args.height,
        ellipse_ab=args.ellipse,
        backward=args.backward,
    )
    run_interactive_or_headless(params)


if __name__ == "__main__":
    main()
