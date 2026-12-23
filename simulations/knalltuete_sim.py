#!/usr/bin/env python3
"""
knalltuete_sim.py — Simulation zu Experiment Nr. 20: Der laute Papier-Knaller

Modelliert die exakte DIN-sqrt(2)-Origami-Geometrie der Doppelkammer-Knalltüte,
die nichtlineare Euler-Lagrange-Entfaltungsdynamik mit bistabiler Lechenault-Falzbarriere
und unausdehnbarem Föppl–von-Kármán-Membran-Endanschlag sowie die gekoppelte
aeroakustische Monopol-/Halbwellen-Hohlraumabstrahlung p'(r, t).

Aufruf:
  pixi run sim-knalltuete
  pixi run python simulations/knalltuete_sim.py --size A4 --paper copy --speed 14.0
  pixi run python simulations/knalltuete_sim.py --save-svg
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

RHO_AIR = 1.20       # Luftdichte [kg/m^3] bei 20 °C
C_SOUND = 343.0      # Schallgeschwindigkeit [m/s] bei 20 °C
P_REF = 20.0e-6      # Akustischer Referenzschalldruck [Pa] (20 µPa)

PAPER_SIZES: dict[str, tuple[float, float]] = {
    "A5": (0.210, 0.1485),
    "A4": (0.297, 0.2100),
    "A3": (0.420, 0.2970),
}

PAPER_GRADES: dict[str, tuple[float, float, float]] = {
    # (Flächenmasse rho_A [g/m^2], Dicke d_p [m], E-Modul [Pa])
    "news": (48.0, 68.0e-6, 2.8e9),
    "copy": (80.0, 105.0e-6, 4.0e9),
    "cardboard": (250.0, 330.0e-6, 4.2e9),
}


@dataclass
class PopperParams:
    size: str = "A4"               # DIN-Format: A5, A4, A3
    paper: str = "copy"            # Papiersorte: news, copy, cardboard
    hand_speed: float = 14.0       # Maximale Handgeschwindigkeit u_max [m/s]
    distance_r: float = 1.0        # Mikrofon-/Ohrabstand r [m]
    arm_radius: float = 0.52       # Effektiver Schwungradius Unterarm+Handgelenk [m]
    theta_max_deg: float = 155.0   # Unausdehnbarer Membran-Endanschlagswinkel [Grad]
    theta_crit_deg: float = 28.0   # Bistabiler Falz-Durchschnappwinkel [Grad]
    t_total: float = 0.125         # Simulationsdauer [s]


@dataclass
class PopperGeometry:
    width_w0: float
    height_h0: float
    square_side_a: float
    grip_free_mm: float
    mouth_radius_rm: float
    mouth_area_amax: float
    pocket_vol_vmax: float
    lever_rp: float
    mass_total_g: float
    mass_pocket_kg: float
    thickness_dp: float
    e_modulus: float
    plate_d: float
    fvk_gamma: float
    kappa_c: float
    k_crease: float
    k_mem: float
    f_cavity_hz: float


@dataclass
class PopperResult:
    params: PopperParams
    geom: PopperGeometry
    t: np.ndarray
    u_hand: np.ndarray
    theta_deg: np.ndarray
    omega: np.ndarray
    vol_cm3: np.ndarray
    vdot_m3s: np.ndarray
    vddot_m3s2: np.ndarray
    p_acoustic_pa: np.ndarray
    popped: bool
    t_impact_ms: float
    tau_stop_ms: float
    v_tip_max: float
    mach_tip: float
    p_peak_pa: float
    lp_peak_db: float


def compute_geometry(params: PopperParams) -> PopperGeometry:
    """Berechnet alle exakten Origami-Maße, Steifigkeiten und Hohlraum-Parameter."""
    w0, h0 = PAPER_SIZES[params.size]
    grammage, d_p, e_mod = PAPER_GRADES[params.paper]
    rho_a = grammage * 1e-3
    nu = 0.30

    w = 0.5 * w0
    h = 0.5 * h0
    a_sq = w0 / (2.0 * np.sqrt(2.0))
    grip_mm = (w - h) * 1e3

    # Unausdehnbare D-Kammer-Mündung: Bogenlänge je Kammer S_1 = W_0 - H_0 = pi * r_m
    r_m = (w0 - h0) / np.pi
    a_max = (w0 - h0) ** 2 / np.pi
    v_max = a_max * h / 3.0

    r_p = 0.36 * h0
    m_tot = rho_a * w0 * h0
    m_p = 0.58 * m_tot

    # Biegesteifigkeit D, Föppl-von-Kármán-Zahl gamma_FvK und Lechenault-Falzsteifigkeit
    plate_d = e_mod * d_p**3 / (12.0 * (1.0 - nu**2))
    fvk_gamma = 12.0 * (1.0 - nu**2) * (h0 / d_p) ** 2
    l_star = 350.0 * d_p
    kappa_c = plate_d / l_star

    # Bistabile Falzbarriere K_cr = c_cr * (2 * a_sq) * kappa_c ~ H_0 * d_p^2
    k_crease = 16.5 * (2.0 * a_sq) * kappa_c

    # Effektive Zug-Membransteifigkeit am unausdehnbaren Endanschlag: K_mem = eta_t * E * d_p * R_p^2
    eta_t = 0.022
    k_mem = eta_t * e_mod * d_p * r_p**2

    # Halbwellen-Eigenfrequenz des an der Spitze geschlossenen Kegels inkl. Mündungskorrektur 0.61 * r_m
    l_eff = h + 0.61 * r_m
    f_cav = C_SOUND / (2.0 * l_eff)

    return PopperGeometry(
        width_w0=w0,
        height_h0=h0,
        square_side_a=a_sq,
        grip_free_mm=grip_mm,
        mouth_radius_rm=r_m,
        mouth_area_amax=a_max,
        pocket_vol_vmax=v_max,
        lever_rp=r_p,
        mass_total_g=m_tot * 1e3,
        mass_pocket_kg=m_p,
        thickness_dp=d_p,
        e_modulus=e_mod,
        plate_d=plate_d,
        fvk_gamma=fvk_gamma,
        kappa_c=kappa_c,
        k_crease=k_crease,
        k_mem=k_mem,
        f_cavity_hz=f_cav,
    )


def hand_kinematics(t: float, u_max: float) -> tuple[float, float]:
    """Liefert (Handgeschwindigkeit u_h(t) [m/s], Handgelenk-Verzögerung -du_h/dt [m/s^2])."""
    t_pk = 0.068
    t_stop = 0.024
    if t <= 0.0:
        return 0.0, 0.0
    if t <= t_pk:
        arg = 0.5 * np.pi * (t / t_pk)
        u_h = u_max * np.sin(arg) ** 2
        du_dt = u_max * (np.pi / t_pk) * np.sin(arg) * np.cos(arg)
        return float(u_h), float(-du_dt)
    if t <= t_pk + t_stop:
        dt_s = t - t_pk
        arg = 0.5 * np.pi * (dt_s / t_stop)
        u_h = u_max * (0.28 + 0.72 * np.cos(arg) ** 2)
        du_dt = -u_max * 0.72 * (np.pi / t_stop) * np.sin(arg) * np.cos(arg)
        return float(u_h), float(-du_dt)
    # Sanftes Auslaufen der Restgeschwindigkeit
    tau_tail = 0.035
    dt_t = t - (t_pk + t_stop)
    u_h = 0.28 * u_max * np.exp(-dt_t / tau_tail)
    du_dt = -u_h / tau_tail
    return float(u_h), float(-du_dt)


def shape_phi(xi: float) -> tuple[float, float, float]:
    """
    C^2-stetige Volumen-Entfaltungsfunktion Phi(xi) mit xi = theta / theta_max
    und alpha_m = 2*pi/3 (positiver Volumenzuwachs Phi'(1) = 1.2092 am Membran-Stopp!).
    """
    alpha = 2.0 * np.pi / 3.0
    denom = 1.5  # 1 - cos(2*pi/3)
    if xi <= 0.0:
        return 0.0, 0.0, (alpha**2) / denom
    if xi <= 1.0:
        c = np.cos(alpha * xi)
        s = np.sin(alpha * xi)
        phi = (1.0 - c) / denom
        dphi = (alpha * s) / denom
        ddphi = (alpha**2 * c) / denom
        return float(phi), float(dphi), float(ddphi)
    # C^2-stetige elastische Dehnung für xi > 1
    dphi_1 = (alpha * np.sin(alpha)) / denom
    ddphi_1 = (alpha**2 * np.cos(alpha)) / denom
    delta = xi - 1.0
    phi = 1.0 + dphi_1 * delta + 0.5 * ddphi_1 * delta**2
    dphi = dphi_1 + ddphi_1 * delta
    return float(phi), float(dphi), float(ddphi_1)


def simulate_popper(params: PopperParams, n_out: int = 3200) -> PopperResult:
    """Integriert das gekoppelte 4D-System [theta, omega, q_out, s_out] mit adaptivem RK45."""
    g = compute_geometry(params)
    th_max = np.radians(params.theta_max_deg)
    th_crit = np.radians(params.theta_crit_deg)

    j_paper = (1.0 / 3.0) * g.mass_pocket_kg * g.lever_rp**2
    l_air = g.height_h0 / 3.0
    c_air_inertia = RHO_AIR * l_air / g.mouth_area_amax

    # Kritische Membran-Dämpfung (Zellulose-Viskoelastik + Abstrahlverlust beim Aufprall)
    c_mem = 0.55 * 2.0 * np.sqrt(j_paper * g.k_mem)
    c_rot = 1.8e-5 * (g.height_h0 / 0.210) ** 3

    omega_0 = 2.0 * np.pi * g.f_cavity_hz
    zeta_ac = 0.22
    c_drag = 1.28

    def eval_point(t_val: float, state: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
        th, om, q_ac, s_ac = state
        u_h, neg_du = hand_kinematics(t_val, params.hand_speed)

        xi = th / th_max
        phi, dphi_dxi, ddphi_dxi = shape_phi(xi)
        dv_dth = g.pocket_vol_vmax * dphi_dxi / th_max
        d2v_dth2 = g.pocket_vol_vmax * ddphi_dxi / (th_max**2)

        j_eff = j_paper + c_air_inertia * (dv_dth**2)
        dj_dth = 2.0 * c_air_inertia * dv_dth * d2v_dth2

        # 1. Trägheits-Peitschenmoment (Zentrifugalanteil + Handgelenk-Stopp-Kick)
        a_drive = 0.34 * (u_h**2) / params.arm_radius + max(0.0, neg_du)
        m_whip = g.mass_pocket_kg * (0.5 * g.lever_rp) * a_drive * max(0.0, np.cos(0.55 * th))

        # 2. Aerodynamisches Staudruckmoment (Fallschirm-Lawine sobald Spalt aufklappt)
        u_rel = max(0.0, u_h - 0.55 * g.lever_rp * max(0.0, om))
        a_cap = g.mouth_area_amax * (0.045 + 0.955 * max(0.0, phi))
        m_aero = 0.5 * RHO_AIR * c_drag * (u_rel**2) * a_cap * g.lever_rp

        # 3. Bistabile Lechenault-Falzbarriere für 0 < theta < theta_crit
        if th <= 0.0:
            m_crease = -12.0 * g.k_crease * th - 1.5e-4 * om
        elif th < 1.35 * th_crit:
            m_crease = -g.k_crease * np.sin(np.pi * th / th_crit) * np.exp(-0.45 * th / th_crit)
        else:
            m_crease = 0.0

        # 4. Unausdehnbarer Föppl-von-Kármán-Membran-Endanschlag bei theta > theta_max
        if th > th_max:
            m_mem = min(0.0, -g.k_mem * (th - th_max) - c_mem * om)
        else:
            m_mem = 0.0

        m_total = m_whip + m_aero + m_crease + m_mem - c_rot * om - 0.5 * dj_dth * (om**2)
        dom = m_total / j_eff

        v_dot = dv_dth * om
        ds_ac = -2.0 * zeta_ac * omega_0 * s_ac - (omega_0**2) * (q_ac + v_dot)

        deriv = np.array([om, dom, s_ac, ds_ac], dtype=float)
        v_ddot = dv_dth * dom + d2v_dth2 * (om**2)
        return deriv, u_h, g.pocket_vol_vmax * max(0.0, phi), v_dot, v_ddot

    def ode_rhs(t_val: float, state: np.ndarray) -> np.ndarray:
        return eval_point(t_val, state)[0]

    t_out = np.linspace(0.0, params.t_total, n_out)
    sol = solve_ivp(
        ode_rhs,
        (0.0, params.t_total),
        np.zeros(4, dtype=float),
        method="RK45",
        t_eval=t_out,
        rtol=1.0e-6,
        atol=1.0e-9,
        max_step=1.5e-4,
    )

    th_rad = sol.y[0]
    om_out = sol.y[1]
    sout_arr = sol.y[3]
    th_out = np.degrees(th_rad)

    u_out = np.zeros(n_out)
    vol_out = np.zeros(n_out)
    vdot_out = np.zeros(n_out)
    vddot_out = np.zeros(n_out)
    for i in range(n_out):
        _, u_h, vol_val, v_dot, v_ddot = eval_point(t_out[i], sol.y[:, i])
        u_out[i] = u_h
        vol_out[i] = vol_val * 1e6
        vdot_out[i] = v_dot
        vddot_out[i] = v_ddot

    p_ac = (RHO_AIR / (4.0 * np.pi * params.distance_r)) * sout_arr
    popped = bool(th_out.max() >= params.theta_max_deg - 1.0)

    if popped:
        idx_imp = int(np.argmax(th_out >= params.theta_max_deg))
        t_imp_ms = float(t_out[idx_imp] * 1e3)
        # Viertelperiode der Membran-Abbremsung bis omega = 0
        after_imp = np.where((np.arange(n_out) >= idx_imp) & (om_out <= 0.0))[0]
        if len(after_imp) > 0:
            tau_stop_ms = float((t_out[after_imp[0]] - t_out[idx_imp]) * 1e3)
        else:
            tau_stop_ms = float(0.5 * np.pi * np.sqrt(j_paper / g.k_mem) * 1e3)
    else:
        t_imp_ms = float("nan")
        tau_stop_ms = float("nan")

    v_tip_max = float(g.lever_rp * np.max(np.abs(om_out)))
    mach_tip = v_tip_max / C_SOUND
    p_peak = float(np.max(np.abs(p_ac)))
    lp_peak = float(20.0 * np.log10(max(p_peak, P_REF) / P_REF))

    return PopperResult(
        params=params,
        geom=g,
        t=t_out,
        u_hand=u_out,
        theta_deg=th_out,
        omega=om_out,
        vol_cm3=vol_out,
        vdot_m3s=vdot_out,
        vddot_m3s2=vddot_out,
        p_acoustic_pa=p_ac,
        popped=popped,
        t_impact_ms=t_imp_ms,
        tau_stop_ms=tau_stop_ms,
        v_tip_max=v_tip_max,
        mach_tip=mach_tip,
        p_peak_pa=p_peak,
        lp_peak_db=lp_peak,
    )


def find_critical_speed(size: str = "A4", paper: str = "copy") -> float:
    """Bestimmt die kritische Handgeschwindigkeit u_crit [m/s] für das Durchschnappen."""
    lo, hi = 2.0, 26.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        r = simulate_popper(PopperParams(size=size, paper=paper, hand_speed=mid), n_out=500)
        if r.popped:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def save_book_figure(svg_path: Path) -> None:
    """Erzeugt den zweigeteilten Buch-Plot assets/svg/student/knalltuete_sim.svg."""
    res_a4 = simulate_popper(PopperParams(size="A4", paper="copy", hand_speed=14.0))
    res_a3 = simulate_popper(PopperParams(size="A3", paper="news", hand_speed=14.0))
    res_a5 = simulate_popper(PopperParams(size="A5", paper="copy", hand_speed=14.0))
    res_slow = simulate_popper(PopperParams(size="A4", paper="copy", hand_speed=6.0))
    res_card = simulate_popper(PopperParams(size="A4", paper="cardboard", hand_speed=14.0))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.5,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.7,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.55), dpi=150)
    fig.patch.set_facecolor("white")

    # --- LINKS (A): Entfaltungsdynamik theta(t), Falzbarriere & Membran-Endanschlag ---
    ax1.axhline(155.0, color="#dc2626", linestyle="--", linewidth=1.15, label=r"Membran-Stopp $\theta_{\max} = 155^\circ$")
    ax1.axhline(28.0, color="#d97706", linestyle=":", linewidth=1.2, label=r"Falzbarriere $\theta_{\mathrm{crit}} = 28^\circ$")
    ax1.axhspan(0.0, 28.0, color="#fef3c7", alpha=0.45)

    ax1.plot(res_a4.t * 1e3, res_a4.theta_deg, color="#7c3aed", linewidth=2.3, label="DIN A4 Kopierpapier (14 m/s)")
    ax1.plot(res_a3.t * 1e3, res_a3.theta_deg, color="#059669", linestyle="-.", linewidth=2.0, label="DIN A3 Zeitung (48 g/m², 14 m/s)")
    ax1.plot(res_a5.t * 1e3, res_a5.theta_deg, color="#2563eb", linestyle="--", linewidth=1.8, label="DIN A5 Mini-Knaller (14 m/s)")
    ax1.plot(res_card.t * 1e3, res_card.theta_deg, color="#ea580c", linewidth=1.9, label="Zeichenkarton (250 g/m², klemmt)")
    ax1.plot(res_slow.t * 1e3, res_slow.theta_deg, color="#64748b", linestyle=":", linewidth=1.8, label="DIN A4 langsamer Schwung (6 m/s)")

    tau_str = f"{res_a4.tau_stop_ms:.2f}".replace(".", "{,}")
    ax1.annotate(
        "harter Stopp\n" + rf"($\tau_{{\mathrm{{stop}}}} = {tau_str}\,$ms)",
        xy=(res_a4.t_impact_ms, 155.0),
        xytext=(58.5, 62.0),
        ha="center",
        fontsize=7.3,
        color="#6d28d9",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.05),
    )

    ax1.set_title(r"A. Entfaltung $\theta(t)$: Falzbarriere & Membran-Stopp", fontweight="bold", color="#0f172a")
    ax1.set_xlabel(r"Zeit $t$ während des Schwungs [ms]")
    ax1.set_ylabel(r"Entfaltungswinkel $\theta(t)$ [Grad]")
    ax1.set_xlim(40.0, 110.0)
    ax1.set_ylim(-3.0, 172.0)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=6.6, framealpha=0.93)

    # --- RECHTS (B): Akustischer Fernfeld-Knallpuls p'(r=1 m, t - t_imp) im Millisekunden-Zoom ---
    def _c(val: float, fmt: str = ".1f") -> str:
        return format(val, fmt).replace(".", ",")

    for res, col, ls, lw, lbl in [
        (
            res_a3,
            "#059669",
            "-.",
            2.0,
            rf"DIN A3 Zeitung ({_c(res_a3.p_peak_pa)} Pa | {_c(res_a3.lp_peak_db)} dB, $f_0={res_a3.geom.f_cavity_hz:.0f}\,$Hz)",
        ),
        (
            res_a4,
            "#7c3aed",
            "-",
            2.3,
            rf"DIN A4 Standard ({_c(res_a4.p_peak_pa)} Pa | {_c(res_a4.lp_peak_db)} dB, $f_0={res_a4.geom.f_cavity_hz:.0f}\,$Hz)",
        ),
        (
            res_a5,
            "#2563eb",
            "--",
            1.85,
            rf"DIN A5 Mini ({_c(res_a5.p_peak_pa)} Pa | {_c(res_a5.lp_peak_db)} dB, $f_0={res_a5.geom.f_cavity_hz:.0f}\,$Hz)",
        ),
    ]:
        dt_ms = res.t * 1e3 - res.t_impact_ms
        mask = (dt_ms >= -1.8) & (dt_ms <= 6.2)
        ax2.plot(dt_ms[mask], res.p_acoustic_pa[mask], color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    ax2.axvline(0.0, color="#dc2626", linestyle=":", linewidth=1.0)
    ax2.annotate(
        "Überdruck-Knallpuls\n" + r"(Luft-Stopp $\mathrm{d}^2V/\mathrm{d}t^2 \ll 0$)",
        xy=(0.28, res_a4.p_peak_pa),
        xytext=(1.55, res_a4.p_peak_pa * 0.92),
        fontsize=7.3,
        color="#6d28d9",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0),
    )

    ax2.set_title(r"B. Schalldruckpuls $p'(t_{\mathrm{ret}} - t_{\mathrm{stop}})$ in $r = 1{,}0\,$m Abstand", fontweight="bold", color="#0f172a")
    ax2.set_xlabel(r"Retardierte Zeit nach Anschlag $(t - r/c_0) - t_{\mathrm{stop}}$ [ms]")
    ax2.set_ylabel(r"Schalldruck $p'(1\,\mathrm{m})$ [Pa]")
    ax2.set_xlim(-1.6, 5.8)
    y_lim = max(res_a3.p_peak_pa, res_a4.p_peak_pa) * 1.24
    ax2.set_ylim(-0.78 * y_lim, y_lim)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=6.5, framealpha=0.93)

    fig.tight_layout()
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"SVG gespeichert: {svg_path}")


def print_summary(res: PopperResult, label: str = "") -> None:
    """Gibt eine kompakte physikalische Zusammenfassung im Terminal aus."""
    g = res.geom
    hdr = f"[{label}] " if label else ""
    print(
        f"{hdr}Format {res.params.size} ({g.width_w0*100:.1f}x{g.height_h0*100:.1f} cm), "
        f"Papier={res.params.paper} (d_p={g.thickness_dp*1e6:.0f} µm), u_max={res.params.hand_speed:.1f} m/s:\n"
        f"  Geometrie:   a_sq={g.square_side_a*1000:.2f} mm, Griff={g.grip_free_mm:.1f} mm, "
        f"r_m={g.mouth_radius_rm*1000:.2f} mm, A_max={g.mouth_area_amax*1e4:.2f} cm², V_max={g.pocket_vol_vmax*1e6:.1f} cm³\n"
        f"  Mechanik:    gamma_FvK={g.fvk_gamma:.2e}, K_cr={g.k_crease*1e3:.2f} mN·m, "
        f"K_mem={g.k_mem:.1f} N·m/rad, f_0={g.f_cavity_hz:.0f} Hz\n"
        f"  Dynamik:     popped={res.popped}, theta_max_err={res.theta_deg.max():.1f}°, "
        f"t_imp={res.t_impact_ms:.2f} ms, tau_stop={res.tau_stop_ms:.2f} ms, "
        f"v_tip={res.v_tip_max:.1f} m/s (Ma={res.mach_tip:.3f})\n"
        f"  Akustik:     dV/dt_max={res.vdot_m3s.max()*1e3:.2f} L/s, "
        f"p'_peak({res.params.distance_r:.2f} m)={res.p_peak_pa:.2f} Pa -> L_p,peak={res.lp_peak_db:.1f} dB"
    )


def run_interactive(params: PopperParams) -> None:
    """Startet Kennzahlen-Ausgabe und (falls GUI vorhanden) eine Live-Animation."""
    res = simulate_popper(params)
    print_summary(res)

    if matplotlib.get_backend().lower() == "agg":
        return

    fig, (ax_theta, ax_p) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    t_ms = res.t * 1e3
    ax_theta.plot(t_ms, res.theta_deg, color="#7c3aed", lw=2.2)
    ax_theta.axhline(params.theta_max_deg, color="#dc2626", ls="--", lw=1.0)
    ax_theta.axhline(params.theta_crit_deg, color="#d97706", ls=":", lw=1.0)
    (cur1,) = ax_theta.plot([], [], "o", color="#ea580c", ms=7)
    ax_theta.set_xlabel("Zeit t [ms]")
    ax_theta.set_ylabel("Entfaltungswinkel θ [Grad]")
    ax_theta.set_title("Doppeltaschen-Entfaltung θ(t)")
    ax_theta.grid(True, alpha=0.3)

    ax_p.plot(t_ms, res.p_acoustic_pa, color="#059669", lw=1.8)
    (cur2,) = ax_p.plot([], [], "o", color="#dc2626", ms=7)
    ax_p.set_xlabel("Zeit t [ms]")
    ax_p.set_ylabel(f"Schalldruck p'({params.distance_r:.1f} m) [Pa]")
    ax_p.set_title(f"Knallpuls (Peak: {res.lp_peak_db:.1f} dB)")
    ax_p.grid(True, alpha=0.3)

    step = max(1, len(t_ms) // 180)
    frames = range(0, len(t_ms), step)

    def update(idx: int):
        cur1.set_data([t_ms[idx]], [res.theta_deg[idx]])
        cur2.set_data([t_ms[idx]], [res.p_acoustic_pa[idx]])
        return cur1, cur2

    _anim = FuncAnimation(fig, update, frames=frames, interval=25, blit=True)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Der laute Papier-Knaller")
    parser.add_argument("--size", choices=["A5", "A4", "A3"], default="A4", help="DIN-Papierformat (Standard: A4)")
    parser.add_argument(
        "--paper",
        choices=["news", "copy", "cardboard"],
        default="copy",
        help="Papiersorte: news (48g), copy (80g), cardboard (250g)",
    )
    parser.add_argument("--speed", type=float, default=14.0, help="Handgeschwindigkeit u_max in m/s (Standard: 14.0)")
    parser.add_argument("--distance", type=float, default=1.0, help="Abstand r zum Ohr/Mikrofon in m (Standard: 1.0)")
    parser.add_argument("--thresholds", action="store_true", help="Berechnet zusätzlich kritische Schwung-Schwellen u_crit")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Buch-Plot unter assets/svg/student/")
    args = parser.parse_args()

    if args.thresholds:
        for sz, pp in [("A4", "news"), ("A4", "copy"), ("A4", "cardboard"), ("A3", "news"), ("A5", "copy")]:
            uc = find_critical_speed(sz, pp)
            print(f"Kritische Schwung-Schwelle ({sz}, {pp}): u_crit = {uc:.2f} m/s")

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_book_figure(repo_root / "assets" / "svg" / "student" / "knalltuete_sim.svg")
        return

    run_interactive(
        PopperParams(
            size=args.size,
            paper=args.paper,
            hand_speed=args.speed,
            distance_r=args.distance,
        )
    )


if __name__ == "__main__":
    main()
