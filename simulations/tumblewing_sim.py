#!/usr/bin/env python3
"""
tumblewing_sim.py — Simulation zu Experiment Nr. 15: Endlos-Schweber auf Luftwelle (Tumblewing)

Modelliert die gekoppelte 2D-Autorotations- und Aufwindwellen-Dynamik (x, z, theta, vx, vz, omega)
eines S-förmig gefalteten Papier-Tumblewings ("Walkalong Glider") vor einer schräg nachgeführten
Papp-Platte:
  - Exakte Geometrie & Trägheitsmoment I_y des 1:1-Zuschnitts (Mittelfläche b x c0, zwei
    gegenläufige S-Schaufelkanten der Breite l_f unter Winkel beta, zwei 90°-Seiten-Ohren h_w)
    zuzüglich hydrodynamischer Rotations-Zusatzträgheit I_a,y = (pi/128) * rho * b * c^4,
  - Selbststartendes Savonius-/S-Kanten-Drehmoment C_m0(beta) + Maxwell-Autorotation +
    quadratische Rotationsdämpfung -> stabiler Grenzzyklus der Schnelllaufzahl lambda*,
  - Rotations-Zirkulationsauftrieb (Pesavento & Wang 2004 / Andersen et al. 2005) mit
    3D-Endscheibenfaktor eta_w der Seiten-Ohren,
  - 3D-Biot-Savart-Wirbelring-Aufwindfeld vor der um alpha_p geneigten, mit Gehtempo U_p
    bewegten Papp-Rampe (inkl. 3D-Querspreizungs-Stabilisierung tr(J_2D) = -du_y/dy < 0).

Aufruf:
  pixi run sim-tumblewing
  pixi run python simulations/tumblewing_sim.py --grammage 42 --walk-speed 0.72
  pixi run python simulations/tumblewing_sim.py --walk-speed 0.0
  pixi run python simulations/tumblewing_sim.py --no-ears
  pixi run python simulations/tumblewing_sim.py --flap-angle 0 --walk-speed 0
  pixi run python simulations/tumblewing_sim.py --save-svg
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
class TumblewingParams:
    span_b: float = 0.130          # Spannweite b zwischen den Seiten-Ohren [m] (13,0 cm)
    web_c0: float = 0.036          # Tiefe c0 der ebenen Mittelfläche [m] (3,6 cm)
    flap_lf: float = 0.007         # Breite l_f der beiden S-Schaufelkanten [m] (7,0 mm)
    ear_hw: float = 0.008          # Höhe h_w der beiden 90°-Seiten-Ohren [m] (8,0 mm)
    flap_beta_deg: float = 60.0    # Gegenläufiger Knickwinkel beta der S-Kanten [Grad]
    ears_up: bool = True           # True = 90°-Seiten-Ohren aktiv, False = flach aufgeklappt
    grammage: float = 80.0         # Flächengewicht Papier sigma_P [g/m²] (80 Kopier / 42 Zeitlupe)
    release_z0: float = 1.50       # Abwurfhöhe (Kopfhöhe) z0 [m]
    board_height_lp: float = 0.40  # Höhe L_p der schrägen Papp-Platte [m] (40 cm)
    board_width_wp: float = 0.40   # Breite W_p der Papp-Platte [m] (40 cm)
    board_angle_deg: float = 52.0  # Neigungswinkel alpha_p der Pappe gegen Horizontale [Grad]
    board_center_zp: float = 1.05  # Brusthöhe z_p des Pappen-Zentrums [m]
    walk_speed_up: float = 1.00    # Basis-Gehtempo U_p0 (0.0 = freier Gleitflug ohne Pappe) [m/s]
    pilot_gain: float = 2.0        # Sanfte Schritttempo-Nachführung des Piloten [1/s]


@dataclass
class TumblewingGeometry:
    eff_chord_c: float
    ref_area_s: float
    total_flat_area: float
    aspect_ratio: float
    mass_kg: float
    z_cm_offset: float
    jy_area_m4: float
    iy_paper: float
    iy_added_air: float
    iy_eff: float
    lugt_inertia_num: float
    lambda_star_analytic: float


@dataclass
class TumblewingResult:
    params: TumblewingParams
    geom: TumblewingGeometry
    t: np.ndarray
    x: np.ndarray
    z: np.ndarray
    theta: np.ndarray
    vx: np.ndarray
    vz: np.ndarray
    omega: np.ndarray
    x_board: np.ndarray
    top_edge_x: np.ndarray
    top_edge_z: float


# Aerodynamische Modellkonstanten (kalibriert nach Smith 1971 & Andersen, Pesavento & Wang 2005)
RHO_AIR = 1.204
G_ACC = 9.81
CR_GAMMA = 2.25     # Rotations-Zirkulationsbeiwert (2 * C_R)
CL_TRANS = 0.65     # Translatorischer 2*alpha-Auftriebsbeiwert
CD_0 = 0.16         # Tangentialer Basiswiderstand
CD_PERP = 1.44      # Normaler Plattenwiderstand bei Queranströmung
CD_LAMBDA = 0.45    # Zusatzwiderstand durch schnelle Eigenrotation
CM_SAV0 = 0.21      # Selbststart-Drehmomentbeiwert der S-Schaufelkanten (bei beta = 90°)
CM_FLAT2 = 0.080    # Statisches 2*alpha-Plattenmoment
CM_AUTO = 0.30      # Maxwell-Autorotationsantrieb
CM_DAMP = 1.28      # Quadratische Rotationsdämpfung
VORTEX_CORE = 0.115 # Wirbelkern-/Ablöseblasenradius r_c der 40-cm-Pappe [m]


def compute_geometry(p: TumblewingParams) -> TumblewingGeometry:
    """Berechnet exakte Fläche, Masse und effektives Trägheitsmoment des 1:1-Tumblewings."""
    beta = np.radians(p.flap_beta_deg)
    c = p.web_c0 + 2.0 * p.flap_lf * np.cos(beta)
    s_ref = p.span_b * c
    a_tot = p.span_b * (p.web_c0 + 2.0 * p.flap_lf) + 2.0 * p.web_c0 * p.ear_hw
    sigma_kg = p.grammage * 1e-3
    mass = sigma_kg * a_tot

    z_cm = (2.0 * p.web_c0 * p.ear_hw * (0.5 * p.ear_hw)) / a_tot if p.ears_up else 0.0
    j_web = (1.0 / 12.0) * p.span_b * (p.web_c0**3)
    j_flaps = (
        2.0
        * p.span_b
        * p.flap_lf
        * (
            0.25 * (p.web_c0**2)
            + 0.5 * p.web_c0 * p.flap_lf * np.cos(beta)
            + (1.0 / 3.0) * (p.flap_lf**2)
        )
    )
    if p.ears_up:
        j_tips = 2.0 * p.web_c0 * p.ear_hw * ((p.web_c0**2) / 12.0 + (p.ear_hw**2) / 3.0)
    else:
        j_tips = 2.0 * p.web_c0 * p.ear_hw * ((p.web_c0**2) / 12.0)

    jy = j_web + j_flaps + j_tips - a_tot * (z_cm**2)
    iy_paper = sigma_kg * jy
    iy_air = (np.pi / 128.0) * RHO_AIR * p.span_b * (c**4)
    iy_eff = iy_paper + iy_air
    i_star = iy_paper / ((np.pi / 32.0) * RHO_AIR * p.span_b * (c**4))

    cm0 = CM_SAV0 * np.sin(beta)
    lam_star = (CM_AUTO + np.sqrt(CM_AUTO**2 + 4.0 * CM_DAMP * cm0)) / (2.0 * CM_DAMP)

    return TumblewingGeometry(
        eff_chord_c=c,
        ref_area_s=s_ref,
        total_flat_area=a_tot,
        aspect_ratio=p.span_b / c,
        mass_kg=mass,
        z_cm_offset=z_cm,
        jy_area_m4=jy,
        iy_paper=iy_paper,
        iy_added_air=iy_air,
        iy_eff=iy_eff,
        lugt_inertia_num=i_star,
        lambda_star_analytic=lam_star if p.flap_beta_deg > 0.0 else 0.0,
    )


def board_updraft_field(
    dx: float | np.ndarray,
    dz: float | np.ndarray,
    up_speed: float,
    p: TumblewingParams,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """
    Geschlossenes 3D-Biot-Savart-Rechteckwirbelring-Feld auf der Symmetrieebene y = 0
    vor einer um alpha_p geneigten Papp-Rampe der Höhe L_p und Breite W_p.
    """
    if up_speed <= 0.0:
        z_like = np.zeros_like(dx, dtype=float)
        return (0.0, 0.0) if np.ndim(dx) == 0 else (z_like, z_like)

    ap = np.radians(p.board_angle_deg)
    tp_x, tp_z = -np.cos(ap), np.sin(ap)
    np_x, np_z = np.sin(ap), np.cos(ap)
    ay = 0.5 * p.board_width_wp
    ah = 0.5 * p.board_height_lp
    rc2 = VORTEX_CORE**2

    xt, zt = ah * tp_x, ah * tp_z
    xb, zb = -ah * tp_x, -ah * tp_z

    rt2 = (dx - xt) ** 2 + (dz - zt) ** 2 + rc2
    rb2 = (dx - xb) ** 2 + (dz - zb) ** 2 + rc2
    ft = (2.0 * ay) / (rt2 * np.sqrt(rt2 + ay**2))
    fb = (2.0 * ay) / (rb2 * np.sqrt(rb2 + ay**2))

    ux_h = -(dz - zt) * ft + (dz - zb) * fb
    wz_h = +(dx - xt) * ft - (dx - xb) * fb

    s0 = dx * tp_x + dz * tp_z
    nu = dx * np_x + dz * np_z
    rp2 = nu**2 + ay**2 + rc2
    int_side = (
        (ah - s0) / np.sqrt(rp2 + (ah - s0) ** 2)
        + (ah + s0) / np.sqrt(rp2 + (ah + s0) ** 2)
    ) / rp2
    ux_s = 2.0 * ay * np_x * int_side
    wz_s = 2.0 * ay * np_z * int_side

    r02 = ah**2 + rc2
    norm0 = (2.0 * ah * 2.0 * ay) / (r02 * np.sqrt(r02 + ay**2)) + (
        2.0 * ay * 2.0 * ah
    ) / ((ay**2 + rc2) * np.sqrt(ay**2 + rc2 + ah**2))
    scale = (1.55 * up_speed * np.sin(ap)) / norm0

    ux = scale * (ux_h + ux_s)
    wz = scale * (wz_h + wz_s)
    if np.ndim(dx) == 0:
        return float(ux), float(wz)
    return ux, wz


def simulate_tumblewing(p: TumblewingParams, t_max: float = 5.0) -> TumblewingResult:
    """Integriert das gekoppelte Autorotations- & Wellen-Surf-ODE-System."""
    g_info = compute_geometry(p)
    c = g_info.eff_chord_c
    s_ref = g_info.ref_area_s
    m = g_info.mass_kg
    i_eff = g_info.iy_eff

    eta_w = 1.00 if p.ears_up else 0.62
    cm0 = CM_SAV0 * np.sin(np.radians(p.flap_beta_deg))

    ap = np.radians(p.board_angle_deg)
    xt_off = -0.5 * p.board_height_lp * np.cos(ap)
    zt_off = +0.5 * p.board_height_lp * np.sin(ap)

    # Ziel-Surftasche vor der oberen Pappkante (~6,8 cm vor Oberkante, ~3,2 cm darüber)
    dx_ref = -0.055
    dz_ref = 0.190
    xp_init = 0.11

    def rhs(t: float, y: np.ndarray) -> list[float]:
        x, z, th, vx, vz, om, xp = y
        if p.walk_speed_up > 0.0 and t >= 0.25:
            dx_err = (x - xp) - dx_ref
            dz_err = (z - p.board_center_zp) - dz_ref
            up_now = float(
                np.clip(
                    p.walk_speed_up + p.pilot_gain * (1.8 * dx_err - 1.2 * dz_err),
                    0.45 * p.walk_speed_up,
                    1.45 * p.walk_speed_up,
                )
            )
            uax, waz = board_updraft_field(x - xp, z - p.board_center_zp, up_now, p)
        else:
            up_now = 0.0
            uax, waz = 0.0, 0.0

        vrx = vx - float(uax)
        vrz = vz - float(waz)
        u_rel = float(np.hypot(vrx, vrz))
        vc = vrx * np.cos(th) + vrz * np.sin(th)
        vn = -vrx * np.sin(th) + vrz * np.cos(th)

        if u_rel > 1e-6:
            tx, tz = vrx / u_rel, vrz / u_rel
            nx, nz = -tz, tx
            sa, ca = -vn / u_rel, vc / u_rel
            f_lift = (
                0.5
                * RHO_AIR
                * s_ref
                * eta_w
                * (CR_GAMMA * 0.5 * om * c * u_rel + CL_TRANS * (u_rel**2) * (2.0 * sa * ca))
            )
            f_drag = (
                0.5
                * RHO_AIR
                * s_ref
                * ((CD_0 + CD_PERP * (sa**2)) * (u_rel**2) + CD_LAMBDA * 0.25 * (om**2) * (c**2))
            )
            fx = f_lift * nx - f_drag * tx
            fz = f_lift * nz - f_drag * tz - m * G_ACC
        else:
            fx, fz = 0.0, -m * G_ACC

        tau = (
            0.5 * RHO_AIR * s_ref * c * cm0 * (u_rel**2)
            - RHO_AIR * s_ref * c * CM_FLAT2 * vn * vc
            + 0.25 * RHO_AIR * s_ref * (c**2) * CM_AUTO * u_rel * om
            - 0.125 * RHO_AIR * s_ref * (c**3) * CM_DAMP * om * abs(om)
        )

        return [
            float(vx),
            float(vz),
            float(om),
            float(fx / m),
            float(fz / m),
            float(tau / i_eff),
            float(up_now),
        ]

    def hit_ground(_t: float, y: np.ndarray) -> float:
        return float(y[1])

    hit_ground.terminal = True  # type: ignore[attr-defined]
    hit_ground.direction = -1   # type: ignore[attr-defined]

    y0 = np.array([0.0, p.release_z0, 0.0, 0.0, 0.0, 0.0, xp_init], dtype=float)
    sol = solve_ivp(
        rhs,
        [0.0, t_max],
        y0,
        events=hit_ground,
        max_step=0.004,
        rtol=1e-7,
        atol=1e-9,
    )

    xp_arr = sol.y[6]
    return TumblewingResult(
        params=p,
        geom=g_info,
        t=sol.t,
        x=sol.y[0],
        z=sol.y[1],
        theta=sol.y[2],
        vx=sol.y[3],
        vz=sol.y[4],
        omega=sol.y[5],
        x_board=xp_arr,
        top_edge_x=xp_arr + xt_off,
        top_edge_z=p.board_center_zp + zt_off,
    )


def save_publication_svg(svg_path: Path) -> None:
    """Erzeugt die zweigeteilte Buch-Grafik (Raumflugbahnen z(x) + mitbewegtes Aufwindfeld) für Anhang A."""
    res_surf80 = simulate_tumblewing(TumblewingParams(grammage=80.0, walk_speed_up=1.00))
    res_surf42 = simulate_tumblewing(TumblewingParams(grammage=42.0, walk_speed_up=0.72))
    res_free80 = simulate_tumblewing(TumblewingParams(grammage=80.0, walk_speed_up=0.0))
    res_noears = simulate_tumblewing(TumblewingParams(grammage=80.0, walk_speed_up=1.00, ears_up=False))
    res_flat = simulate_tumblewing(TumblewingParams(grammage=80.0, walk_speed_up=0.0, flap_beta_deg=0.0))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.2,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.2,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.02), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # --- PLOT A: Raumflugbahnen z(x) der 5 Experiment-Varianten ---
    ax1.set_facecolor("#f8fafc")
    ax1.plot(
        res_surf80.x,
        res_surf80.z,
        color="#059669",
        lw=2.3,
        label="Kopierpapier 80 g/m² (z* = 1,25 m)",
    )
    ax1.plot(
        res_surf42.x,
        res_surf42.z,
        color="#2563eb",
        lw=2.0,
        ls="--",
        label="Dünnes Papier 42 g/m² (0,68 m/s)",
    )
    ax1.plot(
        res_free80.x,
        res_free80.z,
        color="#ea580c",
        lw=2.0,
        ls="-.",
        label="Freier Gleitflug ohne Kartonplatte (37,4°)",
    )
    ax1.plot(
        res_noears.x,
        res_noears.z,
        color="#dc2626",
        lw=1.8,
        ls=":",
        label="Ohne Seiten-Ohren (fällt aus Welle)",
    )
    ax1.plot(
        res_flat.x,
        res_flat.z,
        color="#64748b",
        lw=1.7,
        ls=(0, (3, 2)),
        label="Ohne S-Kanten (β = 0°, kein Spin)",
    )

    ax1.scatter([0.0], [1.50], color="#0f172a", s=26, zorder=6)
    ax1.set_title("A. Raumflugbahnen z(x): Endlos-Welle vs. Freiflug", fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Flugstrecke im Zimmer x [m]")
    ax1.set_ylabel("Flughöhe z [m]")
    ax1.set_xlim(-0.15, 4.90)
    ax1.set_ylim(0.0, 1.66)
    ax1.grid(True, color="#e2e8f0", lw=0.8)
    ax1.legend(loc="lower right", fontsize=6.55, framealpha=0.95, edgecolor="#cbd5e1")

    # --- PLOT B: Mitbewegtes Aufwindfeld w_z(dx, dz) vor der 52°-Pappe & Einrasten in die Surftasche ---
    p_ref = res_surf80.params
    ap = np.radians(p_ref.board_angle_deg)
    ah = 0.5 * p_ref.board_height_lp
    xt, zt = -ah * np.cos(ap), ah * np.sin(ap)
    xb, zb = ah * np.cos(ap), -ah * np.sin(ap)

    gx = np.linspace(-0.24, 0.28, 75)
    gz = np.linspace(-0.20, 0.34, 75)
    GX, GZ = np.meshgrid(gx, gz)
    UX, WZ = board_updraft_field(GX, GZ, 1.00, p_ref)

    cf = ax2.contourf(
        GX * 100.0,
        GZ * 100.0,
        WZ,
        levels=np.linspace(-0.20, 0.85, 15),
        cmap="YlGnBu",
        extend="both",
    )
    cbar = fig.colorbar(cf, ax=ax2, pad=0.02, fraction=0.048)
    cbar.set_label(r"Aufwind $w_z$ [m/s]", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.8)

    # Strömungspfeile im Labor-Luftfeld
    step_q = 9
    ax2.quiver(
        GX[::step_q, ::step_q] * 100.0,
        GZ[::step_q, ::step_q] * 100.0,
        UX[::step_q, ::step_q],
        WZ[::step_q, ::step_q],
        color="#334155",
        alpha=0.58,
        scale=7.5,
        width=0.0055,
    )

    # Schräge Papp-Platte einzeichnen (von unten-rechts nach oben-links)
    ax2.plot(
        [xb * 100.0, xt * 100.0],
        [zb * 100.0, zt * 100.0],
        color="#92400e",
        lw=4.2,
        solid_capstyle="round",
        label=r"52°-Kartonplatte ($L_p = 40$ cm)",
    )

    # Relativbahn (x - x_p, z - z_p) ab Wellenkontakt t >= 0.25 s bis zum stabilen Fixpunkt
    m_wave = res_surf80.t >= 0.25
    rel_x = (res_surf80.x[m_wave] - res_surf80.x_board[m_wave]) * 100.0
    rel_z = (res_surf80.z[m_wave] - p_ref.board_center_zp) * 100.0
    ax2.plot(rel_x, rel_z, color="#dc2626", lw=1.8, label="Einrast-Bahn (Δx, Δz)")
    ax2.scatter(
        [rel_x[-1]],
        [rel_z[-1]],
        color="#fef08a",
        edgecolor="#b91c1c",
        linewidth=1.2,
        marker="*",
        s=95,
        zorder=8,
        label="Surftasche (6,9 cm vor Kante)",
    )

    ax2.set_title(r"B. Aufwindwelle $w_z(\Delta x, \Delta z)$ & stabile Surftasche", fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Abstand Δx zur Karton-Mitte [cm]")
    ax2.set_ylabel("Höhe Δz über Karton-Mitte [cm]")
    ax2.set_xlim(-23.0, 27.0)
    ax2.set_ylim(-19.0, 33.0)
    ax2.legend(loc="lower right", fontsize=6.4, framealpha=0.94, edgecolor="#cbd5e1")

    fig.tight_layout(pad=0.82)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    print(f"SVG gespeichert unter: {svg_path}")


def print_variant_table() -> None:
    """Gibt alle physikalischen Kennwerte zur Konsistenzprüfung mit Anhang A aus."""
    variants = [
        ("1. Wellen-Surf 80 g/m² (Standard)", TumblewingParams(grammage=80.0, walk_speed_up=1.00)),
        ("2. Wellen-Surf 42 g/m² (Zeitlupe)", TumblewingParams(grammage=42.0, walk_speed_up=0.72)),
        ("3. Freier Gleitflug 80 g/m² (Up=0)", TumblewingParams(grammage=80.0, walk_speed_up=0.0)),
        ("4. Ohne Seiten-Ohren (eta_w=0,62)", TumblewingParams(grammage=80.0, walk_speed_up=1.00, ears_up=False)),
        ("5. Ohne S-Kanten (beta=0°, Up=0)", TumblewingParams(grammage=80.0, walk_speed_up=0.0, flap_beta_deg=0.0)),
    ]
    for name, p in variants:
        r = simulate_tumblewing(p)
        g = r.geom
        ml = r.t > min(2.0, 0.5 * r.t[-1])
        vxm = float(np.mean(r.vx[ml]))
        vzm = float(np.mean(r.vz[ml]))
        fm = float(np.mean(r.omega[ml]) / (2.0 * np.pi))
        zm = float(np.mean(r.z[ml]))
        ahead = float(np.mean(r.x[ml] - r.top_edge_x[ml]))
        gam = float(np.degrees(np.arctan2(-vzm, max(vxm, 1e-6))))
        print(
            f"{name:34s} | m={g.mass_kg*1e3:4.2f}g, Iy={g.iy_paper*1e6:6.4f}kg*mm², Ia={g.iy_added_air*1e6:6.4f}kg*mm², I*={g.lugt_inertia_num:4.2f} | "
            f"T={r.t[-1]:4.2f}s, x_end={r.x[-1]:4.2f}m, z_end={r.z[-1]:4.2f}m | "
            f"vx={vxm:4.2f}m/s, vz={vzm:+5.2f}m/s (gam={gam:4.1f}°), z*={zm:4.2f}m, d_top={ahead*100:+5.1f}cm, f={fm:4.2f}Hz"
        )


def run_interactive(p: TumblewingParams) -> None:
    """Startet eine interaktive Live-Animation des wirbelnden Tumblewings vor der schrägen Kartonplatte."""
    if matplotlib.get_backend().lower() == "agg":
        return
    res = simulate_tumblewing(p)
    ap = np.radians(p.board_angle_deg)
    ah = 0.5 * p.board_height_lp
    xt_off, zt_off = -ah * np.cos(ap), ah * np.sin(ap)
    xb_off, zb_off = ah * np.cos(ap), -ah * np.sin(ap)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))
    fig.suptitle("Experiment 15: Endlos-Schweber auf Luftwelle (Tumblewing)", fontweight="bold")

    ax1.plot(res.x, res.z, color="#bbf7d0", lw=2.0, label="Flugbahn z(x)")
    (trail_ln,) = ax1.plot([], [], color="#059669", lw=2.4)
    (wing_ln,) = ax1.plot([], [], color="#ea580c", lw=3.2)
    (board_ln,) = ax1.plot([], [], color="#92400e", lw=4.5, label="Schräge Kartonplatte")

    ax1.set_xlim(-0.25, max(2.2, float(res.x.max()) + 0.35))
    ax1.set_ylim(0.0, 1.70)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("Raumstrecke x [m]")
    ax1.set_ylabel("Flughöhe z [m]")
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="lower right")

    ax2.plot(res.t, res.z, color="#059669", lw=2.1, label="Flughöhe z(t) [m]")
    ax2.plot(res.t, res.omega / (2.0 * np.pi * 4.0), color="#2563eb", lw=1.8, ls="--", label="Drehfrequenz f(t) / 4 Hz")
    (cursor_ln,) = ax2.plot([0, 0], [0, 1.7], color="#dc2626", lw=1.4)
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("z [m] bzw. f / 4 Hz")
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="lower right")

    step = max(1, len(res.t) // 160)
    frames = list(range(0, len(res.t), step)) + [len(res.t) - 1]
    half_c = 0.5 * res.geom.eff_chord_c * 2.2  # leicht vergrößert für Sichtbarkeit im 5-m-Raum

    def update(idx: int):
        trail_ln.set_data(res.x[: idx + 1], res.z[: idx + 1])
        cx, cz, th = res.x[idx], res.z[idx], res.theta[idx]
        wing_ln.set_data(
            [cx - half_c * np.cos(th), cx + half_c * np.cos(th)],
            [cz - half_c * np.sin(th), cz + half_c * np.sin(th)],
        )
        if p.walk_speed_up > 0.0:
            xp = res.x_board[idx]
            zp = p.board_center_zp
            board_ln.set_data([xp + xb_off, xp + xt_off], [zp + zb_off, zp + zt_off])
        cursor_ln.set_xdata([res.t[idx], res.t[idx]])
        return trail_ln, wing_ln, board_ln, cursor_ln

    _anim = FuncAnimation(fig, update, frames=frames, interval=25, blit=True, repeat=True)
    fig.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Autorotations- und Aufwindwellen-Simulation des Papier-Tumblewings")
    parser.add_argument("--grammage", type=float, default=80.0, help="Papier-Flächengewicht [g/m²] (z. B. 80 oder 42)")
    parser.add_argument("--walk-speed", type=float, default=1.00, help="Gehtempo U_p der Kartonplatte [m/s] (0 = Freiflug)")
    parser.add_argument("--flap-angle", type=float, default=60.0, help="S-Kanten-Knickwinkel beta [Grad] (0 = platt)")
    parser.add_argument("--board-angle", type=float, default=52.0, help="Neigungswinkel alpha_p der Kartonplatte [Grad]")
    parser.add_argument("--no-ears", action="store_true", help="Seiten-Ohren flach aufklappen (3D-Randverlust)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Buch-Grafik unter assets/svg/student/")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_publication_svg(repo_root / "assets" / "svg" / "student" / "tumblewing_sim.svg")
        print_variant_table()
        return

    params = TumblewingParams(
        grammage=args.grammage,
        walk_speed_up=args.walk_speed,
        flap_beta_deg=args.flap_angle,
        board_angle_deg=args.board_angle,
        ears_up=not args.no_ears,
    )
    res = simulate_tumblewing(params)
    ml = res.t > min(2.0, 0.5 * res.t[-1])
    vxm = float(np.mean(res.vx[ml]))
    vzm = float(np.mean(res.vz[ml]))
    vsink = max(0.0, -vzm)
    gam_deg = float(np.degrees(np.arctan2(vsink, max(vxm, 1e-6))))
    print(
        f"m = {res.geom.mass_kg*1e3:.2f} g | I_y = {res.geom.iy_paper*1e6:.4f} kg*mm² (I* = {res.geom.lugt_inertia_num:.2f}) | "
        f"Flugzeit T = {res.t[-1]:.2f} s | Strecke x = {res.x[-1]:.2f} m | Endhöhe z = {res.z[-1]:.2f} m | "
        f"v_sink = {vsink:.2f} m/s | Gleitwinkel gamma = {gam_deg:.1f}° | "
        f"Spin f = {np.mean(res.omega[ml])/(2*np.pi):.2f} Hz"
    )
    run_interactive(params)


if __name__ == "__main__":
    main()