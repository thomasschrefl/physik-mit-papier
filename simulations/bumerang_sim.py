#!/usr/bin/env python3
"""
bumerang_sim.py — Simulation zu Experiment Nr. 14: Wohnzimmer-Papierbumerang

Modelliert die gekoppelte 3D-Schwerpunkts- und Kreiselpräzessions-Dynamik eines
dreiblättrigen (C3-symmetrischen) Tonkarton-Bumerangs mittels Blattelement-Aerodynamik:
  - Exakte analytische Fläche A und Hauptträgheitsmomente I3 = 2*I1 = 2*I2 des 120°-Sterns,
  - Vorwärts-rückwärts-symmetrische Profilwölbung (C_L0 > 0 unabhängig vom Drehsinn ->
    identische Vorlage für Rechts- und Linkshänder!),
  - Asymmetrische Anströmung u_perp(r, psi) = omega*r + v_par*cos(psi) -> Roll-Kippmoment
    tau_d1 -> azimutale Kreiselpräzession Omega_p = v / R_p (Rückkehrkreis),
  - Konische V-Stellung ("Schüssel-Trick", gamma_d > 0) -> Nickmoment tau_u ->
    Aufrichten der Rotorebene ("Lay-down") in den flachen Helikopter-Schwebeflug.

Aufruf:
  pixi run sim-bumerang
  pixi run python simulations/bumerang_sim.py --hand left --tilt 18
  pixi run python simulations/bumerang_sim.py --tip-mass 0.18
  pixi run python simulations/bumerang_sim.py --save-svg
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
class BoomerangParams:
    radius_r: float = 0.085        # Flügelradius R vom Zentrum bis Außenkante [m] (8,5 cm)
    chord_c: float = 0.028         # Flügelbreite c [m] (2,8 cm)
    grammage: float = 250.0        # Flächengewicht Kartonbogen Anhang B2 sigma_P [g/m²] (250 g/m²)
    tip_mass_g: float = 0.0        # Zusatzmasse je Flügelspitze (Klebeband-Booster) [g]
    cl0: float = 0.25              # 3D-Nullauftriebsbeiwert der Längswölbung (f/c ≈ 5–6 %) [-]
    cd0: float = 0.046             # Profilwiderstandsbeiwert bei Re ~ 1,1e4 [-]
    dihedral_deg: float = 4.2      # Konische V-Stellung gamma_d ("Schüssel-Trick", +5 mm) [Grad]
    launch_height: float = 1.50    # Abwurfhöhe z0 [m]
    launch_speed: float = 6.00     # Abwurfgeschwindigkeit v0 [m/s]
    spin_hz: float = 12.0          # Start-Drehfrequenz f0 [Hz]
    tilt_deg: float = 18.0         # Auswärtsneigung theta0 aus der Senkrechten ("1 Uhr") [Grad]
    climb_deg: float = 8.0         # Anfänglicher Steigwinkel gamma0 [Grad]
    mode: str = "right"            # "right", "left", "frisbee", "flat"


@dataclass
class BoomerangInertia:
    area_m2: float
    blade_ref_area: float
    aspect_blade: float
    mass_kg: float
    i3_kgm2: float
    i12_kgm2: float
    r_gyr: float
    hess_radius_m: float


@dataclass
class BoomerangFlightResult:
    params: BoomerangParams
    inertia: BoomerangInertia
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    vz: np.ndarray
    speed: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    nz: np.ndarray
    tilt_from_vert_deg: np.ndarray
    omega: np.ndarray
    return_idx: int


def compute_inertia(p: BoomerangParams) -> BoomerangInertia:
    """Exakte Fläche und axiales Trägheitsmoment I3 der C3-symmetrischen Drei-Flügel-Kontur."""
    w = 0.5 * p.chord_c
    rc = p.radius_r - w
    s0 = w / np.sqrt(3.0)
    sigma_kg = p.grammage * 1e-3

    # Exakte Zerlegung eines 120°-Sektors in Nabendreieck (0..s0), Rechteck (s0..rc) und Halbkreis (rc)
    area_1 = np.sqrt(3.0) * (s0**2) + 2.0 * w * (rc - s0) + 0.5 * np.pi * (w**2)
    area_tot = 3.0 * area_1

    i_reg1 = np.sqrt(3.0) * (s0**4)
    i_reg2 = (2.0 * w / 3.0) * (rc**3 - s0**3) + (2.0 * (w**3) / 3.0) * (rc - s0)
    i_reg3 = 0.5 * np.pi * (rc**2) * (w**2) + (4.0 / 3.0) * rc * (w**3) + 0.25 * np.pi * (w**4)
    i3_area = 3.0 * (i_reg1 + i_reg2 + i_reg3)

    m_tip = p.tip_mass_g * 1e-3
    r_tip_cg = p.radius_r - 0.010  # Schwerpunkt der Booster-Zone (r = 7,5 cm)

    mass = sigma_kg * area_tot + 3.0 * m_tip
    i3 = sigma_kg * i3_area + 3.0 * m_tip * (r_tip_cg**2)
    i12 = 0.5 * i3  # Exakt für jede ebene C3-symmetrische Scheibe!
    r_gyr = np.sqrt(i3 / mass)

    s_b = 3.0 * p.chord_c * p.radius_r
    aspect_b = p.radius_r / p.chord_c
    rho_air = 1.204
    cl_eff = 0.0 if p.mode == "flat" else p.cl0
    hess_r = (
        6.0 * i3 / (rho_air * s_b * cl_eff * (p.radius_r**2))
        if cl_eff > 1e-4
        else float("inf")
    )

    return BoomerangInertia(
        area_m2=area_tot,
        blade_ref_area=s_b,
        aspect_blade=aspect_b,
        mass_kg=mass,
        i3_kgm2=i3,
        i12_kgm2=i12,
        r_gyr=r_gyr,
        hess_radius_m=hess_r,
    )


def simulate_boomerang(p: BoomerangParams, t_max: float = 3.5) -> BoomerangFlightResult:
    """Integriert die 3D-Blattelement- und Kreiselpräzessions-Gleichungen bis Bodenkontakt."""
    iner = compute_inertia(p)
    rho_air = 1.204
    g_acc = 9.81

    cl0 = 0.0 if p.mode == "flat" else p.cl0
    gam_d = 0.0 if p.mode == "flat" else np.radians(p.dihedral_deg)
    a_3d = 2.70  # 3D-Auftriebsanstieg eines Flügels kleiner Streckung (R/c = 3,04)
    k_ind = 1.0 / (np.pi * 0.78 * iner.aspect_blade)

    th = np.radians(p.tilt_deg)
    gam = np.radians(p.climb_deg)

    if p.mode == "left":
        # Linkshänder: gewölbte Bauchseite (+n) zeigt nach RECHTS (-y) zum Gesicht, Neigung "11 Uhr"
        n0 = np.array([0.0, -np.cos(th), np.sin(th)])
        om0 = -2.0 * np.pi * p.spin_hz  # Oberkante dreht vorwärts (+x) -> L = I3*om*n zeigt nach +y
    elif p.mode == "frisbee":
        # Waagerechter Frisbee-Abwurf: Bauchseite zeigt senkrecht nach OBEN (+z)
        n0 = np.array([0.0, 0.0, 1.0])
        om0 = -2.0 * np.pi * p.spin_hz
    else:
        # Rechtshänder Standard / Flat: Bauchseite (+n) zeigt nach LINKS (+y) zum Gesicht ("1 Uhr")
        n0 = np.array([0.0, np.cos(th), np.sin(th)])
        om0 = +2.0 * np.pi * p.spin_hz

    v_init = np.array([p.launch_speed * np.cos(gam), 0.0, p.launch_speed * np.sin(gam)])

    # Zyklusgemitteltes Blattelement-Quadraturgitter (r, psi) über 3 symmetrische 120°-Flügel (Mittelpunktsregel)
    nr, npsi = 16, 24
    r_edges = np.linspace(0.15 * p.radius_r, p.radius_r, nr + 1)
    r_grid = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr = float(r_edges[1] - r_edges[0])
    psi_grid = np.linspace(0.0, 2.0 * np.pi, npsi, endpoint=False)
    rg, pg = np.meshgrid(r_grid, psi_grid, indexing="ij")

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        vel = y[3:6]
        n = y[6:9]
        n_norm = float(np.linalg.norm(n))
        n = n / max(n_norm, 1e-9)
        om = float(y[9])

        vn = float(np.dot(vel, n))
        vp_vec = vel - vn * n
        vp = float(np.linalg.norm(vp_vec))
        if vp > 1e-5:
            d1 = vp_vec / vp
        else:
            ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            d1 = ref - float(np.dot(ref, n)) * n
            d1 = d1 / float(np.linalg.norm(d1))
        # Rechtshändiges Scheiben-Dreibein (u_up, d1, n) mit u_up x d1 = n
        u_up = np.cross(d1, n)

        u_perp = om * rg + vp * np.cos(pg)
        vn_loc = vn * np.cos(gam_d) - vp * np.sin(pg) * np.sin(gam_d)
        u_rel = np.hypot(u_perp, vn_loc) + 1e-6

        alpha_in = -np.arctan2(vn_loc, np.abs(u_perp) + 1e-5)
        cl_loc = 0.92 * np.tanh((cl0 + a_3d * alpha_in) / 0.92)
        cd_loc = p.cd0 + k_ind * (cl_loc**2) + 1.10 * (np.sin(alpha_in) ** 2)

        q_da = 0.5 * rho_air * (u_rel**2) * p.chord_c * dr * (3.0 / npsi)
        df_n = q_da * (cl_loc * (np.abs(u_perp) / u_rel) - cd_loc * (vn_loc / u_rel))
        df_psi = -q_da * (
            cd_loc * (u_perp / u_rel) + cl_loc * (vn_loc / u_rel) * np.sign(u_perp)
        )

        f_n = float(np.sum(df_n)) * np.cos(gam_d)
        f_u = float(np.sum(df_psi * (-np.sin(pg)) - df_n * np.sin(gam_d) * np.cos(pg)))
        f_d1 = float(np.sum(df_psi * np.cos(pg) - df_n * np.sin(gam_d) * np.sin(pg)))
        f_vec = f_u * u_up + f_d1 * d1 + f_n * n + np.array([0.0, 0.0, -iner.mass_kg * g_acc])

        # Kippmoment tau_d1 (oben schneller als unten) & Aufrichtmoment tau_u (V-Stellung gamma_d)
        tau_u = float(np.sum(rg * np.sin(pg) * df_n))
        tau_d1 = float(np.sum(-rg * np.cos(pg) * df_n))
        tau_n = float(np.sum(rg * df_psi))
        tau_perp = tau_u * u_up + tau_d1 * d1

        # Kreiselgleichung in Leitlinien-Näherung (|L| = I3*|om| >> I1*|Omega_p|): dL/dt = I3*om*(dn/dt) = tau_perp
        dn_dt = tau_perp / (iner.i3_kgm2 * om) if abs(om) > 1.0 else np.zeros(3)
        dom_dt = tau_n / iner.i3_kgm2

        return [
            float(vel[0]),
            float(vel[1]),
            float(vel[2]),
            float(f_vec[0] / iner.mass_kg),
            float(f_vec[1] / iner.mass_kg),
            float(f_vec[2] / iner.mass_kg),
            float(dn_dt[0]),
            float(dn_dt[1]),
            float(dn_dt[2]),
            float(dom_dt),
        ]

    def hit_ground(_t: float, y: np.ndarray) -> float:
        return float(y[2])

    hit_ground.terminal = True  # type: ignore[attr-defined]
    hit_ground.direction = -1   # type: ignore[attr-defined]

    y0 = np.concatenate([[0.0, 0.0, p.launch_height], v_init, n0, [om0]])
    sol = solve_ivp(
        rhs,
        [0.0, t_max],
        y0,
        events=hit_ground,
        max_step=0.006,
        rtol=1e-7,
        atol=1e-9,
    )

    t = sol.t
    x, y_pos, z = sol.y[0], sol.y[1], sol.y[2]
    vx, vy, vz = sol.y[3], sol.y[4], sol.y[5]
    nx, ny, nz = sol.y[6], sol.y[7], sol.y[8]
    omega = sol.y[9]
    speed = np.sqrt(vx**2 + vy**2 + vz**2)
    tilt_from_vert = np.degrees(np.arcsin(np.clip(np.abs(nz), 0.0, 1.0)))

    mask = t > 0.65
    if np.any(mask):
        cand = np.where(mask)[0]
        ret_idx = int(cand[int(np.argmin(np.hypot(x[cand], y_pos[cand])))])
    else:
        ret_idx = len(t) - 1

    return BoomerangFlightResult(
        params=p,
        inertia=iner,
        t=t,
        x=x,
        y=y_pos,
        z=z,
        vx=vx,
        vy=vy,
        vz=vz,
        speed=speed,
        nx=nx,
        ny=ny,
        nz=nz,
        tilt_from_vert_deg=tilt_from_vert,
        omega=omega,
        return_idx=ret_idx,
    )


def save_publication_svg(svg_path: Path) -> None:
    """Erzeugt die zweigeteilte Buch-Grafik (Draufsicht y(x) + Höhe/Aufrichten über t) für Anhang A."""
    res_r = simulate_boomerang(BoomerangParams(mode="right"))
    res_l = simulate_boomerang(BoomerangParams(mode="left"))
    res_boost = simulate_boomerang(
        BoomerangParams(mode="right", tip_mass_g=0.18)
    )
    res_flat = simulate_boomerang(BoomerangParams(mode="flat"))
    res_fris = simulate_boomerang(BoomerangParams(mode="frisbee"))
    res_nodih = simulate_boomerang(BoomerangParams(mode="right", dihedral_deg=0.0))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.3,
            "axes.titlesize": 9.1,
            "axes.labelsize": 8.3,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.00), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # --- PLOT A: Draufsicht y(x) der 3D-Flugkreise (x nach rechts = Wurfrichtung, +y nach oben = links!) ---
    ax1.set_facecolor("#f8fafc")
    # Nur bis Rückkehr-/Fangphase bzw. Aufprall klar darstellen:
    i_r = int(np.searchsorted(res_r.t, 1.55))
    i_l = int(np.searchsorted(res_l.t, 1.55))
    i_b = int(np.searchsorted(res_boost.t, 2.05))

    ax1.plot(
        res_r.x[:i_r],
        res_r.y[:i_r],
        color="#059669",
        lw=2.3,
        label="Rechtshänder 1 Uhr (Linkskreis)",
    )
    ax1.plot(
        res_l.x[:i_l],
        res_l.y[:i_l],
        color="#2563eb",
        lw=2.0,
        ls="--",
        label="Linkshänder 11 Uhr (Rechtskreis)",
    )
    ax1.plot(
        res_boost.x[:i_b],
        res_boost.y[:i_b],
        color="#ea580c",
        lw=2.0,
        ls="-.",
        label="Spitzen-Booster (+3×0,18 g)",
    )
    ax1.plot(
        res_flat.x,
        res_flat.y,
        color="#64748b",
        lw=1.7,
        ls=":",
        label="Ohne Wölbung (fliegt weg)",
    )

    # Startpunkt und Fangzone markieren
    ax1.scatter([0.0], [0.0], color="#0f172a", s=30, zorder=6)
    ax1.scatter(
        [res_r.x[res_r.return_idx]],
        [res_r.y[res_r.return_idx]],
        color="#059669",
        marker="*",
        s=58,
        zorder=6,
    )
    ax1.scatter(
        [res_l.x[res_l.return_idx]],
        [res_l.y[res_l.return_idx]],
        color="#2563eb",
        marker="*",
        s=50,
        zorder=6,
    )
    ax1.annotate(
        "Abwurf & Fang",
        xy=(0.0, 0.0),
        xytext=(-0.87, -0.58),
        fontsize=7.3,
        fontweight="bold",
        color="#0f172a",
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.0},
    )

    ax1.set_title("A. Draufsicht y(x): Rückkehrkreise im Zimmer", fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Wurfrichtung x [m]")
    ax1.set_ylabel("Seitliche Ablage y [m] (+ links / − rechts)")
    ax1.set_xlim(-0.92, 2.95)
    ax1.set_ylim(-1.78, 2.88)
    ax1.axhline(0.0, color="#cbd5e1", lw=0.8, ls=":")
    ax1.axvline(0.0, color="#cbd5e1", lw=0.8, ls=":")
    ax1.grid(True, color="#e2e8f0", lw=0.8)
    ax1.legend(loc="lower right", fontsize=6.7, framealpha=0.95, edgecolor="#cbd5e1")

    # --- PLOT B: Flughöhe z(t) & Helikopter-Aufrichtwinkel theta(t) ---
    ax2.set_facecolor("#f8fafc")
    ln1 = ax2.plot(
        res_r.t,
        res_r.z,
        color="#059669",
        lw=2.2,
        label="Höhe z(t): Standard (Schwebeflug)",
    )
    z_fris_str = f"{res_fris.z.max():.2f}".replace(".", ",")
    ln2 = ax2.plot(
        res_fris.t,
        res_fris.z,
        color="#dc2626",
        lw=1.9,
        ls="-.",
        label=rf"Höhe $z(t)$: Frisbee-Wurf ($z_{{\max}}={z_fris_str}$ m!)",
    )
    ax2.scatter(
        [res_r.t[res_r.return_idx]],
        [res_r.z[res_r.return_idx]],
        color="#059669",
        marker="*",
        s=58,
        zorder=6,
    )

    ax2.set_title("B. Flughöhe z(t) & Helikopter-Aufrichten θ(t)", fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Flugzeit t [s]")
    ax2.set_ylabel("Flughöhe z [m]", color="#059669")
    ax2.tick_params(axis="y", labelcolor="#059669")
    ax2.set_xlim(0.0, 2.72)
    ax2.set_ylim(0.0, 2.82)
    ax2.grid(True, color="#e2e8f0", lw=0.8)

    ax2b = ax2.twinx()
    ln3 = ax2b.plot(
        res_r.t,
        res_r.tilt_from_vert_deg,
        color="#2563eb",
        lw=1.9,
        ls="--",
        label="Neigung θ(t) mit Schüssel-Trick (4,2°)",
    )
    ln4 = ax2b.plot(
        res_nodih.t,
        res_nodih.tilt_from_vert_deg,
        color="#94a3b8",
        lw=1.5,
        ls=":",
        label="Neigung θ(t) ohne V-Stellung (0°)",
    )
    ax2b.set_ylabel("Neigung θ aus Senkrechter [°]", color="#2563eb")
    ax2b.tick_params(axis="y", labelcolor="#2563eb")
    ax2b.set_ylim(0.0, 118.0)

    lines = ln1 + ln2 + ln3 + ln4
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper right", fontsize=6.45, framealpha=0.95, edgecolor="#cbd5e1")

    fig.tight_layout(pad=0.85)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    print(f"SVG gespeichert unter: {svg_path}")


def print_variant_table() -> None:
    """Gibt alle numerischen Kennwerte für die Konsistenzprüfung mit Anhang A aus."""
    variants = [
        ("1. Rechtshänder Standard (1 Uhr)", BoomerangParams(mode="right")),
        ("2. Linkshänder Spiegelwurf (11 Uhr)", BoomerangParams(mode="left")),
        ("3. Spitzen-Booster (+3x0,18 g)", BoomerangParams(mode="right", tip_mass_g=0.18)),
        ("4. Frisbee-Fehlwurf (theta0=90°)", BoomerangParams(mode="frisbee")),
        ("5. Ungewölbte Scheibe (CL0=0)", BoomerangParams(mode="flat")),
    ]
    for name, p in variants:
        r = simulate_boomerang(p)
        g = r.inertia
        ri = r.return_idx
        print(
            f"{name:36s} | A={g.area_m2*1e4:5.2f}cm², m={g.mass_kg*1e3:4.2f}g, I3={g.i3_kgm2*1e6:4.2f}kg*mm², "
            f"rg={g.r_gyr*100:4.2f}cm, Rp_Hess={g.hess_radius_m:4.2f}m | "
            f"x_max={r.x.max():4.2f}m, y_ext={r.y[np.argmax(np.abs(r.y))]:+5.2f}m, z_max={r.z.max():4.2f}m | "
            f"ret@{r.t[ri]:4.2f}s: ({r.x[ri]:+4.2f},{r.y[ri]:+4.2f},z={r.z[ri]:4.2f}m, th={r.tilt_from_vert_deg[ri]:4.1f}°, f={abs(r.omega[ri])/(2*np.pi):4.1f}Hz) | "
            f"T_end={r.t[-1]:4.2f}s (th_end={r.tilt_from_vert_deg[-1]:4.1f}°)"
        )


def run_interactive(p: BoomerangParams) -> None:
    """Startet eine interaktive 2-Panel-Live-Animation (Draufsicht + Höhenverlauf)."""
    if matplotlib.get_backend().lower() == "agg":
        return
    res = simulate_boomerang(p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    fig.suptitle("Experiment 14: Wohnzimmer-Papierbumerang (3D-Kreiselpräzession)", fontweight="bold")

    ax1.plot(res.x, res.y, color="#bbf7d0", lw=2.0, label="Gesamtbahn y(x)")
    (trail_xy,) = ax1.plot([], [], color="#059669", lw=2.5, label="Aktueller Flug")
    (boom_xy,) = ax1.plot([], [], "o", color="#ea580c", markersize=10)
    ax1.scatter([0.0], [0.0], color="#0f172a", s=35, label="Abwurfpunkt")

    pad = 0.35
    ax1.set_xlim(min(-0.6, float(res.x.min()) - pad), max(2.2, float(res.x.max()) + pad))
    ax1.set_ylim(min(-1.8, float(res.y.min()) - pad), max(1.8, float(res.y.max()) + pad))
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("Wurfrichtung x [m]")
    ax1.set_ylabel("Seitliche Ablage y [m]")
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="upper right")

    ax2.plot(res.t, res.z, color="#059669", lw=2.1, label="Flughöhe z(t) [m]")
    ax2.plot(res.t, res.tilt_from_vert_deg / 45.0, color="#2563eb", lw=1.9, ls="--", label="Neigung θ(t) / 45° [-]")
    (cursor_t,) = ax2.plot([0, 0], [0, max(2.5, float(res.z.max()) + 0.2)], color="#dc2626", lw=1.4)
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("z [m] bzw. θ / 45°")
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="upper right")

    step = max(1, len(res.t) // 140)
    frames = list(range(0, len(res.t), step)) + [len(res.t) - 1]

    def update(idx: int):
        trail_xy.set_data(res.x[: idx + 1], res.y[: idx + 1])
        boom_xy.set_data([res.x[idx]], [res.y[idx]])
        cursor_t.set_xdata([res.t[idx], res.t[idx]])
        return trail_xy, boom_xy, cursor_t

    _anim = FuncAnimation(fig, update, frames=frames, interval=25, blit=True, repeat=True)
    fig.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="3D-Flugsimulation des Wohnzimmer-Papierbumerangs")
    parser.add_argument(
        "--hand",
        choices=["right", "left", "frisbee", "flat"],
        default="right",
        help="Wurfmodus: right (1 Uhr), left (11 Uhr), frisbee (90° flach), flat (ohne Wölbung)",
    )
    parser.add_argument("--speed", type=float, default=6.00, help="Abwurfgeschwindigkeit v0 [m/s]")
    parser.add_argument("--spin", type=float, default=12.0, help="Start-Drehfrequenz f0 [Hz]")
    parser.add_argument("--tilt", type=float, default=18.0, help="Auswärtsneigung theta0 aus Senkrechter [Grad]")
    parser.add_argument("--dihedral", type=float, default=4.2, help="V-Stellung gamma_d ('Schüssel-Trick') [Grad]")
    parser.add_argument("--tip-mass", type=float, default=0.0, help="Zusatzmasse je Spitze [g] (z. B. 0.18)")
    parser.add_argument("--grammage", type=float, default=250.0, help="Flächengewicht Karton [g/m²] (Standard: 250)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Buch-Grafik unter assets/svg/student/")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_publication_svg(repo_root / "assets" / "svg" / "student" / "bumerang_sim.svg")
        print_variant_table()
        return

    params = BoomerangParams(
        mode=args.hand,
        launch_speed=args.speed,
        spin_hz=args.spin,
        tilt_deg=args.tilt,
        dihedral_deg=args.dihedral,
        tip_mass_g=args.tip_mass,
        grammage=args.grammage,
    )
    res = simulate_boomerang(params)
    ri = res.return_idx
    print(
        f"Modus = {params.mode} | m = {res.inertia.mass_kg*1e3:.2f} g | I3 = {res.inertia.i3_kgm2*1e6:.2f} kg*mm² | "
        f"Max. Ausflug (x={res.x.max():.2f} m, y={res.y[np.argmax(np.abs(res.y))]:+.2f} m) | "
        f"Rückkehr bei t = {res.t[ri]:.2f} s: (x={res.x[ri]:+.2f} m, y={res.y[ri]:+.2f} m, z={res.z[ri]:.2f} m, "
        f"Neigung θ={res.tilt_from_vert_deg[ri]:.1f}°)"
    )
    run_interactive(params)


if __name__ == "__main__":
    main()
