#!/usr/bin/env python3
"""
papier_wurm_sim.py — Simulation zu Experiment Nr. 19: Lebendiger Papier-Wurm (Hygro-Bimetall)

Modelliert die gekoppelte Feuchtesorptions-, Timoshenko-Bilayer- und Kontakt-Elastika-Dynamik
eines einseitig mit BOPP-Klebeband kaschierten Papierstreifens (L = 100,0 mm, b = 14,0 mm):
  - Orthotrope Hygroexpansion des Zellulose-Fasergefüges in Hauptachsen (MD parallel, CD quer):
      eps_ss(alpha) = (beta_par * cos²(alpha) + beta_perp * sin²(alpha)) * Delta_c
      eps_sw(alpha) = 0.5 * (beta_perp - beta_par) * sin(2 * alpha) * Delta_c
  - Exakte Timoshenko-Bilayer-Mechanik (1925) für Eigenkrümmung kappa_s(alpha, Delta_c),
    Verbund-Biegesteifigkeit B(alpha, Delta_c) und chirale Torsion tau_s(alpha, Delta_c)
    (inkl. 3D-Helix-Radius R_helix und Ganghöhe P_helix für die 45°-Korkenzieher-Schlange),
  - Gekoppelter Dampfgrenzschicht- (Clausius-Clapeyron / Magnus-Tetens) und Fourierscher
    Dicken-Diffusionsprozess für die orts- und zeitabhängige Feuchtebeladung Delta_c(s, t)
    auf dem feuchten Tuch (RH = 95 %) und beim anschließenden Trocknen am Tisch (RH = 40 %),
  - Nichtlineare Euler-Bernoulli-Kontakt-Elastika mit einseitiger Bodenbedingung z(s) >= 0
    und exakter Ablöse-Grenze l(t) = sqrt(2 * B * kappa_s / q) bzw. kappa_pt = q * L² / (8 * B).

Aufruf:
  pixi run sim-papier-wurm
  pixi run python simulations/papier_wurm_sim.py --angle 90 --temp 20
  pixi run python simulations/papier_wurm_sim.py --angle 90 --temp 45
  pixi run python simulations/papier_wurm_sim.py --angle 0
  pixi run python simulations/papier_wurm_sim.py --angle 45
  pixi run python simulations/papier_wurm_sim.py --mode s-wave
  pixi run python simulations/papier_wurm_sim.py --paper cardstock
  pixi run python simulations/papier_wurm_sim.py --save-svg
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-physik")

import matplotlib
import numpy as np

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

G_ACC = 9.81


@dataclass
class WormParams:
    length_m: float = 0.100            # Streifenlänge L [m] (100,0 mm = 10,0 cm)
    width_m: float = 0.014             # Streifenbreite b [m] (14,0 mm = 1,4 cm)
    cut_angle_deg: float = 90.0        # Winkel alpha zur Faserrichtung MD [Grad] (90°=quer/CD, 0°=längs/MD, 45°=Helix)
    temp_c: float = 20.0               # Temperatur des feuchten Tuchs T [°C] (20 °C Standard, 45 °C Warm-Turbo)
    paper_type: str = "copy"           # "copy" (80 g/m²) oder "cardstock" (160 g/m²)
    mode: str = "normal"               # "normal" (Band oben), "s-wave" (vorn oben, hinten unten), "both-taped"
    grammage_p: float = 80.0           # Flächengewicht Papier sigma_1 [g/m²]
    h1_um: float = 105.0               # Papierdicke h_1 [µm]
    grammage_t: float = 48.0           # Flächengewicht BOPP-Klebeband sigma_2 [g/m²]
    h2_um: float = 50.0                # Klebebanddicke h_2 [µm]
    e_par_dry_gpa: float = 5.4         # Trockener E-Modul Papier längs (MD, alpha=0°) [GPa]
    e_perp_dry_gpa: float = 2.2        # Trockener E-Modul Papier quer (CD, alpha=90°) [GPa]
    e_tape_gpa: float = 1.6            # E-Modul BOPP-Klebeband E_2 [GPa]
    softening_gamma: float = 2.5       # Feuchte-Erweichung E_1(dc) = E_1,0 * (1 - gamma_E * dc) [-]
    beta_par: float = 0.008            # Hygroexpansionskoeffizient längs zur Faser (MD) [-]
    beta_perp: float = 0.095           # Hygroexpansionskoeffizient quer zur Faser (CD) [-]
    rh_wet: float = 0.95               # Relative Luftfeuchte unmittelbar am feuchten Tuch [-]
    rh_room: float = 0.40              # Relative Raumluftfeuchte am trockenen Tisch [-]
    sorp_slope_alpha: float = 0.185    # Sorptionsanstieg dc_eq / d(RH) im Bereich 40..95 % RH [-]
    delta0_mm: float = 0.09            # Mikro-Rauigkeitsspalt Papier-auf-feuchtem-Tuch (R_a ~ 90 µm) [mm]
    delta_dry_mm: float = 0.62         # Konvektive Blasius-Dampfgrenzschicht am schmalen 14-mm-Streifen [mm]
    dm_ref_m2s: float = 2.6e-9         # Transversale Feuchtediffusivität im Papier bei 20 °C [m²/s]
    t_transfer_s: float = 10.0         # Zeitpunkt des Umsetzens vom feuchten Tuch auf den trockenen Tisch [s]


def make_worm_preset(
    paper_type: str = "copy",
    cut_angle_deg: float = 90.0,
    temp_c: float = 20.0,
    mode: str = "normal",
    t_transfer_s: float = 10.0,
) -> WormParams:
    """Erzeugt konsistente Material- und Geometrieparameter für alle Experiment-Varianten."""
    if paper_type == "cardstock":
        return WormParams(
            paper_type="cardstock",
            cut_angle_deg=cut_angle_deg,
            temp_c=temp_c,
            mode=mode,
            grammage_p=160.0,
            h1_um=205.0,
            e_par_dry_gpa=6.0,
            e_perp_dry_gpa=2.5,
            t_transfer_s=t_transfer_s,
        )
    return WormParams(
        paper_type="copy",
        cut_angle_deg=cut_angle_deg,
        temp_c=temp_c,
        mode=mode,
        t_transfer_s=t_transfer_s,
    )


def sat_vapor_density_kgm3(temp_c: float) -> float:
    """Sättigungsdampfdichte rho_{v,sat}(T) [kg/m³] von Wasser nach Magnus-Tetens & idealem Gasgesetz."""
    p_sat_pa = 610.94 * np.exp(17.625 * temp_c / (temp_c + 243.04))
    r_v = 461.52  # Spezifische Gaskonstante Wasserdampf [J/(kg*K)]
    return float(p_sat_pa / (r_v * (temp_c + 273.15)))


def air_vapor_diffusivity_m2s(temp_c: float) -> float:
    """Binäre Wasserdampf-Diffusivität in Luft D_v(T) [m²/s] nach Schirmer."""
    return float(2.16e-5 * ((temp_c + 273.15) / 273.15) ** 1.81)


def paper_moisture_diffusivity_m2s(p: WormParams) -> float:
    """Temperaturabhängige effektive Feuchtediffusivität D_m(T) durch die Papierdicke h_1 [m²/s]."""
    t_k = p.temp_c + 273.15
    t_ref = 293.15
    e_act_r = 2450.0  # Effektive Aktivierungsenergie E_a / R [K] für gebundenes Wasser / Porendampf
    return float(p.dm_ref_m2s * np.exp(e_act_r * (1.0 / t_ref - 1.0 / t_k)))


def paper_young_modulus_pa(p: WormParams, alpha_rad: float, dc: np.ndarray | float) -> np.ndarray | float:
    """Orthotroper E-Modul E_1(alpha, Delta_c) [Pa] der Papierschicht unter Schnittwinkel alpha zur Faser (MD)."""
    soft = np.clip(1.0 - p.softening_gamma * np.maximum(0.0, dc), 0.35, 1.0)
    e1 = p.e_par_dry_gpa * 1e9 * soft
    e2 = p.e_perp_dry_gpa * 1e9 * soft
    nu12 = 0.28
    # Harmonischer Schubmodul-Schätzwert nach Huber/ Baum für orthotropes Papier (G_12 ~ 0.38 * sqrt(E_1 * E_2))
    g12 = 0.38 * np.sqrt(e1 * e2)
    c2 = np.cos(alpha_rad) ** 2
    s2 = np.sin(alpha_rad) ** 2
    inv_e = (c2**2) / e1 + (s2**2) / e2 + (1.0 / g12 - 2.0 * nu12 / e1) * s2 * c2
    return 1.0 / inv_e


def timoshenko_bilayer_state(
    p: WormParams,
    dc: np.ndarray | float,
    alpha_deg: float | None = None,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """
    Berechnet für gegebene Feuchtezunahme Delta_c:
      - Längs-Eigenkrümmung kappa_s(alpha, Delta_c) [1/m],
      - Verbund-Biegesteifigkeit B(alpha, Delta_c) [N*m²],
      - Chirale Torsionsrate tau_s(alpha, Delta_c) [1/m].
    """
    if p.mode == "both-taped":
        z = np.zeros_like(dc, dtype=float)
        h_tot = (p.h1_um + 2.0 * p.h2_um) * 1e-6
        b_sym = p.width_m * (2.0e9) * (h_tot**3) / 12.0
        return z, z + b_sym, z

    ang_deg = p.cut_angle_deg if alpha_deg is None else alpha_deg
    alpha_rad = np.radians(ang_deg)

    h1 = p.h1_um * 1e-6
    h2 = p.h2_um * 1e-6
    m = h2 / h1
    d12 = 0.5 * (h1 + h2)

    e1_alpha = paper_young_modulus_pa(p, alpha_rad, dc)
    e2 = p.e_tape_gpa * 1e9
    n = e2 / e1_alpha

    # Rotierte Längs-Quelldehnung eps_ss(alpha)
    eps_ss = (p.beta_par * (np.cos(alpha_rad) ** 2) + p.beta_perp * (np.sin(alpha_rad) ** 2)) * dc

    # Verbund-Biegesteifigkeit B nach Satz von Steiner (identisch zum Timoshenko-Nenner!)
    k_mem = (e1_alpha * h1 * e2 * h2) / (e1_alpha * h1 + e2 * h2)
    b_stiff = (p.width_m / 12.0) * (e1_alpha * (h1**3) + e2 * (h2**3)) + p.width_m * k_mem * (d12**2)

    # Timoshenko-Krümmung kappa_s = M_hygro / B
    denom_timo = 3.0 * ((1.0 + m) ** 2) + (1.0 + m * n) * (m**2 + 1.0 / (m * n))
    kappa_s = (6.0 * ((1.0 + m) ** 2) * eps_ss) / ((h1 + h2) * denom_timo)

    # Hauptkrümmungen kappa_perp (alpha=90°) und kappa_par (alpha=0°) für Torsionsrate tau_s
    e1_perp = paper_young_modulus_pa(p, 0.5 * np.pi, dc)
    e1_par = paper_young_modulus_pa(p, 0.0, dc)
    n_perp = e2 / e1_perp
    n_par = e2 / e1_par
    denom_perp = 3.0 * ((1.0 + m) ** 2) + (1.0 + m * n_perp) * (m**2 + 1.0 / (m * n_perp))
    denom_par = 3.0 * ((1.0 + m) ** 2) + (1.0 + m * n_par) * (m**2 + 1.0 / (m * n_par))
    kappa_perp = (6.0 * ((1.0 + m) ** 2) * (p.beta_perp * dc)) / ((h1 + h2) * denom_perp)
    kappa_par = (6.0 * ((1.0 + m) ** 2) * (p.beta_par * dc)) / ((h1 + h2) * denom_par)
    tau_s = 0.5 * (kappa_perp - kappa_par) * np.sin(2.0 * alpha_rad)

    return kappa_s, b_stiff, tau_s


def solve_half_contact_elastica(
    s_half: np.ndarray,
    kappa_half: np.ndarray,
    b_half: np.ndarray,
    q_half: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Löst die nichtlineare einseitige Kontakt-Elastika auf der Symmetriehälfte s in [0, L/2]
    mit Hindernisbedingung z(s) >= 0, z(0) = 0, theta(0) = 0.
    Gibt (x_half, z_half, theta_half, contact_half_a) zurück.
    """
    ds = float(s_half[1] - s_half[0])
    n_pts = len(s_half)
    x = s_half.copy()
    z = np.zeros(n_pts)
    theta = np.zeros(n_pts)

    for _ in range(7):
        # Exaktes Gravitationsmoment M_grav(s) = -int_s^{L/2} q(xi) * [x(xi) - x(s)] dxi
        dx_mat = x[None, :] - x[:, None]  # dx_mat[i, j] = x[j] - x[i]
        upper_mask = np.triu(np.ones((n_pts, n_pts), dtype=float), k=1)
        # Trapezregel über j >= i
        weights = upper_mask.copy()
        idx = np.arange(n_pts - 1)
        weights[idx, idx + 1] = 0.5
        for i in range(n_pts - 1):
            weights[i, i] = 0.5
            weights[i, -1] = 0.5
            if i + 1 < n_pts - 1:
                weights[i, i + 1 : -1] = 1.0
        m_grav = -ds * (weights * dx_mat) @ q_half

        kappa_net = kappa_half + m_grav / b_half

        # Einseitiger Bodenkontakt von s = 0 nach außen: solange noch flach am Boden & kappa_net <= 0 -> Kontakt
        dtheta_ds = np.zeros(n_pts)
        in_contact = True
        a_contact = 0.0
        for i in range(n_pts):
            if in_contact and kappa_net[i] <= 0.0:
                dtheta_ds[i] = 0.0
                a_contact = float(s_half[i])
            else:
                in_contact = False
                dtheta_ds[i] = max(0.0, float(kappa_net[i]))

        # Integration von theta(s), begrenzt auf max. pi + 0.08 rad pro Hälfte (~369° geschlossener Ring)
        theta_new = np.zeros(n_pts)
        theta_new[1:] = np.cumsum(0.5 * (dtheta_ds[:-1] + dtheta_ds[1:]) * ds)
        theta = np.minimum(theta_new, np.pi + 0.06)

        x_new = np.zeros(n_pts)
        z_new = np.zeros(n_pts)
        x_new[1:] = np.cumsum(0.5 * (np.cos(theta[:-1]) + np.cos(theta[1:])) * ds)
        z_new[1:] = np.cumsum(0.5 * (np.sin(theta[:-1]) + np.sin(theta[1:])) * ds)
        x, z = x_new, np.maximum(0.0, z_new)

    return x, z, theta, a_contact


def solve_swave_profile(
    s_full: np.ndarray,
    kappa_mag: float,
    b_val: float,
    q_val: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Berechnet das Gleichgewichtsprofil (x(s), z(s)) des antisymmetrischen S-Wellen-Wurms
    (vorn s < 0 Klebeband oben -> kappa > 0; hinten s > 0 Klebeband unten -> kappa < 0),
    gelagert auf einer ebenen Unterlage z >= 0.
    """
    n_half = (len(s_full) + 1) // 2
    s_h = s_full[n_half - 1 :]
    ds = float(s_h[1] - s_h[0])

    # Antisymmetrische Krümmung mit kleinem Schwerkraft-Abzug
    x_h = s_h.copy()
    theta_h = np.zeros_like(s_h)
    for _ in range(5):
        m_g = np.zeros_like(s_h)
        for i in range(len(s_h) - 1):
            m_g[i] = -np.trapezoid(q_val * (x_h[i:] - x_h[i]), s_h[i:])
        kap_r = -kappa_mag + 0.35 * m_g / b_val
        theta_h[1:] = np.cumsum(0.5 * (kap_r[:-1] + kap_r[1:]) * ds)
        theta_h = np.clip(theta_h, -0.85 * np.pi, 0.85 * np.pi)
        x_h[1:] = np.cumsum(0.5 * (np.cos(theta_h[:-1]) + np.cos(theta_h[1:])) * ds)

    z_h = np.zeros_like(s_h)
    z_h[1:] = np.cumsum(0.5 * (np.sin(theta_h[:-1]) + np.sin(theta_h[1:])) * ds)

    # Punktsymmetrische Fortsetzung auf [-L/2, +L/2]: x(-s) = -x(s), z(-s) = -z(s)
    x_full = np.concatenate([-x_h[:0:-1], x_h])
    z_raw = np.concatenate([-z_h[:0:-1], z_h])

    # Statische Auflage auf dem Tisch (Rotation in die stabile Zweipunkt-Auflage z >= 0)
    best_tilt = 0.0
    min_com_z = 1e9
    for tilt in np.linspace(-0.75, 0.75, 181):
        ct, st = np.cos(tilt), np.sin(tilt)
        zt = -x_full * st + z_raw * ct
        zt_shift = zt - np.min(zt)
        com_z = float(np.mean(zt_shift))
        if com_z < min_com_z:
            min_com_z = com_z
            best_tilt = float(tilt)

    ct, st = np.cos(best_tilt), np.sin(best_tilt)
    xr = x_full * ct + z_raw * st
    zr = -x_full * st + z_raw * ct
    zr -= np.min(zr)
    return xr, zr


@dataclass
class WormSimResult:
    params: WormParams
    t: np.ndarray
    s_full: np.ndarray
    x_hist: np.ndarray                 # Form (n_t, n_s) [m]
    z_hist: np.ndarray                 # Form (n_t, n_s) [m]
    curl_angle_deg: np.ndarray         # End-zu-End-Biegewinkel Theta(t) = 2 * theta(L/2) [Grad]
    tip_height_mm: np.ndarray          # Spitzenhöhe z(L/2, t) [mm]
    dc_center: np.ndarray              # Feuchtezunahme Delta_c(0, t) in der Streifenmitte [-]
    dc_mean: np.ndarray                # Räumlich gemittelte Feuchtezunahme bar(Delta_c)(t) [-]
    contact_half_mm: np.ndarray        # Halbe flache Kontaktlänge a(t) [mm]
    tau_diff_s: float                  # Interne Dicken-Diffusionszeit 4*h1²/(pi²*D_m) [s]
    tau_ext_wet_s: float               # Externe Dampftransfer-Zeitkonstante am feuchten Tuch (z=0) [s]
    tau_tot_wet_s: float               # Kombinierte Anfangs-Zeitkonstante am feuchten Tuch [s]
    tau_tot_dry_s: float               # Trocknungs-Zeitkonstante am trockenen Tisch [s]
    kappa_max_inv_m: float             # Freie Timoshenko-Gleichgewichtskrümmung bei voller Feuchte [1/m]
    tau_twist_max_inv_m: float         # Maximale Torsionsrate tau_s [1/m]
    b_stiff_nm2: float                 # Verbund-Biegesteifigkeit B im feuchten Zustand [N*m²]
    kappa_pt_inv_m: float              # Kritische Linien-zu-Punktkontakt-Krümmung q*L²/(8*B) [1/m]
    t_180_s: float                     # Zeit bis U-Bogen Theta = 180° [s] (nan falls nicht erreicht)
    t_300_s: float                     # Zeit bis Kringel Theta = 300° [s] (nan falls nicht erreicht)


def simulate_worm(p: WormParams, t_max: float = 38.0, dt: float = 0.05) -> WormSimResult:
    """Integriert die gekoppelte Feuchtediffusions- und Kontakt-Elastika-Dynamik über t in [0, t_max]."""
    n_half = 51
    s_half = np.linspace(0.0, 0.5 * p.length_m, n_half)
    s_full = np.concatenate([-s_half[:0:-1], s_half])
    n_full = len(s_full)

    t_grid = np.arange(0.0, t_max + 0.5 * dt, dt)
    n_t = len(t_grid)

    h1 = p.h1_um * 1e-6
    sigma1 = p.grammage_p * 1e-3  # [kg/m²]
    sigma2 = p.grammage_t * 1e-3  # [kg/m²]

    dm = paper_moisture_diffusivity_m2s(p)
    tau_diff = 4.0 * (h1**2) / ((np.pi**2) * dm)

    rho_sat_wet = sat_vapor_density_kgm3(p.temp_c)
    dv_wet = air_vapor_diffusivity_m2s(p.temp_c)
    tau_ext_wet0 = (sigma1 * p.sorp_slope_alpha * (p.delta0_mm * 1e-3)) / (dv_wet * rho_sat_wet)

    rho_sat_room = sat_vapor_density_kgm3(20.0)
    dv_room = air_vapor_diffusivity_m2s(20.0)
    tau_diff_room = 4.0 * (h1**2) / ((np.pi**2) * p.dm_ref_m2s)
    tau_ext_dry = (sigma1 * p.sorp_slope_alpha * (p.delta_dry_mm * 1e-3)) / (dv_room * rho_sat_room)

    dc_eq_wet = p.sorp_slope_alpha * (p.rh_wet - p.rh_room)

    dc_half = np.zeros(n_half)
    z_half = np.zeros(n_half)

    x_hist = np.zeros((n_t, n_full))
    z_hist = np.zeros((n_t, n_full))
    curl_deg = np.zeros(n_t)
    tip_z_mm = np.zeros(n_t)
    dc_center = np.zeros(n_t)
    dc_mean = np.zeros(n_t)
    contact_mm = np.zeros(n_t)

    for k, tk in enumerate(t_grid):
        kappa_h, b_h, _ = timoshenko_bilayer_state(p, dc_half)
        sigma_tot = (
            sigma1 * (1.0 + dc_half) + (2.0 * sigma2 if p.mode == "both-taped" else sigma2)
        )
        q_h = sigma_tot * p.width_m * G_ACC

        if p.mode == "s-wave":
            xr, zr = solve_swave_profile(
                s_full,
                float(np.mean(kappa_h)),
                float(np.mean(b_h)),
                float(np.mean(q_h)),
            )
            x_hist[k] = xr
            z_hist[k] = zr
            curl_deg[k] = float(np.degrees(np.mean(kappa_h) * p.length_m))
            tip_z_mm[k] = float(np.max(zr) * 1e3)
            contact_mm[k] = 0.0
            z_eff_for_vapor = 0.5 * (zr[n_half - 1 :] + zr[n_half - 1 :: -1])
        else:
            xh, zh, th, a_c = solve_half_contact_elastica(s_half, kappa_h, b_h, q_h)
            z_half = zh
            x_hist[k] = np.concatenate([-xh[:0:-1], xh])
            z_hist[k] = np.concatenate([zh[:0:-1], zh])
            curl_deg[k] = float(2.0 * np.degrees(th[-1]))
            tip_z_mm[k] = float(zh[-1] * 1e3)
            contact_mm[k] = a_c * 1e3
            z_eff_for_vapor = z_half

        dc_center[k] = float(dc_half[0])
        dc_mean[k] = float(np.mean(dc_half))

        # Zeitschritt für Feuchtesorption bzw. -desorption
        if k < n_t - 1:
            if p.mode == "both-taped":
                continue
            if tk < p.t_transfer_s:
                # Auf dem feuchten Tuch: Mikro-Kontaktspalt delta0 + sanfter Anstieg in der Feuchtehaube über dem Tuch
                delta_loc = (p.delta0_mm * 1e-3) + 0.008 * z_eff_for_vapor
                tau_loc = tau_diff + (sigma1 * p.sorp_slope_alpha * delta_loc) / (dv_wet * rho_sat_wet)
                dc_target = dc_eq_wet
            else:
                # Auf dem trockenen Tisch (RH = 40 %, 20 °C)
                tau_loc = np.full(n_half, tau_diff_room + tau_ext_dry)
                dc_target = 0.0

            dc_half = dc_target + (dc_half - dc_target) * np.exp(-dt / tau_loc)

    # Analytische Referenzwerte bei Gleichgewichtsfeuchte dc_eq_wet
    kap_max, b_wet, tau_tw = timoshenko_bilayer_state(p, dc_eq_wet)
    q_wet = (sigma1 * (1.0 + dc_eq_wet) + sigma2) * p.width_m * G_ACC
    kap_pt = q_wet * (p.length_m**2) / (8.0 * float(b_wet))

    idx_180 = np.where(curl_deg >= 180.0)[0]
    idx_300 = np.where(curl_deg >= 300.0)[0]
    t_180 = float(t_grid[idx_180[0]]) if len(idx_180) > 0 else float("nan")
    t_300 = float(t_grid[idx_300[0]]) if len(idx_300) > 0 else float("nan")

    return WormSimResult(
        params=p,
        t=t_grid,
        s_full=s_full,
        x_hist=x_hist,
        z_hist=z_hist,
        curl_angle_deg=curl_deg,
        tip_height_mm=tip_z_mm,
        dc_center=dc_center,
        dc_mean=dc_mean,
        contact_half_mm=contact_mm,
        tau_diff_s=tau_diff,
        tau_ext_wet_s=tau_ext_wet0,
        tau_tot_wet_s=tau_diff + tau_ext_wet0,
        tau_tot_dry_s=tau_diff_room + tau_ext_dry,
        kappa_max_inv_m=float(kap_max),
        tau_twist_max_inv_m=float(tau_tw),
        b_stiff_nm2=float(b_wet),
        kappa_pt_inv_m=float(kap_pt),
        t_180_s=t_180,
        t_300_s=t_300,
    )


def save_publication_svg(svg_path: Path) -> None:
    """Erzeugt die zweigeteilte Buch-Grafik assets/svg/student/papier_wurm_sim.svg."""
    t_end = 45.0
    r_std = simulate_worm(make_worm_preset("copy", cut_angle_deg=90.0, temp_c=20.0), t_max=t_end)
    r_warm = simulate_worm(make_worm_preset("copy", cut_angle_deg=90.0, temp_c=45.0), t_max=t_end)
    r_diag = simulate_worm(make_worm_preset("copy", cut_angle_deg=45.0, temp_c=20.0), t_max=t_end)
    r_card = simulate_worm(make_worm_preset("cardstock", cut_angle_deg=90.0, temp_c=20.0), t_max=t_end)
    r_long = simulate_worm(make_worm_preset("copy", cut_angle_deg=0.0, temp_c=20.0), t_max=t_end)
    r_swave = simulate_worm(make_worm_preset("copy", cut_angle_deg=90.0, temp_c=20.0, mode="s-wave"), t_max=10.0)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.0,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.05), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    def fmt_s(v: float) -> str:
        return f"{v:.1f}".replace(".", ",")

    # --- PLOT A: Einroll- & Trocknungs-Zyklus Theta(t) für alle Varianten ---
    ax1.set_facecolor("#f8fafc")
    ax1.axvspan(0.0, 10.0, color="#ecfeff", alpha=0.75)
    ax1.axvline(10.0, color="#475569", lw=1.1, ls="--")
    ax1.axhline(360.0, color="#94a3b8", lw=0.9, ls=":")
    ax1.text(5.0, 373.0, "Feucht (95 %)", fontsize=6.4, color="#0e7490", ha="center", fontweight="bold")
    ax1.text(27.5, 373.0, "Trockener Tisch (40 % RH)", fontsize=6.4, color="#475569", ha="center", fontweight="bold")

    ax1.plot(
        r_warm.t,
        r_warm.curl_angle_deg,
        color="#dc2626",
        lw=2.1,
        label=f"Warm-Turbo 45 °C (180° in {fmt_s(r_warm.t_180_s)} s)",
    )
    ax1.plot(
        r_std.t,
        r_std.curl_angle_deg,
        color="#059669",
        lw=2.2,
        label=f"Wurm A (α=90°, 20 °C, 180° in {fmt_s(r_std.t_180_s)} s)",
    )
    ax1.plot(
        r_diag.t,
        r_diag.curl_angle_deg,
        color="#0891b2",
        lw=1.9,
        ls="-.",
        label="Schlange C (α=45° Helix-Biegung)",
    )
    ax1.plot(
        r_card.t,
        r_card.curl_angle_deg,
        color="#d97706",
        lw=1.9,
        ls="--",
        label="Tonpapier 160 g/m² (α=90°)",
    )
    ax1.plot(
        r_long.t,
        r_long.curl_angle_deg,
        color="#64748b",
        lw=1.9,
        ls=":",
        label=f"Längs-Wurm B (α=0°, max. {fmt_s(float(np.max(r_long.curl_angle_deg)))}°)",
    )

    ax1.set_title("A. Einroll- & Trocknungs-Zyklus Θ(t)", fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Zeit t [s] (Umsetzen auf Tisch bei 10 s)")
    ax1.set_ylabel("Gesamt-Biegewinkel Θ(t) [Grad]")
    ax1.set_xlim(0.0, t_end)
    ax1.set_ylim(0.0, 402.0)
    ax1.grid(True, color="#e2e8f0", lw=0.8)
    ax1.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.89),
        fontsize=5.95,
        framealpha=0.95,
        edgecolor="#cbd5e1",
    )

    # --- PLOT B: Maßstabsgetreue Kontakt-Elastika-Profile (x(s), z(s)) [mm] ---
    ax2.set_facecolor("#f8fafc")
    ax2.axhline(0.0, color="#0891b2", lw=2.0)

    snap_specs = [
        (0.5, "#93c5fd", 1.5, "Wurm A: t = 0,5 s (Enden schälen ab)"),
        (1.8, "#3b82f6", 1.8, "Wurm A: t = 1,8 s (U-Aufbäumen)"),
        (4.0, "#059669", 2.1, "Wurm A: t = 4,0 s (C-Kringel)"),
        (9.5, "#047857", 2.3, "Wurm A: t = 9,5 s (fast geschlossener Ring)"),
    ]
    for t_snap, col, lw, lbl in snap_specs:
        idx = int(np.argmin(np.abs(r_std.t - t_snap)))
        ax2.plot(r_std.x_hist[idx] * 1e3, r_std.z_hist[idx] * 1e3, color=col, lw=lw, label=lbl)

    idx_b = int(np.argmin(np.abs(r_long.t - 9.5)))
    ax2.plot(
        r_long.x_hist[idx_b] * 1e3,
        r_long.z_hist[idx_b] * 1e3,
        color="#64748b",
        lw=2.0,
        ls=":",
        label="Wurm B (α=0°, t = 9,5 s: fast flach)",
    )

    idx_s = int(np.argmin(np.abs(r_swave.t - 4.5)))
    ax2.plot(
        r_swave.x_hist[idx_s] * 1e3,
        r_swave.z_hist[idx_s] * 1e3,
        color="#ea580c",
        lw=1.9,
        ls="--",
        label="Wurm A2: S-Welle (t = 4,5 s)",
    )

    ax2.set_title("B. Seitenprofile beim Einrollen (maßstabsgetreu in mm)", fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Horizontale Koordinate x [mm]")
    ax2.set_ylabel("Höhe über Tuch z [mm]")
    ax2.set_xlim(-55.0, 55.0)
    ax2.set_ylim(-2.5, 58.0)
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(True, color="#e2e8f0", lw=0.8)
    ax2.legend(loc="upper right", fontsize=5.75, framealpha=0.95, edgecolor="#cbd5e1")

    fig.tight_layout(pad=0.8)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    print(f"SVG gespeichert unter: {svg_path}")


def print_variant_table() -> None:
    """Gibt alle physikalischen Kennzahlen für den Abgleich mit Anhang A aus."""
    cases = [
        ("1. Wurm A (copy, alpha=90°, 20°C)", make_worm_preset("copy", 90.0, 20.0)),
        ("2. Warm-Turbo (copy, 90°, 45°C)", make_worm_preset("copy", 90.0, 45.0)),
        ("3. Längs-Wurm B (copy, 0°, 20°C)", make_worm_preset("copy", 0.0, 20.0)),
        ("4. Schlange C (copy, 45°, 20°C)", make_worm_preset("copy", 45.0, 20.0)),
        ("5. Tonpapier (160g, 90°, 20°C)", make_worm_preset("cardstock", 90.0, 20.0)),
        ("6. S-Welle A2 (copy, 90°, 20°C)", make_worm_preset("copy", 90.0, 20.0, mode="s-wave")),
        ("7. Beidseitig Klebeband", make_worm_preset("copy", 90.0, 20.0, mode="both-taped")),
    ]
    for title, p in cases:
        r = simulate_worm(p, t_max=45.0)
        k_s = r.kappa_max_inv_m
        t_s = r.tau_twist_max_inv_m
        denom = k_s**2 + t_s**2
        r_hel = (k_s / denom) * 1e3 if denom > 1e-12 else float("inf")
        p_hel = (2.0 * np.pi * abs(t_s) / denom) * 1e3 if abs(t_s) > 1e-12 else 0.0
        idx_10 = int(np.argmin(np.abs(r.t - 10.0)))
        print(
            f"{title:34s} | tau_d={r.tau_diff_s:4.2f}s, tau_ext={r.tau_ext_wet_s:4.2f}s, "
            f"tau_wet={r.tau_tot_wet_s:4.2f}s, tau_dry={r.tau_tot_dry_s:5.2f}s | "
            f"B={r.b_stiff_nm2*1e6:5.2f}uNm², kap_max={k_s:5.2f}/m, tau_tw={t_s:5.2f}/m, "
            f"kap_pt={r.kappa_pt_inv_m:4.2f}/m | R_hel={r_hel:5.1f}mm, P_hel={p_hel:5.1f}mm | "
            f"t180={r.t_180_s:4.2f}s, t300={r.t_300_s:4.2f}s, Theta(10s)={r.curl_angle_deg[idx_10]:5.1f}°, "
            f"z_max={np.max(r.tip_height_mm):4.1f}mm, Theta(45s)={r.curl_angle_deg[-1]:4.1f}°"
        )


def run_interactive(p: WormParams) -> None:
    """Startet eine interaktive Live-Animation des Papier-Wurms (Einrollen + Trocknen)."""
    res = simulate_worm(p, t_max=45.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    fig.suptitle(
        f"Experiment 19: Lebendiger Papier-Wurm (α = {p.cut_angle_deg:.0f}°, T = {p.temp_c:.0f} °C, Modus: {p.mode})",
        fontweight="bold",
    )

    ax1.set_facecolor("#f8fafc")
    ax1.axhline(0.0, color="#0891b2", lw=2.5)
    (worm_line,) = ax1.plot([], [], color="#059669", lw=4.0, solid_capstyle="round")
    ax1.set_xlim(-56.0, 56.0)
    ax1.set_ylim(-4.0, 52.0)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x [mm]")
    ax1.set_ylabel("z [mm]")
    title_txt = ax1.set_title("Seitenansicht auf feuchtem Tuch")
    ax1.grid(True, alpha=0.35)

    ax2.plot(res.t, res.curl_angle_deg, color="#059669", lw=2.0, label="Biegewinkel Θ(t) [°]")
    ax2.axvline(p.t_transfer_s, color="#475569", ls="--", lw=1.1, label="Transfer auf Tisch")
    (cursor,) = ax2.plot([0, 0], [0, 380], color="#dc2626", lw=1.6)
    ax2.set_xlim(0.0, 45.0)
    ax2.set_ylim(0.0, 390.0)
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("Gesamt-Biegewinkel Θ(t) [Grad]")
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="upper right")

    frames = list(range(0, len(res.t), 3))

    def update(idx: int):
        worm_line.set_data(res.x_hist[idx] * 1e3, res.z_hist[idx] * 1e3)
        tk = res.t[idx]
        phase = "Feuchtes Tuch (95 % RH)" if tk < p.t_transfer_s else "Trockener Tisch (40 % RH)"
        title_txt.set_text(f"{phase} • t = {tk:4.1f} s • Θ = {res.curl_angle_deg[idx]:5.1f}°")
        cursor.set_xdata([tk, tk])
        return worm_line, cursor, title_txt

    _anim = FuncAnimation(fig, update, frames=frames, interval=35, blit=False, repeat=True)
    fig.tight_layout()
    if matplotlib.get_backend().lower() == "agg":
        update(0)
        plt.close(fig)
        return
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Hygro-Bimetall-Simulation des lebendigen Papier-Wurms")
    parser.add_argument("--angle", type=float, default=90.0, help="Schnittwinkel alpha zur Faserrichtung MD [Grad]")
    parser.add_argument("--temp", type=float, default=20.0, help="Temperatur des feuchten Tuchs T [°C]")
    parser.add_argument(
        "--paper",
        choices=["copy", "cardstock"],
        default="copy",
        help="Papiersorte: copy (80 g/m²) oder cardstock (160 g/m²)",
    )
    parser.add_argument(
        "--mode",
        choices=["normal", "s-wave", "both-taped"],
        default="normal",
        help="Bauvariante: normal (Band oben), s-wave (vorn oben/hinten unten), both-taped",
    )
    parser.add_argument("--save-svg", action="store_true", help="Speichert Buch-Grafik unter assets/svg/student/")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_publication_svg(repo_root / "assets" / "svg" / "student" / "papier_wurm_sim.svg")
        print_variant_table()
        return

    params = make_worm_preset(
        paper_type=args.paper,
        cut_angle_deg=args.angle,
        temp_c=args.temp,
        mode=args.mode,
    )
    res = simulate_worm(params, t_max=45.0)
    idx_tr = int(np.argmin(np.abs(res.t - params.t_transfer_s)))
    k_s, t_s = res.kappa_max_inv_m, res.tau_twist_max_inv_m
    hel_str = ""
    if abs(t_s) > 1e-6:
        denom = k_s**2 + t_s**2
        hel_str = f" | Helix: R_hel={(k_s/denom)*1e3:.1f} mm, P_hel={(2*np.pi*abs(t_s)/denom)*1e3:.1f} mm"
    print(
        f"Sorte={params.paper_type} ({params.grammage_p:.0f} g/m²) | alpha={params.cut_angle_deg:.0f}° | "
        f"T={params.temp_c:.1f} °C | Modus={params.mode} | tau_wet={res.tau_tot_wet_s:.2f} s | "
        f"kappa_max={k_s:.1f} 1/m | tau_twist={t_s:.1f} 1/m{hel_str} | "
        f"Theta({params.t_transfer_s:.0f} s)={res.curl_angle_deg[idx_tr]:.1f}° | Theta(45 s)={res.curl_angle_deg[-1]:.1f}°"
    )
    run_interactive(params)


if __name__ == "__main__":
    main()
