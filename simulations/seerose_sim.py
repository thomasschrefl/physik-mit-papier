#!/usr/bin/env python3
"""
seerose_sim.py — Simulation zu Experiment Nr. 16: Aufblühende Papier-Seerose

Modelliert das sequenzielle kapillar-hygromorphe Aufblühen (Blatt 6 -> 5 -> 4 -> 3 -> 2 -> 1)
einer sechszähligen Papier-Seerose auf einer freien Wasseroberfläche:
  - Exakte Geometrie des 1:1-Zuschnitts (regulärer Sechseck-Boden mit Innenradius r0 = 18,0 mm,
    sechs parabolische Blütenblätter b(u) = b0 * (1 - u²/Lp²) der Länge Lp = 22,0 mm),
  - Transversale Darcy-Lucas-Washburn-Imbibition z_f(t) = min(h, sqrt(D_z(T) * t)) durch die
    Papierdicke h mit temperaturabhängiger Viskosität eta(T) und Oberflächenspannung gamma(T),
  - Exakte Timoshenko-Reyssat-Mahadevan-Bilayer-Quellkrümmung kappa_hygro(xi) kombiniert mit
    wasserinduzierter Wasserstoffbrücken-Relaxation des plastischen Falzwinkels theta_pl(t),
  - Viskoelastisch überdämpfte 6-Blatt-Rotationsdynamik inkl. Gravitations-Totpunkt bei
    theta = 90° (-m_p * g * u_CM * cos(theta)) und einseitiger sterischer Überlappungs-Sperre
    (Freigabewinkel theta_clear = 96°).

Aufruf:
  pixi run sim-seerose
  pixi run python simulations/seerose_sim.py --temp 45
  pixi run python simulations/seerose_sim.py --temp 5
  pixi run python simulations/seerose_sim.py --paper cardstock
  pixi run python simulations/seerose_sim.py --paper tissue
  pixi run python simulations/seerose_sim.py --wax
  pixi run python simulations/seerose_sim.py --save-svg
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


@dataclass
class SeeroseParams:
    base_apothem_r0: float = 0.018     # Innenradius r0 des Sechseck-Bodens [m] (18,0 mm)
    petal_length_lp: float = 0.022     # Blattlänge Lp senkrecht zur Faltkante [m] (22,0 mm)
    n_petals: int = 6                  # Anzahl Blütenblätter (1..6 im Uhrzeigersinn gefaltet)
    water_temp_c: float = 20.0         # Wassertemperatur T [°C] (z. B. 5, 20, 45)
    paper_type: str = "copy"           # "copy" (80–90 g/m²), "cardstock" (160 g/m²), "tissue" (38 g/m²)
    wax_coated: bool = False           # True = Unterseite mit Wachsmalstift hydrophobiert (theta_c = 108°)
    grammage: float = 80.0             # Flächengewicht sigma_P [g/m²]
    thickness_um: float = 105.0        # Papierdicke h [µm]
    young_dry_gpa: float = 3.5         # Trockener E-Modul E_d [GPa]
    alpha_wet_mod: float = 0.25        # Nass-zu-Trocken-Modulverhältnis alpha_E = E_w / E_d [-]
    porosity_phi: float = 0.45         # Effektive Porenzahl phi [-]
    pore_radius_um: float = 2.5        # Effektiver Kapillarporenradius r_c [µm]
    permeability_kz: float = 2.8e-17   # Transversale Darcy-Permeabilität K_z [m²]
    contact_angle_deg: float = 68.0    # Kontaktwinkel theta_c [Grad] (geleimtes Papier ~68°)
    hygro_strain_eps: float = 0.032    # Maximale transversale Faser-Quelldehnung eps_h [-]
    crease_damage_eta: float = 0.06    # Lokale Steifigkeitsreduktion im Falzscharnier [-]
    theta0_top_deg: float = 150.0      # Trockener Start-Falzwinkel des obersten Blatts Nr. 6 [Grad]
    theta_inf_deg: float = 4.0         # Entspannter Endwinkel nach H-Brücken-Relaxation [Grad]
    theta_clear_deg: float = 96.0      # Geometrischer Freigabewinkel am Blattansatz [Grad]


def make_paper_preset(
    paper_type: str = "copy",
    water_temp_c: float = 20.0,
    wax_coated: bool = False,
) -> SeeroseParams:
    """Erzeugt konsistente Materialparameter für Kopierpapier, Tonpapier und Küchenpapier."""
    if paper_type == "cardstock":
        p = SeeroseParams(
            paper_type="cardstock",
            water_temp_c=water_temp_c,
            grammage=160.0,
            thickness_um=205.0,
            young_dry_gpa=4.0,
            alpha_wet_mod=0.28,
            permeability_kz=2.8e-17,
            contact_angle_deg=68.0,
        )
    elif paper_type == "tissue":
        p = SeeroseParams(
            paper_type="tissue",
            water_temp_c=water_temp_c,
            grammage=38.0,
            thickness_um=140.0,
            young_dry_gpa=0.04,
            alpha_wet_mod=0.012,
            porosity_phi=0.78,
            pore_radius_um=6.0,
            permeability_kz=2.5e-15,
            contact_angle_deg=20.0,
            crease_damage_eta=0.025,
            theta_inf_deg=110.0,
        )
    else:
        p = SeeroseParams(
            paper_type="copy",
            water_temp_c=water_temp_c,
            grammage=80.0,
            thickness_um=105.0,
        )

    if wax_coated:
        p.wax_coated = True
        p.contact_angle_deg = 108.0
    return p


@dataclass
class SeeroseGeometry:
    hinge_width_b0: float
    tip_radius_rtip: float
    petal_area_ap: float
    hex_area_ahex: float
    total_area_ages: float
    cm_dist_ucm: float
    petal_area_inertia_jp: float
    total_mass_kg: float
    petal_mass_kg: float
    petal_inertia_ip: float
    sink_depth_m: float
    meniscus_force_n: float
    weight_force_n: float
    eta_water_pas: float
    gamma_water_nm: float
    diffusivity_dz: float
    tau_imbibition_s: float
    kh_dry_nm: float
    kh_wet_nm: float
    elastogravity_bg: float


@dataclass
class SeeroseResult:
    params: SeeroseParams
    geom: SeeroseGeometry
    t: np.ndarray
    xi: np.ndarray
    kappa_hygro: np.ndarray
    theta_deg: np.ndarray      # Form (6, len(t)) für Blätter 1..6 (0° = flach offen, 150° = eingeklappt)
    theta_mean_deg: np.ndarray
    bloom_fraction: np.ndarray
    t_open_90: float           # Zeit [s], bis alle 6 Blätter unter 15° aufgeblüht sind (bzw. NaN)


def water_viscosity_pas(temp_c: float) -> float:
    """Dynamische Viskosität von flüssigem Wasser nach Vogel-Fulcher-Tammann [Pa*s]."""
    return float(2.414e-5 * (10.0 ** (247.8 / ((temp_c + 273.15) - 140.0))))


def water_surface_tension_nm(temp_c: float) -> float:
    """Oberflächenspannung Wasser-Luft [N/m] für 0..80 °C."""
    return float((75.64 - 0.141 * temp_c - 2.6e-4 * (temp_c**2)) * 1e-3)


def timoshenko_phi(xi: float | np.ndarray, alpha_e: float) -> float | np.ndarray:
    """Exaktes Bilayer-Steifigkeitspolynom Phi(xi, alpha_E) nach Timoshenko (1925) / Reyssat & Mahadevan (2011)."""
    return alpha_e + (1.0 - alpha_e) * (((1.0 - xi) ** 4) - alpha_e * (xi**4))


def bilayer_curvature(xi: float | np.ndarray, h_m: float, eps_h: float, alpha_e: float) -> float | np.ndarray:
    """Aktive hygromorphe Quellkrümmung kappa_hygro(xi) [1/m] bei einseitiger Durchfeuchtung xi = z_f / h."""
    phi_val = timoshenko_phi(xi, alpha_e)
    return (6.0 * eps_h * alpha_e * xi * (1.0 - xi)) / (h_m * phi_val)


def bilayer_stiffness_ratio(xi: float | np.ndarray, alpha_e: float) -> float | np.ndarray:
    """Normierte Biegesteifigkeit B(xi) / B_d der teilbenetzten Doppelschicht."""
    phi_val = timoshenko_phi(xi, alpha_e)
    return phi_val / ((1.0 - xi) + alpha_e * xi)


def compute_geometry(p: SeeroseParams) -> SeeroseGeometry:
    """Berechnet exakte Parabelblatt-Geometrie, Kapillarzeitskala tau_h und Elastogravitationszahl B_g."""
    b0 = (2.0 / np.sqrt(3.0)) * p.base_apothem_r0
    rtip = p.base_apothem_r0 + p.petal_length_lp
    ap = (2.0 / 3.0) * b0 * p.petal_length_lp
    ahex = 2.0 * np.sqrt(3.0) * (p.base_apothem_r0**2)
    ages = ahex + p.n_petals * ap
    ucm = (3.0 / 8.0) * p.petal_length_lp
    jp = (2.0 / 15.0) * b0 * (p.petal_length_lp**3)

    sigma_kg = p.grammage * 1e-3
    m_tot = sigma_kg * ages
    m_pet = sigma_kg * ap
    ip = sigma_kg * jp

    eta = water_viscosity_pas(p.water_temp_c)
    gamma = water_surface_tension_nm(p.water_temp_c)
    sink_d = m_tot / (RHO_WATER * ahex)
    f_men = p.n_petals * b0 * gamma
    f_wt = m_tot * G_ACC

    h_m = p.thickness_um * 1e-6
    rc_m = p.pore_radius_um * 1e-6
    cos_th = float(np.cos(np.radians(p.contact_angle_deg)))

    if cos_th > 0.0 and not p.wax_coated:
        dz = (4.0 * p.permeability_kz * gamma * cos_th) / (p.porosity_phi * rc_m * eta)
        tau_h = (h_m**2) / dz
    else:
        dz = 0.0
        tau_h = float("inf")

    nu = 0.30
    e_dry = p.young_dry_gpa * 1e9
    d_dry = (e_dry * (h_m**3)) / (12.0 * (1.0 - nu**2))
    lh = 15.0 * h_m
    kh_dry = p.crease_damage_eta * (d_dry * b0) / lh
    kh_wet = p.alpha_wet_mod * kh_dry

    wet_mass_factor = 4.0 if p.paper_type == "tissue" else 1.0
    bg = (wet_mass_factor * m_pet * G_ACC * ucm) / max(kh_wet, 1e-12)

    return SeeroseGeometry(
        hinge_width_b0=b0,
        tip_radius_rtip=rtip,
        petal_area_ap=ap,
        hex_area_ahex=ahex,
        total_area_ages=ages,
        cm_dist_ucm=ucm,
        petal_area_inertia_jp=jp,
        total_mass_kg=m_tot,
        petal_mass_kg=m_pet,
        petal_inertia_ip=ip,
        sink_depth_m=sink_d,
        meniscus_force_n=f_men,
        weight_force_n=f_wt,
        eta_water_pas=eta,
        gamma_water_nm=gamma,
        diffusivity_dz=dz,
        tau_imbibition_s=tau_h,
        kh_dry_nm=kh_dry,
        kh_wet_nm=kh_wet,
        elastogravity_bg=bg,
    )


def simulate_seerose(p: SeeroseParams, t_max: float = 36.0) -> SeeroseResult:
    """Integriert das gekoppelte 6-Blatt-Imbibitions- und Entfaltungs-ODE-System."""
    g = compute_geometry(p)
    n = p.n_petals
    h_m = p.thickness_um * 1e-6
    lh = 15.0 * h_m

    # Blätter i = 0..5 entsprechen Blatt 1..6 (Blatt 1 zuunterst, Blatt 6 frei obenauf)
    delta_ov = np.radians(1.6)
    theta0 = np.array(
        [np.radians(p.theta0_top_deg) + (n - 1 - i) * delta_ov for i in range(n)],
        dtype=float,
    )
    theta_inf = np.radians(p.theta_inf_deg)
    theta_clear = np.radians(p.theta_clear_deg)
    dth_gate = np.radians(1.8)

    # Thermisch skalierte Viskoelastizitäts- und H-Brücken-Relaxationszeit
    eta_ref = water_viscosity_pas(20.0)
    visc_ratio = g.eta_water_pas / eta_ref
    tau_rel = 0.34 * g.tau_imbibition_s if np.isfinite(g.tau_imbibition_s) else 1e9
    tau_visc = 0.58 * visc_ratio * ((h_m / 105e-6) ** 0.5)
    zeta_rot = tau_visc * max(g.kh_wet_nm, 2.0e-6)
    k_contact = 18.0 * max(g.kh_dry_nm, 1.0e-5)

    def xi_of_t(t_val: float) -> float:
        if not np.isfinite(g.tau_imbibition_s) or t_val <= 0.0:
            return 0.0
        return float(min(1.0, np.sqrt(t_val / g.tau_imbibition_s)))

    def rhs(t_val: float, y: np.ndarray) -> np.ndarray:
        th = y[0:n]
        om = y[n : 2 * n]
        th_pl = y[2 * n : 3 * n]

        xi = xi_of_t(t_val)
        kap = float(bilayer_curvature(xi, h_m, p.hygro_strain_eps, p.alpha_wet_mod))
        b_rat = float(bilayer_stiffness_ratio(xi, p.alpha_wet_mod))
        kh_now = g.kh_dry_nm * b_rat

        # Poroelastische Einspannung: Solange Blatt i+1 noch über theta_clear = 96° klemmt,
        # hemmt der Anpressdruck die freie Faserquellung und H-Brücken-Lösung im Falz i darunter.
        clamp_gate = np.zeros(n, dtype=float)
        for i in range(n - 1):
            clamp_gate[i] = 1.0 / (1.0 + np.exp((theta_clear - th[i + 1]) / dth_gate))

        free_swell = 1.0 - 0.94 * clamp_gate
        dth_hygro = lh * kap * free_swell
        th_eq = np.maximum(0.0, th_pl - dth_hygro)

        # Bei ungeleimtem Küchenpapier saugen sich auch die Blätter selbst voll (4x Masse + Kapillar-Adhäsion)
        if p.paper_type == "tissue":
            m_eff = g.petal_mass_kg * (1.0 + 3.0 * xi)
            tau_cap_collapse = 1.6e-6 * xi
        else:
            m_eff = g.petal_mass_kg
            tau_cap_collapse = 0.0

        tau = -kh_now * (th - th_eq) - m_eff * G_ACC * g.cm_dist_ucm * np.cos(th) + tau_cap_collapse

        # Einseitige sterische Überlappung: Blatt i (unten) kann Blatt i+1 (oben) nicht durchdringen
        for i in range(n - 1):
            gate = clamp_gate[i]
            pen = (th[i + 1] + delta_ov) - th[i]
            if pen > 0.0 and gate > 1e-4:
                t_c = k_contact * gate * pen
                tau[i] += t_c
                tau[i + 1] -= 0.08 * t_c

        # Sanfte Wasseroberflächen-Auflage bei theta <= 2°
        water_stop = np.radians(2.0)
        mask_w = th < water_stop
        if np.any(mask_w):
            tau[mask_w] += 25.0 * max(g.kh_dry_nm, 1e-5) * (water_stop - th[mask_w]) - 3.0 * zeta_rot * om[mask_w]

        # Auflage auf der Blütenmitte beim Kollaps (theta <= 165°)
        mask_c = th > np.radians(165.0)
        if np.any(mask_c):
            tau[mask_c] -= 25.0 * max(g.kh_dry_nm, 1e-5) * (th[mask_c] - np.radians(165.0)) + 2.0 * zeta_rot * om[mask_c]

        dom = (tau - zeta_rot * om) / g.petal_inertia_ip
        dth_pl = (
            -(xi**2 / tau_rel) * free_swell * (th_pl - theta_inf)
            if np.isfinite(tau_rel)
            else np.zeros(n)
        )

        dy = np.empty_like(y)
        dy[0:n] = om
        dy[n : 2 * n] = dom
        dy[2 * n : 3 * n] = dth_pl
        return dy

    y0 = np.concatenate([theta0, np.zeros(n), theta0.copy()])
    t_eval = np.linspace(0.0, t_max, 721)
    sol = solve_ivp(
        rhs,
        [0.0, t_max],
        y0,
        t_eval=t_eval,
        method="BDF",
        rtol=1e-6,
        atol=1e-8,
    )

    xi_arr = np.array([xi_of_t(tv) for tv in sol.t])
    kap_arr = bilayer_curvature(xi_arr, h_m, p.hygro_strain_eps, p.alpha_wet_mod)
    th_deg = np.degrees(sol.y[0:n])
    th_mean = np.mean(th_deg, axis=0)
    th0_mean = float(np.mean(np.degrees(theta0)))
    bloom_frac = np.clip((th0_mean - th_mean) / (th0_mean - p.theta_inf_deg), 0.0, 1.0)

    # Vollblüte definiert als max_i theta_i(t) <= 15° (alle 6 Blätter weit offen)
    all_open_idx = np.where(np.max(th_deg, axis=0) <= 15.0)[0]
    t_open = float(sol.t[all_open_idx[0]]) if len(all_open_idx) > 0 else float("nan")

    return SeeroseResult(
        params=p,
        geom=g,
        t=sol.t,
        xi=xi_arr,
        kappa_hygro=np.asarray(kap_arr, dtype=float),
        theta_deg=th_deg,
        theta_mean_deg=th_mean,
        bloom_fraction=bloom_frac,
        t_open_90=t_open,
    )


def save_publication_svg(svg_path: Path) -> None:
    """Erzeugt die zweigeteilte Buch-Grafik (A: 6-Blatt-Kaskade, B: Varianten-Vergleich) für Anhang A."""
    res_std = simulate_seerose(make_paper_preset("copy", water_temp_c=20.0), t_max=36.0)
    res_warm = simulate_seerose(make_paper_preset("copy", water_temp_c=45.0), t_max=36.0)
    res_cold = simulate_seerose(make_paper_preset("copy", water_temp_c=5.0), t_max=36.0)
    res_card = simulate_seerose(make_paper_preset("cardstock", water_temp_c=20.0), t_max=36.0)
    res_tiss = simulate_seerose(make_paper_preset("tissue", water_temp_c=20.0), t_max=36.0)
    res_wax = simulate_seerose(make_paper_preset("copy", water_temp_c=20.0, wax_coated=True), t_max=36.0)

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

    # --- PLOT A: Sequenzielle 6-Blatt-Kaskade theta_6(t) -> ... -> theta_1(t) & Durchfeuchtung xi(t) ---
    ax1.set_facecolor("#f8fafc")
    colors_p = ["#94a3b8", "#64748b", "#0284c7", "#0891b2", "#ea580c", "#059669"]
    for idx in [5, 4, 3, 2, 1, 0]:
        lw = 2.2 if idx in (5, 0) else 1.45
        lbl = (
            "Blatt 6 (oben frei → startet!)"
            if idx == 5
            else ("Blatt 1 (unten → zuletzt)" if idx == 0 else f"Blatt {idx + 1}")
        )
        ax1.plot(res_std.t, res_std.theta_deg[idx], color=colors_p[idx], lw=lw, label=lbl)

    ax1.axhline(96.0, color="#d97706", lw=1.0, ls="--", alpha=0.88)
    ax1.text(13.6, 99.0, r"Freigabe $\theta_{\mathrm{clear}} = 96^\circ$ (Totpunkt 90°)", fontsize=6.6, color="#b45309", ha="right")

    # Sekundärkurve: Durchfeuchtungsgrad xi(t) skaliert auf 0..100 % (als gestrichelte blaue Kurve)
    ax1_r = ax1.twinx()
    ax1_r.plot(res_std.t, res_std.xi * 100.0, color="#2563eb", lw=1.5, ls="-.", alpha=0.75)
    ax1_r.set_ylabel(r"Durchfeuchtung $\xi = z_f/h$ [%]", color="#1d4ed8", fontsize=7.6)
    ax1_r.tick_params(axis="y", labelcolor="#1d4ed8", labelsize=7.0)
    ax1_r.set_ylim(0.0, 115.0)

    ax1.set_title("A. Blatt-für-Blatt-Kaskade (80–90 g/m², 20 °C)", fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Zeit auf dem Wasser t [s]")
    ax1.set_ylabel(r"Falzwinkel $\theta_i(t)$ [Grad] (0° = offen)")
    ax1.set_xlim(0.0, 14.0)
    ax1.set_ylim(0.0, 168.0)
    ax1.grid(True, color="#e2e8f0", lw=0.8)
    ax1.legend(loc="lower left", fontsize=6.2, ncol=2, framealpha=0.94, edgecolor="#cbd5e1")

    def fmt_s(val: float) -> str:
        return f"{val + 1e-9:.1f}".replace(".", ",")

    # --- PLOT B: Mittlerer Falzwinkel bar(theta)(t) der Experiment-Varianten ---
    ax2.set_facecolor("#f8fafc")
    ax2.plot(
        res_warm.t,
        res_warm.theta_mean_deg,
        color="#dc2626",
        lw=2.2,
        label=rf"Warmes Wasser 45 °C ($t_{{\mathrm{{auf}}}} = {fmt_s(res_warm.t_open_90)}$ s)",
    )
    ax2.plot(
        res_std.t,
        res_std.theta_mean_deg,
        color="#059669",
        lw=2.2,
        label=rf"Standard 80–90 g/m², 20 °C ($t_{{\mathrm{{auf}}}} = {fmt_s(res_std.t_open_90)}$ s)",
    )
    ax2.plot(
        res_cold.t,
        res_cold.theta_mean_deg,
        color="#2563eb",
        lw=2.0,
        ls="--",
        label=rf"Eiswasser 5 °C ($t_{{\mathrm{{auf}}}} = {fmt_s(res_cold.t_open_90)}$ s)",
    )
    ax2.plot(
        res_card.t,
        res_card.theta_mean_deg,
        color="#d97706",
        lw=2.0,
        ls="-.",
        label=rf"Tonpapier 160 g/m² ($t_{{\mathrm{{auf}}}} = {fmt_s(res_card.t_open_90)}$ s)",
    )
    ax2.plot(
        res_tiss.t,
        res_tiss.theta_mean_deg,
        color="#7c3aed",
        lw=1.8,
        ls=":",
        label="Küchenpapier (nass-schlaff, Kollaps)",
    )
    ax2.plot(
        res_wax.t,
        res_wax.theta_mean_deg,
        color="#64748b",
        lw=1.7,
        ls=(0, (3, 2)),
        label=r"Wachsmalstift unten ($\theta_c > 90^\circ$, zu)",
    )

    ax2.set_title("B. Forscher-Varianten: Temperatur, Papier & Wachs", fontweight="bold", color="#0f172a")
    ax2.set_xlabel("Zeit auf dem Wasser t [s]")
    ax2.set_ylabel("Mittlerer Falzwinkel θ̄(t) [Grad]")
    ax2.set_xlim(0.0, 34.0)
    ax2.set_ylim(0.0, 172.0)
    ax2.grid(True, color="#e2e8f0", lw=0.8)
    ax2.legend(loc="center right", fontsize=6.25, framealpha=0.94, edgecolor="#cbd5e1")

    fig.tight_layout(pad=0.82)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    print(f"SVG gespeichert unter: {svg_path}")


def print_variant_table() -> None:
    """Gibt alle Kennwerte der 6 Varianten für die Konsistenzprüfung mit Anhang A aus."""
    variants = [
        ("1. Standard 80 g/m², 20 °C", make_paper_preset("copy", 20.0)),
        ("2. Handwarm 80 g/m², 45 °C", make_paper_preset("copy", 45.0)),
        ("3. Eiskalt  80 g/m²,  5 °C", make_paper_preset("copy", 5.0)),
        ("4. Tonpapier 160 g/m², 20 °C", make_paper_preset("cardstock", 20.0)),
        ("5. Küchenpapier 38 g/m², 20 °C", make_paper_preset("tissue", 20.0)),
        ("6. Wachs-Boden 80 g/m², 20 °C", make_paper_preset("copy", 20.0, wax_coated=True)),
    ]
    for name, p in variants:
        r = simulate_seerose(p, t_max=36.0)
        g = r.geom
        t6_idx = np.where(r.theta_deg[5] <= 15.0)[0]
        t6 = float(r.t[t6_idx[0]]) if len(t6_idx) > 0 else float("nan")
        print(
            f"{name:30s} | h={p.thickness_um:5.1f}um, m={g.total_mass_kg*1e3:5.3f}g, "
            f"eta={g.eta_water_pas*1e3:4.2f}mPa*s, gamma={g.gamma_water_nm*1e3:4.1f}mN/m | "
            f"Dz={g.diffusivity_dz:.2e}m²/s, tau_h={g.tau_imbibition_s:5.2f}s, Bg={g.elastogravity_bg:6.3f} | "
            f"t_Blatt6={t6:4.2f}s, t_voll={r.t_open_90:5.2f}s, theta_end={r.theta_mean_deg[-1]:5.1f}°"
        )


def run_interactive(p: SeeroseParams) -> None:
    """Startet eine interaktive Draufsicht-Animation der aufblühenden 6-Blatt-Seerose."""
    if matplotlib.get_backend().lower() == "agg":
        return
    res = simulate_seerose(p, t_max=36.0)
    r0_mm = p.base_apothem_r0 * 1e3
    lp_mm = p.petal_length_lp * 1e3
    b0_mm = res.geom.hinge_width_b0 * 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.4))
    fig.suptitle("Experiment 16: Aufblühende Papier-Seerose", fontweight="bold")

    ax1.set_facecolor("#ecfeff")
    angles_deg = [-90.0, -30.0, 30.0, 90.0, 150.0, -150.0]
    hex_ang = np.radians([-60, 0, 60, 120, 180, -120, -60])
    R0_mm = r0_mm / np.cos(np.pi / 6.0)
    ax1.fill(R0_mm * np.cos(hex_ang), -R0_mm * np.sin(hex_ang), color="#fef9c3", ec="#1e293b", lw=1.5, zorder=2)

    u_grid = np.linspace(0.0, lp_mm, 24)
    half_w = 0.5 * b0_mm * (1.0 - (u_grid / lp_mm) ** 2)
    patches = []
    for k in range(6):
        (poly,) = ax1.fill([], [], color="#fdf4ff", ec="#1e293b", lw=1.4, zorder=3 + k)
        patches.append(poly)

    ax1.set_xlim(-46, 46)
    ax1.set_ylim(-46, 46)
    ax1.set_aspect("equal")
    ax1.set_title("Draufsicht auf die Wasserschale [mm]")
    ax1.grid(True, alpha=0.3)

    for idx in range(6):
        ax2.plot(res.t, res.theta_deg[idx], lw=1.6, label=f"Blatt {idx + 1}")
    (cursor,) = ax2.plot([0, 0], [0, 160], color="#dc2626", lw=1.5)
    ax2.set_xlim(0, 36.0)
    ax2.set_ylim(0, 160)
    ax2.set_xlabel("Zeit t [s]")
    ax2.set_ylabel("Falzwinkel θ_i(t) [Grad]")
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)

    frames = list(range(0, len(res.t), 4))

    def update(frame_idx: int):
        for k, ang_d in enumerate(angles_deg):
            th_rad = np.radians(res.theta_deg[k, frame_idx])
            proj_u = r0_mm + u_grid * np.cos(th_rad)
            px_loc = np.concatenate([proj_u, proj_u[::-1]])
            py_loc = np.concatenate([-half_w, half_w[::-1]])
            ca, sa = np.cos(np.radians(ang_d)), np.sin(np.radians(ang_d))
            gx = px_loc * ca - py_loc * sa
            gy = -(px_loc * sa + py_loc * ca)
            patches[k].set_xy(np.column_stack([gx, gy]))
        cursor.set_xdata([res.t[frame_idx], res.t[frame_idx]])
        return (*patches, cursor)

    _anim = FuncAnimation(fig, update, frames=frames, interval=35, blit=False, repeat=True)
    fig.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kapillar-hygromorphe Entfaltungssimulation der Papier-Seerose")
    parser.add_argument("--temp", type=float, default=20.0, help="Wassertemperatur T [°C] (z. B. 5, 20, 45)")
    parser.add_argument(
        "--paper",
        choices=["copy", "cardstock", "tissue"],
        default="copy",
        help="Papiersorte: copy (80–90 g/m²), cardstock (160 g/m²), tissue (38 g/m² Küchenpapier)",
    )
    parser.add_argument("--wax", action="store_true", help="Unterseite mit Wachs beschichten (theta_c = 108°)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Buch-Grafik unter assets/svg/student/")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_publication_svg(repo_root / "assets" / "svg" / "student" / "seerose_sim.svg")
        print_variant_table()
        return

    params = make_paper_preset(args.paper, water_temp_c=args.temp, wax_coated=args.wax)
    res = simulate_seerose(params, t_max=36.0)
    print(
        f"Sorte={params.paper_type} ({params.grammage:.0f} g/m², h={params.thickness_um:.0f} µm) | "
        f"T={params.water_temp_c:.1f} °C | tau_h={res.geom.tau_imbibition_s:.2f} s | "
        f"B_g={res.geom.elastogravity_bg:.3f} | Vollblüte t_auf={res.t_open_90:.2f} s | "
        f"Endwinkel={res.theta_mean_deg[-1]:.1f}°"
    )
    run_interactive(params)


if __name__ == "__main__":
    main()
