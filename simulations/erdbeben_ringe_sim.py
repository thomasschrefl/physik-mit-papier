#!/usr/bin/env python3
"""
erdbeben_ringe_sim.py — Simulation zu Experiment Nr. 21: Tanzende Erdbeben-Ringe (Resonanz)

Modelliert drei unten eingespannte, aufrechte kreisförmige Papier-Elastika-Ringe
(Ring A: L = 30,0 cm, Ring B: L = 21,0 cm, Ring C: L = 16,5 cm; Breite b = 20,0 mm)
auf einer horizontal angeregten Rüttel-Platte x_b(t) = A_b sin(2*pi*f*t):
  1. Nichtlineares statisches Elastika-Gleichgewicht unter Eigengewicht & optionaler
     Büroklammer-Dachmasse m_clip am Scheitel (s = L/2).
  2. Exakte Eigenwert- und Modalanalyse auf dem Tangentialraum der Inextensibilitäts-
     Schließbedingungen (inkl. P-Delta-Schwerekorrektur & Vergleich mit der geschlossenen
     Castigliano-/Rayleigh-Love-Theorie k_top,0 = [4*pi/(3*pi^2 - 16)] * EI / R^3).
  3. Nichtlineare Zeitbereichsintegration (viskoelastische Papierdämpfung + quadratischer
     Luftwiderstand) für Einzel-Anregung sowie ein 3-stufiges Erdbeben-Protokoll.

Aufruf:
  pixi run sim-erdbeben-ringe
  pixi run python simulations/erdbeben_ringe_sim.py --freq 4.60 --amp 3.0
  pixi run python simulations/erdbeben_ringe_sim.py --freq 1.83 --clip 0.40
  pixi run python simulations/erdbeben_ringe_sim.py --save-svg
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

def _has_live_display() -> bool:
    if "--save-svg" in os.sys.argv:
        return False
    wayland = os.environ.get("WAYLAND_DISPLAY")
    xdg_dir = os.environ.get("XDG_RUNTIME_DIR")
    if wayland and xdg_dir and Path(xdg_dir, wayland).exists():
        return True
    disp = os.environ.get("DISPLAY")
    if disp and Path("/tmp/.X11-unix").exists():
        return True
    return False


if not _has_live_display():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.optimize import minimize

G_ACCEL = 9.81          # Erdbeschleunigung [m/s^2]
RHO_AIR = 1.20          # Luftdichte bei 20 °C [kg/m^3]
C1_LOVE = 0.566423      # Exakter 1. Eigenwertfaktor sqrt(Lambda_1) des eingespannten Kreisrings
K_CASTIGLIANO = 4.0 * np.pi / (3.0 * (np.pi**2) - 16.0)  # = 0.923399...


@dataclass
class PaperSpec:
    name: str
    grammage_gm2: float   # Flächenmasse rho_A [g/m^2]
    thickness_um: float   # Papierdicke h [µm]
    e_modulus_gpa: float  # Elastizitätsmodul E [GPa]
    zeta_visco: float     # Interne viskoelastische Dämpfungsrate zeta_0 [-]


PAPER_PRESETS: dict[str, PaperSpec] = {
    "copy": PaperSpec("Normal-/Kopierpapier (80–90 g/m²)", 80.0, 105.0, 3.2, 0.030),
    "card": PaperSpec("Tonpapier (130 g/m²)", 130.0, 175.0, 3.6, 0.028),
}


@dataclass
class RingModalProps:
    label: str
    color: str
    perimeter_cm: float
    width_mm: float
    clip_mass_g: float
    radius_cm: float
    height_eq_cm: float
    width_eq_cm: float
    ring_mass_g: float
    ei_nm2: float
    k_top0_nm: float
    k_eff_nm: float
    m_eff_g: float
    f0_nograv_hz: float
    f1_hz: float
    f2_vert_hz: float
    gamma_top: float
    zeta_base: float
    cd_aero: float        # Quadratischer Luftwiderstands-Beiwert bezogen auf u_top [N/(m/s)^2]
    x_eq_m: np.ndarray    # Statische Gleichgewichtskontur x(s) [m]
    y_eq_m: np.ndarray    # Statische Gleichgewichtskontur y(s) [m]
    phi_x: np.ndarray     # Normierte Horizontal-Eigenform phi_x(s) mit phi_x(L/2) = 1
    phi_y: np.ndarray     # Zugehörige Vertikal-Eigenform phi_y(s)


def analyze_elastica_ring(
    label: str,
    color: str,
    perimeter_cm: float,
    paper: PaperSpec,
    width_mm: float = 20.0,
    clip_mass_g: float = 0.0,
    n_seg: int = 120,
) -> RingModalProps:
    """Löst das nichtlineare Elastika-Gleichgewicht und die exakte Eigenwertaufgabe."""
    length = perimeter_cm * 1e-2
    width = width_mm * 1e-3
    rho_a = paper.grammage_gm2 * 1e-3
    h_thick = paper.thickness_um * 1e-6
    e_mod = paper.e_modulus_gpa * 1e9

    ei = e_mod * width * (h_thick**3) / 12.0
    mu = rho_a * width
    radius = length / (2.0 * np.pi)
    ring_mass = mu * length
    m_clip = clip_mass_g * 1e-3
    ds = length / n_seg

    # Geschlossene analytische Referenzgrößen (gewichtsloser Kreisring)
    k_top0 = K_CASTIGLIANO * ei / (radius**3)
    m_eff0 = (2.0 / ((C1_LOVE**2) * (3.0 * (np.pi**2) - 16.0))) * ring_mass
    f0_nograv = (1.0 / (2.0 * np.pi)) * np.sqrt(k_top0 / (m_eff0 + m_clip))

    # 1. Nichtlineares statisches Gleichgewicht durch Minimierung der Gesamtenergie
    th_init = 2.0 * np.pi * (np.arange(n_seg) + 0.5) / n_seg

    def potential(th: np.ndarray) -> float:
        u_bend = 0.5 * (ei / ds) * (
            2.0 * (th[0] ** 2)
            + float(np.sum(np.diff(th) ** 2))
            + 2.0 * ((2.0 * np.pi - th[-1]) ** 2)
        )
        s_th = np.sin(th) * ds
        y_end = np.cumsum(s_th)
        y_mid = y_end - 0.5 * s_th
        u_grav = mu * ds * G_ACCEL * float(np.sum(y_mid)) + m_clip * G_ACCEL * float(
            y_end[n_seg // 2 - 1]
        )
        return u_bend + u_grav

    def grad_potential(th: np.ndarray) -> np.ndarray:
        g_b = np.zeros_like(th)
        g_b[0] = (ei / ds) * (3.0 * th[0] - th[1])
        g_b[1:-1] = (ei / ds) * (2.0 * th[1:-1] - th[:-2] - th[2:])
        g_b[-1] = (ei / ds) * (3.0 * th[-1] - th[-2] - 4.0 * np.pi)
        w_g = mu * ds * G_ACCEL * (n_seg - np.arange(n_seg) - 0.5) * ds
        w_g[: n_seg // 2] += m_clip * G_ACCEL * ds
        return g_b + w_g * np.cos(th)

    def closure(th: np.ndarray) -> np.ndarray:
        return np.array([np.sum(np.cos(th)) * ds, np.sum(np.sin(th)) * ds])

    def jac_closure(th: np.ndarray) -> np.ndarray:
        return np.vstack([-np.sin(th) * ds, np.cos(th) * ds])

    res = minimize(
        potential,
        th_init,
        jac=grad_potential,
        method="SLSQP",
        constraints={"type": "eq", "fun": closure, "jac": jac_closure},
        options={"ftol": 1e-14, "maxiter": 600},
    )
    th_eq = res.x

    # Gleichgewichtskontur (N+1 Knoten von s=0 bis s=L)
    x_nodes = np.concatenate([[0.0], np.cumsum(np.cos(th_eq) * ds)])
    y_nodes = np.concatenate([[0.0], np.cumsum(np.sin(th_eq) * ds)])
    height_eq_cm = float(y_nodes[n_seg // 2]) * 100.0
    width_eq_cm = float(np.max(x_nodes) - np.min(x_nodes)) * 100.0

    # 2. Exakte Lagrange-Hessematrix H_L und Massenmatrix M_mat auf dem Schließ-Unterraum
    j_mat = jac_closure(th_eq)
    g_u = grad_potential(th_eq)
    lam, _, _, _ = np.linalg.lstsq(j_mat.T, -g_u, rcond=None)

    diag_b = np.full(n_seg, 2.0 * ei / ds)
    diag_b[0] = 3.0 * ei / ds
    diag_b[-1] = 3.0 * ei / ds
    h_mat = (
        np.diag(diag_b)
        - np.diag(np.full(n_seg - 1, ei / ds), 1)
        - np.diag(np.full(n_seg - 1, ei / ds), -1)
    )
    w_g = mu * ds * G_ACCEL * (n_seg - np.arange(n_seg) - 0.5) * ds
    w_g[: n_seg // 2] += m_clip * G_ACCEL * ds
    h_mat += np.diag(
        -(w_g + lam[1] * ds) * np.sin(th_eq) - lam[0] * ds * np.cos(th_eq)
    )

    l_low = np.tril(np.ones((n_seg, n_seg)), -1) + 0.5 * np.eye(n_seg)
    jx_mid = l_low @ np.diag(-np.sin(th_eq) * ds)
    jy_mid = l_low @ np.diag(np.cos(th_eq) * ds)
    m_mat = (mu * ds) * (jx_mid.T @ jx_mid + jy_mid.T @ jy_mid) + np.diag(
        np.full(n_seg, (1.0 / 12.0) * mu * (ds**3))
    )
    if m_clip > 0.0:
        vx_top = np.zeros(n_seg)
        vy_top = np.zeros(n_seg)
        vx_top[: n_seg // 2] = -np.sin(th_eq[: n_seg // 2]) * ds
        vy_top[: n_seg // 2] = np.cos(th_eq[: n_seg // 2]) * ds
        m_mat += m_clip * (np.outer(vx_top, vx_top) + np.outer(vy_top, vy_top))

    _, _, vt = np.linalg.svd(j_mat)
    z_null = vt[2:].T

    evals, evecs = eigh(z_null.T @ h_mat @ z_null, z_null.T @ m_mat @ z_null)
    f1_hz = float(np.sqrt(max(0.0, evals[0])) / (2.0 * np.pi))
    f2_vert_hz = float(np.sqrt(max(0.0, evals[1])) / (2.0 * np.pi))

    # Eigenform 1 normiert auf Dach-Horizontalverschiebung phi_x(s = L/2) = +1
    dth_mode = z_null @ evecs[:, 0]
    l_nodes = np.tril(np.ones((n_seg, n_seg)))
    ux_end = l_nodes @ (-np.sin(th_eq) * ds * dth_mode)
    uy_end = l_nodes @ (np.cos(th_eq) * ds * dth_mode)
    ux_top_raw = float(ux_end[n_seg // 2 - 1])
    scale = 1.0 / ux_top_raw
    dth_mode *= scale
    phi_x = np.concatenate([[0.0], ux_end * scale])
    phi_y = np.concatenate([[0.0], uy_end * scale])

    # Dach-bezogene effektive Masse m_eff, Steifigkeit k_eff & Partizipationsfaktor Gamma_top
    m_eff = float(dth_mode @ m_mat @ dth_mode)
    k_eff = float(dth_mode @ h_mat @ dth_mode)
    ux_mid = jx_mid @ dth_mode
    l_exc = float((mu * ds) * np.sum(ux_mid) + m_clip * 1.0)
    gamma_top = l_exc / m_eff

    # Quadratischer Normal-Luftwiderstand des Bandes (Scheitel schneidet Luft längs!):
    # v_n(s) = du/dt * (phi(s) . e_n(s)) mit e_n = (-sin th, cos th)
    c_drag_plate = 1.95
    phi_x_mid = 0.5 * (phi_x[:-1] + phi_x[1:])
    phi_y_mid = 0.5 * (phi_y[:-1] + phi_y[1:])
    phi_n_mid = -phi_x_mid * np.sin(th_eq) + phi_y_mid * np.cos(th_eq)
    cd_aero = float(
        0.5 * RHO_AIR * c_drag_plate * width * np.sum(np.abs(phi_n_mid) ** 3) * ds
    )

    return RingModalProps(
        label=label,
        color=color,
        perimeter_cm=perimeter_cm,
        width_mm=width_mm,
        clip_mass_g=clip_mass_g,
        radius_cm=radius * 100.0,
        height_eq_cm=height_eq_cm,
        width_eq_cm=width_eq_cm,
        ring_mass_g=ring_mass * 1e3,
        ei_nm2=ei,
        k_top0_nm=k_top0,
        k_eff_nm=k_eff,
        m_eff_g=m_eff * 1e3,
        f0_nograv_hz=f0_nograv,
        f1_hz=f1_hz,
        f2_vert_hz=f2_vert_hz,
        gamma_top=gamma_top,
        zeta_base=paper.zeta_visco,
        cd_aero=cd_aero,
        x_eq_m=x_nodes,
        y_eq_m=y_nodes,
        phi_x=phi_x,
        phi_y=phi_y,
    )


def steady_state_amplitude_mm(
    ring: RingModalProps, freqs_hz: np.ndarray, base_amp_mm: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Berechnet den stationären Frequenzgang der relativen Dachamplitude |u_top| [mm]
    und der absoluten Raumamplitude |x_top| [mm] inkl. harmonischer Linearisierung
    des quadratischen Luftwiderstands F_d = c_d |du/dt| du/dt.
    """
    a_b = base_amp_mm * 1e-3
    omega_1 = 2.0 * np.pi * ring.f1_hz
    m_eff = ring.m_eff_g * 1e-3
    c_lin = 2.0 * ring.zeta_base * m_eff * omega_1

    rel_mm = np.zeros_like(freqs_hz, dtype=float)
    abs_mm = np.zeros_like(freqs_hz, dtype=float)

    for idx, f_hz in enumerate(freqs_hz):
        omega = 2.0 * np.pi * f_hz
        f_iner = m_eff * ring.gamma_top * (omega**2) * a_b
        stiff_diff = m_eff * (omega_1**2 - omega**2)

        # Fixpunktiteration für äquivalente Dämpfung c_eq(U) = c_lin + (8/(3*pi)) * c_d * omega * U
        u_amp = f_iner / np.hypot(stiff_diff, c_lin * omega + 1e-15)
        for _ in range(12):
            c_eq = c_lin + (8.0 / (3.0 * np.pi)) * ring.cd_aero * omega * u_amp
            u_amp = f_iner / np.hypot(stiff_diff, c_eq * omega + 1e-15)

        c_eq = c_lin + (8.0 / (3.0 * np.pi)) * ring.cd_aero * omega * u_amp
        u_complex = f_iner / (stiff_diff + 1j * c_eq * omega)
        x_abs_complex = a_b + u_complex

        rel_mm[idx] = abs(u_complex) * 1e3
        abs_mm[idx] = abs(x_abs_complex) * 1e3

    return rel_mm, abs_mm


def simulate_time_response(
    rings: list[RingModalProps],
    t_eval: np.ndarray,
    base_accel_fn,
) -> np.ndarray:
    """Integriert die nichtlinearen Dach-Bewegungsgleichungen u_top(t) aller Ringe."""
    n_r = len(rings)
    omega_1 = np.array([2.0 * np.pi * r.f1_hz for r in rings])
    m_eff = np.array([r.m_eff_g * 1e-3 for r in rings])
    zeta_0 = np.array([r.zeta_base for r in rings])
    cd_aero = np.array([r.cd_aero for r in rings])
    gamma = np.array([r.gamma_top for r in rings])
    r_char = np.array([r.radius_cm * 1e-2 for r in rings])

    def rhs(t: float, state: np.ndarray) -> np.ndarray:
        u = state[0::2]
        v = state[1::2]
        xb_ddot = base_accel_fn(t)
        # Schwache kubische Elastika-Versteifung bei sehr großen Ausschlägen (u / R)^2
        stiff_nl = (omega_1**2) * u * (1.0 + 0.35 * ((u / r_char) ** 2))
        damp = 2.0 * zeta_0 * omega_1 * v + (cd_aero / m_eff) * np.abs(v) * v
        acc = -stiff_nl - damp - gamma * xb_ddot
        out = np.empty_like(state)
        out[0::2] = v
        out[1::2] = acc
        return out

    sol = solve_ivp(
        rhs,
        (float(t_eval[0]), float(t_eval[-1])),
        np.zeros(2 * n_r),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
        max_step=0.004,
    )
    return sol.y[0::2] * 1e3  # [n_rings, len(t_eval)] in mm


def build_ring_suite(paper_key: str = "copy", clip_g: float = 0.0) -> list[RingModalProps]:
    paper = PAPER_PRESETS[paper_key]
    ring_a = analyze_elastica_ring("Ring A (30,0 cm)", "#7c3aed", 30.0, paper)
    label_b = (
        f"Ring B (21,0 cm + {clip_g:.2f} g)"
        if clip_g > 0.0
        else "Ring B (21,0 cm)"
    )
    ring_b = analyze_elastica_ring(label_b, "#2563eb", 21.0, paper, clip_mass_g=clip_g)
    ring_c = analyze_elastica_ring("Ring C (16,5 cm)", "#059669", 16.5, paper)
    return [ring_a, ring_b, ring_c]


def export_book_svg(out_path: Path) -> None:
    """Erzeugt den zweigeteilten Vektorplot assets/svg/student/erdbeben_ringe_sim.svg."""
    paper = PAPER_PRESETS["copy"]
    ring_a = analyze_elastica_ring("Ring A (30,0 cm)", "#7c3aed", 30.0, paper)
    ring_b = analyze_elastica_ring("Ring B (21,0 cm)", "#2563eb", 21.0, paper)
    ring_c = analyze_elastica_ring("Ring C (16,5 cm)", "#059669", 16.5, paper)
    ring_b_clip = analyze_elastica_ring(
        "Ring B + Klammer (0,40 g)", "#ea580c", 21.0, paper, clip_mass_g=0.40
    )

    base_amp_mm = 3.0
    freqs = np.linspace(0.35, 10.8, 700)
    rel_a, abs_a = steady_state_amplitude_mm(ring_a, freqs, base_amp_mm)
    rel_b, _ = steady_state_amplitude_mm(ring_b, freqs, base_amp_mm)
    rel_c, _ = steady_state_amplitude_mm(ring_c, freqs, base_amp_mm)
    rel_bc, _ = steady_state_amplitude_mm(ring_b_clip, freqs, base_amp_mm)

    # Plot B: 3-stufiges Erdbeben-Protokoll (konstanter Hub A_b = 3,0 mm, Frequenzstufen f_A -> f_B -> f_C)
    t_grid = np.linspace(0.0, 5.4, 2200)
    t1, t2 = 2.0, 3.8
    f_step1, f_step2, f_step3 = ring_a.f1_hz, ring_b.f1_hz, ring_c.f1_hz

    # Glatter Phasenübergang phi(t) = int 2*pi*f(t) dt mit sanfter 80-ms-Rampe
    def freq_profile(t: float) -> tuple[float, float]:
        w = 0.035
        s12 = 0.5 * (1.0 + np.tanh((t - t1) / w))
        s23 = 0.5 * (1.0 + np.tanh((t - t2) / w))
        f_t = f_step1 + (f_step2 - f_step1) * s12 + (f_step3 - f_step2) * s23
        df_dt = (
            (f_step2 - f_step1) * 0.5 / (w * (np.cosh((t - t1) / w) ** 2))
            + (f_step3 - f_step2) * 0.5 / (w * (np.cosh((t - t2) / w) ** 2))
        )
        return f_t, df_dt

    # Vorab Phase auf feinem Gitter integrieren für exakte Plattenbeschleunigung
    t_fine = np.linspace(0.0, 5.4, 10801)
    f_vals = np.empty_like(t_fine)
    df_vals = np.empty_like(t_fine)
    for i, tv in enumerate(t_fine):
        f_vals[i], df_vals[i] = freq_profile(float(tv))
    dt_f = t_fine[1] - t_fine[0]
    phase_fine = np.cumsum(2.0 * np.pi * f_vals) * dt_f
    phase_fine -= phase_fine[0]
    a_b_m = base_amp_mm * 1e-3
    omega_fine = 2.0 * np.pi * f_vals
    domega_fine = 2.0 * np.pi * df_vals
    xb_ddot_fine = a_b_m * (
        domega_fine * np.cos(phase_fine) - (omega_fine**2) * np.sin(phase_fine)
    )

    def base_acc_interp(t: float) -> float:
        return float(np.interp(t, t_fine, xb_ddot_fine))

    u_time = simulate_time_response([ring_a, ring_b, ring_c], t_grid, base_acc_interp)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.4,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.5,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.55), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    def _c(val: float) -> str:
        return f"{val:.2f}".replace(".", ",")

    # --- Plot A: Selektive Resonanzkurven & Büroklammer-Verstimmung ---
    ax1.plot(freqs, rel_a, color="#7c3aed", lw=2.1, label=f"Ring A (30 cm): {_c(ring_a.f1_hz)} Hz")
    ax1.plot(freqs, rel_b, color="#2563eb", lw=2.1, label=f"Ring B (21 cm): {_c(ring_b.f1_hz)} Hz")
    ax1.plot(freqs, rel_c, color="#059669", lw=2.1, label=f"Ring C (16,5 cm): {_c(ring_c.f1_hz)} Hz")
    ax1.plot(
        freqs,
        rel_bc,
        color="#ea580c",
        lw=1.8,
        ls="--",
        label=f"Ring B + 0,40 g Klammer: {_c(ring_b_clip.f1_hz)} Hz",
    )
    ax1.plot(
        freqs,
        abs_a,
        color="#94a3b8",
        lw=1.2,
        ls=":",
        label=r"Ring A absolut im Raum $|\hat{x}_{\mathrm{top}}|$",
    )
    ax1.axhline(base_amp_mm, color="#64748b", lw=0.9, ls="-.")
    ax1.text(
        6.15,
        base_amp_mm + 1.5,
        r"Hub $A_b = 3\,$mm",
        ha="center",
        fontsize=7.3,
        color="#475569",
        bbox={"facecolor": "#ffffff", "edgecolor": "none", "pad": 0.8, "alpha": 0.88},
    )

    # Verschiebungspfeil durch Büroklammer
    peak_b = float(np.max(rel_b))
    peak_bc = float(np.max(rel_bc))
    ax1.annotate(
        "Dach-Klammer\n(−2,74 Hz)",
        xy=(ring_b_clip.f1_hz + 0.18, peak_bc * 0.78),
        xytext=(3.40, peak_bc * 0.80),
        fontsize=7.3,
        fontweight="bold",
        color="#c2410c",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.4},
    )

    ax1.set_title("A. Resonanz-Selektivität & Dachmasse ($A_b = 3{,}0\\,\\mathrm{mm}$)", fontweight="bold")
    ax1.set_xlabel("Anregungsfrequenz $f$ [Hz]")
    ax1.set_ylabel(r"Dach-Amplitude $|\hat{u}_{\mathrm{top}}|$ [mm]")
    ax1.set_xlim(0.35, 10.8)
    ax1.set_ylim(0.0, max(float(np.max(rel_c)), peak_bc) * 1.13)
    ax1.grid(True, color="#e2e8f0", lw=0.7)
    ax1.legend(loc="upper right", fontsize=7.1, framealpha=0.93)

    # --- Plot B: 3-stufiges Zeitbereichs-Erdbeben ---
    ax2.axvspan(0.0, t1, color="#f5f3ff", alpha=0.85)
    ax2.axvspan(t1, t2, color="#eff6ff", alpha=0.85)
    ax2.axvspan(t2, 5.4, color="#ecfdf5", alpha=0.85)
    ax2.axvline(t1, color="#94a3b8", lw=0.9, ls="--")
    ax2.axvline(t2, color="#94a3b8", lw=0.9, ls="--")

    ax2.plot(t_grid, u_time[0], color="#7c3aed", lw=1.55, label="Ring A (30,0 cm)")
    ax2.plot(t_grid, u_time[1], color="#2563eb", lw=1.45, label="Ring B (21,0 cm)")
    ax2.plot(t_grid, u_time[2], color="#059669", lw=1.35, label="Ring C (16,5 cm)")

    y_lim = max(32.0, float(np.max(np.abs(u_time))) * 1.22)
    ax2.text(1.0, y_lim * 0.84, f"Langsam\n{_c(f_step1)} Hz → A!", ha="center", fontsize=7.5, fontweight="bold", color="#6d28d9")
    ax2.text(2.9, y_lim * 0.84, f"Mittel\n{_c(f_step2)} Hz → B!", ha="center", fontsize=7.5, fontweight="bold", color="#1d4ed8")
    ax2.text(4.6, y_lim * 0.84, f"Schnell\n{_c(f_step3)} Hz → C!", ha="center", fontsize=7.5, fontweight="bold", color="#047857")

    ax2.set_title("B. Stufen-Rütteltest im Zeitbereich ($A_b = 3{,}0\\,\\mathrm{mm}$)", fontweight="bold")
    ax2.set_xlabel("Zeit $t$ [s]")
    ax2.set_ylabel(r"Relative Dachauslenkung $u_{\mathrm{top}}(t)$ [mm]")
    ax2.set_xlim(0.0, 5.4)
    ax2.set_ylim(-y_lim, y_lim)
    ax2.grid(True, color="#e2e8f0", lw=0.7)
    ax2.legend(loc="lower right", fontsize=7.3, framealpha=0.93)

    fig.tight_layout(pad=0.9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)

    # Kenndaten-Übersicht für Konsole & Konsistenzprüfung
    print(f"SVG gespeichert: {out_path}")
    for r in [ring_a, ring_b, ring_c, ring_b_clip]:
        rel_pk, _ = steady_state_amplitude_mm(r, np.array([r.f1_hz]), base_amp_mm)
        print(
            f"  {r.label:26s} | 2R={2*r.radius_cm:4.2f} cm, H_eq={r.height_eq_cm:4.2f} cm, W_eq={r.width_eq_cm:4.2f} cm"
            f" | M={r.ring_mass_g:4.3f} g, m_eff={r.m_eff_g:4.3f} g | k0={r.k_top0_nm:6.4f}, k_eff={r.k_eff_nm:6.4f} N/m"
            f" | f0(no-g)={r.f0_nograv_hz:5.2f} Hz, f1={r.f1_hz:5.2f} Hz, f2={r.f2_vert_hz:5.2f} Hz"
            f" | Gamma={r.gamma_top:5.3f} | u_max(3mm)=±{rel_pk[0]:4.1f} mm"
        )


def run_interactive(freq_hz: float, amp_mm: float, clip_g: float, paper_key: str) -> None:
    """Interaktive Darstellung bzw. Textzusammenfassung im Headless-Terminal."""
    rings = build_ring_suite(paper_key, clip_g)
    omega = 2.0 * np.pi * freq_hz
    a_b_m = amp_mm * 1e-3

    print(
        f"=== Tanzende Erdbeben-Ringe ({PAPER_PRESETS[paper_key].name}, "
        f"f = {freq_hz:.2f} Hz, Hub A_b = ±{amp_mm:.1f} mm) ==="
    )
    for r in rings:
        if r.k_eff_nm <= 0.0:
            print(
                f"  {r.label:24s}: k_eff = {r.k_eff_nm:5.3f} N/m <= 0 -> [statisch eingeknickt unter Dachlast!]"
            )
            continue
        rel_amp, abs_amp = steady_state_amplitude_mm(r, np.array([freq_hz]), amp_mm)
        print(
            f"  {r.label:24s}: f_1 = {r.f1_hz:5.2f} Hz (H = {r.height_eq_cm:4.2f} cm, "
            f"k_eff = {r.k_eff_nm:5.3f} N/m) -> |u_top| = ±{rel_amp[0]:4.1f} mm "
            f"(im Raum |x_top| = ±{abs_amp[0]:4.1f} mm)"
        )

    if matplotlib.get_backend().lower() == "agg":
        return

    t_sim = np.linspace(0.0, 6.0, 900)
    u_mm = simulate_time_response(
        rings, t_sim, lambda t: -(omega**2) * a_b_m * np.sin(omega * t)
    )
    centers_cm = [-9.5, 2.5, 11.5]

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.set_aspect("equal")
    ax.set_xlim(-18.5, 15.5)
    ax.set_ylim(-1.8, 12.5)
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_title(f"Tanzende Erdbeben-Ringe — Rüttelfrequenz f = {freq_hz:.2f} Hz (Hub ±{amp_mm:.1f} mm)")
    ax.grid(True, alpha=0.3)

    board_line, = ax.plot([], [], lw=6, color="#d97706", solid_capstyle="round")
    ring_lines = [ax.plot([], [], lw=2.6, color=r.color, label=f"{r.label} ({r.f1_hz:.2f} Hz)")[0] for r in rings]
    ax.legend(loc="upper right", fontsize=8.5)

    def update(frame: int):
        t = t_sim[frame]
        xb_cm = (amp_mm * 0.1) * np.sin(omega * t)
        board_line.set_data([-15.0 + xb_cm, 15.0 + xb_cm], [0.0, 0.0])
        for idx, r in enumerate(rings):
            u_cm = u_mm[idx, frame] * 0.1
            x_ring = centers_cm[idx] + xb_cm + r.x_eq_m * 100.0 + r.phi_x * u_cm
            y_ring = r.y_eq_m * 100.0 + r.phi_y * u_cm
            ring_lines[idx].set_data(x_ring, y_ring)
        return [board_line, *ring_lines]

    _anim = FuncAnimation(fig, update, frames=len(t_sim), interval=20, blit=True)
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulation zu Experiment 21: Tanzende Erdbeben-Ringe (Resonanz)"
    )
    parser.add_argument("--freq", type=float, default=1.81, help="Rüttelfrequenz f [Hz]")
    parser.add_argument("--amp", type=float, default=3.0, help="Platten-Amplitude A_b [mm]")
    parser.add_argument(
        "--clip",
        type=float,
        default=0.0,
        help="Dach-Büroklammer auf Ring B [g] (z. B. 0.40)",
    )
    parser.add_argument(
        "--paper",
        choices=list(PAPER_PRESETS.keys()),
        default="copy",
        help="Papiersorte: copy (80 g/m²) oder card (130 g/m² Tonpapier)",
    )
    parser.add_argument(
        "--save-svg",
        action="store_true",
        help="Erzeugt assets/svg/student/erdbeben_ringe_sim.svg",
    )
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        out_svg = repo_root / "assets" / "svg" / "student" / "erdbeben_ringe_sim.svg"
        export_book_svg(out_svg)
    else:
        run_interactive(args.freq, args.amp, args.clip, args.paper)


if __name__ == "__main__":
    main()
