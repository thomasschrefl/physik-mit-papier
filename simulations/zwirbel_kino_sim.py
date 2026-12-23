#!/usr/bin/env python3
"""
zwirbel_kino_sim.py — Simulation zu Experiment Nr. 22: Das Zwirbel-Kino (Thaumatrop)

Modelliert die gekoppelte Mechanik, Aerodynamik und physiologische Optik einer
schnurangetriebenen Doppel-Papierscheibe (Thaumatrop, Ø 7,0 cm, R = 35,0 mm):
  1. Bifilarer / überverdrillter Doppelschnur-Antrieb (freie Schlaufenlänge L_0 = 10,0 cm,
     effektiver Verdrillradius r_e = 0,65 mm): Nichtlineare axiale Verkürzung
     Delta_L(phi) = L_0 - sqrt(L_0^2 - r_e^2 * phi^2) und Rückstellmoment aus virtueller
     Arbeit tau_str(phi, F) = -2 * F * r_e^2 * phi / sqrt(L_0^2 - r_e^2 * phi^2).
  2. Aerodynamisches Paddel-Bremsmoment einer um ihren Durchmesser rotierenden Kreisscheibe
     tau_aero(omega) = -(4/15) * rho_Luft * C_D * R^5 * |omega| * omega (R^-5/2-Drehzahlgrenze!)
     sowie hysteretischer Jo-Jo-Pumpzyklus (Ziehen beim Abwickeln, Lockerlassen beim Aufwickeln).
  3. Physiologische Optik: 4-stufiger retinaler de-Lange/Watson-Tiefpass H(f),
     Talbot-Plateau-Reflexionsmittelung und projektive Umkehrpunkt-Verweildauer
     Y(theta) = y_0 * cos(theta).

Aufruf:
  pixi run sim-zwirbel-kino
  pixi run python simulations/zwirbel_kino_sim.py --turns 22 --pull 3.5 --paper card
  pixi run python simulations/zwirbel_kino_sim.py --radius 60 --mode coast
  pixi run python simulations/zwirbel_kino_sim.py --save-svg
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_physik_papier")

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
from scipy.integrate import solve_ivp

RHO_AIR = 1.20            # Luftdichte bei 20 °C [kg/m^3]
CD_DISC_ROT = 0.68        # Effektiver Rotations-Widerstandsbeiwert im Eigenwirbel [-]
B_THREAD = 6.0e-8         # Viskose Faden-Eigendämpfung [N*m*s]

# Physiologische Optik (de-Lange / Watson 4-Stufen-Kaskade bei Zimmerbeleuchtung)
N_CASCADE = 4
TAU_EYE_S = 0.018         # Zeitkonstante je Kaskadenstufe [s] (T_int = n*tau_e = 72 ms)
R_BG = 0.88               # Reflexionsgrad helles Tonpapier [-]
R_INK = 0.08              # Reflexionsgrad schwarze Käfigstangen [-]
FLICKER_THRESH = 0.05     # Wahrnehmungsschwelle für Restflimmern (5 % Weber-Modulation)


@dataclass
class DiscPaperSpec:
    key: str
    label: str
    areal_mass_tot_gm2: float  # Gesamt-Flächenmasse der verklebten Doppelscheibe [g/m^2]
    color: str


PAPER_SPECS: dict[str, DiscPaperSpec] = {
    "single": DiscPaperSpec("single", "Einzellage Kopierpapier (80 g/m²)", 80.0, "#94a3b8"),
    "copy": DiscPaperSpec("copy", "Doppel-Kopierpapier (180 g/m²)", 180.0, "#2563eb"),
    "card": DiscPaperSpec("card", "Doppel-Tonpapier (2×160 g/m²)", 340.0, "#7c3aed"),
    "heavy": DiscPaperSpec("heavy", "Doppel-Karton B2 (2×250 g/m²)", 520.0, "#059669"),
}


@dataclass
class ThaumatropeParams:
    radius_m: float = 0.035          # Scheibenradius R [m] (Ø 7,0 cm)
    areal_mass_kgm2: float = 0.340   # Gesamt-Flächenmasse rho_A,tot [kg/m^2]
    loop_length_m: float = 0.100     # Freie Doppelschlaufenlänge je Seite L_0 [m]
    twist_radius_m: float = 6.5e-4   # Effektiver Bifilar-/Helixradius r_e [m]
    turns_init: float = 20.0         # Anfangsverdrillung N_0 [Umdrehungen]
    f_pull_n: float = 2.8            # Hand-Zugkraft beim Abwickeln [N]
    f_relax_n: float = 0.04          # Locker-Restspannung beim Neu-Aufwickeln [N]
    mode: str = "pump"               # 'pump' (Jo-Jo-Takt) oder 'coast' (konstanter Zug)

    @property
    def mass_kg(self) -> float:
        return self.areal_mass_kgm2 * np.pi * (self.radius_m**2)

    @property
    def inertia_x(self) -> float:
        return 0.25 * self.mass_kg * (self.radius_m**2)

    @property
    def c_aero(self) -> float:
        return (4.0 / 15.0) * RHO_AIR * CD_DISC_ROT * (self.radius_m**5)

    @property
    def lambda_rot_rad(self) -> float:
        return self.inertia_x / self.c_aero

    @property
    def phi_max(self) -> float:
        return self.loop_length_m / self.twist_radius_m


def cord_shortening_m(phi: np.ndarray | float, p: ThaumatropeParams) -> np.ndarray | float:
    """Axiale Verkürzung Delta_L(phi) je Seite [m]."""
    u = np.clip((p.twist_radius_m * np.asarray(phi)) / p.loop_length_m, -0.992, 0.992)
    return p.loop_length_m * (1.0 - np.sqrt(1.0 - u**2))


def hand_tension_n(phi: float, omega: float, p: ThaumatropeParams) -> float:
    """Hysteretische Hand-Zugkraft F(phi, omega) [N]."""
    if p.mode == "coast":
        return p.f_pull_n
    # Beim Abwickeln (phi * omega < 0): straff ziehen (F_pull);
    # kurz vor phi = 0 & beim Wiederaufwickeln (phi * omega > 0): locker lassen (F_relax).
    phase_prod = (phi * omega) / 60.0
    gate = 0.5 * (1.0 - np.tanh(phase_prod))
    return p.f_relax_n + (p.f_pull_n - p.f_relax_n) * gate


def string_torque_nm(phi: float, tension_n: float, p: ThaumatropeParams) -> float:
    """Nichtlineares Schnur-Rückstellmoment beider Seiten [N*m]."""
    u = np.clip((p.twist_radius_m * phi) / p.loop_length_m, -0.992, 0.992)
    denom = np.sqrt(1.0 - u**2)
    return -(2.0 * tension_n * (p.twist_radius_m**2) / p.loop_length_m) * (phi / denom)


def simulate_thaumatrope(p: ThaumatropeParams, t_end: float = 2.1, n_pts: int = 1400) -> dict[str, np.ndarray]:
    """Integriert die Bewegungsgleichung I_x * phi'' = tau_str - c_aero*|omega|*omega - b_s*omega."""
    phi0 = 2.0 * np.pi * p.turns_init
    c_a = p.c_aero
    ix = p.inertia_x

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        phi, omega = float(y[0]), float(y[1])
        f_hand = hand_tension_n(phi, omega, p)
        tau_s = string_torque_nm(phi, f_hand, p)
        tau_d = -c_a * abs(omega) * omega - B_THREAD * omega
        return [omega, (tau_s + tau_d) / ix]

    t_eval = np.linspace(0.0, t_end, n_pts)
    sol = solve_ivp(rhs, (0.0, t_end), [phi0, 0.0], t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)

    phi_arr = sol.y[0]
    omega_arr = sol.y[1]
    freq_hz = np.abs(omega_arr) / (2.0 * np.pi)
    turns_arr = phi_arr / (2.0 * np.pi)
    short_mm = 1e3 * cord_shortening_m(phi_arr, p)
    f_arr = np.array([hand_tension_n(ph, om, p) for ph, om in zip(phi_arr, omega_arr)])

    return {
        "t": sol.t,
        "phi": phi_arr,
        "turns": turns_arr,
        "omega": omega_arr,
        "freq_hz": freq_hz,
        "short_mm": short_mm,
        "tension_n": f_arr,
    }


def retinal_transfer_gain(freq_hz: np.ndarray | float) -> np.ndarray | float:
    """Amplitudengang |H(f)| des 4-stufigen de-Lange/Watson-Tiefpasses."""
    f = np.asarray(freq_hz, dtype=float)
    return (1.0 + (2.0 * np.pi * f * TAU_EYE_S) ** 2) ** (-0.5 * N_CASCADE)


def perceived_flicker_modulation(freq_hz: np.ndarray | float) -> np.ndarray | float:
    """Wahrgenommene Restflimmer-Modulation m_perc(f) [-] für Rechteckwechsel R_ink <-> R_bg."""
    r_mean = 0.5 * (R_BG + R_INK)
    a1 = (4.0 / np.pi) * 0.5 * (R_BG - R_INK)
    m_in = a1 / r_mean
    return m_in * retinal_transfer_gain(freq_hz)


def critical_fusion_frequency_hz(threshold: float = FLICKER_THRESH) -> float:
    """Analytische Flimmerfusionsfrequenz f_fus [Hz] bei Schwelle m_perc = threshold."""
    r_mean = 0.5 * (R_BG + R_INK)
    m_in = ((2.0 / np.pi) * (R_BG - R_INK)) / r_mean
    factor = (m_in / threshold) ** (2.0 / N_CASCADE) - 1.0
    return float(np.sqrt(max(factor, 0.0)) / (2.0 * np.pi * TAU_EYE_S))


def save_student_svg(out_path: Path) -> None:
    """Erzeugt den zweigeteilten Plot assets/svg/student/zwirbel_kino_sim.svg für Anhang A."""
    f_fus = critical_fusion_frequency_hz()

    # Drei Vergleichsläufe für Plot A
    p_card_pump = ThaumatropeParams(radius_m=0.035, areal_mass_kgm2=0.340, mode="pump")
    p_card_coast = ThaumatropeParams(radius_m=0.035, areal_mass_kgm2=0.340, mode="coast")
    p_large_pump = ThaumatropeParams(radius_m=0.065, areal_mass_kgm2=0.340, mode="pump")

    res_pump = simulate_thaumatrope(p_card_pump, t_end=3.2, n_pts=2000)
    res_coast = simulate_thaumatrope(p_card_coast, t_end=3.2, n_pts=2000)
    res_large = simulate_thaumatrope(p_large_pump, t_end=3.2, n_pts=2000)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8.6,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.6,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # =========================================================================
    # PLOT A: Zeitverlauf der Drehfrequenz f(t) im Jo-Jo-Pumpzyklus vs. Größe
    # =========================================================================
    f_fus_str = f"{f_fus:.1f}".replace(".", ",")
    ax1.axhspan(f_fus, 120.0, color="#dcfce7", alpha=0.65, label=f"Kino-Fusion ($f \\geq {f_fus_str}$ Hz)")
    ax1.axhline(f_fus, color="#059669", linestyle="--", linewidth=1.2)

    ax1.plot(
        res_pump["t"], res_pump["freq_hz"],
        color="#7c3aed", linewidth=2.1,
        label="Ø 7,0 cm Tonpapier (Pump-Takt)"
    )
    ax1.plot(
        res_coast["t"], res_coast["freq_hz"],
        color="#2563eb", linestyle="--", linewidth=1.45,
        label="Ø 7,0 cm ohne Lockerlassen"
    )
    ax1.plot(
        res_large["t"], res_large["freq_hz"],
        color="#ea580c", linestyle="-.", linewidth=1.6,
        label="Zu groß: Ø 13,0 cm ($R^{-5/2}$-Bremse)"
    )

    f_peak = float(np.max(res_pump["freq_hz"]))
    f_peak_str = f"{f_peak:.1f}".replace(".", ",")
    t_peak = float(res_pump["t"][int(np.argmax(res_pump["freq_hz"]))])
    y_max_ax1 = max(55.0, np.ceil(f_peak / 5.0) * 5.0 + 6.0)
    ax1.scatter([t_peak], [f_peak], color="#7c3aed", s=24, zorder=5)
    ax1.annotate(
        f"$f_{{\\max}} = {f_peak_str}$ Hz",
        xy=(t_peak, f_peak),
        xytext=(t_peak + 0.16, min(f_peak + 2.5, y_max_ax1 - 4.0)),
        fontsize=8.1, fontweight="bold", color="#5b21b6",
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0),
    )
    ax1.text(3.14, f_fus + 1.0, f"Fusionsschwelle {f_fus_str} Hz", ha="right", va="bottom",
             fontsize=7.7, fontweight="bold", color="#065f46")

    ax1.set_title("A. Schnur-Grenzzyklus & $R^{-5/2}$-Luftbremse ($N_0 = 20$)", fontweight="bold")
    ax1.set_xlabel("Zeit $t$ [s]")
    ax1.set_ylabel("Drehfrequenz $f(t) = |\\omega|/(2\\pi)$ [Hz]")
    ax1.set_xlim(0.0, 3.2)
    ax1.set_ylim(0.0, y_max_ax1)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper right", fontsize=7.3, framealpha=0.92)

    # =========================================================================
    # PLOT B: Retinale Flimmerdämpfung m_perc(f) & Radius-Skalierung f_max(R)
    # =========================================================================
    f_max_ax2 = max(48.0, np.ceil(f_peak / 5.0) * 5.0 + 4.0)
    f_grid = np.linspace(0.5, f_max_ax2, 400)
    m_perc_pct = 100.0 * perceived_flicker_modulation(f_grid)

    ax2.axvspan(f_fus, f_max_ax2, color="#dcfce7", alpha=0.55)
    ax2.plot(f_grid, m_perc_pct, color="#7c3aed", linewidth=2.2,
             label="Restflimmern $m_{\\mathrm{perc}}(f)$ im Auge")
    ax2.axhline(100.0 * FLICKER_THRESH, color="#059669", linestyle="--", linewidth=1.2,
                label="5-%-Fusionsschwelle ($f_{\\mathrm{fus}} = 16,8$ Hz)")

    # Markiere langsames Flackern (4 Hz) vs. Zwirbel-Kino-Spitze
    m_4hz = float(100.0 * perceived_flicker_modulation(4.0))
    m_peak = float(100.0 * perceived_flicker_modulation(f_peak))
    ax2.scatter([4.0, f_peak], [m_4hz, m_peak], color=["#ea580c", "#059669"], s=28, zorder=5)
    ax2.annotate(
        f"4 Hz: {m_4hz:.0f} % Flackern",
        xy=(4.0, m_4hz), xytext=(7.5, m_4hz + 8.0),
        fontsize=7.8, fontweight="bold", color="#c2410c",
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.0),
    )
    m_peak_str = f"{m_peak:.2f}".replace(".", ",")
    ax2.annotate(
        f"Ø 7 cm ({f_peak_str} Hz):\n{m_peak_str} % (ruhiges Bild!)",
        xy=(f_peak, m_peak), xytext=(f_peak - 33.0, 25.0),
        fontsize=7.7, fontweight="bold", color="#065f46",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0),
    )

    # Zweite Kurve (Inset): Spitzendrehzahl f_max im Dauerbetrieb (ab 2. Zug) als Funktion des Durchmessers 2R
    ax2_sub = ax2.inset_axes([0.52, 0.48, 0.44, 0.44])
    radii_mm = np.linspace(22.0, 65.0, 18)
    peaks_r = []
    for r_mm in radii_mm:
        pr = ThaumatropeParams(radius_m=r_mm * 1e-3, areal_mass_kgm2=0.340, mode="pump")
        sim_r = simulate_thaumatrope(pr, t_end=7.5, n_pts=3200)
        om_r = sim_r["omega"]
        rev_idx = np.where((om_r[:-1] < 0.0) & (om_r[1:] >= 0.0))[0]
        start_ss = int(rev_idx[0]) if len(rev_idx) > 0 else int(0.4 * len(om_r))
        peaks_r.append(float(np.max(sim_r["freq_hz"][start_ss:])))
    ax2_sub.plot(2.0 * radii_mm / 10.0, peaks_r, color="#2563eb", linewidth=1.7)
    ax2_sub.axhline(f_fus, color="#059669", linestyle="--", linewidth=1.0)
    ax2_sub.axvline(7.0, color="#7c3aed", linestyle=":", linewidth=1.1)
    ax2_sub.set_title("Dauer-Spitze $f_{\\max}$ vs. Ø [cm]", fontsize=7.1, fontweight="bold")
    ax2_sub.set_xlabel("Ø [cm]", fontsize=7.0)
    ax2_sub.set_ylabel("$f_{\\max}$ [Hz]", fontsize=7.0)
    ax2_sub.tick_params(labelsize=6.6)
    ax2_sub.grid(True, linestyle=":", alpha=0.5)

    ax2.set_title("B. Tiefpass-Filterung der Netzhaut & Größengrenze", fontweight="bold")
    ax2.set_xlabel("Drehfrequenz $f$ [Hz]")
    ax2.set_ylabel("Wahrgenommenes Restflimmern $m_{\\mathrm{perc}}$ [%]")
    ax2.set_xlim(0.0, f_max_ax2)
    ax2.set_ylim(0.0, 105.0)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="lower left", fontsize=7.2, framealpha=0.92)

    fig.tight_layout(pad=1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"[OK] SVG gespeichert unter: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation zum Zwirbel-Kino (Thaumatrop)")
    parser.add_argument("--radius", type=float, default=35.0, help="Scheibenradius R [mm] (Standard: 35.0)")
    parser.add_argument("--paper", choices=list(PAPER_SPECS.keys()), default="card",
                        help="Papieraufbau: single, copy, card (Standard), heavy")
    parser.add_argument("--length", type=float, default=100.0, help="Freie Schlaufenlänge L_0 [mm] (Standard: 100.0)")
    parser.add_argument("--turns", type=float, default=20.0, help="Anfangsverdrillung N_0 [Umdrehungen]")
    parser.add_argument("--pull", type=float, default=2.8, help="Hand-Zugkraft beim Abwickeln [N]")
    parser.add_argument("--relax", type=float, default=0.04, help="Restspannung beim Neu-Aufwickeln [N]")
    parser.add_argument("--mode", choices=["pump", "coast"], default="pump",
                        help="Antriebsmodus: pump (Jo-Jo-Takt) oder coast (konstanter Zug)")
    parser.add_argument("--save-svg", action="store_true", help="Erzeugt assets/svg/student/zwirbel_kino_sim.svg")
    args = parser.parse_args()

    if args.save_svg:
        repo_root = Path(__file__).resolve().parents[1]
        save_student_svg(repo_root / "assets" / "svg" / "student" / "zwirbel_kino_sim.svg")

    spec = PAPER_SPECS[args.paper]
    params = ThaumatropeParams(
        radius_m=args.radius * 1e-3,
        areal_mass_kgm2=spec.areal_mass_tot_gm2 * 1e-3,
        loop_length_m=args.length * 1e-3,
        turns_init=args.turns,
        f_pull_n=args.pull,
        f_relax_n=args.relax,
        mode=args.mode,
    )

    t_sim_end = max(3.2, 7.5 * ((args.radius / 35.0) ** 1.5))
    res = simulate_thaumatrope(params, t_end=t_sim_end, n_pts=max(1800, int(600 * t_sim_end)))
    f_fus = critical_fusion_frequency_hz()
    f_peak = float(np.max(res["freq_hz"]))
    om_arr = res["omega"]
    rev_idx = np.where((om_arr[:-1] < 0.0) & (om_arr[1:] >= 0.0))[0]
    if len(rev_idx) > 0:
        f_steady_peak = float(np.max(res["freq_hz"][int(rev_idx[0]):]))
    else:
        mask_steady = res["t"] >= 0.5 * t_sim_end
        f_steady_peak = float(np.max(res["freq_hz"][mask_steady]))
    fusion_duty = 100.0 * float(np.mean(res["freq_hz"] >= f_fus))
    min_turns = float(np.min(res["turns"]))
    short0_mm = float(res["short_mm"][0])
    m_at_peak = 100.0 * float(perceived_flicker_modulation(f_peak))

    print("=" * 72)
    print(f"Experiment 22: Zwirbel-Kino (Thaumatrop) — {spec.label}, R = {args.radius:.1f} mm, Modus: {args.mode}")
    print("-" * 72)
    print(f"  Scheibenmasse M          = {params.mass_kg * 1e3:.3f} g")
    print(f"  Trägheitsmoment I_x      = {params.inertia_x:.3e} kg*m^2")
    print(f"  Luftbremsfaktor c_aero   = {params.c_aero:.3e} N*m*s^2")
    print(f"  Abklingwinkel Lambda_rot = {params.lambda_rot_rad:.2f} rad ({params.lambda_rot_rad / (2*np.pi):.2f} Umdr.)")
    print(f"  Schnurverkürzung (Start) = {short0_mm:.2f} mm je Seite (bei N_0 = {args.turns:.1f})")
    print(f"  Start-Spitzendrehzahl    = {f_peak:.2f} Hz ({f_peak * 60.0:.0f} U/min)")
    print(f"  Dauerbetrieb-Spitze      = {f_steady_peak:.2f} Hz ({f_steady_peak * 60.0:.0f} U/min)")
    print(f"  1. Rückwickel-Minimum    = {min_turns:.2f} Umdrehungen")
    print(f"  Flimmerfusionsgrenze     = {f_fus:.2f} Hz (5-%-Schwelle)")
    print(f"  Restflimmern bei f_max   = {m_at_peak:.2f} % (Talbot-Plateau R_eff = {0.5*(R_BG+R_INK):.2f})")
    print(f"  Zeitanteil f >= f_fus    = {fusion_duty:.1f} % des 3,2-s-Intervalls")
    print("=" * 72)

    if _has_live_display() and not args.save_svg:
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(8.0, 5.4))
        ax_a.plot(res["t"], res["freq_hz"], color=spec.color, lw=2.0, label="Drehfrequenz $f(t)$")
        ax_a.axhline(f_fus, color="#059669", ls="--", label=f"Fusionsgrenze ({f_fus:.1f} Hz)")
        ax_a.set_ylabel("Frequenz $f$ [Hz]")
        ax_a.legend()
        ax_a.grid(True, alpha=0.4)

        ax_b.plot(res["t"], res["turns"], color="#2563eb", lw=1.8, label="Verdrillung $N(t)$ [Umdr.]")
        ax_b.axhline(0.0, color="#64748b", lw=0.8)
        ax_b.set_xlabel("Zeit $t$ [s]")
        ax_b.set_ylabel("Umdrehungen $N$")
        ax_b.legend()
        ax_b.grid(True, alpha=0.4)
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
