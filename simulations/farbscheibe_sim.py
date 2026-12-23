#!/usr/bin/env python3
"""
farbscheibe_sim.py — Simulation zu Experiment Nr. 23: Farben aus Schwarz-Weiß! (Benham-Scheibe)

Modelliert die gekoppelte Kreisel-Rotationsdynamik und retinale Raum-Zeit-Farbverarbeitung
eines aus weißem Papier, Pappe und einem Zahnstocher gebauten Benham-Kreisels (Ø 7,2 cm, R = 36,0 mm):
  1. Rotationsdynamik & Lagrange-Schlafkreisel-Stabilität:
     - Laminare von-Kármán-Grenzschichtreibung an beiden Scheibenseiten (von Kármán 1921, Cochran 1934):
       tau_vk(omega) = -0.6159 * pi * rho_Luft * sqrt(nu_Luft) * R^4 * |omega|^(1/2) * omega
     - Coulomb-Spitzenreibung am gerundeten Zahnstocher-Auflagepunkt (r_tip = 0,28 mm):
       tau_piv = -(2/3) * mu_p * M * g * r_tip * sgn(omega)
     - Lagrange-Stabilitätsschwelle des aufrechten („schlafenden“) Kreisels:
       f_sleep(h_cm) = sqrt(4 * M * g * h_cm * I_x,tip(h_cm)) / (2 * pi * I_z)
       Erklärt quantitativ die 1,0-cm-Regel: Bei h_cm = 10 mm liegt f_sleep = 3,54 Hz sicher
       unterhalb des Benham-Farbfensters (5–11 Hz), bei h_cm = 30 mm kippt der Kreisel schon
       bei 10,88 Hz vor Erreichen des Farbmaximums!
  2. Retinale Zentrum-Umfeld-Dynamik & Naka-Rushton-Shunting (Fechner-Benham-Effekt):
     - Räumliche Trennung dünner schwarzer Bögen (w = 0,85 mm): Das rezeptive Feldzentrum sieht
       auf dem Bogen R_ink = 0,06, das breitere Horizontalzellen-Umfeld mittelt über die
       weißen Zwischenräume mit Füllfaktor eta = 0,28 auf I_S = (1 - eta)*R_bg + eta*R_ink.
     - 4-stufige Tiefpasskaskaden mit physiologischer L/M/S-Latenzstaffelung
       tau_C = (5,5; 8,0; 11,0) ms, tau_S = (4,0; 11,0; 21,0) ms und divisiver
       Horizontalzellen-Hemmung r_c(t) = C_c(t) / (sigma_0 / E + S_c(t)).
     - Liefert ohne künstliche Zusatzfilter das Bandpass-Maximum bei f_opt ≈ 6,7 Hz, das
       Talbot-Plateau-Grau oberhalb >16 Hz, die Farbumkehr bei Drehrichtungswechsel sowie das
       Verblassen im Dämmerlicht (E << 1) und bei breiten Vollblöcken (eta -> 1).

Aufruf:
  pixi run sim-farbscheibe
  pixi run python simulations/farbscheibe_sim.py --f0 20 --height-mm 10 --direction cw
  pixi run python simulations/farbscheibe_sim.py --cycles 2 --direction ccw --light bright
  pixi run python simulations/farbscheibe_sim.py --save-svg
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

# Physikalische Konstanten (Luft bei 20 °C, Erdschwere)
G_ACC = 9.81               # Erdbeschleunigung [m/s^2]
RHO_AIR = 1.20             # Luftdichte [kg/m^3]
NU_AIR = 1.52e-5           # Kinematische Viskosität der Luft [m^2/s]
KARMAN_COEFF = 0.6159      # Exakter Cochran/von-Kármán-Momentenbeiwert je Scheibenseite [-]

# Optische Reflexionsgrade & retinale Zeitkonstanten (Grünfeld & Spitzer, Vision Res. 35, 275, 1995 / Naka-Rushton)
R_BG = 0.92                # Reflexionsgrad reinweißes Kopierpapier [-]
R_INK = 0.06               # Reflexionsgrad schwarze Druckfarbe [-]
N_RETINA = 4               # Stufenzahl der retinalen Tiefpasskaskaden [-]
SIGMA_HALF = 0.25          # Halbsättigungskonstante sigma_0 bei hellem Tages-/Lampenlicht (E = 1) [-]

CONE_TIMES_S: dict[str, tuple[float, float]] = {
    # Kanal: (tau_Center [s], tau_Surround [s])
    "L": (0.0055, 0.0040),
    "M": (0.0080, 0.0110),
    "S": (0.0110, 0.0210),
}

LIGHT_LEVELS: dict[str, float] = {
    "bright": 1.00,        # Helle Schreibtischlampe / Fenster-Tageslicht (~1000 lx)
    "room": 0.30,          # Normales Zimmerlicht (~250 lx)
    "dim": 0.08,           # Dämmerlicht / dunkle Zimmerecke (~40 lx)
}

BENHAM_SECTORS_DEG: list[tuple[float, float]] = [
    (0.0, 45.0),           # Ring 1 (innen, r = 10,5..14,1 mm)
    (45.0, 90.0),          # Ring 2 (Mitte-innen, r = 16,8..20,4 mm)
    (90.0, 135.0),         # Ring 3 (Mitte-außen, r = 23,1..26,7 mm)
    (135.0, 180.0),        # Ring 4 (außen, r = 29,4..33,0 mm)
]


@dataclass
class BenhamTopParams:
    radius_m: float = 0.036          # Scheibenradius R [m] (Ø 7,2 cm)
    areal_mass_kgm2: float = 0.360   # Kopierpapier (80 g/m²) + dünne Pappe (280 g/m²) [kg/m²]
    hub_mass_kg: float = 0.18e-3     # 2 Stütz-Ringe Ø 2,0 cm (oben & unten) [kg]
    hub_radius_m: float = 0.010      # Radius der Stütz-Ringe [m]
    shaft_mass_kg: float = 0.12e-3   # Runder Holz-Zahnstocher (65 mm) [kg]
    tip_radius_m: float = 0.28e-3    # Effektiver Spitzen-Kontaktradius r_tip [m]
    mu_pivot: float = 0.16           # Gleitreibungszahl Holzspitze auf glattem Tisch [-]
    height_cm_m: float = 0.010       # Schwerpunkthöhe über der Spitze h_cm [m] (1,0 cm!)
    f0_hz: float = 20.0              # Startdrehzahl beim Finger-Zwirbeln [Hz]
    cw: bool = True                  # True = im Uhrzeigersinn (rechts herum)
    m_cycles: int = 1                # Musterperioden pro Umdrehung (1 = Klassik, 2 = Doppel-Takt)
    illuminance_rel: float = 1.0     # Relative Beleuchtungsstärke E [-]
    eta_fill: float = 0.28           # Lokaler Linien-Füllfaktor im Horizontalzellen-Umfeld [-]

    @property
    def disc_mass_kg(self) -> float:
        return self.areal_mass_kgm2 * np.pi * (self.radius_m**2)

    @property
    def total_mass_kg(self) -> float:
        return self.disc_mass_kg + self.hub_mass_kg + self.shaft_mass_kg

    @property
    def inertia_z(self) -> float:
        return 0.5 * self.disc_mass_kg * (self.radius_m**2) + 0.5 * self.hub_mass_kg * (self.hub_radius_m**2)

    def inertia_x_tip(self, h_m: float | None = None) -> float:
        h = self.height_cm_m if h_m is None else h_m
        i_cm = 0.25 * self.disc_mass_kg * (self.radius_m**2) + 0.25 * self.hub_mass_kg * (self.hub_radius_m**2)
        return i_cm + self.total_mass_kg * (h**2)

    def f_sleep_hz(self, h_m: float | None = None) -> float:
        h = self.height_cm_m if h_m is None else h_m
        ix = self.inertia_x_tip(h)
        omega_crit = np.sqrt(4.0 * self.total_mass_kg * G_ACC * h * ix) / self.inertia_z
        return float(omega_crit / (2.0 * np.pi))

    @property
    def c_karman(self) -> float:
        return KARMAN_COEFF * np.pi * RHO_AIR * np.sqrt(NU_AIR) * (self.radius_m**4)

    @property
    def tau_pivot_nm(self) -> float:
        return (2.0 / 3.0) * self.mu_pivot * self.total_mass_kg * G_ACC * self.tip_radius_m


def simulate_spindown(p: BenhamTopParams, t_max: float = 45.0, n_pts: int = 1800) -> dict[str, np.ndarray]:
    """Integriert I_z * d(omega)/dt = -c_vk * omega^(3/2) - tau_piv bis zum Stillstand."""
    omega0 = 2.0 * np.pi * p.f0_hz
    iz = p.inertia_z
    c_vk = p.c_karman
    tau_p = p.tau_pivot_nm

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        w = float(y[0])
        if w <= 0.0:
            return [-tau_p / iz]
        return [-(c_vk * (w**1.5) + tau_p) / iz]

    def stop_event(_t: float, y: np.ndarray) -> float:
        return float(y[0])

    stop_event.terminal = True  # type: ignore[attr-defined]
    stop_event.direction = -1   # type: ignore[attr-defined]

    t_eval = np.linspace(0.0, t_max, n_pts)
    sol = solve_ivp(rhs, (0.0, t_max), [omega0], t_eval=t_eval, events=stop_event, rtol=1e-7, atol=1e-9)
    t_arr = sol.t
    omega_arr = np.maximum(sol.y[0], 0.0)
    f_arr = omega_arr / (2.0 * np.pi)
    re_arr = omega_arr * (p.radius_m**2) / NU_AIR
    return {"t": t_arr, "omega": omega_arr, "f_hz": f_arr, "re_r": re_arr}


def compute_benham_opponent(
    freqs_rot_hz: np.ndarray | float,
    cw: bool = True,
    m_cycles: int = 1,
    illuminance_rel: float = 1.0,
    eta_fill: float = 0.28,
    n_phase: int = 1024,
) -> dict[str, np.ndarray]:
    """
    Berechnet die normierten L/M/S-Antworten und Gegenfarbsignale (Delta_RG, Delta_BY, Chroma)
    für alle 4 Benham-Ringgruppen über der Rotationsfrequenz f_rot [Hz].
    """
    f_arr = np.atleast_1d(np.asarray(freqs_rot_hz, dtype=float))
    u = np.linspace(0.0, 1.0, n_phase, endpoint=False)
    sigma_eff = SIGMA_HALF / max(illuminance_rel, 1e-4)

    rg_out = np.zeros((4, len(f_arr)))
    by_out = np.zeros((4, len(f_arr)))
    chroma_out = np.zeros((4, len(f_arr)))
    rgb_preview = np.zeros((4, len(f_arr), 3))

    I_bg = np.where(u < 0.5, R_BG, R_INK)
    F_bg = np.fft.rfft(I_bg)

    # Vorberechnete Ring-Zeitverläufe I_C(u) und I_S(u)
    ring_F: list[tuple[np.ndarray, np.ndarray]] = []
    for p1_deg, p2_deg in BENHAM_SECTORS_DEG:
        if cw:
            u1, u2 = p1_deg / 360.0, p2_deg / 360.0
        else:
            u1, u2 = (180.0 - p2_deg) / 360.0, (180.0 - p1_deg) / 360.0
        in_white = u < 0.5
        in_arc = (u >= u1) & (u < u2)
        ic = np.where(in_white & (~in_arc), R_BG, R_INK)
        isurr = np.where(in_white, np.where(in_arc, (1.0 - eta_fill) * R_BG + eta_fill * R_INK, R_BG), R_INK)
        ring_F.append((np.fft.rfft(ic), np.fft.rfft(isurr)))

    for fi, f_rot in enumerate(f_arr):
        f_opt = max(abs(f_rot) * m_cycles, 1e-3)
        period_s = 1.0 / f_opt
        dt_s = period_s / n_phase
        jw = 1j * 2.0 * np.pi * np.fft.rfftfreq(n_phase, d=dt_s)

        H_c: dict[str, np.ndarray] = {}
        H_s: dict[str, np.ndarray] = {}
        bg_mean: dict[str, float] = {}
        for c, (tc, ts) in CONE_TIMES_S.items():
            hc = (1.0 + jw * tc) ** (-N_RETINA)
            hs = (1.0 + jw * ts) ** (-N_RETINA)
            H_c[c] = hc
            H_s[c] = hs
            cc_bg = np.fft.irfft(hc * F_bg, n=n_phase)
            sc_bg = np.fft.irfft(hs * F_bg, n=n_phase)
            bg_mean[c] = float(np.mean(cc_bg / (sigma_eff + sc_bg)))

        for k, (fc, fs) in enumerate(ring_F):
            r_norm: dict[str, float] = {}
            for c in ("L", "M", "S"):
                cc = np.fft.irfft(H_c[c] * fc, n=n_phase)
                sc = np.fft.irfft(H_s[c] * fs, n=n_phase)
                r_norm[c] = float(np.mean(cc / (sigma_eff + sc))) / bg_mean[c]

            d_rg = r_norm["L"] - r_norm["M"]
            d_by = r_norm["S"] - 0.5 * (r_norm["L"] + r_norm["M"])
            ch = float(np.hypot(d_rg, d_by))
            rg_out[k, fi] = d_rg
            by_out[k, fi] = d_by
            chroma_out[k, fi] = ch

            # Perzeptuelle sRGB-Visualisierung der subjektiven Ringtönung um das Ring-Grau (~0.42)
            base_gray = 0.42
            red = np.clip(base_gray + 3.6 * d_rg - 1.2 * d_by, 0.08, 0.92)
            green = np.clip(base_gray - 1.9 * d_rg - 1.1 * d_by, 0.08, 0.92)
            blue = np.clip(base_gray - 0.8 * d_rg + 4.4 * d_by, 0.08, 0.95)
            rgb_preview[k, fi] = [red, green, blue]

    return {
        "f_rot": f_arr,
        "rg": rg_out,
        "by": by_out,
        "chroma": chroma_out,
        "chroma_mean": np.mean(chroma_out, axis=0),
        "rgb": rgb_preview,
    }


def hue_name_de(d_rg: float, d_by: float) -> str:
    if np.hypot(d_rg, d_by) < 0.012:
        return "Neutralgrau (Talbot-Plateau)"
    if d_rg > 0.030 and abs(d_by) < 0.025:
        return "Rostrot / Rotbraun"
    if d_rg > 0.008 and d_by < -0.015:
        return "Bernstein / Gold-Oliv"
    if d_rg <= 0.008 and d_by < 0.010:
        return "Olivgrün"
    return "Dunkelblau / Indigo"


def make_figure(p: BenhamTopParams, save_svg_path: Path | None = None) -> plt.Figure:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.5,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.15), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    def _c(val: float, fmt: str = ".1f") -> str:
        return format(val, fmt).replace(".", ",")

    # =========================================================================
    # PLOT A: Kreisel-Auslaufkurve f(t), Schlafkreisel-Schwelle & Farbfenster
    # =========================================================================
    p_use = BenhamTopParams(f0_hz=20.0, height_cm_m=0.010, cw=True, m_cycles=1, illuminance_rel=1.0) if save_svg_path is not None else p
    spin = simulate_spindown(p_use, t_max=16.5)
    t_s = spin["t"]
    f_t = spin["f_hz"]
    opp_t = compute_benham_opponent(f_t, cw=p_use.cw, m_cycles=p_use.m_cycles, illuminance_rel=p_use.illuminance_rel, eta_fill=p_use.eta_fill)
    chroma_t = opp_t["chroma_mean"] * 100.0  # in % normierter Zapfen-Kontrast

    f_sleep_10 = p_use.f_sleep_hz(0.010)
    f_sleep_30 = p_use.f_sleep_hz(0.030)

    # Zeitfenster 5..11 Hz bestimmen
    t_enter = float(t_s[np.argmax(f_t <= 11.0)]) if np.any(f_t <= 11.0) else 0.0
    t_exit = float(t_s[np.argmax(f_t <= 5.0)]) if np.any(f_t <= 5.0) else float(t_s[-1])

    ax1.axhspan(16.0, 21.5, color="#e2e8f0", alpha=0.55, label="Talbot-Plateau-Grau (>16 Hz)")
    ax1.axhspan(5.0, 11.0, color="#dcfce7", alpha=0.72, label=f"Benham-Farbfenster (5–11 Hz: Δt = {_c(max(0.0, t_exit - t_enter))} s)")

    ax1.plot(t_s, f_t, color="#7c3aed", lw=2.3, label="Drehzahl f(t) (Ø 7,2 cm)")
    ax1.axhline(f_sleep_10, color="#059669", ls="--", lw=1.45, label=rf"Kippgrenze $h_{{\mathrm{{cm}}}} = 1{{,}}0\,$cm: {_c(f_sleep_10)} Hz (stabil!)")
    ax1.axhline(f_sleep_30, color="#dc2626", ls=":", lw=1.55, label=rf"Kippgrenze $h_{{\mathrm{{cm}}}} = 3{{,}}0\,$cm: {_c(f_sleep_30)} Hz (kippt früh!)")
    if save_svg_path is None and abs(p_use.height_cm_m - 0.010) > 1e-4 and abs(p_use.height_cm_m - 0.030) > 1e-4:
        f_sl_usr = p_use.f_sleep_hz()
        ax1.axhline(f_sl_usr, color="#0284c7", ls="-.", lw=1.5, label=f"Gewählt h = {_c(p_use.height_cm_m*100)} cm: {_c(f_sl_usr)} Hz")

    # Zweite Achse für die mittlere Farbsättigung C(t) während des Ausrollens
    ax1_r = ax1.twinx()
    ax1_r.plot(t_s, chroma_t, color="#ea580c", lw=1.85, ls="-.", label="Farbstärke C̄(t) [%]")
    ax1_r.set_ylabel("Mittlerer Gegenfarb-Kontrast C̄ [%]", color="#c2410c")
    ax1_r.tick_params(axis="y", labelcolor="#c2410c")
    ax1_r.set_ylim(0.0, 7.2)

    idx_pk = int(np.argmax(chroma_t))
    ax1_r.plot(t_s[idx_pk], chroma_t[idx_pk], "o", color="#ea580c", ms=5.2)
    ax1_r.annotate(
        f"Farb-Peak ({_c(f_t[idx_pk])} Hz)",
        xy=(t_s[idx_pk], chroma_t[idx_pk]),
        xytext=(t_s[idx_pk] + 0.5, chroma_t[idx_pk] - 2.15),
        fontsize=7.6,
        fontweight="bold",
        color="#c2410c",
        arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.0},
    )

    ax1.set_title("A. Kreisel-Auslauf (von Kármán) & 1-cm-Kippgrenze", fontweight="bold")
    ax1.set_xlabel("Auslaufzeit t [s]")
    ax1.set_ylabel("Rotationsfrequenz f [Hz]")
    ax1.set_xlim(0.0, 15.5)
    ax1.set_ylim(0.0, 21.0)
    ax1.grid(True, ls=":", alpha=0.55)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, framealpha=0.92)

    # =========================================================================
    # PLOT B: Frequenz-Bandpass C(f) & Ring-Farbumkehr (CW vs. CCW)
    # =========================================================================
    f_grid = np.linspace(0.4, 25.0, 180)
    c_m1_bright = compute_benham_opponent(f_grid, cw=True, m_cycles=1, illuminance_rel=1.0, eta_fill=0.28)
    c_m2_bright = compute_benham_opponent(f_grid, cw=True, m_cycles=2, illuminance_rel=1.0, eta_fill=0.28)
    c_m1_dim = compute_benham_opponent(f_grid, cw=True, m_cycles=1, illuminance_rel=0.08, eta_fill=0.28)
    c_m1_thick = compute_benham_opponent(f_grid, cw=True, m_cycles=1, illuminance_rel=1.0, eta_fill=0.92)

    y_m1 = c_m1_bright["chroma_mean"] * 100.0
    y_m2 = c_m2_bright["chroma_mean"] * 100.0
    y_dim = c_m1_dim["chroma_mean"] * 100.0
    y_thk = c_m1_thick["chroma_mean"] * 100.0

    f_pk1 = float(f_grid[np.argmax(y_m1)])
    f_pk2 = float(f_grid[np.argmax(y_m2)])

    ax2.axvspan(5.0, 11.0, color="#dcfce7", alpha=0.55)
    ax2.plot(f_grid, y_m1, color="#7c3aed", lw=2.3, label=f"Scheibe 1 (m=1, hell): Peak {_c(f_pk1)} Hz")
    ax2.plot(f_grid, y_m2, color="#2563eb", lw=2.0, ls="--", label=f"Scheibe 2 (m=2 Doppel-Takt): Peak {_c(f_pk2)} Hz")
    ax2.plot(f_grid, y_dim, color="#64748b", lw=1.7, ls="-.", label="Dämmerlicht (E = 0,08): fast grau")
    ax2.plot(f_grid, y_thk, color="#dc2626", lw=1.5, ls=":", label="Breiter Vollblock (η = 0,92): kein Umfeld-Kontrast")
    if save_svg_path is None:
        c_usr = compute_benham_opponent(f_grid, cw=p.cw, m_cycles=p.m_cycles, illuminance_rel=p.illuminance_rel, eta_fill=p.eta_fill)
        ax2.plot(f_grid, c_usr["chroma_mean"] * 100.0, color="#059669", lw=2.1, label="Aktuelle Auswahl C̄(f)")

    ax2.set_title("B. Retinaler Bandpass & Ring-Gegenfarben (6,7 Hz)", fontweight="bold")
    ax2.set_xlabel("Rotationsfrequenz f [Hz]")
    ax2.set_ylabel("Mittlerer Gegenfarb-Kontrast C̄(f) [%]")
    ax2.set_xlim(0.4, 25.0)
    ax2.set_ylim(0.0, 6.6)
    ax2.grid(True, ls=":", alpha=0.55)
    ax2.legend(loc="upper right", fontsize=6.95, framealpha=0.93)

    # Inset: Rot-Grün-Signal Delta_RG der Ringe 1..4 bei f = 6,66 Hz (CW vs. CCW!)
    ax_in = ax2.inset_axes([0.49, 0.45, 0.47, 0.25])
    cw_68 = compute_benham_opponent(np.array([6.66]), cw=True, m_cycles=1)
    ccw_68 = compute_benham_opponent(np.array([6.66]), cw=False, m_cycles=1)
    x_idx = np.arange(4)
    w_bar = 0.34
    rg_cw = cw_68["rg"][:, 0] * 100.0
    rg_ccw = ccw_68["rg"][:, 0] * 100.0
    cols_cw = ["#b91c1c", "#ca8a04", "#15803d", "#1d4ed8"]
    cols_ccw = ["#1d4ed8", "#15803d", "#ca8a04", "#b91c1c"]

    for k in range(4):
        ax_in.bar(x_idx[k] - w_bar / 2, rg_cw[k], width=w_bar, color=cols_cw[k], edgecolor="#0f172a", lw=0.6)
        ax_in.bar(x_idx[k] + w_bar / 2, rg_ccw[k], width=w_bar, color=cols_ccw[k], edgecolor="#0f172a", lw=0.6, hatch="//", alpha=0.85)
    ax_in.axhline(0.0, color="#334155", lw=0.8)
    ax_in.set_xticks(x_idx)
    ax_in.set_xticklabels(["R1\ninnen", "R2", "R3", "R4\naußen"], fontsize=6.4)
    ax_in.set_ylabel("ΔRG [%]", fontsize=6.6)
    ax_in.set_title("CW (voll) vs. CCW (schraffiert)", fontsize=6.8, fontweight="bold")
    ax_in.tick_params(axis="y", labelsize=6.3)
    ax_in.set_ylim(-8.5, 8.2)
    ax_in.grid(True, axis="y", ls=":", alpha=0.45)

    fig.tight_layout(pad=0.9, w_pad=2.0)
    if save_svg_path is not None:
        save_svg_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_svg_path, format="svg", bbox_inches="tight")
        print(f"SVG gespeichert: {save_svg_path}")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation der Benham-Farbscheibe (Kreisel + Retinale Gegenfarben)")
    parser.add_argument("--f0", type=float, default=20.0, help="Startdrehzahl [Hz] (Standard: 20.0)")
    parser.add_argument("--height-mm", type=float, default=10.0, help="Schwerpunkthöhe über Spitze [mm] (Standard: 10.0)")
    parser.add_argument("--direction", choices=["cw", "ccw"], default="cw", help="Drehrichtung: cw (rechts) oder ccw (links)")
    parser.add_argument("--cycles", type=int, choices=[1, 2], default=1, help="Musterperioden pro Runde (1=Klassik, 2=Doppel-Takt)")
    parser.add_argument("--light", choices=list(LIGHT_LEVELS.keys()), default="bright", help="Beleuchtung: bright, room, dim")
    parser.add_argument("--fill", type=float, default=0.28, help="Linien-Füllfaktor im Umfeld eta [0..1] (Standard: 0.28)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Plot für den Physik-Anhang als SVG")
    args = parser.parse_args()

    p = BenhamTopParams(
        f0_hz=args.f0,
        height_cm_m=args.height_mm * 1e-3,
        cw=(args.direction == "cw"),
        m_cycles=args.cycles,
        illuminance_rel=LIGHT_LEVELS[args.light],
        eta_fill=args.fill,
    )

    spin = simulate_spindown(p)
    f_grid = np.linspace(0.5, 25.0, 200)
    opp_scan = compute_benham_opponent(
        f_grid, cw=p.cw, m_cycles=p.m_cycles, illuminance_rel=p.illuminance_rel, eta_fill=p.eta_fill
    )
    idx_opt = int(np.argmax(opp_scan["chroma_mean"]))
    f_opt = float(f_grid[idx_opt])

    opp_peak = compute_benham_opponent(
        np.array([f_opt]), cw=p.cw, m_cycles=p.m_cycles, illuminance_rel=p.illuminance_rel, eta_fill=p.eta_fill
    )

    print("=== Experiment 23: Farben aus Schwarz-Weiß! (Benham-Scheibe) ===")
    print(f"Geometrie: Ø {200*p.radius_m:.1f} cm (R = {1e3*p.radius_m:.1f} mm), M_ges = {1e3*p.total_mass_kg:.2f} g, I_z = {p.inertia_z:.3e} kg*m^2")
    print(f"Bremsmomente: c_Karman = {p.c_karman:.3e} N*m*s^(3/2), tau_piv = {p.tau_pivot_nm:.3e} N*m")
    f_sl = p.f_sleep_hz()
    idx_sl = np.where(spin["f_hz"] <= f_sl)[0]
    t_sleep_s = float(spin["t"][idx_sl[0]]) if len(idx_sl) > 0 else float(spin["t"][-1])
    print(
        f"Schlafkreisel-Schwelle bei h_cm = {args.height_mm:.1f} mm: f_sleep = {f_sl:.2f} Hz "
        f"(stabil bis t = {t_sleep_s:.1f} s, reiner Reib-Stillstand: {spin['t'][-1]:.1f} s)"
    )
    print(f"Optimale Rotationsfrequenz (m = {p.m_cycles}, Licht = {args.light}): f_opt = {f_opt:.2f} Hz ({60*f_opt:.0f} U/min)")
    dir_str = "im Uhrzeigersinn (rechts herum)" if p.cw else "gegen den Uhrzeigersinn (links herum)"
    print(f"Subjektive Ringfarben bei f = {f_opt:.2f} Hz ({dir_str}):")
    for k in range(4):
        drg = float(opp_peak["rg"][k, 0])
        dby = float(opp_peak["by"][k, 0])
        ch = float(opp_peak["chroma"][k, 0])
        print(f"  Ring {k+1}: Delta_RG = {100*drg:+5.2f} %, Delta_BY = {100*dby:+5.2f} %, Chroma = {100*ch:4.2f} % -> {hue_name_de(drg, dby)}")

    svg_target = Path(__file__).resolve().parents[1] / "assets" / "svg" / "student" / "farbscheibe_sim.svg"
    fig = make_figure(p, save_svg_path=svg_target if args.save_svg else None)
    if _has_live_display() and not args.save_svg:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
