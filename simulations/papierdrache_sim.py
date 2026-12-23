#!/usr/bin/env python3
"""
papierdrache_sim.py — Simulation zu Experiment Nr. 24: Der Drache, der dich anstarrt (Hohlmasken-Illusion)

Modelliert die 3D-Geometrie, projektive Scheinrotation und Bayessche Tiefeninversion des aus einer
rechtwinkligen trihedralen Papier-Innenecke (a = 52,0 mm, Sockelhöhe h_V = a/sqrt(3) = 30,0 mm,
Neigungswinkel beta = arctan(sqrt(2)) = 54,74°) gebauten Hohl-Papierdrachens (nach Jerry Andrus 1998):

  1. Trihedrale Hohl-Geometrie & exakter Sichtbarkeitskegel:
     - Drei paarweise orthogonale Innenflächen (Linke Wange n_L, Rechte Wange n_R, Stirn-Dach n_D)
       treffen sich im tiefsten Eckpunkt V = (0, h_V, 0). Die Raumdiagonale
       d_0 = (n_L + n_R + n_D)/sqrt(3) zeigt um alpha_0 = arcsin(1/3) = 19,47° nach schräg oben
       exakt auf Augenhöhe.
     - Alle drei Innenflächen bleiben unverdeckt, solange n_i · v_hat(theta, phi) > 0 für i in {L,R,D}.
       Auf der Design-Elevation phi = alpha_0 liefert dies analytisch das horizontale Mitdreh-Fenster:
       |theta| < theta_max = 30° + arcsin(1/4) = 44,48° (nahezu 90° Gesamtsektor!).

  2. Projektive Parallaxe & Scheinrotations-Verstärkung (psi_perc ≈ 2 * theta):
     - Gegenüber dem mittleren Vorderkanten-Schwerpunkt C_rim (Tiefe h = (sqrt(3)/2)*a = 45,0 mm vor V)
       verschiebt sich die reale Hohl-Ecke V beim Seitwärtsgehen um theta > 0 gleichsinnig um
       delta(theta, D) = arctan(h * sin(theta) / (D + h * cos(theta))) > 0.
     - Da das Gehirn das Gesicht als konvexen Kopf (Schnauzentiefe +h_hat > 0) interpretiert, muss
       ein gedachter konvexer Kopf um den Winkel psi_perc(theta, D) mitrotieren:
       psi_perc = theta - delta + arcsin((D / h_hat) * sin(delta))
       mit Kleinsignal-Verstärkung G_psi = d(psi_perc)/d(theta)|_0 = 2*D / (D + h) -> 2 für h_hat = h!

  3. Bayessche Tiefeninversion (Top-Down-Gesichter-Prior vs. Stereopsis & Akkommodation):
     - Konvexer Gesichter-Prior N(+h, sigma_p^2) konkurriert mit der wahren Hohl-Tiefe (-h).
     - Da sowohl binokulare Disparität (sigma_stereo = (sigma_eta / b_IPD) * D^2) als auch monokulare
       Akkommodationsunschärfe (sigma_mono = kappa_mono * D^2) quadratisch mit D^2 wachsen, fällt die
       sensorische Präzision w_sens(D) ~ D^(-4) steil ab:
       z_hat(D) = h * (D^4 - D_crit^4) / (D^4 + D_crit^4),  D_crit = sqrt(sigma_p / kappa).
       Erklärt quantitativ den Ein-Augen-Trick: D_crit,bino = 1,15 m vs. D_crit,mono = 0,30 m!

Aufruf:
  pixi run sim-papierdrache
  pixi run python simulations/papierdrache_sim.py --distance 1.0 --mode mono
  pixi run python simulations/papierdrache_sim.py --distance 0.6 --mode bino --ipd-mm 62
  pixi run python simulations/papierdrache_sim.py --save-svg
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
from scipy.special import ndtr  # Standardnormal-Verteilungsfunktion Phi(x)


@dataclass
class PaperDragonParams:
    side_a_m: float = 0.052           # Kantenlänge der 3 orthogonalen Kopfquadrate a [m] (52,0 mm)
    beta_deg: float = 54.7356103      # Sockel-Neigungswinkel beta = arctan(sqrt(2)) [Grad]
    distance_m: float = 1.00          # Betrachtungsabstand D [m]
    depth_ratio: float = 1.00         # Verhältnis wahrgenommene zu realer Schnauzentiefe h_hat / h [-]
    ipd_m: float = 0.062              # Augenabstand b_IPD [m] (62,0 mm)
    sigma_prior_m: float = 0.015      # Standardabweichung des konvexen Gesichter-Priors sigma_p [m] (15,0 mm)
    kappa_mono_inv_m: float = 0.1667  # Monokulare Fokus-/Akkommodations-Unschärfe kappa_mono [1/m] (~0,17 dpt)
    sigma_eta_rad: float = 0.70e-3    # Suprathreshold-Stereodisparitätsrauschen im Schattengesicht [rad]
    mode: str = "mono"                # Beobachtungsmodus: 'mono', 'bino', 'camera'

    @property
    def stand_height_m(self) -> float:
        """Exakte Sockelhöhe h_V = a * cos(beta) = a / sqrt(3) [m], sodass Kinn vorn den Tisch berührt."""
        return self.side_a_m * np.cos(np.deg2rad(self.beta_deg))

    @property
    def alpha0_deg(self) -> float:
        """Elevationswinkel der Raumdiagonalen d_0 über der Tischoberfläche [Grad]."""
        return float(self.beta_deg - np.rad2deg(np.arcsin(1.0 / np.sqrt(3.0))))

    @property
    def hollow_depth_m(self) -> float:
        """Mittlere Hohl-Tiefe h = (sqrt(3)/2) * a zwischen Vorderkanten-Schwerpunkt C_rim und Ecke V [m]."""
        return 0.5 * np.sqrt(3.0) * self.side_a_m

    @property
    def perceived_depth_m(self) -> float:
        return self.depth_ratio * self.hollow_depth_m

    @property
    def normals(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Orthonormale Innennormalen (n_L, n_R, n_D) im Tisch-Koordinatensystem (x rechts, y hoch, z vorn)."""
        b = np.deg2rad(self.beta_deg)
        s2 = np.sqrt(2.0)
        n_l = np.array([+1.0 / s2, np.sin(b) / s2, np.cos(b) / s2])
        n_r = np.array([-1.0 / s2, np.sin(b) / s2, np.cos(b) / s2])
        n_d = np.array([0.0, -np.cos(b), np.sin(b)])
        return n_l, n_r, n_d

    @property
    def kappa_stereo_inv_m(self) -> float:
        return self.sigma_eta_rad / max(self.ipd_m, 1e-4)

    @property
    def kappa_bino_inv_m(self) -> float:
        inv_sq = (self.kappa_mono_inv_m ** -2) + (self.kappa_stereo_inv_m ** -2)
        return float(inv_sq ** -0.5)

    def kappa_for_mode(self, mode: str | None = None) -> float:
        m = self.mode if mode is None else mode
        if m == "camera":
            return 1e9  # Unendliche Schärfentiefe / kein Stereo -> w_sens -> 0 -> D_crit -> 0
        if m == "mono":
            return self.kappa_mono_inv_m
        return self.kappa_bino_inv_m

    def d_crit_m(self, mode: str | None = None) -> float:
        m = self.mode if mode is None else mode
        if m == "camera":
            return 0.0
        return float(np.sqrt(self.sigma_prior_m / self.kappa_for_mode(m)))


def visibility_margins(p: PaperDragonParams, theta_deg: np.ndarray, phi_deg: float | np.ndarray | None = None) -> np.ndarray:
    """
    Berechnet min_{i in {L,R,D}} (n_i · v_hat(theta, phi)).
    Ist der Wert > 0, sind die tiefe Innenecke V und alle drei Innenflächen unverdeckt sichtbar.
    """
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    ph_val = p.alpha0_deg if phi_deg is None else phi_deg
    ph = np.deg2rad(np.asarray(ph_val, dtype=float))
    th_b, ph_b = np.broadcast_arrays(th, ph)

    vx = np.sin(th_b) * np.cos(ph_b)
    vy = np.sin(ph_b)
    vz = np.cos(th_b) * np.cos(ph_b)

    n_l, n_r, n_d = p.normals
    dot_l = n_l[0] * vx + n_l[1] * vy + n_l[2] * vz
    dot_r = n_r[0] * vx + n_r[1] * vy + n_r[2] * vz
    dot_d = n_d[0] * vx + n_d[1] * vy + n_d[2] * vz
    return np.minimum(np.minimum(dot_l, dot_r), dot_d)


def compute_apparent_rotation(
    p: PaperDragonParams,
    theta_deg: np.ndarray,
    distance_m: float | None = None,
) -> dict[str, np.ndarray | float]:
    """
    Berechnet die optische Parallaxe delta_hol (konkav) vs. delta_conv0 (starrer konvexer Kopf)
    sowie den exakt zugehörigen scheinbaren Kopfdrehwinkel psi_perc(theta, D).
    """
    d_m = p.distance_m if distance_m is None else distance_m
    h = p.hollow_depth_m
    h_hat = p.perceived_depth_m

    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    delta_hol = np.arctan2(h * np.sin(th), d_m + h * np.cos(th))
    delta_conv0 = -np.arctan2(h_hat * np.sin(th), d_m - h_hat * np.cos(th))

    arg = np.clip((d_m / h_hat) * np.sin(delta_hol), -1.0, 1.0)
    psi_perc = th - delta_hol + np.arcsin(arg)

    gain_zero = 1.0 + (h / h_hat) * ((d_m - h_hat) / (d_m + h))
    vis = visibility_margins(p, theta_deg) > 0.0

    return {
        "theta_deg": np.asarray(theta_deg, dtype=float),
        "delta_hol_deg": np.rad2deg(delta_hol),
        "delta_conv0_deg": np.rad2deg(delta_conv0),
        "psi_perc_deg": np.rad2deg(psi_perc),
        "gain_zero": float(gain_zero),
        "visible": vis,
    }


def compute_bayesian_inversion(
    p: PaperDragonParams,
    distances_m: np.ndarray,
    mode: str | None = None,
) -> dict[str, np.ndarray | float]:
    """
    Bayessche Cue-Integration zwischen konvexem Gesichter-Prior (+h, sigma_p) und
    wahrer konkaver Tiefe (-h, sigma_sens(D) = kappa * D^2).
    """
    m = p.mode if mode is None else mode
    d_arr = np.asarray(distances_m, dtype=float)
    h = p.hollow_depth_m
    dc = p.d_crit_m(m)

    if m == "camera" or dc <= 0.0:
        z_map = np.full_like(d_arr, h)
        p_inv = np.full_like(d_arr, float(ndtr(h / p.sigma_prior_m)))
        return {"d_m": d_arr, "z_map_mm": 1e3 * z_map, "p_inv_pct": 100.0 * p_inv, "d_crit_m": 0.0}

    ratio4 = (dc / np.maximum(d_arr, 1e-4)) ** 4
    z_map = h * (1.0 - ratio4) / (1.0 + ratio4)
    z_score = (h / p.sigma_prior_m) * (1.0 - ratio4) / np.sqrt(1.0 + ratio4)
    p_inv = ndtr(z_score)

    return {
        "d_m": d_arr,
        "z_map_mm": 1e3 * z_map,
        "p_inv_pct": 100.0 * p_inv,
        "d_crit_m": dc,
    }


def make_figure(p: PaperDragonParams, save_svg_path: Path | None = None) -> plt.Figure:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.5,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.15), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # =========================================================================
    # PLOT A: Scheinbare Kopfdrehung psi_perc(theta) & Sichtbarkeitsfenster
    # =========================================================================
    theta_grid = np.linspace(-54.0, 54.0, 541)
    rot_1m = compute_apparent_rotation(p, theta_grid, distance_m=1.00)
    rot_04m = compute_apparent_rotation(p, theta_grid, distance_m=0.40)

    def _c(val: float, fmt: str = ".2f") -> str:
        return format(val, fmt).replace(".", ",")

    theta_max_exact = 30.0 + np.rad2deg(np.arcsin(0.25))  # 44,48°
    vis_mask = rot_1m["visible"]

    ax1.axvspan(-theta_max_exact, theta_max_exact, color="#dcfce7", alpha=0.68,
                label=rf"Sichtfenster $|\theta| < {_c(theta_max_exact, '.1f')}^\circ$ (alle 3 Wände frei)")
    ax1.axvspan(-54.0, -theta_max_exact, color="#fee2e2", alpha=0.55)
    ax1.axvspan(theta_max_exact, 54.0, color="#fee2e2", alpha=0.55, label="Rand-Verdeckung (Illusion bricht)")

    psi_1m = np.where(vis_mask, rot_1m["psi_perc_deg"], np.nan)
    psi_04m = np.where(vis_mask, rot_04m["psi_perc_deg"], np.nan)

    ax1.plot(theta_grid, 2.0 * theta_grid, color="#94a3b8", ls=":", lw=1.4, label=r"Fernfeld-Limit $\psi = 2\theta$ ($G = 2{,}00$)")
    ax1.plot(theta_grid, psi_1m, color="#7c3aed", lw=2.4,
             label=rf"Hohl-Drache $D = 1{{,}}0\,$m ($G = {_c(rot_1m['gain_zero'])}$)")
    ax1.plot(theta_grid, psi_04m, color="#2563eb", lw=1.85, ls="--",
             label=rf"Nahbereich $D = 0{{,}}4\,$m ($G = {_c(rot_04m['gain_zero'])}$)")
    if save_svg_path is None and abs(p.distance_m - 1.0) > 1e-3 and abs(p.distance_m - 0.4) > 1e-3:
        rot_usr = compute_apparent_rotation(p, theta_grid, distance_m=p.distance_m)
        ax1.plot(theta_grid, np.where(vis_mask, rot_usr["psi_perc_deg"], np.nan), color="#ea580c", lw=2.0,
                 label=rf"Gewählt $D = {_c(p.distance_m)}\,$m ($G = {_c(rot_usr['gain_zero'])}$)")
    ax1.plot(theta_grid, theta_grid, color="#059669", lw=1.5, ls="-.", label=r"Direkter Blickkontakt $\psi = \theta$")

    ax1.axhline(0.0, color="#cbd5e1", lw=0.8)
    ax1.axvline(0.0, color="#cbd5e1", lw=0.8)
    ax1.set_title(r"A. Projektive Scheinrotation $\psi_{\mathrm{perc}}(\theta)$ & 44,5°-Kegel", fontweight="bold")
    ax1.set_xlabel(r"Betrachter-Positionswinkel $\theta$ [°]")
    ax1.set_ylabel(r"Scheinbare Kopfdrehung $\psi_{\mathrm{perc}}$ [°]")
    ax1.set_xlim(-54.0, 54.0)
    ax1.set_ylim(-95.0, 95.0)
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.legend(loc="upper left", fontsize=6.85, framealpha=0.93)

    # Inset in Plot A: Gegenläufige Retinal-Parallaxe Delta_theta (Hohl vs. starrer Konvexkopf)
    ax_in = ax1.inset_axes([0.55, 0.09, 0.41, 0.28])
    th_sub = np.linspace(-42.0, 42.0, 169)
    r_sub = compute_apparent_rotation(p, th_sub, distance_m=1.00)
    ax_in.plot(th_sub, r_sub["delta_hol_deg"], color="#ea580c", lw=1.7, label=r"Hohl ($+\delta$)")
    ax_in.plot(th_sub, r_sub["delta_conv0_deg"], color="#475569", lw=1.5, ls="--", label=r"Konvex ($-\delta$)")
    ax_in.axhline(0.0, color="#94a3b8", lw=0.7)
    ax_in.set_title(r"Parallaxe $\delta(\theta)$ bei 1 m [°]", fontsize=6.7, fontweight="bold")
    ax_in.tick_params(labelsize=6.2)
    ax_in.grid(True, ls=":", alpha=0.45)
    ax_in.legend(loc="upper left", fontsize=6.0, framealpha=0.9)

    # =========================================================================
    # PLOT B: Bayessche Tiefeninversion z_hat(D) & Ein-Augen-Trick P_inv(D)
    # =========================================================================
    d_grid = np.linspace(0.15, 2.40, 320)
    inv_mono = compute_bayesian_inversion(p, d_grid, mode="mono")
    inv_bino = compute_bayesian_inversion(p, d_grid, mode="bino")
    inv_cam = compute_bayesian_inversion(p, d_grid, mode="camera")

    dc_m = float(inv_mono["d_crit_m"])
    dc_b = float(inv_bino["d_crit_m"])
    h_mm = 1e3 * p.hollow_depth_m

    ax2.axhspan(0.0, 52.0, color="#ecfdf5", alpha=0.68, label=r"Konvexe 3D-Schnauze (Illusion aktiv: $\hat{z} > 0$)")
    ax2.axhspan(-52.0, 0.0, color="#fff7ed", alpha=0.70, label=r"Reale Hohl-Ecke erkannt ($\hat{z} < 0$)")

    ax2.plot(d_grid, inv_cam["z_map_mm"], color="#059669", ls=":", lw=1.9,
             label=rf"Handy-Kamera (2D): $\hat{{z}} = +{h_mm:.0f}\,$mm überall")
    ax2.plot(d_grid, inv_mono["z_map_mm"], color="#7c3aed", lw=2.35,
             label=rf"1 Auge offen (monokular): $D_{{\mathrm{{krit}}}} = {_c(dc_m)}\,$m")
    ax2.plot(d_grid, inv_bino["z_map_mm"], color="#ea580c", lw=2.25, ls="--",
             label=rf"2 Augen offen ($b = {1e3*p.ipd_m:.0f}\,$mm): $D_{{\mathrm{{krit}}}} = {_c(dc_b)}\,$m")
    if save_svg_path is None:
        ax2.axvline(p.distance_m, color="#0284c7", ls="-.", lw=1.4, label=rf"Gewählt $D = {_c(p.distance_m)}\,$m ({p.mode})")

    ax2.axhline(0.0, color="#334155", lw=1.0)
    ax2.plot([dc_m, dc_b], [0.0, 0.0], "o", color="#0f172a", ms=5.0, zorder=5)

    ax2.annotate(
        f"1 Auge:\nab {_c(dc_m)} m!",
        xy=(dc_m, 0.0),
        xytext=(dc_m + 0.08, -28.0),
        fontsize=7.3,
        fontweight="bold",
        color="#5b21b6",
        arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 1.0},
    )
    ax2.annotate(
        f"2 Augen:\nerst ab {_c(dc_b)} m",
        xy=(dc_b, 0.0),
        xytext=(dc_b - 0.58, 17.0),
        fontsize=7.3,
        fontweight="bold",
        color="#c2410c",
        arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.0},
    )

    # Zweite Achse rechts: Inversions-Wahrscheinlichkeit P_inv(D) [%] für 2 Augen
    ax2_r = ax2.twinx()
    ax2_r.plot(d_grid, inv_bino["p_inv_pct"], color="#2563eb", lw=1.45, ls="-.", alpha=0.85,
               label=r"$P_{\mathrm{inv}}(D)$ binokular [%]")
    ax2_r.set_ylabel(r"Inversions-Wahrscheinlichkeit $P_{\mathrm{inv}}$ [%]", color="#1d4ed8")
    ax2_r.tick_params(axis="y", labelcolor="#1d4ed8")
    ax2_r.set_ylim(-5.0, 105.0)

    ax2.set_title(r"B. Bayessche Tiefeninversion ($D^{-4}$-Stereopsis) & Ein-Augen-Trick", fontweight="bold")
    ax2.set_xlabel(r"Betrachtungsabstand $D$ [m]")
    ax2.set_ylabel(r"Wahrgenommene Nasentiefe $\hat{z}_{\mathrm{MAP}}$ [mm]")
    ax2.set_xlim(0.15, 2.40)
    ax2.set_ylim(-52.0, 52.0)
    ax2.grid(True, ls=":", alpha=0.55)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.65, framealpha=0.93)

    fig.tight_layout(pad=0.9, w_pad=2.0)
    if save_svg_path is not None:
        save_svg_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_svg_path, format="svg", bbox_inches="tight")
        print(f"SVG gespeichert: {save_svg_path}")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation des Hohl-Papierdrachens (Projektive Scheinrotation & Bayessche Tiefeninversion)")
    parser.add_argument("--side-mm", type=float, default=52.0, help="Kantenlänge a der 3 Kopfquadrate [mm] (Standard: 52.0)")
    parser.add_argument("--distance", type=float, default=1.00, help="Betrachtungsabstand D [m] (Standard: 1.00)")
    parser.add_argument("--mode", choices=["mono", "bino", "camera"], default="mono", help="Beobachtung: mono (1 Auge), bino (2 Augen), camera")
    parser.add_argument("--ipd-mm", type=float, default=62.0, help="Augenabstand b_IPD [mm] (Standard: 62.0)")
    parser.add_argument("--depth-ratio", type=float, default=1.00, help="Tiefenverhältnis h_hat / h (Standard: 1.00)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert Plot für den Physik-Anhang als SVG")
    args = parser.parse_args()

    p = PaperDragonParams(
        side_a_m=args.side_mm * 1e-3,
        distance_m=args.distance,
        depth_ratio=args.depth_ratio,
        ipd_m=args.ipd_mm * 1e-3,
        mode=args.mode,
    )

    theta_max = 30.0 + float(np.rad2deg(np.arcsin(0.25)))
    sample_angles = np.array([0.0, 15.0, 30.0, 40.0])
    rot = compute_apparent_rotation(p, sample_angles)
    inv_here = compute_bayesian_inversion(p, np.array([p.distance_m]), mode=p.mode)

    print("=== Experiment 24: Der Drache, der dich anstarrt (Hohlmasken-Illusion) ===")
    print(
        f"Trihedrale Kopfgeometrie: a = {1e3*p.side_a_m:.1f} mm, Sockelhöhe h_V = {1e3*p.stand_height_m:.2f} mm, "
        f"beta = {p.beta_deg:.2f}°, Raumdiagonale alpha_0 = {p.alpha0_deg:.2f}°"
    )
    print(
        f"Mittlere Hohl-Tiefe h = {1e3*p.hollow_depth_m:.2f} mm, unverdecktes Horizontal-Sichtfenster: "
        f"|theta| < {theta_max:.2f}° (Gesamtkegel {2*theta_max:.1f}°)"
    )
    print(
        f"Kritische Umschaltabstände (z_hat = 0): D_krit,mono = {p.d_crit_m('mono'):.2f} m (1 Auge), "
        f"D_krit,bino = {p.d_crit_m('bino'):.2f} m (2 Augen, b = {args.ipd_mm:.1f} mm)"
    )
    print(
        f"Status bei D = {p.distance_m:.2f} m ({p.mode}): z_hat_MAP = {inv_here['z_map_mm'][0]:+5.1f} mm, "
        f"P_inv = {inv_here['p_inv_pct'][0]:5.1f} %, Rotations-Gain G_psi(0) = {rot['gain_zero']:.3f}"
    )
    for th_i, d_hol, psi_i in zip(sample_angles, rot["delta_hol_deg"], rot["psi_perc_deg"]):
        print(f"  theta = {th_i:4.1f}° -> Hohl-Parallaxe delta = +{d_hol:4.2f}° -> Scheinbare Kopfdrehung psi_perc = {psi_i:5.1f}°")

    svg_target = Path(__file__).resolve().parents[1] / "assets" / "svg" / "student" / "papierdrache_sim.svg"
    fig = make_figure(p, save_svg_path=svg_target if args.save_svg else None)
    if _has_live_display() and not args.save_svg:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
