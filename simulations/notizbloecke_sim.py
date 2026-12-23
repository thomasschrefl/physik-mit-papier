#!/usr/bin/env python3
"""
notizbloecke_sim.py — Simulation zu Experiment Nr. 1: Unzertrennliche Notizblöcke
Modelliert die selbstverstärkende Reibung ineinandergeblätterter Papierlagen
nach Alarcón et al., Physical Review Letters 116, 015502 (2016).

Aufruf:
  pixi run sim-notizbloecke              # Interaktive Visualisierung / Animation
  pixi run sim-notizbloecke --save-svg   # Exportiert Buch-Grafik nach assets/svg/student/
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import matplotlib

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.special import erf


def compute_pull_force(
    m_sheets: int,
    mu: float = 0.65,
    eps_mm: float = 0.10,
    bridge_mm: float = 10.0,
    n_ext: float = 0.10,
    packet_size: int = 1,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Berechnet die maximale Zugkraft F_max und das interne Normalkraft-Profil N_k
    für zwei verzahnte Blöcke mit jeweils m_sheets Blättern insgesamt
    (m_half = m_eff // 2 Lagen pro Symmetriehälfte, Alarcón et al. PRL 2016).
    """
    m_eff = max(2, m_sheets // packet_size)
    m_half = max(1, m_eff // 2)
    odd_extra = m_eff % 2
    eps_eff = eps_mm * packet_size

    normal_forces = np.zeros(m_half + odd_extra)
    tensions = np.zeros(m_half + odd_extra)

    n_curr = n_ext
    for idx in range(m_half + odd_extra):
        # Effektive Halbseiten-Lage von außen nach innen (inkl. ungerader Mittellage k = 0,5)
        k_eff = (m_half - idx) + 0.5 * odd_extra
        t_k = 2.0 * mu * n_curr
        tan_theta = (k_eff * eps_eff) / bridge_mm
        sin_theta = tan_theta / np.sqrt(1.0 + tan_theta**2)
        weight = 0.5 if (odd_extra == 1 and idx == m_half) else 1.0
        n_curr = n_curr + 2.0 * weight * t_k * sin_theta

        normal_forces[idx] = n_curr
        tensions[idx] = weight * t_k

    return float(2.0 * np.sum(tensions)), normal_forces[::-1], tensions[::-1]


def save_book_svg(out_path: Path, mu: float, eps_mm: float, bridge_mm: float) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    # Links: Maximale Zugkraft über Gesamtblattzahl M pro Block (passend zu 4..50 im Kinderteil)
    m_vals = np.arange(4, 52, 2)
    f_single = np.array([compute_pull_force(int(m), mu, eps_mm, bridge_mm, packet_size=1)[0] for m in m_vals])
    f_pack10 = np.array([compute_pull_force(int(m), mu, eps_mm, bridge_mm, packet_size=10)[0] for m in m_vals])

    # Exakte analytische Kontinuumslösung nach Alarcón et al. (PRL 116, 015502)
    alpha = mu * eps_mm * (m_vals**2) / (2.0 * bridge_mm)
    f_analytic = (
        2.0 * mu * m_vals * 0.10 * np.sqrt(np.pi / np.maximum(4.0 * alpha, 1e-12)) * np.exp(alpha) * erf(np.sqrt(alpha))
    )

    ax1.set_facecolor("#ffffff")
    ax1.semilogy(m_vals, f_single, color="#d97706", lw=2.2, label="Einzeln geblättert (1er)")
    ax1.semilogy(m_vals, f_analytic, "--", color="#2563eb", lw=1.4, label=r"Kontinuumstheorie ($\alpha = \mu\epsilon M^2 / 2s$)")
    ax1.semilogy(m_vals, f_pack10, color="#64748b", lw=1.7, label="10er-Päckchen (Forscher-Labor)")
    ax1.axhline(400.0, color="#059669", ls=":", lw=1.4, label="Zugkraft Erwachsener (~400 N)")

    ax1.set_title("1. Überexponentielle Haltekraft", fontweight="bold", color="#0f172a", fontsize=9.0)
    ax1.set_xlabel("Blattzahl M pro Block")
    ax1.set_ylabel(r"Haltekraft $F_{\max}$ [N] (log)")
    ax1.set_ylim(0.1, 5e4)
    ax1.grid(True, which="both", color="#e2e8f0", lw=0.6)
    ax1.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # Rechts: Selbstklemmendes Normalkraft-Profil bei M = 40 (20 Blattpaare je Stapelhälfte)
    m_demo = 40
    _, n_prof, _ = compute_pull_force(m_demo, mu, eps_mm, bridge_mm, n_ext=0.10)
    m_half = len(n_prof)
    y_idx = np.concatenate([-np.arange(m_half, 0, -1), np.arange(1, m_half + 1)])
    n_sym = np.concatenate([n_prof[::-1], n_prof]) / 0.10

    ax2.set_facecolor("#ffffff")
    ax2.fill_between(y_idx, n_sym, color="#fef3c7", alpha=0.9)
    ax2.plot(y_idx, n_sym, color="#ea580c", lw=2.1)
    ax2.set_title(f"2. Klemmkraft-Profil (M = {m_demo})", fontweight="bold", color="#0f172a", fontsize=9.0)
    ax2.set_xlabel(r"Blattpaar-Lage $\pm k$ von der Mitte")
    ax2.set_ylabel(r"Verstärkung $F_{N,k} / F_{N,\mathrm{außen}}$")
    ax2.grid(True, color="#e2e8f0", lw=0.6)

    fig.tight_layout(pad=0.9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"[OK] SVG gespeichert unter: {out_path}")


def run_interactive(m_sheets: int, mu: float, eps_mm: float, bridge_mm: float, packet_size: int) -> None:
    f_max, _, _ = compute_pull_force(m_sheets, mu, eps_mm, bridge_mm, packet_size=packet_size)
    m_eff = max(2, m_sheets // packet_size)
    eps_eff = eps_mm * packet_size
    alpha_val = mu * eps_eff * (m_eff**2) / (2.0 * bridge_mm)
    print(
        f"Unzertrennliche Notizblöcke: M = {m_sheets} Blätter/Block (Päckchen = {packet_size}, "
        f"s = {bridge_mm:.1f} mm, μ = {mu:.2f}) -> α = {alpha_val:.2f}, "
        f"F_max = {f_max:.1f} N ({f_max/9.81:.1f} kg)."
    )
    if matplotlib.get_backend().lower() == "agg":
        return

    fig, (ax_vis, ax_plot) = plt.subplots(1, 2, figsize=(10, 4.3))
    fig.suptitle(
        f"Experiment 1: Unzertrennliche Notizblöcke — M = {m_sheets}, Päckchen = {packet_size} → F_max = {f_max:.1f} N",
        fontweight="bold",
    )

    m_vals = np.arange(4, max(54, m_sheets + 4), 2)
    f_curve = [compute_pull_force(int(m), mu, eps_mm, bridge_mm, packet_size=packet_size)[0] for m in m_vals]
    ax_plot.semilogy(m_vals, f_curve, color="#d97706", lw=2)
    ax_plot.axvline(m_sheets, color="#2563eb", ls=":", lw=1.4, label=f"Gewählt: M = {m_sheets} ({f_max:.1f} N)")
    dot, = ax_plot.semilogy([m_vals[0]], [f_curve[0]], "o", color="#dc2626", ms=8)
    ax_plot.axhline(400.0, color="#059669", ls="--", label="Mensch (~400 N)")
    ax_plot.set_xlabel("Überlappende Blätter M pro Block")
    ax_plot.set_ylabel("Maximale Haltekraft [N]")
    ax_plot.grid(True, which="both", alpha=0.4)
    ax_plot.legend()

    def update(frame: int):
        m_curr = int(m_vals[frame % len(m_vals)])
        f_now, n_prof, _ = compute_pull_force(m_curr, mu, eps_mm, bridge_mm, packet_size=packet_size)
        dot.set_data([m_curr], [f_now])

        ax_vis.clear()
        ax_vis.set_xlim(-35, 35)
        ax_vis.set_ylim(-6, 6)
        ax_vis.set_title(f"M = {m_curr} Blätter/Block  →  F_max = {f_now:.1f} N ({f_now/9.81:.1f} kg)")
        ax_vis.set_xlabel("Längskoordinate x [mm]")
        ax_vis.set_ylabel("Stapelhöhe y [mm]")

        m_half = len(n_prof)
        n_max = max(float(np.max(n_prof)), 1e-6)
        step = max(1, m_half // 12)
        x_kink_l = min(22.0, -30.0 + bridge_mm)
        x_kink_r = max(-22.0, 30.0 - bridge_mm)
        for k in range(1, m_half + 1, step):
            yk = 2.0 * k * eps_mm * packet_size
            intensity = min(1.0, np.log1p(n_prof[k - 1]) / np.log1p(n_max))
            col = plt.cm.YlOrRd(0.25 + 0.7 * intensity)
            for sgn in (+1, -1):
                ax_vis.plot([-30.0, x_kink_l, x_kink_r], [sgn * 0.5 * yk, sgn * yk, sgn * yk], color=col, lw=1.6)
                ax_vis.plot([30.0, x_kink_r, x_kink_l], [sgn * 0.48 * yk, sgn * 0.96 * yk, sgn * 0.96 * yk], color="#0284c7", lw=1.2, alpha=0.7)
        return (dot,)

    _anim = FuncAnimation(fig, update, frames=len(m_vals), interval=150, blit=False)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Unzertrennliche Notizblöcke")
    parser.add_argument("--sheets", type=int, default=40, help="Blattzahl M pro Block (Standard: 40)")
    parser.add_argument("--packet", type=int, default=1, help="Blätter pro Päckchen (1 oder 10)")
    parser.add_argument("--mu", type=float, default=0.65, help="Haftreibungskoeffizient Papier-Papier")
    parser.add_argument("--eps", type=float, default=0.10, help="Blattdicke in mm")
    parser.add_argument("--bridge", type=float, default=10.0, help="Freie Übergangslänge s in mm")
    parser.add_argument("--save-svg", action="store_true", help="Speichert SVG für den Physik-Anhang")
    args = parser.parse_args()

    svg_out = Path(__file__).resolve().parent.parent / "assets/svg/student/notizbloecke_sim.svg"
    if args.save_svg:
        save_book_svg(svg_out, args.mu, args.eps, args.bridge)
    else:
        run_interactive(args.sheets, args.mu, args.eps, args.bridge, args.packet)


if __name__ == "__main__":
    main()
