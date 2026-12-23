#!/usr/bin/env python3
"""
luftdruck_zeitung_sim.py — Simulation zu Experiment Nr. 2: Unbesiegbare Luftdruck-Zeitung
Modelliert die gekoppelte Elastomechanik und Squeeze-Film-Aerodynamik (Reynolds-Spaltströmung)
einer überstehenden Holzleiste unter einer flach ausgebreiteten Zeitungs-Doppelseite.

Aufruf:
  pixi run sim-luftdruck-zeitung              # Interaktive Visualisierung / Animation
  pixi run sim-luftdruck-zeitung --save-svg   # Exportiert Buch-Grafik nach assets/svg/student/
"""

from __future__ import annotations
import argparse
import os
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


@dataclass
class SimResult:
    t: np.ndarray
    w_hand: np.ndarray
    theta_deg: np.ndarray
    dp_pa: np.ndarray
    m_kante: np.ndarray
    m_bruch: float
    broke: bool
    t_break: float | None


def simulate_strike(
    v0: float = 5.0,
    width_b: float = 0.70,
    depth_t: float = 0.50,
    h0_mm: float = 0.55,
    overhang_l2: float = 0.10,
    mode: str = "sheet",
    stop_at_break: bool = True,
) -> SimResult:
    """
    Integriert das gekoppelte DGL-System aus Balkenrotation theta(t) um die Tischkante
    und isothermem Unterdruck dp(t) = p0 - p(t) im dünnen Luftspalt h(theta) unter dem Papier.
    """
    p0 = 101325.0       # Atmosphärendruck [Pa]
    eta = 1.82e-5       # Dynamische Viskosität von Luft bei 20 °C [Pa*s]
    rho_air = 1.20      # Luftdichte [kg/m^3]
    g = 9.81

    # Holzleiste (Maler-Rührholz 35 cm Gesamtlänge: l2 Überstand, l1 = 0,35 - l2 auf Tisch, Schlag bei a = 0,8 * l2)
    l_total = 0.35
    l2 = float(np.clip(overhang_l2, 0.04, 0.25))
    l1 = l_total - l2
    a = 0.80 * l2
    b_h, d_h = 0.022, 0.0035
    e_mod = 10.0e9      # E-Modul Fichten-/Kiefernholz [Pa]
    sigma_b = 75.0e6    # Biegefestigkeit [Pa]

    i_y = b_h * d_h**3 / 12.0
    w_y = b_h * d_h**2 / 6.0
    m_bruch = sigma_b * w_y  # ~ 3.37 N*m

    # Effektive Steifigkeit aus Kragarm-Biegung (Spannweite l1 + Überstand a) und Handkontakt
    k_beam = 3.0 * e_mod * i_y / (a**2 * (l1 + a))
    k_hand = 1800.0
    k_eff = 1.0 / (1.0 / k_beam + 1.0 / k_hand)

    m_h = 500.0 * (l1 + l2) * b_h * d_h
    j_holz = (1.0 / 3.0) * m_h * (l1**3 + l2**3) / (l1 + l2)
    h0 = h0_mm * 1e-3

    if mode == "none":
        a_eff = 0.0
        m_p = 0.0
        x_bar = 0.5 * l1
        j_pap, j_luft = 0.0, 0.0
        u_perim, l_flow = 1.0, 0.1
    elif mode == "folded":
        # Falt-Beweis: exakt gleiche Masse (15.8 g) wie große Doppelseite, aber klein gefaltet (ca. 18×13 cm) & undicht
        b_fold = 0.18 if width_b > 0.30 else width_b
        t_fold = 0.13 if depth_t > 0.25 else depth_t
        area = b_fold * t_fold
        m_p = 0.045 * (0.70 * 0.50)
        a_eff = 0.50 * area
        h0 = 2.5e-3
        x_bar = 0.5 * min(l1, t_fold)
        j_pap = (1.0 / 3.0) * m_p * min(l1, t_fold) ** 2
        j_luft = 0.0
        u_perim = 2.0 * (b_fold + t_fold)
        l_flow = 0.25 * min(b_fold, t_fold)
    else:
        area = width_b * depth_t
        m_p = 0.045 * area
        a_eff = 0.70 * area
        x_bar = 0.5 * min(l1, depth_t)
        j_pap = (1.0 / 3.0) * m_p * min(l1, depth_t) ** 2
        m_luft = 0.35 * rho_air * (a_eff**1.5)
        j_luft = m_luft * (x_bar**2)
        u_perim = width_b + 2.0 * depth_t  # 3 freie Ränder auf dem Tisch (1x Breite B + 2x Tiefe T)
        l_flow = 0.25 * min(width_b, depth_t)

    j_ges = j_holz + j_pap + j_luft
    m_grav = m_h * g * 0.5 * (l1 - l2) + m_p * g * x_bar
    c_g = 0.30  # Mittlerer Zelt-Formfaktor h(theta) = h0 + c_g * l1 * theta

    w_stroke = 0.075  # 75 mm maximaler Handhub nach unten
    t_end = 1.25 * w_stroke / max(v0, 1e-3)

    def rhs(t: float, y: np.ndarray) -> list[float]:
        theta, omega, dp = y
        w_hand = min(w_stroke, v0 * t)
        th_pos = max(0.0, theta)
        w_el = max(0.0, w_hand - a * th_pos)
        m_kante = a * k_eff * w_el

        if a_eff > 0.0:
            h = h0 + c_g * l1 * th_pos
            dh = c_g * l1 * max(0.0, omega)
            tau_l = (12.0 * eta * l_flow * a_eff) / (p0 * u_perim * h**2)
            ddp = ((p0 - dp) / h) * dh - dp / tau_l
            m_luft = a_eff * x_bar * max(0.0, dp)
        else:
            ddp = 0.0
            m_luft = 0.0

        m_net = m_kante - m_luft - m_grav - 0.015 * omega
        if theta <= 0.0 and omega <= 0.0 and m_net <= 0.0:
            return [0.0, 0.0, ddp]
        if theta <= 0.0 and omega < 0.0:
            return [0.0, max(0.0, m_net / j_ges), ddp]
        return [omega, m_net / j_ges, ddp]

    def hit_break(t: float, y: np.ndarray) -> float:
        w_hand = min(w_stroke, v0 * t)
        w_el = max(0.0, w_hand - a * max(0.0, y[0]))
        return a * k_eff * w_el - m_bruch

    hit_break.terminal = stop_at_break
    hit_break.direction = 1

    t_eval = np.linspace(0.0, t_end, 450)
    sol = solve_ivp(
        rhs,
        (0.0, t_end),
        [0.0, 0.0, 0.0],
        method="LSODA",
        t_eval=t_eval,
        events=hit_break,
        max_step=t_end / 500.0,
        rtol=1e-6,
        atol=1e-8,
    )

    t_arr = sol.t
    th_arr = np.maximum(0.0, sol.y[0])
    dp_arr = np.maximum(0.0, sol.y[2])
    broke = len(sol.t_events[0]) > 0
    t_break = float(sol.t_events[0][0]) if broke else None

    if stop_at_break and broke:
        t_arr = np.append(t_arr, t_break)
        th_end = max(0.0, float(sol.y_events[0][0][0]))
        dp_end = max(0.0, float(sol.y_events[0][0][2]))
        th_arr = np.append(th_arr, th_end)
        dp_arr = np.append(dp_arr, dp_end)

    w_hands = np.minimum(w_stroke, v0 * t_arr)
    m_kante = a * k_eff * np.maximum(0.0, w_hands - a * th_arr)

    return SimResult(
        t=t_arr,
        w_hand=w_hands,
        theta_deg=np.degrees(th_arr),
        dp_pa=dp_arr,
        m_kante=m_kante,
        m_bruch=m_bruch,
        broke=broke,
        t_break=t_break,
    )


def save_book_svg(out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.4,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    # 1. Links: Maximales Biegemoment an der Tischkante über Schlaggeschwindigkeit v0
    v_grid = np.geomspace(0.02, 7.0, 42)
    m_news = [float(np.max(simulate_strike(v, 0.70, 0.50, h0_mm=0.55, stop_at_break=False).m_kante)) for v in v_grid]
    m_wavy = [float(np.max(simulate_strike(v, 0.70, 0.50, h0_mm=1.35, stop_at_break=False).m_kante)) for v in v_grid]
    m_a5 = [float(np.max(simulate_strike(v, 0.21, 0.15, h0_mm=0.55, stop_at_break=False).m_kante)) for v in v_grid]
    m_fold = [float(np.max(simulate_strike(v, 0.18, 0.13, mode="folded", stop_at_break=False).m_kante)) for v in v_grid]
    m_bruch = simulate_strike().m_bruch

    ax1.set_facecolor("#ffffff")
    ax1.axhspan(m_bruch, 4.5, color="#dcfce7", alpha=0.55)
    ax1.semilogx(v_grid, m_news, color="#d97706", lw=2.2, label="Große Zeitung (glatt, 70×50 cm)")
    ax1.semilogx(v_grid, m_wavy, "--", color="#2563eb", lw=1.6, label=r"Wellig / Luftblasen ($h_0$ = 1,35 mm)")
    ax1.semilogx(v_grid, m_a5, color="#64748b", lw=1.6, label="Kleines Notizblatt (DIN A5)")
    ax1.semilogx(v_grid, m_fold, ":", color="#94a3b8", lw=1.6, label="Gefaltete Zeitung (16 g)")
    m_str = f"{m_bruch:.2f}".replace(".", ",")
    ax1.axhline(m_bruch, color="#059669", ls="-.", lw=1.4, label=f"Bruchgrenze Holz ({m_str} Nm)")

    ax1.set_title("1. Geschwindigkeits-Schwelle & Fläche", fontweight="bold", color="#0f172a", fontsize=8.9)
    ax1.set_xlabel(r"Schlaggeschwindigkeit $v_0$ [m/s] (log)")
    ax1.set_ylabel(r"Max. Kantenmoment $M_{\mathrm{max}}$ [Nm]")
    ax1.set_xlim(0.02, 7.0)
    ax1.set_ylim(0.0, 4.35)
    ax1.grid(True, which="both", color="#e2e8f0", lw=0.55)
    ax1.legend(loc="upper left", fontsize=6.2, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # 2. Rechts: Verlauf Biegemoment über normiertem Handweg (Zeitlupe vs. Blitz-Schlag)
    res_fast = simulate_strike(v0=5.0, stop_at_break=True)
    res_med = simulate_strike(v0=0.45, stop_at_break=True)
    res_slow = simulate_strike(v0=0.05, stop_at_break=True)

    ax2.set_facecolor("#ffffff")
    ax2.plot(res_fast.w_hand * 1e3, res_fast.m_kante, color="#dc2626", lw=2.2, label="Blitz-Schlag (5,0 m/s → Bruch!)")
    if res_fast.broke:
        ax2.plot(res_fast.w_hand[-1] * 1e3, res_fast.m_kante[-1], "X", color="#dc2626", ms=7)
    ax2.plot(res_med.w_hand * 1e3, res_med.m_kante, "--", color="#d97706", lw=1.7, label="Zaghaft (0,45 m/s → hebt ab)")
    ax2.plot(res_slow.w_hand * 1e3, res_slow.m_kante, color="#2563eb", lw=1.9, label="Zeitlupe (0,05 m/s → Luft strömt)")
    ax2.axhline(m_bruch, color="#059669", ls="-.", lw=1.3)

    ax2.set_title("2. Zeitlupe vs. Blitz-Schlag", fontweight="bold", color="#0f172a", fontsize=8.9)
    ax2.set_xlabel(r"Abwärtsweg der Hand $w_{\mathrm{Hand}}$ [mm]")
    ax2.set_ylabel(r"Biegemoment $M_{\mathrm{Kante}}$ [Nm]")
    ax2.set_xlim(0, 75)
    ax2.set_ylim(0, 3.85)
    ax2.grid(True, color="#e2e8f0", lw=0.6)
    ax2.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(pad=0.85)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"[OK] SVG gespeichert unter: {out_path}")


def run_interactive(
    v0: float, width_b: float, depth_t: float, h0_mm: float, overhang_l2: float, mode: str
) -> None:
    res = simulate_strike(
        v0=v0, width_b=width_b, depth_t=depth_t, h0_mm=h0_mm, overhang_l2=overhang_l2, mode=mode
    )
    eff_b = 0.18 if (mode == "folded" and width_b > 0.30) else width_b
    eff_t = 0.13 if (mode == "folded" and depth_t > 0.25) else depth_t
    status = f"HOLZ BRICHT nach {res.t_break*1e3:.1f} ms!" if res.broke else f"Kein Bruch (Kippwinkel {res.theta_deg[-1]:.1f}°)"
    print(
        f"Experiment 2 (Luftdruck-Zeitung): v0={v0:.2f} m/s, Überstand={overhang_l2*100:.0f} cm, "
        f"Fläche={eff_b*100:.0f}×{eff_t*100:.0f} cm ({mode}), "
        f"M_max={np.max(res.m_kante):.2f} Nm (M_Bruch={res.m_bruch:.2f} Nm), "
        f"dp_max={np.max(res.dp_pa):.1f} Pa -> {status}"
    )
    if matplotlib.get_backend().lower() == "agg":
        return

    fig, (ax_vis, ax_m) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    status_str = "BRUCH an Tischkante!" if res.broke else "Zeitung/Leiste hebt ab (kein Bruch)"
    fig.suptitle(f"Experiment 2: Unbesiegbare Luftdruck-Zeitung — $v_0$ = {v0:.2f} m/s ({status_str})", fontweight="bold")

    ax_m.plot(res.t * 1e3, res.m_kante, color="#d97706", lw=2, label=r"$M_{\mathrm{Kante}}(t)$")
    ax_m.axhline(res.m_bruch, color="#059669", ls="--", label="Bruchmoment Holz")
    dot, = ax_m.plot([res.t[0] * 1e3], [res.m_kante[0]], "o", color="#dc2626", ms=7)
    ax_m.set_xlabel("Zeit t [ms]")
    ax_m.set_ylabel("Kantenmoment [Nm]")
    ax_m.grid(True, alpha=0.4)
    ax_m.legend()

    l2 = float(np.clip(overhang_l2, 0.04, 0.25))
    l1 = 0.35 - l2
    a = 0.80 * l2

    def update(frame: int):
        idx = min(frame, len(res.t) - 1)
        th = np.radians(res.theta_deg[idx])
        w_h = res.w_hand[idx]
        w_el = max(0.0, w_h - a * th)
        dot.set_data([res.t[idx] * 1e3], [res.m_kante[idx]])

        ax_vis.clear()
        ax_vis.set_xlim(-0.30, 0.22)
        ax_vis.set_ylim(-0.11, 0.24)
        ax_vis.fill_between([-0.30, 0.0], [-0.03, -0.03], [0.0, 0.0], color="#cbd5e1", edgecolor="#475569")

        # Innerer Teil der Leiste + physikalisch konsistente Biegelinie / Bruch des Überstands
        x_in = -l1 * np.cos(th)
        z_in = l1 * np.sin(th)
        ax_vis.plot([x_in, 0.0], [z_in, 0.0], color="#d97706", lw=4)

        is_snapped = res.broke and idx == len(res.t) - 1
        if is_snapped:
            ax_vis.plot([0.004, l2], [-0.002, -l2 * 0.55], color="#f59e0b", lw=4)
            ax_vis.plot([0.0], [0.0], "X", color="#dc2626", ms=9)
        else:
            xs = np.linspace(0.0, l2, 20)
            zs = -xs * np.sin(th) - w_el * np.minimum(xs / a, 1.25) ** 2
            ax_vis.plot(xs, zs, color="#f59e0b", lw=4)

        # Zeitung nur zeichnen, wenn mode != "none"
        if mode != "none":
            x_left = -min(depth_t, 0.29)
            x_tip = max(x_left, x_in)
            lw_p = 4.0 if mode == "folded" else 2.2
            ax_vis.plot([x_left, x_tip, 0.0], [0.002, z_in + 0.003, 0.003], color="#1e293b", lw=lw_p)

        ax_vis.set_title(f"t = {res.t[idx]*1e3:.1f} ms | Δp = {res.dp_pa[idx]:.0f} Pa | θ = {res.theta_deg[idx]:.2f}°")
        ax_vis.set_xlabel("x [m] (Tischkante bei x = 0)")
        ax_vis.set_ylabel("Höhe z [m]")
        return (dot,)

    step = max(1, len(res.t) // 80)
    frames = list(range(0, len(res.t), step)) + [len(res.t) - 1]
    _anim = FuncAnimation(fig, update, frames=frames, interval=50, blit=False)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Unbesiegbare Luftdruck-Zeitung")
    parser.add_argument("--speed", type=float, default=5.0, help="Schlaggeschwindigkeit v0 in m/s (Standard: 5.0)")
    parser.add_argument("--width", type=float, default=0.70, help="Zeitungsbreite B in m (Standard: 0.70)")
    parser.add_argument("--depth", type=float, default=0.50, help="Zeitungstiefe T in m (Standard: 0.50)")
    parser.add_argument("--gap", type=float, default=0.55, help="Initiale mittlere Spalthöhe h0 in mm (Standard: 0.55)")
    parser.add_argument("--overhang", type=float, default=0.10, help="Überstand l2 der 35-cm-Leiste in m (Standard: 0.10)")
    parser.add_argument("--mode", choices=["sheet", "folded", "none"], default="sheet", help="Versuchsmodus")
    parser.add_argument("--save-svg", action="store_true", help="Speichert SVG für den Physik-Anhang")
    args = parser.parse_args()

    svg_out = Path(__file__).resolve().parent.parent / "assets/svg/student/luftdruck_zeitung_sim.svg"
    if args.save_svg:
        save_book_svg(svg_out)
    else:
        run_interactive(args.speed, args.width, args.depth, args.gap, args.overhang, args.mode)


if __name__ == "__main__":
    main()
