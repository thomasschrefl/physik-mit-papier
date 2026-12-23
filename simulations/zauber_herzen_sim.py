#!/usr/bin/env python3
"""
zauber_herzen_sim.py — Simulation zu Experiment Nr. 5: Verkettete Zauber-Herzen (Möbiusband)
Modelliert:
  1. 3D-Bandtopologie zweier orthogonal verklebter, um n_1 bzw. n_2 Halbdrehungen
     verdrillter Papierbänder (L = 280 mm, w = 24 mm) nach dem Längs-Mittelschnitt:
     Komponentenzerlegung über die vier 90°-Klebeecken (Q_++, Q_--, Q_+-, Q_-+) und
     numerische Berechnung der Gaußschen Verschlingungszahl Lk = (n_1 - n_2) / 2,
     der Călugăreanu-Selbstverschlingungszahl SLk = Tw + Wr am Einzelband sowie des
     Drittel-Schnitts (u = w / 3 = 8,0 mm).
  2. Abwickelbare Bandmechanik (Darboux-Wunderlich-Funktional für endliches Seitenverhältnis
     lambda = L / w > sqrt(3)) vor dem Schnitt im Vergleich zur planaren Euler-Elastika
     der beiden entspannten Papier-Herzen nach dem Aufschnappen.

Aufruf:
  pixi run sim-zauber-herzen              # Interaktive Visualisierung / Zusammenfassung
  pixi run sim-zauber-herzen --save-svg   # Exportiert Buch-Grafik nach assets/svg/student/
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, root

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-physik-mit-papier")
import matplotlib

if "--save-svg" in os.sys.argv or (
    not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Standard-Geometrie & Materialparameter (80–90-g/m²-Papier, 1:1-Vorlage Anhang B1)
L_STRIP_MM_DEF = 280.0     # Effektiver Ringumfang L nach Verkleben [mm]
W_STRIP_MM_DEF = 24.0      # Streifenbreite w [mm]
H_PAPER_MM = 0.10          # Papierdicke h (80–90 g/m²) [mm]
E_PAPER_PA = 4.0e9         # Elastizitätsmodul Kopierpapier [Pa]
NU_PAPER = 0.30            # Querkontraktionszahl [-]
# Platten-Biegesteifigkeit D = E * h^3 / (12 * (1 - nu^2)) [J]
D_BEND_J = (E_PAPER_PA * ((H_PAPER_MM * 1e-3) ** 3)) / (12.0 * (1.0 - NU_PAPER ** 2))
LAMBDA_MIN_HW = float(np.sqrt(3.0))  # Halpern-Weaver-Schranke L/w > sqrt(3) ≈ 1,732


def gauss_linking_number(curve1: np.ndarray, curve2: np.ndarray) -> float:
    """
    Diskretes Gaußsches Verschlingungsintegral zweier geschlossener 3D-Polygonzüge:
      Lk(Gamma_1, Gamma_2) = (1 / 4*pi) * oint oint ((r_1 - r_2) . (dr_1 x dr_2)) / |r_1 - r_2|^3
    """
    r1 = 0.5 * (curve1 + np.roll(curve1, -1, axis=0))
    dr1 = np.roll(curve1, -1, axis=0) - curve1
    r2 = 0.5 * (curve2 + np.roll(curve2, -1, axis=0))
    dr2 = np.roll(curve2, -1, axis=0) - curve2

    diff = r1[:, None, :] - r2[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    dist3 = np.maximum(dist ** 3, 1e-18)
    cross = np.cross(dr1[:, None, :], dr2[None, :, :])
    integrand = np.sum(diff * cross, axis=-1) / dist3
    return float(np.sum(integrand) / (4.0 * np.pi))


def build_crossed_cut_curves(
    n1: int = -1,
    n2: int = +1,
    length_mm: float = L_STRIP_MM_DEF,
    width_mm: float = W_STRIP_MM_DEF,
    n_pts: int = 500,
) -> dict[str, int | float | list[np.ndarray]]:
    """
    Konstruiert die geschlossenen 3D-Mittellinien nach dem Längs-Mittelschnitt zweier
    im 90°-Kreuz verklebter Papierbänder mit Halbdrehungszahlen (n1, n2).
    """
    a = 0.5 * width_mm
    hw = 0.25 * width_mm
    eps = 0.6  # Klebeschicht-Versatz in z-Richtung [mm]
    l_free = max(40.0, length_mm - width_mm)
    r_loop = l_free / np.pi

    th = np.linspace(0.0, np.pi, n_pts)

    # Ring 1 (in x-z-Halbebene z <= 0, Klebefeld [-a, a]^2 bei z = 0)
    x1 = (a + 0.72 * r_loop * np.sin(th)) * np.cos(th)
    z1 = -1.05 * r_loop * np.sin(th)
    c1 = np.column_stack([x1, np.zeros_like(th), z1])
    t1 = np.gradient(c1, axis=0)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    ey = np.array([0.0, 1.0, 0.0])
    b1 = np.cross(t1, ey)
    w1 = np.cos(n1 * th)[:, None] * ey + np.sin(n1 * th)[:, None] * b1

    # Ring 2 (in y-z-Halbebene z >= eps, Klebefeld [-a, a]^2 bei z = +eps)
    y2 = (a + 0.72 * r_loop * np.sin(th)) * np.cos(th)
    z2 = eps + 1.05 * r_loop * np.sin(th)
    c2 = np.column_stack([np.zeros_like(th), y2, z2])
    t2 = np.gradient(c2, axis=0)
    t2 /= np.linalg.norm(t2, axis=1, keepdims=True)
    ex = np.array([1.0, 0.0, 0.0])
    b2 = np.cross(t2, ex)
    w2 = np.cos(n2 * th)[:, None] * ex + np.sin(n2 * th)[:, None] * b2

    # 4 rechtwinklige Klebeecken Q_++, Q_--, Q_+-, Q_-+ nach dem Kreuzschnitt
    q_pp = np.array([[+hw, +hw, 0.5 * eps]])
    q_mm = np.array([[-hw, -hw, 0.5 * eps]])
    q_pm = np.array([[+hw, -hw, 0.5 * eps]])
    q_mp = np.array([[-hw, +hw, 0.5 * eps]])

    if (n1 % 2 != 0) and (n2 % 2 != 0):
        # Zwei getrennte Herz-Komponenten: Gamma_1 (Q_++ <-> Q_--) und Gamma_2 (Q_+- <-> Q_-+)
        gamma1 = np.vstack([q_pp, c1 + hw * w1, q_mm, (c2 + hw * w2)[::-1]])
        gamma2 = np.vstack([q_pm, c1 - hw * w1, q_mp, c2 - hw * w2])
        lk_num = gauss_linking_number(gamma1, gamma2)
        lk_exact = 0.5 * (n1 - n2)
        return {
            "n_components": 2,
            "curves": [gamma1, gamma2],
            "lk_num": lk_num,
            "lk_exact": lk_exact,
            "linked": abs(round(lk_num)) >= 1,
        }

    if (n1 % 2 == 0) and (n2 % 2 == 0):
        # Alle 4 Ecken verbinden sich zu EINEM einzigen geschlossenen Rahmen!
        frame = np.vstack([
            q_pp, c1 + hw * w1, q_mp, c2 - hw * w2,
            q_mm, (c1 - hw * w1)[::-1], q_pm, (c2 + hw * w2)[::-1],
        ])
        return {
            "n_components": 1,
            "curves": [frame],
            "lk_num": 0.0,
            "lk_exact": 0.0,
            "linked": False,
        }

    # Gemischt (ein Band gerade, ein Band ungerade): ebenfalls 1 geschlossenes langes Band über alle 4 Ecken!
    if n1 % 2 != 0:
        mixed = np.vstack([
            q_pp, c1 + hw * w1, q_mm, (c2 - hw * w2)[::-1],
            q_mp, (c1 - hw * w1)[::-1], q_pm, (c2 + hw * w2)[::-1],
        ])
    else:
        mixed = np.vstack([
            q_pp, c1 + hw * w1, q_mp, c2 - hw * w2,
            q_pm, c1 - hw * w1, q_mm, (c2 + hw * w2)[::-1],
        ])
    return {
        "n_components": 1,
        "curves": [mixed],
        "lk_num": 0.0,
        "lk_exact": 0.0,
        "linked": False,
    }


def compute_single_strip_cuts(n_half_twists: int = 1, n_pts: int = 1200) -> dict[str, float]:
    """
    Prüft am einzelnen verdrillten Band (ungerades n):
      - Mittelschnitt (u = w/2): Selbstverschlingungszahl SLk = Tw + Wr = 2*n -> n' = 4*n Halbdrehungen
      - Drittelschnitt (u = w/3): Verschlingungszahl Lk(Innenband L, Außenband 2L) = n
    """
    r_rad = 45.0
    th2 = np.linspace(0.0, 4.0 * np.pi, n_pts, endpoint=False)
    c_two = np.column_stack([r_rad * np.cos(th2), r_rad * np.sin(th2), np.zeros_like(th2)])
    er = np.column_stack([np.cos(th2), np.sin(th2), np.zeros_like(th2)])
    ez = np.array([0.0, 0.0, 1.0])
    phi = 0.5 * n_half_twists * th2
    w_vec = np.cos(phi)[:, None] * er - np.sin(phi)[:, None] * ez

    g_center_half = c_two + 3.0 * w_vec
    g_edge_half = c_two + 5.0 * w_vec
    slk_half = gauss_linking_number(g_center_half, g_edge_half)

    th1 = np.linspace(0.0, 2.0 * np.pi, n_pts // 2, endpoint=False)
    c_inner = np.column_stack([r_rad * np.cos(th1), r_rad * np.sin(th1), np.zeros_like(th1)])
    lk_third = gauss_linking_number(c_inner, g_center_half)

    return {
        "slk_midcut": slk_half,
        "n_prime_halftwists": 2.0 * slk_half,
        "lk_third_cut": lk_third,
    }


def solve_wunderlich_moebius_ratio(aspect_lambda: float, n_grid: int = 84, n_modes: int = 5, seed: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """
    Minimiert das dimensionslose Darboux-Wunderlich-Biegeenergiefunktional U_W / U_0
    eines abwickelbaren Möbiusbandes (n = ±1, K = 0) mit Seitenverhältnis lambda = L / w
    unter Nutzung der exakten C_2-Symmetrie auf s in [0, pi]:
      r_x(pi) = 0,  r_y(pi) = 0,  T_z(pi) = 0,  N_z(pi) = 0.
    Hierbei ist U_0 = 2 * pi^2 * D * w / L die Biegeenergie des unverdrillten Zylinders.
    """
    s = np.linspace(0.0, np.pi, n_grid, endpoint=False)
    ds = np.pi / n_grid
    sm = s + 0.5 * ds
    m_arr = np.arange(1, 2 * n_modes, 2, dtype=float)
    cos_m = np.cos(0.5 * m_arr[:, None] * sm[None, :])
    sin_m = np.sin(0.5 * m_arr[:, None] * sm[None, :])
    inv_lam = 1.0 / aspect_lambda

    def integrate_half(params: np.ndarray) -> tuple[float, np.ndarray]:
        a = params[:n_modes]
        b = params[n_modes:]
        kn = a @ cos_m
        eta = b @ sin_m
        deta = (0.5 * (b * m_arr)) @ cos_m
        tg = eta * kn

        q_mat = np.eye(3)
        r_vec = np.zeros(3)
        for k in range(n_grid):
            kk = kn[k]
            tt = tg[k]
            om = float(np.hypot(kk, tt))
            th = om * ds
            r_vec += q_mat[0] * (0.5 * ds)
            if om > 1e-12:
                u_v = (kk * q_mat[0] - tt * q_mat[1]) / om
                w_v = (tt * q_mat[0] + kk * q_mat[1]) / om
                v_v = q_mat[2]
                c_th, s_th = float(np.cos(th)), float(np.sin(th))
                u_new = c_th * u_v + s_th * v_v
                v_new = -s_th * u_v + c_th * v_v
                q_mat[0] = (kk * u_new + tt * w_v) / om
                q_mat[1] = (-tt * u_new + kk * w_v) / om
                q_mat[2] = v_new
            r_vec += q_mat[0] * (0.5 * ds)

        bc = np.array([r_vec[0], r_vec[1], q_mat[0, 2], q_mat[2, 2]])
        u_abs = np.abs((2.0 * np.pi * inv_lam) * deta)
        u_c = 1.95
        g_c = float(np.log((1.0 + 0.5 * u_c) / (1.0 - 0.5 * u_c)) / u_c)
        dg_c = float((1.0 / (1.0 - 0.25 * u_c * u_c) - g_c) / u_c)
        u_clamped = np.minimum(u_abs, u_c)
        safe = np.where(u_clamped < 1e-5, 1.0, u_clamped)
        g_inner = np.where(
            u_clamped < 1e-5,
            1.0 + (u_clamped ** 2) / 12.0,
            np.log((1.0 + 0.5 * safe) / (1.0 - 0.5 * safe)) / safe,
        )
        g_w = np.where(
            u_abs <= u_c,
            g_inner,
            g_c + dg_c * (u_abs - u_c) + 25.0 * ((u_abs - u_c) ** 2),
        )
        e_ratio = float(np.sum((kn ** 2) * ((1.0 + eta ** 2) ** 2) * g_w) * ds / np.pi)
        return e_ratio, bc

    if seed is None and aspect_lambda < 7.5:
        for lam_step in (10.0, 6.0, 4.2):
            if lam_step > aspect_lambda:
                _, seed = solve_wunderlich_moebius_ratio(lam_step, n_grid=n_grid, n_modes=n_modes, seed=seed)

    if seed is None:
        p0 = np.zeros(2 * n_modes)
        p0[0], p0[1] = 1.42, -0.12
        p0[n_modes], p0[n_modes + 1] = 1.08, 0.08
    else:
        p0 = seed.copy()

    res = minimize(
        lambda p: integrate_half(p)[0],
        p0,
        constraints={"type": "eq", "fun": lambda p: integrate_half(p)[1]},
        method="SLSQP",
        options={"ftol": 1e-8, "maxiter": 220},
    )
    val, _ = integrate_half(res.x)
    return val, res.x


def solve_heart_elastica(
    length_mm: float = L_STRIP_MM_DEF,
    width_mm: float = W_STRIP_MM_DEF,
    invert_top_corner: bool = True,
) -> dict[str, float | np.ndarray]:
    """
    Löst das Randwertproblem der planaren Euler-Elastika theta''(s) + Lambda_x * sin(theta) = 0
    für einen Herz-Halbbogen der freien Länge L_frei = L - w und Breite w' = w / 2:
      - invert_top_corner = True (Möbius-Herz nach 180°-Eckenklappen):
          theta(0) = +pi/4 (eingezogene 90°-Herzkerbe oben) -> theta(L_frei) = -3*pi/4 (90°-Herzspitze unten)
      - invert_top_corner = False (unverdrillte Zitronen-Kontur ohne Ecken-Inversion):
          theta(0) = -pi/4 (konvexe 90°-Ecke oben) -> theta(L_frei) = -3*pi/4 (konvexe 90°-Ecke unten)
    """
    l_free_m = max(20.0, length_mm - width_mm) * 1e-3
    w_half_m = 0.5 * width_mm * 1e-3
    th_start = +0.25 * np.pi if invert_top_corner else -0.25 * np.pi
    th_end_target = -0.75 * np.pi

    def shoot(params: np.ndarray) -> list[float]:
        k0, lam_x = float(params[0]), float(params[1])
        sol = solve_ivp(
            lambda _s, y: [y[1], -lam_x * np.sin(y[0]), np.cos(y[0]), np.sin(y[0])],
            (0.0, l_free_m),
            [th_start, k0, 0.0, 0.0],
            rtol=1e-8,
            atol=1e-10,
        )
        return [float(sol.y[0, -1] - th_end_target), float(sol.y[2, -1])]

    guess = np.array([-5.4 / l_free_m, 10.0 / (l_free_m ** 2)]) if invert_top_corner else np.array([-1.6 / l_free_m, 0.0])
    sol_root = root(shoot, guess, tol=1e-10)
    k0_opt, lam_opt = float(sol_root.x[0]), float(sol_root.x[1])

    s_eval = np.linspace(0.0, l_free_m, 300)
    sol = solve_ivp(
        lambda _s, y: [y[1], -lam_opt * np.sin(y[0]), np.cos(y[0]), np.sin(y[0])],
        (0.0, l_free_m),
        [th_start, k0_opt, 0.0, 0.0],
        t_eval=s_eval,
        rtol=1e-9,
        atol=1e-11,
    )

    x_r_mm = sol.y[2] * 1e3
    y_r_mm = sol.y[3] * 1e3
    kappa_m = sol.y[1]

    # Vollständige geschlossene Kontur (rechter Bogen + gespiegelter linker Bogen)
    x_full_mm = np.concatenate([x_r_mm, -x_r_mm[::-1]])
    y_full_mm = np.concatenate([y_r_mm, y_r_mm[::-1]])

    # Biegeenergie EINES vollständigen Herzens (2 symmetrische Bögen der Breite w' = w/2):
    # U_Herz = 2 * (1/2) * D * w' * int_0^{L_frei} kappa^2(s) ds = D * w' * int kappa^2 ds
    int_k2 = float(np.trapezoid(kappa_m ** 2, s_eval))
    u_one_heart_mj = (D_BEND_J * w_half_m * int_k2) * 1e3

    return {
        "x_full_mm": x_full_mm,
        "y_full_mm": y_full_mm,
        "x_r_mm": x_r_mm,
        "y_r_mm": y_r_mm,
        "width_mm": 2.0 * float(np.max(x_r_mm)),
        "height_mm": float(np.max(y_r_mm) - np.min(y_r_mm)),
        "notch_depth_mm": float(np.max(y_r_mm) - y_r_mm[0]),
        "tip_y_mm": float(y_r_mm[-1]),
        "int_k2_m_inv": int_k2,
        "u_heart_mJ": u_one_heart_mj,
    }


def save_book_svg(
    out_path: Path,
    length_mm: float = L_STRIP_MM_DEF,
    width_mm: float = W_STRIP_MM_DEF,
) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.1,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=150)
    fig.patch.set_facecolor("#f8fafc")

    # 1. Links: Exakte Euler-Elastika-Kontur der beiden verketteten Herzen (Lk = ±1) vs. Zitrone
    heart = solve_heart_elastica(length_mm=length_mm, width_mm=width_mm, invert_top_corner=True)
    lemon = solve_heart_elastica(length_mm=length_mm, width_mm=width_mm, invert_top_corner=False)

    xh = heart["x_full_mm"]
    # Verschiebe y so, dass die untere Spitze bei y = 0 liegt
    yh = heart["y_full_mm"] - float(heart["tip_y_mm"])

    xl = lemon["x_full_mm"]
    yl = lemon["y_full_mm"] - float(np.min(lemon["y_full_mm"]))

    ax1.set_facecolor("#ffffff")
    # Zitronen-Vergleichskontur (ohne 180°-Eckenklappen)
    ax1.plot(xl - 26.0, yl, ":", color="#94a3b8", lw=1.3, label="Ohne 180°-Klappen (Zitrone)")

    # Herz 1 (grün, links zentriert bei x = -26 mm)
    ax1.plot(xh - 26.0, yh, color="#059669", lw=2.3, label="Herz 1 (Euler-Elastika)")
    ax1.plot([-26.0, -26.0], [0.0, float( -heart["tip_y_mm"])], "o", color="#047857", ms=4.2, zorder=5)

    # Herz 2 (blau, rechts versetzt bei x = +42 mm, y = -8 mm -> zwei Kreuzungen für |Lk| = 1!)
    x2 = xh + 42.0
    y2 = yh - 8.0
    ax1.plot(x2, y2, color="#2563eb", lw=2.2, label="Herz 2 (verkettet, |Lk| = 1)")
    ax1.plot([42.0, 42.0], [-8.0, float(-heart["tip_y_mm"]) - 8.0], "s", color="#1d4ed8", ms=4.0, zorder=5)

    # Über-/Unterkreuzung optisch hervorheben (Herz 1 liegt am unteren Schnittpunkt VOR Herz 2)
    mask_over = (xh - 26.0 > 0.0) & (yh > 35.0) & (yh < 72.0)
    ax1.plot((xh - 26.0)[mask_over], yh[mask_over], color="#ffffff", lw=4.6, zorder=6)
    ax1.plot((xh - 26.0)[mask_over], yh[mask_over], color="#059669", lw=2.4, zorder=7)

    w_lbl = f"{heart['width_mm']:.1f}".replace(".", ",")
    h_lbl = f"{heart['height_mm']:.1f}".replace(".", ",")
    d_lbl = f"{heart['notch_depth_mm']:.1f}".replace(".", ",")
    ax1.annotate(
        f"90°-Kerbe\n(Δy = {d_lbl} mm)",
        xy=(-26.0, float(-heart["tip_y_mm"])),
        xytext=(-148.0, 180.0),
        fontsize=6.1,
        fontweight="bold",
        color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.85),
    )
    ax1.text(
        8.0, -29.0,
        f"Je Herz: Breite {w_lbl} mm, Höhe {h_lbl} mm",
        ha="center", fontsize=6.2, color="#334155", fontweight="bold",
    )

    ax1.set_title("1. Euler-Elastika der verketteten Herzen", fontweight="bold", color="#0f172a", fontsize=8.4)
    ax1.set_xlabel("x [mm]")
    ax1.set_ylabel("y [mm]")
    ax1.set_xlim(-156.0, 158.0)
    ax1.set_ylim(-40.0, 236.0)
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, color="#e2e8f0", lw=0.6)
    ax1.legend(loc="upper right", fontsize=5.5, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    # 2. Rechts: Gespeicherte elastische Energie (2 Bänder) vor vs. nach dem Schnitt über lambda = L/w
    lambdas = np.array([18.0, 15.0, 13.0, 11.6667, 9.8, 8.0, 6.4, 5.0, 4.0, 3.3, 2.8, 2.45])
    u_two_cyl_mj = []
    u_two_moeb_mj = []
    u_two_hearts_mj = []

    seed = None
    for lam_val in lambdas:
        l_cur_mm = lam_val * width_mm
        u0_one_mj = (2.0 * (np.pi ** 2) * D_BEND_J * (width_mm * 1e-3) / (l_cur_mm * 1e-3)) * 1e3
        ratio_w, seed = solve_wunderlich_moebius_ratio(float(lam_val), seed=seed)
        h_cur = solve_heart_elastica(length_mm=float(l_cur_mm), width_mm=width_mm, invert_top_corner=True)

        u_two_cyl_mj.append(2.0 * u0_one_mj)
        u_two_moeb_mj.append(2.0 * ratio_w * u0_one_mj)
        u_two_hearts_mj.append(2.0 * float(h_cur["u_heart_mJ"]))

    lam_ref = length_mm / width_mm
    idx_ref = int(np.argmin(np.abs(lambdas - lam_ref)))
    u_pre_ref = u_two_moeb_mj[idx_ref]
    u_post_ref = u_two_hearts_mj[idx_ref]
    du_pct = 100.0 * (u_pre_ref - u_post_ref) / u_pre_ref

    ax2.set_facecolor("#ffffff")
    ax2.axvspan(1.4, LAMBDA_MIN_HW, color="#fee2e2", alpha=0.88, label="Sperrzone λ < √3")
    ax2.axvline(LAMBDA_MIN_HW, color="#dc2626", lw=1.0, ls="--")

    ax2.plot(lambdas, u_two_moeb_mj, color="#ea580c", lw=2.1, label="Vor Schnitt: 2 Möbiusringe (2 U_W)")
    ax2.plot(lambdas, u_two_cyl_mj, "--", color="#2563eb", lw=1.6, label="Referenz: 2 Zylinder (2 U₀)")
    ax2.plot(lambdas, u_two_hearts_mj, color="#059669", lw=2.1, label="Nach Schnitt: 2 Herzen (2 U_Herz)")

    # Referenzlinie bei lambda = 280 / 24 = 11,67 + Schnapp-Energiepfeil
    ax2.axvline(lam_ref, color="#94a3b8", lw=0.9, ls=":")
    ax2.plot([lam_ref], [u_pre_ref], "o", color="#ea580c", ms=5.0, zorder=6)
    ax2.plot([lam_ref], [u_post_ref], "o", color="#059669", ms=5.0, zorder=6)
    ax2.annotate(
        "",
        xy=(lam_ref, u_post_ref + 0.15),
        xytext=(lam_ref, u_pre_ref - 0.15),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6),
    )
    du_lbl = f"{u_pre_ref - u_post_ref:.2f}".replace(".", ",")
    ax2.annotate(
        f"Schnapp!\n−{du_lbl} mJ (−{du_pct:.0f} %)",
        xy=(lam_ref, 0.5 * (u_pre_ref + u_post_ref)),
        xytext=(lam_ref - 0.6, 8.8),
        fontsize=6.3,
        fontweight="bold",
        color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.85),
    )

    ax2.set_title("2. Biegeenergie & Schnapp-Entspannung", fontweight="bold", color="#0f172a", fontsize=8.4)
    ax2.set_xlabel("Seitenverhältnis λ = L / w (bei w = 24 mm)")
    ax2.set_ylabel("Elastische Energie U [mJ]")
    ax2.set_xlim(1.3, 18.2)
    ax2.set_ylim(0.0, 18.5)
    ax2.grid(True, color="#e2e8f0", lw=0.6)
    ax2.legend(loc="upper right", fontsize=5.6, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(pad=0.85)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    print(f"[OK] SVG gespeichert unter: {out_path}")


def print_summary(n1: int, n2: int, length_mm: float, width_mm: float) -> None:
    lam = length_mm / width_mm
    topo = build_crossed_cut_curves(n1=n1, n2=n2, length_mm=length_mm, width_mm=width_mm)
    topo_same = build_crossed_cut_curves(n1=+1, n2=+1, length_mm=length_mm, width_mm=width_mm)
    single = compute_single_strip_cuts(n_half_twists=1)

    u0_one_mj = (2.0 * (np.pi ** 2) * D_BEND_J * (width_mm * 1e-3) / (length_mm * 1e-3)) * 1e3
    ratio_w, _ = solve_wunderlich_moebius_ratio(lam)
    u_moeb_one_mj = ratio_w * u0_one_mj
    heart = solve_heart_elastica(length_mm=length_mm, width_mm=width_mm, invert_top_corner=True)

    u_pre_tot = 2.0 * u_moeb_one_mj
    u_post_tot = 2.0 * float(heart["u_heart_mJ"])
    rel_drop = 100.0 * (u_pre_tot - u_post_tot) / u_pre_tot

    print("=== 1. TOPOLOGIE & GAUSSSCHE VERSCHLINGUNGSZAHL DER KREUZ-BÄNDER ===")
    print(
        f"Streifen: L = {length_mm:.1f} mm, w = {width_mm:.1f} mm (lambda = L/w = {lam:.2f} > sqrt(3) = {LAMBDA_MIN_HW:.3f})"
    )
    print(
        f"Aktuelle Verdrillung: Ring A n_1 = {n1:+d}, Ring B n_2 = {n2:+d} Halbdrehungen "
        f"-> Komponenten nach Kreuzschnitt: {topo['n_components']}"
    )
    if topo["n_components"] == 2:
        print(
            f"Gauß-Integral Lk_num = {topo['lk_num']:+.4f} (exakt (n_1 - n_2)/2 = {topo['lk_exact']:+.1f}) "
            f"-> {'UNTRENNBAR VERKETTET!' if topo['linked'] else 'GETRENNT (fallen einzeln auseinander)!'}"
        )
    print(
        f"Vergleich gleiche Richtung (+1, +1): Lk_num = {topo_same['lk_num']:+.4f} -> 2 getrennte Einzel-Herzen!"
    )
    print(
        f"Einzelband (n = +1): Mittelschnitt SLk = {single['slk_midcut']:+.3f} (n' = {single['n_prime_halftwists']:+.1f} Halbdrehungen, Länge 2L) | "
        f"Drittelschnitt (u = w/3): Lk(L-Ring, 2L-Ring) = {single['lk_third_cut']:+.3f}"
    )

    print("\n=== 2. DARBOUX-WUNDERLICH-BANDENERGIE & EULER-ELASTIKA DER HERZFORM ===")
    print(
        f"Papier (h = {H_PAPER_MM:.2f} mm, E = {E_PAPER_PA*1e-9:.1f} GPa): Biegesteifigkeit D = {D_BEND_J*1e3:.4f} mJ"
    )
    print(
        f"Vor dem Schnitt (pro Band): U_0 (Zylinder) = {u0_one_mj:.3f} mJ | "
        f"U_W (Möbius) = {u_moeb_one_mj:.3f} mJ (Faktor U_W/U_0 = {ratio_w:.3f})"
    )
    print(
        f"Euler-Elastika Herz (L_frei = {length_mm - width_mm:.1f} mm, w' = {0.5*width_mm:.1f} mm): "
        f"Breite W = {heart['width_mm']:.1f} mm, Höhe H = {heart['height_mm']:.1f} mm, "
        f"Kerbtiefe dy = {heart['notch_depth_mm']:.1f} mm"
    )
    print(
        f"Energiesprung (2 Ringe -> 2 Herzen): U_vor = {u_pre_tot:.3f} mJ -> U_nach = {u_post_tot:.3f} mJ "
        f"(Freisetzung dU = -{u_pre_tot - u_post_tot:.3f} mJ = -{rel_drop:.1f} %)"
    )


def run_interactive(n1: int, n2: int, length_mm: float, width_mm: float) -> None:
    print_summary(n1, n2, length_mm, width_mm)
    if matplotlib.get_backend().lower() == "agg":
        return

    topo = build_crossed_cut_curves(n1=n1, n2=n2, length_mm=length_mm, width_mm=width_mm)
    fig = plt.figure(figsize=(7.4, 4.4))
    ax = fig.add_subplot(111, projection="3d")
    fig.suptitle(
        f"Verkettete Zauber-Herzen (n₁ = {n1:+d}, n₂ = {n2:+d} → Lk = {topo['lk_num']:+.2f})",
        fontweight="bold",
    )
    colors = ["#059669", "#2563eb"]
    for idx, crv in enumerate(topo["curves"]):
        closed = np.vstack([crv, crv[0]])
        ax.plot(closed[:, 0], closed[:, 1], closed[:, 2], lw=2.3, color=colors[idx % 2], label=f"Komponente {idx + 1}")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_zlabel("z [mm]")
    ax.legend()
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulation: Verkettete Zauber-Herzen (Möbiusband)")
    parser.add_argument("--twist1", type=int, default=-1, help="Halbdrehungen Ring A (Standard: -1 = halb links)")
    parser.add_argument("--twist2", type=int, default=+1, help="Halbdrehungen Ring B (Standard: +1 = halb rechts)")
    parser.add_argument("--length", type=float, default=L_STRIP_MM_DEF, help="Ringumfang L in mm (Standard: 280.0)")
    parser.add_argument("--width", type=float, default=W_STRIP_MM_DEF, help="Streifenbreite w in mm (Standard: 24.0)")
    parser.add_argument("--save-svg", action="store_true", help="Speichert SVG für den Physik-Anhang")
    args = parser.parse_args()

    svg_out = Path(__file__).resolve().parent.parent / "assets/svg/student/zauber_herzen_sim.svg"
    if args.save_svg:
        save_book_svg(svg_out, length_mm=args.length, width_mm=args.width)
        print_summary(args.twist1, args.twist2, args.length, args.width)
    else:
        run_interactive(args.twist1, args.twist2, args.length, args.width)


if __name__ == "__main__":
    main()
