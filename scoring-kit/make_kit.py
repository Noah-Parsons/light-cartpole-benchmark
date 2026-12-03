"""Build the scoring kit for the light cart-pole benchmark.

Writes, next to this script:
  problem.json             parameters, initial conditions, output times, error definition
  reference.csv            reference state at the 1001 benchmark output times (0 to 10 s, step 0.01 s)
  crossings.csv            the 11 times at which the pole passes through the vertical
  crossing_times.txt       the output times for the crossing windows (one per line)
  reference_crossings.csv  reference state on a fine grid around each crossing

Every value in reference_crossings.csv and crossings.csv comes from the 30-digit
quadrature solution, which involves no time integration. reference.csv is the
published results.txt, which agrees with that quadrature solution to e = 9.1e-12.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import generate_reference as G  # noqa: E402  (problem data, dynamics and energy)

mp.mp.dps = 30
Mm, mm, lm, gm = mp.mpf(G.M), mp.mpf(G.m), mp.mpf(G.l), mp.mpf(G.g)
th0 = mp.pi / 2

# crossing windows: +-50 microseconds around each crossing, every 0.5 microseconds
HALF_WIDTH = 50e-6
STEP = 0.5e-6
N_HALF = int(round(HALF_WIDTH / STEP))


def speed_w(w):
    th = th0 - w * w
    dc = 2 * mp.sin(th0 - w * w / 2) * mp.sin(w * w / 2)
    return mp.sqrt(2 * gm * (Mm + mm) * dc / (lm * (Mm + mm * mp.sin(th) ** 2)))


def speed(th):
    return speed_w(mp.sqrt(max(th0 - th, 0)))


def t_of(th):
    wmax = mp.sqrt(th0 - th)
    brk = [mp.sqrt(th0 - b) for b in (mp.mpf("0.1"), mp.mpf("1e-2"), mp.mpf("1e-3"),
                                      mp.mpf("1e-4"), mp.mpf("1e-5"), mp.mpf("1e-6"))]
    pts = [mp.mpf(0)] + [w for w in brk if w < wmax] + [wmax]
    return mp.quad(lambda w: 2 * w / speed_w(w), pts)


Q = t_of(mp.mpf(0))   # quarter period: time to fall from the horizontal to the vertical


def theta_desc(tau, guess):
    if tau <= 0:
        return th0
    th = mp.mpf(guess)
    for _ in range(40):
        step = (t_of(th) - tau) * speed(th)
        new = th + step
        if new >= th0:
            new = (th + th0) / 2
        elif new <= 0:
            new = th / 2
        step, th = new - th, new
        if abs(step) < mp.mpf("1e-26"):
            break
    else:
        raise RuntimeError(f"Newton did not converge at tau={tau}")
    return th


def exact_state(t, guess_theta):
    """State (x, xd, th, thd) at time t (a float, taken exactly), from the quadrature."""
    tm = mp.mpf(t)
    k = int(mp.floor(tm / Q))
    r = tm - k * Q
    quarter = k % 4
    if quarter == 0:
        tau, sgn_th, sgn_v = r, 1, -1
    elif quarter == 1:
        tau, sgn_th, sgn_v = Q - r, -1, -1
    elif quarter == 2:
        tau, sgn_th, sgn_v = r, -1, 1
    else:
        tau, sgn_th, sgn_v = Q - r, 1, 1
    th = theta_desc(tau, max(abs(guess_theta), 1e-15)) * sgn_th
    thd = sgn_v * speed(abs(th)) if abs(th) < th0 else mp.mpf(0)
    x = mm * lm * (mp.sin(th0) - mp.sin(th)) / (Mm + mm)
    xd = -mm * lm * mp.cos(th) * thd / (Mm + mm)
    return float(x), float(xd), float(th), float(thd)


def main():
    E0 = -G.m * G.g * G.l * math.cos(G.TH0)
    peak = math.sqrt(2 * G.g * (G.M + G.m) * (1 - math.cos(G.TH0)) / (G.l * G.M))
    n_cross = int(math.floor((G.T_END / float(Q) - 1) / 2)) + 1
    t_cross = [Q * (2 * k + 1) for k in range(n_cross)]

    # ---- problem.json
    problem = {
        "name": "Cart-pole with a light cart",
        "library": "IFToMM Library of Computational Benchmark Problems",
        "problem_page": "https://www.iftomm-multibody.org/benchmark/problem/Cart-pole_with_a_light_cart/",
        "units": "SI",
        "parameters": {"M_cart_kg": G.M, "m_bob_kg": G.m, "l_pole_m": G.l, "g_m_per_s2": G.g},
        "description": ("A cart of mass M slides without friction along a horizontal track (x axis). "
                        "A massless pole of length l, pinned to the cart, carries a point mass m at its tip. "
                        "Gravity acts in the -y direction."),
        "coordinates": {
            "x": "horizontal position of the cart (m)",
            "theta": ("angle of the pole from the downward vertical (rad), positive anticlockwise; "
                      "the bob is at (x + l sin(theta), -l cos(theta)). theta is not wrapped"),
        },
        "initial_conditions": {"x": 0.0, "theta": G.TH0, "xdot": 0.0, "thetadot": 0.0,
                               "note": "theta(0) = pi/2: the pole starts horizontal and at rest"},
        "energy": {"formula": ("E = 0.5 (M + m) xdot^2 + m l xdot thetadot cos(theta) "
                               "+ 0.5 m l^2 thetadot^2 - m g l cos(theta)"),
                   "E0_J": E0},
        "simulation": {"t_start_s": 0.0, "t_end_s": G.T_END, "output_step_s": G.DT_OUT,
                       "n_output_times": len(G.T_OUT)},
        "error_definition": {
            "formula": "e = sqrt( (1/n) * sum_i [ ((x_i - x_ref_i)/l)^2 + (theta_i - theta_ref_i)^2 ] )",
            "samples": "the n = 1001 output times t_i = 0.01 (i - 1) s, i = 1..1001",
            "acceptance_threshold": G.THRESHOLD,
        },
        "crossings": {
            "count": n_cross,
            "times_s": [mp.nstr(t, 20) for t in t_cross],
            "quarter_period_s": mp.nstr(Q, 25),
            "peak_abs_thetadot_rad_per_s": peak,
            "note": ("The pole passes through the vertical (theta = 0) at t_k = (2k + 1) Q, k = 0..10. "
                     "Each passage is a spike in |thetadot| about a microsecond wide at half maximum."),
            "window": {"half_width_s": HALF_WIDTH, "step_s": STEP,
                       "points_per_crossing": 2 * N_HALF + 1},
        },
    }
    (HERE / "problem.json").write_text(json.dumps(problem, indent=2) + "\n", encoding="utf-8")

    # ---- reference.csv from the published results.txt
    R = np.loadtxt(HERE.parent / "results.txt", skiprows=1)
    with open(HERE / "reference.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "x", "theta", "xdot", "thetadot", "E_minus_E0"])
        for row in R:
            w.writerow([f"{v:.16e}" for v in row])

    # ---- crossings.csv
    with open(HERE / "crossings.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "t_cross", "thetadot_at_cross"])
        for k, t in enumerate(t_cross):
            sign = -1 if k % 2 == 0 else 1     # falls through the vertical with thetadot < 0 first
            w.writerow([k, mp.nstr(t, 20), f"{sign * peak:.16e}"])

    # ---- fine windows around each crossing, from the quadrature
    dense = solve_ivp(G.rhs, (0.0, G.T_END), G.Y0, method="DOP853", rtol=G.REF_RTOL,
                      atol=G.REF_ATOL, dense_output=True).sol
    rows, times = [], []
    for k, tc in enumerate(t_cross):
        tcf = float(tc)
        for j in range(-N_HALF, N_HALF + 1):
            t = tcf + j * STEP
            times.append(t)
            guess = dense(t)[2]
            x, xd, th, thd = exact_state(t, guess)
            rows.append([k, j * STEP, t, x, th, xd, thd])
        print(f"  crossing {k}: t = {tcf:.12f} s, done", flush=True)
    with open(HERE / "crossing_times.txt", "w", encoding="utf-8") as fh:
        for t in times:
            fh.write(f"{t:.17g}\n")
    with open(HERE / "reference_crossings.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "tau", "t", "x", "theta", "xdot", "thetadot"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.3e}", f"{r[2]:.17g}"] + [f"{v:.16e}" for v in r[3:]])

    # ---- consistency checks
    Yd = dense(np.array(times))
    ref = np.array([r[3:] for r in rows])
    print("DOP853 dense output vs quadrature in the windows: "
          f"max |dx| {np.max(np.abs(Yd[0] - ref[:, 0])):.2e}, "
          f"max |dtheta| {np.max(np.abs(Yd[2] - ref[:, 1])):.2e}, "
          f"max |dthetadot| {np.max(np.abs(Yd[3] - ref[:, 3])):.2e}")
    E = (0.5 * (G.M + G.m) * ref[:, 2] ** 2 + G.m * G.l * ref[:, 2] * ref[:, 3] * np.cos(ref[:, 1])
         + 0.5 * G.m * G.l ** 2 * ref[:, 3] ** 2 - G.m * G.g * G.l * np.cos(ref[:, 1]))
    print(f"energy of the window reference: max |E - E0| = {np.max(np.abs(E - E0)):.2e} J")
    print(f"quarter period Q = {mp.nstr(Q, 20)} s; {n_cross} crossings; peak |thetadot| {peak:.6f}")


if __name__ == "__main__":
    main()
