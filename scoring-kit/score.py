#!/usr/bin/env python3
"""Score a solution of the light cart-pole benchmark against the reference.

Usage
-----
    python score.py SOLUTION [--crossings SOLUTION_CROSSINGS] [--json REPORT.json]

SOLUTION holds the state at the 1001 benchmark output times (0 to 10 s, step 0.01 s),
one row per time, columns

    t  x  theta  [xdot  thetadot]

separated by commas, spaces or tabs; lines that do not start with a number (headers,
comments) are skipped. The velocities are optional; without them, velocity and energy
errors are not reported.

SOLUTION_CROSSINGS (optional) holds the same columns at the times listed in
crossing_times.txt: 101 points spaced 0.5 microseconds apart around each of the 11
passages of the pole through the vertical. It measures how a method resolves the
spikes in angular velocity that the 0.01 s samples step over.

Only NumPy is required.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TIME_TOL = 1e-9  # submitted output times must match the prescribed ones to this tolerance (s)


def read_table(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip().replace(",", " ").replace(";", " ")
            if not s:
                continue
            first = s.split()[0]
            try:
                float(first)
            except ValueError:
                continue                      # header or comment
            rows.append([float(v) for v in s.split()])
    if not rows:
        sys.exit(f"{path}: no numeric rows found")
    width = {len(r) for r in rows}
    if len(width) != 1:
        sys.exit(f"{path}: rows have different numbers of columns {sorted(width)}")
    A = np.array(rows)
    if A.shape[1] not in (3, 5):
        sys.exit(f"{path}: expected 3 columns (t, x, theta) or 5 (t, x, theta, xdot, thetadot), "
                 f"found {A.shape[1]}")
    return A


def read_csv(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def energy(P, x, th, xd, thd):
    M, m, l, g = P["M_cart_kg"], P["m_bob_kg"], P["l_pole_m"], P["g_m_per_s2"]
    return (0.5 * (M + m) * xd**2 + m * l * xd * thd * np.cos(th)
            + 0.5 * m * l**2 * thd**2 - m * g * l * np.cos(th))


def check_times(t_sub, t_ref, label):
    if len(t_sub) != len(t_ref):
        sys.exit(f"{label}: expected {len(t_ref)} rows, found {len(t_sub)}")
    worst = float(np.max(np.abs(t_sub - t_ref)))
    if worst > TIME_TOL:
        i = int(np.argmax(np.abs(t_sub - t_ref)))
        sys.exit(f"{label}: output time in row {i + 1} is {float(t_sub[i])!r}, expected {float(t_ref[i])!r} "
                 f"(tolerance {TIME_TOL:g} s)")


def score_main(S, problem, ref):
    P = problem["parameters"]
    l = P["l_pole_m"]
    check_times(S[:, 0], ref["t"], "solution")
    dx = S[:, 1] - ref["x"]
    dth = S[:, 2] - ref["theta"]
    e = float(np.sqrt(np.mean((dx / l) ** 2 + dth**2)))
    thr = problem["error_definition"]["acceptance_threshold"]
    out = {"e": e, "threshold": thr, "pass": bool(e <= thr),
           "x": {"rms": float(np.sqrt(np.mean(dx**2))), "max": float(np.max(np.abs(dx)))},
           "theta": {"rms": float(np.sqrt(np.mean(dth**2))), "max": float(np.max(np.abs(dth)))}}
    if S.shape[1] == 5:
        dxd = S[:, 3] - ref["xdot"]
        dthd = S[:, 4] - ref["thetadot"]
        out["xdot"] = {"rms": float(np.sqrt(np.mean(dxd**2))), "max": float(np.max(np.abs(dxd)))}
        out["thetadot"] = {"rms": float(np.sqrt(np.mean(dthd**2))), "max": float(np.max(np.abs(dthd)))}
        E = energy(P, S[:, 1], S[:, 2], S[:, 3], S[:, 4])
        out["energy"] = {"max_abs_E_minus_E0": float(np.max(np.abs(E - problem["energy"]["E0_J"])))}
    return out


def crossing_time(t, th, t_lo, t_hi):
    """First sign change of theta inside [t_lo, t_hi], located by linear interpolation."""
    m = (t >= t_lo) & (t <= t_hi)
    tt, yy = t[m], th[m]
    s = np.sign(yy)
    idx = np.nonzero(s[:-1] * s[1:] < 0)[0]
    zero = np.nonzero(yy == 0)[0]
    if len(zero):
        return float(tt[zero[0]])
    if not len(idx):
        return None
    i = idx[0]
    return float(tt[i] - yy[i] * (tt[i + 1] - tt[i]) / (yy[i + 1] - yy[i]))


def score_crossings(C, problem, cref, crossings):
    P = problem["parameters"]
    check_times(C[:, 0], cref["t"], "crossings file")
    peak = problem["crossings"]["peak_abs_thetadot_rad_per_s"]
    E0 = problem["energy"]["E0_J"]
    out = []
    for k, tk in zip(crossings["k"].astype(int), crossings["t_cross"]):
        m = cref["k"].astype(int) == k
        Sk, Rk = C[m], cref[m]
        row = {"k": int(k), "t_cross_ref": float(tk),
               "x_max": float(np.max(np.abs(Sk[:, 1] - Rk["x"]))),
               "theta_max": float(np.max(np.abs(Sk[:, 2] - Rk["theta"])))}
        tc = crossing_time(Sk[:, 0], Sk[:, 2], Sk[0, 0], Sk[-1, 0])
        row["t_cross_error"] = None if tc is None else tc - float(tk)
        if C.shape[1] == 5:
            row["xdot_max"] = float(np.max(np.abs(Sk[:, 3] - Rk["xdot"])))
            row["thetadot_max"] = float(np.max(np.abs(Sk[:, 4] - Rk["thetadot"])))
            row["peak_thetadot_rel_error"] = float((np.max(np.abs(Sk[:, 4])) - peak) / peak)
            E = energy(P, Sk[:, 1], Sk[:, 2], Sk[:, 3], Sk[:, 4])
            row["energy_max"] = float(np.max(np.abs(E - E0)))
        out.append(row)
    return out


def fmt(v):
    return "      n/a" if v is None else f"{v:9.2e}"


def report(main, cross):
    print("Light cart-pole benchmark: score")
    print("=" * 64)
    verdict = "PASS" if main["pass"] else "FAIL"
    print(f"Benchmark error e = {main['e']:.3e}   threshold {main['threshold']:g}   {verdict}")
    print()
    print(f"{'quantity':18s}{'RMS error':>14s}{'max |error|':>14s}")
    for key, unit in (("x", "m"), ("theta", "rad"), ("xdot", "m/s"), ("thetadot", "rad/s")):
        if key in main:
            print(f"{key + ' (' + unit + ')':18s}{main[key]['rms']:14.3e}{main[key]['max']:14.3e}")
    if "energy" in main:
        print(f"\nEnergy drift: max |E - E0| = {main['energy']['max_abs_E_minus_E0']:.3e} J "
              f"over the 1001 output times")
    if cross:
        print("\nPassages through the vertical (windows of +-50 us, 0.5 us spacing)")
        has_v = "thetadot_max" in cross[0]
        head = f"{'k':>3s}{'t_cross (s)':>16s}{'dt_cross':>11s}{'max|dx|':>11s}{'max|dth|':>11s}"
        if has_v:
            head += f"{'max|dxd|':>11s}{'max|dthd|':>11s}{'peak err':>11s}{'max|dE|':>11s}"
        print(head)
        for r in cross:
            line = (f"{r['k']:3d}{r['t_cross_ref']:16.10f}{fmt(r['t_cross_error']):>11s}"
                    f"{fmt(r['x_max']):>11s}{fmt(r['theta_max']):>11s}")
            if has_v:
                line += (f"{fmt(r['xdot_max']):>11s}{fmt(r['thetadot_max']):>11s}"
                         f"{fmt(r['peak_thetadot_rel_error']):>11s}{fmt(r['energy_max']):>11s}")
            print(line)
        print("dt_cross: submitted crossing time minus exact, from a linear interpolation of theta;")
        print("          n/a means theta did not change sign inside the window, i.e. the crossing")
        print("          is out of place by more than 50 us;")
        print("peak err: relative error in the largest |thetadot| on the window grid.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("solution")
    ap.add_argument("--crossings")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    problem = json.loads((HERE / "problem.json").read_text(encoding="utf-8"))
    ref = read_csv(HERE / "reference.csv")
    main_scores = score_main(read_table(a.solution), problem, ref)
    cross_scores = None
    if a.crossings:
        cross_scores = score_crossings(read_table(a.crossings), problem,
                                       read_csv(HERE / "reference_crossings.csv"),
                                       read_csv(HERE / "crossings.csv"))
    report(main_scores, cross_scores)
    if a.json:
        Path(a.json).write_text(json.dumps({"main": main_scores, "crossings": cross_scores},
                                           indent=2) + "\n", encoding="utf-8")
        print(f"\nReport written to {a.json}")
    return 0 if main_scores["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
