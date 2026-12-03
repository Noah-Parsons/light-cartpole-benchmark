#!/usr/bin/env python3
"""Worked example: two SciPy solutions of the light cart-pole, written in the kit's
format and scored.

One run uses DOP853 at SciPy's default tolerances (rtol 1e-3, atol 1e-6); it reports
success but fails the benchmark. The other uses rtol 1e-12, atol 1e-14 and passes.
The files written to examples/ show the expected input format for score.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import score

HERE = Path(__file__).resolve().parent
OUT = HERE / "examples"
problem = json.loads((HERE / "problem.json").read_text(encoding="utf-8"))
P = problem["parameters"]
M, m, l, g = P["M_cart_kg"], P["m_bob_kg"], P["l_pole_m"], P["g_m_per_s2"]
ic = problem["initial_conditions"]
y0 = [ic["x"], ic["theta"], ic["xdot"], ic["thetadot"]]
t_end = problem["simulation"]["t_end_s"]
t_main = score.read_csv(HERE / "reference.csv")["t"]
t_cross = np.loadtxt(HERE / "crossing_times.txt")


def rhs(_t, y):
    """Equations of motion in minimal coordinates; state (x, theta, xdot, thetadot)."""
    x, th, xd, thd = y
    s, c = math.sin(th), math.cos(th)
    d = M + m * s * s
    xdd = m * s * (l * thd * thd + g * c) / d
    thdd = -s * ((M + m) * g + m * l * thd * thd * c) / (l * d)
    return [xd, thd, xdd, thdd]


def write(path, t, Y):
    np.savetxt(path, np.column_stack([t, Y[0], Y[1], Y[2], Y[3]]), delimiter=",",
               header="t,x,theta,xdot,thetadot", comments="", fmt="%.17g")


def solve(label, **tol):
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="DOP853", dense_output=True, **tol)
    print(f"\n### DOP853, {label}: solver reports success = {sol.success}, "
          f"{sol.nfev} function evaluations")
    write(OUT / f"dop853_{label}.csv", t_main, sol.sol(t_main))
    write(OUT / f"dop853_{label}_crossings.csv", t_cross, sol.sol(t_cross))
    score.main([str(OUT / f"dop853_{label}.csv"),
                "--crossings", str(OUT / f"dop853_{label}_crossings.csv")])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    solve("default")                          # rtol 1e-3, atol 1e-6
    solve("tight", rtol=1e-12, atol=1e-14)
