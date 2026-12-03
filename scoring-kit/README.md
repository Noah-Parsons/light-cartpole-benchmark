# Scoring kit: Cart-pole with a light cart

This kit lets a group solve the
[light cart-pole benchmark](https://www.iftomm-multibody.org/benchmark/problem/Cart-pole_with_a_light_cart/)
with its own multibody formulation and compare the result with the reference in
one step. The comparison is already written. A new formulation only has to write
its trajectory to a text file.

## Contents

| File | Contents |
|---|---|
| `problem.json` | Parameters, initial conditions, coordinate and energy conventions, output times, error definition and acceptance threshold |
| `reference.csv` | Reference state at the 1001 benchmark output times (0 to 10 s, every 0.01 s) |
| `crossings.csv` | The 11 exact times at which the pole passes through the vertical |
| `crossing_times.txt` | Output times for the crossing windows: 101 points, 0.5 µs apart, around each crossing (1111 in all) |
| `reference_crossings.csv` | Reference state at those times |
| `score.py` | Scorer in Python (needs only NumPy) |
| `score.m` | The same scorer in MATLAB (R2016b or later) or GNU Octave (7 or later) |
| `example_scipy.py` | Worked example: two SciPy solutions written in the kit's format and scored |
| `make_kit.py` | Regenerates the reference files from the 30-digit quadrature solution |

## The problem in brief

A cart of mass M = 10⁻⁶ kg slides without friction along the x axis. A massless
pole of length l = 1 m is pinned to the cart and carries a point mass m = 1 kg at
its tip. Gravity is g = 9.81 m/s² in −y. The coordinates are the cart position x
and the pole angle θ, measured from the downward vertical and positive
anticlockwise, so the bob is at (x + l sin θ, −l cos θ). The pole starts
horizontal and at rest: x = 0, θ = π/2, ẋ = 0, θ̇ = 0. The run lasts 10 s.

Because the cart is so light, the mass matrix becomes nearly singular each time the
pole passes through the vertical. There, |θ̇| spikes to 4429.45 rad/s in about a
microsecond, against a swing period of 1.8 s. `problem.json` gives the full
conventions.

## What to submit

**Main file (required).** One row for each of the 1001 output times
t = 0, 0.01, …, 10 s, with the columns

    t  x  theta  xdot  thetadot

separated by commas, spaces or tabs. A header line is allowed. The velocities are
optional: with only `t x theta`, the benchmark error is still scored, but velocity
and energy errors are not reported. Output times must match the prescribed ones to
within 10⁻⁹ s. θ must not be wrapped.

**Crossings file (optional).** The same columns, one row for each time in
`crossing_times.txt`, in the same order. These times sit within ±50 µs of each
crossing, where the 0.01 s samples cannot show how a method handles the spikes.

## Scoring

```bash
python score.py my_solution.csv --crossings my_solution_crossings.csv
python score.py my_solution.csv --json report.json      # also write the scores to a file
```

```matlab
r = score('my_solution.csv', 'my_solution_crossings.csv');
```

The main score is the benchmark error

    e = sqrt( (1/1001) Σ [ ((x − x_ref)/l)² + (θ − θ_ref)² ] )

over the 1001 output times. A solution is accepted if e ≤ 10⁻⁶. The scorer also
reports:
- the RMS and largest error in each coordinate and velocity;
- the energy drift, max |E − E₀|, with E as defined in `problem.json`.

For each crossing, the crossings file gives:
- **`dt_cross`**: the submitted crossing time minus the exact one, from a linear
  interpolation of θ. It shows "n/a" (NaN in MATLAB) if θ does not change sign
  inside the window, which means the crossing is out of place by more than 50 µs;
- **`max|dx|`, `max|dth|`, `max|dxd|`, `max|dthd|`**: the largest error in each
  coordinate and velocity over the window;
- **`peak err`**: the relative error in the largest |θ̇| on the window grid;
- **`max|dE|`**: the largest energy error over the window.

## Worked example

`python example_scipy.py` solves the problem twice with SciPy's DOP853, writes the
results to `examples/` in the format above, and scores them:

| Run | Solver reports | e | Verdict | Crossing time error |
|---|---|---|---|---|
| Default tolerances (rtol 10⁻³, atol 10⁻⁶) | success | 8.5×10⁻² | fail | 5.5×10⁻⁷ s at the first crossing; beyond the ±50 µs window from the second |
| rtol 10⁻¹², atol 10⁻¹⁴ | success | 1.2×10⁻¹⁰ | pass | 1.6×10⁻¹⁴ to 4.2×10⁻¹¹ s |

## How the reference was obtained

Horizontal momentum and energy are conserved. Starting from rest, they reduce the
motion to a single quadrature for t(θ). `make_kit.py` evaluates that quadrature in
30-digit arithmetic with mpmath and inverts it by Newton's method, with no time
integration. That gives every value in `crossings.csv` and
`reference_crossings.csv`. The crossings fall at t_k = (2k + 1) Q, k = 0…10, where
the quarter period is Q = 0.451524535681658864 s.

`reference.csv` is the library's published `results.txt` (DOP853 at rtol 10⁻¹³),
which agrees with the quadrature solution to e = 9.1×10⁻¹².

Near each crossing the kinetic-energy terms reach about 10⁷ J and cancel, so
energy can be evaluated there only to about 10⁻⁹ J in double precision. Energy
errors smaller than that in `max|dE|` are rounding, not drift.

## Contact

Noah Parsons · parsons.m.noah@gmail.com
