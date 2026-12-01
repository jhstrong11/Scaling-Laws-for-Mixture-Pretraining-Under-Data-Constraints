"""
Calibrate illustrative parameters for the repetition-aware mixture law.

Why this file exists
--------------------
Sedova et al. (2026) do not publish their fitted parameters or code. To build
a usable demo we choose the nine L_size parameters so that the law reproduces
the *qualitative and approximate quantitative* behaviour the paper reports for
the German/English setup. Every anchor below is read from the paper (text or
figures) and is approximate. The result is an illustration of the law's shape,
not a reproduction of the authors' fit.

Run:  python src/calibrate.py      (writes src/calibrated_params.json)
"""

import json
import os

import numpy as np
from scipy.optimize import least_squares

from scaling_law import SizeParams, optimal_mixture

# Anchors: (model size N, target pool D_target, training budget D_total,
#           reported optimal repetition r*, approx. best loss or None, source)
ANCHORS = [
    # Section 4: "target weight needed ... from 9.5% (101M) to 1.9% (539M) for the 50M dataset"
    (101e6, 50e6, 100 * 101e6, 19.0, 2.62, "Sec. 4 text + Fig. 6"),
    (539e6, 50e6, 100 * 539e6, 20.0, 2.40, "Fig. 2 (r = 20) + Sec. 4 text"),
    # Figure 2 (539M model): r* labels along the curve
    (539e6, 100e6, 100 * 539e6, 19.0, 2.30, "Fig. 2"),
    (539e6, 500e6, 100 * 539e6, 19.0, 2.10, "Fig. 2"),
    (539e6, 1e9, 100 * 539e6, 15.0, 2.04, "Fig. 2"),
    # Figure 6: best loss falls with both model size and pool size
    (101e6, 1e9, 100 * 101e6, None, 2.25, "Fig. 6"),
    (192e6, 100e6, 100 * 192e6, None, 2.45, "Fig. 6"),
    # Figure 4 / 9: optimal r grows with the training budget (143M, 50M pool)
    (143e6, 50e6, 3e9, 9.0, None, "Fig. 4 (shape)"),
    (143e6, 50e6, 7e9, 13.0, None, "Fig. 4 (shape)"),
    (143e6, 50e6, 14.3e9, 17.0, None, "Fig. 4 (shape)"),
]

PRIOR_TAU = float(os.environ.get("PRIOR_TAU", 1.0))

NAMES = ["E", "C", "beta", "B", "delta", "alpha", "r1", "tau", "gamma"]
LOG = {n: n != "gamma" for n in NAMES}


def unpack(theta):
    return SizeParams(**{n: (float(np.exp(t)) if LOG[n] else float(t))
                         for n, t in zip(NAMES, theta)})


def residuals(theta):
    p = unpack(theta)
    res = []
    for N, Dx, Dt, r_star, loss, _ in ANCHORS:
        out = optimal_mixture(Dt, Dx, p, N=N, n_grid=1500)
        if r_star is not None:
            res.append(2.0 * (np.log(out["r_star"]) - np.log(r_star)))
        if loss is not None:
            res.append(10.0 * (out["loss"] - loss))
    # Same-budget comparisons across model size (Figs. 4-5, 100M German pool):
    # "the best-loss envelope consistently favors larger models at every
    # training budget" and "optimal repetition decreases with model size".
    for Dt in (2e9, 5e9, 10e9):
        small = optimal_mixture(Dt, 100e6, p, N=101e6, n_grid=800)
        large = optimal_mixture(Dt, 100e6, p, N=539e6, n_grid=800)
        res.append(10.0 * (large["loss"] - small["loss"] + 0.15))      # larger wins by ~0.15
        res.append(1.0 * (np.log(large["r_star"]) - np.log(small["r_star"]) + np.log(1.25)))
    # Mild priors keeping parameters in plausible, interpretable ranges
    res.append(2.0 * (p.alpha - 0.3))          # Chinchilla-like data exponent
    res.append(1.0 * (p.beta - 0.35))          # Chinchilla-like model exponent
    res.append(PRIOR_TAU * (np.log(p.tau) - np.log(20.0)))  # for German loss, a German token is worth many English ones
    res.append(1.0 * (p.E - 1.5))              # irreducible loss well below observed ~2.0
    return np.array(res)


def main():
    rng = np.random.default_rng(0)
    best = None
    x0 = np.array([np.log(1.5), np.log(300.0), np.log(0.35), np.log(60.0),
                   np.log(0.05), np.log(0.3), np.log(8.0), np.log(3.0), -0.1])
    for k in range(25):
        start = x0 + (rng.normal(0, 0.5, size=x0.size) if k else 0)
        sol = least_squares(residuals, start, diff_step=1e-3, max_nfev=400)
        if best is None or sol.cost < best.cost:
            best = sol
    p = unpack(best.x)

    print("Calibrated parameters:")
    for k, v in p.to_dict().items():
        print(f"  {k:>6} = {v:.4g}")
    print("\nAnchor check (target -> model):")
    for N, Dx, Dt, r_star, loss, src in ANCHORS:
        out = optimal_mixture(Dt, Dx, p, N=N)
        rs = f"r* {r_star:>5} -> {out['r_star']:5.1f}" if r_star else " " * 19
        ls = f"loss {loss} -> {out['loss']:.3f}" if loss else ""
        print(f"  N={N/1e6:4.0f}M Dtar={Dx/1e6:5.0f}M Dtot={Dt/1e9:5.1f}B  {rs}  {ls}   [{src}]")

    path = os.path.join(os.path.dirname(__file__), "calibrated_params.json")
    with open(path, "w") as f:
        json.dump({k: round(v, 6) for k, v in p.to_dict().items()}, f, indent=2)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
