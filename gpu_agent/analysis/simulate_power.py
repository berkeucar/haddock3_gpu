#!/usr/bin/env python3
"""Operating characteristics of the evaluate.py stats rules (Monte Carlo).

Simulates n validation pairs with run-to-run noise sigma per CPU run, so
D_cpu = reseed - orig ~ N(0, 2 sigma^2). The GPU arm has a bias (in units of
sigma) and a noise scale (multiple of sigma). Reports P(stage PASS) with
3 primary level metrics, using the same test functions as evaluate.py.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as ev  # noqa: E402


def stage_pass(rng, n, bias, scale, k, holm, n_metrics=3, sigma=1.0,
               lo=0.0, hi=np.inf):
    pb, pd_, ok = [], [], True
    rows = []
    for _ in range(n_metrics):
        orig = rng.normal(0, sigma, n)
        reseed = rng.normal(0, sigma, n)
        gpu = rng.normal(bias * sigma, scale * sigma, n)
        dg, dc = gpu - orig, reseed - orig
        delta = float(np.clip(k * dc.std(ddof=1), lo, hi))
        rows.append((ev.wilcoxon_p(dg), ev.tost_p(dg, delta),
                     ev.wilcoxon_p(np.abs(dg) - np.abs(dc), "greater"),
                     np.median(np.abs(dg)) / max(np.median(np.abs(dc)), 1e-9)))
    p_bias = np.array([r[0] for r in rows])
    p_disp = np.array([r[2] for r in rows])
    if holm:
        p_bias, p_disp = ev.holm(p_bias), ev.holm(p_disp)
    return all(pb >= ev.ALPHA and r[1] < ev.ALPHA and pdp >= ev.ALPHA
               and (ev.DISPERSION_RATIO is None or r[3] <= ev.DISPERSION_RATIO)
               for pb, pdp, r in zip(p_bias, p_disp, rows))


def main(n_sim=2000):
    rng = np.random.default_rng(1)
    scen = [("correct port (same as a CPU re-run)", 0.0, 1.0),
            ("bias 0.5 sigma", 0.5, 1.0), ("bias 1.0 sigma", 1.0, 1.0),
            ("bias 1.5 sigma", 1.5, 1.0), ("noise x1.5", 0.0, 1.5),
            ("noise x2", 0.0, 2.0)]
    print(f"P(stage PASS), 3 primary metrics, {n_sim} simulations each")
    print(f"{'scenario':38s} {'n':>3s} {'K':>4s}  Holm  no-Holm")
    for n in (16, 24):
        for k in (1.0, 1.5):
            for name, b, s in scen:
                r = [np.mean([stage_pass(rng, n, b, s, k, h) for _ in range(n_sim)])
                     for h in (True, False)]
                print(f"{name:38s} {n:3d} {k:4.1f}  {r[0]:.2f}  {r[1]:.2f}")
            print()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
