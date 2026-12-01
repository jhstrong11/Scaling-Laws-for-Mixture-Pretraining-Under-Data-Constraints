"""Sanity checks for src/scaling_law.py.  Run:  python -m pytest tests -q"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import scaling_law as sl  # noqa: E402

P = sl.DEFAULT_PARAMS


def test_repetitions_worked_example():
    # 539M model, 100 x N tokens, 50M German tokens at h = 1.9% (paper Sec. 4)
    assert abs(sl.repetitions(0.019, 53.9e9, 50e6) - 20.48) < 0.01


def test_rho_limits():
    r1 = 8.0
    assert sl.rho(1.0, r1) == 0.0                       # first pass is just the data
    assert abs(sl.rho(1.5, r1) - 0.5) < 0.02            # small r: each pass counts fully
    assert abs(sl.rho(1e4, r1) - r1) < 1e-6             # large r: saturates at r1


def test_size_law_reduces_to_fixed_law():
    N = 143e6
    h = np.array([0.01, 0.05, 0.2])
    a = sl.loss_size(h, 14.3e9, 50e6, N, P)
    b = sl.loss_fixed(h, 14.3e9, 50e6, P.at_size(N))
    assert np.allclose(a, b)


def test_mixture_beats_four_epoch_rule():
    # The headline finding: optimal repetition in a mixture is far above ~4.
    out = sl.optimal_mixture(53.9e9, 50e6, P, N=539e6)
    assert 12 < out["r_star"] < 30


def test_bigger_models_reach_lower_loss():
    losses = [sl.optimal_mixture(100 * N, 100e6, P, N=N)["loss"]
              for N in (101e6, 192e6, 539e6)]
    assert losses[0] > losses[1] > losses[2]


def test_bigger_models_win_at_equal_budget():
    # Fig. 5: the best-loss envelope favours larger models at every budget
    for D in (2e9, 5e9, 10e9):
        small = sl.optimal_mixture(D, 100e6, P, N=101e6)["loss"]
        large = sl.optimal_mixture(D, 100e6, P, N=539e6)["loss"]
        assert large < small


def test_matches_paper_headline_example():
    # Sec. 4: 539M model, 50M German tokens -> optimal target weight ~1.9%
    out = sl.optimal_mixture(53.9e9, 50e6, P, N=539e6)
    assert 0.015 < out["h_star"] < 0.025


def test_more_unique_data_lowers_best_loss():
    losses = [sl.optimal_mixture(53.9e9, D, P, N=539e6)["loss"]
              for D in (50e6, 100e6, 500e6, 1e9)]
    assert all(x > y for x, y in zip(losses, losses[1:]))


def test_repetition_agnostic_overshoots():
    # Treating repeats as fresh data recommends far more target data
    p = P.at_size(539e6)
    hs = sl.h_grid(53.9e9, 50e6)
    h_agn = hs[int(np.argmin(sl.baseline_repetition_agnostic(hs, 53.9e9, 50e6, p)))]
    h_star = sl.optimal_mixture(53.9e9, 50e6, p)["h_star"]
    assert h_agn > 5 * h_star


def test_law_cannot_express_loss_increase_at_fixed_h():
    # A property worth discussing in the critique: at fixed h, D_eff is
    # non-decreasing in D_total, so L_fix never rises over training. The
    # overfitting "upturn" in Figs. 1b/3 is only captured *across* h values.
    p = P.at_size(143e6)
    D = np.linspace(1e9, 30e9, 200)
    l = sl.loss_fixed(0.5, D, 50e6, p)
    assert np.all(np.diff(l) <= 1e-12)


def test_fit_recovers_known_parameters():
    true = P.at_size(143e6)
    rng = np.random.default_rng(1)
    rows = []
    for Dx in (50e6, 100e6, 500e6):
        for h in np.geomspace(0.01, 0.6, 10):
            for Dt in np.linspace(2e9, 14e9, 6):
                if h * Dt / Dx >= 1:
                    rows.append((h, Dt, Dx))
    h, Dt, Dx = map(np.array, zip(*rows))
    y = sl.loss_fixed(h, Dt, Dx, true) + rng.normal(0, 0.003, size=h.size)
    fit, _ = sl.fit_scaling_law(h, Dt, Dx, y, n_restarts=15)
    pred = sl.loss_fixed(h, Dt, Dx, fit)
    assert sl.weighted_r2(y, pred, sl.fit_weights(h, Dt, Dx)) > 0.95
    # and the fitted law recommends nearly the same mixture
    a = sl.optimal_mixture(14.3e9, 50e6, true)["h_star"]
    b = sl.optimal_mixture(14.3e9, 50e6, fit)["h_star"]
    assert abs(np.log10(a) - np.log10(b)) < 0.1
