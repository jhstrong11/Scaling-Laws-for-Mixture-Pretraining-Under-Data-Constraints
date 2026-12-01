"""
Regenerate the README figures from the scaling law.

Run:  python src/make_figures.py      (writes PNGs to figures/)

All curves use the calibrated, illustrative parameters in calibrated_params.json
(the paper does not publish its fitted values), so they show the *shape* of the
law rather than the authors' exact predictions.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import scaling_law as sl  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT, exist_ok=True)

# Validated categorical order (blue, orange, aqua, yellow) + chart chrome
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
POINTER = "#ff4f00"

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "normal", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})

P = sl.DEFAULT_PARAMS


def pct(x, _=None):
    return f"{x*100:g}%"


def fig_loss_vs_h():
    N, Dt, Dx = 539e6, 53.9e9, 50e6
    f = P.at_size(N)
    hs = sl.h_grid(Dt, Dx, 600)
    law = sl.loss_fixed(hs, Dt, Dx, f)
    agn = sl.baseline_repetition_agnostic(hs, Dt, Dx, f)
    opt = sl.optimal_mixture(Dt, Dx, f)
    lo, hi = sl.near_optimal_band(Dt, Dx, f)
    h4 = sl.muennighoff_rule_h(Dt, Dx)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvspan(lo, hi, color=BLUE, alpha=0.1, lw=0, label="near-optimal band (10% compute)")
    ax.plot(hs, agn, color=INK2, ls="--", lw=1.6, label="repetition-agnostic baseline")
    ax.plot(hs, law, color=BLUE, label="repetition-aware law (this paper)")
    ax.axvline(h4, color=INK2, lw=1, ls=":")
    ax.text(h4 * 1.08, law.max() - 0.02, "4-epoch rule", color=INK2, fontsize=10, va="top")
    ax.scatter([opt["h_star"]], [opt["loss"]], color=BLUE, s=50, zorder=5,
               edgecolor="white", linewidth=1.5)
    ax.annotate(f"h* = {opt['h_star']:.1%}  (r* = {opt['r_star']:.0f})",
                (opt["h_star"], opt["loss"]), xytext=(0, 14), textcoords="offset points",
                ha="center", color=INK, fontsize=10)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(pct))
    ax.set_ylim(min(agn.min(), law.min()) - 0.03, law.min() + 0.45)
    ax.set_xlabel("Target fraction h of each batch (log scale)")
    ax.set_ylabel("Predicted German loss")
    ax.set_title("539M model, 50M German tokens, 54B-token budget")
    ax.legend(loc="lower left", fontsize=9.5)
    fig.savefig(os.path.join(OUT, "loss_vs_h.png"))
    plt.close(fig)


def fig_effective_data():
    N, Dt, Dx = 539e6, 53.9e9, 50e6
    f = P.at_size(N)
    hs = sl.h_grid(Dt, Dx, 600)
    gen = (1 - hs) * Dt / 1e9
    tgt = f.tau * sl.target_effective_data(hs, Dt, Dx, f.r1) / 1e9
    opt = sl.optimal_mixture(Dt, Dx, f)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(hs, gen + tgt, color=INK, label="D_eff (total)")
    ax.plot(hs, gen, color=BLUE, label="generic: (1 − h)·D_total")
    ax.plot(hs, tgt, color=AQUA, label="target: τ·D_T  (saturates)")
    ax.axvline(opt["h_star"], color=INK2, lw=1, ls=":")
    ax.text(opt["h_star"] * 1.08, 2, "h*", color=INK2)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(pct))
    ax.set_ylim(0, None)
    ax.set_xlabel("Target fraction h (log scale)")
    ax.set_ylabel("Effective tokens (billions)")
    ax.set_title("Why an optimum exists: target value saturates, generic tokens keep counting")
    ax.legend(loc="upper left", fontsize=9.5)
    fig.savefig(os.path.join(OUT, "effective_data.png"))
    plt.close(fig)


def fig_rstar_vs_budget():
    N = 143e6
    f = P.at_size(N)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for Dx, c in zip((50e6, 100e6, 500e6, 1e9), (BLUE, ORANGE, AQUA, YELLOW)):
        Ds = np.geomspace(max(1e9, 2 * Dx), 60e9, 40)
        rs = [sl.optimal_mixture(D, Dx, f, n_grid=2000)["r_star"] for D in Ds]
        label = f"{Dx/1e6:.0f}M target tokens" if Dx < 1e9 else "1B target tokens"
        ax.plot(Ds / 1e9, rs, color=c, label=label)
    ax.axhline(4, color=INK2, lw=1, ls="--")
    ax.text(58, 4.5, "single-source rule: r ≤ 4", color=INK2, fontsize=10, ha="right")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.set_ylim(0, None)
    ax.set_xlabel("Training budget D_total (billions of tokens, log scale)")
    ax.set_ylabel("Optimal repetitions r*")
    ax.set_title("143M model: optimal repetition grows with the budget, far above 4")
    ax.set_ylim(0, 26)
    ax.legend(loc="upper left", fontsize=9.5, ncol=2)
    fig.savefig(os.path.join(OUT, "rstar_vs_budget.png"))
    plt.close(fig)


def fig_best_loss_vs_pool():
    pools = np.geomspace(20e6, 2e9, 30)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for N, c in zip((101e6, 340e6, 805e6), (BLUE, ORANGE, AQUA)):
        ls = [sl.optimal_mixture(100 * N, Dx, P, N=N, n_grid=2000)["loss"] for Dx in pools]
        ax.plot(pools / 1e6, ls, color=c, label=f"{N/1e6:.0f}M model (100×N tokens)")
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000], ["20", "50", "100", "200", "500", "1,000", "2,000"])
    ax.set_xlabel("Unique target tokens (millions, log scale)")
    ax.set_ylabel("Best achievable target loss")
    ax.set_title("More unique data and bigger models both help, predictably")
    ax.legend(loc="upper right", fontsize=9.5)
    fig.savefig(os.path.join(OUT, "best_loss_vs_pool.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_loss_vs_h()
    fig_effective_data()
    fig_rstar_vs_budget()
    fig_best_loss_vs_pool()
    print("Wrote figures to", os.path.abspath(OUT))
