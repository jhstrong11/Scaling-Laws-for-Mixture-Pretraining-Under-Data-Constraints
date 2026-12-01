/*
 * Repetition-aware mixture scaling law (Sedova et al., 2026, arXiv:2605.12715)
 * JavaScript port of src/scaling_law.py -- same equations, same parameters.
 * Works in the browser (window.Law) and in Node (require('./law.js')).
 *
 * NOTE: the paper does not publish fitted parameters. PARAMS below were
 * calibrated by src/calibrate.py to reproduce the paper's reported behaviour.
 */
(function (root) {
  'use strict';

  // Calibrated L_size parameters (src/calibrated_params.json)
  const PARAMS = {
    E: 1.300853, C: 615.518591, beta: 0.417493, B: 285.366372, delta: 0.009296,
    alpha: 0.238307, r1: 5.422629, tau: 67.844949, gamma: 0.108984
  };

  // L_size -> L_fix at model size N:  A = B N^delta,  E_fix = E + C / N^beta
  function atSize(p, N) {
    return { E: p.E + p.C / Math.pow(N, p.beta), A: p.B * Math.pow(N, p.delta),
             alpha: p.alpha, r1: p.r1, tau: p.tau, gamma: p.gamma };
  }

  // Eq. 3.1  r = h * D_total / D_target
  const repetitions = (h, Dt, Dx) => h * Dt / Dx;

  // Eq. 5.1  rho(r) = r1 (1 - exp(-(r-1)/r1)), for r >= 1
  const rho = (r, r1) => r >= 1 ? r1 * (1 - Math.exp(-(r - 1) / r1)) : r - 1;

  // Eq. 5.1  D_T = D_target (1 + rho(r))  -- target tokens' effective value
  const targetEff = (h, Dt, Dx, r1) => Dx * (1 + rho(repetitions(h, Dt, Dx), r1));

  // Eq. 5.2  D_eff = (1 - h) D_total + tau D_T
  function effective(h, Dt, Dx, f) {
    const generic = (1 - h) * Dt;
    const target = f.tau * targetEff(h, Dt, Dx, f.r1);
    return { generic, target, total: generic + target };
  }

  // Eq. 5.3  L_fix = E + A / D_eff^alpha + gamma h
  const loss = (h, Dt, Dx, f) =>
    f.E + f.A / Math.pow(effective(h, Dt, Dx, f).total, f.alpha) + f.gamma * h;

  // Baseline (Shukor et al. 2025 style): repeats treated as fresh tokens
  const lossRepAgnostic = (h, Dt, Dx, f) =>
    f.E + f.A / Math.pow((1 - h) * Dt + f.tau * h * Dt, f.alpha) + f.gamma * h;

  // Single-source rule of thumb (Muennighoff et al. 2023): r <= 4
  const fourEpochH = (Dt, Dx) => Math.min(1, 4 * Dx / Dt);

  // Log-spaced h grid over the law's valid regime r >= 1
  function hGrid(Dt, Dx, n) {
    n = n || 600;
    const lo = Math.max(Math.min(1, Dx / Dt), 1e-5), out = [];
    for (let i = 0; i < n; i++) out.push(lo * Math.pow(1 / lo, i / (n - 1)));
    return out;
  }

  // Eq. 6.1  h* = argmin_h L  (grid search)
  function optimal(Dt, Dx, f, lossFn, n) {
    lossFn = lossFn || loss;
    const hs = hGrid(Dt, Dx, n || 2000);
    let best = 0, bl = Infinity;
    for (let i = 0; i < hs.length; i++) {
      const l = lossFn(hs[i], Dt, Dx, f);
      if (l < bl) { bl = l; best = i; }
    }
    return { h: hs[best], r: repetitions(hs[best], Dt, Dx), loss: bl };
  }

  // Near-optimal band: h whose loss is no worse than the best loss with 10% less compute
  function band(Dt, Dx, f, slack) {
    slack = slack == null ? 0.1 : slack;
    const target = optimal((1 - slack) * Dt, Dx, f).loss;
    const hs = hGrid(Dt, Dx, 2000).filter(h => loss(h, Dt, Dx, f) <= target);
    if (!hs.length) { const o = optimal(Dt, Dx, f); return [o.h, o.h]; }
    return [hs[0], hs[hs.length - 1]];
  }

  // Compute-equivalent cost of a sub-optimal h: smallest budget D' at which the
  // optimal mixture already reaches the loss that h reaches at Dt.
  function wastedFraction(h, Dt, Dx, f) {
    const got = loss(h, Dt, Dx, f);
    let lo = Dx, hi = Dt;
    if (optimal(lo, Dx, f, null, 400).loss <= got) return 1 - lo / Dt;
    for (let k = 0; k < 40; k++) {
      const mid = Math.sqrt(lo * hi);
      if (optimal(mid, Dx, f, null, 400).loss <= got) hi = mid; else lo = mid;
    }
    return Math.max(0, 1 - hi / Dt);
  }

  const Law = { PARAMS, atSize, repetitions, rho, targetEff, effective, loss,
                lossRepAgnostic, fourEpochH, hGrid, optimal, band, wastedFraction };
  if (typeof module !== 'undefined' && module.exports) module.exports = Law;
  else root.Law = Law;
})(typeof window !== 'undefined' ? window : this);
