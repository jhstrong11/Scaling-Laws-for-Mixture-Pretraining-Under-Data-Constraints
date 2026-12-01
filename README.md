# Scaling Laws for Mixture Pretraining Under Data Constraints

**A standalone guide to Sedova, Seto, Schluter & Ablin (2026).** Presented by **Jackson Strong** and **Michael Fudge**. [Paper (arXiv:2605.12715)](https://arxiv.org/abs/2605.12715) · [**Mixture Planner** (interactive)](https://jhstrong11.github.io/Scaling-Laws-for-Mixture-Pretraining-Under-Data-Constraints/) · DS 5690 Gen AI Models in Theory & Practice, Vanderbilt, Fall 2026

> **In one sentence:** when you pretrain on a small, valuable dataset mixed with abundant generic text, you can repeat the small dataset **15–20 times**, not the ~4 times earlier work suggested, and a repetition-aware scaling law tells you the best mixing ratio without running a sweep.

Read top to bottom: each section builds on the one before.

1. [The problem and what this paper adds](#1-the-problem-and-what-this-paper-adds)
2. [How it works](#2-how-it-works)
3. [Results: what the evidence shows](#3-results-what-the-evidence-shows)
4. [Critique: tradeoffs, limits, open questions](#4-critique-tradeoffs-limits-open-questions)
5. [Interactive component: the Mixture Planner](#5-interactive-component-the-mixture-planner)
6. [Question for discussion](#6-question-for-discussion)
7. [Run the code](#7-run-the-code)
8. [References](#8-references)

---

## 1. The problem and what this paper adds

### The limitation

Language models need trillions of tokens, but many of the things we want them to be good at come with far less data: low-resource languages (Swahili, Icelandic), specialised domains (math, medicine, law), or the top sliver of a quality filter. The standard move is to **mix** that scarce *target* data with abundant *generic* data (usually English web text) during pretraining.

Mixing forces a tradeoff controlled by one number, the **target fraction** `h` (the share of each batch drawn from the target set):

- **`h` too small:** the model barely sees the target domain.
- **`h` too large:** the small target set is repeated so many times that the model memorises it and target-domain loss starts to rise (overfitting).

For a fixed training budget, `h` directly sets how many times the target set is repeated. Nobody had a principled way to pick it.

### What earlier work did

| Line of work | What it established | Why it is not enough here |
|---|---|---|
| **Chinchilla** (Hoffmann et al., 2022); **Kaplan et al.** (2020) | Loss falls as a power law in model size and data; compute-optimal recipes | Assume unlimited, never-repeated data |
| **Data-constrained scaling** (Muennighoff et al., 2023) | Repeating a dataset up to ~4 epochs is almost as good as fresh data; value fades after that | Studies **single-source** training, where *every* token repeats. Widely used as a "≤ 4 epochs" rule of thumb |
| **Data-mixing laws** (Ye et al., 2025; Shukor et al., 2025; DoReMi, Xie et al., 2023) | Predict loss from mixture weights; optimise the mix | Assume **every source is unlimited**, so repetition never happens |

The mixture-under-constraint case sits between these: only *one* component repeats, while the generic data keeps supplying fresh tokens. That is structurally different from both.

### What this paper adds

1. **A large empirical study:** more than 2,000 training runs of GPT-2-style models (101M–805M non-embedding parameters) across multilingual mixtures (German, French, Swahili + English), multi-domain mixtures (math, Wikipedia, scientific papers + web text) and quality-filtered mixtures.
2. **Findings about repetition in mixtures:**
   - The value of repeated target tokens shrinks predictably.
   - Overfitting onset is governed by the repetition count `r` alone, however it was reached.
   - Optimal repetition grows with the training budget, reaching **15–20×**.
   - Larger models overfit sooner yet still reach lower loss.
3. **A repetition-aware mixture scaling law** that predicts target-domain loss from the target data size, the mixture ratio and model size, extrapolates from small to larger scales, and turns into a recipe for the best `h`.

**What changed, in plain terms:** the "≤ 4 epochs" ceiling was a property of single-source training. In a mixture, fresh generic data acts as a regulariser, so the scarce data can be reused much more, and the right amount is predictable.

---

## 2. How it works

![Method overview: two data sources mixed at sample level with probability h, fed to a decoder-only transformer, and the scaling law that predicts the best h](figures/method_diagram.svg)

### 2.1 Setup and the repetition count

- `D_target`: unique tokens in the scarce target set
- `D_total`: total training tokens (the compute budget)
- `h ∈ [0, 1]`: fraction of training drawn from the target set
- `N`: model size (non-embedding parameters)

Each training sequence is drawn independently: from the target set with probability `h`, otherwise from the generic set. The target set is therefore seen

$$r = \frac{h \cdot D_{\text{total}}}{D_{\text{target}}} \qquad \text{(Eq. 3.1)}$$

times. **Worked example from the paper:** a 539M model trained for ~100 × N ≈ 54B tokens, with 50M German tokens and h = 1.9%, gives r = 0.019 × 54×10⁹ / 50×10⁶ ≈ **20 repetitions**.

### 2.2 Effective data: repeated tokens are worth less

Following Muennighoff et al., the target set's effective contribution is

$$D_T = D_{\text{target}}\,\bigl(1 + \rho(r)\bigr), \qquad \rho(r) = r_1\left(1 - e^{-(r-1)/r_1}\right) \qquad \text{(Eq. 5.1)}$$

- First pass: ρ(1) = 0, so D_T = D_target.
- Few repeats (r − 1 ≪ r₁): ρ(r) ≈ r − 1, so every pass counts in full.
- Many repeats: ρ → r₁, so D_T levels off at (1 + r₁)·D_target. Extra passes add nothing.

Total effective data adds the generic tokens, which never repeat:

$$D_{\text{eff}} = (1-h)\,D_{\text{total}} + \tau\,D_T \qquad \text{(Eq. 5.2)}$$

τ is the value of one target token relative to one generic token (for German loss, a German token is worth much more than an English one).

**This one equation explains the headline result.** The generic term never saturates, so D_eff keeps growing even after the target term has plateaued. That is why a mixture tolerates far more repetition than single-source training. The figure below (from our implementation) shows the tradeoff: raising `h` adds target passes whose value saturates (green) while removing fresh generic tokens (blue), so the total peaks.

![Effective data decomposition against h](figures/effective_data.png)

### 2.3 The loss formulas

$$L_{\text{fix}} = E + \frac{A}{D_{\text{eff}}^{\alpha}} + \gamma h \qquad\qquad L_{\text{size}} = E + \frac{C}{N^{\beta}} + \frac{B\,N^{\delta}}{D_{\text{eff}}^{\alpha}} + \gamma h \qquad \text{(Eq. 5.3)}$$

| Term | Meaning |
|---|---|
| `E` | irreducible loss of the target domain |
| `A / D_eff^α` | Chinchilla-style data term, applied to *effective* data |
| `γ h` | linear cost of the target weight |
| `C / N^β` | Chinchilla-style capacity term: bigger models are better |
| `B·N^δ` (δ > 0) | couples size and data: for the same D_eff, a bigger model's data-limited loss is larger, encoding "larger models overfit faster" |

At a fixed N, L_size reduces exactly to L_fix with A = B·N^δ and E_fix = E + C/N^β. L_fix has 6 fitted parameters; L_size has 9.

### 2.4 Fitting and using the law

Fitting (Eq. 5.4) minimises a **weighted Huber loss** between observed and predicted target loss over many runs, with weights `w_i = max(r_i · h_i, 0.01)` that emphasise the high-repetition, high-fraction runs where formulas disagree. Following Shukor et al., the non-convex problem is solved with **basin-hopping** (100 random restarts).

Using it (Eq. 6.1): given your budget and data, grid-search `h* = argmin_h L(D_total, h, D_target)`.

### 2.5 Pseudocode

The core step a classmate needs to implement is choosing `h*`. Fitting is the one-time step that produces the parameters.

```text
Algorithm 1  RepetitionAwareLoss(h, D_total, D_target, N; θ)
  θ = (E, C, β, B, δ, α, r₁, τ, γ)
  r      ← h · D_total / D_target                          ▷ Eq. 3.1
  ρ      ← r₁ · (1 − exp(−(r − 1) / r₁))                  ▷ Eq. 5.1, valid for r ≥ 1
  D_T    ← D_target · (1 + ρ)
  D_eff  ← (1 − h) · D_total + τ · D_T                     ▷ Eq. 5.2
  return E + C / N^β + B · N^δ / D_eff^α + γ · h           ▷ Eq. 5.3 (L_size)

Algorithm 2  OptimalMixture(D_total, D_target, N; θ)
  H ← log-spaced grid of h from D_target / D_total (r = 1) to 1
  h* ← argmin_{h ∈ H} RepetitionAwareLoss(h, D_total, D_target, N; θ)   ▷ Eq. 6.1
  return h*,  r* = h* · D_total / D_target

Algorithm 3  FitLaw(runs {(h_i, D_total,i, D_target,i, N_i, ℓ_i)})
  w_i ← max(r_i · h_i, 0.01)                               ▷ emphasise high repetition
  θ̂ ← BasinHopping( θ ↦ Σ_i w_i · Huber(ℓ_i − RepetitionAwareLoss(…; θ)), restarts = 100 )
  return θ̂
```

Documented Python: [`src/scaling_law.py`](src/scaling_law.py) (`loss_size`, `optimal_mixture`, `fit_scaling_law`). A line-for-line JavaScript port drives the planner: [`docs/law.js`](docs/law.js).

### 2.6 How this connects to the transformer

This is a **training-recipe** paper, not an architecture paper. The model is unchanged; what changes is the data it sees. The connections to the transformer as we studied it:

- **The model is a standard decoder-only transformer** (GPT-2 style: learned positional embeddings, masked multi-head self-attention, FFN of 4 × d_model, 1,024-token context; d_model = 128 × layers) trained with next-token cross-entropy. The law predicts that cross-entropy on held-out target text.
- **Mixing lives in the data loader.** Sample-level mixing decides which sequences fill each mini-batch; attention, the FFN and the optimiser are untouched.
- **Model capacity enters through N.** A bigger transformer has more parameters to memorise repeated sequences, so it hits diminishing returns on repeated data sooner. The law encodes this with the N^δ coupling, and it inherits the C/N^β capacity term from Chinchilla.
- **It extends the scaling-law lineage** (Kaplan → Chinchilla → Muennighoff → data-mixing laws) to the case where one mixture component is finite.

---

## 3. Results: what the evidence shows

### 3.1 Experimental design

- **Models:** GPT-2-style, 101M to 805M non-embedding parameters (936M for some math runs), trained for ~100 × N tokens (multilingual), with Adam and a **constant learning rate** after warmup.
- **Data:**
  - Multilingual: German, French and Swahili from FineWeb2, capped at 50M–1B tokens, mixed with English FineWeb.
  - Math: OpenWebMath (10M–1B) mixed with DCLM.
  - Three-domain: Wikipedia and peS2o mixed with FineWeb or Nemotron-CC.
  - Quality: top 1–20% of DCLM, as scored by a fastText quality classifier.
- **Sweeps:** for each model and pool size, 19–27 values of `h`, spanning r from below 1 to above 30. Loss is read along each run, which is why a constant learning rate is needed (a decay schedule would tie the learning rate to the run length).

### 3.2 Key findings

1. **Overfitting is predictable from r alone.** The same `h` can be safe with a large pool and harmful with a small one, but the same *r* triggers degradation however it is reached.
2. **Mixtures tolerate high repetition.** Optimal r rises steadily with budget, reaching **15–20**, well above the ~4-epoch rule of thumb. The `h` needed varies a lot: about 9.5% for a 101M model versus 1.9% for 539M, both with 50M German tokens.
3. **Larger models overfit faster, yet still win.** At a fixed `h`, bigger models plateau or overfit earlier, but the best-loss envelope favours bigger models at every budget.
4. **Best loss is regular** in both model size and unique data (paper Figs. 2 and 6), so collecting more target data has a predictable payoff.
5. **For quality filtering, a broader filter beats repeating a narrow one.** Accepting slightly lower-quality data to reduce repetition wins: by 30B tokens, the top-10% set reaches loss 2.33 versus 2.80 for the top-1% set. The best threshold also shifts with budget, crossing around 5B tokens.
6. **Multi-domain (two scarce domains):**
   - Proportional weighting beats equal weighting when data is scarce.
   - Optimal r reaches about 30 for the smallest pools.
   - Near-optimal bands are wide, so rough estimates of r are good enough.
   - Setting each domain's r independently from the two-domain law (r_wiki = 35, r_peS2o = 17) beats the best grid-searched proportional mix.
7. **Downstream accuracy follows loss** (Appendix M):
   - German benchmark averages rise with model size and pool size (37.2% for 101M with 50M tokens, up to 42.6% for 539M with 1B tokens).
   - **English accuracy falls as more budget goes to German.** Larger models soften the drop: at the highest German allocation, the 539M model keeps 48.6% average English accuracy versus 39.7% for 101M.

### 3.3 How well the law predicts

Test weighted R² (fit on the first half of each run, tested on the second half; Table 1):

| Formula | German | Math | Quality | Wiki/peS2o |
|---|---:|---:|---:|---:|
| **L_fix (this paper)** | **0.95** | **0.88** | **0.71** | **0.80** |
| Repetition-agnostic (treats repeats as fresh) | 0.78 | 0.78 | 0.14 | 0.72 |
| Utility decay (Goyal et al., 2024) | 0.72 | 0.55 | −0.64 | 0.79 |
| Domain-agnostic (Muennighoff, one source) | −40.7 | −0.49 | −2.19 | −1.16 |

Practical cost of following each formula's recommended `h` instead of the empirically best one (Table 2, share of training tokens wasted):

| Formula | Median | Mean | 90th percentile |
|---|---:|---:|---:|
| **L_fix** | **26%** | **34%** | **76%** |
| Repetition-agnostic | 88% | 73% | 99% |
| Utility decay | 31% | 41% | 95% |
| Domain-agnostic | 47% | 59% | 98% |

**Size extrapolation** (fit L_size on smaller models, predict the largest):
- **Weighted R²:** 0.65 (German, 539M), 0.73 (math, 936M), 0.93 (French) and 0.69 (Swahili).
- **Wasted tokens:** L_size wastes 58% on German and 24% on math. It is the only formula that avoids catastrophic failure on both.

### 3.4 What it looks like (from our implementation)

The repetition-aware law has a clear optimum and a wide near-optimal band. The repetition-agnostic baseline keeps rewarding more target data because it cannot see repetition. In our calibrated version, it would put ~80% of the batch on 50M German tokens (about 850 repetitions).

![Predicted loss against target fraction h](figures/loss_vs_h.png)

Optimal repetition grows with the budget and sits far above 4 for small pools. Larger pools need fewer repetitions.

![Optimal repetitions against training budget](figures/rstar_vs_budget.png)

![Best achievable loss against pool size](figures/best_loss_vs_pool.png)

Example recommendations (calibrated law, each model trained for 100 × N tokens):

| Model | Target pool | h* | r* | Near-optimal h | h from "r ≤ 4" | Compute wasted by "r ≤ 4" |
|---|---:|---:|---:|---|---:|---:|
| 101M | 50M | 9.6% | 19 | 5.7–17% | 2.0% | 68% |
| 143M | 100M | 12.7% | 18 | 8.2–21% | 2.8% | 74% |
| 340M | 500M | 21.4% | 15 | 15–30% | 5.9% | 70% |
| 539M | 50M | 1.9% | 21 | 0.6–8.6% | 0.4% | 16% |
| 539M | 1B | 24.2% | 13 | 17–34% | 7.4% | 63% |

> **About these numbers.** The paper does not publish its fitted parameters or code. We calibrated the nine parameters ([`src/calibrate.py`](src/calibrate.py)) so the law reproduces behaviour the paper reports: h* ≈ 1.9% and r* ≈ 20 for 539M with 50M German tokens, r* falling from ~20 toward ~15 as the pool grows to 1B (we get 13), best losses from Figs. 2 and 6, and bigger models winning at equal budget. Our calibration gives h* = 1.94%. It does not reproduce the slow early rise of r* at small budgets in Fig. 4 (it starts higher). Use these numbers to understand the law's shape, not as the authors' predictions.

---

## 4. Critique: tradeoffs, limits, open questions

### What is convincing

- **Scale and breadth of evidence.** More than 2,000 runs across languages, domains and quality tiers, with consistent qualitative patterns. The repetition-is-what-matters finding (a fixed r causes the same degradation however it is reached) is clean and easy to act on.
- **Honest baselines and a practical metric.** Comparing against repetition-agnostic, utility-decay and domain-agnostic formulas, and reporting **wasted compute**, not just R², shows what a practitioner actually loses.
- **Robustness checks.** The ranking of formulas holds under four different observation-weighting schemes (Appendix L).
- **Directly useful.** "Repeat up to ~15–20× in a mixture, and broaden your quality filter before repeating a narrow slice" is advice a team can use tomorrow.

### Limitations and tradeoffs

1. **Small scale.** Everything is 100M–900M parameters. Frontier models are 100× larger, and the authors state that extrapolation to multi-billion scale is untested. Since the optimum *shifts* with N, this matters.
2. **Constant learning rate only.** Real pretraining usually decays the learning rate (cosine or warmup-stable-decay schedules). The authors justify the choice for measurement reasons (Appendix B). But annealing changes how much a model memorises late in training, so the optimal r could move. Hyperparameters were not tuned jointly with the mixture either.
3. **Predictions are useful but rough.**
   - A median 26% compute waste means the recommended `h` is good, not optimal.
   - Size extrapolation on German wastes 58%.
   - Quality filtering is the weakest setting (test wR² 0.71, median prediction error of the weight ≈ 3× in log terms).
   - The law is descriptive: it summarises curves; it doesn't explain them.
4. **The target-only objective hides a cost.** The law optimises *target* loss. Appendix M shows English accuracy dropping as `h` rises. A real multilingual model cares about both, so "optimal" depends on what else you need the model to do.
5. **No released code or fitted parameters.** Practitioners must re-fit the law on their own runs, which needs a sweep of small runs first. That partly undercuts "no sweep needed" at the scale where you would apply it.
6. **Ad hoc pieces.** The linear γh term and the multi-domain recipe (set each domain's r independently) work empirically but are not derived. The paper is also inconsistent about its largest model size (805M, 936M and 939M appear in different places).

### What we learned by implementing and calibrating it

- **The law cannot express loss going *up* during a run.** At a fixed `h`, every term of D_eff is non-decreasing in D_total, so L_fix only plateaus. The overfitting upturn in the paper's Figs. 1b and 3 is captured only *across* values of `h`. That is enough for choosing `h*`, but the law is not a model of the training curve. (See `test_law_cannot_express_loss_increase_at_fixed_h`.)
- **"Bigger models want fewer repeats" was hard to reproduce.** With γ > 0, increasing δ, the term meant to encode faster overfitting in bigger models, pushed the optimal r *up* with model size in our calibration, not down. The fit drove δ ≈ 0.009, leaving r* almost flat in N. This is an observation about our calibration, not proof the authors' fit fails. Still, it suggests the size–repetition interaction may need its own term.
- **τ is large and decisive.** Matching the drop in r* as the pool grows required τ ≈ 68: for German loss, one German token is worth about 68 English tokens. Whether "more data" or "more compute" helps more (planner activity 2) hinges on τ, which will vary by how close the target is to the generic data.

### Where it is useful

- Pretraining or continued pretraining for **low-resource languages** and **specialised domains** (math, code, biomedical, legal) where the target corpus is fixed.
- Deciding whether to **collect more target data** versus **train longer**, using the predictable best-loss curve.
- Setting **quality-filter thresholds**: prefer a broader filter over many repeats of a narrow one.

### Open questions

- Does r* ≈ 15–20 hold at 7B+ parameters and with decaying learning-rate schedules?
- What happens when the *generic* data is also limited or itself repeated?
- How does τ depend on the distance between target and generic data (German vs Swahili vs code)?
- Can synthetic rephrasing of the target data (Maini et al., 2024) replace repetition, and how would it enter D_eff?

---

## 5. Interactive component: the Mixture Planner

**Open it:** https://jhstrong11.github.io/Scaling-Laws-for-Mixture-Pretraining-Under-Data-Constraints/ (no install; works on phones).

**What you can do**
- Set the **target pool size**, **training budget** and **model size**, and read the optimal `h*`, `r*`, the predicted loss and a **near-optimal band** (any `h` no worse than the optimum with 10% less compute).
- Drag **your own h** and see how much compute it wastes versus the optimum.
- Compare with what the **4-epoch rule** and the **repetition-agnostic** formula would pick.
- Watch **why** the optimum exists (effective-data chart) and how **r\*** grows with budget.

**Guided activities (predict first, then check)**
1. *Swahili on a small budget:* guess h* for a 143M model with 100M Swahili tokens.
2. *More data or more compute?* Collect 50M more math tokens, or double the budget?
3. *Does a bigger model want more repetition?* Compare r* for 101M and 805M models.

**Fallback if a live demo fails:** open `docs/index.html` from a local copy of this repo (it runs offline), or use the static figures in Section 3.4.

---

## 6. Question for discussion

> **The paper's 15–20× tolerance relies on generic data that never repeats. Suppose you are training a bilingual Icelandic–Norwegian model where the "generic" Norwegian data is also limited and must itself be repeated a few times.**
>
> 1. Which term of D_eff breaks, and do you expect the optimal r for Icelandic to go **up or down**? Why?
> 2. How would you modify the effective-data formula to handle two finite sources?

*Hint for discussion:* in the paper, `(1 − h)·D_total` is what keeps D_eff growing after the target term saturates. If generic tokens also saturate, what is left to regularise training?

Backup questions:
- If you switched from a constant learning rate to cosine decay, would r* rise or fall? Argue from memorisation late in training.
- Your team has 50M tokens of a language. Would you rather have twice the compute or twice the data? What parameter of the law decides it?

---

## 7. Run the code

```bash
pip install -r requirements.txt
python src/scaling_law.py        # worked example: 539M model, 50M German tokens → h* ≈ 1.9%, r* ≈ 21
python src/calibrate.py          # re-derive the illustrative parameters from paper anchors
python src/make_figures.py       # regenerate the figures in figures/
python -m pytest tests -q        # 11 checks against the paper's examples and claims
```

| Path | Contents |
|---|---|
| `src/scaling_law.py` | Every equation (3.1, 5.1–5.4, 6.1), baselines, weighted-Huber + basin-hopping fit, wasted-token metric |
| `src/calibrate.py`, `src/calibrated_params.json` | Parameter calibration and its anchors, with sources |
| `src/make_figures.py`, `figures/` | README figures and the method diagram |
| `tests/test_scaling_law.py` | Unit checks, including recovering known parameters by fitting synthetic runs |
| `docs/index.html`, `docs/law.js` | The Mixture Planner (GitHub Pages) |
| `presentation/Mixture_Scaling_Laws_Presentation.pptx` | Slides for the 15-minute talk, with a timed script in the speaker notes (a supplement; this README stands alone) |

---

## 8. References

**The paper**

Sedova, A., Seto, S., Schluter, N., & Ablin, P. (2026). *Scaling Laws for Mixture Pretraining Under Data Constraints.* arXiv:2605.12715. https://arxiv.org/abs/2605.12715

**Further resources**

- **Muennighoff, N., et al. (2023). *Scaling Data-Constrained Language Models.* NeurIPS 2023. [arXiv:2305.16264](https://arxiv.org/abs/2305.16264).** The single-source baseline: the source of the "~4 epochs" rule and of the saturating ρ(r) used for effective data. Read it to see exactly what this paper overturns for mixtures.
- **Hoffmann, J., et al. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla). [arXiv:2203.15556](https://arxiv.org/abs/2203.15556).** Origin of the `E + C/N^β + B/D^α` form that L_size extends; essential for understanding the capacity and data terms.
- **Shukor, M., et al. (2025). *Scaling Laws for Optimal Data Mixtures.* NeurIPS 2025. [arXiv:2507.09404](https://arxiv.org/abs/2507.09404).** The domain-mixture law this paper builds on (and its repetition-agnostic baseline); also the source of the basin-hopping fitting procedure.
- **Kaplan, J., et al. (2020). *Scaling Laws for Neural Language Models.* [arXiv:2001.08361](https://arxiv.org/abs/2001.08361).** The original power-law scaling paper. A good starting point if scaling laws are new to you.
- **Ye, J., et al. (2025). *Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance.* ICLR 2025. [arXiv:2403.16952](https://arxiv.org/abs/2403.16952).** Shows how to predict loss from mixture proportions when every source is unlimited: the other half of the gap this paper fills.
