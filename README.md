# Scaling Laws for Mixture Pretraining Under Data Constraints

A learning resource for **Sedova, Seto, Schluter & Ablin (2026), "Scaling Laws for Mixture Pretraining Under Data Constraints"**, arXiv:[2605.12715](https://arxiv.org/abs/2605.12715). Built for DS 5690 (Gen AI Models in Theory & Practice), Vanderbilt University.

> Work in progress: the full write-up (problem, method, results, critique, references) is coming next.

## The idea in one paragraph

When a target dataset is scarce (a low-resource language, math text, curated high-quality data) it is mixed with abundant generic text during pretraining. The fraction `h` of each batch drawn from the target set decides how often it repeats: `r = h · D_total / D_target`. Earlier work suggested repeating data no more than ~4 times; this paper shows that in a mixture the generic data acts as a regularizer, so the target set can be repeated **15–20 times**, and it fits a repetition-aware scaling law that predicts the best `h` without a sweep.

## Try it

**Mixture Planner** (interactive): `docs/index.html`. Once GitHub Pages is on, it is served at
`https://jhstrong11.github.io/Scaling-Laws-for-Mixture-Pretraining-Under-Data-Constraints/`

It runs in any browser with no install, and works offline if you open the file directly.

## Repository layout

| Path | What it is |
|---|---|
| `src/scaling_law.py` | Documented implementation of every equation (3.1, 5.1–5.4, 6.1), baselines, fitting, wasted-token metric |
| `src/calibrate.py` | How the illustrative parameters were chosen (the paper does not publish its fitted values) |
| `src/calibrated_params.json` | The calibrated parameters |
| `tests/test_scaling_law.py` | Checks against the paper's worked examples and headline claims |
| `docs/index.html`, `docs/law.js` | The Mixture Planner (same math as the Python, ported to JavaScript) |

## Run the code

```bash
pip install -r requirements.txt
python src/scaling_law.py        # worked example: 539M model, 50M German tokens
python src/calibrate.py          # re-derive the parameters
python -m pytest tests -q        # 11 checks
```

## Caveat on parameters

The authors did not release code or fitted parameters. The values used here were calibrated to reproduce behaviour reported in the paper (e.g. h* ≈ 1.9% and r* ≈ 20 for a 539M model with 50M German tokens). Treat numbers as illustrations of the law's shape, not the authors' predictions.
