# Data policy

This repository is a model-selection laboratory. It does not ship observational
microdata, survey extracts, or proprietary files.

## What is used

All numerical illustrations are **simulated**. Data-generating processes live
in `src/mslab/dgp/` and are called from `scripts/run_all.py`, the tests, and
the experiments. Randomness is controlled through `numpy.random.Generator`
with documented seeds (default `2026` unless a second stream is required so
that two arms stay independent).

No file in `data/` is required. No download script is required.

## What is not claimed

Simulated AUC, accuracy, ECE, and importance ranks describe a procedure under
a known DGP. They are not estimates for a real population, a published
empirical study, or a deployed model. Simulated labels are not medical, credit,
or hiring outcomes.

## Regeneration

Figures and tables under `outputs/` are disposable. They are written by
`python scripts/run_all.py` and are ignored by git except for `.gitkeep`
placeholders. A clean clone plus the commands in the README regenerates them.

## Third-party code

The package depends on NumPy, pandas, SciPy, statsmodels, scikit-learn, and
matplotlib under their respective licences. This repository does not copy
textbook prose, exam questions, or copyrighted worked examples into `docs/`.
SHAP is not a dependency.
