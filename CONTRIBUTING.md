# Contributing to the model-selection lab

Useful work is an invalid workflow kept next to the matching design, or a metric that refuses to treat ranking as probability quality.

1. Open an issue naming the leak (preprocessor, splitter, inner `best_score_`, post-outcome feature) and the DGP.
2. Add a failing test before a numerical change.
3. Keep commits to one validation claim.
4. Comment leakage location and estimand, not obvious sklearn calls.
5. Do not add SHAP, extra boosting libraries, or a leaderboard that fits every catalogue model on every DGP.

See `docs/leakage_taxonomy.md`, `docs/failures_and_corrections.md`, `ROADMAP.md`, and `.github/workflows/ci.yml`.
