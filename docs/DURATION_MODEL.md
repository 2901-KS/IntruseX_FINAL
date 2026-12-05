# Active Duration / Sojourn Model

The active API now uses Weibull distributions fitted from complete stage sojourn
observations in training runs only. `markov_model.json` stores shape, scale, mean,
and sample count for each stage. The API estimates conditional residual life
`E[T-age | T>age]` using the supplied `stage_elapsed_seconds` request field;
if omitted, age is zero and the estimate is the expected full sojourn from stage
entry. This is a classical duration model, not the legacy RED-SDS neural duration
head.

The RED-SDS model and censored Weibull likelihood remain in the legacy /
experimental code path and are not loaded by active inference. Duration quality
still requires held-out survival calibration and censoring-aware evaluation;
the API output must be treated as an estimate, not a guaranteed time-to-transition.

## First held-out diagnostic (runs 8–9)

`scripts/evaluate_weibull_survival.py` was added and executed. It fits Weibull
parameters using completed sojourns from training runs 1–6 only, then evaluates
test-run stage segments with the final segment of each node/episode treated as
right-censored. It reports censored log-likelihood per segment and compares model
survival with a Kaplan–Meier estimate at three stage-specific test-duration
quantiles. The output is `reports/weibull_heldout_survival_audit.json`.

This is a first diagnostic, not a declaration of calibration. The curves show
stage-dependent deviations (notably S0 model survival is below the observed
Kaplan–Meier survival at all three reported horizons). The current dataset has
only two held-out runs, so external replication and formal uncertainty estimates
remain necessary. Do not interpret residual-life point estimates as guaranteed
transition times.
