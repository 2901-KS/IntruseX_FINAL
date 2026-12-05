# Explainability Status

The active API currently reports **single-feature counterfactual deltas**: it replaces
one scaled feature at a time with the training median and measures the change in the
attack detector's probability. These values are descriptive sensitivity indicators.
They are not SHAP values, do not represent causal effects, and do not explain the
stage or next-stage classifier.

A validated explanation study remains open. Recommended evidence includes:
- agreement/stability under repeated perturbations;
- comparison with model-agnostic SHAP on a held-out sample (if computationally feasible);
- controlled synthetic interventions with known directionality;
- separate explanations for attack probability, current stage, next-stage prediction,
  risk score and adaptive threshold.

Do not label the current single-feature counterfactual output as SHAP or causal XAI.
The ten-feature inference contract remains unchanged.

## Active API explainability

`POST /explain` now runs on-demand SHAP TreeExplainer and LIME Tabular explanations
for the active RandomForest attack detector. The background sample is drawn only
from actual training runs (1–6), transformed with the saved training preprocessor,
and sampled deterministically. XAI is deliberately excluded from the one-pass
92,631-row batch hot path; otherwise every observation would pay the cost of two
local explainers. The ordinary `/predict` response reports global model feature
importance, clearly labelled as such. SHAP/LIME outputs explain attack probability
only; they do not explain stage, Markov transitions, trust or risk and are not causal
claims. Install dependencies from `requirements.txt` before calling `/explain`.
