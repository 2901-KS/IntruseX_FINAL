# Markov stage prediction (active runtime)

The active API now uses the trained five-state transition matrix in
`artifacts/1ce/markov_model.json` for its primary next-stage estimate.

Given the calibrated current-stage posterior `p_t` from the stage detector and
learned transition matrix `T`, the one-step posterior is computed as:

`p_(t+1) = p_t @ T`

The five outputs correspond to S0–S4. The predicted next stage is the argmax
of this distribution. The model endpoint `/markov` exposes the matrix, allowed
transitions and fitted stage-duration summaries. The API also retains the
feature-conditioned next-stage classifier as an explicitly separate comparison
output (`classifier_next_stage`); it is not labelled as the Markov result.

The matrix is loaded from the existing trained artifact; this integration does
not retrain models or modify the dataset, feature contract, or run split. Markov
predictions are probabilistic transition estimates, not guarantees. Held-out
transition-specific precision/recall, calibration and lead-time evaluation remain
necessary before claiming validated predictive performance.

## Runtime validation and interpretation

The active API and batch ingestion use the same posterior calculation. Runtime
startup validates a finite non-negative 5x5 matrix, non-empty rows, row
normalisation, and zero probability for transitions outside the artifact's explicit
allowed-transition set. `tests/test_markov_runtime.py` verifies stochastic
normalisation and posterior behaviour. The matrix remains the learned training-run
artifact; this integration does not claim that next-stage forecasting is strongly
validated. See `PROVENANCE_AND_VERIFICATION.json` for held-out transition metrics
and limitations.

**Stage semantics caveat:** the active dataset's stage taxonomy is the one in
`data/schema.py` / `artifacts/1ce/markov_model.json` (S1 stealth/isolated dropping,
S2 intermittent/bursty, S3 selective/structured, S4 persistent structured
Degradation). It is not identical to the lifecycle wording in the capstone report
(S1 route attraction, S2 low-rate, S3 intermittent, S4 dominant). Do not silently
map or relabel model states. Reconcile the ground-truth stage taxonomy and retrain
all stage-dependent artifacts as a separately approved experiment if that report
mapping must be authoritative.
