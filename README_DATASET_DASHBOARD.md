# IntruSex-BH — Complete Dataset Dashboard (No Replay)

This package is based on the supplied `INTRUSEX PROJECT.zip`. It adds a one-time batch inference and persistent PostgreSQL-backed Grafana dashboard. It does **not** start a replay worker, simulate time, retrain models, or change the authoritative dataset.

## What it does

- Verifies the authoritative dataset SHA-256 before processing.
- Loads all 92,631 observations from `data/raw/dataset_all.csv`.
- Preserves source timestamps, run IDs, node IDs, episodes, actual stage labels, actual attack labels and all ten canonical feature values.
- Performs causal inference using the existing trained artifacts and a rolling 16-observation history isolated by `(run_id, node_id, episode)`.
- Stores every observation in PostgreSQL. Predictions are stored only once a complete 16-row history exists; the first 15 observations in each independent sequence remain present in the observations table but have no prediction row.
- Keeps ground-truth labels and model predictions in separate columns/tables.
- Grafana reads persistent SQL history and refreshes its panels; it never triggers inference.

## Research split

The dashboard labels Runs 1–6 as training, Run 7 as validation, and Runs 8–9 as held-out test. Showing predictions for training observations is descriptive monitoring only; do not report those as independent test performance. Use held-out Runs 8–9 for final generalization metrics.

## Windows PowerShell setup

1. Extract this ZIP to a new folder, e.g. `INTRUSEX DATASET DASHBOARD`. Do not merge it into the old project folder.
2. Open PowerShell in the extracted folder.
3. Start only the database and Grafana:

   ```powershell
   docker compose up -d database grafana
   ```

4. Wait until PostgreSQL is healthy:

   ```powershell
   docker compose ps
   ```

5. Explicitly run the one-time batch ingestion (this is the only command that runs model inference):

   ```powershell
   docker compose --profile ingestion run --rm batch
   ```

   This can take time because it runs the existing causal model over the dataset. It prints progress and a final row/prediction count. Do not interrupt it while it is writing the transaction.

6. Open Grafana at <http://localhost:3000>.
   - Username: `admin`
   - Password: `intrusex-admin`
   - Dashboard folder: `IntruSex-BH`
   - Dashboard: `IntruSex-BH | Complete Dataset Readings`

Grafana can be started before ingestion completes; panels will populate after rows are committed. Refresh interval is 30 seconds.

## Re-running ingestion

The batch command is deliberately opt-in. Running it again replaces the two result tables transactionally and recomputes predictions from the source dataset. It does not retrain models. Do not rerun unless you intentionally want to rebuild the stored results.

## Persistence and reset

PostgreSQL uses the `dataset_db` Docker volume. Stopping the stack with `docker compose down` preserves the volume. **Do not use `docker compose down -v`** unless you intentionally want to delete stored results. Grafana uses its own `grafana_data` volume.

## Verification SQL

```sql
SELECT COUNT(*) FROM dataset_observations; -- expected 92631
SELECT COUNT(*) FROM model_predictions;    -- fewer than observations due to causal warm-up per sequence
SELECT run_id, COUNT(*) FROM dataset_observations GROUP BY run_id ORDER BY run_id;
SELECT run_id, COUNT(*) FROM model_predictions GROUP BY run_id ORDER BY run_id;
SELECT * FROM ingestion_metadata WHERE id=1;
```

## Important interpretation

- `actual_stage` and `actual_attack` come from dataset labels.
- `predicted_stage`, `attack_probability`, `risk_score`, `alert`, etc. come from the existing model runtime.
- Transition label `T` is retained as an actual label; it is not coerced into one of S0–S4.
- Inference is causal and does not cross run/node/episode boundaries.
- This package has not been executed against Docker on your Windows machine. The source, JSON and Python syntax are checked here; the full Docker build and batch run must be validated on your machine.

## Markov next-stage prediction

The primary `next_stage` stored by batch ingestion is now the Markov-chain
one-step posterior computed from the current-stage probability vector and the
trained 5x5 transition matrix (`P(S[t+1]) = P(S[t]) @ T`). The feature-conditioned
next-stage classifier remains available as a separate comparison output in the
API and is not substituted for the Markov estimate. See `docs/MARKOV_IMPLEMENTATION.md`.

API endpoint `GET /markov` returns the active transition matrix, allowed
transitions and stage-duration summaries. `GET /model` reports the loaded model.

## Added intelligence endpoints

- `GET /markov`: active first-order Markov transition matrix and allowed transitions.
- `POST /explain`: on-demand SHAP and LIME for the attack detector, using a deterministic background sample from training runs only. Example body: `{"history":[...16 chronological 10-feature rows...],"methods":["shap","lime"]}`.
- `GET /personas`: per-node descriptive behavioural persona registry.
- `GET /trust`: per-node bounded model-evidence trust indicator. This is not cryptographic identity trust or ground-truth adjudication.

`/predict` includes the current persona and trust indicator. SHAP/LIME are not run
for every dataset row; bulk ingestion stays efficient and explanations are requested
for selected observations. The prediction response's `top_features` is global model
importance, not a local SHAP/LIME explanation.
