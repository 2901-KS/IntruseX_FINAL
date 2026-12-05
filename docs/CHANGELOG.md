# IntruSex-BH — v3 Box C Update

## Box C — fully integrated

- Replaced the basic session counter with a stateful behaviour-driven `SessionManager`.
- Session membership now checks behavioural similarity and time proximity.
- Stage continuity follows the exact weighted any-to-any transition contract in the frozen Ryu `STAGE_TRANS` table.
- Invalid/out-of-contract transitions are retained and explicitly flagged.
- Session state stores stage history, normalized feature history, optional edge-weight history,
  confidence history, transition history, anomaly flags, and single/multi-stage status.
- Added duplicate-observation protection for streaming requests.
- Added `/sessions/{session_id}` session inspection endpoint.
- Updated `stream_ryu.py` to forward timestamp, `t_rel`, run, node and poll-index metadata.
- Added `scripts/inspect_sessions.py` for offline Box C auditing against the Ryu capture.
- Added Box C unit/integration tests.

## Ryu integrity

The controller and feature-extractor files under `reference/ryu_lrbh/` were not modified.
They remain byte-for-byte identical to the supplied `lrbh.zip` files.

## Follow-up temporal validation fixes
- Enforced a minimum of 16 real observations at the `/predict` request boundary; removed synthetic first-row repetition.
- Made `stage_elapsed_seconds` explicit and required for residual-life estimation; dashboard exposes and sends it.
- Added a separate 16-row causal next-observation classifier, selected on validation transition-only macro-F1 and integrated into active inference.
- Added `scripts/train_next_stage.py` and held-out evaluation artifact. Transition-only performance remains weak and is explicitly documented as a research limitation.
