"""One-shot, explicit batch inference for the complete authoritative dataset.

No replay loop, artificial delay, retraining, or Prometheus-as-history workaround.
Every dataset row is persisted; model predictions begin once a causal 16-row
history exists within the same run/node/episode.
"""
from __future__ import annotations
import os, sys, json, hashlib, time
from pathlib import Path
from collections import deque
import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.schema import FEATURES, validate_1ce_schema
from api.app import Runtime, PredictRequest

DATA = ROOT / "data/raw/dataset_all.csv"
EXPECTED_SHA256 = "f262e75219d180198260009cfc2d2fe2cf2d8b74cd8a4717e5fa4675429a75de"
DB_URL = os.environ["DATABASE_URL"]
HISTORY = 16

DDL = """
CREATE TABLE IF NOT EXISTS dataset_observations (
  row_id BIGINT PRIMARY KEY, observed_at TIMESTAMPTZ NOT NULL, run_id INTEGER NOT NULL,
  node_id TEXT NOT NULL, episode INTEGER NOT NULL, t_rel DOUBLE PRECISION NOT NULL,
  actual_stage TEXT, actual_attack INTEGER NOT NULL,
  NFD DOUBLE PRECISION, DSPI DOUBLE PRECISION, FTER DOUBLE PRECISION, SRLD DOUBLE PRECISION,
  IDTI DOUBLE PRECISION, MSB DOUBLE PRECISION, MLTD DOUBLE PRECISION, FSMI DOUBLE PRECISION,
  CFDI DOUBLE PRECISION, CDDI DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS idx_obs_time ON dataset_observations(observed_at);
CREATE INDEX IF NOT EXISTS idx_obs_run_node ON dataset_observations(run_id,node_id,episode,row_id);
CREATE TABLE IF NOT EXISTS model_predictions (
  row_id BIGINT PRIMARY KEY REFERENCES dataset_observations(row_id),
  observed_at TIMESTAMPTZ NOT NULL, run_id INTEGER NOT NULL, node_id TEXT NOT NULL,
  episode INTEGER NOT NULL, actual_stage TEXT, actual_attack INTEGER NOT NULL,
  predicted_stage INTEGER NOT NULL, predicted_stage_name TEXT NOT NULL,
  stage_confidence DOUBLE PRECISION NOT NULL, attack_probability DOUBLE PRECISION NOT NULL,
  risk_score DOUBLE PRECISION NOT NULL, risk_level TEXT NOT NULL, alert BOOLEAN NOT NULL,
  next_stage INTEGER NOT NULL, next_stage_probability DOUBLE PRECISION NOT NULL,
  uncertainty DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pred_time ON model_predictions(observed_at);
CREATE INDEX IF NOT EXISTS idx_pred_run_node ON model_predictions(run_id,node_id,episode,row_id);
CREATE TABLE IF NOT EXISTS ingestion_metadata (
  id INTEGER PRIMARY KEY CHECK (id=1), dataset_sha256 TEXT NOT NULL, row_count BIGINT NOT NULL,
  prediction_count BIGINT NOT NULL, completed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  model_history INTEGER NOT NULL, feature_names JSONB NOT NULL
);
"""

def main():
    raw = DATA.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"Authoritative dataset SHA-256 mismatch: {digest}")
    df = pd.read_csv(DATA)
    df = validate_1ce_schema(df)
    required = set(FEATURES) | {"timestamp","t_rel","run_id","node_id","episode","stage","attack_label"}
    missing = sorted(required - set(df.columns))
    if missing: raise RuntimeError(f"Missing required columns: {missing}")
    if len(df) != 92631: raise RuntimeError(f"Expected 92,631 rows; found {len(df)}")
    df = df.sort_values(["run_id","node_id","episode","t_rel"], kind="mergesort").reset_index(drop=True)
    df["row_id"] = range(1, len(df) + 1)
    df["observed_at"] = pd.to_datetime(df["timestamp"], errors="raise")
    for f in FEATURES: df[f] = pd.to_numeric(df[f], errors="raise")
    df["attack_label"] = pd.to_numeric(df["attack_label"], errors="raise").astype(int)
    df["actual_stage"] = df["stage_raw"].astype(str)
    print(f"Verified dataset: {len(df):,} rows; SHA-256 {digest}", flush=True)
    runtime = Runtime()
    pred_rows=[]
    for (run,node,episode), g in df.groupby(["run_id","node_id","episode"], sort=False):
        hist=deque(maxlen=HISTORY); prev_t=None; prev_stage=None; stage_elapsed=0.0; poll_count=0
        for row in g.itertuples(index=False):
            poll_count += 1
            vals={f:float(getattr(row,f)) for f in FEATURES}
            hist.append(vals)
            t=float(row.t_rel); dt=max(0.0,t-(prev_t if prev_t is not None else t)); prev_t=t
            if len(hist)<HISTORY: continue
            req=PredictRequest(history=list(hist),node_id=str(node),session_id=f"batch-run{run}-node{node}-episode{episode}",
                               timestamp=str(row.timestamp),poll_index=poll_count,stage_elapsed_seconds=stage_elapsed)
            out=runtime.predict(req)
            if prev_stage is not None and int(out.predicted_stage)==prev_stage: stage_elapsed += dt
            else: stage_elapsed=0.0
            prev_stage=int(out.predicted_stage)
            pred_rows.append((int(row.row_id), row.observed_at.to_pydatetime(), int(run), str(node), int(episode),
                str(row.actual_stage), int(row.attack_label), int(out.predicted_stage), str(out.stage_name),
                float(max(out.stage_probabilities)), float(out.attack_probability), float(out.risk_score),
                str(out.risk_level), bool(out.alert), int(out.predicted_next_stage),
                float(out.next_stage_probability), float(out.uncertainty)))
        if len(pred_rows) and (len(pred_rows) % 5000 < 3): print(f"Inference progress: {len(pred_rows):,} predictions", flush=True)
    obs_rows=[]
    for r in df.itertuples(index=False):
        obs_rows.append((int(r.row_id),r.observed_at.to_pydatetime(),int(r.run_id),str(r.node_id),int(r.episode),float(r.t_rel),str(r.actual_stage),int(r.attack_label),*[float(getattr(r,f)) for f in FEATURES]))
    with psycopg.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(DDL)
            cur.execute("TRUNCATE model_predictions, dataset_observations, ingestion_metadata")
            with cur.copy("COPY dataset_observations (row_id,observed_at,run_id,node_id,episode,t_rel,actual_stage,actual_attack,NFD,DSPI,FTER,SRLD,IDTI,MSB,MLTD,FSMI,CFDI,CDDI) FROM STDIN") as cp:
                for r in obs_rows: cp.write_row(r)
            with cur.copy("COPY model_predictions (row_id,observed_at,run_id,node_id,episode,actual_stage,actual_attack,predicted_stage,predicted_stage_name,stage_confidence,attack_probability,risk_score,risk_level,alert,next_stage,next_stage_probability,uncertainty) FROM STDIN") as cp:
                for r in pred_rows: cp.write_row(r)
            cur.execute("INSERT INTO ingestion_metadata (id,dataset_sha256,row_count,prediction_count,model_history,feature_names) VALUES (1,%s,%s,%s,%s,%s)",
                        (digest,len(obs_rows),len(pred_rows),HISTORY,Jsonb(FEATURES)))
    print(json.dumps({"status":"complete","dataset_rows":len(obs_rows),"predictions":len(pred_rows),"sha256":digest,"history":HISTORY},indent=2),flush=True)

if __name__ == "__main__": main()
