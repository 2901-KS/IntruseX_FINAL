"""Fast, honest fallback for a time-critical demo: ingest actual dataset rows only.
No model inference is performed. Prediction table stays empty by design.
"""
import os, hashlib, json
import pandas as pd
import psycopg
from psycopg.types.json import Jsonb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/raw/dataset_all.csv'
EXPECTED = 'f262e75219d180198260009cfc2d2fe2cf2d8b74cd8a4717e5fa4675429a75de'
DB = os.environ['DATABASE_URL']
FEATURES = ['NFD','DSPI','FTER','SRLD','IDTI','MSB','MLTD','FSMI','CFDI','CDDI']
DDL = '''
CREATE TABLE IF NOT EXISTS dataset_observations (
 row_id BIGINT PRIMARY KEY, observed_at TIMESTAMPTZ NOT NULL, run_id INTEGER NOT NULL,
 node_id TEXT NOT NULL, episode INTEGER NOT NULL, t_rel DOUBLE PRECISION NOT NULL,
 actual_stage TEXT, actual_attack INTEGER NOT NULL,
 NFD DOUBLE PRECISION, DSPI DOUBLE PRECISION, FTER DOUBLE PRECISION, SRLD DOUBLE PRECISION,
 IDTI DOUBLE PRECISION, MSB DOUBLE PRECISION, MLTD DOUBLE PRECISION, FSMI DOUBLE PRECISION,
 CFDI DOUBLE PRECISION, CDDI DOUBLE PRECISION);
CREATE INDEX IF NOT EXISTS idx_obs_time ON dataset_observations(observed_at);
CREATE INDEX IF NOT EXISTS idx_obs_run_node ON dataset_observations(run_id,node_id,episode,row_id);
CREATE TABLE IF NOT EXISTS model_predictions (
 row_id BIGINT PRIMARY KEY, observed_at TIMESTAMPTZ NOT NULL, run_id INTEGER NOT NULL,
 node_id TEXT NOT NULL, episode INTEGER NOT NULL, actual_stage TEXT, actual_attack INTEGER NOT NULL,
 predicted_stage INTEGER NOT NULL, predicted_stage_name TEXT NOT NULL,
 stage_confidence DOUBLE PRECISION NOT NULL, attack_probability DOUBLE PRECISION NOT NULL,
 risk_score DOUBLE PRECISION NOT NULL, risk_level TEXT NOT NULL, alert BOOLEAN NOT NULL,
 next_stage INTEGER NOT NULL, next_stage_probability DOUBLE PRECISION NOT NULL,
 uncertainty DOUBLE PRECISION NOT NULL);
CREATE TABLE IF NOT EXISTS ingestion_metadata (
 id INTEGER PRIMARY KEY CHECK(id=1), dataset_sha256 TEXT NOT NULL, row_count BIGINT NOT NULL,
 prediction_count BIGINT NOT NULL, completed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
 model_history INTEGER NOT NULL, feature_names JSONB NOT NULL);
'''
def main():
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(f'SHA-256 mismatch: {digest}')
    with psycopg.connect(DB) as conn:
        with conn.cursor() as cur:
            cur.execute(DDL)
            cur.execute('TRUNCATE model_predictions, dataset_observations, ingestion_metadata')
        conn.commit()
    total=0
    cols=['timestamp','run_id','node_id','episode','t_rel','stage','attack_label']+FEATURES
    for chunk in pd.read_csv(DATA, usecols=cols, chunksize=5000):
        chunk['observed_at']=pd.to_datetime(chunk['timestamp'], errors='raise')
        chunk['actual_stage']=chunk['stage'].astype(str)
        chunk['actual_attack']=pd.to_numeric(chunk['attack_label'], errors='raise').astype(int)
        chunk['row_id']=range(total+1,total+len(chunk)+1)
        for f in FEATURES: chunk[f]=pd.to_numeric(chunk[f], errors='raise')
        rows=[]
        for r in chunk.itertuples(index=False):
            rows.append((int(r.row_id),r.observed_at.to_pydatetime(),int(r.run_id),str(r.node_id),int(r.episode),float(r.t_rel),str(r.actual_stage),int(r.actual_attack),*[float(getattr(r,f)) for f in FEATURES]))
        with psycopg.connect(DB) as conn:
            with conn.cursor() as cur:
                with cur.copy('COPY dataset_observations (row_id,observed_at,run_id,node_id,episode,t_rel,actual_stage,actual_attack,NFD,DSPI,FTER,SRLD,IDTI,MSB,MLTD,FSMI,CFDI,CDDI) FROM STDIN') as cp:
                    for row in rows: cp.write_row(row)
        total += len(chunk)
        print(f'Loaded actual observations: {total:,}', flush=True)
    with psycopg.connect(DB) as conn:
        with conn.cursor() as cur:
            cur.execute('INSERT INTO ingestion_metadata(id,dataset_sha256,row_count,prediction_count,model_history,feature_names) VALUES(1,%s,%s,0,16,%s)',(digest,total,Jsonb(FEATURES)))
    print(json.dumps({'status':'actual_observations_loaded','dataset_rows':total,'predictions':0,'sha256':digest,'note':'No model inference performed; prediction panels intentionally remain empty.'},indent=2),flush=True)
if __name__=='__main__': main()
