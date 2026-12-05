from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
"""Compact Box-C offline session audit; intentionally avoids dumping vectors/history."""
import argparse, json, joblib, numpy as np, pandas as pd
from data.schema import validate_ryu_schema,canonicalize_stage
from intelligence.sessions import SessionManager

def _duration_seconds(start,last):
    try: return max(float(last)-float(start),0.0)
    except Exception: return None

def _compact_stage_sequence(stages):
    out=[]
    for st in stages:
        if out and out[-1]['stage']==int(st): out[-1]['count']+=1
        else: out.append({'stage':int(st),'count':1})
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--csv',required=True); ap.add_argument('--scaler',default='artifacts/1ce/scaler_1ce.joblib'); a=ap.parse_args()
    df=pd.read_csv(a.csv).sort_values(['run_id','node_id','episode','t_rel']).reset_index(drop=True); df=validate_ryu_schema(df); df=df[df['stage'].notna()].copy(); df['stage']=df['stage'].astype(int)
    scaler=joblib.load(a.scaler); x=scaler.transform(df).astype('float32'); sm=SessionManager()
    for i,(_,row) in enumerate(df.iterrows(),start=1):
        sm.observe(sid=f"{row.run_id}:{row.node_id}",node_id=str(row.node_id),stage=int(row.stage),timestamp=float(row.t_rel),poll_index=i,vector=x[i-1])
    sessions=[]
    for s in sm.sessions.values():
        sessions.append({'session_id':s.session_id,'node_id':s.node_id,'length':len(s.stages),'stage_sequence':_compact_stage_sequence(s.stages),'duration_seconds':_duration_seconds(s.start_time,s.last_time),'confidence':(float(np.mean(s.confidence_history)) if s.confidence_history else None),'risk':None,'alerts':[],'anomalies':len(s.anomaly_flags)})
    print(json.dumps({'session_count':len(sessions),'sessions':sessions},indent=2,default=str))
if __name__=='__main__': main()
