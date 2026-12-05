"""Held-out, censoring-aware audit of the training-only Weibull sojourn model.

Fits Weibull parameters on completed stage sojourns in runs 1-6 only. Evaluates
runs 8-9; final segments per node/episode are right-censored. No metadata is
used as a model input (run/node/episode are grouping keys only).
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import weibull_min

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/raw/dataset_all.csv"
ART=ROOT/"artifacts/1ce/markov_model.json"
OUT=ROOT/"reports/weibull_heldout_survival_audit.json"

def extract_segments(df, runs):
    q=df[df.run_id.isin(runs)].copy()
    q["sid"]=pd.to_numeric(q.stage.astype(str).str.extract(r"([0-4])$")[0],errors="coerce")
    q["t_rel"]=pd.to_numeric(q.t_rel,errors="coerce")
    q=q[q.sid.notna() & q.t_rel.notna()].sort_values(["run_id","node_id","episode","t_rel"])
    seg=[]
    for key,g in q.groupby(["run_id","node_id","episode"],sort=False):
        st=g.sid.to_numpy(int); tm=g.t_rel.to_numpy(float)
        if len(st)<2: continue
        starts=np.r_[0,np.flatnonzero(st[1:]!=st[:-1])+1]
        for j,a in enumerate(starts):
            b=starts[j+1] if j+1<len(starts) else len(st)
            sid=int(st[a])
            if b<len(st):
                duration=max(float(tm[b-1]-tm[a])+1.0,1e-3); event=True
            else:
                duration=max(float(tm[b-1]-tm[a])+1.0,1e-3); event=False
            seg.append({"stage":sid,"duration":duration,"event":event,"group":str(key)})
    return pd.DataFrame(seg)

def km_at(t,e,h):
    order=np.argsort(t); t=t[order]; e=e[order]
    surv=1.0
    for x in np.unique(t[t<=h]):
        n=int(np.sum(t>=x)); d=int(np.sum((t==x)&(e==1)))
        if n: surv*=1-d/n
    return float(surv)

def main():
    df=pd.read_csv(DATA,low_memory=False)
    train=extract_segments(df,range(1,7)); test=extract_segments(df,[8,9])
    fits={}
    for s in range(5):
        v=train[(train.stage==s)&(train.event)]
        if len(v)<3: continue
        shape,loc,scale=weibull_min.fit(v.duration.to_numpy(float),floc=0)
        fits[s]={"shape":float(shape),"scale":float(scale),"n_completed_train":int(len(v))}
    out={"status":"heldout_censoring_aware_diagnostic","train_runs":[1,2,3,4,5,6],
         "test_runs":[8,9],"fit_source":"completed training-run stage sojourns only",
         "test_censoring":"last observed stage segment in each node/episode is right-censored",
         "fits":fits,"stages":{}}
    for s in range(5):
        q=test[test.stage==s]
        if s not in fits or q.empty: continue
        t=q.duration.to_numpy(float); e=q.event.to_numpy(bool)
        sh,sc=fits[s]["shape"],fits[s]["scale"]
        logpdf=weibull_min.logpdf(t,sh,loc=0,scale=sc)
        logsf=weibull_min.logsf(t,sh,loc=0,scale=sc)
        ll=np.where(e,logpdf,logsf)
        horizons=np.unique(np.quantile(t,[.25,.5,.75])).tolist()
        cal=[]
        for h in horizons:
            cal.append({"horizon_seconds":float(h),
              "predicted_survival":float(weibull_min.sf(h,sh,loc=0,scale=sc)),
              "kaplan_meier_survival":km_at(t,e,h)})
        out["stages"][f"S{s}"]={"test_segments":int(len(q)),"events":int(e.sum()),
          "right_censored":int((~e).sum()),"censored_log_likelihood_per_segment":float(np.mean(ll)),
          "survival_calibration_points":cal}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=="__main__": main()
