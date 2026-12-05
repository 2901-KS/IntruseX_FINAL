from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

"""Benchmark RED-SDS against transparent baselines on the exact Ryu schema.

Example:
  python scripts/benchmark_all.py --data data/raw/dataset_all.csv --checkpoint artifacts/1ce/red_sds_1ce.pt
"""
import argparse, json, os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef
from data.dataset import make_datasets
from data.schema import FEATURES, STAGES, STAGE_LABELS
from models.red_sds import REDSDS
from models.baselines import RF
from baselines.semimarkov import FeatureWeightedSemiMarkov


def arrays(ds):
    X=np.stack([b['x'][-1].numpy() for b in ds])
    y=np.array([int(b['stage']) for b in ds])
    n=np.array([int(b['next_stage']) for b in ds])
    d=np.array([float(b['sojourn']) for b in ds])
    return X,y,n,d

def cls_metrics(y,p):
    return {
      'accuracy': float(accuracy_score(y,p)),
      'macro_f1': float(f1_score(y,p,average='macro',zero_division=0)),
      'balanced_accuracy': float(balanced_accuracy_score(y,p)),
      'mcc': float(matthews_corrcoef(y,p)),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True)
    ap.add_argument('--checkpoint',default='artifacts/1ce/red_sds_1ce.pt')
    ap.add_argument('--history',type=int,default=32)
    ap.add_argument('--stride',type=int,default=4)
    a=ap.parse_args()
    df=pd.read_csv(a.data)
    ds,_,split,_=make_datasets(df,a.history,a.stride,42)
    Xtr,ytr,ntr,dtr=arrays(ds['train']); Xt,yt,nt,dt=arrays(ds['test'])
    out={'split_mode':split.mode,'test_windows':len(yt),'models':{}}

    rf=RF().fit(Xtr,ytr); pr=rf.predict(Xt)
    out['models']['random_forest']=cls_metrics(yt,pr)

    sm=FeatureWeightedSemiMarkov(5).fit(Xtr,ytr,ntr,dtr,FEATURES)
    pn,pp,duration_pred=sm.predict(Xt,yt); mask=nt>=0
    out['models']['feature_weighted_semi_markov']={
      'next_stage_accuracy':float(accuracy_score(nt[mask],pn[mask])) if mask.any() else 0.0,
      'duration_mae':float(np.mean(np.abs(duration_pred[mask]-dt[mask]))) if mask.any() else 0.0,
    }

    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    model=REDSDS(len(ck['columns']),int(ck['hidden']),5)
    model.load_state_dict(ck['model_state']); model.eval()
    # Re-evaluate the stored RED-SDS checkpoint on the same test windows.
    loader=torch.utils.data.DataLoader(ds['test'],batch_size=256,shuffle=False)
    ys=[];ps=[];ns=[];nps=[];dur_true=[];dur_pred=[]
    with torch.no_grad():
      for b in loader:
        o=model(b['x']); sp=o['stage_probabilities'][:,-1]; np_=o['next_stage_probabilities'][:,-1]
        ys.extend(b['stage'].numpy()); ps.extend(sp.argmax(-1).numpy())
        m=b['next_stage'].numpy()>=0
        ns.extend(b['next_stage'].numpy()[m]); nps.extend(np_.argmax(-1).numpy()[m])
        params=o['duration_params'][:,-1]; stage=b['stage']
        chosen=params[torch.arange(len(stage)),stage]
        shape=chosen[:,0].clamp_min(1.001); scale=chosen[:,1].clamp_min(1e-3)
        mean=scale*torch.exp(torch.lgamma(1+1/shape))
        dur_true.extend(b['sojourn'].numpy()[m]); dur_pred.extend(mean.numpy()[m])
    out['models']['RED-SDS']=cls_metrics(np.array(ys),np.array(ps))
    out['models']['RED-SDS']['next_stage_accuracy']=float(accuracy_score(ns,nps)) if ns else 0.0
    out['models']['RED-SDS']['duration_mae']=float(np.mean(np.abs(np.array(dur_pred)-np.array(dur_true)))) if dur_true else 0.0
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
