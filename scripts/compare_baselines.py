from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse, json, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from data.dataset import make_datasets
from data.schema import FEATURES
from models.baselines import RF
from baselines.semimarkov import FeatureWeightedSemiMarkov

def arr(ds):
    X=np.stack([b['x'][-1].numpy() for b in ds]); y=np.array([int(b['stage']) for b in ds]); n=np.array([int(b['next_stage']) for b in ds]); d=np.array([float(b['sojourn']) for b in ds]); return X,y,n,d
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--history',type=int,default=16);p.add_argument('--stride',type=int,default=4);a=p.parse_args()
df=pd.read_csv(a.data);ds,_,_=make_datasets(df,a.history,a.stride,42);Xtr,ytr,nt,dt=arr(ds['train']);Xt,yt,nxt,dt2=arr(ds['test']);out={}
rf=RF().fit(Xtr,ytr);pr=rf.predict(Xt);out['random_forest']={'accuracy':accuracy_score(yt,pr),'macro_f1':f1_score(yt,pr,average='macro',zero_division=0),'balanced_accuracy':balanced_accuracy_score(yt,pr)}
sm=FeatureWeightedSemiMarkov(5).fit(Xtr,ytr,nt,dt,FEATURES);pn=sm.predict(Xt,yt)[0];mask=nxt>=0;out['semi_markov']={'next_stage_accuracy':accuracy_score(nxt[mask],pn[mask]) if mask.any() else 0.0}
print(json.dumps(out,indent=2))
