import json, argparse, os, sys, pandas as pd, numpy as np
sys.path.insert(0,os.path.dirname(os.path.dirname(__file__)))
from data.dataset import make_datasets
from data.schema import FEATURES
from baselines.semimarkov import FeatureWeightedSemiMarkov
from intelligence.markov import MarkovStageModel
from sklearn.metrics import accuracy_score, f1_score

def rows(ds):
    X=[]; y=[]; n=[]; d=[]
    for i in range(len(ds)):
        b=ds[i]; X.append(b['x'][-1].numpy()); y.append(int(b['stage'])); n.append(int(b['next_stage'])); d.append(float(b['sojourn']))
    return np.asarray(X),np.asarray(y),np.asarray(n),np.asarray(d)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data/raw/dataset_all.csv'); a=ap.parse_args()
    ds,sc,sp,usable=make_datasets(pd.read_csv(a.data),32,8,42)
    Xtr,ytr,ntr,dtr=rows(ds['train']); Xt,yt,nt,dt=rows(ds['test'])
    sm=FeatureWeightedSemiMarkov(5).fit(Xtr,ytr,ntr,dtr,FEATURES); m=nt>=0
    smn=sm.predict_next_proba(Xt,yt).argmax(1)
    markov=MarkovStageModel(5).fit(ytr)
    mp=markov.predict_next_proba(yt).argmax(1)
    out={'split':sp.__dict__,'features':FEATURES,
         'markov_transition_matrix':markov.transition_matrix.tolist(),
         'semi_markov_next_stage':{'accuracy':float(accuracy_score(nt[m],smn[m])) if m.any() else 0.0,'macro_f1':float(f1_score(nt[m],smn[m],average='macro',zero_division=0)) if m.any() else 0.0},
         'markov_next_stage_on_test_current_states':{'accuracy':float(accuracy_score(nt[m],mp[m])) if m.any() else 0.0,'macro_f1':float(f1_score(nt[m],mp[m],average='macro',zero_division=0)) if m.any() else 0.0}}
    json.dump(out,open('artifacts/1ce/sequence_models.json','w'),indent=2); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
