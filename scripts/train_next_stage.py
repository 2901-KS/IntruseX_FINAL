"""Train a causal next-observed-stage classifier on the canonical 10-D dataset.

Windows are grouped by run/node/episode, chronological, and never cross episode
boundaries. Model selection uses validation transition-only macro-F1; test is held
out and reported once after selection.
"""
import os, json, argparse
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from scipy.special import softmax

FEATURES=['NFD','DSPI','FTER','SRLD','IDTI','MSB','MLTD','FSMI','CFDI','CDDI']
STAGES=[0,1,2,3,4]

def build(part, imp, scaler, history=16, stride=1):
    X=[]; y=[]; current=[]; groups=[]
    for key,g in part.sort_values(['run_id','node_id','episode','t_rel']).groupby(['run_id','node_id','episode'],sort=False):
        z=scaler.transform(imp.transform(g[FEATURES])); st=g.stage_id.to_numpy(int)
        for end in range(history-1,len(g)-1):
            # Keep every true transition; subsample only persistence windows.
            if stride > 1 and st[end+1] == st[end] and (end-(history-1)) % stride != 0:
                continue
            q=z[end-history+1:end+1]
            ix=np.arange(history,dtype=np.float32)
            slope=np.polyfit(ix,q,1)[0]
            X.append(np.concatenate([q[-1],q.mean(0),q.std(0),q[-1]-q[0],slope]))
            y.append(int(st[end+1])); current.append(int(st[end])); groups.append(key)
    return np.asarray(X,dtype=np.float32),np.asarray(y),np.asarray(current),groups

def metrics(y, pred, current):
    m=y!=current
    return {'accuracy':float(accuracy_score(y,pred)), 'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'transition_only_count':int(m.sum()),
            'transition_only_accuracy':float(accuracy_score(y[m],pred[m])) if m.any() else None,
            'transition_only_macro_f1':float(f1_score(y[m],pred[m],labels=STAGES,average='macro',zero_division=0)) if m.any() else None,
            'transition_only_confusion_matrix':confusion_matrix(y[m],pred[m],labels=STAGES).tolist() if m.any() else []}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data/raw/dataset_all.csv'); ap.add_argument('--artifacts',default='artifacts/1ce'); ap.add_argument('--stride',type=int,default=8); a=ap.parse_args()
    raw=pd.read_csv(a.data,low_memory=False)
    missing=set(FEATURES)-set(raw.columns)
    if missing: raise ValueError(f'New dataset is missing canonical features: {sorted(missing)}')
    raw['stage_id']=pd.to_numeric(raw.stage.astype(str).str.extract(r'([0-4])$')[0],errors='coerce')
    raw=raw[raw.stage_id.notna()].copy(); raw.stage_id=raw.stage_id.astype(int)
    prep=joblib.load(os.path.join(a.artifacts,'preprocessing.joblib'))
    if prep['features']!=FEATURES: raise ValueError('Active preprocessing artifact is not the 10-feature model')
    split=prep['split']; parts={k:raw[raw.run_id.isin(split[f'{k}_runs'])].copy() for k in ['train','validation','test']}
    
    if a.stride < 1: raise ValueError('--stride must be >= 1')
    ds={k:build(v,prep['imputer'],prep['scaler'],stride=a.stride) for k,v in parts.items()}
    candidates={
      'ExtraTrees':ExtraTreesClassifier(n_estimators=70,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=42),
      'RandomForest':RandomForestClassifier(n_estimators=70,min_samples_leaf=2,class_weight='balanced_subsample',n_jobs=-1,random_state=42),
      'HistGradientBoosting':HistGradientBoostingClassifier(max_iter=220,learning_rate=.06,max_leaf_nodes=24,l2_regularization=1.0,random_state=42)}
    scores={}
    for name,m in candidates.items():
        m.fit(ds['train'][0],ds['train'][1]); pred=m.predict(ds['validation'][0])
        scores[name]=metrics(ds['validation'][1],pred,ds['validation'][2])
    selected=max(scores,key=lambda k:(scores[k]['transition_only_macro_f1'] or -1, scores[k]['transition_only_accuracy'] or -1))
    model=candidates[selected]
    pred=model.predict(ds['test'][0]); result={'selected_model':selected,'selection_metric':'validation_transition_only_macro_f1',
      'history':16,'stride':a.stride,'features':FEATURES,'validation_candidates':scores,'test':metrics(ds['test'][1],pred,ds['test'][2]),
      'interpretation':'Predicts the next observed row stage, not a guaranteed future transition time. Transition-only metrics exclude persistence rows.'}
    joblib.dump({'model':model,'classes':model.classes_.astype(int).tolist(),'history':16,'stride':a.stride,'features':FEATURES,'selected_model':selected},os.path.join(a.artifacts,'next_stage_classifier.joblib'),compress=3)
    with open(os.path.join(a.artifacts,'next_stage_classifier_evaluation.json'),'w') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
