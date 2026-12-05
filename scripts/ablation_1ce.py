
import argparse,json,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,roc_auc_score,accuracy_score
from data.dataset import make_datasets
from data.schema import FEATURES
def rows(ds):
    X=[];y=[]
    for i in range(len(ds)):
        b=ds[i]; X.append(b["x"][-1].numpy()); y.append(int(ds.df.iloc[ds.samples[i][1]]["attack_label"]))
    return np.asarray(X),np.asarray(y)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--out",default="artifacts/1ce/ablation.json"); a=ap.parse_args()
    ds,_,_,_=make_datasets(pd.read_csv(a.data),32,8,42); Xtr,ytr=rows(ds["train"]); Xt,yt=rows(ds["test"])
    groups={"Forwarding Integrity":["NFD","DSPI","FTER","SRLD"],"Temporal Dynamics":["IDTI","MLTD"],"Traffic Selectivity":["MSB","FSMI"],"Contextual Consistency":["CFDI","CDDI"],"Full Signature":FEATURES}
    results={}
    variants={f"without_{f}":[x for x in FEATURES if x!=f] for f in FEATURES}; variants.update(groups)
    for name,cols in variants.items():
        ix=[FEATURES.index(c) for c in cols]; m=LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42).fit(Xtr[:,ix],ytr); p=m.predict_proba(Xt[:,ix])[:,1]
        results[name]={"features":cols,"accuracy":float(accuracy_score(yt,p>=.5)),"f1":float(f1_score(yt,p>=.5,zero_division=0)),"roc_auc":float(roc_auc_score(yt,p))}
    json.dump(results,open(a.out,"w"),indent=2); print(json.dumps(results,indent=2))
if __name__=="__main__": main()
