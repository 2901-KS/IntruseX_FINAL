"""Causal stage detector built only from the canonical 10-D signature.

The model never adds metadata features.  It summarizes B_1...B_t with causal
statistics (current value, mean, standard deviation, change from window start,
and linear slope) and fits a class-balanced Random Forest.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

FEATURE_STATS = ("current", "mean", "std", "delta", "slope")


def temporal_features(x):
    a=np.asarray(x,dtype=np.float32)
    if a.ndim==2: a=a[None,...]
    out=[]
    for seq in a:
        n=len(seq); idx=np.arange(n,dtype=np.float32)
        slope=np.zeros(seq.shape[1],dtype=np.float32) if n<2 else np.polyfit(idx,seq,1)[0].astype(np.float32)
        out.append(np.concatenate([seq[-1],seq.mean(0),seq.std(0),seq[-1]-seq[0],slope]))
    return np.asarray(out,dtype=np.float32)


class CausalStageDetector:
    def __init__(self,n_estimators=500,random_state=42,min_samples_leaf=2):
        self.model=RandomForestClassifier(n_estimators=n_estimators,class_weight="balanced",min_samples_leaf=min_samples_leaf,n_jobs=-1,random_state=random_state)
        self.feature_names=[]

    def fit(self,sequences,y,feature_names):
        self.feature_names=list(feature_names)
        if len(self.feature_names)!=10: raise ValueError("Stage detector requires exactly 10 canonical source features")
        self.model.fit(temporal_features(sequences),np.asarray(y,dtype=int)); return self

    def predict_proba(self,sequences): return self.model.predict_proba(temporal_features(sequences))
    def predict(self,sequences): return self.model.predict(temporal_features(sequences))
