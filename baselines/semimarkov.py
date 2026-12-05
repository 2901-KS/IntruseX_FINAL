"""Classical feature-weighted semi-Markov baseline.

Transitions are learned per current state from X_t and next-state labels. Stage
sojourns are fitted with Weibull distributions. This is intentionally retained as a
transparent baseline and is also the mathematical reference for RED-SDS's duration
component.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.stats import weibull_min

class FeatureWeightedSemiMarkov:
    def __init__(self,n_states=5): self.n_states=n_states; self.transition_models={}; self.duration={}; self.feature_names=[]
    def fit(self,X,stage,next_stage,sojourn,feature_names=None):
        X=np.asarray(X); stage=np.asarray(stage); next_stage=np.asarray(next_stage); sojourn=np.asarray(sojourn)
        self.feature_names=list(feature_names or [])
        for s in range(self.n_states):
            m=(stage==s)&(next_stage>=0)
            if m.sum()==0: continue
            cls=np.unique(next_stage[m]).astype(int)
            if len(cls)>1: self.transition_models[s]=LogisticRegression(max_iter=1500).fit(X[m],next_stage[m])
            else: self.transition_models[s]=int(cls[0])
            d=sojourn[(stage==s)&(next_stage>=0)&(sojourn>0)]
            if len(d)>=3:
                try:
                    shape,loc,scale=weibull_min.fit(d,floc=0)
                    self.duration[s]={"type":"weibull","shape":float(shape),"scale":float(scale),"mean":float(weibull_min.mean(shape,loc=0,scale=scale))}
                except Exception: pass
            if s not in self.duration and len(d): self.duration[s]={"type":"empirical","mean":float(np.mean(d)),"median":float(np.median(d))}
        return self
    def predict_next_proba(self,X,stage):
        X=np.asarray(X); stage=np.asarray(stage); out=np.zeros((len(X),self.n_states))
        for s in range(self.n_states):
            idx=np.flatnonzero(stage==s); model=self.transition_models.get(s)
            if len(idx)==0: continue
            if hasattr(model,"predict_proba"):
                p=model.predict_proba(X[idx])
                for j,c in enumerate(model.classes_.astype(int)): out[idx,c]=p[:,j]
            elif isinstance(model,(int,np.integer)): out[idx,int(model)]=1.0
            else: out[idx,s]=1.0
        return out
    def predict(self,X,stage):
        p=self.predict_next_proba(X,stage); nxt=p.argmax(1)
        dur=np.array([self.duration.get(int(s),{}).get("mean",0.) for s in stage])
        return nxt,p,dur
