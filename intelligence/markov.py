import numpy as np
class MarkovStageModel:
    def __init__(self,n_states=5,alpha=1.0): self.n_states=n_states; self.alpha=alpha; self.transition_matrix=None
    def fit(self,stages):
        s=np.asarray(stages,dtype=int); counts=np.full((self.n_states,self.n_states),self.alpha,dtype=float)
        for a,b in zip(s[:-1],s[1:]):
            if 0<=a<self.n_states and 0<=b<self.n_states: counts[a,b]+=1
        self.transition_matrix=counts/counts.sum(1,keepdims=True); return self
    def predict_next_proba(self,current): return self.transition_matrix[np.asarray(current,dtype=int)]
