import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier

class RF:
    def __init__(self, n_states=5): self.model=RandomForestClassifier(n_estimators=300,class_weight="balanced",random_state=42,n_jobs=-1)
    def fit(self,X,y): self.model.fit(X,y); return self
    def predict(self,X): return self.model.predict(X)
    def predict_proba(self,X): return self.model.predict_proba(X)

class GRUDetector(nn.Module):
    def __init__(self,d,hidden=64,n_states=5):
        super().__init__(); self.gru=nn.GRU(d,hidden,batch_first=True); self.fc=nn.Linear(hidden,n_states)
    def forward(self,x):
        z,_=self.gru(x); return self.fc(z[:,-1])
