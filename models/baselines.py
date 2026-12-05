
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
class RF:
    def __init__(self): self.model=RandomForestClassifier(n_estimators=300,class_weight="balanced",random_state=42,n_jobs=-1)
    def fit(self,X,y): self.model.fit(X,y); return self
    def predict(self,X): return self.model.predict(X)
    def predict_proba(self,X): return self.model.predict_proba(X)
class GB:
    def __init__(self): self.model=GradientBoostingClassifier(random_state=42)
    def fit(self,X,y): self.model.fit(X,y); return self
    def predict(self,X): return self.model.predict(X)
    def predict_proba(self,X): return self.model.predict_proba(X)
class LR:
    def __init__(self): self.model=LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42)
    def fit(self,X,y): self.model.fit(X,y); return self
    def predict(self,X): return self.model.predict(X)
    def predict_proba(self,X): return self.model.predict_proba(X)
class MLPDetector(nn.Module):
    def __init__(self,d=10,hidden=64): super().__init__(); self.net=nn.Sequential(nn.Linear(d,hidden),nn.GELU(),nn.Dropout(.15),nn.Linear(hidden,hidden//2),nn.GELU(),nn.Linear(hidden//2,1))
    def forward(self,x): return self.net(x).squeeze(-1)
