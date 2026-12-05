import numpy as np
import pandas as pd
from scripts.train_next_stage import build, FEATURES

class Identity:
    def transform(self, x): return np.asarray(x, dtype=float)

def test_stride_sampling_never_drops_true_transitions():
    n=64
    frame=pd.DataFrame({f:np.linspace(0,1,n) for f in FEATURES})
    frame['run_id']=1; frame['node_id']='G'; frame['episode']=0
    frame['t_rel']=np.arange(n)
    # Three changes, including changes that do not align to stride 8.
    frame['stage_id']=np.r_[np.zeros(21,dtype=int),np.ones(17,dtype=int),np.full(26,2,dtype=int)]
    X,y,current,_=build(frame,Identity(),Identity(),history=16,stride=8)
    transitions=np.sum(y!=current)
    assert transitions == 2
    assert len(X) >= transitions
