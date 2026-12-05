
import numpy as np
def causal_mbd(X):
    X=np.asarray(X,float); out=np.zeros(len(X),float)
    if len(X)<2:return out
    mean=X[0].copy(); m2=np.zeros(X.shape[1]); n=1
    for i in range(1,len(X)):
        z=(X[i]-mean)/np.sqrt(np.maximum(m2/max(n-1,1),1e-3))
        out[i]=float(np.sqrt(np.mean(z*z)))
        n+=1; delta=X[i]-mean; mean+=delta/n; m2+=delta*(X[i]-mean)
    return out
