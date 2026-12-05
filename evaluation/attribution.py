import numpy as np, torch

class GradientAttribution:
    """Fallback attribution when SHAP is unavailable."""
    def explain(self,model,x):
        z=x.detach().clone().requires_grad_(True); out=model(z); score=out["attack_logits"][:,-1].sum(); model.zero_grad(set_to_none=True); score.backward()
        return {"values":z.grad.detach().abs(),"method":"gradient"}

class SHAPPermutationAttribution:
    """SHAP permutation attribution over the ten current signature dimensions.

    Only the ten canonical features are perturbed. Historical rows remain fixed,
    so attribution is causal and does not introduce metadata features.
    """
    def explain(self,model,x,feature_names):
        import shap
        background=x.detach().cpu().numpy().copy()
        baseline=np.zeros(len(feature_names),dtype=np.float32)  # training-standardized mean
        background[0,-1,:]=baseline
        def f(a):
            a=np.asarray(a,dtype=np.float32).reshape(-1,len(feature_names))
            z=np.repeat(background,len(a),axis=0)
            z[:,-1,:]=a
            with torch.no_grad():
                p=torch.sigmoid(model(torch.tensor(z,dtype=x.dtype,device=x.device))["attack_logits"][:,-1])
            return p.detach().cpu().numpy()
        explainer=shap.KernelExplainer(f,baseline.reshape(1,-1))
        ex=explainer.shap_values(x.detach().cpu().numpy()[0,-1,:].reshape(1,-1),nsamples=64)
        vals=np.asarray(ex)
        if vals.ndim==3: vals=vals[0]
        vals=vals.reshape(-1)
        return {"values":np.abs(vals),"signed_values":vals,"method":"SHAP KernelExplainer"}

def top_features(model,x,feature_names,k=10):
    try:
        r=SHAPPermutationAttribution().explain(model,x,feature_names)
        vals=r["values"]
        signed=r.get("signed_values",vals)
        order=np.argsort(vals)[::-1][:k]
        return [{"feature":feature_names[int(i)],"magnitude":float(vals[int(i)]),"shap_value":float(signed[int(i)]),
                 "direction":"increases_attack_probability" if signed[int(i)]>0 else "decreases_attack_probability","method":r["method"]} for i in order]
    except Exception:
        r=GradientAttribution().explain(model,x); v=r["values"][0].mean(0).cpu().numpy(); order=np.argsort(v)[::-1][:k]
        return [{"feature":feature_names[int(i)],"magnitude":float(v[int(i)]),"direction":"gradient_fallback","method":"gradient"} for i in order]
