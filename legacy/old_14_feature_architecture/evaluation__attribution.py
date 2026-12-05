import numpy as np, torch
class GradientAttribution:
    def explain(self,model,x):
        z=x.detach().clone().requires_grad_(True); out=model(z); pred=out['stage_probabilities'][:,-1].argmax(-1); score=out['stage_logits'][:,-1].gather(1,pred[:,None]).sum(); model.zero_grad(set_to_none=True); score.backward(); return {'values':z.grad.detach().abs(),'predicted_stage':pred.detach()}
def top_features(model,x,feature_names,k=8):
    r=GradientAttribution().explain(model,x); v=r['values'][0].mean(0).cpu().numpy(); order=np.argsort(v)[::-1][:k]
    return [{"feature":feature_names[int(i)],"magnitude":float(v[int(i)])} for i in order]
