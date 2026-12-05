
"""RED-SDS migrated to the 10-D 1ce Behavioral Signature.

The sequence/state architecture is preserved. The model now has:
- S0-S4 stage posterior
- attack probability head trained from attack_label
- next-stage posterior
- explicit Weibull duration head
"""
import torch
from torch import nn
import torch.nn.functional as F

class REDSDS(nn.Module):
    def __init__(self,input_dim=10,hidden=64,n_states=5,duration_max=128):
        super().__init__(); self.input_dim=input_dim; self.hidden=hidden; self.n_states=n_states; self.duration_max=duration_max
        self.x_proj=nn.Sequential(nn.Linear(input_dim,hidden),nn.LayerNorm(hidden),nn.GELU())
        self.state_embed=nn.Embedding(n_states,hidden); self.cell=nn.GRUCell(hidden*2,hidden)
        self.regime_head=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,n_states))
        self.observation_head=nn.Sequential(nn.Linear(input_dim,hidden),nn.GELU(),nn.Linear(hidden,n_states))
        self.attack_head=nn.Sequential(nn.Linear(hidden,hidden//2),nn.GELU(),nn.Linear(hidden//2,1))
        self.transition_heads=nn.ModuleList([nn.Sequential(nn.Linear(hidden*2,hidden),nn.Tanh(),nn.Linear(hidden,n_states)) for _ in range(n_states)])
        self.duration_heads=nn.ModuleList([nn.Sequential(nn.Linear(hidden,hidden//2),nn.GELU(),nn.Linear(hidden//2,2)) for _ in range(n_states)])
        self.latent_norm=nn.LayerNorm(hidden)
    def _duration_params(self,h,state_probs):
        params=[]
        for head in self.duration_heads:
            p=head(h); params.append(torch.stack([F.softplus(p[:,0])+1.05,F.softplus(p[:,1])+1e-3],-1))
        allp=torch.stack(params,1); return allp
    def forward(self,x,stage_target=None):
        B,L,D=x.shape; h=torch.zeros(B,self.hidden,device=x.device,dtype=x.dtype)
        state_probs=torch.full((B,self.n_states),1/self.n_states,device=x.device,dtype=x.dtype)
        hs=[]; probs=[]; next_logits=[]; durations=[]; attacks=[]
        for t in range(L):
            xp=self.x_proj(x[:,t]); se=self.state_embed(stage_target.clamp(0,self.n_states-1)) if stage_target is not None else state_probs@self.state_embed.weight
            h=self.latent_norm(self.cell(torch.cat([xp,se],-1),h))
            logits=self.regime_head(h)+0.5*self.observation_head(x[:,t]); state_probs=F.softmax(logits,-1)
            trans=[]
            for k,head in enumerate(self.transition_heads):
                inp=torch.cat([h,self.state_embed.weight[k].expand(B,-1)],-1); trans.append(head(inp))
            nl=(state_probs.unsqueeze(-1)*torch.stack(trans,1)).sum(1)
            hs.append(h); probs.append(state_probs); next_logits.append(nl); durations.append(self._duration_params(h,state_probs))
            attacks.append(self.attack_head(h).squeeze(-1))
        h=torch.stack(hs,1); sp=torch.stack(probs,1); nl=torch.stack(next_logits,1); dp=torch.stack(durations,1); al=torch.stack(attacks,1)
        return {"stage_logits":torch.log(sp.clamp_min(1e-8)),"stage_probabilities":sp,"next_stage_logits":nl,
                "next_stage_probabilities":F.softmax(nl,-1),"duration_params":dp,"latent":h,"regime_probs":sp,"attack_logits":al,
                "attack_probabilities":torch.sigmoid(al)}
    def duration_mean(self,dur,stage_probs):
        shape=(dur[...,0]*stage_probs).sum(-1).clamp_min(1.001)
        scale=(dur[...,1]*stage_probs).sum(-1).clamp_min(1e-3)
        return scale*torch.exp(torch.lgamma(1+1/shape))

    def infer(self,x):
        out=self.forward(x); sp=out["stage_probabilities"][:,-1]; np_=out["next_stage_probabilities"][:,-1]
        ap=out["attack_probabilities"][:,-1]; dur=out["duration_params"][:,-1]
        mean=self.duration_mean(dur,sp)
        return out,sp,np_,mean,ap
