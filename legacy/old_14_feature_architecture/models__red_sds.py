"""RED-SDS: Regime-Explicit Duration Switching State-Space detector.

This is a project-specific model built from the supervisor's requested structure:
continuous latent dynamics + discrete regimes + recurrent switching + explicit state
 durations. It is intentionally implemented in-house rather than importing a generic
sequence classifier.

X_t -> h_t -> Z_t -> D_t -> Z_{t+1}

Z_t = {NF, RA, SS, IB, DB} = {S0, S1, S2, S3, S4}.
"""
import torch
from torch import nn
import torch.nn.functional as F

class REDSDS(nn.Module):
    def __init__(self, input_dim=14, hidden=64, n_states=5, duration_max=128):
        super().__init__()
        self.input_dim=input_dim; self.hidden=hidden; self.n_states=n_states; self.duration_max=duration_max
        self.x_proj=nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.state_embed=nn.Embedding(n_states, hidden)
        self.cell=nn.GRUCell(hidden*2, hidden)
        self.regime_head=nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden,n_states))
        self.observation_head=nn.Sequential(nn.Linear(input_dim, hidden), nn.GELU(), nn.Linear(hidden,n_states))
        # Recurrent switching: a separate transition head for every current regime.
        self.transition_heads=nn.ModuleList([
            nn.Sequential(nn.Linear(hidden*2, hidden), nn.Tanh(), nn.Linear(hidden,n_states))
            for _ in range(n_states)
        ])
        # Explicit duration model: conditional Weibull shape/scale per regime.
        self.duration_heads=nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden//2), nn.GELU(), nn.Linear(hidden//2,2))
            for _ in range(n_states)
        ])
        self.latent_norm=nn.LayerNorm(hidden)

    def _duration_params(self,h,state_probs):
        params=[]
        for k,head in enumerate(self.duration_heads):
            p=head(h)
            shape=F.softplus(p[:,0])+1.05
            scale=F.softplus(p[:,1])+1e-3
            params.append(torch.stack([shape,scale],-1))
        allp=torch.stack(params,1)
        # mixture expectation under current regime posterior
        shape=(allp[:,:,0]*state_probs).sum(1)
        scale=(allp[:,:,1]*state_probs).sum(1)
        return allp,shape,scale

    def forward(self,x,stage_target=None):
        B,L,D=x.shape
        h=torch.zeros(B,self.hidden,device=x.device,dtype=x.dtype)
        state_probs=torch.full((B,self.n_states),1.0/self.n_states,device=x.device,dtype=x.dtype)
        hs=[]; probs=[]; next_logits=[]; durations=[]
        for t in range(L):
            xp=self.x_proj(x[:,t])
            if stage_target is not None:
                # Teacher forcing only when a scalar target is provided; otherwise use
                # the previous posterior to keep inference fully autoregressive.
                sid=stage_target.clamp(0,self.n_states-1)
                se=self.state_embed(sid)
            else:
                se=state_probs @ self.state_embed.weight
            h=self.latent_norm(self.cell(torch.cat([xp,se],-1),h))
            # Hybrid emission: latent regime evidence + direct behavioural evidence.
            # This keeps RED-SDS interpretable for the hand-designed LRBH features.
            logits=self.regime_head(h) + 0.50*self.observation_head(x[:,t])
            state_probs=F.softmax(logits,-1)
            hs.append(h); probs.append(state_probs)
            # Expected current regime-conditioned transition distribution.
            trans=[]
            for k,head in enumerate(self.transition_heads):
                inp=torch.cat([h,self.state_embed.weight[k].expand(B,-1)],-1)
                trans.append(head(inp))
            trans=torch.stack(trans,1)
            nl=(state_probs.unsqueeze(-1)*trans).sum(1)
            next_logits.append(nl)
            allp,sh,sc=self._duration_params(h,state_probs)
            durations.append(allp)
        h=torch.stack(hs,1); sp=torch.stack(probs,1); nl=torch.stack(next_logits,1); dp=torch.stack(durations,1)
        return {
            "stage_logits": torch.log(sp.clamp_min(1e-8)),
            "stage_probabilities": sp,
            "next_stage_logits": nl,
            "next_stage_probabilities": F.softmax(nl,-1),
            "duration_params": dp,
            "latent": h,
            "regime_probs": sp,
        }

    def infer(self,x):
        out=self.forward(x)
        sp=out["stage_probabilities"][:,-1]
        np_=out["next_stage_probabilities"][:,-1]
        dur=out["duration_params"][:,-1]
        # Weibull mean = scale * Gamma(1 + 1/shape)
        shape=(dur[:,:,0]*sp).sum(-1); scale=(dur[:,:,1]*sp).sum(-1)
        mean=scale*torch.exp(torch.lgamma(1.0+1.0/shape))
        return out,sp,np_,mean
