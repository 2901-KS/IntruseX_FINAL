
import numpy as np, pandas as pd, torch
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
from .schema import FEATURES, STAGES, validate_1ce_schema

@dataclass
class Split:
    train_ids:list
    val_ids:list
    test_ids:list
    mode:str
    train_episodes:list
    val_episodes:list
    test_episodes:list

class CausalScaler:
    def __init__(self):
        self.scaler=StandardScaler()
        self.columns=list(FEATURES)
    def fit(self,df):
        clean=df[self.columns].replace([np.inf,-np.inf],np.nan)
        # IDTI missingness is handled using training-only median, not zero.
        for c in self.columns:
            if clean[c].isna().any():
                clean[c]=clean[c].fillna(clean[c].median())
        self.impute_values={c:float(clean[c].median()) for c in self.columns}
        self.scaler.fit(clean.to_numpy())
        return self
    def _clean(self,df):
        x=df[self.columns].replace([np.inf,-np.inf],np.nan).copy()
        for c in self.columns:
            x[c]=x[c].fillna(self.impute_values[c])
        return x
    def transform(self,df): return self.scaler.transform(self._clean(df).to_numpy()).astype("float32")
    def state_dict(self):
        return {"feature_names":list(self.columns),"feature_dimension":10,
                "mean":self.scaler.mean_.tolist(),"scale":self.scaler.scale_.tolist(),
                "var":self.scaler.var_.tolist(),"n_samples_seen":int(self.scaler.n_samples_seen_),
                "impute_values":self.impute_values,"preprocessing_version":"1ce-train-only-median-impute-standard-scaler-v1"}

def add_targets(df):
    out=df.copy().sort_values(["run_id","node_id","episode","t_rel"]).reset_index(drop=True)
    out["next_stage_target"]=-1; out["sojourn_target"]=0.0; out["event_observed"]=0
    for _,g in out.groupby(["run_id","node_id","episode"],sort=False):
        idx=g.index.to_numpy(); st=g.stage.astype(int).to_numpy(); tm=g.t_rel.astype(float).to_numpy()
        for k,ix in enumerate(idx):
            cur=st[k]; j=k+1
            while j<len(st) and st[j]==cur: j+=1
            if j<len(st):
                out.loc[ix,"next_stage_target"]=int(st[j])
                out.loc[ix,"sojourn_target"]=max(float(tm[j]-tm[k]),1e-6)
                out.loc[ix,"event_observed"]=1
            else:
                # Right-censored at the end of the episode.  Keep the observed
                # exposure time so the Weibull censored likelihood is meaningful.
                out.loc[ix,"sojourn_target"]=max(float(tm[-1]-tm[k]),1e-6)
                out.loc[ix,"event_observed"]=0
    return out

def split_dataframe(df,seed=42):
    """Leakage-safe grouped split: entire experimental runs are held out.

    With the supplied nine-run dataset, runs 1-6 train, run 7 validates,
    and runs 8-9 test. This avoids placing observations from the same run
    in multiple partitions. For other run counts, use deterministic
    70/15/15 grouped partitions.
    """
    runs=sorted(df["run_id"].dropna().unique().tolist())
    if len(runs) < 3:
        episodes=sorted(df["episode"].dropna().unique().tolist())
        if len(episodes)<3: raise ValueError(f"Need >=3 episodes for temporal fallback; found {episodes}")
        return Split(runs,runs,runs,"temporal_episode_split",episodes[:-2],[episodes[-2]],[episodes[-1]])
    if len(runs) == 9 and runs == list(range(1,10)):
        train_ids, val_ids, test_ids = runs[:6], runs[6:7], runs[7:]
    else:
        n=len(runs)
        n_train=max(1,int(np.floor(.70*n)))
        n_val=max(1,int(np.floor(.15*n)))
        if n_train+n_val>=n:
            n_train=n-2; n_val=1
        train_ids, val_ids, test_ids = runs[:n_train], runs[n_train:n_train+n_val], runs[n_train+n_val:]
    episodes=sorted(df["episode"].dropna().unique().tolist())
    return Split(train_ids,val_ids,test_ids,"grouped_run_holdout",episodes,episodes,episodes)

def _select(df,run_ids): return df[df.run_id.isin(run_ids)].copy()

class WindowDataset(torch.utils.data.Dataset):
    def __init__(self,df,scaler,history=32,stride=8):
        self.df=df.sort_values(["run_id","node_id","episode","t_rel"]).reset_index(drop=True)
        self.x=scaler.transform(self.df); self.history=history; self.samples=[]
        for _,g in self.df.groupby(["run_id","node_id","episode"],sort=False):
            pos=g.index.to_numpy()
            if len(pos)<history: continue
            for end in range(history-1,len(pos),stride):
                self.samples.append((pos[end-history+1:end+1],pos[end]))
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        wp,abspos=self.samples[i]; row=self.df.iloc[abspos]
        return {"x":torch.from_numpy(self.x[wp]),"stage":torch.tensor(int(row.stage)),
                "attack_label":torch.tensor(int(row.attack_label)),
                "next_stage":torch.tensor(int(row.next_stage_target)),"event_observed":torch.tensor(float(row.event_observed),dtype=torch.float32),
                "sojourn":torch.tensor(float(row.sojourn_target),dtype=torch.float32),"run_id":str(row.run_id),
                "node_id":str(row.node_id),"episode":int(row.episode),"timestamp":str(row.timestamp),"t_rel":torch.tensor(float(row.t_rel))}

def make_datasets(df,history=32,stride=8,seed=42):
    df=validate_1ce_schema(df)
    # Exclude transition rows (T) from state modeling; retain raw T count for audit.
    usable=df[df.stage.notna()].copy()
    usable["stage"]=usable["stage"].astype(int)
    usable=add_targets(usable)
    split=split_dataframe(usable,seed)
    if split.mode.startswith("temporal_episode"):
        train_df=usable[usable.episode.isin(split.train_episodes)].copy()
        val_df=usable[usable.episode.isin(split.val_episodes)].copy()
        test_df=usable[usable.episode.isin(split.test_episodes)].copy()
    else:
        train_df=_select(usable,split.train_ids); val_df=_select(usable,split.val_ids); test_df=_select(usable,split.test_ids)
    if min(len(train_df),len(val_df),len(test_df))==0: raise ValueError("Empty temporal partition")
    scaler=CausalScaler().fit(train_df)
    return {"train":WindowDataset(train_df,scaler,history,stride),"val":WindowDataset(val_df,scaler,history,stride),"test":WindowDataset(test_df,scaler,history,stride)},scaler,split,usable
