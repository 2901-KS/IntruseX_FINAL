"""Cluster bootstrap uncertainty for pooled stage predictions.

Input is emitted by evaluate_network_pooled_stage.py. Resamples run/episode
clusters (not individual overlapping windows) to preserve within-cluster dependence.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

def summarize(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=[0,1,2,3,4], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "S1_recall": float(recall_score(y, p, labels=[0,1,2,3,4], average=None, zero_division=0)[1]),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--predictions", default="reports/network_pooled_test_predictions.csv")
    ap.add_argument("--output", default="reports/network_pooled_cluster_bootstrap.json")
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a=ap.parse_args()
    df=pd.read_csv(a.predictions)
    required={"cluster","y_true","y_pred"}
    if not required.issubset(df.columns): raise ValueError(f"Need columns {sorted(required)}")
    if df.empty or df.cluster.nunique()<2: raise ValueError("At least two non-empty run/episode clusters are required")
    clusters=[g for _,g in df.groupby("cluster",sort=True)]
    y=df.y_true.to_numpy(int); p=df.y_pred.to_numpy(int)
    point=summarize(y,p)
    rng=np.random.default_rng(a.seed)
    draws={k:[] for k in point}
    for _ in range(a.replicates):
        chosen=rng.integers(0,len(clusters),size=len(clusters))
        sample=pd.concat([clusters[i] for i in chosen],ignore_index=True)
        m=summarize(sample.y_true.to_numpy(int),sample.y_pred.to_numpy(int))
        for k,v in m.items(): draws[k].append(v)
    ci={k:{"lower_95":float(np.quantile(v,.025)),"upper_95":float(np.quantile(v,.975))}
        for k,v in draws.items()}
    result={"method":"nonparametric cluster bootstrap; resample run/episode clusters with replacement",
      "cluster_count":len(clusters),"window_count":len(df),"replicates":a.replicates,
      "seed":a.seed,"point_estimates":point,"confidence_intervals_95":ci,
      "caveats":["Only two runs (8 and 9) are represented; episode clusters are nested within runs.",
      "This interval quantifies variation across observed run/episode clusters, not across independently sampled networks.",
      "With few clusters, percentile intervals can be unstable; interpret as exploratory uncertainty, not population-level guarantees."]}
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
