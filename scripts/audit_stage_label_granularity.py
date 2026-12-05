"""Audit whether stage labels and ten-feature observations share the same granularity.

Uses only data/raw/dataset_all.csv and the canonical ten features. It does not
modify labels, train the production model, or use held-out data for selection.
"""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from data.schema import FEATURES
DATA = ROOT / "data/raw/dataset_all.csv"
OUT = ROOT / "reports/stage_label_granularity_audit.json"

def main():
    df = pd.read_csv(DATA, low_memory=False)
    missing = sorted(set(FEATURES) - set(df.columns))
    if missing:
        raise ValueError(f"Missing canonical features: {missing}")
    s1 = df[df.stage.astype(str).eq("S1")].copy()
    key = ["run_id", "episode", "t_rel"]
    per_node = s1.groupby(["node_id", "node_role"], dropna=False).agg(
        rows=("stage", "size"), attack_label_positive_rate=("attack_label", "mean")
    ).reset_index().to_dict(orient="records")
    timestamp = s1.groupby(key).agg(
        node_count=("node_id", "nunique"),
        stage_labels=("stage", "nunique"),
        attack_nodes=("attack_label", "sum"),
        positive_nodes=("attack_label", lambda x: int((x == 1).sum())),
        roles=("node_role", lambda x: ",".join(sorted(set(map(str, x)))))
    )
    all_stage = df.groupby(key).agg(
        node_count=("node_id", "nunique"),
        stage_labels=("stage", "nunique"),
        stage=("stage", "first")
    )
    stage_label_counts = df.groupby(["node_id", "stage"]).size().unstack(fill_value=0)
    network_stage_agreement = pd.crosstab(df.stage, df.network_stage, normalize="index").round(6)
    result = {
        "dataset": "data/raw/dataset_all.csv",
        "features": FEATURES,
        "stage_label_semantics": "The stage field is shared across node observations at a timestamp; it represents the network stage.",
        "s1_rows": int(len(s1)),
        "s1_node_role_attack_label": per_node,
        "s1_timestamp_groups": int(len(timestamp)),
        "s1_timestamp_node_count_distribution": {str(k): int(v) for k, v in timestamp.node_count.value_counts().items()},
        "s1_timestamp_attack_node_count_distribution": {str(k): int(v) for k, v in timestamp.positive_nodes.value_counts().items()},
        "same_timestamp_stage_label_consistency": float((all_stage.stage_labels == 1).mean()),
        "same_timestamp_node_count_distribution_all_stages": {str(k): int(v) for k, v in all_stage.node_count.value_counts().items()},
        "per_node_stage_counts": stage_label_counts.to_dict(),
        "stage_vs_network_stage_row_normalized": network_stage_agreement.to_dict(),
        "interpretation": [
            "S1 is a network-level label repeated across node-level feature records.",
            "In S1, node G is role=attacker and attack_label=1, while H and I are role=honest and attack_label=0.",
            "A per-node model trained to predict a network-wide stage from each individual node's ten features is therefore given contradictory local evidence for honest nodes during an attack stage.",
            "This granularity mismatch is a strong candidate explanation for S1-to-S0 confusion; it does not prove that feature separability is the only cause.",
            "Do not use node_role or attack_label as model inputs: they are audit metadata / labels, not members of the ten-feature signature."
        ],
        "recommended_direction": "Evaluate centralized timestamp-level aggregation of the same ten features across nodes; keep the production per-node model unchanged until a grouped-run held-out evaluation justifies replacement."
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
