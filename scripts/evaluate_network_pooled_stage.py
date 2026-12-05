"""Validation-selected centralized stage experiment; never changes production artifacts.

Aggregates the canonical ten standardized features across node observations at each
(run_id, episode, t_rel). Candidate aggregation and classifier are selected on run 7.
Runs 8-9 are evaluated once, after selection. Every eligible timestamp is evaluated
(stride=1); windows never cross run/episode boundaries.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    precision_recall_fscore_support, confusion_matrix)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.schema import FEATURES, STAGES
DATA = ROOT / "data/raw/dataset_all.csv"
ART = ROOT / "artifacts/1ce"
OUT = ROOT / "reports/network_pooled_stage_experiment.json"
HISTORY = 16


def _aggregate(raw: pd.DataFrame, prep: dict, attack_model):
    # The scaler/imputer are the frozen training-only preprocessing artifacts.
    x = prep["scaler"].transform(prep["imputer"].transform(raw[FEATURES]))
    z = pd.DataFrame(x, columns=FEATURES, index=raw.index)
    keys = ["run_id", "episode", "t_rel"]
    groups = raw.groupby(keys, sort=True).indices
    attack_prob = attack_model.predict_proba(x)[:, list(attack_model.classes_).index(1)]
    rows = []
    for key, positions in groups.items():
        pos = np.asarray(positions, dtype=int)
        block = x[pos]
        row = {"run_id": key[0], "episode": key[1], "t_rel": key[2],
               "stage_id": int(raw.iloc[pos].stage_id.mode().iloc[0])}
        # All candidates are ten-dimensional aggregations of the same ten inputs.
        row["mean"] = block.mean(axis=0)
        row["median"] = np.median(block, axis=0)
        row["max_abs"] = block[np.abs(block).argmax(axis=0), np.arange(len(FEATURES))]
        row["max"] = block.max(axis=0)
        row["min"] = block.min(axis=0)
        # Select one complete node signature using the frozen, ten-feature attack
        # detector. This is model-driven attacker-sensitive pooling, not metadata.
        chosen = pos[int(np.argmax(attack_prob[pos]))]
        row["attack_sensitive"] = x[chosen]
        rows.append(row)
    return rows


def _windows(rows, method):
    xs, ys, clusters = [], [], []
    frame = pd.DataFrame(rows).sort_values(["run_id", "episode", "t_rel"])
    for _, g in frame.groupby(["run_id", "episode"], sort=False):
        q = np.stack(g[method].to_numpy()).astype(np.float32, copy=False)
        labels = g.stage_id.to_numpy(dtype=int)
        if len(q) < HISTORY:
            continue
        # Build all causal windows in one vectorized operation.
        from numpy.lib.stride_tricks import sliding_window_view
        w = sliding_window_view(q, HISTORY, axis=0).transpose(0, 2, 1)
        last = w[:, -1, :]
        first = w[:, 0, :]
        feat = np.concatenate([last, w.mean(axis=1), w.std(axis=1),
                               last-first, (last-first)/(HISTORY-1)], axis=1)
        xs.append(feat)
        ys.append(labels[HISTORY-1:])
        clusters.extend([f"{g.run_id.iloc[0]}::{g.episode.iloc[0]}"] * len(labels[HISTORY-1:]))
    if not xs:
        return np.empty((0, 50), dtype=np.float32), np.empty((0,), dtype=int), np.asarray([], dtype=str)
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys), np.asarray(clusters, dtype=str)


def _metrics(y, pred):
    p, r, f, support = precision_recall_fscore_support(y, pred, labels=STAGES, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=STAGES, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "per_stage": {f"S{i}": {"precision": float(p[i]), "recall": float(r[i]),
            "f1": float(f[i]), "support": int(support[i])} for i in STAGES},
        "confusion_matrix": confusion_matrix(y, pred, labels=STAGES).tolist()}


def main():
    raw = pd.read_csv(DATA, low_memory=False)
    if list(FEATURES) != ["NFD", "DSPI", "FTER", "SRLD", "IDTI", "MSB", "MLTD", "FSMI", "CFDI", "CDDI"]:
        raise ValueError("Unexpected canonical feature contract")
    if set(FEATURES) - set(raw.columns):
        raise ValueError("Authoritative dataset does not satisfy the ten-feature contract")
    raw["stage_id"] = pd.to_numeric(raw.stage.astype(str).str.extract(r"([0-4])$")[0], errors="coerce")
    raw = raw[raw.stage_id.notna()].copy()
    raw.stage_id = raw.stage_id.astype(int)
    prep = joblib.load(ART / "preprocessing.joblib")
    if prep["features"] != FEATURES:
        raise ValueError("Preprocessing artifact does not use exactly the canonical features")
    attack_model = joblib.load(ART / "attack_detector.joblib")
    pooled_rows = _aggregate(raw, prep, attack_model)
    split = prep["split"]
    parts = {k: [r for r in pooled_rows if r["run_id"] in split[f"{k}_runs"]]
             for k in ("train", "validation", "test")}
    methods = ["mean", "median", "max_abs", "max", "min", "attack_sensitive"]
    models = {
        "ExtraTrees_balanced": ExtraTreesClassifier(n_estimators=48, max_depth=18, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=42),
        "RandomForest_balanced": RandomForestClassifier(n_estimators=48, max_depth=18, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42),
    }
    # Do not even materialize held-out test windows until validation selection is complete.
    cache = {m: {k: _windows(parts[k], m) for k in ("train", "validation")}
             for m in methods}
    candidates, fitted = [], {}
    for method in methods:
        xtr, ytr, _ = cache[method]["train"]
        xva, yva, _ = cache[method]["validation"]
        for model_name, prototype in models.items():
            model = prototype.__class__(**prototype.get_params())
            model.fit(xtr, ytr)
            pred = model.predict(xva)
            score = _metrics(yva, pred)
            item = {"aggregation": method, "classifier": model_name,
                    "validation": score}
            candidates.append(item)
            fitted[(method, model_name)] = model
    # Validation macro-F1 is primary; S1 recall breaks exact ties, then balanced acc.
    candidates.sort(key=lambda c: (c["validation"]["macro_f1"],
        c["validation"]["per_stage"]["S1"]["recall"],
        c["validation"]["balanced_accuracy"]), reverse=True)
    winner = candidates[0]
    model = fitted[(winner["aggregation"], winner["classifier"])]
    xte, yte, test_clusters = _windows(parts["test"], winner["aggregation"])
    test_pred = model.predict(xte)
    test_result = _metrics(yte, test_pred)
    pred_path = ROOT / "reports/network_pooled_test_predictions.csv"
    pd.DataFrame({"cluster": test_clusters, "y_true": yte, "y_pred": test_pred}).to_csv(pred_path, index=False)
    result = {
      "status": "exploratory_not_production",
      "dataset": "data/raw/dataset_all.csv", "features": list(FEATURES),
      "split": split,
      "window": {"history": HISTORY, "stride": 1,
                 "description": "all eligible timestamps; causal windows reset at each run/episode"},
      "aggregation_methods": methods,
      "attacker_sensitive_definition": "select the complete node signature with highest positive-class probability from the frozen training-built ten-feature attack detector; no node metadata is used",
      "candidate_classifiers": list(models),
      "rows": {k: {"network_timestamps": len(parts[k]),
                    "windows": int(len(cache["mean"][k][1])) if k != "test" else None} for k in parts},
      "selection": {"criterion": "validation macro-F1; tie-break S1 recall then balanced accuracy",
                    "winner": {"aggregation": winner["aggregation"],
                               "classifier": winner["classifier"],
                               "validation": winner["validation"]},
                    "all_candidates": candidates},
      "held_out_test_windows": int(len(yte)),
      "held_out_test_once": test_result,
      "cluster_bootstrap_predictions": str(pred_path.relative_to(ROOT)),
      "production_model_changed": False,
      "caveats": [
        "This is a centralized diagnostic experiment only; no pooled model is wired into the live API.",
        "The attacker-sensitive selector is learned from the training-built attack detector and uses only the ten canonical signature values.",
        "Test runs 8-9 are not used for aggregation/model selection and are scored once after the validation winner is fixed.",
        "Windows overlap at stride 1, so observations are temporally dependent; metrics are descriptive and should be supplemented with run/episode clustered uncertainty estimates.",
        "No node_role, attack_label, network_stage, run metadata, or other metadata is a model input."
      ]
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps({"selection": result["selection"]["winner"],
                      "test": test_result, "rows": result["rows"]}, indent=2))

if __name__ == "__main__":
    main()
