import numpy as np
import pandas as pd
import torch
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
from .schema import FEATURES, STAGES, validate_ryu_schema

@dataclass
class Split:
    train_ids: list
    val_ids: list
    test_ids: list
    mode: str

class CausalScaler:
    """StandardScaler fitted exclusively on training rows."""
    def __init__(self):
        self.scaler = StandardScaler()
        self.columns = list(FEATURES)
    def fit(self, df):
        self.scaler.fit(df[self.columns].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy())
        return self
    def transform(self, df):
        x = self.scaler.transform(df[self.columns].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy())
        return x.astype("float32")
    def state_dict(self):
        return {
            "feature_names": list(self.columns),
            "mean": self.scaler.mean_.tolist(),
            "scale": self.scaler.scale_.tolist(),
            "var": self.scaler.var_.tolist(),
            "n_samples_seen": int(self.scaler.n_samples_seen_),
        }


def add_targets(df):
    """Build next-regime and time-to-transition targets after T windows are removed.

    T is a transition/boundary observation, never a RED-SDS state.  For each
    observation, next_stage_target is the next distinct S0-S4 regime in the same
    run/node stream. sojourn_target is the elapsed time until that transition.
    """
    df = df.copy().sort_values(["run_id", "node_id", "t_rel"]).reset_index(drop=True)
    df["next_stage_target"] = -1
    df["sojourn_target"] = 0.0
    df["event_observed"] = 0
    for _, g in df.groupby(["run_id", "node_id"], sort=False):
        idx = g.index.to_numpy()
        stages = g["stage"].astype(int).to_numpy()
        times = g["t_rel"].astype(float).to_numpy()
        for k, ix in enumerate(idx):
            cur = stages[k]
            j = k + 1
            while j < len(stages) and stages[j] == cur:
                j += 1
            if j < len(stages):
                df.loc[ix, "next_stage_target"] = int(stages[j])
                df.loc[ix, "sojourn_target"] = max(float(times[j] - times[k]), 0.0)
                df.loc[ix, "event_observed"] = 1
    return df


def split_dataframe(df, seed=42):
    """Deterministic run-level split for the four final Ryu runs.

    Runs are never shared between train/validation/test.  With the current four-run
    dataset we use runs 1-2 for training, run 3 for validation, and run 4 for test.
    The seed is retained for API compatibility but does not alter the documented split.
    """
    runs = sorted(df["run_id"].dropna().unique().tolist(), key=lambda x: str(x))
    if len(runs) == 4 and all(str(r) in {"1", "2", "3", "4"} for r in runs):
        return Split([1, 2], [3], [4], "grouped_runs_fixed_4run")
    if len(runs) < 3:
        raise ValueError(f"At least 3 complete runs are required for a run-level train/val/test split; found {runs}")
    # Generic grouped fallback: one run test, one validation, remaining train.
    ordered = runs
    return Split(ordered[:-2], [ordered[-2]], [ordered[-1]], "grouped_runs_generic")


def _select(df, run_ids):
    return df[df.run_id.isin(run_ids)].copy()


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, df, scaler, history=32, stride=4):
        self.df = df.sort_values(["run_id", "node_id", "t_rel"]).reset_index(drop=True)
        self.x = scaler.transform(self.df)
        self.history = history
        self.samples = []
        for _, g in self.df.groupby(["run_id", "node_id"], sort=False):
            pos = g.index.to_numpy()
            if len(pos) < history:
                continue
            for end in range(history - 1, len(pos), stride):
                self.samples.append((pos[end-history+1:end+1], pos[end]))
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        wp, absolute = self.samples[i]
        row = self.df.iloc[absolute]
        return {
            "x": torch.from_numpy(self.x[wp]),
            "stage": torch.tensor(int(row.stage), dtype=torch.long),
            "next_stage": torch.tensor(int(row.next_stage_target), dtype=torch.long),
            "event_observed": torch.tensor(float(row.event_observed), dtype=torch.float32),
            "sojourn": torch.tensor(float(row.sojourn_target), dtype=torch.float32),
            "run_id": str(row.run_id), "node_id": str(row.node_id),
            "timestamp": str(row.timestamp), "t_rel": torch.tensor(float(row.t_rel)),
        }


def make_datasets(df, history=32, stride=4, seed=42):
    validate_ryu_schema(df)
    # validate_ryu_schema canonicalizes stage and removes T rows in-place.
    df = add_targets(df)
    split = split_dataframe(df, seed)
    train = _select(df, split.train_ids)
    val = _select(df, split.val_ids)
    test = _select(df, split.test_ids)
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("Run-level split produced an empty partition")
    scaler = CausalScaler().fit(train)
    return {
        "train": WindowDataset(train, scaler, history, stride),
        "val": WindowDataset(val, scaler, history, stride),
        "test": WindowDataset(test, scaler, history, stride),
    }, scaler, split
