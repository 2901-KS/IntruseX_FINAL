from dataclasses import dataclass
from typing import List
import pandas as pd

FEATURES = [
    "CFSI", "FTER", "DSPI", "SRLD", "IDTI", "MSB", "BMC",
    "RFBI", "CSP", "BCPE", "SRH", "TEP", "FRM", "MLTD",
]
STAGES = [0, 1, 2, 3, 4]
STAGE_NAMES = {
    0: "NF", 1: "RA", 2: "SS", 3: "IB", 4: "DB",
}
STAGE_LABELS = {
    0: "S0 Normal / No Fault",
    1: "S1 Route Attraction",
    2: "S2 Stealth Suppression",
    3: "S3 Intermittent Blackhole",
    4: "S4 Dominant Blackhole",
}
META_COLUMNS = {
    "timestamp", "t_rel", "run_id", "node_id", "is_attacker", "net_stage",
    "stage_from", "t_in_stage", "episode", "n_pkts", "window_pure", "stage", "label"
}

@dataclass(frozen=True)
class DatasetSchema:
    feature_names: List[str]
    dimension: int

    @property
    def runtime_columns(self):
        return list(self.feature_names)

def inspect_schema(df: pd.DataFrame) -> DatasetSchema:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Ryu LRBH schema mismatch. Missing features: {missing}")
    return DatasetSchema(list(FEATURES), len(FEATURES))

def runtime_columns(df: pd.DataFrame | None = None) -> List[str]:
    if df is not None:
        inspect_schema(df)
    return list(FEATURES)

def validate_ryu_schema(df: pd.DataFrame) -> None:
    inspect_schema(df)
    required_meta = {"run_id", "node_id", "t_rel"}
    # New dataset uses network_stage/node_stage; convert compatible stage view below
    missing = sorted(required_meta - set(df.columns))
    if missing:
        raise ValueError(f"Ryu collector metadata missing: {missing}")
    extra_removed = [c for c in df.columns if c.startswith("W") or c == "path_ratio"]
    if extra_removed:
        raise ValueError(f"Edge/path features are not part of the Ryu LRBH pipeline: {extra_removed}")
    stage_col = "network_stage" if "network_stage" in df.columns else "stage"
    if stage_col not in df.columns:
        raise ValueError("Missing stage column: expected network_stage or stage")

    # Normalize human-readable Ryu stage labels (S0-S4) into model labels (0-4).
    # This happens at the input boundary so all downstream modules receive
    # consistent numeric labels.
    stage_map = {"S0": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 4}

    if "network_stage" in df.columns:
        df["network_stage"] = df["network_stage"].replace(stage_map)

    if "stage" in df.columns:
        df["stage"] = df["stage"].replace(stage_map)

    # Backward compatibility: downstream modules/tests expect a canonical stage column.
    if "stage" not in df.columns and "network_stage" in df.columns:
        df["stage"] = df["network_stage"]

    # Remove transition-only windows. "T" denotes a boundary window where
    # the 8-second observation contains a stage change; it is not a RED-SDS regime.
    # Training labels must contain only S0-S4 (0-4).
    df.dropna(subset=["stage"], inplace=True)
    df["stage"] = pd.to_numeric(df["stage"], errors="coerce")
    df.dropna(subset=["stage"], inplace=True)
    df["stage"] = df["stage"].astype(int)

    bad = sorted(set(df["stage"].unique()) - set(STAGES))
    if bad:
        raise ValueError(f"Unexpected stage values in Ryu CSV: {bad}; expected S0-S4.")
