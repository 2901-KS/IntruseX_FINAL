
from dataclasses import dataclass
from typing import List
import pandas as pd
import numpy as np

EXPECTED_FEATURES = ['NFD', 'DSPI', 'FTER', 'SRLD', 'IDTI', 'MSB', 'MLTD', 'FSMI', 'CFDI', 'CDDI']
FEATURES = list(EXPECTED_FEATURES)
LEGACY_FEATURES = ["CFSI","BMC","RFBI","CSP","BCPE","SRH","TEP","FRM"]
STAGES = [0,1,2,3,4]
STAGE_NAMES = {0:"S0",1:"S1",2:"S2",3:"S3",4:"S4"}
STAGE_LABELS = {
  0:"S0 Normal / No Fault",
  1:"S1 Stealth / Isolated Dropping",
  2:"S2 Intermittent / Bursty Dropping",
  3:"S3 Selective / Structured Dropping",
  4:"S4 Persistent Structured Degradation",
}
META_COLUMNS = {
 "timestamp","t_rel","run_id","node_id","node_role","block_id","network_stage",
 "network_attack","stage_from","t_in_stage","episode","n_pkts","window_class",
 "coverage","window_majority_stage","share_S0","share_S1","share_S2","share_S3","share_S4",
 "n_flows","r_mal","stage","attack_label","IDTI_defined","SEL_defined"
}

@dataclass(frozen=True)
class DatasetSchema:
    feature_names: List[str]
    dimension: int

    @property
    def runtime_columns(self):
        return list(self.feature_names)

def assert_feature_registry():
    assert FEATURES == EXPECTED_FEATURES, "FEATURES registry drifted"
    assert len(FEATURES) == 10, f"Expected 10 features, got {len(FEATURES)}"
    assert len(set(FEATURES)) == 10, "Duplicate feature names"

def inspect_schema(df: pd.DataFrame) -> DatasetSchema:
    assert_feature_registry()
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required 1ce feature columns: {missing}")
    return DatasetSchema(list(FEATURES), 10)

def runtime_columns(df=None):
    if df is not None: inspect_schema(df)
    return list(FEATURES)

def canonicalize_stage(value):
    if pd.isna(value): return np.nan
    if isinstance(value, str):
        s=value.strip().upper()
        if s.startswith("S") and s[1:].isdigit(): return int(s[1:])
        if s=="T": return np.nan
    try:
        v=int(value)
        return v if v in STAGES else np.nan
    except Exception:
        return np.nan

def validate_1ce_schema(df: pd.DataFrame) -> pd.DataFrame:
    import numpy as np
    inspect_schema(df)
    required={"run_id","node_id","t_rel","stage","attack_label","episode"}
    missing=sorted(required-set(df.columns))
    if missing: raise ValueError(f"Missing required metadata/labels: {missing}")
    out=df.copy()
    out["stage_raw"]=out["stage"].astype(str)
    out["stage"]=out["stage"].map(canonicalize_stage)
    out["network_stage"]=pd.to_numeric(out["network_stage"],errors="coerce") if "network_stage" in out else np.nan
    if out["stage"].isna().any():
        # T is an intentional transition-boundary row and is excluded from canonical stage training.
        pass
    bad=sorted(set(pd.to_numeric(out["stage"],errors="coerce").dropna().astype(int))-set(STAGES))
    if bad: raise ValueError(f"Unexpected canonical stage values: {bad}")
    return out

# Backward-compatible name used by older imports, but now validates the 10-D schema.
validate_ryu_schema = validate_1ce_schema
assert_feature_registry()
