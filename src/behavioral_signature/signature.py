
from .registry import FEATURES
def from_dataframe(df):
    missing=[c for c in FEATURES if c not in df.columns]
    if missing: raise ValueError(f"Missing Behavioral Signature columns: {missing}")
    return df[FEATURES].copy()
