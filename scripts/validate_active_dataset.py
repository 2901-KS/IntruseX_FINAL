#!/usr/bin/env python3
"""Validate the sole authoritative dataset and exact active 10-feature contract."""
from pathlib import Path
import argparse, hashlib, json, sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.schema import FEATURES, validate_1ce_schema
EXPECTED_SHA256 = "f262e75219d180198260009cfc2d2fe2cf2d8b74cd8a4717e5fa4675429a75de"
DEFAULT_DATA = ROOT / "data" / "raw" / "dataset_all.csv"

def validate(path: Path) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Dataset hash mismatch: expected {EXPECTED_SHA256}, got {digest}")
    df = pd.read_csv(path, low_memory=False)
    validate_1ce_schema(df)
    if len(df) != 92631:
        raise ValueError(f"Expected 92,631 rows in authoritative dataset, got {len(df)}")
    return {
        "status": "passed",
        "dataset": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "sha256": digest,
        "rows": len(df),
        "columns": len(df.columns),
        "features": list(FEATURES),
        "feature_count": len(FEATURES),
        "runs": sorted(pd.to_numeric(df.run_id, errors="coerce").dropna().astype(int).unique().tolist()),
        "dataset_is_sole_authoritative_source": True,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = ap.parse_args()
    result = validate(args.data)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
