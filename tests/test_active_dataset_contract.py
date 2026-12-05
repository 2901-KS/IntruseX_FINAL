from pathlib import Path
from scripts.validate_active_dataset import validate
from data.schema import FEATURES

ROOT = Path(__file__).resolve().parents[1]

def test_only_authoritative_dataset_and_exact_ten_feature_contract():
    result = validate(ROOT / "data" / "raw" / "dataset_all.csv")
    assert result["status"] == "passed"
    assert result["rows"] == 92631
    assert result["feature_count"] == 10
    assert result["features"] == ["NFD", "DSPI", "FTER", "SRLD", "IDTI", "MSB", "MLTD", "FSMI", "CFDI", "CDDI"]
    assert FEATURES == result["features"]
