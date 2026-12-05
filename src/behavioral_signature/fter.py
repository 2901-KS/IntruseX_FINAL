FEATURE_NAME = "FTER"

def validate_column(df):
    if FEATURE_NAME not in df.columns:
        raise ValueError(f"Missing {FEATURE_NAME}")
    return df[FEATURE_NAME]
