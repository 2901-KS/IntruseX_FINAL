"""Authoritative 1ce preprocessing entry point."""
from .dataset import CausalScaler
from .schema import FEATURES

def build_scaler(train_df):
    scaler=CausalScaler().fit(train_df)
    assert scaler.columns==FEATURES and len(FEATURES)==10
    return scaler
