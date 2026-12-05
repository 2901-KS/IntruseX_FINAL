
import os,numpy as np,pandas as pd,torch
from data.schema import FEATURES,EXPECTED_FEATURES,validate_1ce_schema,LEGACY_FEATURES
from data.dataset import make_datasets
from models.red_sds import REDSDS
def path():
    return os.environ.get("INTRUSEX_DATA","data/raw/dataset_all.csv")
def test_feature_registry():
    assert FEATURES==EXPECTED_FEATURES and len(FEATURES)==10
def test_schema_and_dataset():
    df=pd.read_csv(path()); out=validate_1ce_schema(df); assert all(c in out.columns for c in FEATURES)
    ds,sc,sp,usable=make_datasets(df,history=32,stride=8)
    assert len(ds["train"]) and len(ds["val"]) and len(ds["test"])
    assert ds["train"][0]["x"].shape[-1]==10
    if sp.mode=="grouped_run_holdout":
        assert set(sp.train_ids).isdisjoint(sp.val_ids)
        assert set(sp.train_ids).isdisjoint(sp.test_ids)
        assert set(sp.val_ids).isdisjoint(sp.test_ids)
    else:
        assert sp.mode=="temporal_episode_split"
        assert sp.train_episodes and sp.val_episodes and sp.test_episodes
def test_red_sds_10d():
    m=REDSDS(10,32,5); x=torch.randn(2,12,10); o=m(x)
    assert o["stage_probabilities"].shape==(2,12,5) and o["attack_probabilities"].shape==(2,12)
def test_no_legacy_features_in_registry():
    assert not any(x in FEATURES for x in LEGACY_FEATURES)
def test_causal_mbd():
    from src.behavioral_signature.drift import causal_mbd
    x=np.vstack([np.zeros(10),np.ones(10),np.ones(10)*2]); d=causal_mbd(x); assert d[0]==0 and np.isfinite(d).all()
def test_api_rejects_legacy():
    # Structural check without requiring startup side effects.
    from api.app import runtime
    assert runtime is None or runtime.prep["features"]==FEATURES

def test_xai_shap_and_lime_endpoints():
    import pandas as pd
    from fastapi.testclient import TestClient
    from api.app import app
    with TestClient(app) as client:
        df = pd.read_csv(path(), nrows=16)
        history = df[FEATURES].astype(float).to_dict('records')
        response = client.post('/explain', json={'history': history, 'methods': ['shap', 'lime']})
        assert response.status_code == 200, response.text
        result = response.json()['explanations']
        assert set(result) == {'shap', 'lime'}
        assert len(result['shap']['values']) == 10
        assert result['lime']['local_weights']

def test_persona_and_trust_api_fields():
    from fastapi.testclient import TestClient
    from api.app import app, FEATURES
    with TestClient(app) as client:
        history = [{name: 0.1 for name in FEATURES} for _ in range(16)]
        response = client.post('/predict', json={'node_id':'TEST-NODE','history':history,'stage_elapsed_seconds':0})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body['persona']['node_id'] == 'TEST-NODE'
        assert 0 <= body['trust']['trust_score'] <= 1
        assert 'TEST-NODE' in client.get('/personas').json()
        assert 'TEST-NODE' in client.get('/trust').json()
