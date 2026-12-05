import os,sys
sys.path.insert(0,os.path.dirname(os.path.dirname(__file__)))
from fastapi.testclient import TestClient
from api.app import app, FEATURES

with TestClient(app) as client:
    assert client.get('/health').status_code == 200
    assert client.get('/ready').status_code == 200
    assert client.get('/model').status_code == 200
    dashboard = client.get('/dashboard')
    assert dashboard.status_code == 200
    assert "for(let i=0;i<16;i++)addRow()" in dashboard.text
    assert "history:history" in dashboard.text
    assert "stage_elapsed_seconds:Number(document.getElementById('stageElapsed').value)" in dashboard.text
    assert "Fill every feature in every chronological row" in dashboard.text
    assert "Enter one chronological observation" not in dashboard.text
    request = {'node_id': 'G', 'history': [{name: 0.1 for name in FEATURES} for _ in range(16)], 'stage_elapsed_seconds': 12.0}
    response = client.post('/predict', json=request)
    assert response.status_code == 200, response.text
    assert len(response.json()['stage_probabilities']) == 5
    assert len(response.json()['next_stage_probabilities']) == 5
    assert 0.0 <= response.json()['uncertainty'] <= 1.0
    assert response.json()['explanation']
    assert response.json()['risk_explanation']
    assert client.post('/feedback', json={'node_id':'G','prediction_correct':True}).status_code == 200
    assert response.json()['next_stage_explanation']
    short = {'node_id': 'G', 'history': [request['history'][0]] * 15, 'stage_elapsed_seconds': 0.0}
    assert client.post('/predict', json=short).status_code == 422
    missing_age = {'node_id': 'G', 'history': request['history']}
    assert client.post('/predict', json=missing_age).status_code == 422
    bad = {'node_id': 'G', 'history': [{**request['history'][0], 'CFSI': 1.0}] * 16, 'stage_elapsed_seconds': 0.0}
    assert client.post('/predict', json=bad).status_code == 422
print('API smoke tests passed')
