import numpy as np
from intelligence.markov import MarkovStageModel

def test_markov_matrix_is_row_stochastic_and_next_posterior_normalized():
    model = MarkovStageModel(n_states=5, alpha=1.0).fit([0,0,1,1,2,2,3,4,4,0])
    assert model.transition_matrix.shape == (5,5)
    assert np.allclose(model.transition_matrix.sum(axis=1), 1.0)
    p = np.array([0.1,0.2,0.3,0.2,0.2])
    nxt = p @ model.transition_matrix
    assert np.isclose(nxt.sum(), 1.0)
    assert np.all(nxt >= 0)

def test_markov_known_state_uses_learned_transition_row():
    model = MarkovStageModel(n_states=5, alpha=0.0).fit([0,0,0,1,1,2])
    assert np.allclose(model.predict_next_proba([0])[0], model.transition_matrix[0])

def test_active_api_next_stage_is_markov_posterior():
    import pandas as pd
    from fastapi.testclient import TestClient
    from api.app import app, FEATURES
    with TestClient(app) as client:
        history = pd.read_csv('data/raw/dataset_all.csv', nrows=16)[FEATURES].astype(float).to_dict('records')
        response = client.post('/predict', json={'history': history, 'node_id': 'MARKOV-TEST', 'stage_elapsed_seconds': 0})
        assert response.status_code == 200, response.text
        body = response.json()
        matrix = client.get('/markov').json()['transition_matrix']
        expected = (np.asarray(body['stage_probabilities']) @ np.asarray(matrix)).tolist()
        assert np.allclose(body['markov_next_stage_probabilities'], expected)
        assert np.isclose(sum(body['markov_next_stage_probabilities']), 1.0)
        assert body['predicted_next_stage'] == body['markov_next_stage']
