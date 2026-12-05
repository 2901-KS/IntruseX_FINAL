import numpy as np
from intelligence.sessions import SessionManager

def test_sessions_are_isolated_by_node_even_with_same_stream_id():
    m=SessionManager()
    a=m.observe("same","G",1,0,0,np.zeros(10))
    b=m.observe("same","H",1,0,0,np.zeros(10))
    assert a["session_id"] != b["session_id"]
    assert m.snapshot()["active_sessions"] == 2

def test_unsupported_transition_is_flagged():
    m=SessionManager(allowed_transitions={(0,0),(0,1),(1,1)})
    m.observe("stream","G",0,0,0,np.zeros(10),attack_probability=0.1)
    s=m.observe("stream","G",4,1,1,np.ones(10)*0.01,attack_probability=0.99)
    assert s["transition_history"][-1]["valid"] is False
    assert "UNSUPPORTED_STAGE_TRANSITION:S0->S4" in s["anomaly_flags"]

def test_recovery_to_normal_deactivates_session():
    m=SessionManager(allowed_transitions={(1,1),(1,0)})
    m.observe("stream","G",1,0,0,np.zeros(10),attack_probability=0.9)
    s=m.observe("stream","G",0,1,1,np.zeros(10),attack_probability=0.1)
    assert s["transition_history"][-1]["recovery"] is True
    assert s["active"] is False

def test_persona_registry_tracks_model_stage_posterior():
    from intelligence.persona import PersonaRegistry
    registry = PersonaRegistry()
    item = registry.observe('G', 3, [0, 0, 0, 1, 0], .8, 72.0)
    assert item['persona'] == 'selective_or_structured_dropping'
    assert item['stage'] == 'S3'
    assert registry.snapshot()['G']['observations'] == 1

def test_trust_manager_is_bounded_and_updates_from_evidence():
    from intelligence.trust import TrustManager
    manager = TrustManager(initial_trust=.8)
    first = manager.observe('G', .95, .1, .7, True)
    second = manager.observe('G', .95, .1, .7, True)
    assert 0 <= second['trust_score'] <= 1
    assert second['trust_score'] < first['trust_score']
    assert second['observations'] == 2
