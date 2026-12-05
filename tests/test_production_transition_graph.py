import json
from pathlib import Path
import numpy as np
from intelligence.sessions import SessionManager

def test_production_graph_rejects_arbitrary_jump():
    root=Path(__file__).resolve().parents[1]
    graph=json.loads((root/"artifacts/1ce/markov_model.json").read_text())
    allowed=[tuple(x) for x in graph["allowed_transitions"]]
    assert len(allowed) == 16
    assert (0,4) not in allowed
    assert (4,1) not in allowed
    manager=SessionManager(allowed_transitions=allowed)
    manager.observe("prod","G",0,0,0,np.zeros(10),attack_probability=0.05)
    result=manager.observe("prod","G",4,1,1,np.ones(10)*0.01,attack_probability=0.95)
    assert result["transition_history"][-1]["valid"] is False
    assert "UNSUPPORTED_STAGE_TRANSITION:S0->S4" in result["anomaly_flags"]

def test_explicit_empty_graph_does_not_fall_back_to_defaults():
    manager=SessionManager(allowed_transitions=[])
    manager.observe("prod","G",0,0,0,np.zeros(10))
    result=manager.observe("prod","G",0,1,1,np.zeros(10))
    assert result["transition_history"][-1]["valid"] is False
