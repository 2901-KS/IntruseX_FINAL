"""Online behavioural persona registry derived only from model outputs.

Personas are descriptive operational states, not verified identities or node roles.
"""
from __future__ import annotations
from collections import defaultdict, deque
import threading

PERSONA_BY_STAGE = {
    0: "baseline_forwarding",
    1: "stealth_or_isolated_dropping",
    2: "intermittent_or_bursty_dropping",
    3: "selective_or_structured_dropping",
    4: "persistent_structured_degradation",
}

class PersonaRegistry:
    def __init__(self, history_size: int = 50):
        self._history_size = int(history_size)
        self._records = {}
        self._lock = threading.RLock()

    def observe(self, node_id, stage, stage_probabilities, attack_probability, risk_score):
        node = str(node_id)
        probs = [float(x) for x in stage_probabilities]
        if len(probs) != 5:
            raise ValueError("PersonaRegistry requires a five-state posterior")
        stage = int(stage)
        if stage not in PERSONA_BY_STAGE:
            raise ValueError("Unknown lifecycle stage")
        with self._lock:
            rec = self._records.setdefault(node, {"observations": 0, "history": deque(maxlen=self._history_size)})
            rec["observations"] += 1
            rec["stage"] = stage
            rec["persona"] = PERSONA_BY_STAGE[stage]
            rec["stage_probabilities"] = probs
            rec["attack_probability"] = float(attack_probability)
            rec["risk_score"] = float(risk_score)
            rec["history"].append({"stage": stage, "attack_probability": float(attack_probability), "risk_score": float(risk_score)})
            return self._view(node, rec)

    def _view(self, node, rec):
        return {"node_id": node, "persona": rec["persona"], "stage": f"S{rec['stage']}",
                "stage_probabilities": list(rec["stage_probabilities"]),
                "attack_probability": rec["attack_probability"], "risk_score": rec["risk_score"],
                "observations": rec["observations"], "recent_history": list(rec["history"])}

    def snapshot(self):
        with self._lock:
            return {node: self._view(node, rec) for node, rec in self._records.items()}
