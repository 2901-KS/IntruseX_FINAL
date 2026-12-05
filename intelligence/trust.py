"""Bounded evidence-based node trust tracking.

This is a dynamic risk-derived trust indicator, not cryptographic identity trust.
It deliberately consumes model evidence, never dataset metadata or node labels.
"""
from __future__ import annotations
import threading
import numpy as np

class TrustManager:
    def __init__(self, initial_trust: float = 0.8, learning_rate: float = 0.12):
        self.initial_trust = float(np.clip(initial_trust, 0, 1))
        self.learning_rate = float(np.clip(learning_rate, 0.001, 1))
        self._records = {}
        self._lock = threading.RLock()

    def observe(self, node_id, attack_probability, uncertainty, drift, alert):
        node = str(node_id)
        ap = float(np.clip(attack_probability, 0, 1))
        unc = float(np.clip(uncertainty, 0, 1))
        dr = float(np.clip(drift, 0, 1))
        # Uncertainty tempers negative evidence rather than treating an uncertain
        # model output as proof of malicious behaviour.
        evidence = float(np.clip(1.0 - (0.65 * ap + 0.20 * dr + 0.15 * bool(alert)) * (1.0 - 0.5 * unc), 0, 1))
        with self._lock:
            rec = self._records.setdefault(node, {"trust_score": self.initial_trust, "observations": 0})
            old = rec["trust_score"]
            rec["trust_score"] = float(np.clip((1 - self.learning_rate) * old + self.learning_rate * evidence, 0, 1))
            rec["observations"] += 1
            rec.update({"last_evidence": evidence, "last_attack_probability": ap,
                        "last_uncertainty": unc, "last_drift": dr, "last_alert": bool(alert)})
            return self._view(node, rec)

    def _view(self, node, rec):
        score = rec["trust_score"]
        level = "HIGH" if score >= .75 else "MODERATE" if score >= .5 else "LOW"
        return {"node_id": node, "trust_score": score, "trust_level": level,
                "observations": rec["observations"], "last_evidence": rec["last_evidence"],
                "last_attack_probability": rec["last_attack_probability"],
                "last_uncertainty": rec["last_uncertainty"], "last_drift": rec["last_drift"],
                "last_alert": rec["last_alert"],
                "interpretation": "bounded model-evidence indicator; not verified identity or ground-truth trust"}

    def snapshot(self):
        with self._lock:
            return {node: self._view(node, rec) for node, rec in self._records.items()}
