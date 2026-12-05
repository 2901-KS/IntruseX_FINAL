"""Ryu-native contextual risk scoring.

The runtime uses behavioural-feature proxies, not reconstructed QDR/entropy/edge
weights. Keep the names explicit so API explanations do not overclaim what was
actually measured by the frozen Ryu controller.
"""
import numpy as np

STAGE_SEVERITY={0:0.0,1:25.0,2:50.0,3:75.0,4:100.0}

def risk_score(stage, cfsi_degradation=0.0, fter_degradation=0.0, rfbi_deviation=0.0, next_stage=0, confidence=1.0):
    """Return risk using CFSI/FTER/RFBI behavioural evidence.

    These are deliberately named after the actual 14-feature Ryu schema. They are
    contextual proxies and should not be described as independently reconstructed
    QDR, entropy, or physical edge-weight quantities.
    """
    score=STAGE_SEVERITY[int(stage)]
    score += 15.0*float(np.clip(fter_degradation,0,1))
    score += 15.0*float(np.clip(cfsi_degradation,0,1))
    score += 20.0*float(np.clip(rfbi_deviation,0,1))
    if int(next_stage) in (2,3,4): score += 15.0
    score*=float(np.clip(confidence,0,1))
    level="LOW" if score<30 else "MEDIUM" if score<60 else "HIGH" if score<80 else "CRITICAL"
    return float(np.clip(score,0,100)),level

class AdaptiveThresholdManager:
    def __init__(self,base=55.0): self.base=base
    def threshold(self,trust_score,stage,confidence):
        v=self.base + 15*float(np.clip(trust_score,0,1)) - 5*int(stage) - 10*float(np.clip(confidence,0,1))
        return float(np.clip(v,20,90))
