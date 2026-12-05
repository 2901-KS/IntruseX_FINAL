import numpy as np
STAGE_SEVERITY={0:0.0,1:25.0,2:50.0,3:75.0,4:100.0}
def risk_score(attack_probability,stage,stage_confidence,persistence,mbd,next_stage_probability,low_rate_evidence,uncertainty):
    uncertainty=float(np.clip(uncertainty,0,1))
    s=100*(0.35*attack_probability+0.20*(STAGE_SEVERITY[int(stage)]/100)+0.12*stage_confidence+
      0.10*persistence+0.08*mbd+0.08*next_stage_probability+0.04*low_rate_evidence+0.03*(1-uncertainty))
    level="LOW" if s<30 else "MEDIUM" if s<60 else "HIGH" if s<80 else "CRITICAL"
    return float(np.clip(s,0,100)),level

class AdaptiveThresholdManager:
    """Bounded reliability-aware threshold; avoids unbounded alert suppression."""
    def __init__(self,fixed=0.5,min_threshold=0.35,max_threshold=0.75,learning_rate=0.08):
        self.fixed=float(fixed); self.minimum=min_threshold; self.maximum=max_threshold
        self.learning_rate=learning_rate; self.reliability={}
    def update_reliability(self,node_id,observed_reliability):
        old=self.reliability.get(node_id,0.5)
        self.reliability[node_id]=(1-self.learning_rate)*old+self.learning_rate*float(np.clip(observed_reliability,0,1))
    def threshold(self,stage=0,confidence=1.0,node_id="default",drift=0.0):
        rel=self.reliability.get(node_id,0.5)
        # Higher historical reliability permits a modestly higher threshold;
        # drift lowers it conservatively. Bounds are hard constraints.
        value=self.fixed+0.08*(rel-0.5)-0.05*float(np.clip(drift,0,1))
        return float(np.clip(value,self.minimum,self.maximum))
