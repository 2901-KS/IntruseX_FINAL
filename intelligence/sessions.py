from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import uuid, numpy as np

STAGE_NAMES={0:"S0",1:"S1",2:"S2",3:"S3",4:"S4"}
# Empirically supported forward progression plus recovery to S0. A learned matrix
# can further restrict/annotate transitions at runtime.
DEFAULT_ALLOWED={(0,0),(0,1),(1,1),(1,2),(1,0),(2,2),(2,3),(2,1),(2,0),
                 (3,3),(3,4),(3,2),(3,0),(4,4),(4,3),(4,0)}

@dataclass
class Session:
    session_id:str; stream_key:str; node_id:str; start_time:Any; last_time:Any; last_stage:int
    stages:list[int]=field(default_factory=list); vectors:list[np.ndarray]=field(default_factory=list)
    confidence_history:list[float]=field(default_factory=list); attack_probability_history:list[float]=field(default_factory=list)
    mbd_history:list[float]=field(default_factory=list); risk_history:list[float]=field(default_factory=list)
    low_rate_history:list[float]=field(default_factory=list); transition_history:list[dict]=field(default_factory=list)
    anomaly_flags:list[str]=field(default_factory=list); active:bool=True

class SessionManager:
    def __init__(self,max_gap_seconds=120.0,similarity_threshold=4.0,allowed_transitions=None):
        self.max_gap_seconds=max_gap_seconds; self.similarity_threshold=similarity_threshold
        self.allowed_transitions=set(DEFAULT_ALLOWED if allowed_transitions is None else allowed_transitions)
        self.sessions={}; self.active={}; self.counter=0
    def _time(self,x):
        try:return float(x)
        except Exception:
            import pandas as pd
            return float(pd.Timestamp(x).timestamp())
    def _new(self,key,node,stage,t,vec,**kw):
        self.counter+=1
        s=Session(f"{key}::session-{self.counter:04d}-{uuid.uuid4().hex[:6]}",key,node,t,t,int(stage),
                  [int(stage)],[np.asarray(vec,dtype=np.float32).copy()])
        self.sessions[s.session_id]=s; self.active[key]=s.session_id; self._update(s,**kw); return s
    def _update(self,s,attack_probability=0,confidence=0,mbd=0,risk=0,low_rate_evidence=0):
        s.confidence_history.append(float(confidence)); s.attack_probability_history.append(float(attack_probability))
        s.mbd_history.append(float(mbd)); s.risk_history.append(float(risk)); s.low_rate_history.append(float(low_rate_evidence))
    def observe(self,sid,node_id,stage,timestamp,poll_index,vector,attack_probability=0,confidence=0,mbd=0,risk=0,low_rate_evidence=0):
        # Node is always part of the key; explicit stream/session ids cannot merge devices.
        key=f"{node_id}::{sid or 'default'}"; stage=int(stage)
        if stage not in STAGE_NAMES: raise ValueError(f"Unknown stage id: {stage}")
        t=self._time(timestamp); aid=self.active.get(key); cur=self.sessions.get(aid)
        if cur is None or not cur.active:
            return self._view(self._new(key,node_id,stage,timestamp,vector,attack_probability=attack_probability,
              confidence=confidence,mbd=mbd,risk=risk,low_rate_evidence=low_rate_evidence))
        gap=t-self._time(cur.last_time); vec=np.asarray(vector,dtype=np.float32)
        dist=float(np.linalg.norm(vec-cur.vectors[-1])/max(1,np.sqrt(len(vec))))
        if gap<0 or gap>self.max_gap_seconds or dist>self.similarity_threshold:
            cur.active=False
            return self._view(self._new(key,node_id,stage,timestamp,vector,attack_probability=attack_probability,
              confidence=confidence,mbd=mbd,risk=risk,low_rate_evidence=low_rate_evidence))
        prev=cur.last_stage; valid=(prev,stage) in self.allowed_transitions
        # Recovery/deactivation is explicit: transition to S0 must coincide with low attack probability.
        recovery=(stage==0 and float(attack_probability)<0.5)
        if stage==0 and not recovery: valid=False
        cur.transition_history.append({"from":prev,"to":stage,"valid":bool(valid),"recovery":bool(recovery),
                                       "poll_index":poll_index})
        if not valid: cur.anomaly_flags.append(f"UNSUPPORTED_STAGE_TRANSITION:S{prev}->S{stage}")
        if recovery: cur.active=False
        cur.stages.append(stage); cur.vectors.append(vec.copy()); cur.last_stage=stage; cur.last_time=timestamp
        self._update(cur,attack_probability,confidence,mbd,risk,low_rate_evidence)
        return self._view(cur)
    def _view(self,s):
        return {"session_id":s.session_id,"node_id":s.node_id,"stream_key":s.stream_key,"start_time":s.start_time,
          "last_time":s.last_time,"episode_length":len(s.stages),"stage_sequence":[STAGE_NAMES[x] for x in s.stages],
          "stage_sequence_ids":list(s.stages),"behavioral_signature_dimension":10,
          "confidence_history":s.confidence_history[-20:],"attack_probability_history":s.attack_probability_history[-20:],
          "mbd_history":s.mbd_history[-20:],"low_rate_evidence_history":s.low_rate_history[-20:],
          "risk_history":s.risk_history[-20:],"transition_history":s.transition_history[-20:],
          "anomaly_flags":s.anomaly_flags[-20:],"active":s.active}
    def snapshot(self):return {"active_sessions":sum(s.active for s in self.sessions.values()),"total_sessions":len(self.sessions)}
    def get_session(self,sid):return self._view(self.sessions[sid]) if sid in self.sessions else None
