
import os,threading,json
from typing import List,Dict,Optional,Any
import numpy as np,pandas as pd,torch,joblib
from fastapi import FastAPI,HTTPException,Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel,Field
from scipy.special import gamma
from data.schema import FEATURES,STAGE_LABELS,STAGE_NAMES,LEGACY_FEATURES
from models.red_sds import REDSDS
from intelligence.risk import risk_score,AdaptiveThresholdManager
from intelligence.sessions import SessionManager
from intelligence.persona import PersonaRegistry
from intelligence.trust import TrustManager
from models.stage_temporal import CausalStageDetector
from evaluation.attribution import top_features
from prometheus_client import Counter,Gauge,generate_latest,CONTENT_TYPE_LATEST
from src.behavioral_signature.drift import causal_mbd

DEVICE=torch.device(os.getenv("INTRUSEX_DEVICE","cpu")); CHECKPOINT=os.getenv("INTRUSEX_CHECKPOINT","artifacts/1ce/red_sds_1ce.pt"); SCALER=os.getenv("INTRUSEX_SCALER","artifacts/1ce/scaler_1ce.joblib")
app=FastAPI(title="IntruSex-BH 1ce Behavioral Signature API",version="3.0.0")
PREDICTIONS=Counter("intrusex_predictions_total","Total predictions"); ALERTS=Counter("intrusex_alerts_total","Total alerts")
CURRENT_STAGE=Gauge("intrusex_current_stage","Current stage",["node_id"]); CURRENT_RISK=Gauge("intrusex_current_risk_score","Current risk",["node_id"])
FEATURE_VALUE=Gauge("intrusex_feature_value","Behavioral Signature feature",["node_id","feature"])

class PredictRequest(BaseModel):
    history:List[Dict[str,Any]]=Field(...,min_length=16); node_id:str="G"; session_id:Optional[str]=None; timestamp:Optional[str]=None; poll_index:Optional[int]=None; stage_elapsed_seconds:float=Field(...,ge=0,description="Observed seconds elapsed in the currently active stage; required for residual-life estimation")
class FeedbackRequest(BaseModel):
    node_id:str='G'; prediction_correct:bool

class ExplainRequest(BaseModel):
    history:List[Dict[str,Any]]=Field(...,min_length=16)
    methods:List[str]=Field(default_factory=lambda:["shap","lime"])

class PredictResponse(BaseModel):
    model:str; feature_names:List[str]; behavioral_signature:List[float]; attack_probability:float; predicted_stage:int; stage_name:str
    stage_description:str; stage_probabilities:List[float]; predicted_next_stage:int; next_stage_probability:float
    next_stage_probabilities:List[float]; markov_next_stage:int; markov_next_stage_probability:float; markov_next_stage_probabilities:List[float]; classifier_next_stage:int; classifier_next_stage_probabilities:List[float]; estimated_sojourn_remaining:float; mbd:float; low_rate_evidence:Optional[float]
    risk_score:float; risk_level:str; alert_threshold:float; alert:bool; top_features:List[Dict[str,Any]]; session:Dict[str,Any]; persona:Dict[str,Any]; trust:Dict[str,Any]; uncertainty:float=0.0; explanation:str=""; next_stage_explanation:str=""; risk_explanation:str=""

class Runtime:
    """Inference runtime trained on the supplied grouped-run dataset."""
    def __init__(self):
        artifact_dir=os.path.dirname(os.getenv("INTRUSEX_PREPROCESSOR","artifacts/1ce/preprocessing.joblib"))
        self.prep=joblib.load(os.getenv("INTRUSEX_PREPROCESSOR",os.path.join(artifact_dir,"preprocessing.joblib")))
        if self.prep.get("features")!=FEATURES: raise RuntimeError("Preprocessor feature order mismatch")
        self.imputer=self.prep["imputer"]; self.scaler=self.prep["scaler"]
        self.attack_model=joblib.load(os.getenv("INTRUSEX_ATTACK_MODEL",os.path.join(artifact_dir,"attack_detector.joblib")))
        if hasattr(self.attack_model, "n_jobs"):
            self.attack_model.set_params(n_jobs=1)
        stage_pack=joblib.load(os.getenv("INTRUSEX_STAGE_MODEL",os.path.join(artifact_dir,"stage_detector_improved.joblib")))
        self.stage_model=stage_pack["model"]
        if hasattr(self.stage_model, "n_jobs"): self.stage_model.set_params(n_jobs=1)
        self.stage_classes=list(stage_pack["classes"]); self.history=int(stage_pack.get("history",16)); self.stage_temperature=float(stage_pack.get("temperature",1.0))
        self.low_rate_model=joblib.load(os.getenv("INTRUSEX_LOW_RATE_MODEL",os.path.join(artifact_dir,"low_rate_intensity_regressor.joblib")))
        self.next_stage_pack=joblib.load(os.getenv("INTRUSEX_NEXT_STAGE_MODEL",os.path.join(artifact_dir,"next_stage_classifier.joblib")))
        if self.next_stage_pack.get("features")!=FEATURES or int(self.next_stage_pack.get("history",0))!=self.history: raise RuntimeError("Next-stage classifier contract mismatch")
        self.next_stage_model=self.next_stage_pack["model"]
        if hasattr(self.next_stage_model, "n_jobs"): self.next_stage_model.set_params(n_jobs=1)
        self.next_stage_classes=list(self.next_stage_pack["classes"])
        with open(os.path.join(artifact_dir,"markov_model.json"),encoding="utf-8") as f: self.markov=json.load(f)
        self.transition=np.asarray(self.markov["transition_matrix"],dtype=float)
        if self.transition.shape!=(5,5) or not np.isfinite(self.transition).all() or np.any(self.transition<0):
            raise RuntimeError("Markov transition matrix must be a finite, non-negative 5x5 matrix")
        row_sums=self.transition.sum(axis=1,keepdims=True)
        if np.any(row_sums<=0): raise RuntimeError("Markov transition matrix contains an empty state row")
        self.transition=self.transition/row_sums
        allowed={tuple(map(int, pair)) for pair in self.markov.get("allowed_transitions", [])}
        if allowed:
            for i in range(5):
                for j in range(5):
                    if (i,j) not in allowed and self.transition[i,j] > 1e-12:
                        raise RuntimeError(f"Markov matrix assigns probability to forbidden transition S{i}->S{j}")
        self.duration_weibull=self.markov.get("duration_weibull",{})
        with open(os.path.join(artifact_dir,"attack_model_comparison.json"),encoding="utf-8") as f: self.attack_meta=json.load(f)
        self.threshold=float(self.attack_meta.get("threshold",0.5)); self.threshold_manager=AdaptiveThresholdManager(self.threshold)
        self.sessions=SessionManager(allowed_transitions=[tuple(x) for x in self.markov.get("allowed_transitions",[])])
        self.personas=PersonaRegistry()
        self.trust_manager=TrustManager()
        self._xai=None
        self.lock=threading.Lock()
        self.importance={x["feature"]:x["importance"] for x in json.load(open(os.path.join(artifact_dir,"metrics.json"),encoding="utf-8"))["feature_importance"]}
    def vectorize(self,hist):
        legacy=set(LEGACY_FEATURES)&set().union(*(r.keys() for r in hist))
        if legacy: raise ValueError(f"Legacy features rejected: {sorted(legacy)}")
        for r in hist:
            missing=[c for c in FEATURES if c not in r]
            if missing: raise ValueError(f"Exactly the canonical ten features are required; missing: {missing}")
        raw=pd.DataFrame([{c:float(r[c]) for c in FEATURES} for r in hist],columns=FEATURES)
        x=self.scaler.transform(self.imputer.transform(raw[FEATURES])).astype("float32")
        if not np.isfinite(x).all(): raise ValueError("Non-finite feature values are not supported")
        return x,raw
    def predict(self,req):
        x,raw=self.vectorize(req.history)
        ap=float(self.attack_model.predict_proba(x[-1:])[:,1][0])
        if len(x)<self.history: raise ValueError(f"At least {self.history} real chronological observations are required; received {len(x)}")
        seq=x[-self.history:]
        n=len(seq); idx=np.arange(n,dtype=np.float32)
        slope=np.polyfit(idx,seq,1)[0].astype(np.float32) if n>1 else np.zeros(10,dtype=np.float32)
        tf=np.concatenate([seq[-1],seq.mean(0),seq.std(0),seq[-1]-seq[0],slope]).reshape(1,-1)
        p=self.stage_model.predict_proba(tf)[0]; p=np.power(np.clip(p,1e-9,1),1.0/max(self.stage_temperature,1e-6)); p=p/p.sum(); stage_probs=np.zeros(5,dtype=float)
        for j,c in enumerate(self.stage_classes): stage_probs[int(c)]=float(p[j])
        stage=int(np.argmax(stage_probs))
        # Independent feature-conditioned next-stage classifier is retained for comparison.
        next_raw=self.next_stage_model.predict_proba(tf)[0]; classifier_probs=np.zeros(5,dtype=float)
        for j,c in enumerate(self.next_stage_classes): classifier_probs[int(c)]=float(next_raw[j])
        classifier_probs=classifier_probs/max(float(classifier_probs.sum()),1e-12)
        classifier_nxt=int(np.argmax(classifier_probs))
        # Active next-stage estimate is the trained first-order Markov posterior:
        # P(S[t+1]) = P(S[t]) @ T. This is deliberately not the classifier output.
        next_probs=np.asarray(stage_probs @ self.transition,dtype=float)
        next_probs=next_probs/max(float(next_probs.sum()),1e-12); nxt=int(np.argmax(next_probs))
        duration_meta=self.markov.get("duration_seconds",{})
        sojourn=0.0
        age=max(0.0,float(req.stage_elapsed_seconds))
        for sid in range(5):
            w=self.duration_weibull.get(str(sid))
            if w and w.get("shape") and w.get("scale"):
                from scipy.stats import weibull_min
                shape,scale=float(w["shape"]),float(w["scale"])
                grid=np.linspace(age,age+max(scale*20,1.0),2000)
                surv=np.exp(-np.power(grid/scale,shape))
                denom=max(float(np.exp(-np.power(age/scale,shape))),1e-12)
                residual=float(np.trapezoid(surv/denom,grid))
            else: residual=float(duration_meta.get(str(sid),{}).get("mean") or 0.0)
            sojourn+=float(stage_probs[sid])*residual
        mbd=float(causal_mbd(seq)[-1]); uncertainty=float(-np.sum(stage_probs*np.log(np.clip(stage_probs,1e-12,1)))/np.log(5)); drift=float(np.clip(mbd/3,0,1)); threshold=self.threshold_manager.threshold(stage, float(stage_probs.max()), req.node_id, drift); alert=ap>=threshold; low_rate=float(np.clip(self.low_rate_model.predict(x[-1:])[0],0,1)) if alert else None
        conf=float(stage_probs.max()); persistence=float(np.mean(np.abs(np.diff(seq,axis=0))<1.0)) if len(seq)>1 else 0.0
        risk,level=risk_score(ap,stage,conf,persistence,drift,float(next_probs.max()),0.0 if low_rate is None else min(low_rate/.05,1),uncertainty)
        with self.lock:
            session=self.sessions.observe(req.session_id,req.node_id,stage,req.timestamp or len(req.history)-1,req.poll_index,x[-1],ap,conf,mbd,risk,0.0 if low_rate is None else low_rate)
            persona=self.personas.observe(req.node_id, stage, stage_probs, ap, risk)
            trust=self.trust_manager.observe(req.node_id, ap, uncertainty, drift, alert)
        # Global training-set feature importance is lightweight and stable for bulk inference.
        # Local SHAP/LIME explanations are computed on-demand through POST /explain.
        top=[{"feature":name,"contribution":float(value),"direction":"global_model_importance",
              "method":"global_feature_importance"} for name,value in sorted(self.importance.items(),key=lambda z:abs(z[1]),reverse=True)[:5]]
        narrative=f"{STAGE_NAMES[stage]} behaviour detected at node {req.node_id}. Attack probability is {ap:.3f} (threshold {threshold:.3f}); uncertainty is {uncertainty:.3f}. "
        narrative+=("The most likely next regime is "+STAGE_NAMES[nxt]+f" ({next_probs[nxt]:.1%}). " if nxt!=stage else "The most likely outcome is persistence in "+STAGE_NAMES[stage]+f" ({next_probs[nxt]:.1%}). ")
        narrative+="Largest global model-importance features: "+", ".join(f"{z['feature']} ({z['contribution']:.3f})" for z in top)+". Use POST /explain for per-observation SHAP and LIME."
        risk_explanation=f"Risk={risk:.1f} ({level}); attack_probability={ap:.3f}, stage={stage}, stage_confidence={conf:.3f}, persistence={persistence:.3f}, drift={drift:.3f}, next_stage_confidence={float(next_probs.max()):.3f}, uncertainty={uncertainty:.3f}."
        
        PREDICTIONS.inc(); CURRENT_STAGE.labels(req.node_id).set(stage); CURRENT_RISK.labels(req.node_id).set(risk)
        if alert: ALERTS.inc()
        for f,v in zip(FEATURES,raw.iloc[-1].to_numpy(float)): FEATURE_VALUE.labels(req.node_id,f).set(float(v))
        return PredictResponse(model="Grouped-run Behavioral Signature Ensemble",feature_names=FEATURES,behavioral_signature=raw.iloc[-1].to_numpy(float).tolist(),attack_probability=ap,
          predicted_stage=stage,stage_name=STAGE_NAMES[stage],stage_description=STAGE_LABELS[stage],stage_probabilities=stage_probs.tolist(),
          predicted_next_stage=nxt,next_stage_probability=float(next_probs[nxt]),next_stage_probabilities=next_probs.tolist(),
          markov_next_stage=nxt,markov_next_stage_probability=float(next_probs[nxt]),markov_next_stage_probabilities=next_probs.tolist(),
          classifier_next_stage=classifier_nxt,classifier_next_stage_probabilities=classifier_probs.tolist(),
          estimated_sojourn_remaining=sojourn,mbd=mbd,low_rate_evidence=low_rate,risk_score=risk,risk_level=level,alert_threshold=threshold,
          alert=alert,top_features=top,session=session,persona=persona,trust=trust, uncertainty=uncertainty, explanation=narrative, next_stage_explanation=f"Markov-chain one-step posterior: P(S[t+1]) = P(S[t]) @ T, where T is the learned 5x5 transition matrix. Most likely destination: {STAGE_NAMES[nxt]} ({next_probs[nxt]:.1%}). The feature-conditioned classifier independently predicts {STAGE_NAMES[classifier_nxt]} ({classifier_probs[classifier_nxt]:.1%}) for comparison; neither is a guarantee.", risk_explanation=risk_explanation)

runtime=None
@app.on_event("startup")
def startup():
    global runtime; runtime=Runtime()
@app.get("/ready")
def ready(): return {"status":"ready" if runtime is not None else "starting","models_loaded":runtime is not None}
@app.get("/health")
def health(): return {"status":"ok","model":"Grouped-run Behavioral Signature Ensemble","feature_count":10,"feature_names":FEATURES,"legacy_features_rejected":LEGACY_FEATURES}
@app.get("/markov")
def markov_info():
    if runtime is None: raise HTTPException(503,"model not loaded")
    return {"model":"First-order Markov stage predictor","equation":"P(S[t+1]) = P(S[t]) @ T",
            "stage_names":runtime.markov.get("stage_names",{}),
            "transition_matrix":runtime.transition.tolist(),
            "allowed_transitions":runtime.markov.get("allowed_transitions",[]),
            "duration_seconds":runtime.markov.get("duration_seconds",{}),
            "duration_weibull":runtime.markov.get("duration_weibull",{})}

@app.get("/model")
def model_info():
    if runtime is None: raise HTTPException(503,"model not loaded")
    return {"model":"Grouped-run Behavioral Signature Ensemble","model_version":"new-dataset-run-holdout-v1","history":runtime.history,"feature_count":10,"features":FEATURES,"states":STAGE_LABELS,"attack_threshold":runtime.threshold,"stage_model":"validation-selected calibrated ExtraTrees","stage_temperature":runtime.stage_temperature,"active_pipeline":"10-feature grouped-run ensemble; RED-SDS retained as legacy/experimental"}
@app.post("/feedback")
def feedback(req:FeedbackRequest):
    if runtime is None: raise HTTPException(503,"model not loaded")
    runtime.threshold_manager.update_reliability(req.node_id,1.0 if req.prediction_correct else 0.0)
    return {"status":"updated","node_id":req.node_id,"threshold":runtime.threshold_manager.threshold(node_id=req.node_id)}
@app.post("/predict",response_model=PredictResponse)
def predict(req:PredictRequest):
    if runtime is None: raise HTTPException(503,"model not loaded")
    try:return runtime.predict(req)
    except ValueError as e: raise HTTPException(422,str(e))
@app.post("/predict_ryu",response_model=PredictResponse)
def predict_ryu(req:PredictRequest): return predict(req)

@app.post("/explain")
def explain(req:ExplainRequest):
    """Run explicit, on-demand SHAP and LIME explanations for the attack detector.

    Kept out of the bulk-ingestion hot path so a 92k-row dataset run does not pay
    the cost of two explainers for every observation.
    """
    if runtime is None: raise HTTPException(503,"model not loaded")
    methods={m.strip().lower() for m in req.methods}
    if not methods or not methods.issubset({"shap","lime"}):
        raise HTTPException(422,"methods must contain shap and/or lime")
    try:
        x,raw=runtime.vectorize(req.history)
        if runtime._xai is None:
            from evaluation.xai import TabularXAI
            runtime._xai=TabularXAI(runtime.attack_model,runtime.prep,runtime.imputer,runtime.scaler,FEATURES)
        result=runtime._xai.explain(x[-1],methods)
        return {"target":"attack_probability","feature_names":FEATURES,
                "actual_input":raw.iloc[-1].to_dict(),"explanations":result,
                "caveat":"SHAP and LIME explain the attack detector only; they do not establish causal effects or explain stage/Markov/risk outputs."}
    except ImportError as e: raise HTTPException(503,f"XAI dependency unavailable: {e}")
    except ValueError as e: raise HTTPException(422,str(e))
@app.get("/personas")
def personas(): return runtime.personas.snapshot() if runtime else {}
@app.get("/trust")
def trust_snapshot(): return runtime.trust_manager.snapshot() if runtime else {}
@app.get("/sessions")
def sessions(): return runtime.sessions.snapshot() if runtime else {}
@app.get("/sessions/{session_id:path}")
def session_detail(session_id:str):
    x=runtime.sessions.get_session(session_id) if runtime else None
    if x is None: raise HTTPException(404,"session not found")
    return x
@app.get("/metrics")
def metrics(): return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
@app.get("/dashboard",response_class=HTMLResponse)
def dashboard():
    html=f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IntruSex-BH Temporal Monitor</title><style>
:root{{--bg:#0b1220;--panel:#121d30;--line:#263650;--fg:#e8eef8;--muted:#9fb0c8;--accent:#64b5f6}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,Arial}}
main{{max-width:1400px;margin:24px auto;padding:0 16px}}header{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}}
h1{{margin:0;font-size:24px}}.muted{{color:var(--muted)}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:18px 0}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:15px}}
button{{background:var(--accent);border:0;border-radius:7px;padding:9px 14px;font-weight:700;cursor:pointer;margin:8px 6px 8px 0}}
button.secondary{{background:#263650;color:var(--fg)}}.metric{{font-size:26px;font-weight:700;margin-top:6px}}
.rowobs{{display:grid;grid-template-columns:52px repeat(10,minmax(82px,1fr));gap:6px;align-items:center;margin:7px 0;min-width:1000px}}
.rowobs input{{width:100%;min-width:0;background:#0b1424;border:1px solid var(--line);border-radius:6px;padding:7px;color:var(--fg)}}
.rowobs .index{{color:var(--muted);font-size:12px}}.scroll{{overflow-x:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;color:#dbeafe}}
.pill{{display:inline-block;padding:5px 9px;border-radius:18px;background:#243a55}}
</style></head><body><main><header><div><h1>IntruSex-BH · Temporal Behaviour Monitor</h1><div class="muted">Chronological 10-D signatures · 16-observation causal window</div></div><span class="pill" id="status">Checking API…</span></header>
<div class="grid"><section class="card"><div class="muted">Attack probability</div><div class="metric" id="attack">—</div></section>
<section class="card"><div class="muted">Current stage</div><div class="metric" id="stage">—</div></section>
<section class="card"><div class="muted">Risk</div><div class="metric" id="risk">—</div></section>
<section class="card"><div class="muted">Most likely next stage (Markov)</div><div class="metric" id="next">—</div></section>
<section class="card"><div class="muted">Behavioural persona</div><div class="metric" id="persona">—</div></section>
<section class="card"><div class="muted">Node trust indicator</div><div class="metric" id="trust">—</div></section></div>
<section class="card"><h3>Chronological observation history</h3>
<p class="muted">Enter at least 16 real observations, oldest first and newest last. The dashboard sends every row as the API history; it does not repeat or synthesize observations.</p>
<div class="scroll"><div class="rowobs" id="headers"><span>Index</span>{''.join(f'<span>{f}</span>' for f in FEATURES)}</div><div id="historyRows"></div></div>
<label>Elapsed seconds in current stage <input id="stageElapsed" type="number" min="0" step="any" value="0"></label><button class="secondary" onclick="addRow()">+ Add observation</button><button class="secondary" onclick="removeRow()">Remove last</button><button onclick="runInference(event)">Run temporal inference</button>
<div id="message" class="muted">16 rows are created by default. Replace example values with chronological measurements before inference.</div></section>
<div class="grid"><section class="card"><h3>Stage posterior</h3><pre id="posterior">No prediction yet.</pre></section>
<section class="card"><h3>Local alert explanation</h3><pre id="explanation">No prediction yet.</pre></section>
<section class="card"><h3>Risk and next-stage reasoning</h3><pre id="reasoning">No prediction yet.</pre></section></div>
<script>
const features={json.dumps(FEATURES)};
function addRow(values=null){{const box=document.getElementById('historyRows');const idx=box.children.length+1;const row=document.createElement('div');row.className='rowobs';row.innerHTML='<span class="index">t'+idx+'</span>'+features.map((f,i)=>'<input type="number" step="any" data-feature="'+f+'" aria-label="'+f+' observation '+idx+'" value="'+(values?values[i]:'')+'" required>').join('');box.appendChild(row);}}
function removeRow(){{const box=document.getElementById('historyRows');if(box.children.length>1)box.removeChild(box.lastElementChild);}}
for(let i=0;i<16;i++)addRow();
async function ready(){{try{{let r=await fetch('/ready');let j=await r.json();document.getElementById('status').textContent=j.status}}catch(e){{document.getElementById('status').textContent='API unavailable'}}}}ready();
async function runInference(e){{e.preventDefault();const rows=[...document.querySelectorAll('#historyRows .rowobs')];if(rows.length<16){{document.getElementById('message').textContent='Please provide at least 16 chronological observations.';return;}}
let history;try{{history=rows.map(row=>{{const d={{}};for(const input of row.querySelectorAll('input')){{if(input.value.trim()===''||!Number.isFinite(Number(input.value)))throw new Error('Fill every feature in every chronological row with a valid number.');d[input.dataset.feature]=Number(input.value);}}return d;}});}}catch(err){{document.getElementById('message').textContent=err.message;return;}}
document.getElementById('message').textContent='Submitting '+history.length+' chronological observations…';
const r=await fetch('/predict',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{node_id:'G',session_id:'dashboard',history:history,stage_elapsed_seconds:Number(document.getElementById('stageElapsed').value)}})}});
const j=await r.json();if(!r.ok){{document.getElementById('message').textContent=JSON.stringify(j);return;}}
document.getElementById('message').textContent='Inference completed using '+history.length+' observations.';
document.getElementById('attack').textContent=(100*j.attack_probability).toFixed(1)+'%';
document.getElementById('stage').textContent=j.stage_name;document.getElementById('risk').textContent=j.risk_level+' · '+j.risk_score.toFixed(1);
document.getElementById('next').textContent=['S0','S1','S2','S3','S4'][j.markov_next_stage]+' ('+(100*j.markov_next_stage_probability).toFixed(1)+'%)';
document.getElementById('persona').textContent=j.persona.persona;
document.getElementById('trust').textContent=(100*j.trust.trust_score).toFixed(1)+'% · '+j.trust.trust_level;
document.getElementById('posterior').textContent=JSON.stringify(j.stage_probabilities.map((v,i)=>({{stage:'S'+i,probability:v}})),null,2);
document.getElementById('explanation').textContent=j.explanation+'\\n\\nLocal feature effects:\\n'+JSON.stringify(j.top_features,null,2);
document.getElementById('reasoning').textContent=j.next_stage_explanation+'\\n'+j.risk_explanation+'\\nUncertainty: '+j.uncertainty.toFixed(3)+'\\nEstimated residual sojourn (seconds): '+j.estimated_sojourn_remaining.toFixed(2)+'\\nSession: '+j.session.session_id;
}}
</script></main></body></html>"""
    return HTMLResponse(html)
