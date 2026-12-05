import os
import time
import threading
from typing import List, Dict, Optional, Any

import numpy as np
import pandas as pd
import torch
import joblib
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from scipy.special import gammaincc, gamma

from models.red_sds import REDSDS
from data.schema import FEATURES, STAGE_LABELS, STAGE_NAMES
from intelligence.risk import risk_score, AdaptiveThresholdManager
from intelligence.narratives import make_narrative
from intelligence.sessions import SessionManager
from evaluation.attribution import top_features
from prometheus_client import Counter, Gauge, generate_latest, CONTENT_TYPE_LATEST

DEVICE = torch.device(os.getenv("INTRUSEX_DEVICE", "cpu"))
CHECKPOINT = os.getenv("INTRUSEX_CHECKPOINT", "artifacts/red_sds.pt")
SCALER = os.getenv("INTRUSEX_SCALER", "artifacts/scaler.joblib")

app = FastAPI(title="IntruSex-BH RED-SDS Detection API", version="2.3.0")

PREDICTIONS = Counter("intrusex_predictions_total", "Total detector predictions")
ALERTS = Counter("intrusex_alerts_total", "Total risk alerts")
CURRENT_STAGE = Gauge("intrusex_current_stage", "Current predicted LRBH stage", ["node_id"])
CURRENT_CONF = Gauge("intrusex_current_confidence", "Current detector confidence", ["node_id"])
CURRENT_RISK = Gauge("intrusex_current_risk_score", "Current risk score", ["node_id"])
ALERT_STATE = Gauge("intrusex_alert", "Current alert state", ["node_id"])
ACTIVE_SESSIONS = Gauge("intrusex_active_sessions", "Number of active sessions")
FEATURE_VALUE = Gauge("intrusex_feature_value", "Latest Ryu LRBH feature value", ["node_id", "feature"])
RISK_LEVEL = Gauge("intrusex_risk_level", "Current risk level one-hot", ["node_id", "level"])
STAGE_COUNT = Counter("intrusex_stage_predictions_total", "Predictions by stage", ["stage", "stage_name"])


class PredictRequest(BaseModel):
    # Feature values are floats; Ryu metadata (timestamp/t_rel/poll_index/etc.) is
    # deliberately accepted alongside them so Box C can perform temporal grouping.
    history: List[Dict[str, Any]] = Field(..., min_length=1)
    node_id: str = "G"
    session_id: Optional[str] = None
    trust_score: float = 0.0
    timestamp: Optional[str] = None
    poll_index: Optional[int] = None
    deactivate: bool = False


class PredictResponse(BaseModel):
    model: str
    predicted_stage: int
    stage_name: str
    stage_description: str
    stage_probabilities: List[float]
    predicted_next_stage: int
    next_stage_name: str
    next_stage_probabilities: List[float]
    estimated_sojourn_remaining: float
    confidence: float
    risk_score: float
    risk_level: str
    alert_threshold: float
    alert: bool
    top_features: List[Dict[str, Any]]
    narrative: str
    session: Dict[str, Any]


class Runtime:
    def __init__(self):
        ck = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
        self.columns = list(ck["columns"])
        self.model_version = ck.get("model_version", "unknown")
        self.history = int(ck["history"])
        self.scaler = joblib.load(SCALER)
        # The candidate artifact stores the scaler state for provenance; the
        # existing inference contract continues to use the project scaler file.
        prep = ck.get("preprocessing")
        if prep and list(prep.get("feature_names", [])) != self.columns:
            raise RuntimeError("Checkpoint preprocessing feature order does not match model feature order")
        if hasattr(self.scaler, "feature_names_in_") and list(self.scaler.feature_names_in_) != self.columns:
            raise RuntimeError("Inference scaler feature order does not match checkpoint feature order")
        self.model = REDSDS(len(self.columns), int(ck["hidden"]), 5).to(DEVICE)
        self.model.load_state_dict(ck["model_state"])
        self.model.eval()
        self.thresholds = AdaptiveThresholdManager()
        # Box C: behaviour + time + stage-continuity session construction.
        self.sessions = SessionManager()
        self.lock = threading.Lock()

    def vectorize(self, hist):
        miss = sorted({c for row in hist for c in self.columns if c not in row})
        if miss:
            raise ValueError(f"Missing Ryu LRBH features: {miss}")
        df = pd.DataFrame(
            [{c: float(r[c]) for c in self.columns} for r in hist],
            columns=self.columns,
        )
        # Match training preprocessing exactly: non-finite/missing feature values
        # are mapped to zero before the training-fitted scaler is applied.
        clean = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        x = self.scaler.transform(clean).astype("float32")
        if len(x) < self.history:
            x = np.concatenate([np.repeat(x[:1], self.history - len(x), axis=0), x])
        else:
            x = x[-self.history:]
        return torch.from_numpy(x[None]).to(DEVICE), df

    @staticmethod
    def _latest_metadata(history, req):
        latest = history[-1]
        timestamp = latest.get("timestamp", req.timestamp)
        if timestamp is None:
            timestamp = latest.get("t_rel")
        poll_index = latest.get("poll_index", req.poll_index)
        if poll_index is not None:
            try:
                poll_index = int(poll_index)
            except (TypeError, ValueError):
                poll_index = None
        return timestamp, poll_index

    def predict(self, req):
        x, raw = self.vectorize(req.history)
        timestamp, poll_index = self._latest_metadata(req.history, req)

        with torch.no_grad():
            out, sp, np_, dur = self.model.infer(x)
            sp = sp[0]
            np_ = np_[0]
            stage = int(sp.argmax())
            nxt = int(np_.argmax())
            conf = float(sp.max())

            # Duration training uses time-to-next-regime in dataset t_rel seconds.
            # The Weibull mean therefore represents remaining sojourn directly; do
            # not subtract a poll count from a model parameter expressed in seconds.
            params = out["duration_params"][0, -1, stage].cpu().numpy()
            shape = max(float(params[0]), 1.001)
            scale = max(float(params[1]), 1e-3)
            soj = float(scale * gamma(1.0 + 1.0 / shape))

        # Context signals remain Ryu-native.
        def drop_signal(col):
            if col not in raw:
                return 0.0
            v = raw[col].to_numpy(float)
            if len(v) <= 1:
                return 0.0
            base = np.median(v[:-1])
            mad = np.median(np.abs(v[:-1] - base)) + 1e-6
            return float(np.clip((base - v[-1]) / (3 * mad), 0, 1))

        fter_degradation = drop_signal("FTER")
        cfsi_degradation = float(np.clip(raw["CFSI"].iloc[-1] - raw["CFSI"].iloc[0], 0, 1))
        rfbi_deviation = float(np.clip(abs(raw["RFBI"].iloc[-1]), 0, 1))
        risk, level = risk_score(stage, cfsi_degradation, fter_degradation, rfbi_deviation, nxt, conf)
        threshold = self.thresholds.threshold(req.trust_score, stage, conf)
        alert = risk > threshold

        # ---- Box C integration ----
        # The model's current predicted regime is the stage observation. The
        # session builder consumes the latest Ryu feature vector and metadata and
        # decides whether this observation belongs to the active session.
        latest_observation = dict(req.history[-1])
        latest_observation["node_id"] = req.node_id
        with self.lock:
            session = self.sessions.observe(
                sid=req.session_id,
                node_id=req.node_id,
                stage=stage,
                timestamp=timestamp,
                poll_index=poll_index,
                vector=x[0, -1].detach().cpu().numpy(),
                observation=latest_observation,
                confidence=conf,
                deactivate=req.deactivate,
            )

        top = top_features(self.model, x, self.columns, 8)
        narrative = make_narrative(stage, nxt, conf, risk, level, top, soj)

        # Prometheus/Grafana observability: export the same research signals that
        # the detector is using, without changing the Ryu controller contract.
        PREDICTIONS.inc()
        STAGE_COUNT.labels(str(stage), STAGE_NAMES[stage]).inc()
        if alert:
            ALERTS.inc()
        CURRENT_STAGE.labels(req.node_id).set(stage)
        CURRENT_CONF.labels(req.node_id).set(conf)
        CURRENT_RISK.labels(req.node_id).set(risk)
        ALERT_STATE.labels(req.node_id).set(1 if alert else 0)
        for rl in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
            RISK_LEVEL.labels(req.node_id, rl).set(1 if level == rl else 0)
        for fname, value in zip(self.columns, raw.iloc[-1].to_numpy(float)):
            FEATURE_VALUE.labels(req.node_id, fname).set(float(value))
        try:
            ACTIVE_SESSIONS.set(len(self.sessions.snapshot().get("active_sessions", [])))
        except Exception:
            pass

        return PredictResponse(
            model="RED-SDS",
            predicted_stage=stage,
            stage_name=STAGE_NAMES[stage],
            stage_description=STAGE_LABELS[stage],
            stage_probabilities=sp.cpu().tolist(),
            predicted_next_stage=nxt,
            next_stage_name=STAGE_NAMES[nxt],
            next_stage_probabilities=np_.cpu().tolist(),
            estimated_sojourn_remaining=soj,
            confidence=conf,
            risk_score=risk,
            risk_level=level,
            alert_threshold=threshold,
            alert=alert,
            top_features=top,
            narrative=narrative,
            session=session,
        )


runtime = None


@app.on_event("startup")
def startup():
    global runtime
    runtime = Runtime()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "RED-SDS",
        "features": len(FEATURES),
        "feature_names": FEATURES,
        "states": STAGE_LABELS,
        "box_c": "behavioural_similarity + time_proximity + stage_continuity",
    }


@app.get("/model")
def model_info():
    if runtime is None:
        raise HTTPException(503, "model not loaded")
    return {
        "model": "RED-SDS",
        "model_version": getattr(runtime, "model_version", "unknown"),
        "history": runtime.history,
        "feature_count": len(runtime.columns),
        "features": runtime.columns,
        "states": STAGE_LABELS,
        "session_builder": {
            "similarity_threshold": runtime.sessions.config.similarity_threshold,
            "max_gap_multiplier": runtime.sessions.config.max_gap_multiplier,
            "stage_continuity": "weighted any-to-any Ryu transition contract; same-stage persistence; invalid transitions flagged",
        },
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if runtime is None:
        raise HTTPException(503, "model not loaded")
    try:
        return runtime.predict(req)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/predict_ryu", response_model=PredictResponse)
def predict_ryu(req: PredictRequest):
    return predict(req)


@app.get("/ready")
def ready():
    if runtime is None:
        raise HTTPException(503, "model not loaded")
    return {"status": "ready", "model": "RED-SDS"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/sessions")
def sessions():
    if runtime is None:
        raise HTTPException(503, "model not loaded")
    return runtime.sessions.snapshot()


@app.get("/sessions/{session_id:path}")
def session_detail(session_id: str):
    if runtime is None:
        raise HTTPException(503, "model not loaded")
    result = runtime.sessions.get_session(session_id)
    if result is None:
        raise HTTPException(404, "session not found")
    return result
