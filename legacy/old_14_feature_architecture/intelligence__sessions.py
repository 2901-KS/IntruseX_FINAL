"""Behaviour-driven session construction for the IntruSex-BH detection pipeline.

Box C follows the locked architecture: observations from the same DPID are grouped
using (1) behavioural similarity, (2) time proximity, and (3) stage continuity.
Invalid stage jumps are retained and explicitly flagged instead of being silently
accepted. Session state is independent of the Ryu controller and consumes the
controller's already-normalized 14-feature vectors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional, Tuple
import math
import re
import uuid

import numpy as np

STAGE_NAMES = {0: "NF", 1: "RA", 2: "SS", 3: "IB", 4: "DB"}
# Exact Ryu LRBH weighted-walk contract: every stage can transition to any other
# stage; same-stage persistence is handled separately. This mirrors the controller
# STAGE_TRANS table without modifying the controller itself.
RYU_ALLOWED_TRANSITIONS = {
    0: {1, 2, 3, 4},
    1: {0, 2, 3, 4},
    2: {0, 1, 3, 4},
    3: {0, 1, 2, 4},
    4: {0, 1, 2, 3},
}
EDGE_KEYS = re.compile(r"^W\d+$")


@dataclass
class SessionConfig:
    """Operational thresholds for Box C.

    ``similarity_threshold`` is normalized Euclidean distance per feature. The
    runtime vectors are already training-fitted standardized Ryu features, so the
    value is scale-aware without refitting on future observations.
    """

    similarity_threshold: float = 2.0
    max_gap_multiplier: float = 2.5
    min_gap_seconds: float = 0.5
    max_gap_seconds: float = 10.0
    poll_window: int = 12
    deactivate_key: str = "deactivate"


@dataclass
class Session:
    session_id: str
    stream_key: str
    node_id: str
    start_time: Any
    last_time: Any
    last_poll_index: Optional[int]
    last_stage: int
    stages: list[int] = field(default_factory=list)
    vectors: list[np.ndarray] = field(default_factory=list)
    edge_weight_history: list[dict[str, float]] = field(default_factory=list)
    confidence_history: list[float] = field(default_factory=list)
    transition_history: list[dict[str, Any]] = field(default_factory=list)
    anomaly_flags: list[str] = field(default_factory=list)
    active: bool = True
    attack_active: bool = False

    @property
    def length(self) -> int:
        return len(self.stages)

    @property
    def multi_stage(self) -> bool:
        return len(set(self.stages)) > 1


class SessionManager:
    """Stateful, behaviour-aware session builder (Box C).

    A session continues only when the same stream/node satisfies time proximity
    and behavioural similarity. Stage continuity is checked independently: valid
    transitions are S0->S1->S2->S3->S4 (or persistence of the same stage). Invalid
    jumps are kept in the session and surfaced as anomaly flags.
    """

    def __init__(self, config: Optional[SessionConfig] = None):
        self.config = config or SessionConfig()
        self.sessions: Dict[str, Session] = {}
        self.active_by_stream: Dict[str, str] = {}
        self.seen_observations: set[Tuple[str, str]] = set()
        self.recent_intervals: Dict[str, list[float]] = {}
        self.completed = 0
        self.anomalies = 0
        self._counter = 0

    # ---------- parsing / measurements ----------
    @staticmethod
    def _as_time(value: Any) -> Optional[float]:
        if value is None or value == "":
            return None
        if isinstance(value, (int, float, np.number)) and math.isfinite(float(value)):
            return float(value)
        try:
            return float(datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp())
        except Exception:
            try:
                return float(pd_timestamp(value))
            except Exception:
                return None

    @staticmethod
    def _distance(a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=float).reshape(-1)
        b = np.asarray(b, dtype=float).reshape(-1)
        if a.shape != b.shape:
            return float("inf")
        return float(np.linalg.norm(a - b) / max(math.sqrt(a.size), 1.0))

    def _gap_limit(self, stream_key: str) -> float:
        intervals = self.recent_intervals.get(stream_key, [])
        if intervals:
            median = float(np.median(intervals[-self.config.poll_window :]))
            return float(np.clip(median * self.config.max_gap_multiplier,
                                 self.config.min_gap_seconds,
                                 self.config.max_gap_seconds))
        return self.config.max_gap_seconds

    def _update_interval(self, stream_key: str, current_time: Optional[float], previous_time: Optional[float]) -> None:
        if current_time is None or previous_time is None:
            return
        gap = current_time - previous_time
        if gap > 0 and math.isfinite(gap):
            self.recent_intervals.setdefault(stream_key, []).append(float(gap))
            self.recent_intervals[stream_key] = self.recent_intervals[stream_key][-self.config.poll_window :]

    @staticmethod
    def _edge_weights(observation: Optional[dict]) -> dict[str, float]:
        if not observation:
            return {}
        result = {}
        for k, v in observation.items():
            if EDGE_KEYS.match(str(k)):
                try:
                    result[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass
        return result

    def _observation_key(self, stream_key: str, poll_index: Any, timestamp: Any) -> Tuple[str, str]:
        if poll_index is not None:
            return stream_key, f"poll:{poll_index}"
        return stream_key, f"time:{timestamp}"

    def _new_session(self, stream_key: str, node_id: str, stage: int, timestamp: Any,
                     poll_index: Optional[int], vector: np.ndarray) -> Session:
        self._counter += 1
        sid = f"{stream_key}::session-{self._counter:04d}-{uuid.uuid4().hex[:8]}"
        s = Session(
            session_id=sid,
            stream_key=stream_key,
            node_id=node_id,
            start_time=timestamp,
            last_time=timestamp,
            last_poll_index=poll_index,
            last_stage=int(stage),
            stages=[int(stage)],
            vectors=[np.asarray(vector, dtype=np.float32).copy()],
            attack_active=int(stage) != 0,
        )
        self.sessions[sid] = s
        self.active_by_stream[stream_key] = sid
        return s

    def _close(self, s: Session, reason: str = "") -> None:
        if s.active:
            s.active = False
            self.completed += 1 if s.attack_active else 0
            if reason:
                s.anomaly_flags.append(reason)
        if self.active_by_stream.get(s.stream_key) == s.session_id:
            self.active_by_stream.pop(s.stream_key, None)

    # ---------- public Box C API ----------
    def observe(
        self,
        sid: Optional[str],
        node_id: str,
        stage: int,
        timestamp: Any,
        poll_index: Optional[int],
        vector: np.ndarray,
        observation: Optional[dict] = None,
        confidence: Optional[float] = None,
        deactivate: bool = False,
    ) -> dict:
        stage = int(stage)
        if stage not in STAGE_NAMES:
            raise ValueError(f"Unknown stage {stage}; expected S0-S4")
        stream_key = str(sid or node_id)
        obs_key = self._observation_key(stream_key, poll_index, timestamp)
        if obs_key in self.seen_observations:
            active_id = self.active_by_stream.get(stream_key)
            if active_id and active_id in self.sessions:
                return self._view(self.sessions[active_id], duplicate=True)
            raise ValueError("Duplicate observation without an active session")
        self.seen_observations.add(obs_key)

        current_time = self._as_time(timestamp)
        active_id = self.active_by_stream.get(stream_key)
        current = self.sessions.get(active_id) if active_id else None
        reasons: list[str] = []

        if current is None or not current.active:
            current = self._new_session(stream_key, node_id, stage, timestamp, poll_index, vector)
        else:
            previous_time = self._as_time(current.last_time)
            gap = None if current_time is None or previous_time is None else current_time - previous_time
            self._update_interval(stream_key, current_time, previous_time)

            behaviour_distance = self._distance(current.vectors[-1], vector)
            time_ok = gap is None or (gap >= 0 and gap <= self._gap_limit(stream_key))
            behaviour_ok = behaviour_distance <= self.config.similarity_threshold

            if not time_ok:
                reasons.append(f"TIME_GAP:{gap:.3f}s>{self._gap_limit(stream_key):.3f}s")
            if not behaviour_ok:
                reasons.append(f"BEHAVIOUR_SHIFT:{behaviour_distance:.3f}>{self.config.similarity_threshold:.3f}")

            # Behaviour/time determine membership. Stage continuity is validated,
            # not used to silently discard an anomalous observation.
            if not time_ok or not behaviour_ok:
                self._close(current)
                current = self._new_session(stream_key, node_id, stage, timestamp, poll_index, vector)
                if reasons:
                    current.anomaly_flags.extend(reasons)
            else:
                prev_stage = current.last_stage
                valid_transition = self._valid_transition(prev_stage, stage, deactivate)
                transition = {
                    "from": int(prev_stage),
                    "to": int(stage),
                    "valid": bool(valid_transition),
                    "reason": "same_stage" if prev_stage == stage else ("forward_transition" if valid_transition else "invalid_transition"),
                }
                current.transition_history.append(transition)
                if not valid_transition:
                    flag = f"INVALID_STAGE_TRANSITION:S{prev_stage}->S{stage}"
                    current.anomaly_flags.append(flag)
                    self.anomalies += 1

                current.stages.append(stage)
                current.vectors.append(np.asarray(vector, dtype=np.float32).copy())
                current.last_stage = stage
                current.last_time = timestamp
                current.last_poll_index = poll_index
                current.attack_active = current.attack_active or stage != 0
                if confidence is not None:
                    current.confidence_history.append(float(confidence))
                ew = self._edge_weights(observation)
                if ew:
                    current.edge_weight_history.append(ew)

                if stage == 0 and prev_stage != 0 and deactivate:
                    self._close(current, "EXPLICIT_DEACTIVATION")

        # Store optional metadata for newly-created sessions too.
        if confidence is not None and not current.confidence_history:
            current.confidence_history.append(float(confidence))
        ew = self._edge_weights(observation)
        if ew and not current.edge_weight_history:
            current.edge_weight_history.append(ew)

        return self._view(current)

    def _valid_transition(self, previous: int, current: int, deactivate: bool) -> bool:
        if previous == current:
            return True
        if current in RYU_ALLOWED_TRANSITIONS.get(previous, set()):
            return True
        # ``deactivate`` is retained as an explicit override for external callers.
        if previous != 0 and current == 0 and deactivate:
            return True
        return False

    def _view(self, s: Session, duplicate: bool = False) -> dict:
        return {
            "session_id": s.session_id,
            "node_id": s.node_id,
            "stream_key": s.stream_key,
            "start_time": s.start_time,
            "last_time": s.last_time,
            "episode_length": s.length,
            "stage_sequence": [STAGE_NAMES[x] for x in s.stages],
            "stage_sequence_ids": list(s.stages),
            "single_multi_stage": "multi-stage" if s.multi_stage else "single-stage",
            "active": s.active,
            "attack_active": s.attack_active,
            "confidence_history": s.confidence_history[-20:],
            "edge_weight_history": s.edge_weight_history[-20:],
            "transition_history": s.transition_history[-20:],
            "anomaly_flags": s.anomaly_flags[-20:],
            "duplicate_ignored": duplicate,
        }

    def snapshot(self) -> dict:
        active = [s for s in self.sessions.values() if s.active]
        attack_active = [s for s in active if s.attack_active and s.last_stage != 0]
        return {
            "active_sessions": len(active),
            "active_attack_episodes": len(attack_active),
            "completed_episodes": self.completed,
            "stage_anomalies": self.anomalies,
            "total_sessions": len(self.sessions),
        }

    def get_session(self, session_id: str) -> Optional[dict]:
        s = self.sessions.get(session_id)
        return None if s is None else self._view(s)


def pd_timestamp(value: Any) -> float:
    """Tiny pandas-free timestamp fallback used by _as_time."""
    from datetime import timezone
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()
