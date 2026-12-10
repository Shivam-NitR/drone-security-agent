"""The streaming pipeline: one frame in -> detections, events, alerts out.

    frame(text caption + telemetry)
        -> Perception  (detector.detect)         what is in this frame?
        -> Memory      (WorldModel.observe)      who/what is this, seen before? how long?
        -> Reasoning   (RuleEngine.evaluate)     does anything need attention now?
        -> Index       (FrameIndex.add)          store for search / Q&A later

Frames are processed strictly in arrival order with O(1) work per frame, so
the same loop runs on a live feed (Kafka/MQTT consumer) or a replayed day.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .detector import Detection, detect
from .index import FrameIndex
from .memory import Event, WorldModel
from .rules import Alert, RuleEngine


@dataclass
class FrameResult:
    frame: dict
    detections: list[Detection] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)


class SecurityAgent:
    def __init__(self, index: FrameIndex | None = None, rules=None) -> None:
        self.index = index or FrameIndex()
        self.world = WorldModel()
        self.engine = RuleEngine(rules)
        self.results: list[FrameResult] = []

    def process(self, frame: dict) -> FrameResult:
        ts = datetime.fromisoformat(frame["timestamp"])
        tel = frame.get("telemetry", {})
        zone = tel.get("zone")
        dets = detect(frame["description"], zone)
        observations, events = [], []
        for d in dets:
            ent, ev = self.world.observe(ts, frame["frame_id"], d)
            observations.append((d, ent))
            if ev:
                events.append(ev)
        alerts = self.engine.evaluate(ts, frame["frame_id"], zone, tel, observations, self.world)
        self.index.add(frame, observations, events, alerts)
        res = FrameResult(frame, dets, events, alerts)
        self.results.append(res)
        return res

    def run(self, frames: list[dict]) -> "SecurityAgent":
        for f in sorted(frames, key=lambda f: f["timestamp"]):
            self.process(f)
        return self
