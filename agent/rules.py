"""Security & safety alert rules.

Each rule is a small declarative record: what it checks, how severe it is,
what the operator should do, and how long to wait before repeating it.
The engine adds three behaviours on top:
  * cooldown  - the same rule on the same object does not fire every frame
  * escalation - a repeat inside the cooldown still fires if severity rises
  * merging + context - one alert per object per frame (highest severity),
    and the message cites that object's earlier alerts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from . import config as C
from .config import zone_label
from .detector import Detection
from .memory import Entity, WorldModel, hm

SEVERITIES = ["info", "low", "medium", "high", "critical"]


def sev_rank(s: str) -> int:
    return SEVERITIES.index(s)


@dataclass
class Ctx:
    ts: datetime
    frame_id: int
    zone: str | None
    telemetry: dict
    night: bool
    det: Detection | None = None
    ent: Entity | None = None
    world: WorldModel | None = None

    @property
    def where(self) -> str:
        return zone_label(self.det.zone if self.det and self.det.zone else self.zone)

    @property
    def when(self) -> str:
        return hm(self.ts)


@dataclass
class Rule:
    rule_id: str
    name: str
    category: str                         # security | safety | operations
    scope: str                            # detection | telemetry
    severity: str | Callable[[Ctx], str]
    check: Callable[[Ctx], str | None]    # returns alert message or None
    recommendation: str
    cooldown_min: int = C.ALERT_COOLDOWN_MIN

    def sev(self, ctx: Ctx) -> str:
        return self.severity(ctx) if callable(self.severity) else self.severity


@dataclass
class Alert:
    alert_id: int
    ts: datetime
    frame_id: int
    rule_id: str
    rule_name: str
    category: str
    severity: str
    message: str
    recommendation: str
    zone: str | None
    entity_id: str | None
    evidence_frames: list = field(default_factory=list)
    escalated: bool = False

    def to_row(self) -> dict:
        return {"alert_id": self.alert_id, "time": hm(self.ts), "ts": self.ts.isoformat(sep=" "),
                "frame_id": self.frame_id, "rule_id": self.rule_id, "rule": self.rule_name,
                "category": self.category, "severity": self.severity, "message": self.message,
                "recommendation": self.recommendation, "zone": zone_label(self.zone),
                "entity_id": self.entity_id, "evidence_frames": self.evidence_frames,
                "escalated": self.escalated}


# ---------------------------------------------------------------- helpers
def _p(c: Ctx) -> bool:
    return c.det is not None and c.det.obj_class == "person"


def _v(c: Ctx) -> bool:
    return c.det is not None and c.det.obj_class == "vehicle"


def _who(c: Ctx) -> str:
    return c.ent.label if c.ent else c.det.label


# ---------------------------------------------------------------- rules
def r_breach(c):
    if _p(c) and c.det.activity == "climbing":
        return f"PERIMETER BREACH: {_who(c)} climbing the fence at {c.where}, {c.when}."


def r_tamper(c):
    if _p(c) and c.det.activity == "tampering":
        face = " with face covered" if "face_covered" in c.det.attributes else ""
        return f"FORCED ENTRY ATTEMPT: {_who(c)}{face} tampering at {c.where}, {c.when}."


def r_after_hours(c):
    if _p(c) and c.night and c.det.role != "guard" and "outside_property" not in c.det.attributes:
        face = " (face covered)" if "face_covered" in c.det.attributes else ""
        return f"{_who(c)}{face} detected at {c.where} after hours, {c.when}."


def r_loiter(c):
    if _p(c) and c.det.role != "guard" and (c.det.role is None or c.night):
        d = c.ent.dwell_min(c.ts)
        if d >= C.LOITER_MIN:
            return (f"{_who(c)} loitering at {c.where} since {hm(c.ent.zone_since)} "
                    f"({d:.0f} min), {c.when}.")


def r_restricted(c):
    if _p(c) and c.det.zone in C.RESTRICTED_ZONES and c.det.role not in ("staff", "guard"):
        carry = [a for a in c.det.attributes if a.startswith("carrying")]
        extra = f" ({carry[0]})" if carry else ""
        return f"Unauthorised {_who(c).lower()} in restricted {c.where}{extra}, {c.when}."


def r_ppe(c):
    if _p(c) and "no_harness" in c.det.attributes:
        edge = " near the roof edge" if "near_edge" in c.det.attributes else ""
        return f"Safety: {_who(c)} working at height without a harness{edge} ({c.where}), {c.when}."


def r_fire(c):
    if c.det and c.det.obj_class == "hazard" and c.det.subtype in ("smoke", "fire", "sparks", "fuel leak", "spill"):
        return f"{c.det.subtype.upper()} detected at {c.where}, {c.when}."


def r_fence(c):
    if c.det and c.det.subtype == "fence_damage":
        return f"Fence damage found at {c.where}, {c.when}."


def r_gate(c):
    if c.det and c.det.subtype == "gate_open" and c.night:
        return f"Main gate left open after hours, {c.when}."


def r_unplated(c):
    if _v(c) and c.det.plate == "NONE":
        return f"{_who(c)} {c.det.activity} at {c.where}{' after hours' if c.night else ''}, {c.when}."


def r_vehicle_loiter(c):
    if _v(c) and c.night and c.det.activity in ("idling", "parked", "loitering", "present"):
        d = c.ent.dwell_min(c.ts)
        if d >= C.VEHICLE_IDLE_MIN:
            return f"{_who(c)} idling at {c.where} for {d:.0f} min after hours, {c.when}."


def r_fire_lane(c):
    if _v(c) and ("in_fire_lane" in c.det.attributes or c.det.zone == "fire_lane") \
            and c.det.activity in ("parked", "idling", "present", "loitering"):
        return f"{_who(c)} blocking the fire lane, {c.when}."


def r_repeat(c):
    if _v(c) and c.det.activity == "entering" and c.ent.entries >= C.REPEAT_VISIT_THRESHOLD:
        times = ", ".join(v[0] for v in c.ent.visits)
        plate = f" [{c.ent.plate}]" if c.ent.plate else ""
        return f"{_who(c)}{plate} has entered {c.ent.entries} times today ({times})."


def r_battery(c):
    b = c.telemetry.get("battery_pct", 100)
    if b < C.BATTERY_WARN_PCT:
        return f"Drone battery at {b:.0f}% during '{c.telemetry.get('mission')}', {c.when}."


def r_wind(c):
    w = c.telemetry.get("wind_mps", 0)
    if w > C.WIND_MAX_MPS:
        return f"Wind {w:.1f} m/s exceeds safe limit ({C.WIND_MAX_MPS:.0f} m/s) at {c.where}, {c.when}."


def r_alt(c):
    a = c.telemetry.get("alt_m", 45)
    if c.zone != "dock" and (a < C.MIN_SAFE_ALT_M or a > C.MAX_ALT_M):
        return f"Drone altitude {a} m outside safe band ({C.MIN_SAFE_ALT_M}-{C.MAX_ALT_M} m) at {c.where}, {c.when}."


DEFAULT_RULES: list[Rule] = [
    Rule("SEC-01", "Perimeter breach", "security", "detection", "critical", r_breach,
         "Dispatch guard to {where} now, keep the drone on station tracking the subject, "
         "call police if entry is confirmed, and preserve the evidence frames."),
    Rule("SEC-10", "Forced entry attempt", "security", "detection",
         lambda c: "critical" if c.night or "face_covered" in c.det.attributes else "high", r_tamper,
         "Send guard to {where} now, sound the siren, keep the drone spotlight on the subject, and call police."),
    Rule("SEC-02", "After-hours person", "security", "detection", "high", r_after_hours,
         "Check the after-hours roster. If the person is not on it, send a guard and switch on floodlights at {where}."),
    Rule("SEC-03", "Loitering", "security", "detection",
         lambda c: "high" if c.night else "medium", r_loiter,
         "Hold the drone overhead with spotlight, play an audio warning, and alert the guard if the subject "
         "stays or moves toward the perimeter."),
    Rule("SEC-04", "Restricted zone entry", "security", "detection",
         lambda c: "critical" if c.night and any(a.startswith("carrying") for a in c.det.attributes) else "high",
         r_restricted,
         "Send guard to {where} immediately, check for tampering or theft, and lock down the area."),
    Rule("SEC-05", "Unplated vehicle", "security", "detection",
         lambda c: "high" if c.night else "medium", r_unplated,
         "Capture the best frames of the vehicle, have a guard check the occupant, and log it for police if it returns."),
    Rule("SEC-06", "Vehicle loitering after hours", "security", "detection", "high", r_vehicle_loiter,
         "Guard to approach with caution while the drone records from overhead; keep the gate closed."),
    Rule("SEC-07", "Gate open after hours", "security", "detection", "medium", r_gate,
         "Close and lock the main gate, then check which shift left it open."),
    Rule("SEC-08", "Fence damage", "security", "detection", "high", r_fence,
         "Schedule an urgent fence repair and add a drone pass over {where} every 30 min until it is fixed."),
    Rule("SEC-09", "Repeat vehicle visits", "security", "detection", "low", r_repeat,
         "No action if this is a known contractor; otherwise confirm the reason for repeated visits.", 24 * 60),
    Rule("SAF-01", "Fire / smoke", "safety", "detection", "critical", r_fire,
         "Trigger the fire alarm, call fire services, send trained staff with an extinguisher, "
         "and keep the drone over {where} to watch the spread."),
    Rule("SAF-02", "Work at height without harness", "safety", "detection",
         lambda c: "high" if "near_edge" in c.det.attributes else "medium", r_ppe,
         "Call the site supervisor to stop roof work until the worker is clipped into a harness."),
    Rule("SAF-03", "Fire lane blocked", "safety", "detection", "medium", r_fire_lane,
         "Ask the driver to move the vehicle at once - the fire lane must stay clear."),
    Rule("OPS-01", "Drone battery low", "operations", "telemetry",
         lambda c: "high" if c.telemetry.get("battery_pct", 100) < C.BATTERY_CRIT_PCT else "medium", r_battery,
         "Return to dock now and hand the patrol to a backup drone. Do not start new tasks."),
    Rule("OPS-02", "High wind", "operations", "telemetry", "medium", r_wind,
         "Lower altitude and speed, or pause the patrol until gusts drop below the limit."),
    Rule("OPS-03", "Unsafe altitude", "operations", "telemetry", "high", r_alt,
         "Climb back to a safe altitude and check for obstacles; review gust handling."),
]


class RuleEngine:
    def __init__(self, rules: list[Rule] | None = None) -> None:
        self.rules = rules or DEFAULT_RULES
        self._last: dict[tuple, tuple[datetime, int]] = {}
        self._next_id = 1

    def _cooled(self, key, ts, sev) -> tuple[bool, bool]:
        """-> (should_fire, is_escalation)"""
        last = self._last.get(key)
        if last is None:
            return True, False
        last_ts, last_sev = last
        rule_cd = next(r.cooldown_min for r in self.rules if r.rule_id == key[0])
        if (ts - last_ts).total_seconds() / 60 >= rule_cd:
            return True, False
        return (sev_rank(sev) > last_sev), True

    def evaluate(self, ts, frame_id, zone, telemetry, observations, world) -> list[Alert]:
        """observations: list of (Detection, Entity). Returns new alerts."""
        night = C.is_night(ts.hour * 60 + ts.minute)
        groups: dict[str, list] = {}   # one bucket per entity (or 'drone')

        def consider(rule, ctx, key, bucket):
            try:
                msg = rule.check(ctx)
            except Exception:  # a broken rule must never stop the pipeline
                msg = None
            if not msg:
                return
            sev = rule.sev(ctx)
            if ctx.det is not None and ctx.det.confidence < 0.75:
                # uncertain caption: still alert (missing an intruder is worse) but one level lower
                sev = SEVERITIES[max(1, sev_rank(sev) - 1)]
                msg += " [low-confidence detection - verify on camera]"
            fire, esc = self._cooled(key, ts, sev)
            if fire:
                groups.setdefault(bucket, []).append((rule, ctx, key, sev, msg, esc))

        for det, ent in observations:
            if det.confidence < C.MIN_CONFIDENCE:
                continue
            ctx = Ctx(ts, frame_id, zone, telemetry, night, det, ent, world)
            for r in self.rules:
                if r.scope == "detection":
                    consider(r, ctx, (r.rule_id, ent.entity_id), ent.entity_id)
        tctx = Ctx(ts, frame_id, zone, telemetry, night, world=world)
        for r in self.rules:
            if r.scope == "telemetry":
                consider(r, tctx, (r.rule_id, "drone"), f"drone:{r.rule_id}")

        alerts = []
        for bucket, cands in groups.items():
            cands.sort(key=lambda x: sev_rank(x[3]), reverse=True)
            rule, ctx, key, sev, msg, esc = cands[0]
            for _, _, k, s, _, _ in cands:          # all matched rules enter cooldown
                self._last[k] = (ts, max(sev_rank(s), self._last.get(k, (ts, 0))[1]))
            also = [c[0].name.lower() for c in cands[1:]]
            if also:
                msg += f" Also matched: {', '.join(also)}."
            ent = ctx.ent
            if ent is not None:
                prior = [a for a in ent.alerts if a["rule_id"] != rule.rule_id]
                if prior:
                    links = "; ".join(f"{a['name'].lower()} at {a['zone']} {a['time']}" for a in prior[-2:])
                    msg += f" Same subject earlier: {links}."
                    if sev_rank(sev) < sev_rank("high") and any(a["sev"] >= sev_rank("high") for a in prior):
                        sev = "high"   # subject already flagged high -> don't downplay follow-ups
            evidence = ent.frame_ids[-6:] if ent else [frame_id]
            a = Alert(self._next_id, ts, frame_id, rule.rule_id, rule.name, rule.category, sev,
                      ("ESCALATED - " if esc else "") + msg,
                      rule.recommendation.format(where=ctx.where), ctx.det.zone if ctx.det else zone,
                      ent.entity_id if ent else None, list(evidence), esc)
            self._next_id += 1
            if ent is not None:
                ent.alerts.append({"rule_id": rule.rule_id, "name": rule.name, "time": hm(ts),
                                   "zone": zone_label(a.zone), "sev": sev_rank(sev)})
            alerts.append(a)
        alerts.sort(key=lambda a: sev_rank(a.severity), reverse=True)
        return alerts
