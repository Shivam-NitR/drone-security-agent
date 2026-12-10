"""World model: persistent memory of every object across the whole video.

Single frames can tell you "a truck is at the gate". Only memory can tell you
"this is the same blue F150 entering for the 3rd time" or "this person has
been at the gate for 5 minutes". That is what this module adds.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from .config import DWELL_GAP_MIN, ENTRY_ZONES, REVISIT_GAP_MIN, zone_label
from .detector import Detection

NOTABLE_ACTIVITIES = {"climbing", "running", "unloading", "idling", "loitering", "parked", "working"}
PREFIX = {"vehicle": "V", "person": "P", "animal": "A", "hazard": "H", "scene": "S"}


def hm(ts: datetime) -> str:
    return ts.strftime("%H:%M")


@dataclass
class Entity:
    entity_id: str
    kind: str
    label: str
    first_seen: datetime
    last_seen: datetime
    zone: str | None
    zone_since: datetime
    activity: str = "present"
    role: str | None = None
    plate: str | None = None
    subtype: str = ""
    on_site: bool = False
    entries: int = 0
    visits: list = field(default_factory=list)       # [[enter_hhmm, exit_hhmm|None], ...]
    frame_ids: list = field(default_factory=list)
    zones_seen: list = field(default_factory=list)
    attributes: set = field(default_factory=set)
    alerts: list = field(default_factory=list)       # [{"rule_id","name","ts","zone"}]

    def dwell_min(self, now: datetime) -> float:
        return (now - self.zone_since).total_seconds() / 60

    def summary(self) -> dict:
        return {
            "entity_id": self.entity_id, "kind": self.kind, "label": self.label,
            "subtype": self.subtype, "plate": self.plate, "role": self.role,
            "first_seen": hm(self.first_seen), "last_seen": hm(self.last_seen),
            "sightings": len(self.frame_ids), "entries": self.entries,
            "visits": [f"{a}-{b or 'on site'}" for a, b in self.visits],
            "zones": [zone_label(z) for z in self.zones_seen],
            "alerts": len(self.alerts),
        }


@dataclass
class Event:
    ts: datetime
    frame_id: int
    entity_id: str
    event_type: str      # sighting | entry | exit | activity | wildlife
    message: str


class WorldModel:
    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self._by_sig: dict[str, str] = {}
        self._counter: dict[str, int] = {}

    # ---------- identity ----------
    @staticmethod
    def signatures(det: Detection) -> list[str]:
        """Keys that identify the same real-world object across frames."""
        if det.obj_class == "vehicle":
            sigs = []
            if det.plate and det.plate != "NONE":
                sigs.append(f"plate|{det.plate}")
            sigs.append(f"veh|{det.color}|{det.make}|{det.model}|{det.subtype}")
            return sigs
        if det.obj_class == "person":
            if det.count > 1:
                return [f"group|{det.role}|{det.clothing}|{det.zone}"]
            if det.clothing or det.role == "guard":
                return [f"person|{det.role}|{det.clothing}"]
            return [f"person|{det.role}|anon@{det.zone}"]
        return [f"{det.obj_class}|{det.subtype}@{det.zone}"]

    def _new_id(self, kind: str) -> str:
        p = PREFIX.get(kind, "X")
        self._counter[p] = self._counter.get(p, 0) + 1
        return f"{p}-{self._counter[p]:03d}"

    def resolve(self, det: Detection) -> Entity | None:
        for s in self.signatures(det):
            if s in self._by_sig:
                return self.entities[self._by_sig[s]]
        return None

    # ---------- update ----------
    def observe(self, ts: datetime, frame_id: int, det: Detection) -> tuple[Entity, Event | None]:
        ent = self.resolve(det)
        is_new = ent is None
        if is_new:
            ent = Entity(self._new_id(det.obj_class), det.obj_class, det.label, ts, ts,
                         det.zone, ts, det.activity, det.role, None, det.subtype)
            self.entities[ent.entity_id] = ent
        for s in self.signatures(det):
            self._by_sig[s] = ent.entity_id
        if det.plate and det.plate != "NONE":
            ent.plate = det.plate
        ent.attributes.update(det.attributes)

        gap = (ts - ent.last_seen).total_seconds() / 60
        prev_zone, prev_act = ent.zone, ent.activity
        if is_new or det.zone != ent.zone or gap > DWELL_GAP_MIN:
            ent.zone_since = ts
        ent.zone, ent.activity, ent.last_seen = det.zone, det.activity, ts
        ent.frame_ids.append(frame_id)
        if det.zone and det.zone not in ent.zones_seen:
            ent.zones_seen.append(det.zone)

        where, when = zone_label(det.zone), hm(ts)
        ev_type, msg = None, None
        if det.obj_class == "vehicle" and det.activity == "entering" and det.zone in ENTRY_ZONES:
            if not ent.on_site or gap > REVISIT_GAP_MIN or is_new:
                ent.entries += 1
                ent.on_site = True
                ent.visits.append([when, None])
                nth = {1: "1st", 2: "2nd", 3: "3rd"}.get(ent.entries, f"{ent.entries}th")
                plate = f" [{ent.plate}]" if ent.plate else ""
                ev_type, msg = "entry", f"{ent.label}{plate} entered via {where}, {when} ({nth} entry today)."
        elif det.activity == "exiting":
            if ent.on_site or is_new or prev_act != "exiting":
                ent.on_site = False
                if ent.visits and ent.visits[-1][1] is None:
                    ent.visits[-1][1] = when
                ev_type, msg = "exit", f"{ent.label} left via {where}, {when}."
        else:
            if det.obj_class == "vehicle":
                ent.on_site = True
            if is_new or det.zone != prev_zone or gap > 30:   # re-sighting after a long gap
                ev_type = "wildlife" if det.obj_class == "animal" else "sighting"
                verb = "observed at" if det.obj_class in ("scene", "hazard") else "spotted at"
                msg = f"{ent.label} {verb} {where}, {when}."
                if det.obj_class == "animal":
                    msg += " Wildlife - logged, no alert."
            elif det.activity != prev_act and det.activity in NOTABLE_ACTIVITIES:
                ev_type, msg = "activity", f"{ent.label} {det.activity} at {where}, {when}."
        event = Event(ts, frame_id, ent.entity_id, ev_type, msg) if msg else None
        return ent, event

    def find(self, text: str) -> list[Entity]:
        """Token match over label/type/plate: 'blue truck' finds the blue Ford F150 pickup truck."""
        toks = re.findall(r"[a-z0-9]+", text.lower().replace("-", ""))
        if not toks:
            return []
        hay = {e.entity_id: f"{e.label} {e.subtype} {e.plate or ''} {e.kind} {e.entity_id}".lower().replace("-", "")
               for e in self.entities.values()}
        scored = [(sum(t in hay[e.entity_id] for t in toks), len(e.frame_ids), e) for e in self.entities.values()]
        full = [s for s in scored if s[0] == len(toks)]
        pool = full or [s for s in scored if s[0] > 0]
        return [e for _, _, e in sorted(pool, key=lambda s: (-s[0], -s[1]))]
