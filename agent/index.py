"""Frame-by-frame index (SQLite + FTS5).

Every frame is stored with its timestamp, telemetry, detections, events and
alerts, so the agent (and the dashboard) can ask:
  * by time   - "what happened between 22:00 and 02:00?" (wraps midnight)
  * by object - "show all truck events", "plate MH12FB1501"
  * by zone   - "everything at the fuel storage"
  * free text - full-text search over captions + object labels

SQLite is the prototype store; the schema maps 1:1 onto Postgres/Timescale
(+ a vector index for image embeddings) when scaling out.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading

from .config import DAY, zone_label

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames(
  frame_id INTEGER PRIMARY KEY, ts TEXT, hhmm TEXT, mission TEXT, zone TEXT, description TEXT,
  x REAL, y REAL, lat REAL, lon REAL, alt REAL, battery REAL, wind REAL,
  objects TEXT, n_alerts INTEGER DEFAULT 0, max_severity TEXT);
CREATE TABLE IF NOT EXISTS detections(
  id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, ts TEXT, zone TEXT, obj_class TEXT,
  subtype TEXT, label TEXT, color TEXT, make TEXT, model TEXT, plate TEXT, role TEXT,
  activity TEXT, entity_id TEXT, confidence REAL, attributes TEXT);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, frame_id INTEGER, entity_id TEXT,
  event_type TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS alerts(
  alert_id INTEGER PRIMARY KEY, ts TEXT, frame_id INTEGER, rule_id TEXT, rule TEXT, category TEXT,
  severity TEXT, sev_rank INTEGER, message TEXT, recommendation TEXT, zone TEXT, entity_id TEXT,
  evidence TEXT, escalated INTEGER);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(frame_id UNINDEXED, body);
CREATE INDEX IF NOT EXISTS ix_frames_ts ON frames(ts);
CREATE INDEX IF NOT EXISTS ix_det_ts ON detections(ts);
CREATE INDEX IF NOT EXISTS ix_det_obj ON detections(obj_class, subtype);
CREATE INDEX IF NOT EXISTS ix_det_ent ON detections(entity_id);
CREATE INDEX IF NOT EXISTS ix_alert_ts ON alerts(ts);
"""

# "truck" should also find pickups and box trucks, "people" finds persons, etc.
SYNONYMS = {
    "truck": ["truck", "pickup truck", "box truck"], "trucks": ["truck", "pickup truck", "box truck"],
    "pickup": ["pickup truck"], "car": ["car", "sedan", "suv", "hatchback"], "cars": ["car", "sedan", "suv", "hatchback"],
    "van": ["van"], "sedan": ["sedan"], "forklift": ["forklift"],
}
CLASS_WORDS = {
    "vehicle": "vehicle", "vehicles": "vehicle", "person": "person", "people": "person", "persons": "person",
    "human": "person", "humans": "person", "man": "person", "woman": "person", "intruder": "person",
    "animal": "animal", "animals": "animal", "wildlife": "animal", "hazard": "hazard", "hazards": "hazard",
}
SEV_ORDER = ["info", "low", "medium", "high", "critical"]


def to_ts(t: str | None) -> str | None:
    """'22:30' -> '2026-12-10 22:30:00'; full timestamps pass through."""
    if not t:
        return None
    t = t.strip()
    if re.fullmatch(r"\d{1,2}:\d{2}", t):
        h, m = t.split(":")
        return f"{DAY} {int(h):02d}:{m}:00"
    if re.fullmatch(r"\d{1,2}:\d{2}:\d{2}", t):
        return f"{DAY} {t.zfill(8)}"
    return t.replace("T", " ")


class FrameIndex:
    def __init__(self, path: str = ":memory:") -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    # ------------------------------------------------------------ writes
    def add(self, frame: dict, observations, events, alerts) -> None:
        t = frame["telemetry"]
        ts = frame["timestamp"].replace("T", " ")
        labels = [d.label for d, _ in observations]
        sev = max((a.severity for a in alerts), key=SEV_ORDER.index, default=None)
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (frame["frame_id"], ts, ts[11:16], t.get("mission"), t.get("zone"), frame["description"],
                 t.get("x_m"), t.get("y_m"), t.get("lat"), t.get("lon"), t.get("alt_m"),
                 t.get("battery_pct"), t.get("wind_mps"), ", ".join(labels), len(alerts), sev))
            for d, e in observations:
                self.db.execute(
                    "INSERT INTO detections(frame_id,ts,zone,obj_class,subtype,label,color,make,model,plate,role,"
                    "activity,entity_id,confidence,attributes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (frame["frame_id"], ts, d.zone, d.obj_class, d.subtype, d.label, d.color, d.make, d.model,
                     d.plate, d.role, d.activity, e.entity_id, d.confidence, json.dumps(d.attributes)))
            for ev in events:
                self.db.execute("INSERT INTO events(ts,frame_id,entity_id,event_type,message) VALUES (?,?,?,?,?)",
                                (ev.ts.isoformat(sep=" "), ev.frame_id, ev.entity_id, ev.event_type, ev.message))
            for a in alerts:
                self.db.execute(
                    "INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (a.alert_id, a.ts.isoformat(sep=" "), a.frame_id, a.rule_id, a.rule_name, a.category,
                     a.severity, SEV_ORDER.index(a.severity), a.message, a.recommendation, zone_label(a.zone),
                     a.entity_id, json.dumps(a.evidence_frames), int(a.escalated)))
            body = " ".join([frame["description"], " ".join(labels), (t.get("zone") or "").replace("_", " ")]
                            + [d.subtype + " " + (d.plate or "") for d, _ in observations])
            self.db.execute("INSERT INTO frames_fts(frame_id, body) VALUES (?,?)", (frame["frame_id"], body))

    # ------------------------------------------------------------ helpers
    def _q(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    @staticmethod
    def _time_clause(col: str, start, end, args: list) -> str:
        s, e = to_ts(start), to_ts(end)
        if s and e and s > e:                      # wraps midnight, e.g. 22:00 -> 02:00
            args += [s, e]
            return f" AND ({col} >= ? OR {col} <= ?)"
        out = ""
        if s:
            out += f" AND {col} >= ?"
            args.append(s)
        if e:
            out += f" AND {col} <= ?"
            args.append(e if len(e) > 16 and not e.endswith(":00") else e[:16] + ":59")
        return out

    @staticmethod
    def _obj_clause(obj: str | None, args: list, prefix: str = "d.") -> str:
        if not obj:
            return ""
        o = obj.lower().strip()
        if o in CLASS_WORDS:
            args.append(CLASS_WORDS[o])
            return f" AND {prefix}obj_class = ?"
        if re.fullmatch(r"[a-z]-\d{3}", o):                       # entity id, e.g. V-004
            args.append(o.upper())
            return f" AND {prefix}entity_id = ?"
        p = prefix
        hay = (f"lower({p}label || ' ' || {p}subtype || ' ' || ifnull({p}plate,'') || ' ' || "
               f"ifnull({p}color,'') || ' ' || ifnull({p}attributes,''))")
        conds = []
        for t in re.findall(r"[a-z0-9]+", o.replace("-", "")):    # every token must match
            if t in SYNONYMS:
                syn = SYNONYMS[t]
                conds.append("(" + " OR ".join([f"{p}subtype = ?"] * len(syn)) + f" OR {hay} LIKE ?)")
                args += syn + [f"%{t}%"]
            elif t in CLASS_WORDS:
                conds.append(f"{p}obj_class = ?")
                args.append(CLASS_WORDS[t])
            else:
                conds.append(f"{hay} LIKE ?")
                args.append(f"%{t}%")
        return " AND (" + " AND ".join(conds) + ")" if conds else ""

    # ------------------------------------------------------------ reads
    def frames(self, start=None, end=None, zone=None, obj=None, text=None, limit=500) -> list[dict]:
        args: list = []
        sql = "SELECT DISTINCT f.* FROM frames f"
        if obj:
            sql += " JOIN detections d ON d.frame_id = f.frame_id"
        if text:
            sql += " JOIN frames_fts s ON s.frame_id = f.frame_id"
        sql += " WHERE 1=1" + self._time_clause("f.ts", start, end, args)
        if zone:
            sql += " AND f.zone = ?"
            args.append(zone)
        sql += self._obj_clause(obj, args)
        if text:
            toks = re.findall(r"[a-zA-Z0-9]+", text)
            if toks:
                sql += " AND frames_fts MATCH ?"
                args.append(" ".join(f'"{t}"' for t in toks))
        sql += " ORDER BY f.ts LIMIT ?"
        args.append(limit)
        return self._q(sql, args)

    def detections(self, obj=None, start=None, end=None, zone=None, limit=500) -> list[dict]:
        args: list = []
        sql = "SELECT d.* FROM detections d WHERE 1=1" + self._time_clause("d.ts", start, end, args)
        if zone:
            sql += " AND d.zone = ?"
            args.append(zone)
        sql += self._obj_clause(obj, args) + " ORDER BY d.ts LIMIT ?"
        args.append(limit)
        return self._q(sql, args)

    def events(self, obj=None, start=None, end=None, entity_ids=None, limit=500) -> list[dict]:
        args: list = []
        sql = "SELECT e.* FROM events e WHERE 1=1" + self._time_clause("e.ts", start, end, args)
        if obj and not entity_ids:
            ents = {r["entity_id"] for r in self.detections(obj=obj)}
            if not ents:
                return []
            entity_ids = list(ents)
        if entity_ids:
            sql += f" AND e.entity_id IN ({','.join('?' * len(entity_ids))})"
            args += list(entity_ids)
        sql += " ORDER BY e.ts LIMIT ?"
        args.append(limit)
        return self._q(sql, args)

    def alerts(self, min_severity="info", start=None, end=None, category=None, limit=500) -> list[dict]:
        args: list = [SEV_ORDER.index(min_severity)]
        sql = "SELECT * FROM alerts WHERE sev_rank >= ?" + self._time_clause("ts", start, end, args)
        if category:
            sql += " AND category = ?"
            args.append(category)
        sql += " ORDER BY ts LIMIT ?"
        args.append(limit)
        rows = self._q(sql, args)
        for r in rows:
            r["evidence"] = json.loads(r["evidence"] or "[]")
        return rows

    def object_inventory(self, start=None, end=None) -> list[dict]:
        args: list = []
        sql = ("SELECT obj_class, subtype, COUNT(*) AS sightings, COUNT(DISTINCT entity_id) AS unique_objects,"
               " MIN(substr(ts,12,5)) AS first_seen, MAX(substr(ts,12,5)) AS last_seen FROM detections WHERE 1=1"
               + self._time_clause("ts", start, end, args) + " GROUP BY obj_class, subtype ORDER BY sightings DESC")
        return self._q(sql, args)

    def stats(self) -> dict:
        one = lambda s: self._q(s)[0]["n"]  # noqa: E731
        return {
            "frames": one("SELECT COUNT(*) n FROM frames"),
            "detections": one("SELECT COUNT(*) n FROM detections"),
            "objects": one("SELECT COUNT(DISTINCT entity_id) n FROM detections"),
            "vehicles": one("SELECT COUNT(DISTINCT entity_id) n FROM detections WHERE obj_class='vehicle'"),
            "people": one("SELECT COUNT(DISTINCT entity_id) n FROM detections WHERE obj_class='person'"),
            "events": one("SELECT COUNT(*) n FROM events"),
            "alerts": one("SELECT COUNT(*) n FROM alerts"),
            "critical": one("SELECT COUNT(*) n FROM alerts WHERE severity='critical'"),
            "high": one("SELECT COUNT(*) n FROM alerts WHERE severity='high'"),
            "first_ts": self._q("SELECT MIN(hhmm) n FROM frames")[0]["n"],
            "last_ts": self._q("SELECT MAX(hhmm) n FROM frames")[0]["n"],
        }
