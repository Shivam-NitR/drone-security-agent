"""The analyst agent: video summary, recommendations and follow-up Q&A.

Q&A is a tool-using loop: the LLM never sees the whole day. It decides which
index queries to run (search_frames, get_alerts, get_events, get_entity, ...),
reads the results, and answers with cited frame ids. That keeps the prompt
small no matter how long the video is (the scaling story), and every answer
is grounded in indexed data (the hallucination story).

Without an LLM key, a deterministic intent router calls the SAME tools.
"""
from __future__ import annotations

import json
import re

from .config import DAY, SITE_NAME, ZONES, zone_label
from .detector import ANIMALS, COLORS, MAKES, MODELS, VEHICLE_TYPES
from .llm import LLM
from .pipeline import SecurityAgent

SEV = ["info", "low", "medium", "high", "critical"]
STOP = set("the a an of in on at to was were is are did do does what which who when where how many much any "
           "there show me all list give tell about for from and or with by this that it its video drone today "
           "events event frames frame please".split())


ZONE_WORDS = [("fuel", "fuel_storage"), ("tank", "fuel_storage"), ("gate", "main_gate"), ("roof", "warehouse_roof"),
              ("parking", "parking_lot"), ("loading", "loading_dock"), ("garage", "garage"), ("office", "office_entrance"),
              ("north", "perimeter_north"), ("east", "perimeter_east"), ("fire lane", "fire_lane"), ("dock", "dock")]


def find_zone(q: str) -> str | None:
    for w, z in ZONE_WORDS:
        if w in q:
            return z
    return None


def _zone(z: str | None) -> str | None:
    if not z:
        return None
    k = z.lower().strip().replace(" ", "_")
    if k in ZONES:
        return k
    for key, v in ZONES.items():
        if z.lower() in v["label"] or v["label"] in z.lower():
            return key
    return None


_ARG_KEYS = ("args", "arguments", "parameters", "params", "input")


def _tool_args(out: dict) -> dict:
    """The model's tool arguments, wherever it put them."""
    for k in _ARG_KEYS:
        if k in out:
            v = out[k]
            if isinstance(v, str):
                try:
                    v = json.loads(v)
                except json.JSONDecodeError:
                    v = {}
            return v if isinstance(v, dict) else {}
    return {k: v for k, v in out.items() if k not in ("tool", "answer", "frames")}


class Analyst:
    def __init__(self, agent: SecurityAgent, llm: LLM | None = None) -> None:
        self.agent, self.idx, self.world = agent, agent.index, agent.world
        self.llm = llm or LLM()
        self.tools = {
            "search_frames": (self.t_search_frames,
                              "search_frames(object?, start?, end?, zone?, text?) -> indexed frames with captions"),
            "get_alerts": (self.t_get_alerts, "get_alerts(min_severity?='low', start?, end?, category?) -> alerts"),
            "get_events": (self.t_get_events, "get_events(object?, start?, end?) -> event log lines"),
            "get_entity": (self.t_get_entity,
                           "get_entity(name) -> tracked object memory: visits, entries, zones, first/last seen"),
            "object_inventory": (self.t_inventory, "object_inventory(start?, end?) -> counts of every object type"),
            "day_overview": (self.t_overview, "day_overview() -> stats, alert counts, tracked objects"),
        }

    # ================================================================ tools
    def t_search_frames(self, object=None, start=None, end=None, zone=None, text=None, limit=25):
        rows = self.idx.frames(start, end, _zone(zone), object, text)
        out = {"total": len(rows), "frames": [
            {"frame_id": r["frame_id"], "time": r["hhmm"], "zone": zone_label(r["zone"]),
             "caption": r["description"], "objects": r["objects"], "alert": r["max_severity"]}
            for r in rows[:limit]]}
        if len(rows) > limit:
            out["note"] = (f"Results truncated: showing the first {limit} of {len(rows)} frames in time order. "
                           "Do not draw conclusions about frames not shown; add start/end, zone, object or text.")
        return out

    def t_get_alerts(self, min_severity="low", start=None, end=None, category=None):
        rows = self.idx.alerts(min_severity if min_severity in SEV else "low", start, end, category)
        return {"total": len(rows), "alerts": [
            {"time": r["ts"][11:16], "severity": r["severity"], "rule": r["rule"], "message": r["message"],
             "recommendation": r["recommendation"], "frame_id": r["frame_id"]} for r in rows]}

    def t_get_events(self, object=None, start=None, end=None):
        rows = self.idx.events(object, start, end)
        return {"total": len(rows), "events": [
            {"time": r["ts"][11:16], "type": r["event_type"], "message": r["message"], "frame_id": r["frame_id"],
             "entity_id": r["entity_id"]} for r in rows[:60]]}

    def t_get_entity(self, name=""):
        ents = self.world.find(name) or self.world.find(name.split()[-1] if name else "")
        return {"matches": [e.summary() | {"frame_ids": e.frame_ids[:30]} for e in ents[:8]]}

    def t_inventory(self, start=None, end=None):
        return {"objects": self.idx.object_inventory(start, end)}

    def t_overview(self):
        s = self.idx.stats()
        return {"site": SITE_NAME, "date": DAY, "stats": s,
                "alerts_by_severity": {k: len(self.idx.alerts(k)) - len(self.idx.alerts(SEV[SEV.index(k) + 1]))
                                       if k != "critical" else len(self.idx.alerts("critical")) for k in SEV[1:]},
                "tracked_objects": [f"{e.entity_id} {e.label} ({e.kind}, {len(e.frame_ids)} sightings,"
                                    f" {e.entries} entries)" for e in self.world.entities.values()]}

    def call_tool(self, name: str, args: dict) -> dict:
        fn = self.tools.get(name, (None,))[0]
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            clean = {k: v for k, v in (args or {}).items() if v not in (None, "", [])}
            return fn(**clean)
        except TypeError as e:
            return {"error": f"bad arguments: {e}"}

    # ================================================================ Q&A
    def system_prompt(self) -> str:
        tools = "\n".join(f"- {d}" for _, d in self.tools.values())
        zones = ", ".join(v["label"] for v in ZONES.values())
        return f"""You are the Drone Security Analyst agent for {SITE_NAME}.
A docked drone patrolled the site on {DAY}. Every frame was captioned, objects were tracked across
frames, security/safety rules raised alerts, and everything was indexed. Answer the operator's
question using ONLY data returned by tools.

Tools:
{tools}
Arguments: times are 24h "HH:MM" (a start later than end wraps past midnight, e.g. 22:00-06:00 = night).
object can be a class (person, vehicle, animal), a type (truck, sedan, van), a description
("blue ford f150", "red jacket") or a plate. Zones: {zones}.

Always filter: e.g. "who was near the fuel storage after 10 pm?" ->
  {{"tool": "search_frames", "args": {{"zone": "fuel storage", "start": "22:00", "end": "06:00"}}}}
If a result says it was truncated, narrow the search instead of answering from the partial list.

Reply with JSON only, one of:
  {{"tool": "<tool name>", "args": {{...}}}}
  {{"answer": "<concise markdown answer>", "frames": [<frame ids you relied on>]}}
Rules: call at least one tool before answering; at most 4 tool calls; quote times (HH:MM);
never invent objects or times; if the data does not contain the answer, say so. When the
question is about risk, end with one practical recommendation."""

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        if self.llm.available:
            res = self._ask_llm(question, history or [])
            if res:
                return res
        res = self._ask_rules(question)
        if self.llm.available:   # never fall back silently: say why
            why = (self.llm.last_error or "no usable answer within the tool budget")[:120]
            res["note"] = f"LLM agent unavailable ({why}); answered with the rule-based router."
        return res

    def _ask_llm(self, question: str, history: list[dict]) -> dict | None:
        ctx = ""
        for h in history[-3:]:
            ctx += f"Earlier Q: {h['q']}\nEarlier A: {h['a'][:400]}\n"
        msgs = [{"role": "user", "text": (ctx + "\n" if ctx else "") + f"Question: {question}"}]
        trace = []
        for step in range(6):
            if step == 5:
                msgs.append({"role": "user", "text": "Tool budget used. Give the final answer JSON now."})
            out = self.llm.chat_json(msgs, self.system_prompt())
            if out is None:
                return None
            if out.get("answer"):
                return {"answer": str(out["answer"]), "frames": out.get("frames", []), "trace": trace, "mode": "llm"}
            if "tool" in out and len(trace) < 4:
                args = _tool_args(out)
                msgs.append({"role": "model", "text": json.dumps(out)})
                if any(t["tool"] == out["tool"] and t["args"] == args for t in trace):
                    msgs.append({"role": "user", "text": "You already called that tool with those exact arguments. "
                                 "Use different filters (start/end, zone, object, text) or give the final answer."})
                    continue
                result = self.call_tool(out["tool"], args)
                trace.append({"tool": out["tool"], "args": args, "result": _preview(result)})
                msgs.append({"role": "user", "text": f"TOOL RESULT {out['tool']}: {json.dumps(result, default=str)[:7000]}"})
            else:
                msgs.append({"role": "user", "text": "Give the final answer JSON now."})
        return None

    # ---------------------------------------------------------------- rule-based router
    def _ask_rules(self, question: str) -> dict:
        q = question.lower()
        start, end = parse_window(q)
        obj = self._find_object(q)
        zone = find_zone(q)
        trace: list[dict] = []

        def run(_tool, **args):
            r = self.call_tool(_tool, args)
            trace.append({"tool": _tool, "args": {k: v for k, v in args.items() if v}, "result": _preview(r)})
            return r

        frames: list[int] = []
        win = f" between {start} and {end}" if start or end else ""
        if not zone and re.search(r"what (objects|things)|which objects|what (did|do|does) (you|the drone|it) see|inventory|"
                     r"what was (seen|in the video)|objects (were|are|in)", q):
            inv = run("object_inventory", start=start, end=end)["objects"]
            lines = [f"- **{o['subtype']}** ({o['obj_class']}): {o['unique_objects']} unique, {o['sightings']} "
                     f"sightings, {o['first_seen']}-{o['last_seen']}" for o in inv]
            ans = f"Objects detected{win}:\n" + "\n".join(lines) if lines else f"No objects detected{win}."
        elif re.search(r"recommend|what should|actions?\b|next steps|advice|to ?do", q):
            recs = self.recommendations()
            run("get_alerts", min_severity="high")
            ans = "Recommended actions:\n" + "\n".join(f"- **{r['priority']} {r['title']}** - {r['detail']}" for r in recs)
        elif obj and re.search(r"how many times|how often|visit|enter|came|come|return", q):
            ent = run("get_entity", name=obj)["matches"]
            if ent:
                e = ent[0]
                frames = e["frame_ids"]
                ans = (f"**{e['label']}**{' [' + e['plate'] + ']' if e['plate'] else ''} entered **{e['entries']} "
                       f"time(s)** today. Visits: {', '.join(e['visits']) or 'none logged'}. Seen {e['sightings']} times "
                       f"at {', '.join(e['zones'])} (first {e['first_seen']}, last {e['last_seen']}).")
            else:
                ans = f"I have no tracked object matching '{obj}'."
        elif re.search(r"alert|suspicious|incident|threat|danger|unsafe|safety|security|risk|wrong|emergenc|critical|intru", q):
            cat = "safety" if re.search(r"safety|unsafe|hazard", q) else None
            al = run("get_alerts", min_severity="medium" if not re.search(r"all alert", q) else "low",
                     start=start, end=end, category=cat)["alerts"]
            if zone:
                al = [a for a in al if zone_label(zone) in a["message"] or zone_label(zone) in a["recommendation"]]
                win += f" at the {zone_label(zone)}"
            frames = [a["frame_id"] for a in al]
            if al:
                ans = f"{len(al)} alert(s){win}:\n" + "\n".join(
                    f"- `{a['time']}` **{a['severity'].upper()}** {a['message']}" for a in al)
                top = max(al, key=lambda a: SEV.index(a["severity"]))
                ans += f"\n\n**Recommendation:** {top['recommendation']}"
            else:
                ans = f"No alerts{win}."
        elif re.search(r"summar|what happened|overview|brief|recap|report", q) and not obj:
            if start or end:
                ev = run("get_events", start=start, end=end)["events"]
                al = run("get_alerts", min_severity="medium", start=start, end=end)["alerts"]
                ans = (f"{len(ev)} events and {len(al)} alerts{win}.\n" +
                       "\n".join(f"- `{e['time']}` {e['message']}" for e in ev[:25]))
            else:
                run("day_overview")
                ans = self.summary()["text"]
        elif obj:
            ev = run("get_events", object=obj, start=start, end=end)["events"]
            fr = run("search_frames", object=obj, start=start, end=end)
            frames = [f["frame_id"] for f in fr["frames"]]
            if ev:
                ans = f"**{len(ev)} logged events** for '{obj}'{win}:\n" + "\n".join(
                    f"- `{e['time']}` {e['message']}" for e in ev)
            elif fr["total"]:
                ans = f"{fr['total']} frames contain '{obj}'{win}:\n" + "\n".join(
                    f"- `{f['time']}` (frame {f['frame_id']}) {f['caption']}" for f in fr["frames"])
            else:
                ans = f"No '{obj}' found{win}."
        elif zone:
            fr = run("search_frames", zone=zone, start=start, end=end, limit=500)
            hits = [f for f in fr["frames"] if f["objects"]]
            frames = [f["frame_id"] for f in hits]
            ans = (f"{len(hits)} of {fr['total']} frames at the {zone_label(zone)}{win} contained objects:\n" +
                   "\n".join(f"- `{f['time']}` (frame {f['frame_id']}) {f['caption']}"
                             + (f" - **{f['alert']} alert**" if f["alert"] else "") for f in hits[:25])
                   if hits else f"The {zone_label(zone)} was quiet{win}: {fr['total']} frames, no objects detected.")
        elif start or end:
            ev = run("get_events", start=start, end=end)["events"]
            ans = f"{len(ev)} events{win}:\n" + "\n".join(f"- `{e['time']}` {e['message']}" for e in ev[:30])
        else:
            words = [w for w in re.findall(r"[a-z0-9]+", q) if w not in STOP and len(w) > 2]
            fr = {"total": 0, "frames": []}
            for w in words:                       # widest single keyword that hits
                r = run("search_frames", text=w)
                if r["total"]:
                    fr = r
                    break
            frames = [f["frame_id"] for f in fr["frames"]]
            ans = (f"Found {fr['total']} matching frames:\n" + "\n".join(
                f"- `{f['time']}` (frame {f['frame_id']}, {f['zone']}) {f['caption']}" for f in fr["frames"][:15])
                   if fr["total"] else "I could not find anything in the index for that. Try asking about "
                                       "alerts, a vehicle, a person, a zone or a time window.")
        return {"answer": ans, "frames": frames[:30], "trace": trace, "mode": "rules"}

    def _find_object(self, q: str) -> str | None:
        qq = q.replace("-", "")
        for e in self.world.entities.values():
            if e.plate and e.plate.lower() in qq.replace(" ", ""):
                return e.plate
        for k in MODELS:
            if k != "ace" and re.search(rf"\b{re.escape(k.replace('-', ''))}\b", qq):
                return k.replace("-", "")
        types = "|".join(t for t in VEHICLE_TYPES if t != "vehicle")
        m = re.search(rf"\b({'|'.join(COLORS)}) ({types})s?\b", q)
        if m:
            return f"{m.group(1)} {m.group(2)}"
        m = re.search(r"\b(?:in|wearing) (?:an? |the )?((?:[a-z-]+ )?(?:hoodie|jacket|vest|uniform|coat))\b", q)
        if m:
            return m.group(1)
        for k in MAKES:
            if re.search(rf"\b{k}\b", q):
                return k
        for t in ["truck", "trucks", "pickup", "van", "sedan", "car", "cars", "forklift", "box truck",
                  "vehicle", "vehicles", "person", "people", "persons", "intruder", "animal", "animals",
                  "wildlife", *ANIMALS, "smoke", "fire", "guard", "worker"]:
            if re.search(rf"\b{t}\b", q):
                return {"guard": "security guard", "worker": "worker"}.get(t, t)
        return None

    # ================================================================ summary + recommendations
    def digest(self) -> dict:
        s = self.idx.stats()
        alerts = self.idx.alerts("medium")
        top = sorted(alerts, key=lambda a: -a["sev_rank"])[:6]
        repeat = [e for e in self.world.entities.values() if e.entries >= 2]
        return {"stats": s, "top_alerts": [f"{a['ts'][11:16]} {a['severity']}: {a['message']}" for a in top],
                "repeat_vehicles": [f"{e.label} entered {e.entries}x ({', '.join(v[0] for v in e.visits)})"
                                    for e in repeat]}

    def summary(self) -> dict:
        d = self.digest()
        if self.llm.available:
            txt = self.llm.chat([{"role": "user", "text":
                                  "Facts from a drone security patrol day:\n" + json.dumps(d, indent=1) +
                                  "\n\nWrite ONE sentence (max 45 words) summarising the day for the property "
                                  "owner. Name the most serious incidents with their times. No preamble."}],
                                temperature=0.3)
            if txt:
                return {"text": txt.strip().strip('"'), "mode": "llm"}
        s = d["stats"]
        crit = self.idx.alerts("critical")[:3]
        crit_txt = ", ".join(f"{a['rule'].lower()} at the {a['zone']} ({a['ts'][11:16]})" for a in crit)
        rep = max(self.world.entities.values(), key=lambda e: e.entries, default=None)
        rep_txt = f"; a {rep.label} entered {rep.entries} times" if rep and rep.entries >= 2 else ""
        text = (f"Over {s['frames']} patrol frames ({s['first_ts']}-{s['last_ts']}) the drone tracked "
                f"{s['vehicles']} vehicles and {s['people']} people and raised {s['alerts']} alerts"
                + (f", the most serious being {crit_txt}" if crit_txt else "") + rep_txt + ".")
        return {"text": text, "mode": "rules"}

    def recommendations(self) -> list[dict]:
        alerts = self.idx.alerts("low")
        recs = []
        seen = set()
        for a in sorted(alerts, key=lambda a: (-a["sev_rank"], a["ts"])):
            if a["rule_id"] in seen or a["sev_rank"] < 3:
                continue
            seen.add(a["rule_id"])
            recs.append({"priority": "P1" if a["severity"] == "critical" else "P2", "title": a["rule"],
                         "detail": f"{a['recommendation']} (triggered {a['ts'][11:16]}, {a['zone']})"})
        sec = [a for a in alerts if a["category"] == "security" and a["sev_rank"] >= 2]
        night = [a for a in sec if a["ts"][11:13] >= "22" or a["ts"][11:13] < "06"]
        if sec and len(night) / len(sec) >= 0.5:
            recs.append({"priority": "P2", "title": "Shift patrols to night hours",
                         "detail": f"{len(night)} of {len(sec)} security alerts happened between 22:00 and 06:00. "
                                   "Add drone patrols at 23:00, 01:00 and 03:00, and keep the gate floodlight on."})
        for e in self.world.entities.values():
            if e.entries >= 3:
                recs.append({"priority": "P3", "title": f"Verify repeat visitor {e.label}",
                             "detail": f"{e.plate or 'Unknown plate'} entered {e.entries} times "
                                       f"({', '.join(v[0] for v in e.visits)}). Add it to the known-vehicle list "
                                       "if expected; otherwise check why."})
        bat = [a for a in alerts if a["rule_id"] == "OPS-01"]
        if bat:
            recs.append({"priority": "P3", "title": "Re-plan long missions",
                         "detail": "Battery fell below 20% on the extended afternoon patrol. Split it into two flights "
                                   "or schedule a dock battery swap mid-mission."})
        return recs


def parse_window(q: str) -> tuple[str | None, str | None]:
    T = r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?"

    def hhmm(h, m, ap):
        h, m = int(h), int(m or 0)
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        return f"{h % 24:02d}:{m:02d}"

    m = re.search(rf"(?:between|from)\s+{T}\s*(?:and|to|-|until)\s*{T}", q)
    if m:
        return hhmm(*m.group(1, 2, 3)), hhmm(*m.group(4, 5, 6))
    m = re.search(rf"(?:after|since)\s+{T}", q)
    if m and (m.group(2) or m.group(3)):
        return hhmm(*m.group(1, 2, 3)), "23:59"
    m = re.search(rf"before\s+{T}", q)
    if m and (m.group(2) or m.group(3)):
        return "00:00", hhmm(*m.group(1, 2, 3))
    m = re.search(rf"\bat\s+{T}", q)
    if m and (m.group(2) or m.group(3)):
        t = hhmm(*m.group(1, 2, 3))
        return t, t
    if "midnight" in q:
        return "23:30", "00:30"
    if re.search(r"\b(night|overnight|after hours|after dark|late)\b", q):
        return "22:00", "06:00"
    if "morning" in q:
        return "06:00", "12:00"
    if "afternoon" in q:
        return "12:00", "17:00"
    if "evening" in q:
        return "17:00", "22:00"
    return None, None


def _short(a: dict) -> str:
    msg = re.sub(r"\s*(Same subject earlier|Also matched):.*$", "", a["message"])
    return msg.rstrip(".")


def _preview(r: dict) -> str:
    s = json.dumps(r, default=str)
    return s if len(s) < 600 else s[:600] + " ..."
