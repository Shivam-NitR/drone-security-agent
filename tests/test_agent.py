"""Behaviour tests for the Drone Security Analyst Agent.

Run: python -m pytest -q
Groups: perception, memory/tracking, alert rules, dynamic & emergency inputs,
false-positive control, index queries, analyst Q&A.
"""
import os
import time

import pytest

os.environ["GEMINI_API_KEY"] = ""   # tests must be deterministic: no LLM

from agent.analyst import Analyst, parse_window          # noqa: E402
from agent.detector import detect                         # noqa: E402
from agent.pipeline import SecurityAgent                  # noqa: E402
from sim.scenario import build_frames                     # noqa: E402


@pytest.fixture(scope="module")
def day():
    return SecurityAgent().run(build_frames())


def alerts_by(agent, rule_id):
    return [a for a in agent.index.alerts("info") if a["rule_id"] == rule_id]


def frame(fid, hhmm, zone, text, **tel):
    t = {"zone": zone, "mission": "test", "alt_m": 45, "battery_pct": 90, "wind_mps": 3}
    t.update(tel)
    return {"frame_id": fid, "timestamp": f"2026-12-10T{hhmm}:00", "description": text, "telemetry": t}


# ------------------------------------------------------------------ perception
def test_truck_parsed_correctly():
    d = detect("Blue Ford F150 pickup truck entering through the main gate, plate MH12FB1501", "main_gate")
    assert len(d) == 1
    v = d[0]
    assert (v.obj_class, v.color, v.make, v.model, v.subtype, v.plate, v.activity) == \
           ("vehicle", "blue", "Ford", "F150", "pickup truck", "MH12FB1501", "entering")
    assert v.label == "Blue Ford F150"


def test_multiple_objects_in_one_frame():
    d = detect("Two workers in orange hi-vis vests unloading crates from the blue Ford F150 pickup truck")
    kinds = {x.obj_class for x in d}
    assert kinds == {"person", "vehicle"}
    p = next(x for x in d if x.obj_class == "person")
    assert p.count == 2 and p.role == "staff" and p.clothing == "orange hi-vis vest"


def test_negations_and_false_friends():
    assert detect("Damaged section of fence, no people visible")[0].subtype == "fence_damage"
    assert all(x.obj_class != "person" for x in detect("Damaged section of fence, no people visible"))
    assert all(x.obj_class != "hazard" for x in detect("Silver Toyota Corolla parked in the fire lane"))
    assert all(x.obj_class != "hazard" for x in detect("Worker using a fire extinguisher"))
    assert detect("Black sedan idling, engine running")[0].activity == "idling"
    assert detect("Fuel storage area clear, no smoke visible") == []


# ------------------------------------------------------------------ memory / context
def test_truck_logged_and_tracked_across_visits(day):
    f150 = day.world.find("ford f150")[0]
    assert f150.entries == 3
    assert [v[0] for v in f150.visits] == ["09:15", "14:10", "17:40"]
    msgs = [e["message"] for e in day.index.events("f150")]
    assert "Blue Ford F150 spotted at garage, 12:00." in msgs
    assert any("2nd entry today" in m for m in msgs)


def test_plate_less_mentions_resolve_to_same_vehicle(day):
    # "Blue Ford F150 pickup truck parked at the garage" has no plate but is the same truck
    assert len(day.world.find("blue ford f150")) == 1


# ------------------------------------------------------------------ alert rules
def test_alert_raised_at_midnight(day):
    a = alerts_by(day, "SEC-02")[0]
    assert a["ts"].endswith("00:01:00") and a["zone"] == "main gate" and a["severity"] == "high"


def test_loitering_detected_after_dwell(day):
    a = alerts_by(day, "SEC-03")[0]
    assert a["ts"][11:16] == "00:06" and "since 00:01" in a["message"] and a["severity"] == "high"


def test_breach_alert_links_earlier_context(day):
    a = alerts_by(day, "SEC-01")[0]
    assert a["severity"] == "critical"
    assert "loitering at main gate 00:06" in a["message"]      # cross-frame reasoning


def test_duplicate_alerts_suppressed(day):
    # person was at the gate after hours for 6 frames -> one after-hours alert, not six
    assert len([a for a in alerts_by(day, "SEC-02") if a["ts"] < "2026-12-10 01:00"]) == 1


def test_escalation_on_rising_severity(day):
    bat = alerts_by(day, "OPS-01")
    assert [b["severity"] for b in bat] == ["medium", "high"] and bat[1]["escalated"] == 1


def test_repeat_vehicle_alert(day):
    a = alerts_by(day, "SEC-09")
    assert len(a) == 1 and "3 times" in a[0]["message"] and a[0]["ts"][11:16] == "17:40"


def test_safety_and_ops_alerts(day):
    assert alerts_by(day, "SAF-01")[0]["severity"] == "critical"            # smoke
    assert alerts_by(day, "SAF-02")[-1]["severity"] == "high"               # no harness near edge
    assert alerts_by(day, "SAF-03")                                         # fire lane
    assert alerts_by(day, "OPS-02") and alerts_by(day, "OPS-03")            # wind, altitude


def test_restricted_zone_at_night_with_jerry_can_is_critical(day):
    a = alerts_by(day, "SEC-04")[0]
    assert a["severity"] == "critical" and "jerry can" in a["message"]


# ------------------------------------------------------------------ false positives
def test_wildlife_does_not_alert(day):
    fox_frames = {f["frame_id"] for f in day.index.frames(obj="fox")}
    assert fox_frames and not any(a["frame_id"] in fox_frames for a in day.index.alerts("info"))


def test_staff_and_guards_do_not_trigger_intruder_rules(day):
    guard_alerts = [a for a in day.index.alerts("info") if "Security guard" in a["message"]]
    assert guard_alerts == []
    assert not [a for a in alerts_by(day, "SEC-04") if "Worker" in a["message"]]   # extinguisher worker


# ------------------------------------------------------------------ dynamic / emergency inputs
def test_dynamic_fire_emergency():
    ag = SecurityAgent()
    r = ag.process(frame(1, "13:00", "garage", "Flames and thick smoke coming out of the garage"))
    assert r.alerts and r.alerts[0].severity == "critical" and r.alerts[0].rule_id == "SAF-01"


def test_dynamic_daytime_person_is_not_after_hours():
    ag = SecurityAgent()
    r = ag.process(frame(1, "11:00", "parking_lot", "Person in grey shirt walking across the parking lot"))
    assert r.alerts == []


def test_low_confidence_caption_downgraded_not_dropped():
    ag = SecurityAgent()
    r = ag.process(frame(1, "02:30", "perimeter_east", "Blurry figure, possibly a person near the east fence"))
    assert r.alerts and r.alerts[0].severity == "medium"           # high -> medium
    assert "low-confidence" in r.alerts[0].message


def test_garbage_input_does_not_crash():
    ag = SecurityAgent()
    r = ag.process(frame(1, "09:00", "dock", "@@@ ### 123"))
    assert r.detections == [] and r.alerts == []


def test_out_of_order_and_new_object_streams():
    ag = SecurityAgent()
    ag.run([frame(2, "23:10", "main_gate", "Grey van with no number plate idling at the main gate"),
            frame(1, "23:00", "main_gate", "Main gate closed")])
    assert ag.index.alerts("info")[0]["rule_id"] == "SEC-05"


# ------------------------------------------------------------------ index
def test_query_all_truck_events(day):
    labels = {d["label"] for d in day.index.detections(obj="truck")}
    assert labels == {"Blue Ford F150", "White box truck"}


def test_query_by_time_window_wraps_midnight(day):
    rows = day.index.frames(start="22:00", end="00:30", obj="person")
    hh = {r["hhmm"] for r in rows}
    assert "00:01" in hh and "23:45" in hh and not any("06:00" <= h < "22:00" for h in hh)


def test_full_text_search(day):
    assert [r["hhmm"] for r in day.index.frames(text="jerry can")][:1] == ["23:45"]


def test_query_by_plate_and_zone(day):
    assert len(day.index.detections(obj="MH12FB1501")) >= 3
    assert {r["zone"] for r in day.index.frames(zone="fuel_storage")} == {"fuel_storage"}


# ------------------------------------------------------------------ analyst (no LLM)
def test_followup_what_objects(day):
    ans = Analyst(day).ask("What objects were in the video?")["answer"]
    for word in ("pickup truck", "fox", "smoke", "person"):
        assert word in ans


def test_followup_visit_count(day):
    ans = Analyst(day).ask("How many times did the blue truck enter?")["answer"]
    assert "3 time" in ans and "MH12FB1501" in ans


def test_followup_uses_tools_and_grounds_answer(day):
    r = Analyst(day).ask("Any suspicious activity at night?")
    assert r["trace"][0]["tool"] == "get_alerts" and "PERIMETER BREACH" in r["answer"]


def test_summary_is_one_sentence(day):
    s = Analyst(day).summary()["text"]
    assert s.count(". ") == 0 and s.endswith(".") and "3 times" in s


@pytest.mark.parametrize("q,expected", [
    ("between 10 pm and 2 am", ("22:00", "02:00")),
    ("after 18:30", ("18:30", "23:59")),
    ("at night", ("22:00", "06:00")),
    ("how many times", (None, None)),
])
def test_time_window_parsing(q, expected):
    assert parse_window(q) == expected


def test_forced_entry_attempt_is_critical_at_night():
    ag = SecurityAgent()
    r = ag.process(frame(1, "02:40", "office_entrance",
                         "Person in black jacket wearing a mask trying the office entrance door"))
    a = r.alerts[0]
    assert a.rule_id == "SEC-10" and a.severity == "critical" and "face covered" in a.message
    assert "after-hours person" in a.message                    # overlapping rule merged, not duplicated


# ------------------------------------------------------------------ LLM agent loop (scripted fake LLM)
class FakeLLM:
    """Plays the LLM's side of the tool loop so the agent logic is tested without a network call."""
    available = True
    last_error = None

    def __init__(self, script):
        self.script, self.seen = list(script), []

    def chat_json(self, messages, system=""):
        self.seen.append(messages[-1]["text"])
        return self.script.pop(0)

    def chat(self, *a, **k):
        return "One sentence summary."


def test_llm_agent_calls_tools_then_answers(day):
    fake = FakeLLM([{"tool": "get_entity", "args": {"name": "blue ford f150"}},
                    {"answer": "It entered 3 times.", "frames": [1]}])
    r = Analyst(day, fake).ask("How often did the F150 come?")
    assert r["mode"] == "llm" and r["answer"] == "It entered 3 times."
    assert r["trace"][0]["tool"] == "get_entity"
    assert '"entries": 3' in fake.seen[1]                       # tool result was fed back to the model


def test_llm_tool_args_under_other_key_names_are_used(day):
    """Live bug: Gemini put its filters under "arguments", the agent read only "args", so it searched with
    no filters, saw the first 25 frames after midnight, and wrongly said nobody was at the fuel storage at night."""
    for out in ({"tool": "search_frames", "arguments": {"zone": "fuel storage", "start": "22:00", "end": "06:00"}},
                {"tool": "search_frames", "parameters": '{"zone": "fuel storage", "start": "22:00", "end": "06:00"}'},
                {"tool": "search_frames", "zone": "fuel storage", "start": "22:00", "end": "06:00"}):
        fake = FakeLLM([out, {"answer": "Person in red jacket at 23:45.", "frames": [385]}])
        r = Analyst(day, fake).ask("Who was near the fuel storage after 10 pm?")
        assert r["trace"][0]["args"] == {"zone": "fuel storage", "start": "22:00", "end": "06:00"}
        assert "red jacket" in fake.seen[1] and "23:45" in fake.seen[1]   # the right frames reached the model


def test_truncated_search_tells_the_model_to_narrow_it(day):
    fake = FakeLLM([{"tool": "search_frames", "args": {}}, {"answer": "x", "frames": []}])
    Analyst(day, fake).ask("Who was near the fuel storage after 10 pm?")
    assert "truncated" in fake.seen[1] and "399" in fake.seen[1]


def test_repeated_identical_tool_call_is_not_rerun(day):
    same = {"tool": "search_frames", "args": {"object": "truck"}}
    fake = FakeLLM([same, same, {"answer": "x", "frames": []}])
    r = Analyst(day, fake).ask("Show all truck events")
    assert len(r["trace"]) == 1 and "already" in fake.seen[2].lower()


def test_llm_failure_falls_back_to_rules(day):
    fake = FakeLLM([None])
    r = Analyst(day, fake).ask("What objects were in the video?")
    assert r["mode"] == "rules" and "pickup truck" in r["answer"]


def test_llm_client_skips_retired_and_busy_models(monkeypatch):
    """Real failure seen in testing: default model 404 (retired for new keys), next one 503 (overloaded)."""
    from agent import llm as llm_mod

    class Resp:
        def __init__(self, code, payload=None):
            self.status_code, self._p, self.text = code, payload, str(payload)

        def json(self):
            return self._p

    calls = []

    def fake_post(url, **kw):
        calls.append(url.split("/models/")[1].split(":")[0])
        if len(calls) == 1:
            return Resp(404, {"error": "retired"})
        if len(calls) == 2:
            return Resp(503, {"error": "busy"})
        return Resp(200, {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]})

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    c = llm_mod.LLM(api_key="test")
    assert c.chat([{"role": "user", "text": "hi"}]) == "OK"
    assert len(set(calls)) == 3 and c.model == calls[-1]


def test_llm_client_retries_empty_reply_then_parses(monkeypatch):
    """Seen on the deployed app: a reply with no text made the agent fall back silently."""
    from agent import llm as llm_mod

    class Resp:
        status_code, text = 200, ""

        def __init__(self, parts):
            self._p = {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]}

        def json(self):
            return self._p

    replies = [Resp([]), Resp([{"text": '{"answer": "ok"}'}])]
    monkeypatch.setattr(llm_mod.requests, "post", lambda url, **kw: replies.pop(0))
    assert llm_mod.LLM(api_key="test").chat_json([{"role": "user", "text": "q"}]) == {"answer": "ok"}


def test_fallback_always_explains_itself(day):
    r = Analyst(day, FakeLLM([None])).ask("What objects were in the video?")
    assert r["mode"] == "rules" and "rule-based router" in r["note"]


@pytest.fixture(autouse=True)
def _fresh_llm_state():
    from agent import llm as llm_mod
    llm_mod.reset_state()
    yield
    llm_mod.reset_state()


def test_llm_client_fails_fast_when_gemini_hangs(monkeypatch):
    """Seen on the live app: Gemini hung for 40 s per call. A slow model is skipped, the whole
    call is capped, and after a full timeout Gemini is skipped for a minute (no repeated waits)."""
    from agent import llm as llm_mod
    seen = []

    def hanging_post(url, **kw):
        seen.append(kw["timeout"])
        raise llm_mod.requests.Timeout("read timed out")

    monkeypatch.setattr(llm_mod.requests, "post", hanging_post)
    c = llm_mod.LLM(api_key="test")
    assert c.chat([{"role": "user", "text": "hi"}]) is None
    assert len(seen) == len(c.candidates)                       # tried every model once
    assert all(ct <= llm_mod.CONNECT_TIMEOUT and rd <= llm_mod.READ_TIMEOUT for ct, rd in seen)
    assert "too slow" in c.last_error

    seen.clear()                                                  # next call: skipped instantly
    t0 = time.monotonic()
    assert llm_mod.LLM(api_key="test").chat([{"role": "user", "text": "again"}]) is None
    assert seen == [] and time.monotonic() - t0 < 0.5


def test_llm_client_skips_slow_model_and_remembers_good_one(monkeypatch):
    from agent import llm as llm_mod

    class Resp:
        status_code, text = 200, ""
        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}

    calls = []

    def post(url, **kw):
        calls.append(url.split("/models/")[1].split(":")[0])
        if len(calls) == 1:
            raise llm_mod.requests.Timeout("slow")
        return Resp()

    monkeypatch.setattr(llm_mod.requests, "post", post)
    assert llm_mod.LLM(api_key="test").chat([{"role": "user", "text": "hi"}]) == "OK"
    assert llm_mod.LLM(api_key="test").model == calls[1]         # next client starts on the fast model
