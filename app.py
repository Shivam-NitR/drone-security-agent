"""Drone Security Analyst Agent - dashboard.

streamlit run app.py
"""
from __future__ import annotations

import html
import json
import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent.analyst import Analyst
from agent.config import DAY, RESTRICTED_ZONES, SITE_NAME, ZONES, zone_label
from agent.llm import LLM
from agent.pipeline import SecurityAgent
from agent.rules import DEFAULT_RULES
from sim.scenario import build_frames

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")

SEV_COLOR = {"critical": "#ff4d4f", "high": "#ff8c1a", "medium": "#f5c518", "low": "#3fa7ff", "info": "#8b98a5"}
KIND_COLOR = {"person": "#2dd4bf", "vehicle": "#a78bfa", "animal": "#84cc16", "hazard": "#ff4d4f", "scene": "#f5c518"}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg,#0f2a2a 0%,#131a22 60%); border:1px solid #1f3a3a; border-radius:14px;
       padding:18px 22px; margin-bottom:14px;}
.hero h1 {font-size:1.7rem; margin:0 0 2px 0;}
.hero .sub {color:#8b98a5; font-size:.92rem;}
.summary {font-size:1.05rem; line-height:1.55; margin-top:10px;}
.badge {display:inline-block; padding:2px 9px; border-radius:999px; font-size:.72rem; font-weight:600;
        letter-spacing:.03em; margin-right:6px; vertical-align:middle;}
.kpi {background:#131a22; border:1px solid #243041; border-radius:12px; padding:12px 14px;}
.kpi .v {font-size:1.6rem; font-weight:700;} .kpi .l {color:#8b98a5; font-size:.8rem;}
.card {background:#131a22; border:1px solid #243041; border-radius:12px; padding:12px 14px; margin-bottom:10px;}
.alert {background:#131a22; border:1px solid #243041; border-left:5px solid; border-radius:10px;
        padding:10px 14px; margin-bottom:8px;}
.alert .t {color:#8b98a5; font-size:.8rem;} .alert .m {font-size:.95rem; margin:3px 0;}
.alert .r {color:#b6c2cf; font-size:.85rem;}
.chip {display:inline-block; background:#1b2430; border:1px solid #2b3a4d; border-radius:8px; padding:3px 9px;
       margin:2px 4px 2px 0; font-size:.82rem;}
.caption {font-size:1.1rem; border-left:3px solid #2dd4bf; padding-left:10px; margin:6px 0 10px 0;}
.muted {color:#8b98a5; font-size:.85rem;}
</style>""", unsafe_allow_html=True)


# ============================================================ state & data
def api_key() -> str:
    k = st.session_state.get("user_key") or ""
    if k:
        return k
    try:
        k = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        k = ""
    return k or os.getenv("GEMINI_API_KEY", "")


@st.cache_resource(show_spinner=False)
def build_agent(injected_json: str) -> SecurityAgent:
    return SecurityAgent().run(build_frames() + json.loads(injected_json))


class _NoLLMSummary(Exception):
    pass


@st.cache_data(show_spinner=False, ttl=3600)
def _llm_summary(injected_json: str, key: str) -> dict:
    s = Analyst(build_agent(injected_json), LLM(api_key=key)).summary()
    if s["mode"] != "llm":
        raise _NoLLMSummary  # never cache a fallback: retry the AI summary on the next visit
    return s


def cached_summary(injected_json: str, key: str) -> dict:
    try:
        return _llm_summary(injected_json, key)
    except _NoLLMSummary:
        return Analyst(build_agent(injected_json), LLM(api_key="")).summary()


st.session_state.setdefault("injected", [])
st.session_state.setdefault("chat", [])
INJ = json.dumps(st.session_state["injected"])
with st.spinner("Processing drone feed..."):
    AGENT = build_agent(INJ)
IDX = AGENT.index
KEY = api_key()
ANALYST = Analyst(AGENT, LLM(api_key=KEY))
FRAMES = IDX.frames(limit=10000)
ALERTS = IDX.alerts("low")
STATS = IDX.stats()


def sev_badge(sev: str) -> str:
    return f'<span class="badge" style="background:{SEV_COLOR[sev]}22;color:{SEV_COLOR[sev]};' \
           f'border:1px solid {SEV_COLOR[sev]}66">{sev.upper()}</span>'


def alert_card(a: dict, show_rec: bool = True) -> str:
    rec = f'<div class="r">→ {html.escape(a["recommendation"])}</div>' if show_rec else ""
    return (f'<div class="alert" style="border-left-color:{SEV_COLOR[a["severity"]]}">'
            f'<div class="t">{sev_badge(a["severity"])}{a["ts"][11:16]} · {html.escape(a["rule"])} · '
            f'{html.escape(a["zone"] or "")} · frame #{a["frame_id"]}</div>'
            f'<div class="m">{html.escape(a["message"])}</div>{rec}</div>')


def frames_by_id(ids: list[int]) -> list[dict]:
    if not ids:
        return []
    q = f"SELECT frame_id, hhmm, zone, description FROM frames WHERE frame_id IN ({','.join('?' * len(ids))}) ORDER BY ts"
    return IDX._q(q, ids)


# ============================================================ sidebar
with st.sidebar:
    st.markdown("### 🛰️ Drone Security Analyst")
    st.caption(f"{SITE_NAME}\n\nDay replayed: **{DAY}** · Drone: DOCK-01")
    if KEY:
        st.success("AI mode: Gemini LLM connected", icon="🧠")
    else:
        st.info("AI mode: rule-based (no LLM key). Detection, alerts and search work fully. "
                "Add a Gemini key to enable the LLM summary and the tool-using chat agent.", icon="⚙️")
    with st.expander("Use your own Gemini key"):
        st.text_input("GEMINI_API_KEY", type="password", key="user_key",
                      help="Kept only in this browser session. Free key: aistudio.google.com")
    st.divider()
    st.markdown("**Pipeline**  \nCaption → Detect → Track (memory) → Rules → Index → Agent")
    st.caption("Frames are simulated text captions + telemetry, as the brief allows. "
               "The perception step is swappable for a VLM on real video.")
    st.download_button("⬇ Simulated dataset (frames.json)", json.dumps(build_frames(), indent=1),
                       "frames.json", "application/json")
    if st.session_state["injected"]:
        st.warning(f"{len(st.session_state['injected'])} test frame(s) injected")


# ============================================================ header
summ = cached_summary(INJ, KEY)
mode = ('<span class="badge" style="background:#2dd4bf22;color:#2dd4bf;border:1px solid #2dd4bf66">AI SUMMARY</span>'
        if summ["mode"] == "llm" else
        '<span class="badge" style="background:#8b98a522;color:#b6c2cf;border:1px solid #8b98a566">AUTO SUMMARY</span>')
st.markdown(f"""<div class="hero"><h1>🛰️ Drone Security Analyst Agent</h1>
<div class="sub">{SITE_NAME} · {DAY} · {STATS['frames']} frames indexed ({STATS['first_ts']}–{STATS['last_ts']})</div>
<div class="summary">{mode}{html.escape(summ['text'])}</div></div>""", unsafe_allow_html=True)

kpis = [(STATS["frames"], "frames processed"), (STATS["objects"], "objects tracked"),
        (STATS["vehicles"], "unique vehicles"), (STATS["people"], "unique people"),
        (STATS["alerts"], "alerts raised"), (STATS["critical"], "critical alerts")]
tiles = "".join(
    f'<div class="kpi"><div class="v" style="color:{"#ff4d4f" if "critical" in l and v else "#e6edf3"}">{v}</div>'
    f'<div class="l">{l}</div></div>' for v, l in kpis)
# CSS grid wraps tiles onto new rows on narrow screens instead of squeezing the digits
st.markdown(f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;'
            f'margin-bottom:14px">{tiles}</div>', unsafe_allow_html=True)

tabs = st.tabs(["📋 Briefing", "🎞️ Live replay", "🚨 Alerts", "📜 Event log", "🗂️ Frame index",
                "🧠 Agent memory", "💬 Ask the agent", "🧪 Test a scenario", "📐 How it works"])

# ============================================================ 1. briefing
with tabs[0]:
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("#### Recommended actions")
        for r in ANALYST.recommendations():
            color = {"P1": "#ff4d4f", "P2": "#ff8c1a", "P3": "#3fa7ff"}[r["priority"]]
            st.markdown(f'<div class="alert" style="border-left-color:{color}"><div class="m"><b>{r["priority"]} · '
                        f'{html.escape(r["title"])}</b></div><div class="r">{html.escape(r["detail"])}</div></div>',
                        unsafe_allow_html=True)
    with c2:
        st.markdown("#### Alerts across the day")
        df = pd.DataFrame(ALERTS)
        if not df.empty:
            df["hour"] = df["ts"].str[11:13].astype(int)
            fig = go.Figure()
            for sev in ["low", "medium", "high", "critical"]:
                d = df[df.severity == sev].groupby("hour").size().reindex(range(24), fill_value=0)
                fig.add_bar(x=list(range(24)), y=d.values, name=sev, marker_color=SEV_COLOR[sev])
            fig.update_layout(barmode="stack", height=260, margin=dict(l=10, r=10, t=10, b=10),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              xaxis=dict(title="hour of day", dtick=2, gridcolor="#1f2a37"),
                              yaxis=dict(title="alerts", gridcolor="#1f2a37"), legend=dict(orientation="h", y=1.15))
            fig.add_vrect(x0=-0.5, x1=5.5, fillcolor="#3fa7ff", opacity=0.06, line_width=0)
            fig.add_vrect(x0=21.5, x1=23.5, fillcolor="#3fa7ff", opacity=0.06, line_width=0)
            st.plotly_chart(fig, use_container_width=True, key="alerts_by_hour")
            st.caption("Shaded = after-hours window (22:00–06:00).")
        st.markdown("#### Most serious incidents")
        for a in sorted(ALERTS, key=lambda a: -a["sev_rank"])[:4]:
            st.markdown(alert_card(a, show_rec=False), unsafe_allow_html=True)


# ============================================================ 2. live replay
def site_map(upto: list[dict], current: dict, alerts_upto: list[dict], key: str):
    fig = go.Figure()
    fig.add_shape(type="rect", x0=-150, y0=-105, x1=165, y1=135, line=dict(color="#2b3a4d", dash="dot"))
    for zk, z in ZONES.items():
        restricted = zk in RESTRICTED_ZONES
        fig.add_trace(go.Scatter(
            x=[z["x"]], y=[z["y"]], mode="markers+text", text=[z["label"]], textposition="top center",
            textfont=dict(size=11, color="#ff8c8c" if restricted else "#8b98a5"),
            marker=dict(size=16 if zk == "dock" else 12, symbol="star" if zk == "dock" else "square",
                        color="#2dd4bf" if zk == "dock" else ("#ff4d4f55" if restricted else "#2b3a4d"),
                        line=dict(color="#ff4d4f" if restricted else "#3d4f66", width=1)),
            hoverinfo="text", hovertext=f"{z['label']}{' (restricted)' if restricted else ''}", showlegend=False))
    mission = [f for f in upto if f["mission"] == current["mission"]]
    if mission:
        fig.add_trace(go.Scatter(x=[f["x"] for f in mission], y=[f["y"] for f in mission], mode="lines",
                                 line=dict(color="#2dd4bf", width=2), opacity=.55, showlegend=False,
                                 hoverinfo="skip"))
    for a in alerts_upto[-12:]:
        z = next((zz for zk, zz in ZONES.items() if zz["label"] == a["zone"]), None)
        if z:
            fig.add_trace(go.Scatter(x=[z["x"] + 7], y=[z["y"] - 7], mode="markers", showlegend=False,
                                     marker=dict(size=13, color=SEV_COLOR[a["severity"]], symbol="diamond",
                                                 line=dict(color="#0b0f14", width=1)),
                                     hovertext=f"{a['ts'][11:16]} {a['message']}", hoverinfo="text"))
    fig.add_trace(go.Scatter(x=[current["x"]], y=[current["y"]], mode="markers", showlegend=False,
                             marker=dict(size=20, color="#2dd4bf", symbol="circle-open", line=dict(width=3)),
                             hovertext="drone", hoverinfo="text"))
    fig.update_layout(height=440, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="#0f151c", xaxis=dict(visible=False, range=[-165, 185]),
                      yaxis=dict(visible=False, scaleanchor="x", range=[-120, 150]))
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})


def render_frame(i: int, key: str) -> None:
    f = FRAMES[i]
    upto = FRAMES[: i + 1]
    al_upto = [a for a in ALERTS if a["ts"] <= f["ts"]]
    here = [a for a in ALERTS if a["frame_id"] == f["frame_id"]]
    dets = IDX._q("SELECT label, activity, entity_id, obj_class, confidence FROM detections WHERE frame_id=?",
                  (f["frame_id"],))
    left, right = st.columns([1, 1.05])
    with left:
        st.markdown(f'<div class="card"><div class="muted">FRAME #{f["frame_id"]} · {f["mission"]}</div>'
                    f'<div style="font-size:1.6rem;font-weight:700">{f["hhmm"]} '
                    f'<span class="muted" style="font-size:1rem">@ {zone_label(f["zone"])}</span></div>'
                    f'<div class="caption">“{html.escape(f["description"])}”</div>'
                    f'<div class="muted">alt {f["alt"]} m · battery {f["battery"]:.0f}% · wind {f["wind"]} m/s · '
                    f'{f["lat"]:.5f}, {f["lon"]:.5f}</div></div>', unsafe_allow_html=True)
        if dets:
            chips = "".join(f'<span class="chip" style="border-color:{KIND_COLOR.get(d["obj_class"], "#2b3a4d")}">'
                            f'{html.escape(d["label"])} · {d["activity"]} · <b>{d["entity_id"]}</b></span>' for d in dets)
            st.markdown(f"**Detected:** {chips}", unsafe_allow_html=True)
        else:
            st.markdown('<span class="muted">No objects detected - quiet frame.</span>', unsafe_allow_html=True)
        for a in here:
            st.markdown(alert_card(a), unsafe_allow_html=True)
        mem = IDX._q("SELECT entity_id, label, COUNT(*) n, MAX(substr(ts,12,5)) last, "
                     "(SELECT zone FROM detections d2 WHERE d2.entity_id=d.entity_id AND d2.ts<=? ORDER BY ts DESC LIMIT 1) z "
                     "FROM detections d WHERE ts<=? AND obj_class IN ('person','vehicle') "
                     "GROUP BY entity_id ORDER BY MAX(ts) DESC LIMIT 6", (f["ts"], f["ts"]))
        if mem:
            st.markdown("**Agent memory at this moment** <span class='muted'>(recently seen)</span>",
                        unsafe_allow_html=True)
            st.markdown("".join(f'<span class="chip">{m["entity_id"]} {html.escape(m["label"])} · '
                                f'{m["n"]} sightings · last {m["last"]} @ {zone_label(m["z"])}</span>' for m in mem),
                        unsafe_allow_html=True)
    with right:
        site_map(upto, f, al_upto, key)


with tabs[1]:
    alert_frames = {a["frame_id"] for a in ALERTS}
    fid_to_i = {f["frame_id"]: i for i, f in enumerate(FRAMES)}
    st.session_state.setdefault("ri", fid_to_i.get(min(alert_frames), 0) if alert_frames else 0)

    def jump():
        lab = st.session_state["jump"]
        if lab and lab != "—":
            st.session_state["ri"] = fid_to_i[int(lab.split("#")[1].split(" ")[0])]

    c1, c2, c3 = st.columns([2.2, 1.6, .8])
    with c2:
        st.selectbox("Jump to an incident", ["—"] + [f"{a['ts'][11:16]} · frame #{a['frame_id']} · {a['rule']}"
                                                     for a in ALERTS], key="jump", on_change=jump)
    with c1:
        st.select_slider("Replay the day frame by frame", options=list(range(len(FRAMES))), key="ri",
                         format_func=lambda i: f"{FRAMES[i]['hhmm']} · #{FRAMES[i]['frame_id']}",
                         help="Each step is one frame, processed in arrival order.")
    with c3:
        st.write("")
        play = st.button("▶ Play 25", use_container_width=True)
    ph = st.empty()
    if play:
        start = st.session_state["ri"]
        for j in range(start, min(start + 25, len(FRAMES))):
            with ph.container():
                render_frame(j, key=f"map_play_{j}")
            time.sleep(0.45)
        st.session_state["play_end"] = min(start + 24, len(FRAMES) - 1)
    else:
        with ph.container():
            render_frame(st.session_state["ri"], key="map_main")
    st.caption("Diamonds on the map = alerts raised so far · teal line = this mission's flight path · "
               "red squares = restricted zones.")

# ============================================================ 3. alerts
with tabs[2]:
    c1, c2, c3 = st.columns([1.3, 1.3, 1])
    sev_f = c1.multiselect("Severity", ["critical", "high", "medium", "low"], ["critical", "high", "medium", "low"])
    cat_f = c2.multiselect("Category", ["security", "safety", "operations"], ["security", "safety", "operations"])
    order = c3.radio("Order", ["Time", "Severity"], horizontal=True)
    sel = [a for a in ALERTS if a["severity"] in sev_f and a["category"] in cat_f]
    if order == "Severity":
        sel = sorted(sel, key=lambda a: -a["sev_rank"])
    st.caption(f"{len(sel)} alerts · duplicates suppressed by a {15}-min cooldown per object; "
               "a repeat still fires if severity rises (ESCALATED).")
    for a in sel:
        st.markdown(alert_card(a), unsafe_allow_html=True)
        with st.expander(f"Evidence frames for alert #{a['alert_id']}"):
            for ef in frames_by_id(a["evidence"]):
                st.markdown(f"`{ef['hhmm']}` #{ef['frame_id']} · {zone_label(ef['zone'])} — {ef['description']}")

# ============================================================ 4. event log
with tabs[3]:
    ev = pd.DataFrame(IDX.events(limit=5000))
    c1, c2 = st.columns([1, 2])
    types = c1.multiselect("Event type", sorted(ev.event_type.unique()), sorted(ev.event_type.unique()))
    search = c2.text_input("Filter text", placeholder="e.g. F150, garage, red jacket")
    view = ev[ev.event_type.isin(types)]
    if search:
        view = view[view.message.str.contains(search, case=False)]
    st.caption(f"{len(view)} log lines. One line per meaningful change (new object, new zone, entry/exit, activity change), "
               "not one per frame.")
    st.dataframe(view.assign(time=view.ts.str[11:16])[["time", "event_type", "message", "entity_id", "frame_id"]],
                 use_container_width=True, hide_index=True, height=520)

# ============================================================ 5. frame index
with tabs[4]:
    st.markdown("Query the frame-by-frame index (SQLite + FTS5) by **object**, **time**, **zone** or **free text**.")
    for k_, v_ in {"q_obj": "", "q_from": "", "q_to": "", "q_zone": "any", "q_text": "", "q_nonempty": True}.items():
        st.session_state.setdefault(k_, v_)

    def preset(obj="", fr="", to="", zone="any", text=""):
        st.session_state.update(q_obj=obj, q_from=fr, q_to=to, q_zone=zone, q_text=text)

    b = st.columns(5)
    b[0].button("🚚 All truck events", on_click=preset, kwargs=dict(obj="truck"), use_container_width=True)
    b[1].button("🧍 People at night", on_click=preset, kwargs=dict(obj="person", fr="22:00", to="06:00"),
                use_container_width=True)
    b[2].button("⛽ Fuel storage", on_click=preset, kwargs=dict(zone="fuel_storage"), use_container_width=True)
    b[3].button("🔢 Plate MH12FB1501", on_click=preset, kwargs=dict(obj="MH12FB1501"), use_container_width=True)
    b[4].button("🔎 Text: 'smoke'", on_click=preset, kwargs=dict(text="smoke"), use_container_width=True)
    c = st.columns([1.4, .8, .8, 1.2, 1.4])
    c[0].text_input("Object", key="q_obj", placeholder="truck, person, blue ford, red jacket, V-004")
    c[1].text_input("From (HH:MM)", key="q_from")
    c[2].text_input("To (HH:MM)", key="q_to")
    c[3].selectbox("Zone", ["any"] + list(ZONES), key="q_zone", format_func=lambda z: z if z == "any" else zone_label(z))
    c[4].text_input("Free text", key="q_text", placeholder="jerry can, keypad...")
    st.checkbox("Only frames with detected objects", key="q_nonempty")
    s = st.session_state
    rows = IDX.frames(s.q_from or None, s.q_to or None, None if s.q_zone == "any" else s.q_zone,
                      s.q_obj or None, s.q_text or None, limit=5000)
    if s.q_nonempty:
        rows = [r for r in rows if r["objects"]]
    st.caption(f"**{len(rows)} frames** match · time ranges that wrap midnight (22:00 → 06:00) are supported.")
    if rows:
        st.dataframe(pd.DataFrame(rows)[["hhmm", "frame_id", "zone", "description", "objects", "max_severity",
                                         "alt", "battery"]].rename(columns={"hhmm": "time", "max_severity": "alert"}),
                     use_container_width=True, hide_index=True, height=440)

# ============================================================ 6. memory
with tabs[5]:
    st.markdown("The agent keeps a **memory of every object across the whole video**: it re-identifies the same "
                "vehicle by plate or appearance, counts entries/visits, measures dwell time, and links each "
                "object's alerts together.")
    ents = [e.summary() for e in AGENT.world.entities.values()]
    edf = pd.DataFrame(ents)
    edf["visits"] = edf["visits"].apply(lambda v: ", ".join(v))
    edf["zones"] = edf["zones"].apply(lambda v: ", ".join(v))
    st.dataframe(edf[["entity_id", "kind", "label", "plate", "first_seen", "last_seen", "sightings", "entries",
                      "visits", "zones", "alerts"]], use_container_width=True, hide_index=True)
    det = pd.DataFrame(IDX.detections(limit=10000))
    if not det.empty:
        det = det[det.obj_class.isin(["person", "vehicle", "animal", "hazard"])]
        det["t"] = pd.to_datetime(det.ts)
        det["who"] = det.entity_id + " " + det.label
        fig = go.Figure()
        for kind, g in det.groupby("obj_class"):
            fig.add_trace(go.Scatter(x=g.t, y=g.who, mode="markers", name=kind,
                                     marker=dict(color=KIND_COLOR.get(kind), size=9, symbol="line-ns-open",
                                                 line=dict(width=3, color=KIND_COLOR.get(kind))),
                                     hovertext=g.zone + " · " + g.activity, hoverinfo="text+x"))
        al = pd.DataFrame(ALERTS)
        al = al[al.entity_id.notna()]
        names = dict(zip(det.entity_id, det.who))
        al = al[al.entity_id.isin(names)]
        fig.add_trace(go.Scatter(x=pd.to_datetime(al.ts), y=al.entity_id.map(names), mode="markers", name="alert",
                                 marker=dict(size=12, symbol="diamond", color=[SEV_COLOR[s_] for s_ in al.severity]),
                                 hovertext=al.message, hoverinfo="text"))
        fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="#0f151c", title="Who was seen when (◆ = alert)",
                          xaxis=dict(gridcolor="#1f2a37", tickformat="%H:%M"), yaxis=dict(gridcolor="#1f2a37"),
                          legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig, use_container_width=True, key="timeline")

# ============================================================ 7. chat
with tabs[6]:
    st.markdown("Ask follow-up questions about the day. The agent **queries the index with tools** "
                "(it does not read the whole video into a prompt) and cites frames.")
    sugg = ["What objects were in the video?", "Show all truck events", "How many times did the blue truck enter?",
            "Any suspicious activity at night?", "What happened at the fuel storage?", "What should security do next?"]
    sc = st.columns(3)
    for i, q in enumerate(sugg):
        if sc[i % 3].button(q, key=f"sugg{i}", use_container_width=True):
            st.session_state["pending_q"] = q
    for m in st.session_state["chat"]:
        with st.chat_message("user"):
            st.markdown(m["q"])
        with st.chat_message("assistant", avatar="🛰️"):
            st.markdown(m["a"])
            if m.get("note"):
                st.caption(m["note"])
            with st.expander(f"🔧 How I answered · {'LLM agent' if m['mode'] == 'llm' else 'rule-based router'}"
                             f" · {len(m['trace'])} tool call(s)"):
                for t in m["trace"]:
                    st.code(f"{t['tool']}({json.dumps(t['args'])})\n→ {t['result'][:400]}", language="text")
    q = st.chat_input("e.g. Was anyone at the main gate after 22:00?") or st.session_state.pop("pending_q", None)
    if q:
        with st.spinner("Agent is querying the index..."):
            hist = [{"q": m["q"], "a": m["a"]} for m in st.session_state["chat"]]
            r = ANALYST.ask(q, hist)
        st.session_state["chat"].append({"q": q, "a": r["answer"], "trace": r["trace"], "mode": r["mode"],
                                         "note": r.get("note")})
        st.rerun()
    if st.session_state["chat"] and st.button("Clear chat"):
        st.session_state["chat"] = []
        st.rerun()

# ============================================================ 8. scenario tester
PRESETS = {
    "Custom": ("12:00", "main_gate", "", 80, 4.0, 45),
    "Masked person at office door at 02:40": ("02:40", "office_entrance",
                                              "Person in black jacket wearing a mask trying the office entrance door", 85, 3.0, 45),
    "Fire in the garage": ("13:20", "garage", "Flames and thick black smoke coming out of the garage", 70, 4.0, 45),
    "Unknown truck idling at 03:10": ("03:10", "loading_dock",
                                      "Grey truck with no number plate idling at the loading dock", 90, 3.0, 45),
    "Blue F150 comes back a 4th time": ("21:00", "main_gate",
                                        "Blue Ford F150 pickup truck entering through the main gate, plate MH12FB1501", 80, 3.0, 45),
    "Uncertain caption (low confidence)": ("01:30", "perimeter_east",
                                           "Blurry figure, possibly a person near the east fence", 80, 3.0, 45),
    "Drone battery critical + gusts": ("19:10", "perimeter_north", "North fence line clear", 14, 15.5, 40),
    "Kids playing in parking lot (daytime)": ("16:30", "parking_lot",
                                              "Two people in school uniform walking across the parking lot", 80, 3.0, 45),
}

with tabs[7]:
    st.markdown("Inject your own frame and watch the agent react. It goes through the **same pipeline**, "
                "with the full day's memory as context (e.g. a 4th F150 entry is recognised as a repeat).")

    def load_preset():
        p = PRESETS[st.session_state["preset"]]
        st.session_state.update(in_time=p[0], in_zone=p[1], in_desc=p[2], in_bat=p[3], in_wind=p[4], in_alt=p[5])

    if "in_time" not in st.session_state:
        st.session_state["preset"] = "Masked person at office door at 02:40"
        load_preset()
    st.selectbox("Scenario preset", list(PRESETS), key="preset", on_change=load_preset)
    with st.form("inject"):
        c = st.columns([.8, 1.2, .8, .8, .8])
        c[0].text_input("Time (HH:MM)", key="in_time")
        c[1].selectbox("Zone", list(ZONES), key="in_zone", format_func=zone_label)
        c[2].number_input("Battery %", 0, 100, key="in_bat")
        c[3].number_input("Wind m/s", 0.0, 40.0, key="in_wind")
        c[4].number_input("Altitude m", 0, 200, key="in_alt")
        st.text_area("Frame caption (what the camera sees)", key="in_desc", height=80)
        go_ = st.form_submit_button("▶ Process frame", type="primary")
    if go_:
        s = st.session_state
        try:
            hh, mm = [int(x) for x in s.in_time.split(":")]
            assert 0 <= hh < 24 and 0 <= mm < 60 and s.in_desc.strip()
        except Exception:
            st.error("Enter a time as HH:MM and a caption.")
        else:
            z = ZONES[s.in_zone]
            fid = 10_000 + len(s["injected"]) + 1
            s["injected"].append({"frame_id": fid, "timestamp": f"{DAY}T{hh:02d}:{mm:02d}:30",
                                  "description": s.in_desc.strip(),
                                  "telemetry": {"drone_id": "DOCK-01 / Drone-A", "mission": "Operator test",
                                                "zone": s.in_zone, "x_m": z["x"], "y_m": z["y"],
                                                "lat": 18.56, "lon": 73.9, "alt_m": s.in_alt,
                                                "battery_pct": float(s.in_bat), "wind_mps": float(s.in_wind),
                                                "heading_deg": 0}})
            s["last_injected"] = fid
            st.rerun()
    last = st.session_state.get("last_injected")
    if last:
        res = next((r for r in AGENT.results if r.frame["frame_id"] == last), None)
        if res:
            st.markdown(f"#### Result for test frame #{last} at {res.frame['timestamp'][11:16]}")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Detections**")
                if res.detections:
                    for d in res.detections:
                        st.markdown(f'<span class="chip">{html.escape(d.label)} · {d.activity} · '
                                    f'conf {d.confidence:.2f}{" · " + ", ".join(d.attributes) if d.attributes else ""}'
                                    f'</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="muted">Nothing recognised in this caption.</span>', unsafe_allow_html=True)
                st.markdown("**Log**")
                for e in res.events:
                    st.markdown(f"- {e.message}")
                if not res.events:
                    st.markdown('<span class="muted">No new log line (no meaningful change).</span>',
                                unsafe_allow_html=True)
            with c2:
                st.markdown("**Alerts**")
                if res.alerts:
                    for a in res.alerts:
                        st.markdown(alert_card(a.to_row() | {"rule": a.rule_name, "ts": a.ts.isoformat(sep=" "),
                                                             "zone": zone_label(a.zone)}), unsafe_allow_html=True)
                else:
                    st.success("No alert - the agent judged this frame normal.")
    if st.session_state["injected"]:
        if st.button("↺ Remove all test frames"):
            st.session_state["injected"] = []
            st.session_state.pop("last_injected", None)
            st.rerun()

# ============================================================ 9. how it works
with tabs[8]:
    st.markdown("#### Architecture")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent";
 node [shape=box style="rounded,filled" fillcolor="#131a22" color="#2dd4bf" fontcolor="#e6edf3" fontname="Helvetica" fontsize=11];
 edge [color="#5b6b7d" fontcolor="#8b98a5" fontsize=9 fontname="Helvetica"];
 drone [label="Docked drone\\nvideo + telemetry" fillcolor="#0f2a2a"];
 ingest [label="Ingest\\n(frame stream, in order)"];
 perc [label="Perception\\ncaption → objects\\n(VLM in production)"];
 mem [label="World model / memory\\nre-ID, visits, dwell"];
 rules [label="Rule engine\\ncooldown · escalation\\ncontext linking"];
 idx [label="Frame index\\nSQLite + FTS5"];
 alerts [label="Alerts\\n+ recommendations" fillcolor="#2a1414" color="#ff4d4f"];
 agent [label="Analyst agent (LLM)\\ntool calls over index\\nsummary · Q&A"];
 ui [label="Dashboard" fillcolor="#0f2a2a"];
 drone -> ingest -> perc -> mem -> rules -> alerts -> ui;
 perc -> idx; mem -> idx; rules -> idx [label="logs"];
 idx -> agent [label="search_frames\\nget_alerts…"]; agent -> ui;
}""")
    st.markdown("""
- **Perception** turns each frame into structured detections (class, colour, make/model, plate, clothing, activity, confidence). The prototype reads text captions. In production a VLM or detector produces the captions, and nothing downstream changes.
- **Memory** is what gives context. The same F150 is recognised by plate or appearance, so the agent knows it is the *3rd* entry. Dwell time across frames turns "a person at the gate" into "loitering for 5 min".
- **Rules** are data (below): each has a severity, a recommendation and a cooldown. The engine merges overlapping rules into one alert per object per frame, escalates when severity rises, and cites the object's earlier alerts.
- **Index** stores every frame with telemetry, detections, events and alerts. You can query it by time (including ranges that wrap midnight), object, zone or full text.
- **Analyst agent** answers questions with tools over the index instead of reading the whole video into a prompt, so the prompt stays small however long the video is.
""")
    st.markdown("#### Alert rules")
    st.dataframe(pd.DataFrame([{"id": r.rule_id, "rule": r.name, "category": r.category,
                                "severity": r.severity if isinstance(r.severity, str) else "dynamic",
                                "cooldown (min)": r.cooldown_min, "recommendation": r.recommendation}
                               for r in DEFAULT_RULES]), use_container_width=True, hide_index=True)
    st.markdown("#### Scaling to many drones and sites")
    st.markdown("""
| Prototype | At scale |
|---|---|
| In-process loop over a list | MQTT/Kafka topic per drone; stateless perception workers; memory + rules keyed by site (partitioned stream) |
| Text captions | VLM captioning on **sampled / changed** frames only (motion gating), batched on GPU, so cost tracks activity rather than hours of footage |
| SQLite + FTS5 | Postgres/TimescaleDB for frames and events, vector index (pgvector) on CLIP embeddings for "find frames like this", object storage for raw video |
| Rules in Python | Per-site rule config (YAML/DB) so security managers tune thresholds without a deploy |
| LLM chat | Tool calls over the index keep context bounded; per-day summaries roll up into weekly ones |
""")
