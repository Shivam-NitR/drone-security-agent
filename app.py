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

SEV_COLOR = {"critical": "#E03131", "high": "#E8780A", "medium": "#C99A00", "low": "#2F7FD1", "info": "#6B7A90"}
KIND_COLOR = {"person": "#0E8C88", "vehicle": "#6D5BD0", "animal": "#4D8F1F", "hazard": "#E03131", "scene": "#C99A00"}
INK, MUTED, RULE, PANEL, HULL, PHOSPHOR = "#141B3D", "#56627A", "#D6DEEA", "#FFFFFF", "#0B1026", "#5EEAD4"
TEAL = "#0E8C88"
REPO_URL = "https://github.com/Shivam-NitR/drone-security-agent"
GITHUB_SVG = ('<svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 '
              '3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94'
              '-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89'
              '-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 '
              '1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 '
              '1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>')
# The page: M's midnight lagoon on the left melting (long blend) into Q's morning sky on the right.
SPLIT = ("linear-gradient(90deg,#0B1026 0%,#0D2A44 24%,#0E4A4F 40%,#2F6E7C 46%,#A9D3E0 57%,"
         "#E2F0FA 65%,#ECEBFD 82%,#FBE9F3 100%)")
SPLIT_STACKED = SPLIT.replace("90deg", "180deg")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@400;500;600;700&display=swap');
:root { --ink:#141B3D; --muted:#56627A; --rule:#D6DEEA; --panel:#FFFFFF; --panel2:#F3F6FB; --teal:#0E8C88; --mint:#5EEAD4;
  --crit:#E03131; --dink:#E8F4F8; --dmuted:#A3BCCB; --drule:rgba(255,255,255,0.16); --dglass:rgba(255,255,255,0.08);
  --ui:'IBM Plex Sans Condensed', system-ui, sans-serif; --mono:'IBM Plex Mono', ui-monospace, monospace;
  --tg-dark: linear-gradient(90deg,#5EEAD4,#A5B4FC); --tg-light: linear-gradient(90deg,#0E8C88,#4F46E5,#DB2777); }
[data-testid="stMain"] {background: SPLITBG;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stToolbarActions"], .stToolbarActions {display: none !important;}
.block-container {padding-top: 3.4rem; max-width: 1440px;}
h1, h2, h3, h4 {font-family: var(--ui); letter-spacing: -.005em;}
h4 {font-weight: 600; font-size: 1.12rem; color: var(--ink);}
.gt-d {background: var(--tg-dark); -webkit-background-clip: text; background-clip: text; color: transparent;}
.gt-l {background: var(--tg-light); -webkit-background-clip: text; background-clip: text; color: transparent;}

/* ---------- header: dark half | light half ---------- */
.console {margin-bottom: 20px;}
.split {display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); column-gap: 110px;}
.status {display: flex; flex-wrap: wrap; gap: 6px 20px; align-items: center; font-size: .86rem; padding-bottom: 10px;}
.half.dark .status {color: var(--dmuted); border-bottom: 1px solid var(--drule);}
.half.dark .status b {color: var(--dink); font-weight: 600;}
.half.light .status {color: var(--muted); border-bottom: 1px solid rgba(20,27,61,0.14);}
.live {display: inline-flex; align-items: center; gap: 8px; color: var(--mint); font-weight: 600;}
.live i {width: 9px; height: 9px; border-radius: 50%; background: var(--mint); animation: pulse 2s infinite;}
.status .ai {margin-left: auto; font-weight: 600;}
.headline {font-size: 1.36rem; line-height: 1.42; font-weight: 500; color: var(--dink); margin: 16px 0 0; max-width: 58ch;}
.byline {color: var(--dmuted); font-size: .82rem; margin-top: 8px;}
.readouts {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-top: 16px;}
.readouts div {padding: 8px 12px; border-radius: 8px; background: var(--dglass); border: 1px solid var(--drule);}
.readouts b {display: block; font-family: var(--mono); font-weight: 500; font-size: 1.5rem; line-height: 1.1;
  background: var(--tg-dark); -webkit-background-clip: text; background-clip: text; color: transparent;}
.readouts b.hot {background: none; color: #FF6B6B;}
.readouts span {font-size: .8rem; color: var(--dmuted);}
.radar-row {display: flex; align-items: center; gap: 26px; padding-top: 18px;}
.radar-note {color: var(--muted); font-size: .9rem; line-height: 1.5; max-width: 30ch;}
.radar-note b {color: var(--ink); font-weight: 600; font-size: 1rem;}
.radar-note .gt-l {font-weight: 600;}

/* radar scope */
.radar {flex: none; position: relative; width: 220px; height: 220px; border-radius: 50%;
  background: radial-gradient(circle, #10304A 0%, #0B1A2C 72%); border: 1px solid #2A5266;
  box-shadow: 0 10px 30px rgba(11,16,38,0.28);}
.radar .ring {position: absolute; border: 1px solid #5EEAD42a; border-radius: 50%; inset: 0; margin: auto;}
.radar .cross {position: absolute; background: #5EEAD422;}
.radar .sweep {position: absolute; inset: 0; border-radius: 50%;
  background: conic-gradient(from 0deg, transparent 0deg, transparent 280deg, #C4B5FD22 315deg, #5EEAD488 358deg, #5EEAD4 360deg);
  animation: spin 6s linear infinite;}
.radar .z {position: absolute; width: 4px; height: 4px; margin: -2px 0 0 -2px; border-radius: 50%; background: #A3BCCB80;}
.radar .blip {position: absolute; width: 9px; height: 9px; margin: -4.5px 0 0 -4.5px; border-radius: 50%;
  background: var(--c); box-shadow: 0 0 10px var(--c); opacity: .35; animation: blip 6s linear infinite; animation-delay: var(--d);}
.radar .home {position: absolute; width: 10px; height: 10px; margin: -5px 0 0 -5px; transform: rotate(45deg); border: 2px solid var(--mint);}

/* 24-hour strip, on a frosted card that spans both halves */
.daycard {margin-top: 22px; padding: 10px 16px 10px; border-radius: 12px; background: rgba(255,255,255,0.62);
  border: 1px solid rgba(20,27,61,0.12); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);}
.day {position: relative; height: 78px;}
.day .track {position: absolute; left: 0; right: 0; top: 46px; height: 22px; background: #E3EAF4; border-radius: 3px; overflow: hidden;}
.day .night {position: absolute; top: 0; bottom: 0; background: repeating-linear-gradient(135deg, #C9D4E4 0 6px, #D7E0EC 6px 12px);}
.day .tick {position: absolute; top: 46px; width: 3px; margin-left: -1px; height: 22px; background: var(--c); border-radius: 1px;
  animation: reveal .35s ease-out both; animation-delay: var(--d);}
.day .tick.critical {width: 4px; animation: reveal .35s ease-out both, glow 2.4s ease-in-out infinite 3s;}
.day .scan {position: absolute; top: 40px; height: 34px; width: 2px; background: var(--teal); box-shadow: 0 0 12px var(--mint);
  left: 100%; opacity: 0; animation: scan 2.2s cubic-bezier(.4,.1,.3,1) .2s 1;}
.day .flag {position: absolute; top: var(--row, 0px); font-size: .76rem; color: var(--ink); white-space: nowrap; transform: translateX(-4px);
  animation: reveal .4s ease-out both; animation-delay: var(--d);}
.day .flag.end {transform: translateX(calc(-100% + 4px)); text-align: right;}
.day .flag b {font-family: var(--mono); font-weight: 500; color: var(--crit); margin-right: 5px;}
.day .flag::after {content: ""; position: absolute; left: 4px; top: 17px; width: 1px; height: var(--h, 29px); background: #E0313180;}
.day .flag.end::after {left: auto; right: 4px;}
.hours {position: relative; height: 16px; font-family: var(--mono); font-size: .7rem; color: var(--muted);}
.hours span {position: absolute; transform: translateX(-50%);}
.hours span:first-child {transform: none;} .hours span:last-child {transform: translateX(-100%);}
.legend {display: flex; flex-wrap: wrap; gap: 16px; font-size: .76rem; color: var(--muted); margin-top: 4px;}
.legend i {display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px;}

/* ---------- the tab area: one frosted panel over the split ---------- */
.stTabs {background: rgba(255,255,255,0.84); border: 1px solid rgba(20,27,61,0.10); border-radius: 16px;
  padding: 6px 18px 22px; backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 18px 50px rgba(11,16,38,0.18);}
.stTabs .stTabs {background: transparent; border: 0; box-shadow: none; padding: 0; backdrop-filter: none;}
/* menu: a ribbon that starts white and sinks into the midnight lagoon (3C); active tab = teal-to-indigo glow.
   Selectors cover both the react-aria tabs (Streamlit 1.5x+) and the older baseweb tabs. */
.stTabs [role="tablist"] {display: flex; flex-wrap: nowrap; overflow-x: auto; scrollbar-width: thin; gap: 1px; padding: 5px 8px 5px 5px; margin: 10px 0 6px; border-radius: 10px;
  border: 1px solid rgba(20,27,61,0.10);
  background: linear-gradient(90deg,#FFFFFF 0%,#E2F0FA 18%,#A9D3E0 36%,#2F6E7C 54%,#0D2A44 80%,#0B1026 100%);}
.stTabs [role="tablist"]::before, .stTabs [role="tablist"]::after {display: none;}
.stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none !important;}
.stTabs [role="tab"] {flex: 0 0 auto; white-space: nowrap; padding: 7px 6px; border-radius: 7px; color: #1E2A4A; height: auto; margin: 0; border: 0; cursor: pointer;
  background: transparent; transition: background .15s, color .15s, box-shadow .15s;}
.stTabs [role="tab"]:nth-of-type(n+6) {color: rgba(255,255,255,0.92);}
.stTabs [role="tab"] p {font-size: .86rem; white-space: nowrap; font-weight: 500; color: inherit; margin: 0;}
.stTabs [role="tab"] span[role="img"], .stTabs [role="tab"] [data-testid="stIconMaterial"] {color: inherit; font-size: 1.02rem; margin-right: 1px;}
.stTabs [role="tab"]:hover {background: rgba(255,255,255,0.24);}
.stTabs [role="tab"][aria-selected="true"] {background: linear-gradient(90deg,#0E8C88,#4F46E5); color: #FFFFFF;
  box-shadow: 0 3px 12px rgba(79,70,229,0.45);}
.stTabs [role="tab"]:focus-visible {outline: 2px solid #4F46E5; outline-offset: 2px;}

/* ---------- cards inside the panel ---------- */
.alert {background: var(--panel); border: 1px solid var(--rule); border-left: 4px solid var(--c); border-radius: 0;
  padding: 10px 14px; margin-bottom: 8px; box-shadow: 0 1px 2px rgba(20,27,61,0.04);}
.alert.critical {animation: edge 2.4s ease-in-out infinite;}
.a-head {display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: baseline; font-size: .82rem; color: var(--muted);}
.a-time {font-family: var(--mono); font-size: .95rem; color: var(--ink);}
.a-sev {color: var(--c); font-weight: 600;}
.alert .m {font-size: .97rem; margin: 4px 0 2px; color: var(--ink);}
.alert .r {color: #45506A; font-size: .87rem;}
.alert .r b {color: var(--ink); font-weight: 600;}
.prio {font-family: var(--mono); font-size: .8rem; color: var(--c); margin-right: 8px;}
.card {background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;}
.chip {display: inline-block; background: var(--panel2); border: 1px solid var(--rule); border-radius: 4px; padding: 3px 9px;
  margin: 2px 4px 2px 0; font-size: .84rem; color: var(--ink);}
.chip b {font-family: var(--mono); font-weight: 500;}
.caption {font-size: 1.12rem; border-left: 2px solid var(--teal); padding-left: 12px; margin: 8px 0 10px; color: var(--ink);}
.muted {color: var(--muted); font-size: .85rem;}
.tele {font-family: var(--mono); font-size: .8rem; color: var(--muted);}
.clock {font-family: var(--mono); font-size: 1.9rem; font-weight: 500; background: var(--tg-light);
  -webkit-background-clip: text; background-clip: text; color: transparent;}

/* ---------- Streamlit chrome ---------- */
.stButton > button, .stDownloadButton > button {border-radius: 6px; transition: border-color .15s, color .15s;}
.stTabs .stButton > button:hover {border-color: var(--teal); color: var(--teal);}
.stFormSubmitButton > button[kind="primaryFormSubmit"] {background: linear-gradient(90deg,#0E8C88,#4F46E5); color: #fff; border: 0; font-weight: 600;}
[data-testid="stChatMessage"] {background: var(--panel); border: 1px solid var(--rule); border-radius: 10px;}
[data-testid="stMultiSelectTagsContainer"] span[data-tag] {background: #E0F2F1 !important; border: 1px solid #A7D8D5;}
[data-testid="stMultiSelectTagsContainer"] span[data-tag], [data-testid="stMultiSelectTagsContainer"] span[data-tag] * {color: #0B5F5C !important;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #0B1026 0%, #0D2340 100%); border-right: 1px solid #1B3350;}
section[data-testid="stSidebar"] .stDownloadButton > button {background: rgba(255,255,255,0.06); border-color: #2A4A66; color: #E8F4F8;}
section[data-testid="stSidebar"] .stDownloadButton > button:hover {border-color: var(--mint); color: var(--mint);}
.brand {font-size: 1.15rem; font-weight: 600; color: #E8F4F8; display: flex; align-items: center; gap: 10px;}
.brand svg {flex: none;}
.gh {display: flex; align-items: center; justify-content: center; gap: 9px; margin-top: 10px; padding: 9px 12px;
  border-radius: 8px; border: 1px solid #2A4A66; background: rgba(255,255,255,0.06); color: #E8F4F8 !important;
  text-decoration: none !important; font-weight: 500; font-size: .92rem; transition: border-color .15s, color .15s, background .15s;}
.gh:hover {border-color: var(--mint); color: var(--mint) !important; background: rgba(94,234,212,0.08);}
.gh:focus-visible {outline: 2px solid var(--mint); outline-offset: 2px;}
/* pin the GitHub button to the bottom of the sidebar: the sidebar's content column becomes a full-height flex
   column and the button's block takes the leftover space above it */
[data-testid="stSidebarContent"] {display: flex; flex-direction: column;}
[data-testid="stSidebarUserContent"] {flex: 1 0 auto; display: flex; flex-direction: column; padding-bottom: 28px;}
[data-testid="stSidebarUserContent"] > div {flex: 1 0 auto; display: flex; flex-direction: column;}
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {flex: 1 0 auto;}
[data-testid="stSidebarUserContent"] [data-testid="stElementContainer"]:has(.gh) {margin-top: auto;}
.side-note {color: #A3BCCB; font-size: .84rem; line-height: 1.5;}
.mode {border: 1px solid #24405C; border-left: 3px solid var(--c); border-radius: 0; padding: 8px 12px; font-size: .86rem;
  margin: 12px 0; background: rgba(255,255,255,0.05); color: #DCE8F0;}

@keyframes pulse {0% {box-shadow: 0 0 0 0 #5EEAD480;} 70% {box-shadow: 0 0 0 9px #5EEAD400;} 100% {box-shadow: 0 0 0 0 #5EEAD400;}}
@keyframes spin {to {transform: rotate(360deg);}}
@keyframes blip {0% {opacity: 1; transform: scale(1.35);} 12% {transform: scale(1);} 75% {opacity: .3;} 100% {opacity: .3;}}
@keyframes reveal {from {opacity: 0; transform: translateY(4px);} to {opacity: 1;}}
@keyframes scan {0% {left: 0; opacity: 1;} 92% {opacity: 1;} 100% {left: 100%; opacity: 0;}}
@keyframes glow {0%, 100% {box-shadow: 0 0 3px var(--c);} 50% {box-shadow: 0 0 10px var(--c);}}
@keyframes edge {0%, 100% {border-left-color: #E03131;} 50% {border-left-color: #E0313155;}}
@media (max-width: 900px) {
  [data-testid="stMain"] {background: SPLITSTACK;}
  .split {grid-template-columns: 1fr; row-gap: 18px;} .radar {width: 170px; height: 170px;} .headline {font-size: 1.18rem;}}
@media (prefers-reduced-motion: reduce) {
  .live i, .radar .sweep, .radar .blip, .day .tick, .day .tick.critical, .day .flag, .day .scan, .alert.critical {animation: none !important;}
  .radar .blip {opacity: 1;} .day .scan {display: none;}}
</style>""".replace("SPLITBG", SPLIT).replace("SPLITSTACK", SPLIT_STACKED), unsafe_allow_html=True)


def style_fig(fig, height=None):
    """One chart style for the light panel."""
    fig.update_layout(font=dict(family="IBM Plex Sans Condensed, sans-serif", color=MUTED, size=12),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=RULE, font=dict(color=INK, family="IBM Plex Sans Condensed")),
                      legend=dict(font=dict(color=MUTED)))
    fig.update_xaxes(gridcolor="#E3E9F2", zerolinecolor="#E3E9F2", linecolor=RULE)
    fig.update_yaxes(gridcolor="#E3E9F2", zerolinecolor="#E3E9F2", linecolor=RULE)
    if height:
        fig.update_layout(height=height)
    return fig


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


def alert_card(a: dict, show_rec: bool = True) -> str:
    sev = a["severity"]
    rec = f'<div class="r"><b>Next step:</b> {html.escape(a["recommendation"])}</div>' if show_rec else ""
    where = html.escape(a["zone"] or "")
    return (f'<div class="alert {sev}" style="--c:{SEV_COLOR[sev]}"><div class="a-head">'
            f'<span class="a-time">{a["ts"][11:16]}</span><span class="a-sev">{sev.capitalize()}</span>'
            f'<span>{html.escape(a["rule"])}</span><span>{where}, frame {a["frame_id"]}</span></div>'
            f'<div class="m">{html.escape(a["message"])}</div>{rec}</div>')


def frames_by_id(ids: list[int]) -> list[dict]:
    if not ids:
        return []
    q = f"SELECT frame_id, hhmm, zone, description FROM frames WHERE frame_id IN ({','.join('?' * len(ids))}) ORDER BY ts"
    return IDX._q(q, ids)


# ============================================================ sidebar
DRONE_SVG = ('<svg width="30" height="30" viewBox="0 0 32 32" fill="none" stroke="#6EE7C8" stroke-width="1.6">'
             '<circle cx="7" cy="7" r="4"/><circle cx="25" cy="7" r="4"/><circle cx="7" cy="25" r="4"/>'
             '<circle cx="25" cy="25" r="4"/><path d="M10 10l12 12M22 10L10 22"/><rect x="13" y="13" width="6" height="6" '
             'rx="1.5" fill="#6EE7C8"/></svg>')

with st.sidebar:
    st.markdown(f'<div class="brand">{DRONE_SVG}Drone Security Analyst</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="side-note" style="margin-top:8px">{SITE_NAME}<br>Replaying {DAY} from drone DOCK&#8209;01</div>',
                unsafe_allow_html=True)
    if KEY:
        st.markdown(f'<div class="mode" style="--c:{PHOSPHOR}"><b>Gemini connected.</b> The summary and the chat '
                    f'agent use the LLM; alerts never wait for it.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="mode" style="--c:{MUTED}"><b>Rule-based mode.</b> Detection, alerts and search work '
                    f'fully. Add a Gemini key below for the AI summary and chat agent.</div>', unsafe_allow_html=True)
    with st.expander("Use your own Gemini key"):
        st.text_input("GEMINI_API_KEY", type="password", key="user_key",
                      help="Kept only in this browser session. Free key: aistudio.google.com")
    st.markdown(f'<a class="gh" href="{REPO_URL}" target="_blank" rel="noopener noreferrer">{GITHUB_SVG}'
                '<span>View the code on GitHub</span></a>', unsafe_allow_html=True)
    if st.session_state["injected"]:
        st.warning(f"{len(st.session_state['injected'])} test frame(s) injected")


# ============================================================ header: console + radar + day strip
import math  # noqa: E402

summ = cached_summary(INJ, KEY)
SWEEP_S, SCAN_S = 6.0, 2.2


def _mins(ts: str) -> int:
    return int(ts[11:13]) * 60 + int(ts[14:16])


def radar_html() -> str:
    xs = [z["x"] for z in ZONES.values()]
    ys = [z["y"] for z in ZONES.values()]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    reach = max(math.hypot(z["x"] - cx, z["y"] - cy) for z in ZONES.values()) or 1
    worst = {}
    for a in ALERTS:
        if a["sev_rank"] > worst.get(a["zone"], ("", -1))[1]:
            worst[a["zone"]] = (a["severity"], a["sev_rank"])
    parts = ['<div class="ring" style="width:33%;height:33%"></div>', '<div class="ring" style="width:66%;height:66%"></div>',
             '<div class="cross" style="left:50%;top:6%;bottom:6%;width:1px"></div>',
             '<div class="cross" style="top:50%;left:6%;right:6%;height:1px"></div>', '<div class="sweep"></div>']
    for zk, z in ZONES.items():
        dx, dy = (z["x"] - cx) / reach, (z["y"] - cy) / reach
        left, top = 50 + dx * 40, 50 - dy * 40
        if zk == "dock":
            parts.append(f'<div class="home" style="left:{left:.1f}%;top:{top:.1f}%" title="Drone dock"></div>')
            continue
        hit = worst.get(z["label"])
        if hit:
            ang = (math.degrees(math.atan2(dx, dy)) + 360) % 360  # clockwise from north, like the sweep
            parts.append(f'<div class="blip" title="{z["label"]}: worst alert {hit[0]}" style="left:{left:.1f}%;top:{top:.1f}%;'
                         f'--c:{SEV_COLOR[hit[0]]};--d:{ang / 360 * SWEEP_S:.2f}s"></div>')
        else:
            parts.append(f'<div class="z" style="left:{left:.1f}%;top:{top:.1f}%" title="{z["label"]}"></div>')
    return f'<div class="radar">{"".join(parts)}</div>'


def day_strip_html() -> str:
    night = ('<div class="night" style="left:0;width:25%"></div>'
             '<div class="night" style="left:91.667%;width:8.333%"></div>')
    ticks, flags, seen, last = [], [], set(), [-99.0, -99.0]  # two label rows; last label position per row
    for a in ALERTS:
        pos = _mins(a["ts"]) / 1440 * 100
        d = 0.2 + pos / 100 * SCAN_S
        ticks.append(f'<i class="tick {a["severity"]}" style="left:{pos:.2f}%;--c:{SEV_COLOR[a["severity"]]};--d:{d:.2f}s" '
                     f'title="{a["ts"][11:16]} {html.escape(a["rule"])}"></i>')
        if a["severity"] == "critical" and a["rule"] not in seen:
            seen.add(a["rule"])
            end = " end" if pos > 75 else ""
            row = len(flags) % 2  # alternate rows so neighbouring labels never collide at any width
            if pos - last[row] < 9:
                continue  # too crowded to label; the tick and its tooltip still show it
            last[row] = pos
            geo = "--row:0px;--h:29px" if row == 0 else "--row:16px;--h:13px"
            flags.append(f'<div class="flag{end}" style="left:{pos:.2f}%;--d:{d:.2f}s;{geo}"><b>{a["ts"][11:16]}</b>'
                         f'{html.escape(a["rule"])}</div>')
    hours = "".join(f'<span style="left:{h / 24 * 100:.3f}%">{h:02d}:00</span>' for h in (0, 6, 12, 18, 24))
    legend = "".join(f'<span><i style="background:{SEV_COLOR[k]}"></i>{k.capitalize()}</span>'
                     for k in ("critical", "high", "medium", "low"))
    legend += ('<span><i style="background:repeating-linear-gradient(135deg,#C9D4E4 0 3px,#AEBBD0 3px 6px)"></i>'
               'After hours (22:00 to 06:00)</span>')
    return (f'<div class="day"><div class="track">{night}</div>{"".join(ticks)}{"".join(flags)}<div class="scan"></div></div>'
            f'<div class="hours">{hours}</div><div class="legend">{legend}</div>')


by = ("Written by Gemini from today's indexed frames." if summ["mode"] == "llm"
      else "Generated from the index by rules (Gemini unavailable right now).")
ai = ('<span class="ai gt-l">Gemini connected</span>' if KEY else '<span class="ai">Rule-based mode</span>')
readouts = [(STATS["frames"], "frames analysed"), (STATS["objects"], "objects remembered"),
            (STATS["vehicles"], "vehicles"), (STATS["people"], "people"), (STATS["alerts"], "alerts"),
            (STATS["critical"], "critical")]
ro = "".join(f'<div><b class="{"hot" if l == "critical" and v else ""}">{v}</b><span>{l}</span></div>' for v, l in readouts)
n_zones_hit = len({a["zone"] for a in ALERTS})
st.markdown(f"""<div class="console"><div class="split">
<div class="half dark"><div class="status"><span class="live"><i></i>DOCK-01 patrol log</span><span><b>{SITE_NAME}</b></span></div>
<p class="headline">{html.escape(summ['text'])}</p><div class="byline">{by}</div>
<div class="readouts">{ro}</div></div>
<div class="half light"><div class="status"><span>Replay of {DAY}, {STATS['first_ts']} to {STATS['last_ts']}</span>{ai}</div>
<div class="radar-row">{radar_html()}<div class="radar-note"><b>Site radar</b><br>Each zone lights up in the colour of its
worst alert as the sweep passes. <span class="gt-l">{n_zones_hit} of {len(ZONES) - 1} zones</span> raised an alert today.<br><br>
The diamond in the middle is the drone dock.</div></div></div>
</div><div class="daycard">{day_strip_html()}</div></div>""", unsafe_allow_html=True)

tabs = st.tabs([":material/dashboard: Briefing", ":material/play_circle: Replay the day", ":material/warning: Alerts",
                ":material/list_alt: Event log", ":material/search: Search frames", ":material/psychology: Agent memory",
                ":material/smart_toy: Ask the agent", ":material/science: Test a scenario",
                ":material/account_tree: How it works"])

# ============================================================ 1. briefing
with tabs[0]:
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("#### Recommended actions")
        for r in ANALYST.recommendations():
            color = {"P1": SEV_COLOR["critical"], "P2": SEV_COLOR["high"], "P3": SEV_COLOR["low"]}[r["priority"]]
            st.markdown(f'<div class="alert" style="--c:{color}"><div class="m"><span class="prio">{r["priority"]}</span>'
                        f'<b>{html.escape(r["title"])}</b></div><div class="r">{html.escape(r["detail"])}</div></div>',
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
            fig.update_layout(barmode="stack", margin=dict(l=10, r=10, t=10, b=10), bargap=.25,
                              xaxis=dict(title="Hour of day", dtick=2), yaxis=dict(title="Alerts"),
                              legend=dict(orientation="h", y=1.15))
            style_fig(fig, 260)
            fig.add_vrect(x0=-0.5, x1=5.5, fillcolor="#5FA8FF", opacity=0.07, line_width=0)
            fig.add_vrect(x0=21.5, x1=23.5, fillcolor="#5FA8FF", opacity=0.07, line_width=0)
            st.plotly_chart(fig, use_container_width=True, key="alerts_by_hour")
            st.caption("Shaded = after-hours window (22:00–06:00).")
        st.markdown("#### Most serious incidents")
        for a in sorted(ALERTS, key=lambda a: -a["sev_rank"])[:4]:
            st.markdown(alert_card(a, show_rec=False), unsafe_allow_html=True)


# ============================================================ 2. live replay
def site_map(upto: list[dict], current: dict, alerts_upto: list[dict], key: str):
    fig = go.Figure()
    for gx in range(-150, 170, 25):  # survey grid, 25 m
        fig.add_shape(type="line", x0=gx, x1=gx, y0=-105, y1=135, line=dict(color="#16293C", width=1), layer="below")
    for gy in range(-100, 140, 25):
        fig.add_shape(type="line", x0=-150, x1=165, y0=gy, y1=gy, line=dict(color="#16293C", width=1), layer="below")
    fig.add_shape(type="rect", x0=-150, y0=-105, x1=165, y1=135, line=dict(color="#2A4A66", dash="dot"))
    for zk, z in ZONES.items():
        restricted = zk in RESTRICTED_ZONES
        fig.add_trace(go.Scatter(
            x=[z["x"]], y=[z["y"]], mode="markers+text", text=[z["label"]], textposition="top center",
            textfont=dict(size=11, color="#FF9B9B" if restricted else "#A9BBCF"),
            marker=dict(size=16 if zk == "dock" else 12, symbol="star" if zk == "dock" else "square",
                        color=PHOSPHOR if zk == "dock" else ("#FF5B5B44" if restricted else "#1C3550"),
                        line=dict(color="#FF5B5B" if restricted else "#3B5C7A", width=1)),
            hoverinfo="text", hovertext=f"{z['label']}{' (restricted)' if restricted else ''}", showlegend=False))
    mission = [f for f in upto if f["mission"] == current["mission"]]
    if mission:
        fig.add_trace(go.Scatter(x=[f["x"] for f in mission], y=[f["y"] for f in mission], mode="lines",
                                 line=dict(color=PHOSPHOR, width=2, dash="dot"), opacity=.7, showlegend=False,
                                 hoverinfo="skip"))
    for a in alerts_upto[-12:]:
        z = next((zz for zk, zz in ZONES.items() if zz["label"] == a["zone"]), None)
        if z:
            fig.add_trace(go.Scatter(x=[z["x"] + 7], y=[z["y"] - 7], mode="markers", showlegend=False,
                                     marker=dict(size=13, color=SEV_COLOR[a["severity"]], symbol="diamond",
                                                 line=dict(color=HULL, width=1)),
                                     hovertext=f"{a['ts'][11:16]} {a['message']}", hoverinfo="text"))
    fig.add_trace(go.Scatter(x=[current["x"]], y=[current["y"]], mode="markers", showlegend=False,
                             marker=dict(size=22, color=PHOSPHOR, symbol="circle-open", line=dict(width=3)),
                             hovertext="drone", hoverinfo="text"))
    style_fig(fig, 440)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="#0D1D2E",
                      xaxis=dict(visible=False, range=[-165, 185]),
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
        st.markdown(f'<div class="card"><div class="muted">Frame {f["frame_id"]}, {html.escape(f["mission"])}</div>'
                    f'<div><span class="clock">{f["hhmm"]}</span> '
                    f'<span class="muted" style="font-size:1rem">over the {zone_label(f["zone"])}</span></div>'
                    f'<div class="caption">“{html.escape(f["description"])}”</div>'
                    f'<div class="tele">ALT {f["alt"]} m &nbsp; BAT {f["battery"]:.0f}% &nbsp; WIND {f["wind"]} m/s &nbsp; '
                    f'{f["lat"]:.5f}, {f["lon"]:.5f}</div></div>', unsafe_allow_html=True)
        if dets:
            chips = "".join(f'<span class="chip" style="border-color:{KIND_COLOR.get(d["obj_class"], RULE)}">'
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
        play = st.button("Play next 25 frames", use_container_width=True)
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
    st.caption("Diamonds are alerts raised so far. The dotted mint line is this mission's flight path. "
               "Red squares are restricted zones. Grid squares are 25 m.")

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
    b[0].button("All truck events", on_click=preset, kwargs=dict(obj="truck"), use_container_width=True)
    b[1].button("People at night", on_click=preset, kwargs=dict(obj="person", fr="22:00", to="06:00"),
                use_container_width=True)
    b[2].button("Fuel storage", on_click=preset, kwargs=dict(zone="fuel_storage"), use_container_width=True)
    b[3].button("Plate MH12FB1501", on_click=preset, kwargs=dict(obj="MH12FB1501"), use_container_width=True)
    b[4].button("Text: smoke", on_click=preset, kwargs=dict(text="smoke"), use_container_width=True)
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
        fig.update_layout(margin=dict(l=10, r=10, t=36, b=10), title=dict(text="Who was seen when (◆ is an alert)",
                          font=dict(color=INK, size=15)), xaxis=dict(tickformat="%H:%M"), legend=dict(orientation="h", y=-0.12))
        style_fig(fig, 520)
        fig.update_layout(plot_bgcolor="#F7F9FC")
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
        with st.chat_message("assistant", avatar=":material/flight:"):
            st.markdown(m["a"])
            if m.get("note"):
                st.caption(m["note"])
            with st.expander(f"How I answered · {'LLM agent' if m['mode'] == 'llm' else 'rule-based router'}"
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
        go_ = st.form_submit_button("Process frame", type="primary")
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
        if st.button("Remove all test frames"):
            st.session_state["injected"] = []
            st.session_state.pop("last_injected", None)
            st.rerun()

# ============================================================ 9. how it works
with tabs[8]:
    st.markdown("#### Architecture")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent";
 node [shape=box style="rounded,filled" fillcolor="#112233" color="#6EE7C8" fontcolor="#DCE6F0" fontname="IBM Plex Sans Condensed" fontsize=11];
 edge [color="#3B5C7A" fontcolor="#8297AD" fontsize=9 fontname="IBM Plex Sans Condensed"];
 drone [label="Docked drone\\nvideo + telemetry" fillcolor="#0F2A35"];
 ingest [label="Ingest\\n(frame stream, in order)"];
 perc [label="Perception\\ncaption → objects\\n(VLM in production)"];
 mem [label="World model / memory\\nre-ID, visits, dwell"];
 rules [label="Rule engine\\ncooldown · escalation\\ncontext linking"];
 idx [label="Frame index\\nSQLite + FTS5"];
 alerts [label="Alerts\\n+ recommendations" fillcolor="#2A1418" color="#FF5B5B"];
 agent [label="Analyst agent (LLM)\\ntool calls over index\\nsummary · Q&A"];
 ui [label="Dashboard" fillcolor="#0F2A35"];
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
