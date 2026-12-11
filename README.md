# Drone Security Analyst Agent

A prototype agent that watches a property through a docked drone. It reads the drone's
telemetry and frame captions as they arrive, works out what is happening, remembers each
object across the whole day, raises security and safety alerts, and indexes every frame
so it can be searched and questioned later.

**Live app:** https://security-domain.streamlit.app/

```
frame (caption + telemetry)
  -> Perception   detector.py   caption -> objects, colour/make/plate, clothing, activity, confidence
  -> Memory       memory.py     same object across frames? visits, dwell time, history
  -> Reasoning    rules.py      16 rules, cooldown, escalation, merged + linked alerts
  -> Index        index.py      SQLite + FTS5, query by time / object / zone / text
  -> Analyst      analyst.py    one-line summary, recommendations, tool-using Q&A (Gemini)
  -> Dashboard    app.py        Streamlit
```

## Run

```bash
pip install -r requirements.txt
python -m pytest -q            # 40 behaviour tests
streamlit run app.py
```

Optional: set `GEMINI_API_KEY` (env var or `.streamlit/secrets.toml`) for the LLM summary
and the tool-using chat agent. Without a key, everything else still works and chat uses a
deterministic router that calls the same tools.

## Layout

| Path | What |
|---|---|
| `sim/scenario.py` | Simulated 24 h of patrol flights: 399 frames, scripted incidents + seeded quiet frames |
| `agent/config.py` | Site zones and every rule threshold |
| `agent/detector.py` | Caption parser (stand-in for a VLM) |
| `agent/memory.py` | World model: re-identification, visits, dwell, event log |
| `agent/rules.py` | Alert rules and engine |
| `agent/index.py` | Frame index |
| `agent/analyst.py` | Summary, recommendations, Q&A agent |
| `data/frames.json` | The simulated day the app replays (regenerate with `python -m sim.scenario`) |
| `app.py` | Streamlit dashboard |
| `tests/test_agent.py` | Tests |

## Dashboard

| Tab | What it shows |
|---|---|
| Briefing | Recommended actions for the day's most serious incidents, and alerts by hour |
| Replay the day | Step through frames with the site map, detections, alerts and the agent's memory at that moment |
| Alerts | Every alert, filterable by severity and category |
| Event log | Everything the agent logged, with context |
| Search frames | Query the index by time range, object, zone, plate or free text |
| Agent memory | Each tracked person and vehicle: visits, dwell time, linked alerts |
| Ask the agent | Follow-up questions; the agent answers by calling index tools and shows which ones it used |
| Test a scenario | Inject your own frame and watch the pipeline react, with the full day as context |
| How it works | Architecture and how it would scale |
