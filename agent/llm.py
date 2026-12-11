"""Thin Gemini REST client. No SDK, so nothing breaks if the SDK changes.

Set GEMINI_API_KEY (and optionally GEMINI_MODEL). Without a key every caller
falls back to deterministic logic, so the app always works.
"""
from __future__ import annotations

import json
import os
import re
import time

import requests

# Tried in order. Google retires model names for new keys, so a 404 moves on to the next one
# ("-latest" aliases track the current model). Lite models first: they answer in a few seconds,
# which matters more for a live dashboard than the bigger models' extra reasoning (the tool
# results already hold the facts).
MODEL_CANDIDATES = ["gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-flash-latest",
                    "gemini-3.5-flash", "gemini-2.5-flash"]
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Fail fast: a dashboard must never sit on a spinner waiting for a slow model.
CONNECT_TIMEOUT = 5    # seconds to reach Google
READ_TIMEOUT = 10      # seconds one model gets to answer before we try the next one
CALL_BUDGET = 15       # seconds one chat() call may spend across all models
COOLDOWN = 60          # after Gemini times out completely, skip it for this long

# Shared by every LLM instance in the process (Streamlit builds a new client on each rerun):
# which model answered last, and until when Gemini is being skipped.
_state = {"good_model": None, "down_until": 0.0}


def reset_state() -> None:
    _state.update(good_model=None, down_until=0.0)


class LLM:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or ""
        pinned = model or os.getenv("GEMINI_MODEL")
        self.candidates = [pinned] + MODEL_CANDIDATES if pinned else list(MODEL_CANDIDATES)
        good = _state["good_model"]
        self.model = good if good in self.candidates else self.candidates[0]
        self.last_error: str | None = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _next_model(self) -> None:
        self.model = self.candidates[(self.candidates.index(self.model) + 1) % len(self.candidates)]

    def _give_up_slow(self, why: str) -> None:
        _state["down_until"] = time.monotonic() + COOLDOWN
        self.last_error = f"Gemini too slow ({why}); using the rule-based path for the next {COOLDOWN}s"

    def chat(self, messages: list[dict], system: str = "", json_mode: bool = False,
             temperature: float = 0.2) -> str | None:
        """messages: [{"role": "user"|"model", "text": "..."}]. Returns text or None on failure."""
        if not self.available:
            return None
        start = time.monotonic()
        if start < _state["down_until"]:
            self.last_error = (f"Gemini was too slow a moment ago; skipping it for another "
                               f"{int(_state['down_until'] - start)}s")
            return None
        deadline = start + CALL_BUDGET
        body = {
            "contents": [{"role": m["role"], "parts": [{"text": m["text"]}]} for m in messages],
            "generationConfig": {"temperature": temperature},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        tried = 0
        while True:
            left = deadline - time.monotonic()
            if left < 1:
                self._give_up_slow(f"no reply within {CALL_BUDGET}s")
                return None
            try:
                r = requests.post(URL.format(model=self.model), json=body,
                                  timeout=(CONNECT_TIMEOUT, min(READ_TIMEOUT, left)),
                                  headers={"x-goog-api-key": self.api_key})
            except requests.Timeout:
                tried += 1
                if tried < len(self.candidates):  # this model is slow right now -> try the next one
                    self._next_model()
                    continue
                self._give_up_slow("every model timed out")
                return None
            except Exception as e:  # network
                self.last_error = str(e)[:200]
                return None
            tried += 1
            # 404 = model retired for this key, 429 = quota, 5xx = overloaded -> try the next model
            if r.status_code in (404, 429, 500, 503) and tried < len(self.candidates):
                self._next_model()
                continue
            if r.status_code != 200:
                self.last_error = f"HTTP {r.status_code} ({self.model}): {r.text[:160]}"
                return None
            try:
                cand = r.json()["candidates"][0]
                parts = cand.get("content", {}).get("parts", [])
            except Exception as e:  # blocked / schema change
                self.last_error = f"bad response from {self.model}: {str(e)[:120]}"
                return None
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if not text:
                self.last_error = f"empty response from {self.model} (finishReason={cand.get('finishReason')})"
                return None
            self.last_error = None
            _state["good_model"] = self.model
            return text

    def chat_json(self, messages, system="") -> dict | None:
        """JSON reply as a dict. One retry with a nudge if the model returns empty or unparseable text."""
        for attempt in range(2):
            msgs = messages if attempt == 0 else messages + [
                {"role": "user", "text": "Your last reply was not valid JSON. Reply with one JSON object only."}]
            txt = self.chat(msgs, system, json_mode=True)
            if txt is None:
                if self.last_error and self.last_error.startswith("empty response"):
                    continue
                return None
            obj = _parse_json(txt)
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                obj = obj[0]
            if isinstance(obj, dict):
                return obj
            self.last_error = f"unparseable JSON from {self.model}: {txt[:80]!r}"
        return None


def _parse_json(txt: str):
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            return None
