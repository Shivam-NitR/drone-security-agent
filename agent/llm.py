"""Thin Gemini REST client. No SDK, so nothing breaks if the SDK changes.

Set GEMINI_API_KEY (and optionally GEMINI_MODEL). Without a key every caller
falls back to deterministic logic, so the app always works.
"""
from __future__ import annotations

import json
import os
import re

import requests

DEFAULT_MODEL = "gemini-2.5-flash"
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class LLM:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or ""
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self.last_error: str | None = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict], system: str = "", json_mode: bool = False,
             temperature: float = 0.2, timeout: int = 40) -> str | None:
        """messages: [{"role": "user"|"model", "text": "..."}]. Returns text or None on failure."""
        if not self.available:
            return None
        body = {
            "contents": [{"role": m["role"], "parts": [{"text": m["text"]}]} for m in messages],
            "generationConfig": {"temperature": temperature},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        try:
            r = requests.post(URL.format(model=self.model), json=body, timeout=timeout,
                              headers={"x-goog-api-key": self.api_key})
            if r.status_code != 200:
                self.last_error = f"HTTP {r.status_code}: {r.text[:200]}"
                return None
            data = r.json()
            parts = data["candidates"][0]["content"]["parts"]
            self.last_error = None
            return "".join(p.get("text", "") for p in parts).strip()
        except Exception as e:  # network, quota, schema change...
            self.last_error = str(e)[:200]
            return None

    def chat_json(self, messages, system="") -> dict | None:
        txt = self.chat(messages, system, json_mode=True)
        if not txt:
            return None
        try:
            return json.loads(txt)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                return json.loads(m.group(0)) if m else None
            except json.JSONDecodeError:
                return None
