"""Optional: let a model that can hear (Google Gemini) listen to a piece of the song.

Nothing else in the tool needs this. It runs only if GEMINI_API_KEY is set.
GEMINI_MODEL picks the model (default below); change it if Google renames models.
Untested here: no key was available when this was written.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import urllib.request

DEFAULT_MODEL = "gemini-2.5-flash"


def ask_audio(path: str, start: float, dur: float, question: str) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return ("GEMINI_API_KEY is not set, so nothing was sent. The rest of the tool works without it: "
                "use `va.py hits` and `va.py look` instead.")
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    with tempfile.TemporaryDirectory() as td:
        mp3 = os.path.join(td, "clip.mp3")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", path,
                        "-vn", "-ac", "1", "-b:a", "128k", mp3], check=True)
        with open(mp3, "rb") as f:
            data = base64.b64encode(f.read()).decode()
    body = {"contents": [{"parts": [
        {"inline_data": {"mime_type": "audio/mp3", "data": data}},
        {"text": f"This clip starts at {start:.3f} s of the song and lasts {dur:.2f} s. {question}"},
    ]}]}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=120) as r:
        j = json.load(r)
    try:
        return j["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        return json.dumps(j)[:2000]
