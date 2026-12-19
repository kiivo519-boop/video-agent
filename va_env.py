"""Finds ffmpeg/ffprobe even when they are not on PATH yet (stdlib only).

On Windows, `winget install Gyan.FFmpeg` puts ffmpeg in a folder that is added to PATH only
for programs started after the install, so an app that was already open (the Claude app,
a terminal) does not see it. setup() looks in the usual install folders and adds the one it
finds to PATH for this process, so every `ffmpeg` call in the tool works.
Set VA_FFMPEG to a folder (or to ffmpeg.exe) to point the tool at a copy of your own.
"""
from __future__ import annotations

import glob
import os
import shutil
import sys

WIN = sys.platform.startswith("win")
EXE = ".exe" if WIN else ""


def _candidates():
    env = os.environ.get("VA_FFMPEG")
    if env:
        yield env if os.path.isdir(env) else os.path.dirname(env)
    here = os.path.dirname(os.path.abspath(__file__))
    yield os.path.join(here, "ffmpeg", "bin")
    yield os.path.join(here, "ffmpeg")
    if WIN:
        la = os.environ.get("LOCALAPPDATA", "")
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        home = os.path.expanduser("~")
        yield os.path.join(la, "Microsoft", "WinGet", "Links")
        for pat in (os.path.join(la, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "*", "bin"),
                    os.path.join(la, "Microsoft", "WinGet", "Packages", "BtbN.FFmpeg*", "*", "bin"),
                    os.path.join(pf, "ffmpeg*", "bin"),
                    r"C:\ffmpeg*\bin", r"C:\ffmpeg*\*\bin", r"D:\ffmpeg*\bin", r"D:\ffmpeg*\*\bin",
                    os.path.join(home, "Downloads", "ffmpeg*", "bin"),
                    os.path.join(home, "Downloads", "ffmpeg*", "*", "bin")):
            yield from sorted(glob.glob(pat), reverse=True)
        yield r"C:\ProgramData\chocolatey\bin"
        yield os.path.join(home, "scoop", "shims")
    else:
        yield "/opt/homebrew/bin"
        yield "/usr/local/bin"


def find(tool="ffmpeg"):
    """Full path of ffmpeg/ffprobe, or None."""
    p = shutil.which(tool)
    if p:
        return p
    for d in _candidates():
        f = os.path.join(d, tool + EXE)
        if d and os.path.isfile(f):
            return f
    return None


def setup():
    """Put the folder with ffmpeg on PATH for this process (no-op when it is already there)."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return True
    for tool in ("ffmpeg", "ffprobe"):
        f = find(tool)
        if f:
            d = os.path.dirname(f)
            if d not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
