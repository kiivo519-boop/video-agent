#!/usr/bin/env python3
"""va: a frame-exact edit tool that an AI coding agent (Claude Code, Codex) drives
from the command line. The agent makes one edit, renders only the piece around it,
looks at the frames and the sound drawn under them, and fixes it.

Run `python va.py help` for the commands. Everything is saved after every command,
so a power cut loses nothing: run the same command again and it carries on.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if len(sys.argv) > 1 and sys.argv[1] == "doctor":   # runs with nothing installed yet
    import va_doctor
    sys.exit(va_doctor.main(sys.argv[2:]))

import va_env  # noqa: E402

va_env.setup()       # finds ffmpeg in the usual install folders even when PATH is stale
try:
    import va_audio  # noqa: E402
    import va_video  # noqa: E402
except ImportError as _e:
    sys.exit(f"Missing library: {_e}. Run: python \"{os.path.join(HERE, 'va.py')}\" doctor --install")

PROJ = "project.json"


# ----------------------------------------------------------------------------- project file

def proj_dir(args):
    d = os.path.abspath(getattr(args, "project", None) or os.environ.get("VA_PROJECT") or ".")
    return d


def _abs(d, p):
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(d, p))


def _rel(d, p):
    p = os.path.abspath(p)
    try:
        r = os.path.relpath(p, d)
        return p if r.startswith("..") else r
    except ValueError:  # other drive on Windows
        return p


def load(d):
    path = os.path.join(d, PROJ)
    if not os.path.exists(path):
        sys.exit(f"No {PROJ} in {d}. Start with: python va.py new --project {d} --music SONG")
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    p["_dir"] = d
    for k in ("base",):
        if p.get(k):
            p[k] = _abs(d, p[k])
    if p.get("music"):
        p["music"]["path"] = _abs(d, p["music"]["path"])
    pos = 0
    if p.get("base"):
        p["_base_cuts"] = base_cuts(p)
    for c in p.get("clips", []):
        c["src"] = _abs(d, c["src"])
        c["start"] = pos
        pos = c["until"]
    return p


def base_cuts(p):
    """Cuts already inside a finished base video (cached), so looks can show them."""
    cache = os.path.join(p["_dir"], "cache")
    key = va_audio.file_key(p["base"], p["fps"], "cuts1")
    path = os.path.join(cache, f"cuts_{key}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return set(json.load(f))
    stats, _ = va_video.frame_stats(p["base"], p["fps"])
    cuts, _ = va_video.detect_cuts(stats)
    os.makedirs(cache, exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump([c["frame"] for c in cuts], f)
    os.replace(path + ".tmp", path)
    return {c["frame"] for c in cuts}


def save(p, note):
    d = p["_dir"]
    q = json.loads(json.dumps({k: v for k, v in p.items() if not k.startswith("_")}))
    if q.get("base"):
        q["base"] = _rel(d, q["base"])
    if q.get("music"):
        q["music"]["path"] = _rel(d, q["music"]["path"])
    for c in q.get("clips", []):
        c["src"] = _rel(d, c["src"])
        c.pop("start", None)
    path = os.path.join(d, PROJ)
    hist = os.path.join(d, ".history")
    os.makedirs(hist, exist_ok=True)
    if os.path.exists(path):
        n = len(glob.glob(os.path.join(hist, "*.json")))
        shutil.copy2(path, os.path.join(hist, f"{n:05d}.json"))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(q, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(os.path.join(d, "edits.log"), "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}  {note}\n")


def next_id(p, prefix, key):
    n = 1 + max([int(x["id"][1:]) for x in p.get(key, []) if x["id"][1:].isdigit()] or [0])
    return f"{prefix}{n}"


def hits(p):
    src, start = audio_src(p)
    if not src:
        sys.exit("Project has no sound (no --music and no --base).")
    dur = None
    if p.get("music") and p["music"].get("dur"):
        dur = p["music"]["dur"]
    return va_audio.cached_analyze(src, p["fps"], start, dur, os.path.join(p["_dir"], "cache"))


def make_ctx(p):
    import va_fx2
    return va_fx2.Ctx(hits(p)["events"], os.path.join(p["_dir"], "cache"), p["fps"], proj=p,
                      raw_masks=p.get("masks") == "raw")


def audio_src(p):
    if p.get("music"):
        return p["music"]["path"], float(p["music"].get("start", 0.0))
    if p.get("base"):
        return p["base"], 0.0
    return None, 0.0


# ----------------------------------------------------------------------------- time parsing + snapping

def timecode(s, fps, tc_fps=None):
    """Frame of a timecode. 'm:ss' or 'm:ss.xx' = minutes and seconds; CapCut style with frames:
    'mm:ss:ff' and 'hh:mm:ss:ff' (ff = frame inside the second, counted at tc_fps, default fps).
    Plain '3.9' or '3.9s' = seconds, '3,9' too. Raises ValueError on anything else."""
    s = s.strip().replace(",", ".")
    tc_fps = tc_fps or fps
    parts = s.split(":")
    if len(parts) == 1:
        return int(round(float(s.rstrip("s")) * fps))
    if len(parts) == 2:
        return int(round((int(parts[0]) * 60 + float(parts[1])) * fps))
    if len(parts) in (3, 4):
        nums = [int(x) for x in parts]
        h, m, sec, ff = ([0] + nums) if len(nums) == 3 else nums
        if ff >= tc_fps or sec >= 60 or m >= 60:
            raise ValueError(f"{s}: frames must be below {tc_fps:g} and seconds below 60 "
                             f"(CapCut style is mm:ss:ff or hh:mm:ss:ff)")
        return int(round((h * 3600 + m * 60 + sec) * fps + ff * fps / tc_fps))
    raise ValueError(s)


def parse_frame(p, s):
    """'3.9' seconds, 'f117' frame, '0:12' m:ss, '00:03:12' CapCut mm:ss:ff, 'e4' = frame of effect e4,
    'c2' = cut into clip c2, 'm5' = the user's timing mark 5."""
    s = str(s).strip()
    fps = p["fps"]
    if s.startswith("f") and s[1:].lstrip("-").isdigit():
        return int(s[1:])
    if s[:1] in ("e", "c") and s[1:].isdigit():
        for e in p.get("effects", []) + p.get("clips", []):
            if e["id"] == s:
                return e.get("frame", e.get("start"))
        sys.exit(f"No item {s}")
    if s[:1] == "m" and s[1:].isdigit():
        for m in p.get("marks", []):
            if m["id"] == s:
                return m["frame"]
        sys.exit(f"No mark {s} (see: python va.py marks list)")
    try:
        return timecode(s, fps, p.get("tc_fps"))
    except ValueError as e:
        sys.exit(f"Can't read the time '{s}': {e}")


SNAP_KINDS = {
    "kick": ["kick"], "snare": ["snare"], "hat": ["hat"], "accent": ["accent"], "drop": ["drop"],
    "beat": ["beat"], "onset": ["onset"], "any": ["kick", "snare", "accent", "drop", "onset"],
    "strong": ["accent", "drop"],
}


def snap(p, frame, kind, window, min_s=0.0):
    if not kind or kind == "none":
        return frame, None
    if kind == "mark":                     # the user's own timings
        ms = p.get("marks", [])
        if not ms:
            sys.exit("No timing marks yet: python va.py marks import TIMINGS.txt")
        m = min(ms, key=lambda m: abs(m["frame"] - frame))
        if abs(m["frame"] - frame) / p["fps"] > window:
            sys.exit(f"No mark within {window}s of f{frame}; nearest {m['id']} at f{m['frame']}. Use --at {m['id']}.")
        return m["frame"], {"t": m["frame"] / p["fps"], "frame": m["frame"], "kind": "mark", "s": 1.0, "sub": 0.0,
                            "label": m.get("label", "")}
    ev = hits(p)["events"]
    t = frame / p["fps"]
    e = va_audio.nearest(ev, t, SNAP_KINDS.get(kind, [kind]), min_s)
    if e is None or abs(e["t"] - t) > window:
        near = f"nearest {kind}: {e['t']:.3f}s (f{e['frame']})" if e else f"no {kind} found"
        sys.exit(f"Nothing to snap to within {window}s of {t:.3f}s; {near}. Use a bigger --window or another --snap.")
    return e["frame"], e

# ----------------------------------------------------------------------------- the user's timing marks

_TC = r"(?:f\d+|\d{1,2}(?::\d{1,2}){1,3}(?:[.,]\d+)?|\d+(?:[.,]\d+)?s?)"


def parse_timing_line(line):
    """'00:03:12 звук фотоаппарата', '1) 0:03:12-0:05:00 замедление', '3.4 — вспышка'
    -> (start_token, end_token or None, label) or None for a line with no time."""
    import re
    ln = line.strip().lstrip("\ufeff")
    if not ln or ln.startswith("#"):
        return None
    ln = re.sub(r"^(?:\d{1,3}[).]\s+|[-*\u2022]\s+)", "", ln)        # list numbers and bullets
    m = re.match(rf"\s*({_TC})(?:\s*(?:-|\u2013|\u2014|до|to)\s*({_TC})(?![\w:]))?", ln)
    if not m:
        return None
    label = ln[m.end():].strip(" \t-\u2013\u2014:;,.|")
    return m.group(1), m.group(2), label


def _mark_frame(p, tok, tc_fps, offset):
    if tok.startswith("f"):
        f = int(tok[1:])
    else:
        f = timecode(tok, p["fps"], tc_fps)
    return f - int(round(offset * p["fps"]))


def _tc(f, fps):
    s, ff = divmod(int(f), int(round(fps)))
    return f"{s // 60:02d}:{s % 60:02d}:{ff:02d}"


def cmd_marks(a):
    d = proj_dir(a)
    p = load(d)
    fps = p["fps"]
    tc_fps = a.tc_fps or p.get("tc_fps") or fps
    marks = p.setdefault("marks", [])
    if a.action == "import":
        if not a.arg:
            sys.exit("marks import TIMINGS.txt")
        with open(a.arg, encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
        new, skipped, order_ok, last = [], [], True, -1
        for i, line in enumerate(lines, 1):
            r = parse_timing_line(line)
            if r is None:
                if line.strip() and not line.strip().startswith("#"):
                    skipped.append((i, line.strip()))
                continue
            t0, t1, label = r
            try:
                f0 = _mark_frame(p, t0, tc_fps, a.offset)
                f1 = _mark_frame(p, t1, tc_fps, a.offset) if t1 else None
            except ValueError as e:
                sys.exit(f"Line {i}: {e}")
            if f0 < last:
                order_ok = False
            last = f0
            m = {"frame": f0, "label": label, "src": t0 + (f"-{t1}" if t1 else ""), "line": i}
            if f1 is not None:
                m["to"] = f1
            new.append(m)
        if not new:
            sys.exit("No times found in the file. Write one mark per line: 00:03:12 what happens there")
        if a.replace:
            marks.clear()
        marks.extend(new)
        marks.sort(key=lambda m: m["frame"])
        for i, m in enumerate(marks, 1):
            m["id"] = f"m{i}"
        if a.tc_fps:
            p["tc_fps"] = a.tc_fps
        save(p, f"marks import {a.arg} ({len(new)} marks)")
        print(f"Read {len(new)} marks from {a.arg}" + (f" (timecode frames at {tc_fps:g} fps)" if tc_fps != fps else ""))
        if not order_ok:
            print("NOTE: the times in the file are not in order. Sorted by time; check the labels still match.")
        for i, line in skipped:
            print(f"  skipped line {i} (no time): {line[:70]}")
        a.action = "list"
    elif a.action == "add":
        if not a.arg:
            sys.exit("marks add TIME --label '...' [--to TIME]")
        m = {"frame": parse_frame(p, a.arg), "label": a.label or "", "src": a.arg}
        if a.to:
            m["to"] = parse_frame(p, a.to)
        marks.append(m)
        marks.sort(key=lambda m: m["frame"])
        for i, x in enumerate(marks, 1):
            x["id"] = f"m{i}"
        save(p, f"marks add {a.arg} {a.label or ''}")
        a.action = "list"
    elif a.action == "rm":
        ids = set((a.arg or "").split(","))
        left = [m for m in marks if m["id"] not in ids]
        if len(left) == len(marks):
            sys.exit(f"No mark {a.arg}")
        marks[:] = left
        for i, x in enumerate(marks, 1):
            x["id"] = f"m{i}"
        save(p, f"marks rm {a.arg}")
        a.action = "list"
    elif a.action == "clear":
        marks.clear()
        save(p, "marks clear")
        print("All marks removed.")
        return
    # list: each mark, the sound under it, and what looks off
    if not marks:
        print("No marks. Put the user's timings in a text file, one per line (00:03:12 what happens), then:\n"
              "  python va.py marks import timings.txt")
        return
    res = hits(p)
    ev = res["events"]
    total = int(round(res["duration"] * fps))
    win = max(1, int(round(a.window * fps)))
    print(f"{len(marks)} marks (project {fps:g} fps). 'sound' = the nearest hit within {win} frames.")
    print("id    timecode     frame   sec      sound here            label")
    from collections import defaultdict
    by_label = defaultdict(list)
    warn = []
    prev = None
    for m in marks:
        near = [e for e in ev if abs(e["frame"] - m["frame"]) <= win and e["kind"] in ("drop", "accent", "kick", "snare", "onset")]
        rank = {"drop": 0, "accent": 1, "kick": 2, "snare": 3, "onset": 4}
        near.sort(key=lambda e: (rank[e["kind"]], abs(e["frame"] - m["frame"])))
        if near:
            e = near[0]
            dfr = e["frame"] - m["frame"]
            snd = f"{e['kind']} {e['s']:.2f}" + (f" {dfr:+d}fr" if dfr else " on")
        else:
            snd = "-"
        span = f"-f{m['to']}" if m.get("to") is not None else ""
        print(f"{m['id']:<5} {_tc(m['frame'], fps):<12} f{m['frame']:<5}{span:<7} {m['frame'] / fps:6.2f}   {snd:<20}  {m.get('label', '')}")
        if m.get("label"):
            by_label[m["label"].lower()].append(m["id"])
        if m["frame"] >= total:
            warn.append(f"{m['id']} is after the end of the sound ({total / fps:.2f}s)")
        if prev is not None and m["frame"] - prev["frame"] <= 1:
            warn.append(f"{prev['id']} and {m['id']} are {m['frame'] - prev['frame']} frame apart (typo?)")
        prev = m
    rep = {k: v for k, v in by_label.items() if len(v) > 1}
    if rep:
        print("\nSame label on several marks (check each one sits on its own sound):")
        for k, v in rep.items():
            print(f"  '{k}' x{len(v)}: {' '.join(v)}")
    big = [e for e in ev if e["kind"] in ("drop", "accent") and e["s"] >= a.min
           and not any(abs(e["frame"] - m["frame"]) <= win for m in marks)]
    if big:
        print(f"\nBig moments with no mark near them ({len(big)}): "
              + ", ".join(f"{e['kind']} f{e['frame']} ({_tc(e['frame'], fps)})" for e in big[:12])
              + (" ..." if len(big) > 12 else ""))
    for w in warn:
        print("WARNING:", w)
    print("\nUse a mark anywhere a time goes: clip add SRC --in 4 --until m3 ; fx add accent --at m5 ; look m5")


# ----------------------------------------------------------------------------- commands

def cmd_new(a):
    d = proj_dir(a)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, PROJ)) and not a.force:
        sys.exit(f"{PROJ} already exists in {d} (use --force to replace)")
    w, h = map(int, a.size.lower().split("x"))
    p = {"version": 1, "fps": a.fps, "size": [w, h], "effects": [], "clips": [], "_dir": d}
    if a.music:
        p["music"] = {"path": os.path.abspath(a.music), "start": a.music_start}
        if a.music_dur:
            p["music"]["dur"] = a.music_dur
    if a.base:
        p["base"] = os.path.abspath(a.base)
        info = va_video.probe(a.base)
        if a.size == "auto":
            pass
    save(p, "new project")
    print(f"Project ready: {os.path.join(d, PROJ)}  fps={a.fps} size={w}x{h}")
    print("Next: python va.py hits   (list the hits of the music, frame by frame)")


def cmd_hits(a):
    if a.file:
        res = va_audio.analyze(a.file, a.fps or va_video.probe(a.file).get("fps", 30.0), a.start or 0.0, a.dur)
        fps = res["fps"]
    else:
        p = load(proj_dir(a))
        res = hits(p)
        fps = p["fps"]
    kinds = a.kinds.split(",") if a.kinds else ["drop", "accent", "kick", "snare"]
    t0 = a.frm or 0.0
    t1 = a.to or 1e9
    rows = [e for e in res["events"] if e["kind"] in kinds and t0 <= e["t"] <= t1 and e["s"] >= a.min]
    if a.json:
        print(json.dumps({"tempo_bpm": res["tempo_bpm"], "fps": fps, "events": rows}, ensure_ascii=False))
        return
    print(f"fps {fps}  tempo ~{res['tempo_bpm']} BPM (may be half/double)  length {res['duration']}s")
    print("frame   time(s)  kind    strength  where-in-frame(-0.5..0.5)")
    for e in rows:
        extra = ""
        if "loud_x" in e:
            extra = f"  louder x{e['loud_x']}"
        if "energy_x" in e:
            extra = f"  energy x{e['energy_x']} bass x{e.get('bass_x')}"
        print(f"f{e['frame']:<6} {e['t']:8.3f}  {e['kind']:<7} {e['s']:.2f}      {e['sub']:+.2f}{extra}")
    print(f"{len(rows)} rows. Drops and accents are the moments for big effects; kicks for cuts and small punches.")


def source_cuts(src, t0, t1, fps=30.0):
    """Cuts inside a source span (seconds from t0). A clip should not run across one by accident."""
    import numpy as np
    n = max(2, int(round((t1 - t0) * fps)))
    prev = None
    out = []
    for i, fr in enumerate(va_video.decode(src, fps, 96, 54, start_s=t0, nframes=n, fit="pad")):
        g = va_video.thumb_gray(fr)
        if prev is not None and float(np.abs(g - prev).mean()) > 28:
            out.append(round(t0 + i / fps, 2))
        prev = g
    return out


def _warn_source_cuts(p, c):
    L = c["until"] - c["start"]
    span = L / p["fps"] * (c["ramp"]["avg"] if c.get("ramp") else c.get("speed", 1.0))
    cuts = source_cuts(c["src"], c["in"], c["in"] + span)
    if cuts:
        print(f"  WARNING {c['id']}: the source has a cut at {', '.join(str(x) + 's' for x in cuts)} inside this clip "
              f"(it plays {c['in']:.2f}-{c['in'] + span:.2f}s of the source). Move --in, or lower --ramp-avg/--speed.")


def cmd_clip(a):
    p = load(proj_dir(a))
    clips = p.setdefault("clips", [])
    if a.action == "list":
        for c in clips:
            print(f"{c['id']}: f{c['start']}-f{c['until']} ({(c['until'] - c['start']) / p['fps']:.3f}s)  "
                  f"{os.path.basename(c['src'])} in={c['in']:.3f}s speed={c.get('speed', 1.0)}"
                  + (f"  ramp {c['ramp']['curve']} x{c['ramp']['avg']}" if c.get("ramp") else "")
                  + (f"  snapped to {c['snap']}" if c.get("snap") else ""))
        if not clips:
            print("No clips. Add one: python va.py clip add VIDEO --in 12.3 --until 3.74 --snap drop")
        return
    if a.action == "add":
        if p.get("base"):
            sys.exit("This project edits a finished video (--base); clips are for building a cut.")
        start = clips[-1]["until"] if clips else 0
        until = parse_frame(p, a.until)
        until, e = snap(p, until, a.snap, a.window, a.min)
        until += a.shift
        if until <= start:
            sys.exit(f"Clip would end at f{until}, not after its start f{start}.")
        c = {"id": next_id(p, "c", "clips"), "src": os.path.abspath(a.src), "in": a.inp, "until": until}
        if a.speed != 1.0:
            c["speed"] = a.speed
        if a.ramp:
            c["ramp"] = {"curve": a.ramp, "avg": a.ramp_avg}
        if e:
            c["snap"] = f"{e['kind']} {e['t']:.3f}s"
        if a.note:
            c["note"] = a.note
        clips.append(c)
        save(p, f"clip add {c}")
        c["start"] = start
        _warn_source_cuts(p, c)
        print(f"{c['id']}: f{start}-f{until} ({(until - start) / p['fps']:.3f}s), next cut at f{until} = {until / p['fps']:.3f}s"
              + (f", on {e['kind']} at {e['t']:.3f}s" if e else ""))
        print(f"Check it: python va.py look {c['id']}" if len(clips) > 1 else f"Check the cut: python va.py look f{until}")
        return
    c = next((x for x in clips if x["id"] == a.id), None)
    if not c:
        sys.exit(f"No clip {a.id}")
    if a.action == "rm":
        clips.remove(c)
        save(p, f"clip rm {a.id}")
        print(f"Removed {a.id}. Later clips moved earlier; check with: python va.py clip list")
    elif a.action == "set":
        if a.until is not None:
            u = parse_frame(p, a.until)
            u, e = snap(p, u, a.snap, a.window, a.min)
            c["until"] = u + a.shift
            if e:
                c["snap"] = f"{e['kind']} {e['t']:.3f}s"
        elif a.shift:
            c["until"] += a.shift
        if a.inp is not None:
            c["in"] = a.inp
        if a.speed is not None:
            c["speed"] = a.speed
        if a.ramp:
            c["ramp"] = {"curve": a.ramp, "avg": a.ramp_avg}
        elif a.ramp == "":
            c.pop("ramp", None)
        save(p, f"clip set {c}")
        _warn_source_cuts(p, c)
        print(f"{c['id']}: ends at f{c['until']} = {c['until'] / p['fps']:.3f}s, in={c['in']}")


def cmd_fx(a):
    if a.action == "types":
        import va_fx2
        for k, (L, h) in va_video.EFFECTS.items():
            print(f"{k:<11} {L:>2} frames  {h}")
        for k, (L, h) in va_fx2.HEAVY.items():
            print(f"{k:<11} {L:>2} frames  {h}  [needs --pulse kick|accent|strong to throb on hits]")
        for k, v in va_video.PRESETS.items():
            print(f"{k:<11} preset = {' + '.join(v)}")
        return
    p = load(proj_dir(a))
    fx = p.setdefault("effects", [])
    if a.action == "list":
        for e in sorted(fx, key=lambda x: x["frame"]):
            print(f"{e['id']}: {e['type']:<10} f{e['frame']} ({e['frame'] / p['fps']:.3f}s) len {e['len']}f  s={e.get('s', 1.0)}"
                  + (f"  snapped to {e['snap']}" if e.get("snap") else "") + (f"  [{e['note']}]" if e.get("note") else ""))
        if not fx:
            print("No effects. Add one: python va.py fx add drop --at 3.74 --snap drop")
        return
    if a.action == "add":
        import va_fx2
        types = va_video.PRESETS.get(a.type, [a.type])
        for t in types:
            if t not in va_video.EFFECTS and t not in va_fx2.HEAVY:
                sys.exit(f"Unknown effect {t}. See: python va.py fx types")
        f = parse_frame(p, a.at)
        f, e = snap(p, f, a.snap, a.window, a.min)
        f += a.shift
        ids = []
        for t in types:
            dflt = (va_video.EFFECTS.get(t) or va_fx2.HEAVY[t])[0]
            ln = a.len or dflt
            if a.to:
                ln = parse_frame(p, a.to) - f
                if ln <= 0:
                    sys.exit("--to must be after --at")
            x = {"id": next_id(p, "e", "effects"), "type": t, "frame": f, "len": ln, "s": a.s}
            if a.pulse:
                x["pulse"] = a.pulse
            if t == "velocity":
                x["curve"] = a.curve or "outin"
            elif a.ease:
                x["ease"] = a.ease
            for k_ in ("height", "length"):
                if getattr(a, k_, None):
                    x[k_] = getattr(a, k_)
            if a.color:
                x["color"] = [int(c) for c in a.color.split(",")]
            if a.mode:
                x["mode"] = a.mode
            _fx_extra(p, x, a)
            if e:
                x["snap"] = f"{e['kind']} {e['t']:.3f}s"
            if a.note:
                x["note"] = a.note
            if len(types) > 1:
                x["group"] = a.type
            fx.append(x)
            ids.append(x["id"])
        if a.type == "snapshot" and not a.len and not a.to:      # freeze lasts as long as the photo card
            ph = next(x for x in fx if x["id"] in ids and x["type"] == "photo")
            for x in fx:
                if x["id"] in ids and x["type"] == "freeze":
                    x["len"] = ph["len"]
        save(p, f"fx add {a.type} at f{f} -> {ids}")
        print(f"{', '.join(ids)}: {a.type} at f{f} = {f / p['fps']:.3f}s"
              + (f" (on {e['kind']} at {e['t']:.3f}s, sound lands {e['sub']:+.2f} of a frame from frame start)" if e else ""))
        print(f"Check it: python va.py look {ids[0]}")
        return
    sel = [e for e in fx if e["id"] in a.id.split(",") or e.get("group_id") == a.id]
    if not sel:
        sys.exit(f"No effect {a.id}")
    if a.action == "rm":
        for e in sel:
            fx.remove(e)
        save(p, f"fx rm {a.id}")
        print(f"Removed {a.id}")
    elif a.action == "set":
        for e in sel:
            if a.at is not None:
                f = parse_frame(p, a.at)
                f, ev = snap(p, f, a.snap, a.window, a.min)
                e["frame"] = f + a.shift
                if ev:
                    e["snap"] = f"{ev['kind']} {ev['t']:.3f}s"
            elif a.shift:
                e["frame"] += a.shift
            if a.len:
                e["len"] = a.len
            if a.s is not None:
                e["s"] = a.s
            if a.mode:
                e["mode"] = a.mode
            if a.pulse:
                e["pulse"] = a.pulse
            if a.curve:
                e["curve"] = a.curve
            if a.ease:
                e["ease"] = a.ease
            if a.to:
                e["len"] = parse_frame(p, a.to) - e["frame"]
            _fx_extra(p, e, a)
        save(p, f"fx set {a.id}")
        for e in sel:
            print(f"{e['id']}: {e['type']} f{e['frame']} len {e['len']} s={e.get('s')}")

TEXT_KEYS = ("text", "font", "size", "pos", "reveal", "stagger", "glow", "stroke", "style", "track",
             "texture", "edge", "file", "blend")


def _fx_extra(p, x, a):
    """The new effect options (text, matte, overlay) from the command line into effect x."""
    for k_ in TEXT_KEYS:
        v_ = getattr(a, k_, None)
        if v_ is not None:
            x[k_] = v_
    for k_ in ("file", "texture"):
        if x.get(k_) and (os.path.sep in str(x[k_]) or "/" in str(x[k_]) or os.path.isfile(str(x[k_]))):
            x[k_] = os.path.abspath(x[k_]) if os.path.exists(x[k_]) else x[k_]
            if not os.path.exists(x[k_]):
                sys.exit(f"No file {x[k_]}")
    if x["type"] == "text":
        import va_text
        if not x.get("text"):
            sys.exit('text needs --text "WORDS"')
        fpath, note = va_text.find_font(x.get("font"), p, x["text"])
        if note:
            print(f"Font: {note}")
        if getattr(a, "on_beats", None):
            n = sum(1 for ch in x["text"] if ch.strip() and ch != "|")
            units = {"letters": n, "flicker": n, "words": len(x["text"].replace("|", " ").split())}.get(
                x.get("reveal", "letters"), 1)
            b = va_text.beat_offsets(hits(p)["events"], x["frame"], x["len"], a.on_beats, units)
            if b:
                x["beats"] = b
                x["on_beats"] = a.on_beats
            else:
                print(f"No {a.on_beats} hits inside the effect; letters appear evenly instead.")


def _plan_items(p):
    items = [("cut " + c["id"], c["start"]) for c in p.get("clips", []) if c["start"] > 0]
    seen = set()
    for e in p.get("effects", []):
        if (e["frame"], e.get("group")) in seen and e.get("group"):
            continue
        seen.add((e["frame"], e.get("group")))
        items.append((f"fx {e['id']} {e.get('group') or e['type']}", e["frame"]))
    return sorted(items, key=lambda x: x[1])


def _offset_report(events, items, fps, kinds, window_f=8, min_s=0.0):
    ev = [e for e in events if e["kind"] in kinds and e["s"] >= min_s]
    out = []
    for name, f in items:
        best = min(ev, key=lambda e: abs(e["t"] * fps - f), default=None)
        if best is None:
            continue
        off = f - best["t"] * fps   # in frames, + = picture late
        fr_off = f - best["frame"]
        if abs(off) > window_f:
            verdict = "no hit near"
        elif fr_off == 0:
            verdict = "ON the hit"
        elif abs(fr_off) == 1:
            verdict = "1 frame " + ("late" if fr_off > 0 else "early")
        else:
            verdict = f"{abs(fr_off)} frames " + ("late" if fr_off > 0 else "early")
        out.append({"item": name, "frame": f, "t": round(f / fps, 3), "hit": best["kind"], "hit_t": best["t"],
                    "hit_frame": best["frame"], "off_frames": fr_off, "verdict": verdict})
    return out


def _chance(events, fps, kinds, n_frames, min_s=0.0):
    """Average frames off if cuts were put on random frames: tells if a score is luck."""
    import numpy as np
    hf = np.array(sorted({e["frame"] for e in events if e["kind"] in kinds and e["s"] >= min_s}))
    if not len(hf) or n_frames < 2:
        return None
    f = np.arange(n_frames)
    i = np.clip(np.searchsorted(hf, f), 1, len(hf) - 1)
    d = np.minimum(np.abs(f - hf[i - 1]), np.abs(f - hf[i]))
    d = d[d <= 8]
    return float(d.mean()), float((d == 0).mean())


def _print_report(rows, title, chance=None):
    print(title)
    print("item                      frame   time     nearest hit          offset  verdict")
    for r in rows:
        print(f"{r['item']:<25} f{r['frame']:<6} {r['t']:7.3f}  {r['hit']:<7}{r['hit_t']:7.3f} f{r['hit_frame']:<5} "
              f"{r['off_frames']:+4d}f   {r['verdict']}")
    near = [r for r in rows if r["verdict"] != "no hit near"]
    if near:
        on = sum(1 for r in near if r["off_frames"] == 0)
        one = sum(1 for r in near if abs(r["off_frames"]) <= 1)
        mean = sum(abs(r["off_frames"]) for r in near) / len(near)
        print(f"\n{len(near)} items near a hit: {on} exactly on it, {one} within 1 frame, "
              f"average {mean:.2f} frames off ({mean * 1000 / 30:.0f} ms at 30 fps).")
    if chance:
        print(f"For comparison, cuts on random frames would be {chance[0]:.2f} frames off on average "
              f"and exactly on a hit {chance[1] * 100:.0f}% of the time (these hits are that dense). "
              f"Use --kinds accent,drop or --min 0.5 to judge only the big moments.")


def cmd_check(a):
    kinds = a.kinds.split(",") if a.kinds else ["kick", "snare", "accent", "drop"]
    if a.video:
        info = va_video.probe(a.video)
        fps = a.fps or info["fps"]
        print(f"Reading {os.path.basename(a.video)}: {info.get('width')}x{info.get('height')} {fps:g} fps ...")
        import re
        pdir = proj_dir(a)
        m = re.search(r"render_f(\d+)-f\d+", os.path.basename(a.video))
        f_off = a.start_frame if a.start_frame is not None else (int(m.group(1)) if m else 0)
        if os.path.exists(os.path.join(pdir, PROJ)) and not a.music and not a.own_sound:
            # same hit list the edit was planned with (strengths are comparable)
            res = json.loads(json.dumps(hits(load(pdir))))
            for e in res["events"]:
                e["t"] = round(e["t"] - f_off / fps, 4)
                e["frame"] -= f_off
            print(f"Using the project's hit list (video starts at edit frame f{f_off}). "
                  f"Add --own-sound to analyse the video's own sound instead.")
        else:
            res = va_audio.analyze(a.music or a.video, fps, a.music_start or 0.0, info["duration"])
        stats, _ = va_video.frame_stats(a.video, fps)
        cuts, flashes = va_video.detect_cuts(stats)
        items = [(f"cut", c["frame"]) for c in cuts] + [(f"flash {fl['luma_jump']:+.2f}", fl["frame"]) for fl in flashes
                                                          if fl["luma_jump"] > 0]
        items.sort(key=lambda x: x[1])
        rows = _offset_report(res["events"], items, fps, kinds, min_s=a.min)
        if f_off:
            for r in rows:   # show edit frames, not frames of this piece
                r["frame"] += f_off
                r["hit_frame"] += f_off
                r["t"] = round(r["t"] + f_off / fps, 3)
                r["hit_t"] = round(r["hit_t"] + f_off / fps, 4)
        if a.json:
            print(json.dumps(rows, ensure_ascii=False))
            return
        _print_report(rows, f"Cuts and flashes found in the picture vs hits in the sound ({len(cuts)} cuts, "
                            f"{sum(1 for f in flashes if f['luma_jump'] > 0)} flashes):",
                      _chance(res["events"], fps, kinds, len(stats), a.min))
        return
    p = load(proj_dir(a))
    h = hits(p)
    rows = _offset_report(h["events"], _plan_items(p), p["fps"], kinds, min_s=a.min)
    if a.json:
        print(json.dumps(rows, ensure_ascii=False))
        return
    _print_report(rows, "Planned cuts and effects vs hits (from project.json, no render needed):",
                  _chance(h["events"], p["fps"], kinds, int(h["duration"] * p["fps"]), a.min))
    print("To check what the render really shows, render and run: python va.py check RENDERED.mp4")


def cmd_look(a):
    import va_look
    d = proj_dir(a)
    p = load(d)
    target = a.at
    center = parse_frame(p, target)
    ev = hits(p)["events"]
    os.makedirs(os.path.join(d, "looks"), exist_ok=True)
    stem = os.path.join(d, "looks", f"look_f{center:05d}")
    rows = va_look.strip(p, ev, center, a.before, a.after, a.width, stem + ".png", stem + ".wav", ctx=make_ctx(p))
    fps = p["fps"]
    if not rows:
        sys.exit(f"No picture at f{center} yet: add a clip that covers it (clip add) or start from a base video.")
    print(f"Picture: {stem}.png   Sound of this span: {stem}.wav")
    print(f"Frames f{rows[0]['frame']}..f{rows[-1]['frame']} around f{center} ({center / fps:.3f}s), red box = f{center}")
    print("frame  time    luma  change  hits                 effects   cut")
    for r in rows:
        mark = "<" if r["frame"] == center else " "
        print(f"f{r['frame']:<5}{mark}{r['t']:6.3f}  {r['luma']:.2f}  {r['change']:6.1f}  {' '.join(r['hits']):<20} "
              f"{','.join(r['fx']):<9} {','.join(r['cut_in'])}")
    # automatic verdict for an effect or a cut at the centre
    big = [r for r in rows if r["hits"]]
    vis = max(rows[1:], key=lambda r: r["change"], default=None) if len(rows) > 1 else None
    if vis:
        strong = [r for r in rows if any(h.split("(")[0] in ("drop", "accent", "kick") for h in r["hits"])]
        if strong:
            near = min(strong, key=lambda r: abs(r["frame"] - vis["frame"]))
            dfr = vis["frame"] - near["frame"]
            v = "ON the hit" if dfr == 0 else f"{abs(dfr)} frame(s) {'late' if dfr > 0 else 'early'}"
            print(f"\nBiggest picture change: f{vis['frame']} (change {vis['change']}). "
                  f"Nearest strong hit: f{near['frame']} {', '.join(near['hits'])}. Picture is {v}.")
        fr = {r["frame"] for r in rows}
        for m in p.get("marks", []):
            if m["frame"] in fr:
                dfr = vis["frame"] - m["frame"]
                v = "ON the mark" if dfr == 0 else f"{abs(dfr)} frame(s) {'late' if dfr > 0 else 'early'}"
                print(f"User mark {m['id']} '{m.get('label', '')}' at f{m['frame']}: picture change is {v}. "
                      f"The user's mark wins over the hit.")
    print("Open the picture to see it. In the lane under each frame: red=kick yellow=snare blue=hats; "
          "a vertical line marks where inside the frame a hit falls.")


def cmd_overview(a):
    import va_look
    d = proj_dir(a)
    p = load(d)
    ev = hits(p)["events"]
    fps = p["fps"]
    total = va_video.total_frames(p) or int(hits(p)["duration"] * fps)
    f0 = parse_frame(p, a.frm) if a.frm else 0
    f1 = parse_frame(p, a.to) if a.to else total
    os.makedirs(os.path.join(d, "looks"), exist_ok=True)
    out = os.path.join(d, "looks", f"overview_f{f0}-f{f1}.png")
    cuts = [c["start"] for c in p.get("clips", []) if c["start"] > 0] + sorted(p.get("_base_cuts", ()))
    inten = None
    if a.render:
        import va_qc
        inten = va_qc.intensity(p, a.render, f0)
    va_look.overview(p, ev, out, f0, f1, cuts, p.get("effects", []), intensity=inten)
    print(f"Picture: {out}")


CHUNK = 60


def _chunk_key(p, f0, f1, w, h):
    import va_track
    rel = {"size": [w, h], "fps": p["fps"], "f": [f0, f1], "masks": p.get("masks", "track"), "mv": va_track.VERSION,
           "mb": p.get("motion_blur", True), "motion": 2}
    if p.get("base"):
        st = os.stat(p["base"])
        rel["base"] = [p["base"], st.st_size, int(st.st_mtime)]
    rel["clips"] = [c for c in p.get("clips", []) if c["until"] > f0 and c["start"] < f1]
    for c in rel["clips"]:
        st = os.stat(c["src"])
        c["_m"] = [st.st_size, int(st.st_mtime)]
    rel["fx"] = [e for e in p.get("effects", []) if e["frame"] < f1 and e["frame"] + e["len"] > f0]
    if p.get("sections") and p.get("section_levels", True):
        rel["sec"] = [s for s in p["sections"] if s["f1"] > f0 and s["f0"] < f1]
    if p.get("grade"):
        rel["grade"] = p["grade"]
    for e in rel["fx"]:
        for k_ in ("file", "texture"):
            if e.get(k_) and os.path.isfile(str(e[k_])):
                st = os.stat(e[k_])
                rel.setdefault("files", []).append([e[k_], st.st_size, int(st.st_mtime)])
    rel["fxv"] = 3
    return hashlib.sha1(json.dumps(rel, sort_keys=True, default=str).encode()).hexdigest()[:10]


def cmd_render(a):
    d = proj_dir(a)
    p = load(d)
    fps = p["fps"]
    W, H = p["size"]
    if a.preview:
        W, H = int(W * a.preview / max(W, H)) // 2 * 2, int(H * a.preview / max(W, H)) // 2 * 2
    total = va_video.total_frames(p)
    if not total:
        sys.exit("Nothing to render: no clips and no base video.")
    f0 = parse_frame(p, a.frm) if a.frm else 0
    f1 = min(total, parse_frame(p, a.to)) if a.to else total
    cdir = os.path.join(d, "cache", "chunks")
    os.makedirs(cdir, exist_ok=True)
    parts = []
    ctx = make_ctx(p)
    start = f0 - f0 % CHUNK
    made = reused = 0
    for c0 in range(start, f1, CHUNK):
        c1 = min(c0 + CHUNK, total)
        key = _chunk_key(p, c0, c1, W, H)
        path = os.path.join(cdir, f"{W}x{H}_{c0:06d}_{key}.mp4")
        if not os.path.exists(path):
            va_video.render_video_only(p, c0, c1, path, W, H, crf=a.crf, ctx=ctx)
            made += 1
            print(f"  rendered f{c0}-f{c1 - 1}", flush=True)
        else:
            reused += 1
        parts.append((c0, c1, path))
    lst = os.path.join(cdir, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for _, _, path in parts:
            f.write(f"file '{path.replace(os.sep, '/')}'\n")
    joined = os.path.join(cdir, "joined.mp4")
    trim = []
    if f0 != start or f1 != parts[-1][1]:
        trim = ["-vf", f"trim=start_frame={f0 - start}:end_frame={f1 - start},setpts=PTS-STARTPTS",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf), "-pix_fmt", "yuv420p"]
    else:
        trim = ["-c", "copy"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst] + trim + [joined], check=True)
    out = a.out or os.path.join(d, "renders", f"render_f{f0}-f{f1}{'_preview' if a.preview else ''}.mp4")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    va_video.mux(joined, p, f0, f1, out)
    save(p, f"render f{f0}-f{f1} -> {out}")
    print(f"Done: {out}  ({f1 - f0} frames, {(f1 - f0) / fps:.2f}s; {made} pieces rendered, {reused} reused)")
    print(f"Check timing of the result: python va.py check \"{out}\"")


def _latest_render(d):
    rs = sorted(glob.glob(os.path.join(d, "renders", "*.mp4")), key=os.path.getmtime)
    return rs[-1] if rs else None


def cmd_qc(a):
    import re
    import va_qc
    d = proj_dir(a)
    p = load(d)
    video = a.video or _latest_render(d)
    if not video:
        sys.exit("No render yet. Run: python va.py render --preview 480")
    m = re.search(r"render_f(\d+)-f\d+", os.path.basename(video))
    f_off = a.start_frame if a.start_frame is not None else (int(m.group(1)) if m else 0)
    ctx = make_ctx(p)
    print(f"Checking how the effects look in {os.path.basename(video)} (starts at f{f_off}) ...", flush=True,
          file=sys.stderr if a.json else sys.stdout)
    rows = va_qc.run(p, ctx, video, f_off, verbose=not a.json)
    mos = va_qc.moments(rows)
    fps = p["fps"]
    fire_frames = [r for r in rows if r["fire"] > 0.02]
    bad = [r for r in rows if r["flags"]]
    if a.json:
        print(json.dumps({"moments": [{k: v for k, v in mo.items() if k != "frames"} for mo in mos],
                          "frames": rows}, ensure_ascii=False))
        return
    print(f"\n{len(rows)} frames, fire/rim visible in {len(fire_frames)}, problems in {len(bad)} frames, "
          f"{len(mos)} moments:")
    if not mos:
        print("  none found. The effects sit on the person everywhere.")
    for mo in mos:
        why = ", ".join(f"{va_qc.WHY[k]} x{v}" for k, v in sorted(mo["why"].items(), key=lambda x: -x[1]))
        mm = int(mo["f0"] / fps // 60)
        ss = mo["f0"] / fps - 60 * mm
        print(f"  {mm}:{ss:05.2f}  f{mo['f0']}-f{mo['f1']} ({mo['f1'] - mo['f0'] + 1} fr)  {why}")
    os.makedirs(os.path.join(d, "looks"), exist_ok=True)
    out = os.path.join(d, "looks", f"qc_{os.path.splitext(os.path.basename(video))[0]}.png")
    if va_qc.sheet(p, ctx, video, f_off, mos, out):
        print(f"\nPicture of the worst frame of each moment: {out}")
    if mos and a.fix:
        fixed = []
        for mo in mos:
            f0, f1 = mo["f0"] - 2, mo["f1"] + 2
            for e in p.get("effects", []):
                if e["type"] in va_qc.DRAWN_FX | {"bgdark"} and e["frame"] <= f1 and e["frame"] + e["len"] > f0:
                    e.setdefault("dim", []).append([f0, f1, a.dim])
                    fixed.append(f"{e['id']} f{f0}-f{f1}")
        save(p, f"qc --fix: {', '.join(fixed)}")
        print(f"\nFixed: lowered to {int(a.dim * 100)}% only on those frames (eased in and out): {', '.join(fixed)}.")
        print("Re-render just those pieces, then run qc again:")
        for mo in mos:
            print(f"  python va.py render --from f{max(0, mo['f0'] - 5)} --to f{mo['f1'] + 6}")
    elif mos:
        print("\nThese frames are not to be left as they are. Fix them: python va.py qc --fix (lowers the effect only on "
              "these frames), or fx set eN --s 0.5 / split. If a fix would hurt the look, ask the person with the times.")


def cmd_sections(a):
    import va_sections
    d = proj_dir(a)
    p = load(d)
    fps = p["fps"]
    if a.action in ("detect", "show") and (a.action == "detect" or not p.get("sections")):
        src, start = audio_src(p)
        dur = p.get("music", {}).get("dur") if p.get("music") else None
        if p.get("base") and not p.get("music"):
            dur = None
        p["sections"] = va_sections.detect(src, start, dur, fps, hits(p)["events"])
        save(p, "sections detect")
    elif a.action == "set":
        secs = p.get("sections") or sys.exit("No sections yet: python va.py sections detect")
        i = a.index - 1
        if not (0 <= i < len(secs)):
            sys.exit(f"Section number 1..{len(secs)}")
        s = secs[i]
        if a.kind:
            s["kind"] = a.kind
            s["level"] = list(va_sections.LEVELS[a.kind])
        if a.level:
            s["level"] = [float(x) for x in a.level.split(",")] if "," in a.level else [float(a.level)] * 2
        if a.start:
            nf = parse_frame(p, a.start)
            s["f0"] = nf
            if i > 0:
                secs[i - 1]["f1"] = nf
        n = 0
        for x in secs:
            if x["kind"] == "drop":
                n += 1
            x["name"] = f"drop{n}" if x["kind"] == "drop" else x["kind"]
        save(p, f"sections set {a.index}")
    elif a.action in ("on", "off"):
        p["section_levels"] = a.action == "on"
        save(p, f"section levels {a.action}")
    secs = p.get("sections", [])
    print(f"Song parts (effects strength follows the level; levels {'ON' if p.get('section_levels', True) else 'OFF'}):")
    for i, s in enumerate(secs, 1):
        l0, l1 = s["level"]
        lv = f"{l0:.2f}" if l0 == l1 else f"{l0:.2f}->{l1:.2f}"
        print(f"  {i}. {s['name']:<7} f{s['f0']}-f{s['f1']}  {s['f0'] / fps:6.2f}-{s['f1'] / fps:6.2f}s  level {lv}  loud {s['loud_db']} dB")
    print("Change one: python va.py sections set 2 --kind build | --level 0.3,0.9 | --start 1.5 ; "
          "auto plan from them: python va.py arrange")


def cmd_arrange(a):
    """Starting plan from song parts and hits. The agent then looks at each edit and fixes it."""
    import va_sections
    d = proj_dir(a)
    p = load(d)
    fps = p["fps"]
    if not p.get("sections"):
        a2 = argparse.Namespace(**vars(a))
        a2.action = "detect"
        cmd_sections(a2)
        p = load(d)
    ev = hits(p)["events"]
    secs = p["sections"]
    total = va_video.total_frames(p) or secs[-1]["f1"]
    fx = [] if a.replace else p.get("effects", [])
    n0 = len(fx)

    def add(t, f, ln, s=1.0, **kw):
        x = {"id": f"e{len(fx) + 1}", "type": t, "frame": int(f), "len": int(max(1, ln)), "s": s, "auto": True}
        x.update(kw)
        fx.append(x)

    def hits_in(kind, f0, f1, min_s=0.0):
        return [e for e in ev if e["kind"] == kind and f0 <= e["frame"] < f1 and e["s"] >= min_s]

    heavy = not a.light
    prof = None
    if getattr(a, "style", None):
        import va_style
        prof = va_style.load_profile(STYLES, a.style)
        # punches per 10 s and flashes per 10 s from the editor's own edits
        zr = min(6.0, prof.get("zooms_per_10s", 3.0))
        a.kick_gap = max(6, int(round(10 * fps / max(0.5, zr))))
        a.kick_min = 0.5
    acc_cycle = ["flash", "zoom"]
    if prof:
        oa = prof.get("on_accent", {})
        acc_cycle = [k for k, v in sorted(oa.items(), key=lambda x: -(x[1] or 0)) if (v or 0) >= 0.15 and k != "cut"] or ["zoom"]
    acc_i = 0
    for s in secs:
        k, f0, f1 = s["kind"], s["f0"], min(s["f1"], total)
        if f1 <= f0:
            continue
        if k in ("intro", "verse", "break"):
            if heavy:
                add("glow", f0, f1 - f0, 0.8, pulse="kick", note=k)
            for e in hits_in("accent", f0, f1):
                add("zoom", e["frame"], 6, 0.6, snap=f"accent {e['t']:.3f}s", note=f"{k} accent")
                if heavy:
                    add("rim", e["frame"], 10, 1.0, color=[80, 220, 255], snap=f"accent {e['t']:.3f}s")
        elif k == "build":
            add("riser", f0, f1 - f0 - a.hush, 1.0, note="build-up")
            if heavy:
                add("glow", f0, f1 - f0 - a.hush, 0.8, pulse="kick")
                add("rays", f0, f1 - f0 - a.hush, 0.8, pulse="kick")
                add("rim", f0, f1 - f0 - a.hush, 0.8, pulse="kick", color=[255, 70, 40], note="red outline teases the drop")
            if a.hush:
                add("hush", f1 - a.hush, a.hush, 1.0, fixed=True, note="quiet before the drop")
        elif k == "drop":
            add("flash", f0, 5, 1.0, fixed=True, note=s["name"])
            add("zoom", f0, 6, 1.0, fixed=True)
            add("shake", f0, 8, 1.0, fixed=True)
            add("rgb", f0, 6, 1.0, fixed=True)
            if heavy:
                add("fire", f0, f1 - f0, 1.3, pulse="strong", height=1.4, note=f"{s['name']} fire")
                add("bgdark", f0, f1 - f0, 0.7)
                add("glow", f0, f1 - f0, 0.5, pulse="kick")
            last = -99
            for e in hits_in("accent", f0 + 6, f1):
                if prof is None:
                    add("flash", e["frame"], 5, 0.8, snap=f"accent {e['t']:.3f}s", note="accent")
                    add("zoom", e["frame"], 6, 0.8)
                else:
                    # the editor's own accent moves, rotated so the same move is not used every time
                    mv = acc_cycle[acc_i % len(acc_cycle)]
                    acc_i += 1
                    if mv == "shake":
                        add("shake", e["frame"], 8, 0.8, ease="bounce", snap=f"accent {e['t']:.3f}s", note="accent (style)")
                    elif mv == "zoom":
                        add("zoom", e["frame"], 6, 0.8, snap=f"accent {e['t']:.3f}s", note="accent (style)")
                    else:
                        add("flash", e["frame"], 5, 0.8, snap=f"accent {e['t']:.3f}s", note="accent (style)")
                if heavy:
                    add("rays", e["frame"], 12, 1.4, length=1.4)
                    add("rim", e["frame"], 10, 1.2, color=[80, 220, 255])
                last = e["frame"]
            # small punches on the strongest kicks, not too dense, away from accents
            prev = f0 + 6
            for e in hits_in("kick", f0 + 8, f1, a.kick_min):
                if e["frame"] - prev >= a.kick_gap and abs(e["frame"] - last) > 4 and \
                        all(abs(e["frame"] - x["frame"]) > 4 for x in fx if x.get("note") == "accent"):
                    add("zoom", e["frame"], 4, 0.35, snap=f"kick {e['t']:.3f}s", note="kick punch")
                    prev = e["frame"]
        elif k == "outro":
            if heavy:
                add("glow", f0, f1 - f0, 0.7)
            add("bw", max(f0, f1 - 20), min(20, f1 - f0), 1.0, note="fade to b/w at the end")
    for i, x in enumerate(fx, 1):
        x["id"] = f"e{i}"
    p["effects"] = fx
    save(p, f"arrange ({len(fx) - n0} effects added)")
    print(f"Added {len(fx) - n0} effects from {len(secs)} song parts. Look at each drop and build:")
    for s in secs:
        if s["kind"] in ("drop", "build"):
            print(f"  python va.py look f{s['f0']}")
    print("Then: python va.py check --kinds accent,drop ; render --preview 480 ; qc")


def cmd_shots(a):
    """Shots of a source video: where each starts and ends, how long, how much it moves."""
    import numpy as np
    info = va_video.probe(a.src)
    fps = 15.0
    prev = None
    starts = [0.0]
    motion = []
    for i, fr in enumerate(va_video.decode(a.src, fps, 96, 54, fit="pad")):
        g = va_video.thumb_gray(fr)
        if prev is not None:
            d = float(np.abs(g - prev).mean())
            if d > 28:
                starts.append(round(i / fps, 2))
            motion.append(d)
        prev = g
    dur = info.get("video_duration", info["duration"])
    ends = starts[1:] + [dur]
    print(f"{os.path.basename(a.src)}: {len(starts)} shots")
    print("  #   start    end   length  motion")
    for k, (s0, s1) in enumerate(zip(starts, ends), 1):
        seg = motion[int(s0 * fps):max(int(s0 * fps) + 1, int(s1 * fps) - 1)]
        mv = float(np.median(seg)) if seg else 0.0
        if s1 - s0 >= a.min:
            print(f"  {k:<3} {s0:6.2f} {s1:6.2f}  {s1 - s0:5.2f}s  {mv:5.1f}")
    print("A clip of N frames with --ramp-avg R needs a shot at least N/30*R seconds long.")


STYLES = os.path.join(HERE, "styles")


def cmd_style(a):
    import va_style
    lib = va_style.style_dirs(STYLES)[0]
    if a.action == "learn":
        if not a.videos:
            sys.exit("style learn EDIT.mp4 [EDIT2.mp4 ...] --name NAME")
        os.makedirs(lib, exist_ok=True)
        an = []
        for v in a.videos:
            print(f"Reading {os.path.basename(v)} ...", flush=True)
            an.append(va_style.analyze_edit(v))
        path = os.path.join(lib, f"{a.name}.json")
        old = []
        if os.path.exists(path) and a.add:
            with open(path, encoding="utf-8") as f:
                old = json.load(f).get("_analyses", [])
        prof = va_style.build_profile(old + an, a.name)
        prof["_analyses"] = old + an
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(prof, f, ensure_ascii=False, indent=1)
        os.replace(path + ".tmp", path)
        print(f"Style '{a.name}' saved in the sample library: {path} ({len(prof['edits'])} edits, {prof['seconds']} s)")
        print("\n".join("  " + x for x in prof["summary"]))
        return
    if a.action == "list":
        profs = va_style.list_profiles(STYLES)
        if not profs:
            print("The library is empty. Learn from a sample: python va.py style learn SAMPLE.mp4 --name NAME")
        for name, path in profs:
            print(f"  {name}   ({path})")
        print(f"Library folder: {lib}. Use --style all to take ideas from every sample.")
        return
    prof = va_style.load_profile(STYLES, a.name)
    if prof is None:
        sys.exit("The library is empty. Learn from a sample: python va.py style learn SAMPLE.mp4 --name NAME")
    print(f"Style '{a.name}' from {', '.join(prof['edits'][:8])} ({prof['seconds']} s):")
    print("\n".join("  " + x for x in prof["summary"]))


def _content(p, step=3):
    """Per song part: share of frames with a person, bright areas, how much the picture moves."""
    import numpy as np
    total = va_video.total_frames(p)
    secs = p.get("sections") or []
    if not total or not secs:
        return {}
    W, H = p["size"]
    w = 128
    h = max(2, int(round(w * H / W)) // 2 * 2)
    frames = list(va_video.FrameSource(p, w, h).frames(0, total))
    gate = None
    try:
        ctx = make_ctx(p)
        if ctx.track is not None:
            ctx.track.build(verbose=False)
            gate = ctx.track.gate_arr
    except Exception:
        gate = None
    out = {}
    for s in secs:
        idx = list(range(s["f0"], min(s["f1"], total), step))
        if not idx:
            continue
        br = float(np.mean([(frames[i].mean(2) > 215).mean() for i in idx]))
        mv = float(np.median([np.abs(frames[i].astype(int) - frames[i - 1].astype(int)).mean() for i in idx if i > 0] or [0]))
        per = float(np.mean([gate[i] > 0.5 for i in idx])) if gate is not None else 0.5
        out[s["kind"]] = {"person": round(per, 2), "bright": round(br, 3), "motion": round(mv, 2)}
    return out


def cmd_ideas(a):
    import va_style
    d = proj_dir(a)
    p = load(d)
    if not p.get("sections"):
        sys.exit("First: python va.py sections detect")
    prof = va_style.load_profile(STYLES, a.style or "all")
    if prof and not a.style:
        print(f"No --style given: ideas use the whole sample library ({len(prof['edits'])} edits).")
    content = _content(p)
    ids = va_style.ideas(p["sections"], hits(p)["events"], content, prof, a.n)
    print("Ideas per part (pick, then look at each one; [новое] = the editor rarely does this):")
    cur = None
    for i, x in enumerate(ids, 1):
        if x["part"] != cur:
            cur = x["part"]
            c = content.get(next((s["kind"] for s in p["sections"] if s["name"] == cur), ""), {})
            print(f"\n  {cur}" + (f"  (person {int(c.get('person', 0) * 100)}%, bright {c.get('bright', 0)}, motion {c.get('motion', 0)})" if c else ""))
        print(f"   {i}. {x['idea']}" + ("  [новое]" if x["new"] else ""))
        for cmd in x["commands"]:
            print(f"        python va.py {cmd}")
        if x["repeat_on_accents"]:
            print("        (same on the other accents of this part: python va.py hits --kinds accent)")
    print("\nRule: no more than two parts in a row with the same move; the second drop must be bigger than the first.")


def cmd_cutplan(a):
    import va_style
    d = proj_dir(a)
    p = load(d)
    if getattr(a, "marks", False):
        ms = [m for m in p.get("marks", []) if m["frame"] > 0]
        if not ms:
            sys.exit("No timing marks: python va.py marks import timings.txt")
        fps = p["fps"]
        total = int(round(hits(p)["duration"] * fps))
        print(f"Cut plan on the user's marks ({len(ms)}). Not every mark has to be a cut: a mark can be an effect "
              f"inside a shot (read its label). Fill each shot with a clip:")
        prev = 0
        for i, m in enumerate(ms, 1):
            print(f"  shot {i}: f{prev}-f{m['frame']} ({(m['frame'] - prev) / fps:.2f}s)  ends at {m['id']} "
                  f"'{m.get('label', '')}'   -> python va.py clip add SRC --in X --until {m['id']}")
            prev = m["frame"]
        print(f"  last: f{prev}-f{total}")
        return
    if not p.get("sections"):
        sys.exit("First: python va.py sections detect")
    prof = va_style.load_profile(STYLES, a.style)
    ev = hits(p)["events"]
    src, start = audio_src(p)
    total = int(round(hits(p)["duration"] * p["fps"]))
    cuts = va_style.plan_cuts(ev, p["sections"], p["fps"], prof, total)
    fps = p["fps"]
    print(f"Cut plan in the style '{a.style}' ({len(cuts)} cuts). Fill each shot with a clip:")
    prev = 0
    for i, c in enumerate(cuts, 1):
        print(f"  c{i}: f{prev}-f{c['frame']} ({(c['frame'] - prev) / fps:.2f}s)  cut on {c['on']} at {c['frame'] / fps:.3f}s [{c['part']}]"
              f"   -> python va.py clip add SRC --in X --until f{c['frame']}")
        prev = c["frame"]
    print(f"  last: f{prev}-f{total}")


def cmd_at(a):
    """Everything at one moment, so a note like "at 0:12 the flash is too much" can be found and fixed."""
    import va_look
    d = proj_dir(a)
    p = load(d)
    fps = p["fps"]
    c = parse_frame(p, a.at)
    span = int(round(a.span * fps))
    f0, f1 = max(0, c - span), c + span
    ev = hits(p)["events"]
    part = next((s for s in p.get("sections", []) if s["f0"] <= c < s["f1"]), None)
    mm = int(c / fps // 60)
    print(f"{mm}:{c / fps - 60 * mm:05.2f} = f{c}. Window f{f0}-f{f1} (+-{a.span}s)" + (f", part {part['name']}" if part else ""))
    big = [e for e in ev if f0 <= e["frame"] <= f1 and (e["kind"] in ("drop", "accent") or (e["kind"] == "kick" and e["s"] >= 0.6))]
    print("  hits:  " + (", ".join(f"{e['kind']} f{e['frame']}" for e in big) or "none strong"))
    cuts = sorted(set([x["start"] for x in p.get("clips", []) if f0 <= x.get("start", -1) <= f1] +
                      [x for x in p.get("_base_cuts", ()) if f0 <= x <= f1]))
    print("  cuts:  " + (", ".join(f"f{x}" for x in cuts) or "none"))
    print("  effects touching this window (id, type, frames, strength, note):")
    rows = [e for e in p.get("effects", []) if e["frame"] <= f1 and e["frame"] + e["len"] > f0]
    for e in sorted(rows, key=lambda e: (e["len"] > 3 * span, e["frame"])):
        long_ = e["len"] > 3 * span
        print(f"    {e['id']:<5} {e['type']:<10} f{e['frame']}-f{e['frame'] + e['len'] - 1}  s={e.get('s', 1.0)}"
              + ("  (long, covers the whole window)" if long_ else "") + (f"  [{e['note']}]" if e.get("note") else ""))
    os.makedirs(os.path.join(d, "looks"), exist_ok=True)
    stem = os.path.join(d, "looks", f"at_f{c:05d}")
    va_look.strip(p, ev, c, min(span, 12), min(span, 12), 160, stem + ".png", None, ctx=make_ctx(p))
    print(f"  picture: {stem}.png")
    print("Fix only here: fx rm eN | fx set eN --s 0.5 | fx set eN --shift -1 | fx add ... --at f{c};"
          " a long effect: fx split eN --at fX (then change one piece). Then: render (only changed pieces redo),"
          " then: diff OLD.mp4 NEW.mp4 to prove nothing else changed.")


def cmd_split(a):
    d = proj_dir(a)
    p = load(d)
    e = next((x for x in p.get("effects", []) if x["id"] == a.id), None)
    if not e:
        sys.exit(f"No effect {a.id}")
    cut = parse_frame(p, a.at)
    if not (e["frame"] < cut < e["frame"] + e["len"]):
        sys.exit(f"f{cut} is not inside {a.id} (f{e['frame']}-f{e['frame'] + e['len'] - 1})")
    e2 = dict(e)
    e2["id"] = next_id(p, "e", "effects")
    e2["frame"] = cut
    e2["len"] = e["frame"] + e["len"] - cut
    e["len"] = cut - e["frame"]
    e2["split_from"] = e["id"]
    p["effects"].append(e2)
    save(p, f"split {a.id} at f{cut} -> {e2['id']}")
    print(f"{e['id']}: f{e['frame']}-f{cut - 1}, {e2['id']}: f{cut}-f{cut + e2['len'] - 1}")


def cmd_diff(a):
    """Which frames differ between two renders: proof that a fix stayed in its place."""
    import numpy as np
    pa, pb = va_video.probe(a.old), va_video.probe(a.new)
    fps = a.fps or pa["fps"]
    w = 160
    h = max(2, int(round(w * pa["height"] / pa["width"])) // 2 * 2)
    changed = []
    for i, (x, y) in enumerate(zip(va_video.decode(a.old, fps, w, h), va_video.decode(a.new, fps, w, h))):
        d = np.abs(x.astype(np.int16) - y.astype(np.int16)).max(2)
        # re-encoding alone moves pixels by a few levels; a real change moves many pixels a lot
        if float((d > 25).mean()) > a.thresh / 100:
            changed.append(i)
    ranges = []
    for f in changed:
        if ranges and f - ranges[-1][1] <= 2:
            ranges[-1][1] = f
        else:
            ranges.append([f, f])
    if not ranges:
        print("No visible difference.")
        return
    print(f"{len(changed)} frames changed, in {len(ranges)} places:")
    for r0, r1 in ranges:
        mm = int(r0 / fps // 60)
        print(f"  f{r0}-f{r1}  ({mm}:{r0 / fps - 60 * mm:05.2f} - {r1 / fps:.2f}s)")


def _index_dir(d):
    return os.path.join(d, "cache", "index")


def asset_dirs(d):
    """The project's assets/ (stills, downloaded pictures, things the person put there) and the
    person's shared folder for all edits (VA_ASSETS, or video-agent-assets in their home folder)."""
    shared = os.environ.get("VA_ASSETS") or os.path.join(os.path.expanduser("~"), "video-agent-assets")
    return [x for x in (os.path.join(d, "assets"), shared) if os.path.isdir(x)]


def cmd_index(a):
    import va_find
    d = proj_dir(a)
    paths = list(a.paths or [])
    if not a.no_assets:
        paths += [x for x in asset_dirs(d) if x not in paths]
    files = va_find.list_videos(paths)
    if not files:
        sys.exit("No videos or pictures found in: " + ", ".join(paths or ["(nothing given)"]))
    use_clip = not a.no_clip
    clip = None
    if use_clip:
        why = va_find.clip_status()
        if why:
            print(f"Search by description is off: {why}. Indexing colour, motion, person only.")
            use_clip = False
        else:
            try:
                clip = va_find.Clip()
            except Exception as e:
                print(f"Search by description is off: {e}")
                use_clip = False
    import time
    t0 = time.time()
    for k, f in enumerate(files, 1):
        print(f"[{k}/{len(files)}] {f}", flush=True)
        va_find.index_video(f, _index_dir(d), a.fps, use_clip=use_clip, use_person=not a.no_person, clip=clip)
    idx = va_find.all_indexes(_index_dir(d))
    n = sum(len(m["rows"]) for m in idx)
    shots = sum(len(m["shots"]) for m in idx)
    print(f"Indexed {len(idx)} files: {shots} shots, {n} frames looked at, in {time.time() - t0:.0f}s."
          + (" Search by description: on." if any(m["clip"] is not None for m in idx) else ""))
    print('Next: python va.py find "what you need, in English"  (or find --person close --motion high)')


def cmd_find(a):
    import va_find
    d = proj_dir(a)
    idx = va_find.all_indexes(_index_dir(d))
    if a.inside:
        idx = [m for m in idx if a.inside.lower() in m["src"].lower()]
    if a.assets:
        roots = [os.path.abspath(x).lower() for x in asset_dirs(d)]
        idx = [m for m in idx if any(m["src"].lower().startswith(r) for r in roots)]
        if not idx:
            sys.exit("No indexed assets. Put pictures in assets/ (or the shared folder) and run index.")
    if not idx:
        sys.exit("Nothing indexed yet: python va.py index FOOTAGE_FOLDER")
    filters = {k: getattr(a, k) for k in ("person", "motion", "bright", "color") if getattr(a, k)}
    if a.person:
        bad = [m for m in idx if not m.get("person_ok", any("person" in r for r in m["rows"]))]
        if bad:
            print(f"WARNING: no person data for {len(bad)} of {len(idx)} videos "
                  f"({', '.join(os.path.basename(m['src']) for m in bad[:4])}), so --person can't filter them. "
                  + (f"Cause: {bad[0].get('person_error')}. " if bad[0].get('person_error') else "")
                  + "Run doctor, then index again.")
    query = " ".join(a.query).strip() if a.query else ""
    near = None
    if a.like:
        import cv2
        import numpy as np
        if a.like.lower().endswith(va_find.VIDEO_EXT):
            sys.exit("--like takes a picture (png/jpg). For a frame of a video: look first, then use looks/*.png")
        near = cv2.imdecode(np.fromfile(a.like, np.uint8), cv2.IMREAD_COLOR)
        if near is None:
            sys.exit(f"Can't read the picture {a.like}")
        near = cv2.cvtColor(near, cv2.COLOR_BGR2RGB)
    clip = None
    has_emb = any(m["clip"] is not None for m in idx)
    if (query or near is not None):
        why = va_find.clip_status()
        if why or not has_emb:
            print(f"Search by description is not available ({why or 'the index has no CLIP data; run doctor, then index again'}).")
            print("Showing the shots that pass the filters instead. Look at the sheet and pick by eye.")
            query, near = "", None
        else:
            clip = va_find.Clip()
    if query and any(ord(ch) > 127 for ch in query):
        print("NOTE: CLIP understands English best. Write the description in English.")
    res = va_find.search(idx, query or None, near, filters, a.top, a.min_len, clip)
    if not res:
        sys.exit("Nothing matches. Loosen the filters, or the footage may not have it: tell the person what is missing.")
    os.makedirs(os.path.join(d, "looks"), exist_ok=True)
    import re
    fl = "_".join(f"{k}-{v}" for k, v in filters.items())
    slug = re.sub(r"[^A-Za-z0-9-]+", "_", "_".join(x for x in (query, os.path.basename(a.like or ""), fl) if x)
                  or "all").strip("_")[:60] or "find"
    png = va_find.sheet(res, os.path.join(d, "looks", f"find_{slug}.png"))
    what = f'"{query}"' if query else (f"like {a.like}" if near is not None else "filters only")
    print(f"Best {len(res)} shots for {what}. Contact sheet: {png}")
    if query:
        print("score = how well the picture matches the words (CLIP). Compare the scores with each other: "
              "a top group clearly above the rest is a real match; all close together means nothing fits well.")
    elif near is not None:
        print("score = how alike the pictures are (CLIP): about 0.9+ is nearly the same shot.")
    for k, (m, i, r, score) in enumerate(res, 1):
        s0, s1 = m["shots"][r["shot"]]
        sc = f"{score:.2f}  " if score is not None else ""
        if m.get("image"):
            print(f"  #{k:<2} {sc}{os.path.basename(m['src'])}  picture {m['size'][0]}x{m['size'][1]}  "
                  f"{va_find.describe(r)}")
            print(f"       clip add \"{m['src']}\" --in 0 --until ...   (as a card: fx add photo --at ...)")
            continue
        print(f"  #{k:<2} {sc}{os.path.basename(m['src'])}  at {r['t']:.1f}s  (shot {s0:.2f}-{s1:.2f}s, {s1 - s0:.1f}s)  "
              f"{va_find.describe(r)}")
        print(f"       clip add \"{m['src']}\" --in {max(s0, r['t'] - 0.3):.2f} --until ...   "
              f"(still: python va.py still \"{m['src']}\" --at {r['t']:.1f})")
    print("Open the sheet and check the picture really is what you need before using it. "
          "Nothing fits? Say plainly what is missing and ask the person for a file.")


def cmd_still(a):
    """A frame of the person's own footage saved as a picture in assets/stills (for photo cards,
    collages, covers). Own footage: no licence question."""
    import va_assets
    d = proj_dir(a)
    sd = os.path.join(d, "assets", "stills")
    os.makedirs(sd, exist_ok=True)
    base = a.name or f"{os.path.splitext(os.path.basename(a.src))[0]}_{a.at:.2f}s"
    import re
    base = re.sub(r"[^\w\-.]+", "_", base, flags=re.UNICODE)
    out = os.path.join(sd, base + ".png")
    tmp = os.path.join(sd, "_still_tmp.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a.at:.3f}", "-i", a.src, "-frames:v", "1", tmp], check=True)
    os.replace(tmp, out)
    va_assets.record(os.path.join(d, "assets"), out, {"title": f"still of {os.path.basename(a.src)} at {a.at:.2f}s",
                                                      "source": a.src, "license": "own footage",
                                                      "author": "the person's footage"})
    print(f"Saved {out}")
    print(f"Use it: python va.py clip add \"{out}\" --in 0 --until mN   then e.g. fx add photo --at ... --mode left")


BACKGROUND_FX = {"velocity", "push", "riser", "bw", "hush", "bgdark"}
FILL_MOVES = [("zoom", 5, 0.6, None), ("shake", 6, 0.6, "bounce"), ("rgb", 4, 0.7, None),
              ("flash", 3, 0.45, None), ("zoom", 5, 0.8, "bounce"), ("blackflash", 3, 0.5, None),
              ("blur", 4, 0.6, None)]


def cmd_density(a):
    """Every beat needs a visual move, not only a cut. Lists the beats with nothing (or only a cut)."""
    import va_style
    d = proj_dir(a)
    p = load(d)
    fps = p["fps"]
    ev = hits(p)["events"]
    total = va_video.total_frames(p)
    if not total:
        sys.exit("No picture yet: add clips first.")
    secs = p.get("sections") or [{"name": "all", "kind": "drop", "f0": 0, "f1": total}]
    want_parts = set(a.parts.split(","))
    beats = []
    for e in sorted(ev, key=lambda e: e["frame"]):
        if not ((e["kind"] in ("kick", "snare") and e["s"] >= a.min) or e["kind"] in ("accent", "drop")):
            continue
        if e["frame"] >= total:
            continue
        if beats and e["frame"] - beats[-1]["frame"] <= 2:
            if e["kind"] in ("drop", "accent"):
                beats[-1] = e
            continue
        beats.append(e)
    cuts = set(p.get("_base_cuts", ())) | {c["start"] for c in p.get("clips", [])[1:]}
    fx = p.get("effects", [])
    prof = None
    try:
        prof = va_style.load_profile(STYLES, a.style or "all")
    except SystemExit:
        prof = None
    lib_d = (prof or {}).get("density")
    target = a.target if a.target is not None else max(0.6, lib_d or 0.0)

    def status(e):
        f = e["frame"]
        for x in fx:
            if x["type"] in BACKGROUND_FX:
                continue
            if abs(x["frame"] - f) <= 1:
                return "move", x["type"]
            pl = x.get("pulse")
            if pl and x["frame"] <= f < x["frame"] + x["len"]:
                hit = {"kick": ("kick",), "accent": ("accent", "drop"), "strong": ("accent", "drop"),
                       "snare": ("snare",)}.get(pl, ())
                if e["kind"] in hit:
                    return "pulse", f"{x['type']} pulse"
        if any(abs(c - f) <= 1 for c in cuts):
            return "cut", "cut"
        return "none", ""

    def part_of(f):
        for s in secs:
            if s["f0"] <= f < s["f1"]:
                return s
        return secs[-1]

    rows = [(e, part_of(e["frame"]), *status(e)) for e in beats]
    print(f"Visual moves on beats (kick/snare >= {a.min}, accents, drops). Target in {a.parts}: "
          f"{int(target * 100)}% of beats with a move besides a cut"
          + (f" (your sample library: {int(lib_d * 100)}%)" if lib_d else "") + ".")
    gaps = []
    for s in secs:
        rs = [r for r in rows if r[1] is s]
        if not rs:
            continue
        mv = sum(1 for r in rs if r[2] in ("move", "pulse"))
        co = sum(1 for r in rs if r[2] == "cut")
        no = sum(1 for r in rs if r[2] == "none")
        need = s["kind"] in want_parts
        share = mv / len(rs)
        flag = "" if not need else ("  OK" if share >= target else "  NEEDS MORE")
        print(f"  {s.get('name', s['kind']):<10} {s['kind']:<6} {len(rs):3d} beats: move {mv}, only a cut {co}, nothing {no} "
              f"({int(share * 100)}%){flag}")
        if need:
            gaps += [r for r in rs if r[2] in ("cut", "none")]
    if not gaps:
        print("Every beat in those parts has a move. Check they are not all the same move in a row (look, overview).")
        return
    print(f"\n{len(gaps)} beats with only a cut or nothing. Close them with your own ideas (ideas, the sample library);"
          f" suggestions rotate so the same move does not repeat:")
    added = []
    for k, (e, s, st, what) in enumerate(gaps):
        t, L, sv, ease = FILL_MOVES[k % len(FILL_MOVES)]
        if e["kind"] in ("accent", "drop"):
            t, L, sv, ease = ("flash", 4, 0.8, None) if k % 2 else ("zoom", 6, 1.0, "punch")
        cmd = f"fx add {t} --at f{e['frame']} --len {L} --s {sv}" + (f" --ease {ease}" if ease else "")
        if k < a.show:
            print(f"  f{e['frame']:<5} {e['frame'] / fps:6.2f}s {e['kind']:<6} [{s['kind']}] {st:<4} -> {cmd}")
        if a.fill:
            x = {"id": next_id(p, "e", "effects"), "type": t, "frame": e["frame"], "len": L, "s": sv,
                 "note": "density fill"}
            if ease:
                x["ease"] = ease
            fx.append(x)
            added.append(x["id"])
    if len(gaps) > a.show:
        print(f"  ... and {len(gaps) - a.show} more (--show N)")
    if a.fill:
        save(p, f"density --fill: {len(added)} moves")
        print(f"Added {len(added)} light moves ({added[0]}..{added[-1]}). Look at a few and swap the dull ones for "
              f"real ideas: photo cards, freeze, grid, viewfinder, neon, fire.")


def cmd_grade(a):
    import va_grade
    d = proj_dir(a)
    p = load(d)
    g = dict(p.get("grade") or {})
    if a.action == "off":
        p.pop("grade", None)
        save(p, "grade off")
        print("Grade off.")
        return
    if a.action == "match":
        if not a.ref:
            sys.exit("grade match REFERENCE.mp4")
        print(f"Reading the colours of {os.path.basename(a.ref)} ...", flush=True)
        g["match"] = va_grade.lab_stats(a.ref)
        g["match"]["from"] = os.path.basename(a.ref)
        g.setdefault("strength", 0.7)
    if a.action in ("set", "match"):
        for k_ in ("preset", "strength", "grain", "vignette", "bars"):
            v_ = getattr(a, k_, None)
            if v_ is not None:
                g[k_] = v_
        if g.get("preset") and g["preset"] not in va_grade.PRESETS:
            sys.exit(f"Presets: {', '.join(va_grade.PRESETS)}")
        p["grade"] = g
        save(p, f"grade {a.action} {g}")
    g = p.get("grade")
    if not g:
        print("No grade. Try: grade set --preset noir-red --grain 0.3 --vignette 0.4, or grade match REF.mp4")
        return
    print("Grade (applied to every frame in look and render): " + ", ".join(
        f"{k}={v}" for k, v in g.items() if k != "match") + (f", colours from {g['match'].get('from')}" if g.get("match") else ""))
    print("Check it: python va.py look f100 (and a few other places: dark, bright, skin)")


def cmd_ref(a):
    """Break a reference edit down for the agent: contact sheets, palette, grain, vignette, cuts vs soft
    transitions. The agent looks at the sheets and fills in the four categories."""
    import cv2
    import numpy as np
    import va_grade
    d = proj_dir(a)
    info = va_video.probe(a.video)
    fps = info.get("fps", 30.0)
    dur = info.get("video_duration", info["duration"])
    os.makedirs(os.path.join(d, "looks"), exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.video))[0]
    w = 320
    h = max(2, int(round(w * info["height"] / info["width"] / 2)) * 2)
    # sheet every N seconds
    tiles = []
    for k, fr in enumerate(va_video.decode(a.video, 1.0 / a.every, w, h, fit="pad")):
        t = k * a.every
        im = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR).copy()
        cv2.putText(im, f"{int(t // 60)}:{t % 60:04.1f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        tiles.append(im)
    cols = 5
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    pal = va_grade.palette(a.video)
    sw = np.zeros((40, sheet.shape[1], 3), np.uint8)
    x = 0
    for (r, g_, b), share in pal:
        x2 = x + int(share * sheet.shape[1])
        sw[:, x:x2] = (b, g_, r)
        x = x2
    out = os.path.join(d, "looks", f"ref_{stem}.png")
    va_video.imwrite(out, np.vstack([sw, sheet]))
    # cuts, soft transitions, grain, vignette, bars
    stats, _ = va_video.frame_stats(a.video, fps)
    cuts, flashes = va_video.detect_cuts(stats)
    cutset = {c["frame"] for c in cuts}
    dd = np.array([s_["diff"] for s_ in stats])
    soft = 0
    i = 1
    while i < len(dd) - 6:
        win = dd[i:i + 6]
        if all(x_ > 4 for x_ in win) and not any(j in cutset for j in range(i, i + 6)) and win.sum() > 60:
            soft += 1
            i += 8
        else:
            i += 1
    grain, vig, bars = [], [], []
    for fr in va_video.decode(a.video, 0.5, 480, max(2, int(round(480 * info["height"] / info["width"] / 2)) * 2), fit="pad"):
        g_ = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if g_.mean() < 10:
            continue
        hp = g_ - cv2.GaussianBlur(g_, (0, 0), 2)
        flat = cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.GaussianBlur(g_, (0, 0), 3), cv2.CV_32F)), (0, 0), 3) < 1.0
        if flat.mean() > 0.05:
            grain.append(float(hp[flat].std()))
        hh, ww = g_.shape
        c = g_[hh // 3:2 * hh // 3, ww // 3:2 * ww // 3].mean()
        corners = np.mean([g_[:hh // 6, :ww // 6].mean(), g_[:hh // 6, -ww // 6:].mean(),
                           g_[-hh // 6:, :ww // 6].mean(), g_[-hh // 6:, -ww // 6:].mean()])
        vig.append(float(1 - corners / max(1.0, c)))
        rows = g_.mean(1)
        top = int(np.argmax(rows > 12)) if (rows > 12).any() else 0
        bars.append(top / hh)
    print(f"Reference {os.path.basename(a.video)}: {info['width']}x{info['height']}, {fps:g} fps, {dur:.1f} s")
    print(f"  sheet (one frame every {a.every:g} s, palette on top): {out}")
    print(f"  hard cuts {len(cuts)} ({60 * len(cuts) / max(1, dur):.0f}/min), soft or textured transitions ~{soft}, "
          f"flashes {len(flashes)}")
    print("  palette: " + ", ".join(f"#{r:02x}{g_:02x}{b:02x} {int(s_ * 100)}%" for (r, g_, b), s_ in pal))
    if grain:
        gm = float(np.median(grain))
        print(f"  grain: {gm:.1f} ({'strong' if gm > 4 else 'some' if gm > 2 else 'little'}) -> grade set --grain "
              f"{min(0.6, round(gm / 10, 2))}")
    if vig:
        vm = float(np.median(vig))
        print(f"  vignette: {vm:.2f} -> grade set --vignette {max(0.0, min(0.5, round(vm, 2)))}")
    if bars and np.median(bars) > 0.03:
        ratio = info["width"] / (info["height"] * (1 - 2 * float(np.median(bars))))
        print(f"  black bars top and bottom: like {ratio:.2f}:1 -> grade set --bars {ratio:.2f}")
    print("  colours as a grade for your edit: python va.py grade match \"" + a.video + "\"")
    print("""
Now open the sheet and write the breakdown in NOTES.md, four categories, and for each: what the reference
does, what you can make with the tool and the materials you have, what you need from the person:
  1. Graphics and inserts not in the footage (art, symbols, clocks, logos, fan art): overlay --file,
     still + photo/grid; need PNGs from the person (assets/) when they are drawn art.
  2. Text: words, font, how they appear -> fx add text (--font, --reveal, --on-beats, --glow, --style chalk);
     a special font goes in assets/fonts.
  3. Transitions through textures (ink, smoke, paint, liquid) -> fx add matte --texture ..., fx add liquid;
     real ink/smoke videos in assets/ look better than the built-in ones.
  4. Colour: palette, grain, vignette, bars -> grade match / grade set.
Tell the person plainly which parts you can reproduce and which need their files.""")


def cmd_commons(a):
    import va_assets
    d = proj_dir(a)
    cache = os.path.join(d, "cache")
    last = os.path.join(cache, "commons_last.json")
    if a.what and a.what[0] == "get":
        if not os.path.exists(last):
            sys.exit('Search first: python va.py commons "what you need"')
        with open(last, encoding="utf-8") as f:
            items = json.load(f)
        nums = [int(x) for x in a.what[1:] if x.isdigit()]
        if not nums:
            sys.exit("commons get N  (N from the last search list)")
        for n in nums:
            if not 1 <= n <= len(items):
                sys.exit(f"No result {n} in the last search (1..{len(items)})")
            path, line = va_assets.download(items[n - 1], os.path.join(d, "assets"))
            with open(os.path.join(d, "edits.log"), "a", encoding="utf-8") as f:
                f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}  asset {line}\n")
            print(f"Saved {path}\n  {line}")
        print("Show the person the picture and who made it before it goes into the edit. "
              "Put it in like a clip: python va.py clip add assets/FILE.jpg --in 0 --until ...")
        return
    query = " ".join(a.what)
    if not query:
        sys.exit('commons "what you need"   then   commons get N')
    try:
        items, used = va_assets.commons_search(query, a.n, a.min_width)
    except Exception as e:
        sys.exit(f"Wikimedia Commons did not answer ({e}). Ask the person for the picture instead.")
    os.makedirs(cache, exist_ok=True)
    with open(last, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    if not items:
        print("Nothing with a free licence found. Try other words (English works best), or ask the person for a file.")
        return
    if used != query:
        print(f"Nothing for all the words; found with \"{used}\". Short queries of 1-3 English words work best.")
    print(f"{len(items)} pictures on Wikimedia Commons with a free licence:")
    for k, it in enumerate(items, 1):
        print(f"  {k:<2} {it['title'][:60]}  {it['width']}x{it['height']}  {it['license']}  by {it['author'][:40]}")
        if it.get("description"):
            print(f"     {it['description'][:110]}")
        print(f"     {it['page']}")
    print("Pick by the title and page, then: python va.py commons get N  (saves it with its licence)")


def cmd_asset(a):
    import va_assets
    d = proj_dir(a)
    if not os.path.exists(a.file):
        sys.exit(f"No file {a.file}")
    adir = os.path.join(d, "assets")
    os.makedirs(adir, exist_ok=True)
    dst = a.file
    if os.path.abspath(os.path.dirname(a.file)) != os.path.abspath(adir):
        dst = os.path.join(adir, os.path.basename(a.file))
        shutil.copy2(a.file, dst)
    line = va_assets.record(adir, dst, {"title": a.title or os.path.basename(a.file), "source": a.source,
                                        "license": a.license, "author": a.author or "unknown"})
    with open(os.path.join(d, "edits.log"), "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}  asset {line}\n")
    print(f"Recorded {dst}\n  {line}")


def cmd_undo(a):
    d = proj_dir(a)
    hist = sorted(glob.glob(os.path.join(d, ".history", "*.json")))
    if not hist:
        sys.exit("Nothing to undo.")
    last = hist[-1]
    os.replace(last, os.path.join(d, PROJ))
    with open(os.path.join(d, "edits.log"), "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')}  undo (restored {os.path.basename(last)})\n")
    print("Undone. Project is back to the step before.")


def cmd_status(a):
    d = proj_dir(a)
    p = load(d)
    fps = p["fps"]
    print(f"Project {d}")
    print(f"  {p['size'][0]}x{p['size'][1]} {fps:g} fps, {va_video.total_frames(p)} frames")
    if p.get("music"):
        print(f"  music: {p['music']['path']} from {p['music'].get('start', 0)}s")
    if p.get("base"):
        print(f"  base video: {p['base']}")
    print(f"  clips: {len(p.get('clips', []))}, effects: {len(p.get('effects', []))}, "
          f"timing marks: {len(p.get('marks', []))}")
    log = os.path.join(d, "edits.log")
    if os.path.exists(log):
        with open(log, encoding="utf-8") as f:
            lines = f.readlines()[-8:]
        print("  last steps:")
        for ln in lines:
            print("   ", ln.rstrip()[:160])
    notes = os.path.join(d, "NOTES.md")
    if os.path.exists(notes):
        print(f"  agent notes: {notes} (read it to pick up the plan)")


def cmd_listen(a):
    import va_gemini
    d = proj_dir(a)
    p = load(d)
    center = parse_frame(p, a.at)
    src, start = audio_src(p)
    fps = p["fps"]
    t0 = max(0.0, center / fps - a.span / 2)
    print(va_gemini.ask_audio(src, start + t0, a.span, a.ask or
                              "List every drum hit, drop and vocal accent in this clip with its time in seconds "
                              "from the clip start, to 0.01 s. Say which ones are the strongest."))


def main():
    ap = argparse.ArgumentParser(prog="va", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", "-p", help="project folder (default: current folder or VA_PROJECT)")
    sub = ap.add_subparsers(dest="cmd")

    s = sub.add_parser("new", help="start a project")
    s.add_argument("--music", help="song file (mp3/wav/m4a/mp4)")
    s.add_argument("--music-start", type=float, default=0.0, help="second of the song where the edit starts")
    s.add_argument("--music-dur", type=float, help="only analyse this many seconds of the song")
    s.add_argument("--base", help="finished video to add effects to (its own sound is used if no --music)")
    s.add_argument("--fps", type=float, default=30.0)
    s.add_argument("--size", default="1080x1920", help="WxH of the result")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_new)

    s = sub.add_parser("hits", help="list hits (kick, snare, accent, drop) with their frames")
    s.add_argument("file", nargs="?", help="any audio/video file instead of the project's music")
    s.add_argument("--fps", type=float)
    s.add_argument("--start", type=float)
    s.add_argument("--dur", type=float)
    s.add_argument("--from", dest="frm", type=float)
    s.add_argument("--to", type=float)
    s.add_argument("--kinds", help="comma list: kick,snare,hat,onset,beat,accent,drop")
    s.add_argument("--min", type=float, default=0.0, help="minimum strength 0..1")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_hits)

    for name, fn in (("clip", cmd_clip), ("fx", cmd_fx)):
        s = sub.add_parser(name, help="cut list" if name == "clip" else "effects")
        acts = ["add", "list", "set", "rm"] + (["types"] if name == "fx" else [])
        s.add_argument("action", choices=acts)
        if name == "clip":
            s.add_argument("src_or_id", nargs="?")
            s.add_argument("--in", dest="inp", type=float, help="second in the source where the clip starts")
            s.add_argument("--until", help="where the clip ends on the edit timeline: seconds, fN, or eN/cN")
            s.add_argument("--speed", type=float, default=None)
            s.add_argument("--ramp", help="speed curve inside the clip: outin (fast-slow-fast) | inout | in | out")
            s.add_argument("--ramp-avg", type=float, default=1.5,
                           help="how much source the ramped clip plays, x its length (1.5 = 50%% more)")
        else:
            s.add_argument("type_or_id", nargs="?")
            s.add_argument("--at", help="seconds, fN frame, or eN/cN")
            s.add_argument("--len", type=int, help="length in frames")
            s.add_argument("--s", type=float, default=None, help="strength 0..1.5")
            s.add_argument("--mode", help="strobe: white|black|invert; photo: left|right|straight; grid: 2|3")
            s.add_argument("--to", help="end of a long effect (seconds or fN), instead of --len")
            s.add_argument("--pulse", help="throb on hits: kick|accent|snare|strong (heavy effects)")
            s.add_argument("--height", type=float, help="fire: how high flames climb (1 = default)")
            s.add_argument("--length", type=float, help="rays: ray length (1 = default)")
            s.add_argument("--color", help="rim: R,G,B")
            s.add_argument("--curve", help="velocity: outin (fast-slow-fast) | inout | in | out | linear")
            s.add_argument("--ease", help="hits: punch | smooth | bounce ; push/riser: in | out | inout")
            s.add_argument("--text", help="text: the words; | starts a new line")
            s.add_argument("--font", help="text: font name (impact, arial, georgia...) or a .ttf/.otf file")
            s.add_argument("--size", type=float, help="text: letter height as a share of the frame height (0.12); "
                                                      "overlay: share of the frame (1 = fits)")
            s.add_argument("--pos", help="text/overlay: center | top | bottom | x,y (0..1)")
            s.add_argument("--reveal", help="text: letters | words | pop | flicker | fade")
            s.add_argument("--on-beats", help="text: each letter/word appears on the next kick|snare|any|strong")
            s.add_argument("--stagger", type=float, help="text: frames between letters when not on beats (2)")
            s.add_argument("--glow", help="text/overlay: glow colour R,G,B")
            s.add_argument("--stroke", help="text: outline colour R,G,B")
            s.add_argument("--style", help="text: chalk (rough hand-drawn look)")
            s.add_argument("--track", type=float, help="text: letter spacing (0.08)")
            s.add_argument("--texture", help="matte: ink|smoke|paint|burn|radial|wipe or a picture/video file")
            s.add_argument("--edge", help="matte: colour of the spreading edge R,G,B")
            s.add_argument("--file", help="overlay: picture or video file")
            s.add_argument("--blend", help="overlay: normal | screen | add | multiply")
        s.add_argument("--snap", default=None, help="kick|snare|accent|drop|beat|onset|any|strong|mark|none")
        s.add_argument("--window", type=float, default=0.25, help="snap search window in seconds")
        s.add_argument("--min", type=float, default=0.0, help="snap only to hits at least this strong")
        s.add_argument("--shift", type=int, default=0, help="move by N frames after snapping (-1 = one frame earlier)")
        s.add_argument("--note")
        s.set_defaults(fn=fn)

    s = sub.add_parser("look", help="frames around a moment + sound under each frame (PNG) + table")
    s.add_argument("at", help="seconds, fN, or an item id (e3, c2)")
    s.add_argument("--before", type=int, default=6)
    s.add_argument("--after", type=int, default=9)
    s.add_argument("--width", type=int, default=180, help="tile width in pixels")
    s.set_defaults(fn=cmd_look)

    s = sub.add_parser("check", help="how far cuts/effects are from the hits, in frames")
    s.add_argument("video", nargs="?", help="a finished video to measure (else: the project plan)")
    s.add_argument("--music", help="the song, if the video's own sound is not the music")
    s.add_argument("--music-start", type=float)
    s.add_argument("--fps", type=float)
    s.add_argument("--kinds", help="which hits count (default kick,snare,accent,drop)")
    s.add_argument("--min", type=float, default=0.0, help="only hits at least this strong")
    s.add_argument("--own-sound", action="store_true", help="analyse the video's own sound even inside a project")
    s.add_argument("--start-frame", type=int, help="edit frame where this video starts (read from render_fA-fB names)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("qc", help="how the effects LOOK in a render: fire off the person, jittery cutout, clipping")
    s.add_argument("video", nargs="?", help="a render of this project (default: the newest in renders/)")
    s.add_argument("--start-frame", type=int)
    s.add_argument("--json", action="store_true")
    s.add_argument("--fix", action="store_true", help="lower fire/rim/glow/rays/bgdark only on the bad frames")
    s.add_argument("--dim", type=float, default=0.35, help="strength left on bad frames with --fix (0.35)")
    s.set_defaults(fn=cmd_qc)

    s = sub.add_parser("sections", help="song parts: intro, verse, build, drop, break, outro, each with its effect level")
    s.add_argument("action", nargs="?", default="show", choices=["show", "detect", "set", "on", "off"])
    s.add_argument("index", nargs="?", type=int)
    s.add_argument("--kind", choices=["intro", "verse", "build", "drop", "break", "outro"])
    s.add_argument("--level", help="one number, or start,end (e.g. 0.3,0.9)")
    s.add_argument("--start", help="move the part's start (seconds or fN)")
    s.set_defaults(fn=cmd_sections)

    s = sub.add_parser("arrange", help="starting plan of effects from song parts and hits")
    s.add_argument("--replace", action="store_true", help="drop the current effects first")
    s.add_argument("--light", action="store_true", help="no fire/rays/glow/rim/bgdark (fast)")
    s.add_argument("--hush", type=int, default=4, help="frames of quiet before each drop (0 = none)")
    s.add_argument("--kick-min", type=float, default=0.85, help="kicks at least this strong get a small punch in drops")
    s.add_argument("--kick-gap", type=int, default=16, help="at least this many frames between kick punches")
    s.add_argument("--style", help="follow a learned style profile (accent treatments, punch and flash rates)")
    s.set_defaults(fn=cmd_arrange)

    s = sub.add_parser("shots", help="list the shots inside a source video (to pick --in without crossing a cut)")
    s.add_argument("src")
    s.add_argument("--min", type=float, default=0.8, help="hide shots shorter than this (s)")
    s.set_defaults(fn=cmd_shots)

    s = sub.add_parser("style", help="learn an editor's style from finished edits; show it")
    s.add_argument("action", choices=["learn", "show", "list"])
    s.add_argument("videos", nargs="*")
    s.add_argument("--name", default="me")
    s.add_argument("--add", action="store_true", help="add these edits to the existing profile")
    s.set_defaults(fn=cmd_style)

    s = sub.add_parser("ideas", help="creative moves per song part that fit the footage, with commands")
    s.add_argument("--style", help="style profile name (marks moves the editor rarely uses as new)")
    s.add_argument("-n", type=int, default=3, help="ideas per part")
    s.set_defaults(fn=cmd_ideas)

    s = sub.add_parser("cutplan", help="where to cut: following a learned style, or on the user's timing marks")
    s.add_argument("--style", default="killer")
    s.add_argument("--marks", action="store_true", help="cut on the user's timing marks instead of a style")
    s.set_defaults(fn=cmd_cutplan)

    s = sub.add_parser("at", help="everything at one moment (for notes like 'at 0:12 ...'): hits, cuts, effects, picture")
    s.add_argument("at", help="0:12, 12.4, or f372")
    s.add_argument("--span", type=float, default=0.5, help="seconds around it")
    s.set_defaults(fn=cmd_at)

    s = sub.add_parser("split", help="cut a long effect in two at a frame, to change only one side")
    s.add_argument("id")
    s.add_argument("--at", required=True)
    s.set_defaults(fn=cmd_split)

    s = sub.add_parser("diff", help="which frames differ between two renders")
    s.add_argument("old")
    s.add_argument("new")
    s.add_argument("--fps", type=float)
    s.add_argument("--thresh", type=float, default=0.5, help="percent of pixels that must change clearly")
    s.set_defaults(fn=cmd_diff)

    s = sub.add_parser("marks", help="the user's own timings (CapCut 00:03:12 style): import, list, add, rm")
    s.add_argument("action", nargs="?", default="list", choices=["import", "list", "add", "rm", "clear"])
    s.add_argument("arg", nargs="?", help="file for import, time for add, id(s) for rm")
    s.add_argument("--label", help="what happens at the mark (for add)")
    s.add_argument("--to", help="end of a span mark (for add)")
    s.add_argument("--tc-fps", type=float, help="fps of the frame field in the timecodes (default: project fps)")
    s.add_argument("--offset", type=float, default=0.0,
                   help="seconds to subtract, when the times count from the song start but the edit starts later")
    s.add_argument("--replace", action="store_true", help="drop the old marks first")
    s.add_argument("--window", type=float, default=0.1, help="how near (s) a hit must be to count as under the mark")
    s.add_argument("--min", type=float, default=0.3, help="strength for 'big moments with no mark'")
    s.set_defaults(fn=cmd_marks)

    s = sub.add_parser("index", help="look through footage once so find can search it (folder or files); "
                                     "assets/ and the shared asset folder are always included")
    s.add_argument("paths", nargs="*")
    s.add_argument("--no-assets", action="store_true", help="skip assets/ and the shared asset folder")
    s.add_argument("--fps", type=float, default=2.0, help="frames a second to look at (default 2)")
    s.add_argument("--no-clip", action="store_true", help="skip search by description (faster)")
    s.add_argument("--no-person", action="store_true", help="skip the person cutout (faster)")
    s.set_defaults(fn=cmd_index)

    s = sub.add_parser("find", help='shots in the indexed footage: find "explosion at night" --person close ...')
    s.add_argument("query", nargs="*", help="what the shot shows, in English (needs onnxruntime)")
    s.add_argument("--like", help="a picture: find shots that look like it")
    s.add_argument("--person", choices=["none", "any", "close", "wide"])
    s.add_argument("--motion", choices=["low", "high"])
    s.add_argument("--bright", choices=["dark", "light"])
    s.add_argument("--color", choices=["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "neutral"])
    s.add_argument("--min-len", type=float, default=0.0, help="shot at least this many seconds long")
    s.add_argument("--in", dest="inside", help="only files whose path contains this")
    s.add_argument("--assets", action="store_true", help="only the asset folders (look there first)")
    s.add_argument("--top", type=int, default=12)
    s.set_defaults(fn=cmd_find)

    s = sub.add_parser("grade", help="colour of the whole edit: palette, grain, vignette, cinema bars")
    s.add_argument("action", nargs="?", default="show", choices=["set", "match", "show", "off"])
    s.add_argument("ref", nargs="?", help="for match: a reference edit")
    s.add_argument("--preset", help="noir-red | teal-orange | cold | warm | bw | none")
    s.add_argument("--strength", type=float)
    s.add_argument("--grain", type=float, help="0..1 (0.3 is visible film grain)")
    s.add_argument("--vignette", type=float, help="0..1 (0.4 darkens the corners)")
    s.add_argument("--bars", type=float, help="cinema bars to this ratio, e.g. 2.35 (only for landscape frames)")
    s.set_defaults(fn=cmd_grade)

    s = sub.add_parser("ref", help="break a reference edit down: sheet, palette, grain, vignette, cuts and soft transitions")
    s.add_argument("video")
    s.add_argument("--every", type=float, default=2.0, help="seconds between frames on the sheet")
    s.set_defaults(fn=cmd_ref)

    s = sub.add_parser("density", help="beats with no visual move (only a cut or nothing), per song part")
    s.add_argument("--min", type=float, default=0.5, help="kick/snare strength that counts as a beat")
    s.add_argument("--parts", default="verse,build,drop", help="parts where every beat needs a move")
    s.add_argument("--target", type=float, help="share of beats with a move (default: sample library, at least 0.6)")
    s.add_argument("--style", help="take the target from this style instead of the whole library")
    s.add_argument("--show", type=int, default=25)
    s.add_argument("--fill", action="store_true", help="add light rotating moves on every gap (then improve them)")
    s.set_defaults(fn=cmd_density)

    s = sub.add_parser("still", help="save a frame of a video as a picture in assets/stills (photo cards, collages)")
    s.add_argument("src")
    s.add_argument("--at", type=float, required=True, help="seconds into the video")
    s.add_argument("--name")
    s.set_defaults(fn=cmd_still)

    s = sub.add_parser("commons", help='free-licence pictures: commons "storm clouds", then commons get N')
    s.add_argument("what", nargs="*")
    s.add_argument("-n", type=int, default=12)
    s.add_argument("--min-width", type=int, default=800)
    s.set_defaults(fn=cmd_commons)

    s = sub.add_parser("asset", help="record a picture from elsewhere with its source and licence")
    s.add_argument("action", choices=["add"])
    s.add_argument("file")
    s.add_argument("--source", required=True, help="page where it came from")
    s.add_argument("--license", required=True)
    s.add_argument("--author")
    s.add_argument("--title")
    s.set_defaults(fn=cmd_asset)

    s = sub.add_parser("overview", help="spectrogram of the whole edit with hits, cuts, effects (PNG)")
    s.add_argument("--render", help="also draw how strongly effects change each frame in this render")
    s.add_argument("--from", dest="frm")
    s.add_argument("--to")
    s.set_defaults(fn=cmd_overview)

    s = sub.add_parser("render", help="render (resumes after a power cut; unchanged pieces are reused)")
    s.add_argument("--from", dest="frm")
    s.add_argument("--to")
    s.add_argument("--out")
    s.add_argument("--preview", type=int, help="long side in pixels for a quick low-res render, e.g. 480")
    s.add_argument("--crf", type=int, default=18)
    s.set_defaults(fn=cmd_render)

    s = sub.add_parser("listen", help="optional: ask Gemini about the sound (needs GEMINI_API_KEY)")
    s.add_argument("at")
    s.add_argument("--span", type=float, default=4.0)
    s.add_argument("--ask")
    s.set_defaults(fn=cmd_listen)

    sub.add_parser("undo", help="go back one step").set_defaults(fn=cmd_undo)
    sub.add_parser("status", help="where the project stands").set_defaults(fn=cmd_status)
    sub.add_parser("help").set_defaults(fn=lambda a: ap.print_help())

    a = ap.parse_args()
    if not getattr(a, "fn", None):
        ap.print_help()
        return
    # map positional names
    if a.cmd == "clip":
        a.src = a.id = a.src_or_id
        if a.action == "add" and (a.inp is None or a.until is None or not a.src):
            sys.exit("clip add needs: SRC --in SECONDS --until (seconds|fN)")
        if a.action == "add" and a.speed is None:
            a.speed = 1.0
    if a.cmd == "fx":
        a.type = a.id = a.type_or_id
        if a.action == "add":
            if not a.type or a.at is None:
                sys.exit("fx add needs: TYPE --at (seconds|fN)")
            if a.s is None:
                a.s = 1.0
    a.fn(a)


if __name__ == "__main__":
    main()
