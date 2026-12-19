"""Song structure: intro, verse, build, drop, break, outro.

An edit lives on contrast: calm before the drop, then an explosion. So every part of
the song gets its own strength for the effects (a level 0..1, ramping inside builds
and outros), and the last frames before each drop are kept quiet on purpose.

Detection is simple and readable: loudness and bass in 1 s steps, boundaries where the
level jumps by a few dB, boundaries moved onto the nearest strong hit, then labels by
how loud a part is compared with the loudest parts of the song.
"""
from __future__ import annotations

import numpy as np

import va_audio

LEVELS = {  # level at start, level at end
    "intro": (0.3, 0.35),
    "verse": (0.5, 0.5),
    "build": (0.4, 0.85),
    "drop": (1.0, 1.0),
    "break": (0.4, 0.4),
    "outro": (0.6, 0.2),
}


def _energy(path, start, dur):
    import librosa
    y = va_audio._load(path, start, dur)
    hop = 512
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    fr = librosa.fft_frequencies(sr=va_audio.SR, n_fft=2048)
    rms = librosa.feature.rms(S=S, frame_length=2048)[0]
    db = 20 * np.log10(rms + 1e-6)
    bass = 20 * np.log10(S[(fr >= 25) & (fr < 150)].sum(0) + 1e-6)
    t = np.arange(len(db)) * hop / va_audio.SR
    return t, db, bass, len(y) / va_audio.SR


def detect(path, start, dur, fps, events, min_len=2.0):
    import scipy.ndimage as ndi
    import scipy.signal as ssig
    t, db, bass, total = _energy(path, start, dur)
    sps = 1 / (t[1] - t[0])
    # loudness + some bass, smoothed so single hits do not count
    e = ndi.median_filter(db + 0.25 * (bass - bass.max()), size=int(1.0 * sps) | 1)
    e = ndi.uniform_filter1d(e, int(0.5 * sps) or 1)
    w = int(1.0 * sps)
    jump = np.zeros_like(e)
    for i in range(w, len(e) - w):
        jump[i] = e[i:i + w].mean() - e[i - w:i].mean()
    pk, _ = ssig.find_peaks(np.abs(jump), height=2.5, distance=int(min_len * sps))
    bounds = [0.0] + [float(t[i]) for i in pk] + [total]
    # drops are boundaries too
    drops = [ev["t"] for ev in events if ev["kind"] == "drop"]
    for d in drops:
        if all(abs(d - b) > 0.6 for b in bounds):
            bounds.append(d)
    bounds = sorted(bounds)
    # move each inner boundary onto the strongest kick/accent/drop within 0.35 s
    strong = [ev for ev in events if ev["kind"] in ("drop", "accent", "kick") and ev["s"] >= 0.4]
    out = [bounds[0]]
    for b in bounds[1:-1]:
        near = [ev for ev in strong if abs(ev["t"] - b) < 0.35]
        if near:
            pri = {"drop": 3, "accent": 2, "kick": 1}
            b = max(near, key=lambda ev: (pri[ev["kind"]], ev["s"]))["t"]
        if b - out[-1] >= min_len and total - b >= min_len * 0.5:
            out.append(b)
    out.append(total)
    segs = [{"t0": a, "t1": b} for a, b in zip(out[:-1], out[1:])]
    for s in segs:
        m = (t >= s["t0"]) & (t < s["t1"])
        s["db"] = float(np.mean(e[m])) if m.any() else -80.0
    loud = max(s["db"] for s in segs)
    quiet = min(s["db"] for s in segs)
    for s in segs:
        if s["db"] >= loud - 2.5:
            s["kind"] = "drop"
        elif s["db"] >= loud - 7 and s["db"] > quiet + 4:
            s["kind"] = "verse"
        else:
            s["kind"] = "quiet"
    # name quiet/verse parts by position: before first drop = intro, between drops = break, after last = outro
    first = next((i for i, s in enumerate(segs) if s["kind"] == "drop"), None)
    last = max((i for i, s in enumerate(segs) if s["kind"] == "drop"), default=None)
    for i, s in enumerate(segs):
        if s["kind"] == "drop":
            continue
        if first is None or i < first:
            s["kind"] = "intro" if s["kind"] == "quiet" or i == 0 else "verse"
        elif i > last:
            s["kind"] = "outro"
        else:
            s["kind"] = "break"
    # the part right before each drop builds up: the last 2..8 s of it, the rest keeps its name
    final = []
    for i, s in enumerate(segs):
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        if nxt and nxt["kind"] == "drop" and s["kind"] != "drop":
            L = s["t1"] - s["t0"]
            bl = min(8.0, max(2.0, 0.35 * L)) if L >= 4.5 else L * 0.6
            cut = s["t1"] - bl
            # put the build start on a strong hit too
            near = [ev for ev in strong if abs(ev["t"] - cut) < 0.35]
            if near:
                cut = max(near, key=lambda ev: ev["s"])["t"]
            if cut - s["t0"] >= 1.0:
                final.append({**s, "t1": cut})
                final.append({**s, "t0": cut, "kind": "build"})
            else:
                final.append({**s, "kind": "build"})
        else:
            final.append(s)
    # merge neighbours with the same name
    merged = []
    for s in final:
        if merged and merged[-1]["kind"] == s["kind"]:
            merged[-1]["t1"] = s["t1"]
        else:
            merged.append(dict(s))
    res = []
    n_drop = 0
    for s in merged:
        k = s["kind"]
        if k == "drop":
            n_drop += 1
        l0, l1 = LEVELS[k]
        res.append({"kind": k, "name": f"drop{n_drop}" if k == "drop" else k,
                    "f0": int(round(s["t0"] * fps)), "f1": int(round(s["t1"] * fps)),
                    "level": [l0, l1], "loud_db": round(s["db"], 1)})
    return res


def level(sections, f):
    for s in sections:
        if s["f0"] <= f < s["f1"]:
            l0, l1 = s["level"]
            span = max(1, s["f1"] - s["f0"] - 1)
            x = (f - s["f0"]) / span
            if s["kind"] == "build":
                x = x ** 1.6          # builds rise slowly, then fast right before the drop
            return l0 + (l1 - l0) * x
    return 1.0


def drop_frames(sections):
    return [s["f0"] for s in sections if s["kind"] == "drop" and s["f0"] > 0]
