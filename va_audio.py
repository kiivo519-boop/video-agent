"""Audio analysis: hits (kick / snare / hat / onset), accents, drops, tempo.

Every event gets a time in seconds AND the video frame it falls on, because the
whole point is frame-exact editing. Ideas (not code) from CutClaw: look at
several kinds of musical keypoints (beats, energy jumps, pitch/brightness
changes) and drop events in silence.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile

import numpy as np

SR = 22050
HOP = 128          # 5.8 ms per analysis step, much finer than a 33 ms video frame
NFFT = 2048

BANDS = {          # Hz
    "kick": (25, 150),
    "snare": (150, 2500),
    "hat": (5000, 11000),
}


def _load(path: str, start: float = 0.0, dur: float | None = None):
    import librosa
    # ffmpeg reads any container (mp4, mp3, m4a, wav) the same way on Windows and Linux
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "a.wav")
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if start:
            cmd += ["-ss", f"{start:.6f}"]
        cmd += ["-i", path]
        if dur:
            cmd += ["-t", f"{dur:.6f}"]
        cmd += ["-vn", "-ac", "1", "-ar", str(SR), wav]
        subprocess.run(cmd, check=True)
        y, _ = librosa.load(wav, sr=SR, mono=True)
    return y


def _flux(S, freqs, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    L = np.log1p(100.0 * S[m])
    d = np.diff(L, axis=1, prepend=L[:, :1])
    d[d < 0] = 0
    f = d.sum(0)
    p = np.percentile(f, 99.5) or 1.0
    return np.clip(f / p, 0, 2)


def _peaks(env, delta, wait_s):
    import librosa
    wait = max(1, int(wait_s * SR / HOP))
    idx = librosa.util.peak_pick(env, pre_max=4, post_max=4, pre_avg=40, post_avg=10,
                                 delta=delta, wait=wait)
    return idx


def analyze(path: str, fps: float, start: float = 0.0, dur: float | None = None) -> dict:
    """Return dict with events, drops, tempo. Times are relative to `start`."""
    import librosa
    y = _load(path, start, dur)
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=SR, hop_length=HOP)
    rms = librosa.feature.rms(S=S, frame_length=NFFT)[0]
    loud = rms > (0.04 * np.percentile(rms, 95))   # ignore hits in near-silence (CutClaw idea)

    def ev(t, kind, s):
        fr = int(round(t * fps))
        return {"t": round(float(t), 4), "frame": fr, "kind": kind, "s": round(float(s), 3),
                "sub": round(float(t * fps - fr), 2)}

    events = []
    envs = {}
    for kind, (lo, hi) in BANDS.items():
        env = _flux(S, freqs, lo, hi)
        envs[kind] = env
        thr = {"kick": 0.12, "snare": 0.10, "hat": 0.12}[kind]
        for i in _peaks(env, thr, 0.09):
            if loud[i]:
                events.append(ev(times[i], kind, env[i]))
    full = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S, ref=np.max), sr=SR, hop_length=HOP)
    full = full / (np.percentile(full, 99.5) or 1)
    envs["all"] = full
    for i in _peaks(full, 0.15, 0.07):
        if loud[i]:
            events.append(ev(times[i], "onset", full[i]))

    # accents: bursts of loudness about a quarter second long, clearly above the
    # music around them (shouts, crashes, 808 hits that open a phrase). Every kick
    # is a "hit"; only these stand out as accents.
    import scipy.ndimage as ndi
    import scipy.signal as ssig
    sps = SR / HOP
    sw = max(1, int(0.25 * sps))
    short = np.convolve(rms, np.ones(sw) / sw, mode="same")
    base = ndi.median_filter(rms, size=2 * int(2.0 * sps) + 1, mode="nearest")
    spike = short / (base + 1e-9)
    pk, _ = ssig.find_peaks(spike, prominence=0.06, distance=int(0.8 * sps))
    for i in pk:
        if spike[i] < 1.12 or not loud[i]:
            continue
        lo_i = max(0, i - int(0.22 * sps))
        seg = envs["kick"][lo_i:i + 1] + 0.7 * full[lo_i:i + 1]
        j = lo_i + int(np.argmax(seg))
        a = ev(times[j], "accent", min(1.0, (spike[i] - 1) / 0.5))
        a["loud_x"] = round(float(spike[i]), 2)
        events.append(a)

    # drops: energy after vs before (1 s windows), snapped to the strongest kick/onset nearby
    win = int(1.0 * SR / HOP)
    low = S[(freqs >= 25) & (freqs < 150)].sum(0)
    energy = rms + 0.0
    drops = []
    if len(energy) > 2 * win:
        csum = np.cumsum(np.r_[0, energy])
        lcs = np.cumsum(np.r_[0, low])
        ratio = np.zeros_like(energy)
        lratio = np.zeros_like(energy)
        for i in range(win, len(energy) - win):
            before = (csum[i] - csum[i - win]) / win
            after = (csum[i + win] - csum[i]) / win
            ratio[i] = after / (before + 1e-6)
            lratio[i] = ((lcs[i + win] - lcs[i]) + 1e-6) / ((lcs[i] - lcs[i - win]) + 1e-6)
        score = np.log(ratio + 1e-6) + 0.5 * np.log(lratio + 1e-6)
        score[:win] = 0
        score[-win:] = 0
        pk, _ = ssig.find_peaks(score, prominence=0.3, distance=int(1.5 * sps))
        for i in pk:
            if ratio[i] < 1.25 and lratio[i] < 1.8:
                continue
            # snap to strongest kick/onset within +-0.25 s
            lo_i, hi_i = max(0, i - win // 4), min(len(energy), i + win // 4)
            seg = envs["kick"][lo_i:hi_i] + 0.5 * full[lo_i:hi_i]
            j = lo_i + int(np.argmax(seg))
            d = ev(times[j], "drop", min(1.0, float(score[i]) / 2))
            d["energy_x"] = round(float(ratio[i]), 2)
            d["bass_x"] = round(float(lratio[i]), 2)
            drops.append(d)
    events += drops

    tempo, beats = librosa.beat.beat_track(onset_envelope=full, sr=SR, hop_length=HOP, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    # snap beat grid to real kicks/onsets within 60 ms
    kick_t = np.array([e["t"] for e in events if e["kind"] in ("kick", "onset")])
    for b in beats:
        if len(kick_t):
            k = kick_t[np.argmin(np.abs(kick_t - b))]
            b = k if abs(k - b) < 0.06 else b
        events.append(ev(b, "beat", 0.5))

    events.sort(key=lambda e: (e["t"], e["kind"]))
    return {
        "source": os.path.abspath(path), "start": start, "fps": fps,
        "duration": round(len(y) / SR, 4),
        "tempo_bpm": round(tempo, 1),
        "tempo_note": "librosa's tempo can be half or double; check against the kick list",
        "events": events,
        "env_hop_s": HOP / SR,
    }


def envelopes(path: str, start: float, dur: float):
    """Band envelopes for drawing (kick/snare/hat/all), plus their time axis."""
    import librosa
    y = _load(path, start, dur)
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    out = {k: _flux(S, freqs, lo, hi) for k, (lo, hi) in BANDS.items()}
    out["rms"] = librosa.feature.rms(S=S, frame_length=NFFT)[0]
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=SR, n_mels=64)
    out["mel_db"] = librosa.power_to_db(mel, ref=np.max)
    out["t"] = librosa.frames_to_time(np.arange(S.shape[1]), sr=SR, hop_length=HOP)
    return out


def file_key(path: str, *extra) -> str:
    st = os.stat(path)
    h = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|{extra}".encode()).hexdigest()
    return h[:12]


def cached_analyze(path, fps, start=0.0, dur=None, cache_dir=None):
    key = file_key(path, fps, start, dur, "v2")
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        p = os.path.join(cache_dir, f"hits_{key}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    res = analyze(path, fps, start, dur)
    if cache_dir:
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False)
        os.replace(tmp, p)
    return res


def nearest(events, t, kinds=None, min_s=0.0):
    best = None
    for e in events:
        if kinds and e["kind"] not in kinds:
            continue
        if e["s"] < min_s:
            continue
        if best is None or abs(e["t"] - t) < abs(best["t"] - t):
            best = e
    return best
