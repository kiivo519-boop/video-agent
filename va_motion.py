"""Smooth motion: easing curves, camera moves with real motion blur, and speed ramps
that never move a cut off its beat.

Camera moves (zoom, shake, push, riser) are evaluated at fractional frame times and
merged into one transform. When the camera moves noticeably within a frame, several
samples across a half-frame shutter are averaged, like a real camera at 180 degrees.

Speed ramps ("velocity") remap time inside each shot only: a shot that starts on frame
A and ends on frame B still starts on A and ends on B, it just plays slow in the middle
and fast at its ends (or any other curve). So cuts that sit on beats stay on beats.
Frames between two source frames are made with optical flow; when the remap is fast,
frames are blurred along time.
"""
from __future__ import annotations

import math

import numpy as np

GEO = {"zoom", "shake", "push", "riser"}
SHUTTER = 0.5          # fraction of a frame the virtual shutter stays open
BLUR_SAMPLES = 6

# ----------------------------------------------------------------------------- easing

def ease(name, x):
    """0..1 -> 0..1 curves (monotone)."""
    x = min(1.0, max(0.0, x))
    if name in (None, "linear"):
        return x
    if name == "in":            # slow start, fast end
        return x ** 3
    if name == "out":           # fast start, slow end
        return 1 - (1 - x) ** 3
    if name == "inout":         # slow, fast, slow
        return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
    if name == "outin":         # fast, slow, fast (velocity edits)
        y = 2 * x - 1
        return 0.5 + 0.5 * (math.copysign(abs(y) ** (1 / 3), y))
    if name == "expo":
        return 1 - 2 ** (-10 * x) if x < 1 else 1.0
    return x


def envelope(p, L, kind="punch"):
    """How strong a hit effect is at local time p (frames, float) of length L. 0 before the hit."""
    if p < 0 or p >= L:
        return 0.0
    x = p / max(1.0, L - 1)
    if kind == "punch":         # instant attack, eased release (cubic)
        return (1 - x) ** 3 * (1 - 0.15 * x)
    if kind == "smooth":        # 1.5-frame attack, then eased release
        a = min(1.0, (p + 1) / 2.5)
        return a * a * (3 - 2 * a) * (1 - x) ** 2
    if kind == "bounce":        # overshoots back past zero, then settles
        return math.exp(-3.2 * x) * math.cos(math.pi * 1.6 * x)
    if kind == "hold":
        return 1.0
    return (1 - x) ** 3


def smooth_noise(seed, t):
    """Smooth random -1..1 over time t (frames)."""
    k = math.floor(t)
    u = t - k
    u = u * u * (3 - 2 * u)

    def r(i):
        return np.random.default_rng((seed * 7919 + i) & 0xFFFFFFFF).uniform(-1, 1)
    return float(r(k) * (1 - u) + r(k + 1) * u)


# ----------------------------------------------------------------------------- camera

def geo_at(effects, f_float, unit):
    """Combined camera transform of all active camera moves at time f (float frames)."""
    z, rot, dx, dy = 1.0, 0.0, 0.0, 0.0
    for e in effects:
        t = e["type"]
        if t not in GEO:
            continue
        p = f_float - e["frame"]
        L = e["len"]
        if p < 0 or p >= L:
            continue
        s = e.get("s", 1.0)
        if t == "zoom":
            z *= 1 + 0.18 * s * envelope(p, L, e.get("ease", "punch"))
        elif t == "shake":
            env = envelope(p, L, e.get("ease", "punch"))
            seed = e.get("seed", 7) * 3 + int("".join(ch for ch in e["id"] if ch.isdigit()) or 0) * 13
            amp = 22 * unit * s * env
            sp = e.get("speed", 1.6)            # shakes per frame-ish: lower = smoother
            z *= 1 + 0.04 * s * env
            rot += 2.0 * s * env * smooth_noise(seed + 1, p * sp)
            dx += amp * smooth_noise(seed + 2, p * sp)
            dy += amp * smooth_noise(seed + 3, p * sp)
        elif t == "push":
            x = p / max(1.0, L - 1)
            z *= 1 + 0.12 * s * ease(e.get("ease", "inout"), x)
        elif t == "riser":
            x = p / max(1.0, L - 1)
            g = ease(e.get("ease", "in"), x)
            amp = 10 * unit * s * g
            z *= 1 + 0.10 * s * g
            rot += 1.2 * s * g * smooth_noise(501, p * 1.3)
            dx += amp * smooth_noise(502, p * 1.3)
            dy += amp * smooth_noise(503, p * 1.3)
    return z, rot, dx, dy


def _warp(img, z, rot, dx, dy):
    import cv2
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, z)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def camera(img, f, effects, motion_blur=True):
    """Apply all camera moves at frame f, with motion blur when the camera moves fast."""
    if not any(e["type"] in GEO and 0 <= f - e["frame"] < e["len"] + 1 for e in effects):
        return img
    h, w = img.shape[:2]
    unit = min(w, h) / 720.0
    g1 = geo_at(effects, f, unit)
    if not motion_blur:
        return _warp(img, *g1) if g1 != (1.0, 0.0, 0.0, 0.0) else img
    g0 = geo_at(effects, f - SHUTTER, unit)
    # how far a corner pixel travels inside the shutter
    travel = abs(g1[0] - g0[0]) * max(w, h) / 2 + abs(g1[1] - g0[1]) * math.pi / 180 * max(w, h) / 2 \
        + math.hypot(g1[2] - g0[2], g1[3] - g0[3])
    if travel < 1.5:
        return _warp(img, *g1) if g1 != (1.0, 0.0, 0.0, 0.0) else img
    n = int(min(12, max(3, travel / 3)))
    acc = np.zeros(img.shape, np.float32)
    for i in range(n):
        t = f - SHUTTER + SHUTTER * (i + 1) / n
        acc += _warp(img, *geo_at(effects, t, unit)).astype(np.float32)
    return (acc / n).astype(np.uint8)


# ----------------------------------------------------------------------------- speed ramps

def shot_bounds(cuts, a, b):
    """Split [a, b) at cuts into shots."""
    pts = [a] + sorted(c for c in cuts if a < c < b) + [b]
    return list(zip(pts[:-1], pts[1:]))


def remap_table(effects, cuts, f0, f1):
    """Float source frame (on the plain timeline) for every output frame in [f0, f1).
    Returns None when no speed ramp touches the range."""
    vel = [e for e in effects if e["type"] in ("velocity", "freeze") and e["frame"] < f1 and e["frame"] + e["len"] > f0]
    if not vel:
        return None
    g = np.arange(f0, f1, dtype=np.float64)
    freezes = [x for x in vel if x["type"] == "freeze"]
    vel = [e for e in vel if e["type"] == "velocity"]
    for e in vel:
        a, b = e["frame"], e["frame"] + e["len"]
        s = min(1.0, max(0.0, e.get("s", 1.0)))
        curve = e.get("curve", "outin")
        for sa, sb in shot_bounds(cuts, a, b):
            L = sb - sa
            if L < 4:
                continue
            for f in range(max(sa, f0), min(sb, f1)):
                x = (f - sa) / L
                y = ease(curve, x)
                y = x + s * (y - x)              # strength blends the curve with normal speed
                g[f - f0] = sa + y * L
    # freezes go on top of speed ramps: hold whatever the first frame of the freeze shows
    for e in freezes:
        hold = None
        if f0 <= e["frame"] < f1:
            hold = g[e["frame"] - f0]
        else:
            hold = remap_table([x for x in effects if x is not e and x["type"] == "velocity"], cuts,
                               e["frame"], e["frame"] + 1)
            hold = float(hold[0]) if hold is not None else float(e["frame"])
        for f in range(max(e["frame"], f0), min(e["frame"] + e["len"], f1)):
            g[f - f0] = hold
    return g


_dis = None


def _flow_interp(a, b, u):
    """Frame between a and b at fraction u, using optical flow (DIS)."""
    import cv2
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    fab = _dis.calc(ga, gb, None)
    h, w = ga.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # linear flow approximation: the in-between pixel came from a, moved u of the way to b
    u32 = np.float32(u)
    wa = cv2.remap(a, (xx - u32 * fab[..., 0]).astype(np.float32), (yy - u32 * fab[..., 1]).astype(np.float32),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(b, (xx + (1 - u32) * fab[..., 0]).astype(np.float32), (yy + (1 - u32) * fab[..., 1]).astype(np.float32),
                   cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    return (wa.astype(np.float32) * (1 - u) + wb.astype(np.float32) * u).astype(np.uint8)


def sample(frames, lo, g, cuts, flow=True):
    """Frame at float position g from a list of plain frames that starts at frame lo."""
    i = int(math.floor(g))
    u = g - i
    i = max(lo, min(i, lo + len(frames) - 1))
    j = min(i + 1, lo + len(frames) - 1)
    a, b = frames[i - lo], frames[j - lo]
    if j == i or u < 0.08 or (j in cuts):
        return a if u < 0.5 or j in cuts else b
    if u > 0.92:
        return b
    return _flow_interp(a, b, u) if flow else (a.astype(np.float32) * (1 - u) + b.astype(np.float32) * u).astype(np.uint8)


def remapped(plain_frames_fn, effects, cuts, f0, f1, total, flow=True):
    """Yield output frames [f0, f1) with speed ramps applied. plain_frames_fn(a, b) -> list of frames."""
    g = remap_table(effects, cuts, f0, f1)
    if g is None:
        yield from plain_frames_fn(f0, f1)
        return
    lo = max(0, int(math.floor(g.min())) - 2)
    hi = min(total, int(math.ceil(g.max())) + 3)
    frames = list(plain_frames_fn(lo, hi))
    for k, f in enumerate(range(f0, f1)):
        gg = g[k]
        v = abs((g[k + 1] if k + 1 < len(g) else gg + 1) - (g[k - 1] if k > 0 else gg - 1)) / 2  # local speed
        if v > 1.6:
            # fast part of a ramp: blur along time over the shutter
            n = int(min(6, math.ceil(v * SHUTTER) + 1))
            acc = np.zeros(frames[0].shape, np.float32)
            for i in range(n):
                t = gg - v * SHUTTER * (1 - (i + 1) / n)
                acc += sample(frames, lo, t, cuts, flow=False).astype(np.float32)
            yield (acc / n).astype(np.uint8)
        else:
            yield sample(frames, lo, gg, cuts, flow=flow)
