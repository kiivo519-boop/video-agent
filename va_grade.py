"""Colour grade for the whole edit, as part of the render: one palette, grain, vignette, cinema bars.

    grade set --preset noir-red --grain 0.3 --vignette 0.4 --bars 2.35
    grade match REFERENCE.mp4 --strength 0.7     take the colours of a reference edit
    grade show / grade off

Presets: noir-red (black, beige, blue-grey shadows, only reds keep their colour), teal-orange,
cold, warm, bw, none. 'match' moves each frame's colour statistics (Lab mean and spread)
toward the reference's, so different footage reads as one film.
"""
from __future__ import annotations

import zlib

import numpy as np

PRESETS = {
    #           saturation, keep reds, shadow tint (RGB), highlight tint, contrast, lift
    "noir-red": dict(sat=0.18, keep_red=0.9, shadow=(-6, 2, 12), high=(14, 8, -10), contrast=1.18, lift=-6),
    "teal-orange": dict(sat=1.05, keep_red=0.0, shadow=(-10, 6, 14), high=(16, 6, -12), contrast=1.12, lift=-3),
    "cold": dict(sat=0.75, keep_red=0.0, shadow=(-6, 0, 14), high=(-4, 2, 10), contrast=1.08, lift=-2),
    "warm": dict(sat=0.95, keep_red=0.0, shadow=(8, 2, -6), high=(14, 6, -8), contrast=1.06, lift=0),
    "bw": dict(sat=0.0, keep_red=0.0, shadow=(0, 0, 0), high=(0, 0, 0), contrast=1.2, lift=-6),
    "none": dict(sat=1.0, keep_red=0.0, shadow=(0, 0, 0), high=(0, 0, 0), contrast=1.0, lift=0),
}


def lab_stats(path, every_s=1.0, size=160):
    """Lab mean and spread of a video (or picture), from one frame a second."""
    import cv2
    import va_video
    info = va_video.probe(path)
    w = size
    h = max(2, int(round(size * info["height"] / info["width"] / 2)) * 2)
    labs = []
    for fr in va_video.decode(path, 1.0 / every_s, w, h, fit="pad"):
        if fr.mean() < 8:                    # skip black frames, they would drag the mean down
            continue
        labs.append(cv2.cvtColor(fr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32))
    if not labs:
        raise RuntimeError("no usable frames")
    allp = np.concatenate(labs)
    return {"mean": allp.mean(0).round(2).tolist(), "std": allp.std(0).round(2).tolist()}


def palette(path, k=6, every_s=1.0):
    """Main colours of a video with their share (k-means on a sample of pixels)."""
    import cv2
    import va_video
    info = va_video.probe(path)
    h = max(2, int(round(96 * info["height"] / info["width"] / 2)) * 2)
    px = np.concatenate([fr.reshape(-1, 3) for fr in va_video.decode(path, 1.0 / every_s, 96, h, fit="pad")])
    px = px[np.random.default_rng(0).choice(len(px), min(len(px), 40000), replace=False)].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, lab, cen = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lab.ravel(), minlength=k) / len(lab)
    order = np.argsort(-share)
    return [(tuple(int(c) for c in cen[i]), float(share[i])) for i in order]


def apply(img, f, g):
    """g = the project's grade dict. Pure function of (img, f)."""
    import cv2
    if not g or g.get("off"):
        return img
    out = img.astype(np.float32)
    st = float(g.get("strength", 1.0))
    if g.get("match"):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        m = lab.reshape(-1, 3).mean(0)
        sd = lab.reshape(-1, 3).std(0) + 1e-3
        tm = np.array(g["match"]["mean"], np.float32)
        ts = np.array(g["match"]["std"], np.float32)
        tr = (lab - m) * (ts / sd) + tm
        lab2 = lab * (1 - st) + tr * st
        out = cv2.cvtColor(np.clip(lab2, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    pr = PRESETS.get(g.get("preset", "none"), PRESETS["none"])
    if g.get("preset") and g["preset"] != "none":
        hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        sat_mul = np.full(hsv.shape[:2], pr["sat"], np.float32)
        if pr["keep_red"]:
            hue = hsv[..., 0]
            red = np.clip(1 - np.minimum(np.abs(hue - 0), np.abs(hue - 180)) / 12, 0, 1) * (hsv[..., 1] > 70)
            sat_mul = sat_mul * (1 - red * pr["keep_red"]) + 1.15 * red * pr["keep_red"]
        sat_mul = 1 + (sat_mul - 1) * st
        gray = out.mean(axis=2, keepdims=True)
        out = gray + (out - gray) * sat_mul[..., None]
        luma = gray / 255.0
        sh = np.array(pr["shadow"], np.float32) * st
        hi = np.array(pr["high"], np.float32) * st
        out = out + (1 - luma) * sh + luma * hi
        c = 1 + (pr["contrast"] - 1) * st
        out = (out - 128) * c + 128 + pr["lift"] * st
    out = np.clip(out, 0, 255)
    h, w = img.shape[:2]
    vig = float(g.get("vignette", 0))
    if vig > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        out = out * (1 - vig * np.clip(r / 2, 0, 1) ** 1.3)[..., None]
    grain = float(g.get("grain", 0))
    if grain > 0:
        rng = np.random.default_rng(zlib.crc32(f"grain{f}".encode()))
        n = rng.standard_normal((h, w)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), 0.6)
        lum = out.mean(axis=2) / 255.0
        amt = grain * 28 * (0.35 + 0.65 * (1 - np.abs(lum - 0.45) * 1.4).clip(0, 1))   # film grain sits in the mids
        out = out + (n * amt)[..., None]
    bars = float(g.get("bars", 0))
    if bars > 0 and w / h < bars:
        bh = int(round((h - w / bars) / 2))
        if bh > 0:
            out[:bh] = 0
            out[h - bh:] = 0
    return np.clip(out, 0, 255).astype(np.uint8)
