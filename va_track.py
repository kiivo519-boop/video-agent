"""Person masks over the whole edit, cleaned and smoothed in time, with a trust score.

Why: a mask from one frame alone often grabs the wrong thing (clothes on a line,
spots on a rug, a car window) or nothing real at all (a street with a tiny person).
Fire drawn around such a mask lands in random places. So for every frame we:
  1. keep only the main person blob (and blobs at least 30% of its size),
  2. average the mask with its neighbours inside the same shot (no smearing across cuts),
  3. score how much to trust it: person size, how scattered it is, how unsure the model was,
     how much it jumps from the previous frame,
  4. turn that score into a smooth gate 0..1 that fades effects in and out.
Everything is cached on disk; the whole track for a 20 s edit takes about a minute once.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

VERSION = 3
SMALL_W = 256
SMOOTH_W = np.array([1, 2, 3, 2, 1], np.float32)


def _components(mb):
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mb.astype(np.uint8), 8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([], int)
    return n - 1, lab, areas


def clean(m, keep_ratio=0.3):
    """Keep the main blob of a raw mask and blobs >= keep_ratio of it."""
    mb = m > 0.5
    n, lab, areas = _components(mb)
    if n == 0:
        return np.zeros_like(m), 0.0, 0
    big = areas.max()
    keep = np.zeros(n + 1, bool)
    keep[1:] = areas >= keep_ratio * big
    sel = keep[lab]
    import cv2
    sel = cv2.dilate(sel.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # keep soft edges near kept blobs
    frag = 1.0 - big / max(1, areas.sum())
    return (m * sel).astype(np.float32), float(frag), int(n)


def frame_metrics(raw):
    area = float((raw > 0.5).mean())
    unsure_px = ((raw > 0.2) & (raw < 0.8)).sum()
    unsure = float(unsure_px / max(1.0, (raw > 0.2).sum()))
    return area, unsure


def iou(a, b):
    A, B = a > 0.5, b > 0.5
    u = (A | B).sum()
    return 1.0 if u == 0 else float((A & B).sum() / u)


def trust(area, frag, unsure, j):
    """0..1 trust in a frame's mask. Rules are deliberately simple so an agent can read them."""
    if area < 0.015:
        return 0.0                                  # no person (or a tiny one)
    t = 1.0
    t *= np.clip((area - 0.015) / 0.035, 0, 1)      # small people fade in between 1.5% and 5% of the frame
    t *= np.clip(1 - (frag - 0.3) / 0.3, 0, 1)      # scattered: several blobs of similar size
    t *= np.clip(1 - (unsure - 0.45) / 0.3, 0, 1)   # model unsure across much of the "person"
    t *= np.clip((j - 0.3) / 0.25, 0, 1)            # jumps a lot from the previous frame
    return float(t)


class MaskTrack:
    def __init__(self, proj, cache_dir, masks):
        self.proj = proj
        self.cache_dir = cache_dir
        self.masks = masks          # va_fx2.MaskCache (content-addressed raw masks)
        self.ready = False

    def _frames(self):
        import va_video
        W, H = self.proj["size"]
        w = SMALL_W
        h = max(2, int(round(w * H / W)) // 2 * 2)
        total = va_video.total_frames(self.proj)
        return va_video.FrameSource(self.proj, w, h).frames(0, total), total

    def build(self, verbose=True):
        if self.ready:
            return self
        import cv2
        import va_video
        gen, total = self._frames()
        raws, keys, thumbs = [], [], []
        for f, fr in enumerate(gen):
            if verbose and f % 100 == 0:
                print(f"  masks: frame {f}/{total}", flush=True)
            raws.append(self.masks.get(("track", f), fr))
            thumbs.append(va_video.thumb_gray(fr))
            keys.append(self.masks.last_key)
        key = hashlib.sha1(("|".join(keys) + f"v{VERSION}").encode()).hexdigest()[:12]
        path = os.path.join(self.cache_dir, f"track_{key}.npz")
        self.path = path
        if os.path.exists(path):
            z = np.load(path)
            self.m = z["m"]
            self.info = json.loads(str(z["info"]))
            self.gate_arr = z["gate"]
            self.ready = True
            return self
        n = len(raws)
        # shots: big change between consecutive small frames
        cleaned, info = [], []
        for f in range(n):
            c, frag, nb = clean(raws[f])
            area, unsure = frame_metrics(raws[f])
            cleaned.append(c)
            info.append({"area": round(area, 4), "frag": round(frag, 3), "blobs": nb, "unsure": round(unsure, 3)})
        # shots: a big picture change, or a smaller one where the person also jumps (a cut between similar shots)
        shot = np.zeros(n, int)
        for f in range(1, n):
            d = float(np.abs(thumbs[f] - thumbs[f - 1]).mean())
            cut = d > 14 or (d > 6 and iou(cleaned[f], cleaned[f - 1]) < 0.3)
            shot[f] = shot[f - 1] + (1 if cut else 0)
        for f in range(n):
            same_prev = f > 0 and shot[f] == shot[f - 1]
            info[f]["iou_prev"] = round(iou(cleaned[f], cleaned[f - 1]), 3) if same_prev else None
            info[f]["shot"] = int(shot[f])
        # temporal smoothing inside each shot
        sm = np.zeros((n,) + cleaned[0].shape, np.uint8)
        for f in range(n):
            acc = np.zeros_like(cleaned[f])
            wsum = 0.0
            for k, wgt in zip(range(-2, 3), SMOOTH_W):
                g = f + k
                if 0 <= g < n and shot[g] == shot[f]:
                    acc += wgt * cleaned[g]
                    wsum += wgt
            sm[f] = np.clip(acc / wsum * 255, 0, 255).astype(np.uint8)
        # trust -> gate, smoothed in time inside the shot so effects fade instead of popping
        tr = np.array([trust(i["area"], i["frag"], i["unsure"], i["iou_prev"] if i["iou_prev"] is not None else 1.0)
                       for i in info], np.float32)
        # median over +-2 frames ignores one odd frame (good frames stay at full strength),
        # then a short average makes the fade in/out smooth
        med = np.zeros(n, np.float32)
        for f in range(n):
            idx = [g for g in range(max(0, f - 2), min(n, f + 3)) if shot[g] == shot[f]]
            med[f] = float(np.median(tr[idx]))
        gate = np.zeros(n, np.float32)
        for f in range(n):
            idx = [g for g in range(max(0, f - 2), min(n, f + 3)) if shot[g] == shot[f]]
            gate[f] = float(med[idx].mean())
        for f in range(n):
            info[f]["trust"] = round(float(tr[f]), 3)
            info[f]["gate"] = round(float(gate[f]), 3)
        os.makedirs(self.cache_dir, exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, m=sm, gate=gate, info=json.dumps(info))
        os.replace(tmp, path)
        self.m, self.info, self.gate_arr = sm, info, gate
        self.ready = True
        return self

    def mask(self, f):
        self.build(verbose=False)
        f = min(max(0, f), len(self.m) - 1)
        return self.m[f].astype(np.float32) / 255

    def gate(self, f):
        self.build(verbose=False)
        f = min(max(0, f), len(self.gate_arr) - 1)
        return float(self.gate_arr[f])
