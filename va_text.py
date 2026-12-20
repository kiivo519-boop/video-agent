"""Kinetic text: words that appear letter by letter (or word by word) on the beats, with glow,
a rough chalk texture, stroke and fades. Drawn with Pillow from any .ttf/.otf/.ttc font.

    fx add text --at m3 --len 30 --text "MONITORING|YOU" --font impact --size 0.16 \\
        --reveal letters --on-beats kick --glow 255,60,40 --style chalk

Fonts: a name ("impact", "arial", "georgia") or a file path. Searched in PROJECT/assets/fonts,
the shared asset folder's fonts, then the system fonts. Japanese/Chinese text picks a CJK font
by itself when the chosen one has no such letters.
"""
from __future__ import annotations

import glob
import os
import sys

import zlib

import numpy as np

_FONT_CACHE = {}
_LAYER_CACHE = {}


def font_dirs(proj=None):
    out = []
    if proj and proj.get("_dir"):
        out.append(os.path.join(proj["_dir"], "assets", "fonts"))
    shared = os.environ.get("VA_ASSETS") or os.path.join(os.path.expanduser("~"), "video-agent-assets")
    out.append(os.path.join(shared, "fonts"))
    if sys.platform.startswith("win"):
        win = os.environ.get("WINDIR", r"C:\Windows")
        out += [os.path.join(win, "Fonts"),
                os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts")]
    elif sys.platform == "darwin":
        out += ["/System/Library/Fonts", "/Library/Fonts", os.path.expanduser("~/Library/Fonts")]
    else:
        out += ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"),
                os.path.expanduser("~/.local/share/fonts")]
    return [d for d in out if d and os.path.isdir(d)]


def _all_fonts(proj):
    files = []
    for d in font_dirs(proj):
        for ext in ("ttf", "otf", "ttc", "TTF", "OTF", "TTC"):
            files += glob.glob(os.path.join(d, "**", f"*.{ext}"), recursive=True)
    return files


DEFAULTS = ["impact", "arialbd", "arial", "DejaVuSans-Bold", "LiberationSans-Bold", "FreeSansBold", "Helvetica"]
CJK = ["YuGothB", "YuGothM", "msgothic", "meiryo", "msmincho", "NotoSansCJK", "NotoSerifCJK", "fonts-japanese-gothic",
       "ipag", "wqy-microhei", "wqy-zenhei", "Hiragino"]


def _has_cjk(text):
    return any(0x3000 <= ord(c) <= 0x9FFF or 0xF900 <= ord(c) <= 0xFAFF or 0xFF00 <= ord(c) <= 0xFFEF for c in text)


def find_font(name, proj=None, text=""):
    """A font file for a name or a path. Returns (path, note)."""
    if name and os.path.isfile(name):
        return name, ""
    files = _all_fonts(proj)

    def pick(cands):
        for c in cands:
            c = c.lower().replace(" ", "")
            exact = [f for f in files if os.path.splitext(os.path.basename(f))[0].lower().replace(" ", "") == c]
            if exact:
                return exact[0]
            part = [f for f in files if c in os.path.basename(f).lower().replace(" ", "")]
            if part:
                return sorted(part, key=len)[0]
        return None
    note = ""
    if _has_cjk(text):
        f = pick([name] if name else []) if name else None
        if f is None or not any(k.lower() in os.path.basename(f).lower() for k in CJK):
            g = pick(CJK)
            if g:
                if name:
                    note = f"'{name}' may lack Japanese/Chinese letters; used {os.path.basename(g)}"
                return g, note
    if name:
        f = pick([name])
        if f:
            return f, ""
        note = f"font '{name}' not found; "
    f = pick(DEFAULTS) or (files[0] if files else None)
    if f is None:
        return None, note + "no fonts found at all"
    return f, note + (f"used {os.path.basename(f)}" if note else "")


def _font(path, px):
    from PIL import ImageFont
    k = (path, px)
    if k not in _FONT_CACHE:
        _FONT_CACHE[k] = ImageFont.truetype(path, px) if path else ImageFont.load_default()
    return _FONT_CACHE[k]


def _noise(h, w, seed, scale=6):
    import cv2
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(4):
        sh = max(2, h // (scale * 2 ** (3 - o))), max(2, w // (scale * 2 ** (3 - o)))
        acc += amp * cv2.resize(rng.random(sh, dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.55
    acc /= tot
    return (acc - acc.min()) / max(1e-6, acc.max() - acc.min())


def layout(e, w, h, proj=None):
    """Static layer: per-letter alpha masks and their reveal order. Cached per effect and size."""
    from PIL import Image, ImageDraw
    key = (e["id"], e.get("text"), e.get("font"), e.get("size"), e.get("pos"), e.get("track"), w, h, e.get("style"))
    if key in _LAYER_CACHE:
        return _LAYER_CACHE[key]
    text = str(e.get("text", "")).replace("\\n", "|")
    lines = [ln for ln in text.split("|")]
    fpath, _ = find_font(e.get("font"), proj, text)
    px = max(8, int(round(float(e.get("size", 0.12)) * h)))
    font = _font(fpath, px)
    track = float(e.get("track", 0.08)) * px                 # letter spacing
    gap = int(px * 0.18)
    # measure
    line_boxes = []
    for ln in lines:
        xs, x = [], 0.0
        for ch in ln:
            bb = font.getbbox(ch)
            adv = font.getlength(ch)
            xs.append((ch, x, bb))
            x += adv + track
        line_boxes.append((xs, x - track if xs else 0))
    asc, desc = font.getmetrics()
    lh = asc + desc
    total_h = len(lines) * lh + (len(lines) - 1) * gap
    pos = str(e.get("pos", "center"))
    if "," in pos:
        cx, cy = (float(v) for v in pos.split(","))
        cx, cy = cx * w, cy * h
    else:
        cx = w / 2
        cy = {"top": h * 0.2, "bottom": h * 0.8, "center": h / 2}.get(pos, h / 2)
    letters = []                                              # (alpha mask, line index, word index)
    y = cy - total_h / 2
    word_i = 0
    for li, (xs, width) in enumerate(line_boxes):
        x0 = cx - width / 2
        for ch, x, bb in xs:
            if ch.strip() == "":
                word_i += 1
                continue
            im = Image.new("L", (w, h), 0)
            ImageDraw.Draw(im).text((x0 + x, y), ch, font=font, fill=255)
            letters.append((np.asarray(im, np.float32) / 255.0, li, word_i))
        word_i += 1
        y += lh + gap
    rough = None
    if e.get("style") in ("chalk", "rough"):
        rough = 0.55 + 0.45 * _noise(h, w, zlib.crc32(str(e["id"]).encode()) % 10000, scale=3)
    res = {"letters": letters, "rough": rough, "font": fpath, "px": px}
    _LAYER_CACHE[key] = res
    return res


def _rgb(v, dflt):
    if not v:
        return np.array(dflt, np.float32)
    if isinstance(v, str):
        v = [int(x) for x in v.split(",")]
    return np.array(v[:3], np.float32)


def draw(img, e, p, L, s, proj=None):
    """Text effect at its frame p (0..L-1)."""
    import cv2
    h, w = img.shape[:2]
    lay = layout(e, w, h, proj)
    letters = lay["letters"]
    if not letters:
        return img
    n = len(letters)
    mode = e.get("reveal", "letters")
    beats = e.get("beats")                     # offsets (frames from start) where the next unit appears
    nwords = max(l[2] for l in letters) + 1
    units = n if mode in ("letters", "flicker") else (nwords if mode == "words" else 1)
    if beats:
        starts = [beats[min(i, len(beats) - 1)] for i in range(units)]
    else:
        span = float(e.get("stagger", 2.0))
        starts = [int(round(i * span)) for i in range(units)]
    fade_in = 3
    out_len = min(5, max(1, L // 5))
    alpha = np.zeros((h, w), np.float32)
    rng = np.random.default_rng(zlib.crc32(f"{e['id']}:{p}".encode()))
    for k, (m, li, wi) in enumerate(letters):
        u = k if units == n else (wi if units == nwords else 0)
        u = min(u, len(starts) - 1)
        t = (p - starts[u]) / fade_in
        a = 0.0 if t < 0 else min(1.0, t)
        if mode == "flicker" and 0 <= p - starts[u] < 8:
            a *= 1.0 if rng.random() > 0.45 else 0.15
        if a <= 0:
            continue
        alpha = np.maximum(alpha, m * a)
    if mode == "pop":                         # whole text scales in
        g = min(1.0, (p + 1) / 4.0)
        sc = 1.25 - 0.25 * (1 - (1 - g) ** 3)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, sc)
        alpha = cv2.warpAffine(alpha, M, (w, h))
    if p >= L - out_len:                      # fade out
        alpha *= max(0.0, (L - p) / out_len)
    if lay["rough"] is not None:
        alpha *= lay["rough"]
    alpha = np.clip(alpha * min(1.0, s), 0, 1)
    col = _rgb(e.get("color"), (240, 236, 225))
    out = img.astype(np.float32)
    glow = e.get("glow")
    if glow:
        gc = _rgb(glow, (255, 80, 40))
        r = max(2.0, lay["px"] * 0.18)
        g1 = cv2.GaussianBlur(alpha, (0, 0), r)
        g2 = cv2.GaussianBlur(alpha, (0, 0), r * 3)
        ga = np.clip(1.6 * g1 + 0.9 * g2, 0, 1)[..., None]
        out = out + ga * gc * 0.85                       # additive light
    if e.get("stroke"):
        k = max(1, lay["px"] // 18)
        st = cv2.dilate(alpha, np.ones((2 * k + 1, 2 * k + 1), np.uint8))[..., None]
        out = out * (1 - st) + st * _rgb(e.get("stroke"), (0, 0, 0))
    a3 = alpha[..., None]
    out = out * (1 - a3) + col * a3
    return np.clip(out, 0, 255).astype(np.uint8)


def beat_offsets(events, f0, L, kind, units):
    """Frames (from f0) where each unit (letter or word) appears: on the hits of a kind inside the effect.
    More units than hits: several units share a hit, in order, so every appearance is still on a beat."""
    kinds = {"kick": ("kick",), "snare": ("snare",), "any": ("kick", "snare", "accent", "drop"),
             "strong": ("accent", "drop"), "accent": ("accent", "drop")}.get(kind, (kind,))
    fr = sorted({e["frame"] - f0 for e in events if e["kind"] in kinds and 0 <= e["frame"] - f0 < L - 4
                 and (e["kind"] not in ("kick", "snare") or e["s"] >= 0.35)})
    # keep hits at least 3 frames apart so a letter has time to show
    keep = []
    for x in fr:
        if not keep or x - keep[-1] >= 3:
            keep.append(x)
    if not keep:
        return None
    if len(keep) >= units:
        return keep[:units]
    out = []
    groups = [i * len(keep) // units for i in range(units)]
    for g in sorted(set(groups)):
        members = [i for i, x in enumerate(groups) if x == g]
        nxt = keep[g + 1] if g + 1 < len(keep) else L - 4
        step = max(0.0, min(1.0, (nxt - keep[g] - 2) / max(1, len(members))))
        out += [keep[g] + int(round(j * step)) for j in range(len(members))]   # a quick cascade from the hit
    return out
