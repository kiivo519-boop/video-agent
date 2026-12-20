"""Transitions through a texture, liquid distortion and overlays (pictures or videos on top).

    fx add matte --at c4 --len 10 --texture ink --edge 20,10,10
        the new shot appears through spreading ink over the last frame of the old one.
        --texture ink | smoke | paint | burn | radial | wipe | PATH (a picture: its brightness is the
        order of the reveal; a video: its brightness IS the mask, white = new shot, like stock ink transitions)
    fx add liquid --at f200 --len 8 --s 0.8           the picture flows like liquid, strongest in the middle
    fx add overlay --at f120 --len 40 --file assets/heart.png --blend screen --pos center --size 0.5
        a picture (PNG with transparency) or a video (smoke, dust, light leaks) on top;
        --blend normal | screen | add | multiply
"""
from __future__ import annotations

import os
import zlib

import numpy as np

_HELD = {}
_FIELD = {}
_TEX = {}
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _seed(e, extra=""):
    return zlib.crc32(f"{e['id']}{extra}".encode())


def fractal(h, w, seed, scale=4, octaves=5, aniso=1.0):
    import cv2
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh = max(2, int(scale * 2 ** o))
        gw = max(2, int(scale * 2 ** o * w / h / aniso))
        acc += amp * cv2.resize(rng.random((gh, gw), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    acc /= tot
    return (acc - acc.min()) / max(1e-6, acc.max() - acc.min())


def field(e, h, w):
    """Order in which pixels switch to the new shot: low values first (0..1)."""
    k = (e["id"], e.get("texture"), h, w)
    if k in _FIELD:
        return _FIELD[k]
    import cv2
    tex = e.get("texture", "ink")
    rng = np.random.default_rng(_seed(e))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if tex in ("ink", "burn"):
        # a few blots that grow from random centres, with ragged edges
        d = np.full((h, w), 9.0, np.float32)
        for _ in range(3):
            cy, cx = rng.uniform(0.2, 0.8) * h, rng.uniform(0.2, 0.8) * w
            d = np.minimum(d, np.hypot((yy - cy) / h, (xx - cx) / w) * rng.uniform(0.8, 1.3))
        f = 0.65 * d / d.max() + 0.35 * fractal(h, w, _seed(e, "n"), scale=3)
    elif tex == "smoke":
        f = cv2.GaussianBlur(fractal(h, w, _seed(e), scale=2, octaves=4), (0, 0), max(2, w / 80))
    elif tex == "paint":
        streak = fractal(h, w, _seed(e), scale=6, octaves=4, aniso=8.0)
        f = 0.55 * (xx / w if rng.random() > 0.5 else 1 - xx / w) + 0.45 * streak
    elif tex == "radial":
        f = np.hypot(yy / h - 0.5, xx / w - 0.5)
        f = f / f.max() + 0.08 * fractal(h, w, _seed(e), scale=6)
    elif tex == "wipe":
        f = xx / w + 0.12 * fractal(h, w, _seed(e), scale=5)
    elif os.path.isfile(str(tex)) and str(tex).lower().endswith(IMAGE_EXT):
        g = cv2.imdecode(np.fromfile(tex, np.uint8), cv2.IMREAD_GRAYSCALE)
        f = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        f = 1.0 - f            # bright parts of the texture reveal first
    else:
        f = fractal(h, w, _seed(e), scale=4)
    f = (f - f.min()) / max(1e-6, f.max() - f.min())
    _FIELD[k] = f.astype(np.float32)
    return _FIELD[k]


def _tex_video_frame(path, p, L, w, h, fps):
    """Frame p of a texture video stretched over the transition's L frames (luma 0..1)."""
    import va_video
    k = (path, L, w, h)
    if k not in _TEX:
        frames = list(va_video.decode(path, fps, w, h, nframes=L))
        _TEX[k] = [f.mean(axis=2).astype(np.float32) / 255.0 for f in frames]
    fr = _TEX[k]
    return fr[min(p, len(fr) - 1)]


def held_frame(e, proj, w, h):
    """The old shot: the last frame before the transition (clean), held while the new one comes in."""
    k = (e["id"], e["frame"], w, h, proj.get("_dir"))
    if k not in _HELD:
        import va_video
        f0 = max(0, e["frame"] - 1)
        fr = list(va_video.FrameSource(proj, w, h).frames(f0, f0 + 1))
        _HELD[k] = fr[0] if fr else None
    return _HELD[k]


def matte(img, e, p, L, s, proj, fps):
    import cv2
    h, w = img.shape[:2]
    old = held_frame(e, proj, w, h) if proj is not None else None
    if old is None:
        return img
    g = (p + 1) / L
    g = g * g * (3 - 2 * g)                    # smooth in, smooth out
    tex = str(e.get("texture", "ink"))
    soft = 0.04 if tex not in ("smoke",) else 0.18
    if os.path.isfile(tex) and not tex.lower().endswith(IMAGE_EXT):
        m = _tex_video_frame(tex, p, L, w, h, fps)
        a = np.clip((m - 0.5) / 0.15 + 0.5, 0, 1)
        if p == L - 1:
            a[:] = 1.0
    else:
        f = field(e, h, w)
        thr = g * (1 + soft) - soft / 2
        a = np.clip((thr - f) / soft + 0.5, 0, 1)
    out = old.astype(np.float32) * (1 - a[..., None]) + img.astype(np.float32) * a[..., None]
    edge = e.get("edge")
    if edge or tex in ("ink", "burn", "paint"):
        col = np.array(edge if isinstance(edge, (list, tuple)) else
                       ([int(x) for x in edge.split(",")] if isinstance(edge, str) else
                        ((255, 120, 30) if tex == "burn" else (10, 8, 8))), np.float32)
        band = np.clip(1 - np.abs(a - 0.5) * 2, 0, 1) ** 1.5
        band = cv2.GaussianBlur(band, (0, 0), max(1.0, w / 400)) * min(1.0, s)
        if tex == "burn":
            out = out + band[..., None] * col
        else:
            out = out * (1 - band[..., None]) + col * band[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def liquid(img, e, p, L, s, unit):
    import cv2
    h, w = img.shape[:2]
    k = (e["id"], h, w)
    if k not in _FIELD:
        _FIELD[k] = (fractal(h, w, _seed(e, "x"), scale=2, octaves=3) - 0.5,
                     fractal(h, w, _seed(e, "y"), scale=2, octaves=3) - 0.5)
    fx_, fy_ = _FIELD[k]
    env = np.sin(np.pi * (p + 0.5) / L)
    amp = 60 * unit * s * env
    ph = p * 0.35
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = amp * (fx_ * np.cos(ph) + fy_ * np.sin(ph))
    dy = amp * (fy_ * np.cos(ph) - fx_ * np.sin(ph))
    return cv2.remap(img, (xx + dx).astype(np.float32), (yy + dy).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def _overlay_src(path, p, L, w, h, fps):
    """RGB (0..255 float) and alpha (0..1) of the overlay at frame p."""
    import cv2
    if path.lower().endswith(IMAGE_EXT):
        k = (path, "img")
        if k not in _TEX:
            im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
            if im is None:
                raise RuntimeError(f"can't read overlay {path}")
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
            elif im.shape[2] == 3:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
            rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32)
            _TEX[k] = (rgb, im[..., 3].astype(np.float32) / 255.0)
        return _TEX[k]
    import va_video
    k = (path, "vid", L, w, h)
    if k not in _TEX:
        frames = list(va_video.decode(path, fps, w, h, nframes=L, fit="cover"))
        _TEX[k] = [f.astype(np.float32) for f in frames]
    fr = _TEX[k][min(p, len(_TEX[k]) - 1)]
    return fr, np.ones(fr.shape[:2], np.float32)


def overlay(img, e, p, L, s, fps):
    import cv2
    h, w = img.shape[:2]
    path = e.get("file")
    if not path or not os.path.isfile(path):
        return img
    rgb, al = _overlay_src(path, p, L, w, h, fps)
    size = float(e.get("size", 1.0))
    is_img = path.lower().endswith(IMAGE_EXT)
    if is_img:
        sh, sw = rgb.shape[:2]
        sc = size * min(w / sw, h / sh)
        pop = 1.0 if e.get("ease") == "none" else 0.85 + 0.15 * min(1.0, (p + 1) / 4.0)
        sc *= pop
        tw, th = max(2, int(sw * sc)), max(2, int(sh * sc))
        rgb_s = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        al_s = cv2.resize(al, (tw, th), interpolation=cv2.INTER_AREA)
        pos = str(e.get("pos", "center"))
        if "," in pos:
            cx, cy = (float(v) for v in pos.split(","))
            cx, cy = cx * w, cy * h
        else:
            cx = w / 2
            cy = {"top": h * 0.25, "bottom": h * 0.75}.get(pos, h / 2)
        x0, y0 = int(cx - tw / 2), int(cy - th / 2)
        cr = np.zeros((h, w, 3), np.float32)
        ca = np.zeros((h, w), np.float32)
        xs, ys = max(0, x0), max(0, y0)
        xe, ye = min(w, x0 + tw), min(h, y0 + th)
        if xe > xs and ye > ys:
            cr[ys:ye, xs:xe] = rgb_s[ys - y0:ye - y0, xs - x0:xe - x0]
            ca[ys:ye, xs:xe] = al_s[ys - y0:ye - y0, xs - x0:xe - x0]
        rgb, al = cr, ca
    fade = min(1.0, (p + 1) / 3.0, (L - p) / 3.0)
    a = (al * min(1.0, s) * fade)[..., None]
    base = img.astype(np.float32)
    mode = e.get("blend", "normal" if is_img else "screen")
    if mode == "screen":
        mix = 255 - (255 - base) * (255 - rgb) / 255
    elif mode == "add":
        mix = base + rgb
    elif mode == "multiply":
        mix = base * rgb / 255
    else:
        mix = rgb
    out = base * (1 - a) + mix * a
    if e.get("glow"):
        gc = np.array([int(x) for x in str(e["glow"]).split(",")], np.float32)
        g = cv2.GaussianBlur(a[..., 0], (0, 0), max(3, w / 60))
        out = out + g[..., None] * gc * 0.8
    return np.clip(out, 0, 255).astype(np.uint8)
