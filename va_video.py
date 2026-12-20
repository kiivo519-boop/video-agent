"""Video side: probe, frame-exact decode, cut/flash detection, effects, rendering.

Frame f of the edit is shown from time f/fps to (f+1)/fps. Everything here
counts in frames so nothing drifts by rounding seconds.

Change detection follows the idea in Freefall's capture/gate.py (MIT): shrink
each frame to a tiny gray thumbnail and compare mean absolute difference; only
frames that really changed are worth a model's attention.
"""
from __future__ import annotations

import json
import math
import os
import subprocess

import numpy as np

THUMB = (64, 36)


def probe(path: str) -> dict:
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                   "stream=codec_type,width,height,r_frame_rate,nb_frames,duration:format=duration",
                                   "-of", "json", path])
    j = json.loads(out)
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), None)
    res = {"has_audio": a is not None, "duration": float(j.get("format", {}).get("duration", 0) or 0)}
    if v:
        n, d = map(int, v["r_frame_rate"].split("/"))
        res.update(width=int(v["width"]), height=int(v["height"]), fps=n / d if d else 30.0)
        if v.get("duration"):
            res["video_duration"] = float(v["duration"])
    return res


IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def decode(path: str, fps: float, w: int, h: int, start_s: float = 0.0, nframes: int | None = None,
           fit: str = "cover", speed: float = 1.0):
    """Yield RGB frames (h, w, 3 uint8) at exactly `fps`, starting at source time start_s."""
    if fit == "cover":
        sc = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
    else:
        sc = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
    vf = (f"setpts=PTS/{speed}," if speed != 1.0 else "") + f"fps={fps}," + sc + ",setsar=1"
    cmd = ["ffmpeg", "-v", "error"]
    still = path.lower().endswith(IMAGE_EXT)
    if still:                      # a picture used as a clip: the same frame for as long as asked
        cmd += ["-loop", "1"]
        if nframes is None:
            nframes = int(round(fps))
    elif start_s > 0:
        cmd += ["-ss", f"{start_s:.6f}"]
    cmd += ["-i", path, "-an", "-vf", vf]
    if nframes is not None:
        cmd += ["-frames:v", str(int(nframes))]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    got = 0
    last = None
    try:
        while nframes is None or got < nframes:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            last = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            got += 1
            yield last
    finally:
        p.stdout.close()
        p.wait()
    # source too short: hold the last frame so the timeline never shifts
    if nframes is not None and last is not None:
        while got < nframes:
            got += 1
            yield last


def imwrite(path, img):
    """cv2.imwrite that also works for paths with non-ASCII letters on Windows."""
    import cv2
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"could not encode {path}")
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


def thumb_gray(img):
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)


def frame_stats(path: str, fps: float | None = None):
    """Per-frame stats of a finished video: luma, change vs previous, colour-hist distance."""
    import cv2
    info = probe(path)
    fps = fps or info["fps"]
    w, h = 160, max(2, int(round(160 * info["height"] / info["width"] / 2)) * 2)
    stats = []
    prev = None
    prev_hist = None
    for i, fr in enumerate(decode(path, fps, w, h, fit="pad")):
        th = thumb_gray(fr)
        hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        diff = 255.0 if prev is None else float(np.abs(th - prev).mean())
        hd = 1.0 if prev_hist is None else float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        stats.append({"frame": i, "luma": round(float(th.mean()) / 255, 3), "diff": round(diff, 2),
                      "hist": round(hd, 3), "sat": round(float(hsv[..., 1].mean()) / 255, 3)})
        prev, prev_hist = th, hist
    return stats, fps


def detect_cuts(stats):
    """Hard cuts and flashes from per-frame stats.

    Cut: big change that is not just brightness (colour histogram changes too).
    Flash: brightness jumps up (or down) for a few frames and comes back.
    """
    d = np.array([s["diff"] for s in stats], dtype=float)
    hd = np.array([s["hist"] for s in stats], dtype=float)
    lu = np.array([s["luma"] for s in stats], dtype=float)
    cuts, flashes = [], []
    n = len(stats)
    for i in range(1, n):
        lo, hi = max(1, i - 8), min(n, i + 9)
        neigh = np.median(np.r_[d[lo:i], d[i + 1:hi]]) if hi - lo > 1 else 0
        jump = lu[i] - lu[i - 1]
        if abs(jump) > 0.18:
            flashes.append({"frame": i, "luma_jump": round(float(jump), 3)})
        if d[i] > max(14.0, 3.0 * neigh) and hd[i] > 0.25:
            # a cut into a flash frame shows as a flash; keep it as a cut only if colours changed
            cuts.append({"frame": i, "diff": round(float(d[i]), 1), "hist": round(float(hd[i]), 3)})
    return cuts, flashes


# ----------------------------------------------------------------------------- effects

EFFECTS = {
    # name: (default length in frames, help)
    "flash": (5, "white flash that fades"),
    "blackflash": (4, "black flash that fades"),
    "zoom": (6, "zoom punch: jumps in, eases back"),
    "shake": (8, "camera shake that settles"),
    "rgb": (6, "RGB split: colour channels pulled apart"),
    "strobe": (6, "blinking white/black every other frame"),
    "invert": (3, "inverted colours"),
    "bw": (15, "black and white, fades back to colour in the last quarter"),
    "blur": (5, "zoom blur burst"),
    "push": (60, "slow push-in over the whole length (builds)"),
    "riser": (60, "build-up: push-in, colour split and shake that grow until the end"),
    "hush": (4, "quiet before the drop: darker, greyer, softer, cut off sharply by the drop"),
    "freeze": (6, "freeze frame: holds the picture of its first frame (timeline does not shift)"),
    "velocity": (60, "speed ramp inside each shot (cuts stay on their beats): --curve outin|inout|in|out"),
    "photo": (12, "photo card: the frame as a printed photo with a white border over a dark blurred copy "
                  "(--mode left|right|straight tilt). With freeze + flash it is a camera shot: preset snapshot"),
    "viewfinder": (24, "camera viewfinder over the frame: corner brackets, centre cross, blinking REC, thirds"),
    "text": (36, "kinetic text: --text \"WORD|SECOND LINE\" --font NAME --size 0.12 --reveal letters|words|pop|flicker|fade "
                 "--on-beats kick --glow R,G,B --style chalk --stroke R,G,B --pos center|top|bottom|x,y"),
    "matte": (10, "transition through a texture at a cut: --texture ink|smoke|paint|burn|radial|wipe|FILE "
                  "(old shot held, new one spreads in; put it at the cut: --at c4)"),
    "liquid": (8, "liquid distortion: the picture flows, strongest in the middle"),
    "overlay": (30, "a picture (PNG with transparency) or a video on top: --file PATH --blend normal|screen|add|multiply "
                    "--pos center|x,y --size 0.5 --glow R,G,B"),
    "grid": (8, "the frame tiled 2x2 or 3x3 like a collage wall (--mode 2|3)"),
}
PRESETS = {
    "drop": ["flash", "zoom", "shake", "rgb"],
    "hit": ["zoom", "rgb"],
    "accent": ["flash", "zoom"],
    "snapshot": ["flash", "freeze", "photo"],
}


def _env(p, L, k=3.0):
    """1 at the first frame, decays to ~0 at the end."""
    if p < 0 or p >= L:
        return 0.0
    return math.exp(-k * p / max(1, L - 1)) * (1 - p / L) ** 0.5


def _warp(img, z, rot, dx, dy):
    import cv2
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, z)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


HEAVY_ORDER = ["bgdark", "glow", "rays", "fire", "rim"]


def _dim(dims, f, ramp=3):
    """Strength factor from qc --fix ranges, eased over a few frames so the fix itself does not blink."""
    k = 1.0
    for d0, d1, v in dims:
        if d0 <= f <= d1:
            k = min(k, v)
        elif d0 - ramp < f < d0:
            k = min(k, v + (1 - v) * (d0 - f) / ramp)
        elif d1 < f < d1 + ramp:
            k = min(k, v + (1 - v) * (f - d1) / ramp)
    return k


def apply_effects(img, f, effects, fps, ctx=None):
    """Apply all effects active at timeline frame f. Pure function of (img, f)."""
    import cv2
    import va_fx2
    out = img
    active = [e for e in effects if 0 <= f - e["frame"] < e["len"]]
    # qc --fix dims an effect only on the frames it found bad
    active = [dict(e, s=e.get("s", 1.0) * _dim(e["dim"], f)) if e.get("dim") else e for e in active]
    lvl = ctx.level(f) if ctx is not None else 1.0
    if lvl != 1.0:
        # song structure: each part has its own strength (contrast before / after drops)
        active = [e if e.get("fixed") or e["type"] == "hush" else dict(e, s=e.get("s", 1.0) * lvl) for e in active]
    effects = active
    heavy = sorted([e for e in active if e["type"] in va_fx2.HEAVY], key=lambda e: HEAVY_ORDER.index(e["type"]))
    if heavy:
        if ctx is None:
            raise RuntimeError("heavy effects need a context (hits + masks)")
        if any(e["type"] in ("fire", "rim", "bgdark") for e in heavy):
            ctx.mask(f, img)            # mask from the clean frame, before anything is drawn on it
        for e in heavy:
            out = va_fx2.apply(out, e, f - e["frame"], e["len"], fps, f, ctx)
    import va_motion
    h, w = img.shape[:2]
    unit = min(w, h) / 720.0
    # camera moves first, as one transform with motion blur
    mb = ctx.motion_blur if ctx is not None and hasattr(ctx, "motion_blur") else True
    out = va_motion.camera(out, f, effects, motion_blur=mb)
    for e in effects:
        p = f - e["frame"]
        L = e["len"]
        if p < 0 or p >= L:
            continue
        s = e.get("s", 1.0)
        t = e["type"]
        env = va_motion.envelope(p, L, e.get("ease", "punch")) if e.get("ease") else _env(p, L)
        if t in va_motion.GEO and t != "riser":
            continue
        if t == "flash":
            a = min(1.0, s * env * 1.1)
            out = (out.astype(np.float32) * (1 - a) + 255 * a).astype(np.uint8)
        elif t == "blackflash":
            a = min(1.0, s * env)
            out = (out.astype(np.float32) * (1 - a)).astype(np.uint8)
        elif t == "rgb":
            sh = int(round(14 * unit * s * env))
            if sh:
                r = np.roll(out[..., 0], -sh, axis=1)
                b = np.roll(out[..., 2], sh, axis=1)
                out = np.dstack([r, out[..., 1], b])
        elif t == "strobe":
            mode = e.get("mode", "white")
            if p % 2 == 0:
                if mode == "black":
                    out = (out * (1 - 0.9 * s)).astype(np.uint8)
                elif mode == "invert":
                    out = 255 - out
                else:
                    out = (out.astype(np.float32) * (1 - 0.85 * s) + 255 * 0.85 * s).astype(np.uint8)
        elif t == "invert":
            out = 255 - out
        elif t == "bw":
            g = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
            g = np.dstack([g, g, g])
            fade = 1.0 if p < 0.75 * L else max(0.0, (L - p) / (0.25 * L))
            a = min(1.0, s) * fade
            out = (out.astype(np.float32) * (1 - a) + g.astype(np.float32) * a).astype(np.uint8)
        elif t == "riser":          # its camera part is in va_motion; colour split here
            g = va_motion.ease(e.get("ease", "in"), p / max(1, L - 1))
            sh = int(round(10 * unit * s * g))
            if sh:
                out = np.dstack([np.roll(out[..., 0], -sh, axis=1), out[..., 1], np.roll(out[..., 2], sh, axis=1)])
        elif t == "hush":
            g = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
            g3 = np.dstack([g, g, g]).astype(np.float32)
            soft = cv2.GaussianBlur(out, (0, 0), 1.5).astype(np.float32)
            a = min(1.0, s)
            mix = soft * (1 - 0.7 * a) + g3 * 0.7 * a
            out = np.clip(mix * (1 - 0.45 * a), 0, 255).astype(np.uint8)
        elif t == "text":
            import va_text
            out = va_text.draw(out, e, p, L, s, getattr(ctx, "proj", None))
        elif t == "matte":
            import va_trans
            out = va_trans.matte(out, e, p, L, s, getattr(ctx, "proj", None), fps)
        elif t == "liquid":
            import va_trans
            out = va_trans.liquid(out, e, p, L, s, unit)
        elif t == "overlay":
            import va_trans
            out = va_trans.overlay(out, e, p, L, s, fps)
        elif t == "photo":
            out = _photo(out, p, L, s, e.get("mode", "left"), unit)
        elif t == "viewfinder":
            out = _viewfinder(out, p, s, unit)
        elif t == "grid":
            n = 3 if str(e.get("mode", "2")) == "3" else 2
            hh, ww = out.shape[:2]
            small = cv2.resize(out, (ww // n, hh // n), interpolation=cv2.INTER_AREA)
            tile = np.vstack([np.hstack([small] * n)] * n)
            tile = cv2.resize(tile, (ww, hh), interpolation=cv2.INTER_LINEAR)
            gap = max(1, int(round(3 * unit)))
            for k in range(1, n):
                tile[k * hh // n - gap // 2:k * hh // n + gap - gap // 2, :] = 0
                tile[:, k * ww // n - gap // 2:k * ww // n + gap - gap // 2] = 0
            a = min(1.0, s)
            out = (out.astype(np.float32) * (1 - a) + tile.astype(np.float32) * a).astype(np.uint8)
        elif t == "blur":
            acc = out.astype(np.float32)
            n = 6
            for k in range(1, n):
                acc += _warp(out, 1 + 0.025 * k * s * env, 0, 0, 0).astype(np.float32)
            out = (acc / n).astype(np.uint8)
    proj = getattr(ctx, "proj", None)
    if proj and proj.get("grade"):
        import va_grade
        out = va_grade.apply(out, f, proj["grade"])
    return out


def _photo(img, p, L, s, mode, unit):
    """The frame as a printed photo: white border, slight tilt, shadow, over a dark blurred copy."""
    import cv2
    h, w = img.shape[:2]
    pop = min(1.0, (p + 1) / 3.0)                         # pops in over 3 frames
    bg = cv2.GaussianBlur(img, (0, 0), 12 * unit + 1).astype(np.float32) * (1 - 0.55 * min(1.0, s))
    scale = 1.0 - (1.0 - 0.74) * pop
    ang = {"left": -5.0, "right": 5.0}.get(mode, 0.0) * pop
    bw = max(2, int(round(14 * unit)))
    cw, ch = int(w * scale), int(h * scale)
    card = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
    card = cv2.copyMakeBorder(card, bw, bw * 3, bw, bw, cv2.BORDER_CONSTANT, value=(245, 243, 236))
    canvas = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    y0 = (h - card.shape[0]) // 2
    x0 = (w - card.shape[1]) // 2
    ys, xs = max(0, y0), max(0, x0)
    ye, xe = min(h, y0 + card.shape[0]), min(w, x0 + card.shape[1])
    canvas[ys:ye, xs:xe] = card[ys - y0:ye - y0, xs - x0:xe - x0]
    alpha[ys:ye, xs:xe] = 1.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    canvas = cv2.warpAffine(canvas, M, (w, h), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(alpha, M, (w, h), flags=cv2.INTER_LINEAR)
    sh = cv2.GaussianBlur(np.roll(np.roll(alpha, int(6 * unit), 0), int(6 * unit), 1), (0, 0), 8 * unit + 1)
    bg = bg * (1 - 0.6 * sh[..., None])
    out = bg * (1 - alpha[..., None]) + canvas * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _viewfinder(img, p, s, unit):
    """Camera viewfinder: corner brackets, centre cross, thirds, blinking REC dot, soft vignette."""
    import cv2
    h, w = img.shape[:2]
    out = img.copy()
    yy, xx = np.mgrid[0:h, 0:w]
    v = 1 - 0.35 * min(1.0, s) * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2
    out = np.clip(out.astype(np.float32) * v[..., None], 0, 255).astype(np.uint8)
    c = (255, 255, 255)
    t = max(1, int(round(3 * unit)))
    m = int(round(40 * unit))
    L = int(round(70 * unit))
    for (x, y, dx, dy) in ((m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)):
        cv2.line(out, (x, y), (x + dx * L, y), c, t, cv2.LINE_AA)
        cv2.line(out, (x, y), (x, y + dy * L), c, t, cv2.LINE_AA)
    k = int(round(18 * unit))
    cv2.line(out, (w // 2 - k, h // 2), (w // 2 + k, h // 2), c, t, cv2.LINE_AA)
    cv2.line(out, (w // 2, h // 2 - k), (w // 2, h // 2 + k), c, t, cv2.LINE_AA)
    thin = out.copy()
    for k3 in (1, 2):
        cv2.line(thin, (w * k3 // 3, m), (w * k3 // 3, h - m), c, 1, cv2.LINE_AA)
        cv2.line(thin, (m, h * k3 // 3), (w - m, h * k3 // 3), c, 1, cv2.LINE_AA)
    out = cv2.addWeighted(thin, 0.35, out, 0.65, 0)
    if (p // 8) % 2 == 0:
        r = max(3, int(round(10 * unit)))
        cv2.circle(out, (m + L + 3 * r, m + r + t), r, (235, 40, 40), -1, cv2.LINE_AA)
        cv2.putText(out, "REC", (m + L + 5 * r, m + 2 * r + t), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * unit, c, max(1, t - 1), cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------- frame source

class FrameSource:
    """Gives the edit's frames [f0, f1) before effects: either a base video or a cut list."""

    def __init__(self, proj: dict, w: int, h: int):
        self.p = proj
        self.w, self.h = w, h
        self.fps = proj["fps"]

    def frames(self, f0: int, f1: int):
        """Frames with speed ramps applied (cuts never move)."""
        import va_motion
        p = self.p
        vel = [e for e in p.get("effects", []) if e["type"] in ("velocity", "freeze")]
        if not vel:
            yield from self.plain(f0, f1)
            return
        cuts = set(p.get("_base_cuts", ())) | {c["start"] for c in p.get("clips", []) if "start" in c}
        yield from va_motion.remapped(lambda a, b: list(self.plain(a, b)), vel, cuts, f0, f1,
                                      total_frames(p), flow=self.w >= 200)

    def plain(self, f0: int, f1: int):
        p = self.p
        fps = self.fps
        if p.get("base"):
            yield from decode(p["base"], fps, self.w, self.h, start_s=f0 / fps, nframes=f1 - f0)
            return
        pos = 0
        f = f0
        for c in p.get("clips", []):
            c_end = c["until"]
            if c_end <= f:
                pos = c_end
                continue
            if pos >= f1:
                break
            a, b = max(f, pos), min(f1, c_end)
            sp = c.get("speed", 1.0)
            if c.get("ramp"):
                yield from self._ramped(c, pos, c_end, a, b)
            else:
                src_t = c["in"] + (a - pos) / fps * sp
                yield from decode(c["src"], fps, self.w, self.h, start_s=src_t, nframes=b - a, speed=sp)
            f = b
            pos = c_end
        while f < f1:   # past the last clip: black
            f += 1
            yield np.zeros((self.h, self.w, 3), np.uint8)


def _ramp_pos(curve, avg, x, L):
    import va_motion
    return va_motion.ease(curve, x) * L * avg


def _ramped_frames(self, c, pos, c_end, a, b):
    """A clip with a speed curve: it still fills exactly [pos, c_end) on the timeline,
    but plays avg x as much source, fast/slow along the curve (real slow motion from the source)."""
    import va_motion
    fps = self.fps
    L = c_end - pos
    curve = c["ramp"].get("curve", "outin")
    avg = c["ramp"].get("avg", 1.5)
    g = [_ramp_pos(curve, avg, (k - pos) / L, L) for k in range(a, b + 1)]
    lo = max(0, int(math.floor(min(g))) - 1)
    hi = int(math.ceil(max(g))) + 2
    src = list(decode(c["src"], fps, self.w, self.h, start_s=c["in"] + lo / fps, nframes=hi - lo))
    for i in range(b - a):
        gg = g[i]
        v = abs(g[i + 1] - gg)
        if v > 1.6:
            n = int(min(6, math.ceil(v * va_motion.SHUTTER) + 1))
            acc = np.zeros(src[0].shape, np.float32)
            for j in range(n):
                t = gg - v * va_motion.SHUTTER * (1 - (j + 1) / n)
                acc += va_motion.sample(src, lo, t, set(), flow=False).astype(np.float32)
            yield (acc / n).astype(np.uint8)
        else:
            yield va_motion.sample(src, lo, gg, set(), flow=self.w >= 200)


FrameSource._ramped = _ramped_frames


def total_frames(proj):
    if proj.get("base"):
        info = probe(proj["base"])
        return int(round(info.get("video_duration", info["duration"]) * proj["fps"]))
    clips = proj.get("clips", [])
    return clips[-1]["until"] if clips else 0


def render_video_only(proj, f0, f1, out_path, w, h, crf=18, preset="veryfast", ctx=None):
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{w}x{h}", "-r", str(proj["fps"]), "-i", "-",
                            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                            "-an", out_path + ".part.mp4"], stdin=subprocess.PIPE)
    effects = proj.get("effects", [])
    n = 0
    for k, fr in enumerate(FrameSource(proj, w, h).frames(f0, f1)):
        enc.stdin.write(np.ascontiguousarray(apply_effects(fr, f0 + k, effects, proj["fps"], ctx)).tobytes())
        n += 1
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    os.replace(out_path + ".part.mp4", out_path)   # a power cut never leaves a half file under the real name
    return n


def audio_args(proj, f0, f1):
    """ffmpeg input args for the audio that belongs to frames [f0, f1)."""
    fps = proj["fps"]
    if proj.get("music"):
        m = proj["music"]
        return ["-ss", f"{m.get('start', 0.0) + f0 / fps:.6f}", "-t", f"{(f1 - f0) / fps:.6f}", "-i", m["path"]]
    if proj.get("base") and probe(proj["base"])["has_audio"]:
        return ["-ss", f"{f0 / fps:.6f}", "-t", f"{(f1 - f0) / fps:.6f}", "-i", proj["base"]]
    return None


def mux(video_path, proj, f0, f1, out_path):
    aa = audio_args(proj, f0, f1)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", video_path]
    if aa:
        cmd += aa + ["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-c", "copy"]
    cmd += [out_path + ".part.mp4"]
    subprocess.run(cmd, check=True)
    os.replace(out_path + ".part.mp4", out_path)
