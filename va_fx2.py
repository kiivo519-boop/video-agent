"""Heavy effects that need to know where the person is: fire around them, light rays,
soft glow, neon rim, darker background. They pulse on the music's hits.

Person cutout: Google MediaPipe selfie multiclass segmenter (runs on CPU). The model
file is downloaded once to ./models (about 16 MB). Masks are cached per source video,
so the slow part runs once.
"""
from __future__ import annotations

import os
import urllib.request

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")      # quiet MediaPipe start-up logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")
MODEL_NAME = "selfie_multiclass_256x256.tflite"
MODEL_DIRS = [d for d in (os.environ.get("VA_MODELS"), os.path.join(HERE, "models"),
                          os.path.join(os.path.expanduser("~"), ".video-agent", "models")) if d]


def _model_path():
    """The model file, downloaded once into the first folder we can write to."""
    for d in MODEL_DIRS:
        if os.path.exists(os.path.join(d, MODEL_NAME)):
            return os.path.join(d, MODEL_NAME)
    for d in MODEL_DIRS:
        path = os.path.join(d, MODEL_NAME)
        try:
            os.makedirs(d, exist_ok=True)
            print("Downloading the person cutout model (16 MB, once)...", flush=True)
            urllib.request.urlretrieve(MODEL_URL, path + ".part")
            os.replace(path + ".part", path)
            return path
        except OSError:
            continue
    raise RuntimeError("Could not save the person cutout model; set VA_MODELS to a folder you can write to")
MASK_RES = 256

HEAVY = {
    "fire": (60, "flames rising from the person's outline, behind them; flare on hits"),
    "rays": (30, "light rays streaming from the bright parts of the frame"),
    "glow": (30, "soft dreamy light: bright parts bloom"),
    "rim": (20, "neon outline around the person"),
    "bgdark": (60, "background darker and softer so the person pops"),
}

_seg = None


def _segmenter():
    global _seg
    if _seg is None:
        import mediapipe as mp  # noqa: F401
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        # the model goes in as bytes: MediaPipe can't open paths with non-ASCII letters on Windows
        with open(_model_path(), "rb") as f:
            model = f.read()
        opts = vision.ImageSegmenterOptions(base_options=mpt.BaseOptions(model_asset_buffer=model),
                                            output_confidence_masks=True,
                                            running_mode=vision.RunningMode.IMAGE)
        _seg = vision.ImageSegmenter.create_from_options(opts)
    return _seg


def person_mask(img):
    """0..1 float mask at MASK_RES (person = hair, body, face, clothes, skin)."""
    import cv2
    import mediapipe as mp
    small = cv2.resize(img, (MASK_RES, MASK_RES), interpolation=cv2.INTER_AREA)
    r = _segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
    bg = np.squeeze(r.confidence_masks[0].numpy_view())
    return np.clip(1.0 - bg, 0, 1).astype(np.float32)


class MaskCache:
    """Masks kept on disk by frame content, so any project reusing a frame reuses its mask,
    and a re-render or a power cut costs nothing."""

    def __init__(self, cache_dir):
        self.path = os.path.join(cache_dir, "masks")
        os.makedirs(self.path, exist_ok=True)
        self.mem = {}

    def get(self, f, img):
        import cv2
        import hashlib
        if f in self.mem and self.mem[f][0] is img:
            return self.mem[f][1]
        tiny = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
        key = hashlib.sha1(tiny.tobytes()).hexdigest()[:16]
        self.last_key = key
        p = os.path.join(self.path, key + ".npy")
        if os.path.exists(p):
            m = np.load(p).astype(np.float32) / 255
        else:
            m = person_mask(img)
            tmp = os.path.join(self.path, key + ".tmp.npy")
            np.save(tmp, (m * 255).astype(np.uint8))
            os.replace(tmp, p)
        self.mem[f] = (img, m)
        if len(self.mem) > 64:
            self.mem.pop(next(iter(self.mem)))
        return m


class Ctx:
    """What heavy effects need besides the frame: hit pulses and person masks."""

    def __init__(self, events, cache_dir, fps, proj=None, raw_masks=False):
        self.fps = fps
        self.proj = proj
        self.sections = (proj or {}).get("sections") if (proj or {}).get("section_levels", True) else None
        self.masks = MaskCache(cache_dir)
        self.motion_blur = (proj or {}).get("motion_blur", True)
        self.track = None
        if proj is not None and not raw_masks:
            import va_track
            self.track = va_track.MaskTrack(proj, cache_dir, self.masks)
        self.lists = {}
        kick = [(e["frame"], min(1.0, e["s"])) for e in events if e["kind"] == "kick" and e["s"] >= 0.4]
        acc = [(e["frame"], 1.0) for e in events if e["kind"] in ("accent", "drop")]
        snare = [(e["frame"], min(1.0, e["s"])) for e in events if e["kind"] == "snare" and e["s"] >= 0.5]
        self.lists = {"kick": kick, "accent": acc, "snare": snare,
                      "strong": acc + [(f, 0.6 * v) for f, v in kick]}

    def pulse(self, kind, f, decay=3.5):
        best = 0.0
        for hf, v in self.lists.get(kind, ()):
            d = f - hf
            if 0 <= d < 14:
                best = max(best, v * float(np.exp(-d / decay)))
        return best

    def mask(self, f, img):
        if self.track is not None:
            return self.track.mask(f)
        return self.masks.get(f, img)

    def level(self, f):
        """Strength of effects at frame f from the song part (1 when there are no sections)."""
        if not self.sections:
            return 1.0
        import va_sections
        return va_sections.level(self.sections, f)

    def gate(self, f):
        """0..1: how much to trust the person mask here (1 when the track is off)."""
        return 1.0 if self.track is None else self.track.gate(f)


# ----------------------------------------------------------------------------- helpers

def _noise_tex(seed, w, h):
    import cv2
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for cells in (6, 12, 24, 48):
        g = rng.random((max(2, cells * h // (2 * max(w, 1))) + 2, cells + 2)).astype(np.float32)
        acc += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.55
    acc /= tot
    return (acc - acc.min()) / (acc.max() - acc.min() + 1e-6)


_TEX = {}


def _fire_noise(w, h, t):
    """Turbulent field scrolling upward; t in seconds."""
    key = (w, h)
    if key not in _TEX:
        _TEX[key] = (_noise_tex(3, w, h * 2), _noise_tex(9, w, h * 2))
    a, b = _TEX[key]
    H2 = a.shape[0]
    o1 = int(t * h * 1.1) % H2
    o2 = int(t * h * 0.7) % H2
    na = np.roll(a, -o1, axis=0)[:h]
    nb = np.roll(b, -o2, axis=0)[:h]
    # sideways wobble
    sx = int(6 * np.sin(t * 7.0))
    return np.roll(0.6 * na + 0.4 * nb, sx, axis=1)


def _fire_palette():
    xs = np.array([0.0, 0.25, 0.45, 0.65, 0.85, 1.0])
    cols = np.array([[0, 0, 0], [120, 10, 0], [230, 60, 0], [255, 140, 10], [255, 220, 90], [255, 255, 230]], np.float32)
    lut = np.zeros((256, 3), np.float32)
    for c in range(3):
        lut[:, c] = np.interp(np.linspace(0, 1, 256), xs, cols[:, c])
    return lut


PAL = _fire_palette()


def _screen(base, add):
    b = base.astype(np.float32) / 255
    a = np.clip(add, 0, 255).astype(np.float32) / 255
    return ((1 - (1 - b) * (1 - a)) * 255).astype(np.uint8)


def _mask_full(m, w, h):
    import cv2
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


# ----------------------------------------------------------------------------- effects

def fire(img, m, t, amount, height=1.0):
    """amount 0..2: flame strength; height: how far flames climb (1 = about a third of the frame)."""
    import cv2
    h, w = img.shape[:2]
    sw, sh = w // 2, h // 2
    ms = cv2.resize(m, (sw, sh))
    if ms.max() < 0.2:
        return img
    # flames start at the outline and climb: spread the mask upward with a one-sided kernel
    L = max(3, int(sh * 0.33 * height * (0.7 + 0.5 * min(amount, 1.5))))
    k = np.zeros((2 * L + 1, 1), np.float32)
    k[L:, 0] = np.exp(-np.linspace(0, 3.2, L + 1))        # rows below -> push value up
    k /= k.max()
    up = cv2.filter2D(ms, -1, k, borderType=cv2.BORDER_CONSTANT)
    up = cv2.GaussianBlur(up, (0, 0), sigmaX=sw / 90 + 1)
    up = np.clip(up / (up.max() + 1e-6), 0, 1)
    n = _fire_noise(sw, sh, t)
    edge = np.clip(up - 0.85 * ms, 0, 1)                    # strongest just outside the body
    # tongues: the field thins out the higher it goes, noise cuts it into flames
    F = edge * (0.15 + 1.9 * n ** 2.2) * (0.6 + 0.7 * amount)
    F = np.clip(F * 1.35 - 0.12 - 0.25 * (1 - up), 0, 1)
    F = cv2.GaussianBlur(F, (0, 0), 1.2)
    col = PAL[(F * 255).astype(np.uint8)]
    col = cv2.resize(col, (w, h), interpolation=cv2.INTER_LINEAR)
    mf = _mask_full(m, w, h)[..., None]
    behind = col * (1 - 0.92 * mf)                          # flames go behind the person
    out = _screen(img, behind * min(1.0, 0.65 + 0.35 * amount))
    # warm light the flames throw on the person's edges
    glow = cv2.GaussianBlur(col, (0, 0), sigmaX=w / 40)
    out = _screen(out, glow * 0.55 * min(1.0, amount))
    return out


def rays(img, t_amount, center=None, color=(255, 236, 200), length=1.0):
    """Light rays streaming out from the bright parts toward the viewer."""
    import cv2
    h, w = img.shape[:2]
    sw, sh = w // 3, h // 3
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    luma = small.mean(2)
    thr = max(60.0, np.percentile(luma, 85))
    bright = np.clip((luma - thr) / (255 - thr + 1e-6), 0, 1)
    if bright.max() <= 0:
        return img
    if center is None:
        ys, xs = np.mgrid[0:sh, 0:sw]
        wsum = bright.sum() + 1e-6
        cx, cy = float((bright * xs).sum() / wsum), float((bright * ys).sum() / wsum)
        cy = min(cy, sh * 0.45)                              # rays from above look best
    else:
        cx, cy = center[0] * sw, center[1] * sh
    acc = np.zeros_like(bright)
    steps = 16
    for i in range(steps):
        z = 1 + 0.045 * i * length
        M = cv2.getRotationMatrix2D((cx, cy), 0, z)
        acc += cv2.warpAffine(bright, M, (sw, sh), flags=cv2.INTER_LINEAR) * (0.93 ** i)
    acc /= steps * 0.22
    acc = cv2.GaussianBlur(acc, (0, 0), 1.5)
    col = np.clip(acc, 0, 1.5)[..., None] * np.array(color, np.float32)
    col = cv2.resize(col, (w, h), interpolation=cv2.INTER_LINEAR)
    return _screen(img, col * t_amount)


def glow(img, amount, tint=(255, 220, 190)):
    """Soft light: bright parts bloom, the whole frame gets a dreamy haze."""
    import cv2
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    luma = f.mean(2, keepdims=True)
    bright = np.clip((luma - 80) / 140, 0, 1) * f
    b1 = cv2.GaussianBlur(bright, (0, 0), w / 60)
    b2 = cv2.GaussianBlur(bright, (0, 0), w / 18)
    t = np.array(tint, np.float32) / 255
    add = (1.6 * b1 + 1.4 * b2) * t * amount
    haze = cv2.GaussianBlur(f, (0, 0), w / 100)
    mix = f * (1 - 0.4 * min(amount, 1)) + haze * 0.4 * min(amount, 1) * 1.1
    return _screen(np.clip(mix, 0, 255).astype(np.uint8), add)


def rim(img, m, amount, color=(255, 60, 40)):
    import cv2
    h, w = img.shape[:2]
    mf = _mask_full(m, w, h)
    k = max(3, w // 90) | 1
    dil = cv2.dilate(mf, np.ones((k, k), np.uint8))
    edge = np.clip(dil - mf, 0, 1)
    edge = cv2.GaussianBlur(edge, (0, 0), w / 300 + 0.8) * 2.2
    soft = cv2.GaussianBlur(edge, (0, 0), w / 50) * 1.5
    col = np.clip(edge + soft, 0, 1.5)[..., None] * np.array(color, np.float32)
    return _screen(img, col * amount)


def bgdark(img, m, amount):
    import cv2
    h, w = img.shape[:2]
    mf = cv2.GaussianBlur(_mask_full(m, w, h), (0, 0), w / 200 + 0.5)[..., None]
    f = img.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), w / 160)
    g = blur.mean(2, keepdims=True)
    bg = (blur * 0.5 + g * 0.5) * 0.45
    a = min(1.0, amount)
    out = f * mf + (f * (1 - a) + bg * a) * (1 - mf)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply(img, e, p, L, fps, f, ctx):
    """One heavy effect e at local frame p of L. ctx gives the mask and hit pulses."""
    s = e.get("s", 1.0)
    # fade in over 3 frames and out over the last 6 unless it is a short burst
    fade = 1.0
    if L > 12:
        fade = min(1.0, (p + 1) / 3, (L - p) / 6)
    pulse = ctx.pulse(e.get("pulse"), f) if e.get("pulse") else 0.0
    amt = s * fade * (e.get("base", 0.55) + e.get("boost", 0.9) * pulse)
    if amt <= 0.01:
        return img
    t = f / fps
    typ = e["type"]
    if typ in ("fire", "rim", "bgdark"):
        amt *= ctx.gate(f)          # no person / unreliable mask: the effect fades out instead of spilling
        if amt <= 0.01:
            return img
        m = ctx.mask(f, img)
        if typ == "fire":
            return fire(img, m, t, amt, e.get("height", 1.0) * (0.85 + 0.4 * pulse))
        if typ == "rim":
            return rim(img, m, min(1.5, amt), tuple(e.get("color", (255, 60, 40))))
        return bgdark(img, m, min(1.0, amt))
    if typ == "rays":
        return rays(img, min(1.6, amt), length=e.get("length", 1.0))
    if typ == "glow":
        return glow(img, min(1.5, amt))
    return img
