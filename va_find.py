"""Find shots in the user's footage by what they show.

    index FOLDER_OR_FILES   look at every clip once (2 frames a second), remember what each frame shows
    find "a man walks toward the camera"   best matching shots, with --in times and a contact sheet

What is remembered for each frame: brightness, colour, how much it moves, how sharp it is,
how big the person is (MediaPipe cutout, if installed), and a CLIP picture embedding
(if onnxruntime is installed), so a text description can be matched to it.
Without CLIP, find still filters by person, motion, brightness and colour, and draws a contact
sheet so the agent can look and choose.

CLIP model: ViT-B/32 (OpenAI), ONNX export by Xenova on Hugging Face, about 150 MB, downloaded
once. CLIP understands English: write the description in English.
"""
from __future__ import annotations

import json
import os
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_VERSION = 2
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mts", ".m2ts", ".wmv", ".flv", ".3gp")

CLIP_BASE = os.environ.get("VA_CLIP_URL", "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/")
CLIP_FILES = {"text": "onnx/text_model_quantized.onnx", "vision": "onnx/vision_model_quantized.onnx",
              "tok": "tokenizer.json"}
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
HUES = [("red", 0), ("orange", 15), ("yellow", 30), ("green", 60), ("cyan", 90), ("blue", 120),
        ("purple", 140), ("pink", 165), ("red", 180)]


# ----------------------------------------------------------------------------- CLIP (optional)

def _model_dirs():
    return [d for d in (os.environ.get("VA_MODELS"), os.path.join(HERE, "models"),
                        os.path.join(os.path.expanduser("~"), ".video-agent", "models")) if d]


def clip_status():
    """'' when CLIP can run, otherwise the reason (missing library)."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return "onnxruntime is not installed (pip install onnxruntime)"
    return ""


def _clip_dir(download=True):
    for d in _model_dirs():
        c = os.path.join(d, "clip-vit-b32")
        if all(os.path.exists(os.path.join(c, os.path.basename(f))) for f in CLIP_FILES.values()):
            return c
    if not download:
        return None
    last = None
    for d in _model_dirs():
        c = os.path.join(d, "clip-vit-b32")
        try:
            os.makedirs(c, exist_ok=True)
            for f in CLIP_FILES.values():
                dst = os.path.join(c, os.path.basename(f))
                if os.path.exists(dst):
                    continue
                print(f"Downloading CLIP {os.path.basename(f)} (once)...", flush=True)
                req = urllib.request.Request(CLIP_BASE + f, headers={"User-Agent": "video-agent"})
                with urllib.request.urlopen(req, timeout=60) as r, open(dst + ".part", "wb") as out:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        out.write(b)
                os.replace(dst + ".part", dst)
            return c
        except OSError as e:
            last = e
            continue
    raise RuntimeError(f"Could not download the CLIP model ({last}). Put the three files "
                       f"{', '.join(os.path.basename(f) for f in CLIP_FILES.values())} into "
                       f"{os.path.join(_model_dirs()[-1], 'clip-vit-b32')} by hand, or set VA_CLIP_URL.")


class Clip:
    def __init__(self, model_dir=None):
        import onnxruntime as ort
        d = model_dir or _clip_dir()
        so = ort.SessionOptions()
        so.log_severity_level = 3
        prov = ["CPUExecutionProvider"]
        def load(name):            # bytes, so a path with non-ASCII letters can't trip the runtime
            with open(os.path.join(d, os.path.basename(CLIP_FILES[name])), "rb") as f:
                return ort.InferenceSession(f.read(), so, providers=prov)
        self.vis = load("vision")
        self.txt = load("text")
        self.tok = ClipTokenizer(os.path.join(d, os.path.basename(CLIP_FILES["tok"])))
        self.eot = self.tok.eos
        self.size = 224
        shp = self.vis.get_inputs()[0].shape
        if isinstance(shp[-1], int):
            self.size = shp[-1]

    @staticmethod
    def _pick(outputs, names, want):
        for n, o in zip(names, outputs):
            if n == want:
                return o
        for o in outputs:               # projected embedding: 2-D (batch, dim)
            if o.ndim == 2:
                return o
        return outputs[0]

    def _prep(self, img):
        import cv2
        h, w = img.shape[:2]
        s = self.size / min(h, w)
        r = cv2.resize(img, (max(self.size, round(w * s)), max(self.size, round(h * s))), interpolation=cv2.INTER_CUBIC)
        y0 = (r.shape[0] - self.size) // 2
        x0 = (r.shape[1] - self.size) // 2
        r = r[y0:y0 + self.size, x0:x0 + self.size].astype(np.float32) / 255.0
        r = (r - CLIP_MEAN) / CLIP_STD
        return r.transpose(2, 0, 1)

    def images(self, imgs, batch=16):
        out = []
        name = self.vis.get_inputs()[0].name
        onames = [o.name for o in self.vis.get_outputs()]
        for i in range(0, len(imgs), batch):
            x = np.stack([self._prep(im) for im in imgs[i:i + batch]]).astype(np.float32)
            e = self._pick(self.vis.run(None, {name: x}), onames, "image_embeds")
            out.append(e)
        e = np.concatenate(out).astype(np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)

    def text(self, s):
        ids = self.tok.encode(s)
        n = len(ids)
        ids = ids + [self.eot] * (77 - n)
        feed = {}
        for inp in self.txt.get_inputs():
            if "mask" in inp.name:
                feed[inp.name] = np.array([[1] * n + [0] * (77 - n)], np.int64)
            else:
                feed[inp.name] = np.array([ids], np.int64)
        onames = [o.name for o in self.txt.get_outputs()]
        e = self._pick(self.txt.run(None, feed), onames, "text_embeds")[0].astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-8)


# ----------------------------------------------------------------------------- CLIP tokenizer
# The CLIP byte-level BPE tokenizer, read from the model's tokenizer.json, so no extra library is
# needed (the "tokenizers" package changed its API between versions).

def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class ClipTokenizer:
    PAT = None

    def __init__(self, path):
        import re
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        model = j["model"]
        self.vocab = model["vocab"]
        merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.suffix = model.get("end_of_word_suffix") or "</w>"
        self.byte_enc = _bytes_to_unicode()
        self.cache = {}
        self.bos = self.vocab.get("<|startoftext|>", 49406)
        self.eos = self.vocab.get("<|endoftext|>", 49407)
        self.pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|[^\s\w]+|_", re.IGNORECASE)

    def _bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = list(token[:-1]) + [token[-1] + self.suffix]
        while len(word) > 1:
            pairs = [(self.ranks.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(word, word[1:]))]
            r, i = min(pairs)
            if r == 1 << 30:
                break
            a, b = word[i], word[i + 1]
            out, k = [], 0
            while k < len(word):
                if k < len(word) - 1 and word[k] == a and word[k + 1] == b:
                    out.append(a + b)
                    k += 2
                else:
                    out.append(word[k])
                    k += 1
            word = out
        self.cache[token] = word
        return word

    def encode(self, text, length=77):
        import html as _html
        text = " ".join(_html.unescape(text).split()).lower()
        ids = [self.bos]
        for t in self.pat.findall(text):
            t = "".join(self.byte_enc[b] for b in t.encode("utf-8"))
            for piece in self._bpe(t):
                if piece in self.vocab:
                    ids.append(self.vocab[piece])
        ids = ids[:length - 1] + [self.eos]
        return ids


# ----------------------------------------------------------------------------- indexing

def list_videos(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    if f.lower().endswith(VIDEO_EXT + IMAGE_EXT) and not f.startswith("."):
                        out.append(os.path.join(root, f))
        elif os.path.isfile(p):
            out.append(p)
    return [os.path.abspath(p) for p in out]


def _hue_name(hsv):
    sat = hsv[..., 1] > 90
    bright = hsv[..., 2] > 60
    m = sat & bright
    if m.mean() < 0.08:
        return "neutral"
    h = hsv[..., 0][m]
    hist = np.bincount(h.astype(int), minlength=181)
    peak = int(np.argmax(np.convolve(hist, np.ones(11), mode="same")))
    return min(HUES, key=lambda x: abs(x[1] - peak))[0]


def index_video(path, cache_dir, sample_fps=2.0, use_clip=True, use_person=True, clip=None, log=print):
    """Index one video or picture (cached by file). Returns the index file path."""
    import cv2
    import va_audio
    import va_video
    key = va_audio.file_key(path, sample_fps, INDEX_VERSION)
    os.makedirs(cache_dir, exist_ok=True)
    out = os.path.join(cache_dir, f"idx_{key}.npz")
    if os.path.exists(out):
        with np.load(out, allow_pickle=False) as z:
            has_clip = "clip" in z.files
        if has_clip or not use_clip:
            return out
    if path.lower().endswith(IMAGE_EXT):
        return _index_image(path, out, use_clip, use_person, clip, log)
    info = va_video.probe(path)
    if "width" not in info:
        log(f"  skip (no video): {path}")
        return None
    dur = info.get("video_duration", info["duration"])
    W = 320
    H = max(2, int(round(W * info["height"] / info["width"] / 2)) * 2)
    det_fps = 10.0
    step = max(1, int(round(det_fps / sample_fps)))
    person = None
    person_err = None
    if use_person:
        try:
            import va_fx2
            person = va_fx2.person_mask
            person(np.zeros((64, 64, 3), np.uint8))          # fail now, loudly, not frame by frame
        except Exception as e:
            person_err = f"{type(e).__name__}: {e}"
            person = None
            log(f"  WARNING: person cutout does not work ({person_err[:200]}). --person filters will be off.")
    rows, frames, thumbs, stats = [], [], [], []
    prev = prev_hist = None
    diffs = []
    for i, fr in enumerate(va_video.decode(path, det_fps, W, H, fit="pad")):
        g = va_video.thumb_gray(fr)
        hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        d = float(np.abs(g - prev).mean()) if prev is not None else 0.0
        hd = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)) if prev_hist is not None else 0.0
        stats.append({"frame": i, "diff": d if i else 255.0, "hist": hd if i else 1.0,
                      "luma": float(g.mean()) / 255})
        prev, prev_hist = g, hist
        diffs.append(d)
        if i % step:
            continue
        t = i / det_fps
        gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        row = {"t": round(t, 2), "i": i, "luma": float(gray.mean() / 255),
               "sat": float(hsv[..., 1].mean() / 255), "hue": _hue_name(hsv),
               "sharp": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
               "motion": float(np.median(diffs[-step:]))}
        if person is not None:
            try:
                m = person(fr)
                area = float((m > 0.5).mean())
                ys, xs = np.nonzero(m > 0.5)
                row["person"] = round(area, 3)
                row["px"] = round(float(xs.mean() / m.shape[1]), 2) if area > 0.01 else -1.0
                row["py"] = round(float(ys.mean() / m.shape[0]), 2) if area > 0.01 else -1.0
            except Exception as e:
                person_err = f"{type(e).__name__}: {e}"
                log(f"  WARNING: person cutout stopped working ({person_err[:200]}). --person filters will be off.")
                person = None
        rows.append(row)
        if use_clip:
            frames.append(fr.copy())
        tw = 192
        th = max(2, int(round(tw * H / W)))
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA),
                                                    cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        thumbs.append(jpg.tobytes())
    # shots: the same cut finder that reads finished edits (picture change that is not just brightness)
    cuts, _ = va_video.detect_cuts(stats)
    cut_frames = [c["frame"] for c in cuts]
    shot_starts = [0.0] + [round(c / det_fps, 2) for c in cut_frames]
    for r in rows:
        r["shot"] = int(np.searchsorted(cut_frames, r.pop("i"), side="right"))
    if person is None:
        for r in rows:
            r.pop("person", None)
    shot_ends = shot_starts[1:] + [dur]
    data = {"meta": np.frombuffer(json.dumps({
        "src": path, "duration": dur, "fps": info.get("fps", 30.0), "sample_fps": sample_fps,
        "shots": [[a, b] for a, b in zip(shot_starts, shot_ends)], "rows": rows,
        "person_ok": person is not None, "person_error": person_err,
        "version": INDEX_VERSION}, ensure_ascii=True).encode(), np.uint8)}
    lens = np.array([len(b) for b in thumbs], np.int64)
    data["thumb_len"] = lens
    data["thumbs"] = np.frombuffer(b"".join(thumbs), np.uint8) if thumbs else np.zeros(0, np.uint8)
    if use_clip and frames:
        clip = clip or Clip()
        data["clip"] = clip.images(frames).astype(np.float16)
    np.savez_compressed(out + ".tmp.npz", **data)
    os.replace(out + ".tmp.npz", out)
    return out


def _index_image(path, out, use_clip, use_person, clip, log):
    """A picture (asset, still, screenshot): one row, one 'shot'."""
    import cv2
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        log(f"  skip (can't read): {path}")
        return None
    h0, w0 = bgr.shape[:2]
    W = 320
    H = max(2, int(round(W * h0 / w0)))
    fr = cv2.cvtColor(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
    row = {"t": 0.0, "shot": 0, "luma": float(gray.mean() / 255), "sat": float(hsv[..., 1].mean() / 255),
           "hue": _hue_name(hsv), "sharp": float(cv2.Laplacian(gray, cv2.CV_32F).var()), "motion": 0.0}
    person_ok, err = False, None
    if use_person:
        try:
            import va_fx2
            m = va_fx2.person_mask(fr)
            row["person"] = round(float((m > 0.5).mean()), 3)
            person_ok = True
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(fr, (192, max(2, int(round(192 * H / W))))),
                                                cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    data = {"meta": np.frombuffer(json.dumps({
        "src": path, "duration": 0.0, "fps": 0, "sample_fps": 0, "image": True, "size": [w0, h0],
        "shots": [[0.0, 0.0]], "rows": [row], "person_ok": person_ok, "person_error": err,
        "version": INDEX_VERSION}, ensure_ascii=True).encode(), np.uint8),
        "thumb_len": np.array([len(jpg)], np.int64), "thumbs": np.frombuffer(jpg.tobytes(), np.uint8)}
    if use_clip:
        clip = clip or Clip()
        data["clip"] = clip.images([fr]).astype(np.float16)
    np.savez_compressed(out + ".tmp.npz", **data)
    os.replace(out + ".tmp.npz", out)
    return out


def load_index(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta"]).decode())
        lens = z["thumb_len"]
        buf = z["thumbs"].tobytes()
        offs = np.concatenate([[0], np.cumsum(lens)])
        meta["thumbs"] = [buf[offs[i]:offs[i + 1]] for i in range(len(lens))]
        meta["clip"] = z["clip"].astype(np.float32) if "clip" in z.files else None
    meta["_file"] = path
    return meta


def all_indexes(cache_dir):
    if not os.path.isdir(cache_dir):
        return []
    out = []
    for f in sorted(os.listdir(cache_dir)):
        if f.startswith("idx_") and f.endswith(".npz") and ".tmp" not in f:
            out.append(load_index(os.path.join(cache_dir, f)))
    # newest index per source wins (a re-index after the file changed)
    by_src = {}
    for m in out:
        by_src[m["src"]] = m
    return list(by_src.values())


# ----------------------------------------------------------------------------- search

def is_blank(r):
    """Black or empty frames (fades, loading screens, title cards on black)."""
    return r["luma"] < 0.05 or (r["sharp"] < 8 and r["sat"] < 0.08)


def _keep(r, f):
    if not f.get("blank") and is_blank(r):
        return False
    p = r.get("person")
    want = f.get("person")
    if want and p is not None:            # no cutout data for this file: the caller warns about it
        if want == "none" and p > 0.02:
            return False
        if want == "any" and p <= 0.02:
            return False
        if want == "close" and p < 0.25:
            return False
        if want == "wide" and not (0.02 < p < 0.12):
            return False
    if f.get("motion") == "low" and r["motion"] > 6:
        return False
    if f.get("motion") == "high" and r["motion"] < 10:
        return False
    if f.get("bright") == "dark" and r["luma"] > 0.3:
        return False
    if f.get("bright") == "light" and r["luma"] < 0.55:
        return False
    if f.get("color") and r["hue"] != f["color"]:
        return False
    return True


def search(indexes, query=None, near=None, filters=None, top=12, min_len=0.0, clip=None):
    """Best frame per shot. Score = CLIP similarity (text or picture) when there is one."""
    filters = filters or {}
    q = None
    if query or near is not None:
        if clip is None:
            raise RuntimeError("no CLIP")
        q = clip.text(query) if query else clip.images([near])[0]
    cands = []
    for m in indexes:
        emb = m["clip"]
        for i, r in enumerate(m["rows"]):
            s0, s1 = m["shots"][r["shot"]]
            if (not m.get("image") and s1 - s0 < min_len) or not _keep(r, filters):
                continue
            score = float(emb[i] @ q) if (q is not None and emb is not None) else None
            cands.append((m, i, r, score))
    if q is not None:
        cands = [c for c in cands if c[3] is not None]
        cands.sort(key=lambda c: -c[3])
    else:
        # no description: steady, sharp frames first (they read best on a sheet)
        cands.sort(key=lambda c: (-c[2]["sharp"] / (1 + c[2]["motion"])))
    seen, best = set(), []
    for c in cands:
        k = (c[0]["src"], c[2]["shot"])
        if k in seen:
            continue
        seen.add(k)
        best.append(c)
        if len(best) >= top:
            break
    if q is None:
        best.sort(key=lambda c: (c[0]["src"], c[2]["t"]))
    return best


def describe(r):
    bits = []
    p = r.get("person")
    if p is not None:
        bits.append("no person" if p <= 0.02 else ("close-up person" if p >= 0.25 else
                                                    ("small person" if p < 0.12 else "person")))
    bits.append("moving" if r["motion"] >= 10 else ("still" if r["motion"] <= 3 else "some motion"))
    bits.append("dark" if r["luma"] < 0.3 else ("bright" if r["luma"] > 0.6 else "mid"))
    if r["hue"] != "neutral":
        bits.append(r["hue"])
    return ", ".join(bits)


def sheet(results, path, cols=4):
    """Contact sheet: each result's frame with #, file, time and score."""
    import cv2
    if not results:
        return None
    tiles = []
    for k, (m, i, r, score) in enumerate(results, 1):
        img = cv2.imdecode(np.frombuffer(m["thumbs"][i], np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (240, int(round(240 * img.shape[0] / img.shape[1]))))
        bar = np.full((36, 240, 3), 20, np.uint8)
        name = os.path.basename(m["src"])
        name = name if len(name) <= 22 else name[:20] + ".."
        cv2.putText(bar, f"#{k} {r['t']:.1f}s" + (f"  {score:.2f}" if score is not None else ""),
                    (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, "".join(ch if ord(ch) < 128 else "?" for ch in name), (6, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (190, 190, 190), 1, cv2.LINE_AA)
        tiles.append(np.vstack([img, bar]))
    th = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((th - t.shape[0], 240, 3), np.uint8)]) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    out = np.vstack(rows)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".png", out)
    with open(path, "wb") as f:            # imwrite can't take non-ASCII paths on Windows
        f.write(buf.tobytes())
    return path
