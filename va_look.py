"""Pictures and text a model can read to check an edit: a strip of frames around a
moment with the sound drawn under each frame, and a whole-timeline overview."""
from __future__ import annotations

import numpy as np

import va_audio
import va_video

COL = {  # BGR for cv2
    "kick": (60, 60, 255), "snare": (40, 210, 255), "hat": (255, 170, 60),
    "accent": (255, 80, 255), "drop": (0, 255, 255), "onset": (200, 200, 200), "beat": (120, 255, 120),
}


def _txt(img, s, x, y, scale=0.4, col=(255, 255, 255), th=1):
    import cv2
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def strip(proj, events, center, before, after, tile_w, out_png, wav_path=None, mark_ids=None, ctx=None):
    """Render frames [center-before, center+after] with effects, draw them in rows with
    a sound lane under every frame. Returns (text_summary, per_frame_rows)."""
    import cv2
    fps = proj["fps"]
    W, H = proj["size"]
    tw = int(tile_w) // 2 * 2
    th = max(2, int(round(tw * H / W)) // 2 * 2)
    total = va_video.total_frames(proj)
    f0 = max(0, center - before)
    f1 = min(total, center + after + 1)
    frames = [va_video.apply_effects(fr, f0 + k, proj.get("effects", []), fps, ctx)
              for k, fr in enumerate(va_video.FrameSource(proj, tw, th).frames(f0, f1))]
    n = len(frames)
    # sound for this span
    src, start = audio_source(proj)
    env = va_audio.envelopes(src, start + f0 / fps, n / fps) if src else None
    if wav_path and src:
        import subprocess
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start + f0 / fps:.6f}", "-t", f"{n / fps:.6f}",
                        "-i", src, "-vn", "-ac", "1", "-ar", "22050", wav_path], check=True)
    per_row = 8 if tw >= 200 else 12
    rows = (n + per_row - 1) // per_row
    lane = 46
    lab = 16
    cell_h = th + lane + lab
    img = np.full((rows * cell_h + 4, per_row * (tw + 2) + 2, 3), 24, np.uint8)
    prev = None
    rows_out = []
    ev_by_frame = {}
    for e in events:
        if e["kind"] in ("onset", "beat"):
            continue
        ev_by_frame.setdefault(e["frame"], []).append(e)
    for k, fr in enumerate(frames):
        f = f0 + k
        r, c = divmod(k, per_row)
        x, y = 2 + c * (tw + 2), 2 + r * cell_h
        bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
        img[y + lab:y + lab + th, x:x + tw] = bgr
        g = va_video.thumb_gray(fr)
        diff = 255.0 if prev is None else float(np.abs(g - prev).mean())
        prev = g
        luma = float(g.mean()) / 255
        same = diff < 1.5
        _txt(img, f"f{f} {f / fps:.3f}s" + (" =" if same else ""), x + 2, y + 12, 0.36,
             (150, 150, 150) if same else (255, 255, 255))
        if f in proj.get("_base_cuts", ()):
            cv2.line(img, (x - 1, y + lab), (x - 1, y + lab + th), (255, 255, 255), 3)
        if f == center:
            cv2.rectangle(img, (x - 1, y + lab - 1), (x + tw, y + lab + th), (0, 0, 255), 2)
        # sound lane: three bands, max of envelope inside this frame's time span
        hits_here = ev_by_frame.get(f, [])
        ly = y + lab + th
        if env is not None:
            a = int(k / fps / va_audio.HOP * va_audio.SR)
            b = max(a + 1, int((k + 1) / fps / va_audio.HOP * va_audio.SR))
            bw = (tw - 8) // 3
            for bi, band in enumerate(("kick", "snare", "hat")):
                v = float(np.max(env[band][a:b])) if a < len(env[band]) else 0.0
                bh = int(min(1.0, v) * (lane - 8))
                bx = x + 2 + bi * (bw + 2)
                cv2.rectangle(img, (bx, ly + lane - 2 - bh), (bx + bw, ly + lane - 2), COL[band], -1)
        for j, e in enumerate(hits_here):
            # where inside the frame the hit falls (0 = frame start)
            pos = e["t"] * fps - f + 0.5
            hx = x + int(np.clip(pos, 0, 1) * (tw - 1))
            cv2.line(img, (hx, y + lab), (hx, ly + lane - 1), COL.get(e["kind"], (255, 255, 255)), 2)
            _txt(img, e["kind"][:5], x + 2, ly + 12 + 11 * j, 0.34, COL.get(e["kind"], (255, 255, 255)))
        act = [e["id"] for e in proj.get("effects", []) if 0 <= f - e["frame"] < e["len"]]
        cut = [c_["id"] for c_ in proj.get("clips", []) if c_["start"] == f] if proj.get("clips") else []
        if f in proj.get("_base_cuts", ()):
            cut.append("cut")
        rows_out.append({"frame": f, "t": round(f / fps, 3), "luma": round(luma, 3), "change": round(diff, 1),
                         "hits": [f'{e["kind"]}({e["s"]:.2f})' for e in hits_here],
                         "fx": act, "cut_in": cut})
    va_video.imwrite(out_png, img)
    return rows_out


def audio_source(proj):
    if proj.get("music"):
        return proj["music"]["path"], float(proj["music"].get("start", 0.0))
    if proj.get("base"):
        return proj["base"], 0.0
    return None, 0.0


SEC_COL = {"intro": (90, 60, 40), "verse": (110, 90, 40), "build": (40, 110, 200), "drop": (40, 40, 200),
           "break": (90, 90, 90), "outro": (120, 60, 110)}


def overview(proj, events, out_png, f0, f1, cuts=(), fx=(), px_per_frame=None, intensity=None):
    """Spectrogram of [f0, f1) with hits, planned cuts and effects drawn on it."""
    import cv2
    fps = proj["fps"]
    n = f1 - f0
    ppf = px_per_frame or max(1, min(4, 2400 // max(1, n)))
    Wd = n * ppf
    src, start = audio_source(proj)
    Hs = 128
    img = np.full((Hs + 120, Wd + 40, 3), 20, np.uint8)
    if src:
        env = va_audio.envelopes(src, start + f0 / fps, n / fps)
        mel = env["mel_db"]
        m = ((mel - mel.min()) / (mel.max() - mel.min() + 1e-6) * 255).astype(np.uint8)[::-1]
        m = cv2.resize(m, (Wd, Hs), interpolation=cv2.INTER_AREA)
        img[10:10 + Hs, 20:20 + Wd] = cv2.applyColorMap(m, cv2.COLORMAP_MAGMA)
        rms = env["rms"]
        rr = cv2.resize((rms / (rms.max() + 1e-9)).astype(np.float32)[None, :], (Wd, 1))[0]
        for x in range(Wd):
            cv2.line(img, (20 + x, Hs + 50), (20 + x, Hs + 50 - int(rr[x] * 30)), (90, 90, 90), 1)
    for e in events:
        if not (f0 <= e["frame"] < f1):
            continue
        k = e["kind"]
        if k in ("onset", "beat", "hat", "snare"):
            continue
        if k == "kick" and e["s"] < 0.4:
            continue
        x = 20 + int((e["t"] * fps - f0) * ppf)
        y0 = {"kick": Hs - 20, "accent": 10, "drop": 0}.get(k, Hs - 20)
        cv2.line(img, (x, y0 + 10), (x, Hs + 10), COL[k], 2 if k != "kick" else 1)
    for c in cuts:
        x = 20 + (c - f0) * ppf
        cv2.line(img, (x, Hs + 52), (x, Hs + 72), (255, 255, 255), 2)
    for e in fx:
        x = 20 + (e["frame"] - f0) * ppf
        cv2.rectangle(img, (x, Hs + 76), (x + max(2, e["len"] * ppf), Hs + 86), (80, 200, 80), -1)
    step = 1 if n / fps <= 30 else 5
    t = int(np.ceil(f0 / fps))
    while t * fps < f1:
        x = 20 + int((t * fps - f0) * ppf)
        cv2.line(img, (x, Hs + 88), (x, Hs + 96), (200, 200, 200), 1)
        _txt(img, f"{t}s f{int(t * fps)}", x + 2, Hs + 110, 0.35)
        t += step
    _txt(img, "lines: red=kick magenta=accent yellow=drop | white=cut green=effect", 22, Hs + 66 + 54, 0.33)
    extra = []
    if proj.get("sections"):
        import va_sections
        band = np.full((46, img.shape[1], 3), 20, np.uint8)
        for s in proj["sections"]:
            a = 20 + max(0, s["f0"] - f0) * ppf
            b = 20 + min(n, s["f1"] - f0) * ppf
            if b <= a:
                continue
            cv2.rectangle(band, (a, 4), (b - 1, 26), SEC_COL.get(s["kind"], (80, 80, 80)), -1)
            _txt(band, s["name"], a + 3, 20, 0.4)
        # level curve
        pts = [(20 + k * ppf, 44 - int(14 * va_sections.level(proj["sections"], f0 + k))) for k in range(n)]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(band, p0, p1, (200, 200, 200), 1)
        extra.append(band)
    if intensity is not None:
        lane = np.full((70, img.shape[1], 3), 20, np.uint8)
        mx = max(0.05, max(intensity))
        pts = [(20 + k * ppf, 64 - int(56 * v / mx)) for k, v in enumerate(intensity[:n])]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(lane, p0, p1, (80, 255, 120), 1)
        _txt(lane, "how strongly effects change the picture, frame by frame", 22, 12, 0.35)
        extra.append(lane)
    va_video.imwrite(out_png, np.vstack([img] + extra) if extra else img)
