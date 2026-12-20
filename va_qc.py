"""Quality check of a rendered edit, frame by frame: not when effects hit, but how they look.

For every frame it compares the render with the clean frame underneath and with the
person mask track, and flags:
  NO_PERSON   fire/rim drawn although there is no person (or a tiny one) in the frame
  OFF_PERSON  most of the fire is far from the person (on a car window, a rug, a wall)
  SPOTTY      the cutout is scattered into many blobs (fire burns in patches)
  UNSURE      the cutout model is unsure over much of the "person"
  JITTER      the cutout jumps between neighbouring frames of one shot (fire flickers in place)
  FILLS       fire covers a big part of the frame
  BLOWN       large white clipped areas that are not a planned flash
Then it groups bad frames into moments and draws a sheet: render | cutout | where the fire is.
"""
from __future__ import annotations

import numpy as np

import va_video

DRAWN_FX = {"fire", "rim", "glow", "rays"}
GLOBAL_FX = {"flash", "blackflash", "zoom", "shake", "rgb", "strobe", "invert", "bw", "blur", "push", "riser", "hush", "photo", "viewfinder", "grid",
             "text", "matte", "liquid", "overlay"}
WHY = {
    "NO_PERSON": "fire with no person in frame",
    "OFF_PERSON": "fire away from the person (patches not growing from the outline)",
    "SPOTTY": "cutout scattered in patches",
    "UNSURE": "cutout model unsure",
    "JITTER": "cutout jumps between frames",
    "FILLS": "fire covers much of the frame",
    "BLOWN": "white clipped area",
}


def _detached(warm, m):
    """Share of fire in patches that do not touch the person's outline (real flames grow from it)."""
    import cv2
    if warm.sum() == 0:
        return 0.0
    h, w = m.shape
    r = max(3, w // 25) | 1
    body = cv2.dilate((m > 0.4).astype(np.uint8), np.ones((r, r), np.uint8)) > 0
    n, lab = cv2.connectedComponents(warm.astype(np.uint8), connectivity=8)
    touch = np.zeros(n, bool)
    touch[np.unique(lab[body & warm])] = True
    touch[0] = False
    det = warm & ~touch[lab]
    return float(det.sum() / warm.sum())


def _allowed_zone(m, h_frac=0.4):
    """Where fire may be: around the person and above them (flames climb)."""
    import cv2
    h, w = m.shape
    mb = (m > 0.4).astype(np.float32)
    L = max(3, int(h * h_frac))
    k = np.zeros((2 * L + 1, 1), np.float32)
    k[L:, 0] = 1
    up = cv2.filter2D(mb, -1, k, borderType=cv2.BORDER_CONSTANT) > 0
    r = max(3, w // 20) | 1
    return cv2.dilate(up.astype(np.uint8), np.ones((r, r), np.uint8)) > 0


def run(proj, ctx, video, f_off, verbose=True):
    import cv2
    track = ctx.track.build(verbose=verbose)
    info = va_video.probe(video)
    fps = proj["fps"]
    W, H = proj["size"]
    w = 256
    h = max(2, int(round(w * H / W)) // 2 * 2)
    n = int(round(info.get("video_duration", info["duration"]) * fps))
    rend = va_video.decode(video, fps, w, h, nframes=n, fit="cover")
    clean = va_video.FrameSource(proj, w, h).frames(f_off, f_off + n)
    effects = proj.get("effects", [])
    rows = []
    prev_m = None
    for k, (r, c) in enumerate(zip(rend, clean)):
        f = f_off + k
        if proj.get("grade"):              # compare like with like: the render is graded too
            import va_grade
            c = va_grade.apply(c, f, proj["grade"])
        active = {e["type"] for e in effects if 0 <= f - e["frame"] < e["len"]}
        rf = r.astype(np.int16)
        cf = c.astype(np.int16)
        dR = rf[..., 0] - cf[..., 0]
        if active & DRAWN_FX:
            # fire the effect drew: warmer than the clean frame, and not warm already
            # (real flames, sunsets and red lights in the footage are not the effect's fault)
            warm = (dR > 45) & ((rf[..., 0] - rf[..., 2]) > 60) & ((cf[..., 0] - cf[..., 2]) < 40)
        else:
            warm = np.zeros(dR.shape, bool)
        cov = float(warm.mean())
        m = cv2.resize(track.mask(f), (w, h))
        t = track.info[min(f, len(track.info) - 1)]
        zone = _allowed_zone(m)
        far = float((warm & ~zone).sum() / max(1, warm.sum())) if cov > 0.002 else 0.0
        det = _detached(warm, m) if cov > 0.002 else 0.0
        clip = float((r.min(2) > 248).mean())
        clip0 = float((c.min(2) > 248).mean())
        flags = []
        glob = bool(active & GLOBAL_FX)
        if cov > 0.03 and t["area"] < 0.015:
            flags.append("NO_PERSON")
        if cov > 0.02 and t["area"] >= 0.015 and (far > 0.35 or det > 0.35) and not glob:
            flags.append("OFF_PERSON")
        if cov > 0.02 and t["frag"] > 0.35:
            flags.append("SPOTTY")
        if cov > 0.02 and t["unsure"] > 0.6:
            flags.append("UNSURE")
        if cov > 0.02 and t.get("iou_prev") is not None and t["iou_prev"] < 0.45:
            flags.append("JITTER")
        if cov > 0.35 and not glob:
            flags.append("FILLS")
        if clip - clip0 > 0.25 and not glob:
            flags.append("BLOWN")
        rows.append({"frame": f, "t": round(f / fps, 3), "fire": round(cov, 3), "far": round(far, 2), "detached": round(det, 2),
                     "person": t["area"], "frag": t["frag"], "unsure": t["unsure"], "iou_prev": t.get("iou_prev"),
                     "gate": t["gate"], "flags": flags})
        prev_m = m
    return rows


def moments(rows, gap=3):
    out = []
    cur = None
    for r in rows:
        if not r["flags"]:
            continue
        if cur and r["frame"] - cur["f1"] <= gap:
            cur["f1"] = r["frame"]
            cur["frames"].append(r)
            for fl in r["flags"]:
                cur["why"][fl] = cur["why"].get(fl, 0) + 1
        else:
            cur = {"f0": r["frame"], "f1": r["frame"], "frames": [r], "why": {fl: 1 for fl in r["flags"]}}
            out.append(cur)
    for mo in out:
        mo["worst"] = max(mo["frames"], key=lambda r: (len(r["flags"]), r["fire"]))["frame"]
    return out


def sheet(proj, ctx, video, f_off, mos, out_png, tile=220):
    """One row per bad moment: render | cutout over the clean frame | fire area (red) and allowed zone (green)."""
    import cv2
    fps = proj["fps"]
    W, H = proj["size"]
    th = max(2, int(round(tile * H / W)) // 2 * 2)
    rows = []
    for mo in mos[:12]:
        f = mo["worst"]
        r = next(va_video.decode(video, fps, tile, th, start_s=(f - f_off) / fps, nframes=1))
        c = next(va_video.FrameSource(proj, tile, th).frames(f, f + 1))
        m = cv2.resize(ctx.track.mask(f), (tile, th))
        cut = (c * 0.35 + np.dstack([m * 60, m * 200, m * 255]) * 0.65).astype(np.uint8)
        rf, cf = r.astype(np.int16), c.astype(np.int16)
        warm = ((rf[..., 0] - cf[..., 0]) > 45) & ((rf[..., 0] - rf[..., 2]) > 60)
        zone = _allowed_zone(m)
        viz = (c * 0.3).astype(np.uint8)
        viz[zone] = (viz[zone] * 0.5 + np.array([0, 90, 0])).astype(np.uint8)
        viz[warm] = [255, 40, 40]
        row = np.hstack([r, cut, viz])
        row = cv2.cvtColor(row, cv2.COLOR_RGB2BGR)
        why = ", ".join(sorted(mo["why"], key=lambda k: -mo["why"][k]))
        label = f"f{mo['f0']}-f{mo['f1']} ({mo['f0'] / fps:.2f}-{mo['f1'] / fps:.2f}s) worst f{f}: {why}"
        bar = np.full((22, row.shape[1], 3), 25, np.uint8)
        cv2.putText(bar, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.vstack([bar, row]))
    if not rows:
        return None
    head = np.full((22, rows[0].shape[1], 3), 40, np.uint8)
    cv2.putText(head, "render | person cutout (blue) | fire (red) vs where fire may be (green)", (4, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    va_video.imwrite(out_png, np.vstack([head] + rows))
    return out_png


def intensity(proj, video, f_off=0, w=160):
    """How much the effects change each frame (0..1): mean colour difference render vs clean frame."""
    fps = proj["fps"]
    W, H = proj["size"]
    h = max(2, int(round(w * H / W)) // 2 * 2)
    info = va_video.probe(video)
    n = int(round(info.get("video_duration", info["duration"]) * fps))
    out = []
    for r, c in zip(va_video.decode(video, fps, w, h, nframes=n), va_video.FrameSource(proj, w, h).frames(f_off, f_off + n)):
        out.append(float(np.abs(r.astype(np.int16) - c.astype(np.int16)).mean()) / 255)
    return out
