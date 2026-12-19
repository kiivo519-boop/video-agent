"""Learn an editor's style from their finished edits, and turn it into a plan.

From each edit we read, frame by frame:
  - cuts: when, on which kind of hit (kick, snare, accent, drop), how early/late, how long the
    shots are (in frames and in beats), and how that changes between song parts;
  - flashes: brightness jumps, and what they sit on;
  - camera: zoom punches and shake, from the global motion between frames (inside a shot);
  - colour: saturation, black-and-white moments, contrast.
The profile is plain JSON with a short human summary, so the agent can read it and the
editor can correct it. More edits = a steadier profile (the numbers are averaged).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import va_audio
import va_sections
import va_video

HIT_KINDS = ["drop", "accent", "kick", "snare"]


def _global_motion(video, fps, cuts):
    """Per frame: scale change, rotation and shift vs the previous frame (0 across cuts)."""
    import cv2
    w = 192
    info = va_video.probe(video)
    h = max(2, int(round(w * info["height"] / info["width"])) // 2 * 2)
    prev = None
    out = []
    cutset = set(cuts)
    for i, fr in enumerate(va_video.decode(video, fps, w, h, fit="pad")):
        g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        rec = {"scale": 1.0, "rot": 0.0, "dx": 0.0, "dy": 0.0}
        if prev is not None and i not in cutset:
            pts = cv2.goodFeaturesToTrack(prev, 150, 0.01, 6)
            if pts is not None and len(pts) >= 8:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None)
                ok = st.ravel() == 1
                if ok.sum() >= 8:
                    M, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok])
                    if M is not None:
                        sc = math.hypot(M[0, 0], M[1, 0])
                        rec = {"scale": sc, "rot": math.degrees(math.atan2(M[1, 0], M[0, 0])),
                               "dx": float(M[0, 2]) * 720 / w, "dy": float(M[1, 2]) * 720 / w}
        out.append(rec)
        prev = g
    return out


def analyze_edit(video, fps=None):
    info = va_video.probe(video)
    fps = fps or info["fps"]
    res = va_audio.analyze(video, fps)
    ev = res["events"]
    secs = va_sections.detect(video, 0.0, None, fps, ev)
    stats, _ = va_video.frame_stats(video, fps)
    cuts, flashes = va_video.detect_cuts(stats)
    cut_frames = [c["frame"] for c in cuts]
    motion = _global_motion(video, fps, cut_frames)
    n = len(stats)
    # beat period from strong kicks
    kicks = sorted(e["t"] for e in ev if e["kind"] == "kick" and e["s"] >= 0.5)
    d = np.diff(kicks)
    d = d[(d > 0.2) & (d < 1.2)]
    beat = float(np.median(d)) if len(d) else 0.5

    def sec_of(f):
        for s in secs:
            if s["f0"] <= f < s["f1"]:
                return s["kind"]
        return secs[-1]["kind"] if secs else "drop"

    def nearest_hit(f, kinds=HIT_KINDS, win=2):
        best = None
        for e in ev:
            if e["kind"] in kinds and abs(e["frame"] - f) <= win:
                if best is None or abs(e["t"] * fps - f) < abs(best["t"] * fps - f):
                    best = e
        return best

    # cuts
    cut_rows = []
    for f in cut_frames:
        h = nearest_hit(f, win=2)
        cut_rows.append({"frame": f, "part": sec_of(f), "hit": h["kind"] if h else None,
                         "off": (f - h["frame"]) if h else None})
    shots = np.diff([0] + cut_frames + [n])
    # flashes (up jumps)
    fl_rows = []
    for fl in flashes:
        if fl["luma_jump"] > 0.15:
            h = nearest_hit(fl["frame"], win=2)
            fl_rows.append({"frame": fl["frame"], "part": sec_of(fl["frame"]), "hit": h["kind"] if h else None})
    # zoom punches: scale jumps of >2.5% in one frame inside a shot
    zooms = [i for i, m in enumerate(motion) if abs(m["scale"] - 1) > 0.025]
    zrows = []
    last = -10
    for i in zooms:
        if i - last > 3:
            h = nearest_hit(i, win=2)
            zrows.append({"frame": i, "part": sec_of(i), "hit": h["kind"] if h else None,
                          "dir": "in" if motion[i]["scale"] > 1 else "out"})
        last = i
    # shake: frames where shift jitter is high (direction flips, > 6 px)
    jit = np.array([math.hypot(m["dx"], m["dy"]) for m in motion])
    shake_frames = int(sum(1 for i in range(1, n - 1) if jit[i] > 6 and
                           (motion[i]["dx"] * motion[i - 1]["dx"] < 0 or motion[i]["dy"] * motion[i - 1]["dy"] < 0)))
    sat = np.array([s["sat"] for s in stats])
    luma = np.array([s["luma"] for s in stats])
    # what happens on drops and accents
    def treatment(kind):
        rows = []
        for e in ev:
            if e["kind"] != kind:
                continue
            f = e["frame"]
            rows.append({
                "frame": f,
                "cut": any(abs(c - f) <= 1 for c in cut_frames),
                "flash": any(abs(r["frame"] - f) <= 2 for r in fl_rows),
                "zoom": any(abs(r["frame"] - f) <= 2 for r in zrows),
                "shake": bool(jit[max(0, f - 1):f + 4].max() > 6) if f < n else False,
            })
        return rows

    # freeze frames: the picture stands still for 4+ frames inside a shot
    dd = np.array([st["diff"] for st in stats], dtype=float)
    freezes, run = [], 0
    cutset = set(cut_frames)
    for i in range(1, n):
        if dd[i] < 0.35 and i not in cutset:
            run += 1
        else:
            if run >= 4:
                freezes.append({"frame": i - run, "len": run, "part": sec_of(i - run)})
            run = 0
    # what happens on every strong beat: the density of visual moves
    beat_rows = []
    for e in ev:
        if not ((e["kind"] in ("kick", "snare") and e["s"] >= 0.5) or e["kind"] in ("accent", "drop")):
            continue
        f = e["frame"]
        mv = []
        if any(abs(c - f) <= 1 for c in cut_frames):
            mv.append("cut")
        if any(abs(r["frame"] - f) <= 2 for r in fl_rows):
            mv.append("flash")
        if any(abs(r["frame"] - f) <= 2 for r in zrows):
            mv.append("zoom")
        if f < n and jit[max(0, f - 1):f + 4].max() > 6:
            mv.append("shake")
        if any(fz["frame"] - 2 <= f <= fz["frame"] + fz["len"] for fz in freezes):
            mv.append("freeze")
        beat_rows.append({"frame": f, "kind": e["kind"], "part": sec_of(f), "moves": mv})
    return {
        "freezes": freezes, "beats": beat_rows,
        "video": os.path.basename(video), "fps": fps, "frames": n, "beat_s": round(beat, 3),
        "sections": [{k: s[k] for k in ("kind", "f0", "f1")} for s in secs],
        "cuts": cut_rows, "shots": [int(x) for x in shots], "flashes": fl_rows, "zooms": zrows,
        "shake_frames": shake_frames, "sat_mean": round(float(sat.mean()), 3),
        "bw_share": round(float((sat < 0.06).mean()), 3), "luma_mean": round(float(luma.mean()), 3),
        "drops": treatment("drop"), "accents": treatment("accent"),
    }


def build_profile(analyses, name):
    """Average several edits into one profile."""
    fpsm = np.mean([a["fps"] for a in analyses])
    total_s = sum(a["frames"] / a["fps"] for a in analyses)
    cuts = [c for a in analyses for c in a["cuts"]]
    by_part = {}
    for a in analyses:
        for s in a["sections"]:
            L = (s["f1"] - s["f0"]) / a["fps"]
            nc = sum(1 for c in a["cuts"] if s["f0"] <= c["frame"] < s["f1"])
            d = by_part.setdefault(s["kind"], {"seconds": 0.0, "cuts": 0})
            d["seconds"] += L
            d["cuts"] += nc
    for k, d in by_part.items():
        d["cuts_per_s"] = round(d["cuts"] / max(0.1, d["seconds"]), 2)
    hit_share = {}
    on = [c for c in cuts if c["hit"]]
    for k in HIT_KINDS:
        hit_share[k] = round(sum(1 for c in on if c["hit"] == k) / max(1, len(cuts)), 2)
    hit_share["off_beat"] = round(1 - len(on) / max(1, len(cuts)), 2)
    offs = [c["off"] for c in on]
    beat = float(np.median([a["beat_s"] for a in analyses]))
    shots = [s for a in analyses for s in a["shots"][1:-1]]   # inner shots only
    beats_per_shot = [round(s / fpsm / beat * 2) / 2 for s in shots] if shots else []
    bps = {}
    for b in beats_per_shot:
        bps[str(b)] = bps.get(str(b), 0) + 1
    def tr_share(key, field):
        rows = [r for a in analyses for r in a[key]]
        return round(sum(1 for r in rows if r[field]) / max(1, len(rows)), 2) if rows else None
    prof = {
        "name": name, "edits": [a["video"] for a in analyses], "seconds": round(total_s, 1),
        "beat_s": round(beat, 3),
        "cuts": {
            "per_s": round(len(cuts) / max(0.1, total_s), 2),
            "by_part": by_part,
            "on_hit": hit_share,
            "mean_offset_frames": round(float(np.mean(offs)), 2) if offs else 0.0,
            "median_shot_frames": int(np.median(shots)) if shots else None,
            "shot_beats": dict(sorted(bps.items(), key=lambda x: -x[1])[:6]),
        },
        "flashes_per_10s": round(10 * sum(len(a["flashes"]) for a in analyses) / max(0.1, total_s), 2),
        "flash_on": {k: sum(1 for a in analyses for r in a["flashes"] if r["hit"] == k) for k in HIT_KINDS},
        "zooms_per_10s": round(10 * sum(len(a["zooms"]) for a in analyses) / max(0.1, total_s), 2),
        "shake_share": round(sum(a["shake_frames"] for a in analyses) / max(1, sum(a["frames"] for a in analyses)), 3),
        "color": {"saturation": round(float(np.mean([a["sat_mean"] for a in analyses])), 3),
                  "bw_share": round(float(np.mean([a["bw_share"] for a in analyses])), 3)},
        "on_drop": {f: tr_share("drops", f) for f in ("cut", "flash", "zoom", "shake")},
        "on_accent": {f: tr_share("accents", f) for f in ("cut", "flash", "zoom", "shake")},
    }
    beats = [b for a in analyses for b in a.get("beats", [])]
    if beats:
        prof["density"] = round(sum(1 for b in beats if set(b["moves"]) - {"cut"}) / len(beats), 2)
        prof["beats_cut_only"] = round(sum(1 for b in beats if b["moves"] == ["cut"]) / len(beats), 2)
        prof["beats_nothing"] = round(sum(1 for b in beats if not b["moves"]) / len(beats), 2)
        prof["freezes_per_10s"] = round(10 * sum(len(a.get("freezes", [])) for a in analyses) / max(0.1, total_s), 2)
    prof["summary"] = summary(prof)
    return prof


def summary(p):
    """Short summary in Russian (the editor reads it too)."""
    c = p["cuts"]
    lines = []
    oh = c["on_hit"]
    names = {"drop": "дропы", "accent": "акценты", "kick": "бочку", "snare": "малый"}
    kinds = sorted(((k, v) for k, v in oh.items() if k != "off_beat"), key=lambda x: -x[1])
    lines.append(f"Склейки: {c['per_s']} в секунду; на " + ", ".join(f"{names[k]} {int(v * 100)}%" for k, v in kinds if v > 0)
                 + f"; мимо ударов {int(oh['off_beat'] * 100)}%.")
    if c["mean_offset_frames"]:
        lines.append(f"В среднем склейка на {abs(c['mean_offset_frames']):.1f} кадра "
                     f"{'раньше' if c['mean_offset_frames'] < 0 else 'позже'} удара.")
    if c["median_shot_frames"]:
        top = ", ".join(f"{k.replace('.0', '')} дол. x{v}" for k, v in list(c["shot_beats"].items())[:3])
        lines.append(f"Сцены: обычно {c['median_shot_frames']} кадров; чаще всего {top} (доля = {p['beat_s']} с).")
    pn = {"intro": "вступление", "verse": "куплет", "build": "нагнетание", "drop": "дроп", "break": "спад", "outro": "концовка"}
    parts = ", ".join(f"{pn.get(k, k)} {v['cuts_per_s']}/с" for k, v in c["by_part"].items())
    lines.append(f"Частота склеек по частям: {parts}.")
    fn = {"cut": "склейка", "flash": "вспышка", "zoom": "зум", "shake": "тряска"}
    d = p["on_drop"]
    if d.get("cut") is not None:
        lines.append("На дропе: " + ", ".join(f"{fn[k]} {int(v * 100)}%" for k, v in d.items() if v is not None) + ".")
    a = p["on_accent"]
    if a.get("cut") is not None:
        lines.append("На акцентах: " + ", ".join(f"{fn[k]} {int(v * 100)}%" for k, v in a.items() if v is not None) + ".")
    lines.append(f"Вспышки {p['flashes_per_10s']} на 10 с; резкие зумы {p['zooms_per_10s']} на 10 с "
                 f"(вместе с движением камеры в самих исходниках); тряска в {int(p['shake_share'] * 100)}% кадров.")
    lines.append(f"Цвет: насыщенность {p['color']['saturation']}, ч/б {int(p['color']['bw_share'] * 100)}% кадров.")
    if p.get("density") is not None:
        lines.append(f"Плотность: на {int(p['density'] * 100)}% сильных битов есть ход кроме склейки "
                     f"(только склейка {int(p['beats_cut_only'] * 100)}%, ничего {int(p['beats_nothing'] * 100)}%); "
                     f"стоп-кадры {p['freezes_per_10s']} на 10 с.")
    return lines


def plan_cuts(events, sections, fps, prof, total):
    """Cut grid that follows the profile: cut rate per part, shot lengths in beats mixed like the
    editor mixes them, and cuts on the hit kinds the editor uses, in the same proportion."""
    beat_f = prof["beat_s"] * fps
    want = {k: v for k, v in prof["cuts"]["on_hit"].items() if k in ("kick", "snare") and v > 0} or {"kick": 1.0}
    tot = sum(want.values())
    want = {k: v / tot for k, v in want.items()}
    rate = {k: v["cuts_per_s"] for k, v in prof["cuts"]["by_part"].items()}
    lens = [(float(k), v) for k, v in prof["cuts"]["shot_beats"].items() if float(k) > 0] or [(1.0, 1)]
    # weighted round robin of shot lengths (deterministic, so a plan can be repeated)
    seq = []
    credit = {L: 0.0 for L, _ in lens}
    totw = sum(w for _, w in lens)
    for _ in range(64):
        for L, w in lens:
            credit[L] += w / totw
        L = max(credit, key=credit.get)
        credit[L] -= 1
        seq.append(L)
    used = {k: 0 for k in want}
    cuts = []
    si = 0
    for s in sections:
        r = rate.get(s["kind"])
        if r is None:
            r = prof["cuts"]["per_s"] if s["kind"] == "drop" else prof["cuts"]["per_s"] * 0.4
        if s["f0"] > 0 and (s["kind"] == "drop" or r > 0):
            if s["kind"] == "drop" and (prof["on_drop"].get("cut") or 0) >= 0.5:
                cuts.append({"frame": s["f0"], "on": "drop", "part": s["kind"]})
        if r <= 0.05:
            continue                      # the editor holds one shot through this kind of part
        scale = (prof["cuts"]["per_s"] / r) if r else 1.0     # slower parts: longer shots
        f = s["f0"]
        while True:
            L = seq[si % len(seq)] * scale
            si += 1
            target = f + L * beat_f
            if target >= s["f1"] - 2:
                break
            # which kind is most behind its share
            n = sum(used.values()) or 1
            order = sorted(want, key=lambda k: used[k] / n - want[k])
            best = None
            for k in order:
                cands = [e for e in events if e["kind"] == k and abs(e["frame"] - target) <= max(2, 0.3 * beat_f)
                         and f + 2 < e["frame"] < s["f1"] - 1]
                if cands:
                    best = min(cands, key=lambda e: abs(e["frame"] - target))
                    break
            fr = best["frame"] if best else int(round(target))
            if best:
                used[best["kind"]] += 1
            cuts.append({"frame": fr, "on": best["kind"] if best else "grid", "part": s["kind"]})
            f = fr
    cuts = sorted({c["frame"]: c for c in cuts if 0 < c["frame"] < total}.values(), key=lambda c: c["frame"])
    return cuts


def style_dirs(bundled):
    """The person's sample library first (kept across plugin updates), then the bundled styles."""
    lib = os.environ.get("VA_STYLES") or os.path.join(os.path.expanduser("~"), ".video-agent", "styles")
    return [lib, bundled]


def load_profile(d, name):
    """d: bundled styles folder. Looks in the library first. name 'all' = the whole library merged."""
    if name == "all":
        return library_profile(d)
    for x in style_dirs(d):
        p = os.path.join(x, f"{name}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    raise SystemExit(f"No style '{name}'. See: python va.py style list")


def list_profiles(d):
    seen, out = set(), []
    for x in style_dirs(d):
        if os.path.isdir(x):
            for f in sorted(os.listdir(x)):
                if f.endswith(".json") and f[:-5] not in seen:
                    seen.add(f[:-5])
                    out.append((f[:-5], os.path.join(x, f)))
    return out


def library_profile(d):
    """Every sample the agent was ever shown, as one profile: ideas come from all of them."""
    profs = []
    for name, path in list_profiles(d):
        with open(path, encoding="utf-8") as f:
            profs.append(json.load(f))
    if not profs:
        return None
    w = [max(1.0, p.get("seconds", 1.0)) for p in profs]

    def avg(get):
        vals = [(get(p), wi) for p, wi in zip(profs, w) if get(p) is not None]
        return round(sum(v * wi for v, wi in vals) / sum(wi for _, wi in vals), 2) if vals else None
    out = dict(max(profs, key=lambda p: p.get("seconds", 0)))      # cut grid etc. from the biggest sample
    out["name"] = "all"
    out["edits"] = [e for p in profs for e in p.get("edits", [])]
    out["seconds"] = round(sum(p.get("seconds", 0) for p in profs), 1)
    for k in ("flashes_per_10s", "zooms_per_10s", "density", "freezes_per_10s"):
        out[k] = avg(lambda p, k=k: p.get(k))
    for grp in ("on_drop", "on_accent"):
        out[grp] = {f: avg(lambda p, f=f, grp=grp: (p.get(grp) or {}).get(f)) for f in ("cut", "flash", "zoom", "shake")}
    out.pop("_analyses", None)
    out["summary"] = [f"Библиотека: {len(profs)} стил(ей), {len(out['edits'])} эдит(ов), {out['seconds']} с."] + summary(out)
    return out


# ----------------------------------------------------------------------------- ideas

IDEAS = [
    # id, family, parts, needs, text (ru), commands (templates)
    ("fire_drop", "heavy", {"drop"}, "person", "Огонь вокруг человека с дропа до конца части, вспыхивает на ударах",
     ["fx add fire --at f{f0} --to f{f1} --pulse strong --s 1.3", "fx add bgdark --at f{f0} --to f{f1} --s 0.7"]),
    ("neon_acc", "outline", {"drop", "verse", "break"}, "person", "Неоновый контур на каждом акценте, цвет против огня",
     ["fx add rim --at f{acc} --len 10 --s 1.2 --color 80,220,255"]),
    ("rays_light", "light", {"intro", "build", "drop"}, "bright", "Лучи от светлых мест кадра, сильнее на акцентах",
     ["fx add rays --at f{f0} --to f{f1} --pulse accent --s 0.8"]),
    ("glow_breath", "light", {"intro", "verse", "break", "outro"}, None, "Мягкий свет дышит на бочке",
     ["fx add glow --at f{f0} --to f{f1} --pulse kick --s 0.8"]),
    ("bw_build", "colour", {"build"}, None, "Ч/б на нагнетании, цвет взрывается на дропе",
     ["fx add bw --at f{f0} --to f{f1} --s 1.0"]),
    ("strobe_prebuild", "rhythm", {"build"}, None, "Мигание на последних ударах перед дропом",
     ["fx add strobe --at f{pre} --len 8 --mode black --s 0.8"]),
    ("hush", "contrast", {"build"}, None, "4 тихих тёмных кадра прямо перед дропом",
     ["fx add hush --at f{hush} --len 4"]),
    ("riser", "camera", {"build"}, None, "Нарастающий наезд с тряской и расслоением цвета к дропу",
     ["fx add riser --at f{f0} --to f{hush} --s 1.0"]),
    ("velocity", "speed", {"drop", "verse"}, "motion", "Быстро-медленно-быстро внутри каждой сцены (склейки на месте)",
     ["fx add velocity --at f{f0} --to f{f1} --curve outin --s 0.6"]),
    ("freeze_acc", "speed", {"drop"}, None, "Стоп-кадр на 6 кадров после сильного акцента, со вспышкой",
     ["fx add freeze --at f{acc} --len 6", "fx add flash --at f{acc} --len 4 --s 0.7"]),
    ("invert_hit", "colour", {"drop"}, None, "Инверсия цвета на одном самом сильном ударе",
     ["fx add invert --at f{acc} --len 2"]),
    ("rgb_snare", "glitch", {"drop"}, None, "RGB-разрыв на малых барабанах в дропе",
     ["fx add rgb --at f{snare} --len 4 --s 0.8"]),
    ("bounce_shake", "camera", {"drop"}, None, "Тряска с отскоком на акцентах",
     ["fx add shake --at f{acc} --len 8 --ease bounce --s 0.8"]),
    ("snapshot_acc", "photo", {"drop", "verse", "break"}, None,
     "Фото-карточка на акценте: вспышка, стоп-кадр, кадр как напечатанный снимок",
     ["fx add snapshot --at f{acc} --mode left"]),
    ("viewfinder_part", "overlay", {"intro", "verse", "build"}, None, "Видоискатель камеры поверх части (REC, рамка)",
     ["fx add viewfinder --at f{f0} --to f{f1} --s 0.8"]),
    ("grid_snare", "collage", {"drop", "verse"}, None, "Сетка 3x3 из кадра на малом барабане, как стена из фото",
     ["fx add grid --at f{snare} --mode 3 --len 4"]),
    ("push_verse", "camera", {"intro", "verse", "break"}, None, "Медленный наезд через всю часть",
     ["fx add push --at f{f0} --to f{f1} --s 0.8 --ease inout"]),
]


def ideas(sections, events, content, prof=None, per_part=3):
    """Creative moves per song part that fit the footage, with exact commands. Moves the editor
    rarely uses are marked new; families are not repeated inside a part."""
    out = []
    used_global = {}
    for s in sections:
        if s["f1"] - s["f0"] < 8:
            continue
        acc = [e for e in events if e["kind"] in ("accent", "drop") and s["f0"] <= e["frame"] < s["f1"]]
        snares = [e for e in events if e["kind"] == "snare" and e["s"] >= 0.7 and s["f0"] <= e["frame"] < s["f1"]]
        c = content.get(s["kind"], {})
        cands = []
        for iid, fam, parts, need, text, cmds in IDEAS:
            if s["kind"] not in parts:
                continue
            if need == "person" and c.get("person", 0) < 0.4:
                continue
            if need == "bright" and c.get("bright", 0) < 0.05:
                continue
            if need == "motion" and c.get("motion", 0) < 1.2:
                continue
            score = 1.0 - 0.35 * used_global.get(fam, 0)
            new = False
            if prof:
                if fam in ("heavy", "outline", "light") and prof.get("flashes_per_10s", 0) < 3:
                    new = True
                if iid == "bounce_shake" and (prof.get("on_accent", {}).get("shake") or 0) > 0.5:
                    score += 0.3          # the editor shakes on accents: offer the smoother version
            cands.append((score + (0.15 if new else 0), iid, fam, text, cmds, new))
        cands.sort(key=lambda x: -x[0])
        fams = set()
        picked = []
        for sc, iid, fam, text, cmds, new in cands:
            if fam in fams:
                continue
            fams.add(fam)
            used_global[fam] = used_global.get(fam, 0) + 1
            strong = max(acc, key=lambda e: e["s"]) if acc else None
            vals = {"f0": s["f0"], "f1": s["f1"], "acc": (strong or {"frame": s["f0"]})["frame"],
                    "snare": (snares[0] if snares else {"frame": s["f0"]})["frame"],
                    "hush": max(s["f0"], s["f1"] - 4), "pre": max(s["f0"], s["f1"] - 12)}
            picked.append({"part": s["name"], "idea": text, "new": new,
                           "commands": [x.format(**vals) for x in cmds],
                           "repeat_on_accents": "{acc}" in " ".join(cmds) and len(acc) > 1})
            if len(picked) >= per_part:
                break
        out += picked
    return out
