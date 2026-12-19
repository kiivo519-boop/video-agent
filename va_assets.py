"""Pictures from outside the user's footage, with their source and licence kept.

    commons "lightning storm"    search Wikimedia Commons (free licences only), numbered list
    commons get 3                download result 3 into PROJECT/assets/, licence next to it
    asset add FILE --source URL --license "CC BY 4.0" --author NAME
                                 record a file the agent or the user got elsewhere

Every picture gets a .json next to it (source page, author, licence, link to the licence) and a line
in assets/CREDITS.md, so the credits can go into the video description.
No video sites: this never downloads from YouTube, TikTok or the like.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import os
import re
import urllib.parse
import urllib.request

API = "https://commons.wikimedia.org/w/api.php"
UA = "video-agent/1.0 (https://github.com/kiivo519-boop/video-agent)"
FREE = re.compile(r"^(cc0|cc[- ]by(?:[- ]sa)?(?:[- ][\d.]+)?|public domain|pd\b|pd-|no restrictions|attribution)",
                  re.I)


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _strip(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def commons_search(query, n=12, min_width=800):
    """Commons matches every word, so a long query often finds nothing: drop words from the end
    until something is found. Returns (items, query actually used)."""
    words = query.split()
    tried = []
    for k in range(len(words), 0, -1):
        q = " ".join(words[:k])
        tried.append(q)
        items = _commons_search(q, n, min_width)
        if items:
            return items, q
    return [], query


def _commons_search(query, n=12, min_width=800):
    q = {"action": "query", "format": "json", "generator": "search", "gsrnamespace": "6",
         "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": str(min(50, n * 3)),
         "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": "1920"}
    data = json.loads(_get(API + "?" + urllib.parse.urlencode(q)))
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        md = ii.get("extmetadata") or {}
        lic = _strip((md.get("LicenseShortName") or {}).get("value"))
        if not lic or not FREE.search(lic):
            continue
        if ii.get("width", 0) < min_width or ii.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
            continue
        out.append({
            "title": p.get("title", "").replace("File:", ""),
            "page": ii.get("descriptionurl"),
            "url": ii.get("thumburl") or ii.get("url"),
            "original": ii.get("url"),
            "width": ii.get("width"), "height": ii.get("height"),
            "license": lic,
            "license_url": _strip((md.get("LicenseUrl") or {}).get("value")),
            "author": _strip((md.get("Artist") or {}).get("value"))[:120] or "unknown",
            "attribution_required": (md.get("AttributionRequired") or {}).get("value", "true") != "false",
            "description": _strip((md.get("ImageDescription") or {}).get("value"))[:160],
        })
        if len(out) >= n:
            break
    return out


def _safe(name):
    base, ext = os.path.splitext(name)
    base = re.sub(r"[^\w\-]+", "_", base, flags=re.UNICODE).strip("_")[:60] or "image"
    return base + (ext.lower() if ext else ".jpg")


def record(asset_dir, path, info, log_line=None):
    """Write the licence next to the file and add a credits line."""
    os.makedirs(asset_dir, exist_ok=True)
    info = dict(info, file=os.path.basename(path), added=dt.datetime.now().isoformat(timespec="seconds"))
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    line = (f"- {os.path.basename(path)}: \"{info.get('title') or os.path.basename(path)}\" by "
            f"{info.get('author', 'unknown')}, {info.get('license', '?')}"
            + (f" ({info['license_url']})" if info.get("license_url") else "")
            + (f", source: {info.get('page') or info.get('source')}" if (info.get("page") or info.get("source")) else ""))
    cred = os.path.join(asset_dir, "CREDITS.md")
    new = not os.path.exists(cred)
    with open(cred, "a", encoding="utf-8") as f:
        if new:
            f.write("# Credits for pictures used in this edit\n\n")
        f.write(line + "\n")
    return line


def download(item, asset_dir):
    os.makedirs(asset_dir, exist_ok=True)
    name = _safe(item["title"])
    ext = os.path.splitext(urllib.parse.urlparse(item["url"]).path)[1].lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp"):
        name = os.path.splitext(name)[0] + ext
    path = os.path.join(asset_dir, name)
    k = 2
    while os.path.exists(path):
        path = os.path.join(asset_dir, f"{os.path.splitext(name)[0]}_{k}{os.path.splitext(name)[1]}")
        k += 1
    data = _get(item["url"], timeout=60)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)
    line = record(asset_dir, path, item)
    return path, line
