# Copyright 2026 PixelBreath contributors. Licensed under the Apache License, Version 2.0.
"""Local backend of PixelBreath (step 1: fix the grid, step 2: cut parts, edit layers, animate).
Binds to 127.0.0.1 only.

Run from source:   python tools/segui/server.py [--port 9123] [--open]
The desktop app (app/main.py) starts the same server in a window of its own.
"""
import argparse
import base64
import io
import json
import mimetypes
import os
import re
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

if not getattr(sys, "frozen", False):                       # from source: the engine modules live one folder up
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths  # noqa: E402
import version  # noqa: E402
import motion_presets  # noqa: E402
import sprite_rig  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = paths.data_root()                                    # the user's work (Documents\\PixelBreath in the installed app)
PAGES = paths.page_dir()
paths.ensure_data_dirs(ROOT)
STATE = {"sprite": None}


def inside(p: Path) -> bool:
    try:
        p.resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


def sprite_key(rel):
    """File-system key of a sprite: its project-relative path without extension ('/' -> '__'), so
    data/characters/a/front.png and data/characters/b/front.png never share a parts file."""
    r = str(rel).replace(chr(92), "/")
    r = r.split("data/", 1)[-1] if "data/" in r else r
    return re.sub(r"[^A-Za-z0-9._\u4e00-\u9fff-]", "_", Path(r).with_suffix("").as_posix().replace("/", "__"))


def rel_of(path):
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT)).replace(chr(92), "/")
    except ValueError:
        return str(path).replace(chr(92), "/")


def parts_file(rel):
    """data/parts/<key>.parts.json, falling back to the old name (stem only) used before the picker existed."""
    new = ROOT / "data/parts" / f"{sprite_key(rel)}.parts.json"
    if new.exists():
        return new
    return new


def check_sprite(rel):
    """Refuse images that are not clean pixel sprites (huge, or > 255 colours): the rig and SAM expect those."""
    import numpy as np
    im = Image.open(ROOT / rel).convert("RGBA")
    a = np.asarray(im)
    if max(im.size) > 400:
        raise ValueError(f"这张图太大（{im.width}×{im.height}），不是规范化后的像素图。请先回到首页，用「① 固定网格」处理这张图，再来做动画。")
    n = len(np.unique(a[a[..., 3] > 127][:, :3], axis=0))
    if n > 255:
        raise ValueError(f"这张图有 {n} 种颜色（超过 255），不是规范化后的像素图。请先回到首页，用「① 固定网格」处理这张图。")


_START = {}


def start_image(rel):
    """The GPT image with its background keyed out and cropped to the figure (cached per file version)."""
    import normalize_sprite as N
    f = view_path(rel)
    key = (str(f), f.stat().st_mtime)
    if _START.get("key") != key:
        im = N.crop_alpha(N.key_background(Image.open(f).convert("RGBA")))
        _START.clear()
        _START.update(key=key, img=im, cells={})
    return _START["img"]


def grid_period(img):
    """Cell size (source pixels) of a pseudo-pixel image: the dominant period of the edge profile along x and y.
    Returns (period, confidence 0..1) or (None, 0) when the image has no regular grid."""
    import numpy as np
    a = np.asarray(img.convert("RGBA")).astype(float)
    g, op = a[..., :3].mean(-1), a[..., 3] > 127
    acs = []
    for axis in (1, 0):
        d = np.abs(np.diff(g, axis=axis))
        m = op[:, 1:] & op[:, :-1] if axis == 1 else op[1:] & op[:-1]
        prof = (d * m).sum(axis=1 - axis)
        prof = prof - prof.mean()
        n = len(prof)
        f = np.fft.rfft(prof, 2 * n)
        ac = np.fft.irfft(f * np.conj(f))[:n]
        acs.append(ac / (ac[0] + 1e-9))
    n = min(len(x) for x in acs)
    ac = sum(x[:n] for x in acs) / 2
    hi = min(60, n - 2)
    peaks = [(l, ac[l]) for l in range(3, hi) if ac[l] > ac[l - 1] and ac[l] >= ac[l + 1]]
    if not peaks:
        return None, 0.0
    l, v = max(peaks, key=lambda t: t[1])
    for l2, v2 in sorted(peaks):                      # prefer the fundamental over a harmonic of similar strength
        if v2 > 0.8 * v:
            l, v = l2, v2
            break
    den = ac[l - 1] - 2 * ac[l] + ac[l + 1]           # parabolic refinement of the peak position
    off = 0.5 * (ac[l - 1] - ac[l + 1]) / den if abs(den) > 1e-9 else 0.0
    return float(l + max(-0.5, min(0.5, off))), float(max(0.0, min(1.0, v)))


def start_preview(rel, height, colors, de):
    import normalize_sprite as N
    im = start_image(rel)
    cells = _START["cells"]
    if height not in cells:
        if len(cells) > 6:
            cells.clear()
        cells[height] = N.resample_cells(im, height)
    rgb, al = cells[height]
    grid, pal = N.quantize(rgb, al, colors)
    if de > 0:
        grid, _ = N.despeckle(grid, pal, de)
    return N.render(grid, pal), pal


def png_b64(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def clean_name(name, default="sprite"):
    return re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]", "_", str(name)).strip("_")[:40] or default


def parts_count(rel):
    f = parts_file(rel)
    if not f.exists():
        return 0
    try:
        spec = json.loads(f.read_text(encoding="utf-8"))
        return len([q for q in spec.get("parts", []) if q.get("mask") or q.get("px")])
    except Exception:
        return 0


def list_projects():
    """A project = a sprite in data/sprites together with its parts file (data/parts)."""
    out = []
    base = ROOT / "data/sprites"
    for f in base.glob("*.png"):
        try:
            w, h = Image.open(f).size
        except Exception:
            continue
        rel = rel_of(f)
        pf = parts_file(rel)
        m = max(f.stat().st_mtime, pf.stat().st_mtime if pf.exists() else 0)
        out.append({"path": rel, "name": f.stem, "w": w, "h": h, "parts": parts_count(rel), "saved": pf.exists(), "mtime": m, "sample": f.stem.startswith("示例")})
    out.sort(key=lambda q: -q["mtime"])
    return out


def reveal(path):
    """Show a file (selected) or a folder in the file manager."""
    p = Path(path)
    if os.name == "nt":
        if p.is_file():
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            os.startfile(str(p))                             # noqa: S606 (a folder the app itself created)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)] if p.is_file() else ["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p if p.is_dir() else p.parent)])


def view_path(rel):
    f = ROOT / rel
    if not inside(f) or not f.is_file():
        raise FileNotFoundError(rel)
    return f


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # Closing a view can cancel a pending tile or preview request.
            self.close_connection = True

    def do_GET(self):
        u = urlparse(self.path)
        pages = {"/": "home.html", "/grid": "start.html", "/anim": "index.html", "/help": "help.html", "/help/en": "help_en.html", "/draw": "draw.html"}
        if u.path in pages:
            return self.send(200, (PAGES / pages[u.path]).read_bytes(), "text/html; charset=utf-8")
        assets = {"/theme.css": "text/css; charset=utf-8", "/icons.js": "text/javascript; charset=utf-8", "/smartwand.js": "text/javascript; charset=utf-8",
                  "/i18n.js": "text/javascript; charset=utf-8", "/lang_en.js": "text/javascript; charset=utf-8",
                  "/pixelpad.js": "text/javascript; charset=utf-8"}     # shared look of every page
        if u.path in assets:
            return self.send(200, (PAGES / u.path[1:]).read_bytes(), assets[u.path])
        if u.path == "/start":                                 # the old address of step 1
            return self.send(302, b"", "text/plain", {"Location": "/grid"})
        if u.path == "/api/projects":
            return self.send(200, {"projects": list_projects()})
        if u.path == "/api/about":
            return self.send(200, {"name": version.APP_NAME, "version": version.VERSION, "data": str(ROOT), "description": version.DESCRIPTION,
                                   "description_zh": version.DESCRIPTION_ZH, "name_zh": version.APP_NAME_ZH})
        if u.path == "/api/inputs":
            exts = {".png", ".webp", ".jpg", ".jpeg", ".gif"}
            fs = sorted(str(f.relative_to(ROOT)).replace(chr(92), "/") for f in (ROOT / "data/inputs").rglob("*") if f.suffix.lower() in exts)
            return self.send(200, {"files": fs})
        if u.path == "/api/sprites":
            out = [{"path": q["path"], "w": q["w"], "h": q["h"], "saved": q["saved"]} for q in list_projects()]
            return self.send(200, {"sprites": out, "current": out[0]["path"] if out else ""})
        if u.path == "/api/parts":
            rel = parse_qs(u.query).get("sprite", [""])[0]
            f = parts_file(rel)
            return self.send(200, {"spec": json.loads(f.read_text(encoding="utf-8")) if f.exists() else None})
        if u.path == "/api/presets":
            return self.send(200, {"presets": motion_presets.PRESETS, "breathe": motion_presets.BREATHE_DEFAULT, "styles": motion_presets.STYLES, "algos": motion_presets.ALGOS})
        if u.path in ("/api/file",):
            q = parse_qs(u.query)
            rel = q.get("path", [""])[0]
            p = ROOT / rel
            if inside(p) and p.is_file():
                extra = {"Content-Disposition": 'attachment; filename="%s"' % p.name} if q.get("dl") else None
                return self.send(200, p.read_bytes(), mimetypes.guess_type(str(p))[0] or "application/octet-stream", extra)
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/api/project/import":
                # a ready-made pixel sprite: validate, then keep it as a project (no grid fixing needed)
                import numpy as np
                im = Image.open(io.BytesIO(base64.b64decode(data["data"].split(",")[-1]))).convert("RGBA")
                a_ = np.asarray(im)
                if max(im.size) > 400:
                    return self.send(400, {"error": f"这张图是 {im.width}×{im.height}，太大了，不像标准像素图。如果它是 AI 画的“伪像素”图，请用「① 固定网格」处理。"})
                ncol = len(np.unique(a_[a_[..., 3] > 127][:, :3], axis=0))
                if ncol > 255:
                    return self.send(400, {"error": f"这张图有 {ncol} 种颜色（超过 255），不像标准像素图。如果它是 AI 画的“伪像素”图，请用「① 固定网格」处理。"})
                base = clean_name(Path(data.get("name", "sprite")).stem)
                name, k = base, 2
                while (ROOT / "data/sprites" / f"{name}.png").exists():
                    name, k = f"{base}{k}", k + 1
                f = ROOT / "data/sprites" / f"{name}.png"
                im.save(f)
                return self.send(200, {"path": rel_of(f), "colors": ncol, "size": list(im.size)})
            if self.path == "/api/project/rename":
                src = view_path(data["path"])
                new = clean_name(data["name"], "")
                if not new:
                    return self.send(400, {"error": "名字不能为空"})
                dst = src.with_name(new + ".png")
                if dst.exists() and dst != src:
                    return self.send(409, {"error": "已经有同名的项目了"})
                old_parts = parts_file(rel_of(src))
                src.rename(dst)
                if old_parts.exists():                         # the parts file is named after the sprite path: move it and fix its pointer
                    spec = json.loads(old_parts.read_text(encoding="utf-8"))
                    spec["sprite"] = rel_of(dst)
                    parts_file(rel_of(dst)).write_text(json.dumps(spec), encoding="utf-8")
                    old_parts.unlink()
                return self.send(200, {"path": rel_of(dst)})
            if self.path == "/api/project/delete":
                src = view_path(data["path"])
                pf = parts_file(rel_of(src))
                src.unlink()
                if pf.exists():
                    pf.unlink()
                return self.send(200, {"ok": True})
            if self.path == "/api/parts/export":
                spec = data["spec"]
                stem = sprite_key(spec["sprite"])
                out = ROOT / "exports" / stem
                out.mkdir(parents=True, exist_ok=True)
                f = out / f"{stem}.parts.json"
                f.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
                return self.send(200, {"path": rel_of(f)})
            if self.path == "/api/reveal":
                rel = data.get("path", "")
                tgt = (ROOT / rel) if rel else ROOT
                if not inside(tgt) or not tgt.exists():
                    return self.send(404, {"error": "找不到这个位置"})
                reveal(tgt)
                return self.send(200, {"ok": True})
            if self.path == "/api/start/open":
                im = start_image(data["path"])
                per, conf = grid_period(im)
                disp = im if max(im.size) <= 900 else im.resize((round(im.width * 900 / max(im.size)), round(im.height * 900 / max(im.size))), Image.LANCZOS)
                return self.send(200, {"size": list(im.size),
                                       "period": per, "confidence": conf,
                                       "suggest": int(round(im.height / per)) if per else None})
            if self.path == "/api/start/preview":
                sp, pal = start_preview(data["path"], int(data["height"]), int(data.get("colors", 32)), float(data.get("despeckle", 14)))
                return self.send(200, {"png": png_b64(sp), "size": list(sp.size), "colors": int(len(pal))})
            if self.path == "/api/start/save":
                # the browser sends the finished 1x sprite (resampled + hand-edited); only validate and store it
                import numpy as np
                im = Image.open(io.BytesIO(base64.b64decode(data["png"].split(",")[-1]))).convert("RGBA")
                a = np.asarray(im)
                if max(im.size) > 400:
                    return self.send(400, {"error": f"精灵太大（{im.width}×{im.height}），请把像素高度调小一些"})
                ncol = len(np.unique(a[a[..., 3] > 127][:, :3], axis=0))
                if ncol > 255:
                    return self.send(400, {"error": f"颜色太多（{ncol}），请把颜色数调小"})
                name = re.sub(r"[^A-Za-z0-9_一-鿿-]", "_", str(data.get("name", "sprite"))).strip("_")[:40] or "sprite"
                out = ROOT / "data/sprites"
                out.mkdir(parents=True, exist_ok=True)
                f = out / f"{name}.png"
                if f.exists() and not data.get("overwrite"):
                    return self.send(409, {"error": "exists", "path": rel_of(f)})
                im.save(f)
                return self.send(200, {"path": rel_of(f), "size": list(im.size), "colors": ncol})
            if self.path == "/api/upload":
                name = re.sub(r"[^A-Za-z0-9._一-鿿-]", "_", data["name"])[-60:] or "upload.png"      # keep Chinese letters: two different names must not collide
                out = ROOT / "data/inputs/uploads"
                out.mkdir(parents=True, exist_ok=True)
                (out / name).write_bytes(base64.b64decode(data["data"].split(",")[-1]))
                return self.send(200, {"path": f"data/inputs/uploads/{name}"})
            if self.path == "/api/influence":
                spec = data["spec"]
                check_sprite(spec["sprite"])
                spec["sprite"] = str(ROOT / spec["sprite"])
                heat, pose, peak, count = sprite_rig.motion_footprint(spec, data["part"])
                return self.send(200, {"heat": png_b64(heat), "pose": png_b64(pose),
                                       "peak": peak, "count": count})
            if self.path == "/api/fill":
                spec = data["spec"]
                check_sprite(spec["sprite"])
                spec["sprite"] = str(ROOT / spec["sprite"])
                guide = data.get("guide")
                pixels = sprite_rig.guided_repair(spec, guide) if guide else sprite_rig.repair_body(spec)
                return self.send(200, {"pixels": pixels})
            if self.path == "/api/export":
                spec = data["spec"]
                check_sprite(spec["sprite"])
                key = sprite_key(spec["sprite"])
                spec["sprite"] = str(ROOT / spec["sprite"])
                stem = key
                bg = data.get("bg") or None
                bg = tuple(int(bg[i:i + 2], 16) for i in (1, 3, 5)) if bg else None
                res = sprite_rig.export(spec, ROOT / "exports" / stem, name=stem, scale=int(data.get("scale", 4)),
                                        bg=bg, sheet=bool(data.get("sheet", True)), trim=bool(data.get("trim", False)))

                def rel(x):
                    return str(Path(x).resolve().relative_to(ROOT)).replace(chr(92), "/")
                out = {k: (rel(v) if k in ("gif", "sheet", "json") else v) for k, v in res.items()}
                return self.send(200, out)
            if self.path == "/api/styles":
                # the whole character animated in each style (real engine), for the style cards
                spec = data["spec"]
                check_sprite(spec["sprite"])
                spec["sprite"] = str(ROOT / spec["sprite"])
                spec["room"] = 0                               # the cards show the character, not the empty room around it
                tiles = {}
                for key, st in motion_presets.STYLES.items():
                    sp2 = dict(spec, frames=st["frames"], fps=st["fps"], sway=st["sway"], blink_period=st["blink"],
                               bob=dict(spec.get("bob", {}), amp=st["bob_amp"]), style={"amp": st["amp"], "soft": st["soft"]},
                               frame_edits=None, root_keys=None)
                    grids, pal = sprite_rig.render_frames(sp2)
                    ims = [sprite_rig.grid_to_p(g, pal, 1, (58, 60, 78)) for g in grids]
                    buf = io.BytesIO()
                    ims[0].save(buf, "GIF", save_all=True, append_images=ims[1:], duration=max(1, round(1000 / st["fps"])), loop=0, optimize=False)
                    tiles[key] = "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()
                return self.send(200, {"tiles": tiles})
            if self.path == "/api/tiles":
                # one small looping GIF per motion preset, rendered by the real engine on THIS part's own pixels;
                # every other part is frozen so only the chosen part moves
                spec = data["spec"]
                check_sprite(spec["sprite"])
                spec["sprite"] = str(ROOT / spec["sprite"])
                spec["room"] = 0                                   # the tiles are cut out around the part in drawing coordinates
                tgt = next(p for p in spec["parts"] if p["name"] == data["part"])
                pts = [(q[0], q[1]) for q in tgt["mask"]] + [(q[0], q[1]) for q in (tgt.get("px") or [])]
                if not pts:
                    return self.send(200, {"tiles": {}})
                M, pad_, box = sprite_rig.MARGIN, 7, 96
                x0, x1 = min(q[0] for q in pts) - pad_, max(q[0] for q in pts) + pad_
                y0, y1 = min(q[1] for q in pts) - pad_, max(q[1] for q in pts) + pad_
                fps = int(spec.get("fps", 10))
                tiles = {}
                for v in data["variants"]:
                    parts = []
                    for p in spec["parts"]:
                        if p["name"] == tgt["name"]:
                            p = dict(p, motion=v["motion"], root=v.get("root"), tip=v.get("tip"), path=v.get("path"), arrowAuto=False,
                                     pivot=v.get("pivot", p.get("pivot", [0, 0])), layer=v.get("layer", p.get("layer", "front")))
                        elif p["motion"].get("type") == "head":      # the head stays part of the body (eyes sit on it), just still
                            p = dict(p, motion={"type": "head", "lag": 0, "nod": 0, "sway": 0})
                        else:
                            p = dict(p, motion={"type": "none"})
                        if p.get("keys"):                         # the tiles show the motion style, not the poses
                            p = dict(p, keys=None)
                        parts.append(p)
                    # Eight frames truncate the hit-stop or collapse a held wave to two poses.
                    timed = v["motion"].get("action") in ("ribbon", "ripple")
                    count = max(2, min(32, int(spec.get("frames", 8)))) if timed else 8
                    grids, pal = sprite_rig.render_frames(dict(spec, parts=parts, frames=count, frame_edits=None, root_keys=None))
                    h, w = grids[0].shape
                    cx0, cx1, cy0, cy1 = max(0, x0 + M), min(w, x1 + M + 1), max(0, y0 + M), min(h, y1 + M + 1)
                    k = max(1, min(6, box // max(1, cx1 - cx0), box // max(1, cy1 - cy0)))
                    ims = [sprite_rig.grid_to_p(g[cy0:cy1, cx0:cx1], pal, k, (58, 60, 78)) for g in grids]
                    buf = io.BytesIO()
                    ims[0].save(buf, "GIF", save_all=True, append_images=ims[1:], duration=max(1, round(1000 / fps)), loop=0, optimize=False)
                    tiles[v["key"]] = "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()
                return self.send(200, {"tiles": tiles})
            if self.path in ("/api/render", "/api/save"):
                spec = data["spec"]
                stem = sprite_key(spec["sprite"])
                if self.path == "/api/save":
                    out = ROOT / "data/parts"
                    out.mkdir(parents=True, exist_ok=True)
                    (out / f"{stem}.parts.json").write_text(json.dumps(spec), encoding="utf-8")
                    return self.send(200, {"saved": f"data/parts/{stem}.parts.json"})
                check_sprite(spec["sprite"])
                spec["sprite"] = str(ROOT / spec["sprite"])
                # every frame side by side at 1x, inline: the page plays it itself (pause, step, slow motion, onion skin)
                before = io.BytesIO()
                png, rep = sprite_rig.preview_sheet(spec, source_png=before)
                raw = "data:image/png;base64," + base64.b64encode(before.getvalue()).decode() if before.tell() else None
                sheet = "data:image/png;base64," + base64.b64encode(png).decode()
                return self.send(200, {"sheet": sheet, "before": raw, "fps": int(spec.get("fps", 10)), "margin": sprite_rig.MARGIN + sprite_rig.room(spec), "report": rep})
        except Exception as e:  # report to the UI instead of dropping the connection
            return self.send(500, {"error": f"{type(e).__name__}: {e}"})
        return self.send(404, {"error": "not found"})


class Srv(ThreadingHTTPServer):
    """On Windows the default socket options let a second server bind a port that is already in use (and then the older
    one answers). Bind exclusively, so a second instance simply takes the next free port."""
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if os.name == "nt":
            import socket
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def install_samples():
    """First run: put the bundled sample characters (the author's own cat-maid sprite, and the author's own non-commercial fan-art
    sprite of Ellen with a shark tail) into the user's projects. A marker file keeps it from coming
    back after the user has deleted it."""
    marker = ROOT / ".samples_installed"
    src = paths.code_dir() / "samples"
    if marker.exists() or not src.is_dir():
        return
    try:
        for png in sorted(src.glob("*.png")):
            dst = ROOT / "data/sprites" / png.name
            if dst.exists():
                continue
            dst.write_bytes(png.read_bytes())
            sp = src / (png.stem + ".parts.json")
            if sp.exists():
                parts_file(rel_of(dst)).write_text(sp.read_text(encoding="utf-8"), encoding="utf-8")
        marker.write_text(version.VERSION, encoding="utf-8")
    except Exception as e:                                   # a failed sample must never stop the app
        print("sample install failed:", e, flush=True)


def make_server(port=9123):
    """A server on the first free port from `port` (Windows reserves port ranges that change between boots)."""
    install_samples()
    for pt in range(port, port + 30):
        try:
            return Srv(("127.0.0.1", pt), H), pt
        except OSError:
            continue
    raise SystemExit(f"no free port between {port} and {port + 29}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9123)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args()
    srv, port = make_server(a.port)
    url = f"http://127.0.0.1:{port}/"
    print(f"{version.APP_NAME} {version.VERSION}: {url}   (data: {ROOT})", flush=True)
    if a.open:
        import webbrowser
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    main()
