# Copyright 2026 PixelBreath contributors. Licensed under the Apache License, Version 2.0.
"""Part-based 2D rig for a clean pixel sprite.

The sprite is the single source of truth: parts are cut out of it with polygons, then moved with
pixel-safe transforms (rotation = 8x nearest upscale, rotate, block-majority downscale, so no new
colours appear and edges stay crisp). Output frames always use exactly the sprite's palette.

python tools/sprite_rig.py data/inputs/catmaid_sprite_128.png out/rig --frames 8 --fps 10
"""
import argparse
import hashlib
import io
import json
import math
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import curve_ink  # noqa: E402
import ink_lines  # noqa: E402
import part_shadow  # noqa: E402
import underpaint  # noqa: E402
import part_actions  # noqa: E402
from normalize_sprite import preview  # noqa: E402

U = 8          # supersampling factor for rotation
MARGIN = 6     # transparent margin so parts can swing/bob outside the original canvas


# ---------- several cores at once ----------
# The physics parts of a character, and the frames of one part, do not depend on each other: they are worked out in
# threads (numpy lets go of the interpreter lock while it computes). Every piece runs the same code on the same inputs
# as one after the other, and the results are put back in order, so the pixels do not change.
# PIXELBREATH_THREADS=1 turns it off; one core is left free for the window.
def _workers():
    try:
        n = int(os.environ.get("PIXELBREATH_THREADS", "0"))
    except ValueError:
        n = 0
    return n if n > 0 else max(1, min(8, (os.cpu_count() or 2) - 1))


WORKERS = _workers()
_POOLS = {}
_POOLS_LOCK = threading.Lock()
_IN_POOL = threading.local()


def pmap(fn, items, level="frame"):
    """[fn(x) for x in items], spread over threads. Each level has a pool of its own, so a "part" task may wait on
    "frame" tasks; a task never waits on its own level (nested calls at the same level just run in that thread)."""
    items = list(items)
    if WORKERS <= 1 or len(items) < 2 or getattr(_IN_POOL, level, False):
        return [fn(x) for x in items]
    with _POOLS_LOCK:
        pool = _POOLS.get(level)
        if pool is None:
            pool = _POOLS[level] = ThreadPoolExecutor(WORKERS, thread_name_prefix=f"rig-{level}")

    def run(x):
        setattr(_IN_POOL, level, True)
        return fn(x)
    return list(pool.map(run, items))


# ---------- rig definition for the cat-maid sprite (coordinates are in sprite pixels) ----------
RIG = {
    "arm_L": {  # raised left paw: fist + cuff + forearm, rotates around the elbow
        "polygon": [(0, 41), (14, 41), (14, 56), (12, 60), (10, 68), (3, 68), (0, 60)],
        "pivot": (7.0, 66.0), "z": 20},
    "ponytail": {  # side ponytail, rotates around where it leaves the bow
        "polygon": [(50, 12), (64, 12), (64, 48), (51, 48), (51, 38), (50, 30)],
        "pivot": (50.0, 20.0), "z": 5},
}
EYES = [(17, 32, 22, 36), (30, 32, 35, 36)]   # x0, y0, x1, y1 inclusive boxes
BOB_BELOW = 86                                 # rows above this move with the breathing bob


def poly_mask(shape, poly):
    m = Image.new("1", (shape[1], shape[0]), 0)
    ImageDraw.Draw(m).polygon(poly, fill=1)
    return np.asarray(m, bool)


def to_index(img):
    a = np.asarray(img.convert("RGBA"))
    op = a[..., 3] > 127
    cols = a[op][:, :3]
    pal, inv = np.unique(cols, axis=0, return_inverse=True)
    g = -np.ones(a.shape[:2], int)
    g[op] = inv.reshape(-1)
    return g, pal.astype(np.uint8)


ROOM_MAX = 96


def room(spec):
    """Extra transparent pixels on every side of the frame (spec["room"]), so posed parts can reach past the drawing."""
    try:
        return max(0, min(ROOM_MAX, int(spec.get("room") or 0)))
    except (TypeError, ValueError):
        return 0


def with_room(spec):
    """The spec with every sprite coordinate moved by room(spec), as if the drawing had that much empty space around it.
    Frame coordinates (frame_edits, hand-drawn frames) are already in the bigger frame and stay as they are."""
    r = room(spec)
    if not r or spec.get("_room") is not None:
        return spec

    def pt(q):
        return [q[0] + r, q[1] + r] + list(q[2:])

    def pts(a):
        return [pt(q) for q in a] if a else a
    parts = []
    for p in spec["parts"]:
        q = dict(p, mask=pts(p.get("mask") or []))
        pv = p.get("pivot")
        if pv and (pv[0] or pv[1]):                       # [0, 0] means "no pivot set"
            q["pivot"] = pt(pv)
        for k in ("root", "tip"):
            if p.get(k):
                q[k] = pt(p[k])
        for k in ("path", "px"):
            if p.get(k):
                q[k] = pts(p[k])
        if p.get("lids"):
            q["lids"] = [pts(ln) for ln in p["lids"]]
        parts.append(q)
    out = dict(spec, parts=parts, _room=r)
    if spec.get("bob"):
        b = dict(spec["bob"])
        if b.get("below_row") is not None:
            b["below_row"] = b["below_row"] + r
        if b.get("mask"):
            b["mask"] = pts(b["mask"])
        out["bob"] = b
    if spec.get("body_ov"):
        out["body_ov"] = pts(spec["body_ov"])
    if spec.get("wind_src"):
        out["wind_src"] = pt(spec["wind_src"])
    return out


def load_sprite(spec):
    """Index grid and palette of the spec's drawing, with the room of with_room() around it."""
    g, pal = to_index(Image.open(spec["sprite"]))
    r = spec.get("_room") or 0
    if r:
        g = np.pad(g, r, constant_values=-1)
    return g, pal


def dilate_cross(mk):
    """One step of 4-neighbour dilation (numpy only; same as scipy's binary_dilation with its default cross)."""
    n = mk.copy()
    n[1:] |= mk[:-1]
    n[:-1] |= mk[1:]
    n[:, 1:] |= mk[:, :-1]
    n[:, :-1] |= mk[:, 1:]
    return n


def gauss_blur_hw(a, sigma):
    """Gaussian blur over the last two axes (edge values repeated), numpy only; matches scipy.ndimage.gaussian_filter."""
    r = int(4.0 * sigma + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    for axis in (-2, -1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        ap = np.pad(a, pad, mode="edge")
        n = a.shape[axis]
        a = sum(k[i] * np.take(ap, np.arange(i, i + n), axis=axis) for i in range(len(k)))
    return a


def pad(g, m=MARGIN, val=-1):
    return np.pad(g, m, constant_values=val)


def _transform_core(g, ops):
    """The supersampled rotation of one raster (see transform_chain); only the colours present are counted.
    Same arithmetic as the plain version (upsample g U x U, inverse-map every sub-pixel, round), arranged to be cheap:
    the coordinates are row + column sums instead of whole grids, the first turn reads g directly (sub-pixel // U)
    instead of an upsampled copy, and the colour indices travel as int16."""
    H, W = g.shape
    small = g.size and g.min() >= -1 and g.max() < 32767
    src = g.astype(np.int16) if small else g
    big = None                                             # None: still g itself (sub-pixel (y, x) is g[y // U, x // U])
    xcol, yrow = np.arange(W * U), np.arange(H * U)
    for pivot, angle_deg in ops:
        th = math.radians(angle_deg)
        c, s_ = math.cos(th), math.sin(th)
        px, py = (pivot[0] + 0.5) * U, (pivot[1] + 0.5) * U
        dxc, dyr = xcol - px, yrow - py
        xs = (c * dxc)[None, :] + (s_ * dyr)[:, None] + px        # inverse rotation, element for element as before
        ys = (-s_ * dxc)[None, :] + (c * dyr)[:, None] + py
        xi, yi = np.round(xs - 0.5).astype(np.int32), np.round(ys - 0.5).astype(np.int32)
        del xs, ys
        ok = (xi >= 0) & (xi < W * U) & (yi >= 0) & (yi < H * U)
        np.clip(xi, 0, W * U - 1, out=xi)
        np.clip(yi, 0, H * U - 1, out=yi)
        got = src[yi // U, xi // U] if big is None else big[yi, xi]
        big = np.where(ok, got, np.array(-1, got.dtype))
    if big is None:
        big = np.repeat(np.repeat(src, U, 0), U, 1)
    blk = big.reshape(H, U, W, U).transpose(0, 2, 1, 3).reshape(H, W, U * U)
    opaque = (blk >= 0).sum(-1) >= int(0.45 * U * U)     # slightly generous so 1px lines survive
    res = -np.ones((H, W), int)
    if opaque.any():
        # the most frequent colour of every opaque block, counted in one pass (ties: the lowest colour index, as before)
        cols = np.unique(g[g >= 0])
        K = len(cols)
        sub = blk[opaque]                                    # (P, U*U)
        rank = np.searchsorted(cols, np.maximum(sub, cols[0]))
        rank = np.where(sub >= 0, rank, K)                   # transparent samples go to an extra bin
        P = len(sub)
        counts = np.bincount((np.arange(P)[:, None] * (K + 1) + rank).ravel(), minlength=P * (K + 1)).reshape(P, K + 1)
        res[opaque] = cols[counts[:, :K].argmax(-1)]
    return res


def transform_chain(g, ops, dx=0, dy=0):
    """Apply rotations in order (child first, then its parents) on the supersampled raster and
    downsample once, so a whole chain costs only one rounding step.
    ops: [((px, py), angle_deg), ...]   pixel-safe: nearest upscale -> inverse-mapped rotations ->
    block majority (no new colours, edges stay crisp).
    Only the box the part occupies (plus what the turn can sweep) is processed: a part is a small piece of a big canvas."""
    H, W = g.shape
    rot = [(p, a) for p, a in ops if a]
    ys_, xs_ = np.nonzero(g >= 0)
    if not rot or not len(ys_):
        res = g.copy()
    else:
        # where the part can be at any step of the chain: its box, turned about each pivot in turn (both ways, so the
        # sign convention cannot matter), plus a few pixels for the rounding. Everything outside stays transparent, so
        # cropping to this box gives the same pixels as working on the whole canvas -- at a fraction of the cost when a
        # small part turns a long way (a posed arm used to supersample the entire canvas).
        bx0, bx1, by0, by1 = float(xs_.min()), float(xs_.max()) + 1.0, float(ys_.min()), float(ys_.max()) + 1.0
        ux0, ux1, uy0, uy1 = bx0, bx1, by0, by1
        for p, a in rot:
            cx_, cy_ = p[0] + 0.5, p[1] + 0.5
            c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a))
            pts = [(c * (x - cx_) + sg * s_ * (y - cy_) + cx_, -sg * s_ * (x - cx_) + c * (y - cy_) + cy_)
                   for x in (bx0, bx1) for y in (by0, by1) for sg in (1, -1)]
            bx0, bx1 = min(q[0] for q in pts), max(q[0] for q in pts)
            by0, by1 = min(q[1] for q in pts), max(q[1] for q in pts)
            ux0, ux1, uy0, uy1 = min(ux0, bx0), max(ux1, bx1), min(uy0, by0), max(uy1, by1)
        x0, x1 = max(0, int(math.floor(ux0)) - 3), min(W, int(math.ceil(ux1)) + 3)
        y0, y1 = max(0, int(math.floor(uy0)) - 3), min(H, int(math.ceil(uy1)) + 3)
        sub = _transform_core(g[y0:y1, x0:x1], [((p[0] - x0, p[1] - y0), a) for p, a in rot])
        res = -np.ones((H, W), int)
        res[y0:y1, x0:x1] = sub
    if dx or dy:
        res = np.roll(np.roll(res, dy, 0), dx, 1)
    return res


def transform(g, pivot, angle_deg, dx=0, dy=0):
    """Single rotation (kept for callers that do not need chains)."""
    return transform_chain(g, [(pivot, angle_deg)], dx, dy)


def shift_nowrap(g, dx, dy):
    """Move a raster by whole pixels; what leaves the canvas is gone (np.roll would bring it back on the other side)."""
    dx, dy = int(dx), int(dy)
    if not dx and not dy:
        return g
    H, W = g.shape
    out = -np.ones_like(g)
    if abs(dx) >= W or abs(dy) >= H:
        return out
    out[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] = g[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]
    return out


# ---------------------------------------------------------------------------------------------
# Poses set by hand: part["keys"] = [{"f": frame, "a": degrees, "x": dx, "y": dy, "e": "ease" | "linear" | "hold"}, ...]
# On top of everything else the part does, it is turned by a about its pivot and moved by (x, y) (whole pixels, y down).
# Between keys the pose is tweened ("e" of the key the stretch starts from); the loop wraps round, so the last key
# tweens back to the first. A part hanging from a posed part (part["parent"]) goes along with it.
# ---------------------------------------------------------------------------------------------
POSABLE = ("swing", "none", "track", "wave", "phys", "squeeze", "action")     # the parts drawn on their own (the rest is painted into the body)


def pose_pivots(spec):
    """{name: [x, y]} where every posable part turns, in frame pixels (margin included) -- for the editor's handles."""
    spec = with_room(spec)
    g, pal = load_sprite(spec)
    pal, layers = build_layers(g, pal, spec)
    g0, masks = pad(g), spec_masks(spec, g.shape)
    out, bones = {}, {}
    for p in spec["parts"]:
        if p["motion"].get("type") not in POSABLE or not masks[p["name"]].any():
            continue
        pcs = {p["name"]: layers[p["name"]] if p["name"] in layers else np.where(masks[p["name"]], g0, -1)}
        x, y = pose_pivot(p, masks, pcs)
        out[p["name"]] = [round(x, 2), round(y, 2)]
        bone = bone_points(p, masks, pcs, (x, y))
        if bone is not None:
            bones[p["name"]] = [[round(float(a), 2), round(float(b), 2)] for a, b in bone]
    return out, bones


def pose_keys(part, n):
    """The part's keys, one per frame, sorted, frames taken round the loop."""
    ks = {}
    for k in part.get("keys") or []:
        try:
            f = int(k.get("f", 0)) % max(1, n)
        except (TypeError, ValueError):
            continue
        ks[f] = dict(k, f=f)
    return [ks[f] for f in sorted(ks)]


def pose_at(keys, f, n):
    """(angle, dx, dy) at frame position f (may be fractional) of an n-frame loop."""
    if not keys:
        return 0.0, 0.0, 0.0

    def val(k):
        return float(k.get("a") or 0.0), float(k.get("x") or 0.0), float(k.get("y") or 0.0)
    if len(keys) == 1:
        return val(keys[0])
    f = f % n
    j = len(keys) - 1                                    # before the first key: still on the stretch from the last one
    for idx, k in enumerate(keys):
        if k["f"] <= f:
            j = idx
    k0, k1 = keys[j], keys[(j + 1) % len(keys)]
    span = (k1["f"] - k0["f"]) % n or n
    u = ((f - k0["f"]) % n) / span
    e = k0.get("e", "ease")
    if e == "hold":
        u = 0.0
    elif e != "linear":
        u = u * u * (3.0 - 2.0 * u)
    a, b = val(k0), val(k1)
    return tuple(p + (q - p) * u for p, q in zip(a, b))


# The whole character (spec["root_keys"], same keys as a part's, only x / y used): every frame is moved by whole
# pixels -- the weight shifting back before a blow and lunging into it. Physics parts trail behind the move.
def root_keys(spec, n):
    return pose_keys({"keys": spec.get("root_keys")}, n)


def root_px(keys, i, n):
    """Whole-pixel (dx, dy) of the whole character on frame i (rounded half up, like the editor)."""
    if not keys:
        return 0, 0
    _, x, y = pose_at(keys, i, n)
    return int(math.floor(x + 0.5)), int(math.floor(y + 0.5))


def bends_at(keys, f, n, segs):
    """The bends (degrees, one per inner joint: segs - 1 of them) at frame position f, tweened like pose_at."""
    nb = max(0, segs - 1)
    if not keys or not nb:
        return [0.0] * nb

    def val(k):
        b = list(k.get("b") or [])[:nb]
        return [float(v or 0.0) for v in b] + [0.0] * (nb - len(b))
    if len(keys) == 1:
        return val(keys[0])
    f = f % n
    j = len(keys) - 1
    for idx, k in enumerate(keys):
        if k["f"] <= f:
            j = idx
    k0, k1 = keys[j], keys[(j + 1) % len(keys)]
    span = (k1["f"] - k0["f"]) % n or n
    u = ((f - k0["f"]) % n) / span
    e = k0.get("e", "ease")
    if e == "hold":
        u = 0.0
    elif e != "linear":
        u = u * u * (3.0 - 2.0 * u)
    return [p + (q - p) * u for p, q in zip(val(k0), val(k1))]


SUB = 3                                                  # fine segments per joint segment: a bend is spread over three


def part_segs(p):
    try:
        return max(2, min(12, int(p.get("segs") or 3)))
    except (TypeError, ValueError):
        return 3


def is_rigid(part):
    return part["motion"].get("rigid", part.get("preset") == "pendulum")


def bone_points(p, masks, pcs, piv):
    """Rest bone of a bendable part, resampled to segs * SUB fine segments (padded coordinates), or None if the part
    cannot bend (rigid parts). A drawn curve bone is followed; otherwise a straight line from the pivot to the far end."""
    t = p["motion"].get("type")
    if (t == "phys" and is_rigid(p)) or t not in ("phys", "none", "action"):
        return None
    mk = pcs[p["name"]] >= 0 if pcs is not None and p["name"] in pcs else masks[p["name"]]
    if not mk.any():
        return None
    cv = curve_skeleton(p) if t in ("phys", "action") else None
    if cv is not None:
        pts = np.vstack([cv[0], cv[0][-1] + cv[1][-1]])
    elif t in ("phys", "action"):
        P, a, _, L = phys_geometry(mk, p)
        pts = np.array([P, P + a * L])
    else:
        ys, xs = np.nonzero(mk)
        d = (xs - piv[0]) ** 2 + (ys - piv[1]) ** 2
        k = int(np.argmax(d))
        pts = np.array([[piv[0], piv[1]], [float(xs[k]), float(ys[k])]])
    seg = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < 2:
        return None
    F = part_segs(p) * SUB
    if t == "action" and p["motion"].get("action") == "hinge":
        # Place the hinge at an exact arc length, keeping all segments
        # before and after it ordered even when the handle is near an end.
        k, fraction = part_actions.hinge(p["motion"], part_segs(p))
        s = np.interp(np.arange(F+1), [0,k*SUB,F], [0,cum[-1]*fraction,cum[-1]])
    else:
        s = np.linspace(0, cum[-1], F + 1)
    return np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], 1)


def fine_angles(a, bends, F, focus=50):
    """Turn at every fine joint (0 = the root): the root turn a, and each joint's bend spread 1/4, 1/2, 1/4 round it."""
    side = .5 * (1 - float(np.clip(focus, 0, 100))/100)
    out = [0.0] * F
    out[0] += a
    for j, b in enumerate(bends, 1):
        c = j * SUB
        for k, w in ((c - 1, side), (c, 1-2*side), (c + 1, side)):
            if 0 < k < F:
                out[k] += w * b
    return out


def posed_bone(bone, angles):
    """Joint positions after turning every fine segment by the running sum of the angles."""
    Q = [np.array(bone[0], float)]
    phi = 0.0
    for j in range(len(bone) - 1):
        phi += angles[j]
        v = rot_vec(bone[j + 1] - bone[j], phi)
        Q.append(Q[-1] + np.array(v))
    return np.array(Q)


BEND_U = 4


def bend_part(g, bone, angles, ink=None, action=None):
    """Bend a part's pixels along its bone. Every pixel belongs to the nearest fine segment and turns with it (backward
    mapped on a supersampled grid, block majority: no new colours, crisp edges). Where a bend opens a gap on its outer
    side, the segments next to the joint reach a little past it to fill it."""
    H, W = g.shape
    ys, xs = np.nonzero(g >= 0)
    if not len(ys) or not any(angles):
        return ink.draw(ink.fabric, lambda y, x: (y, x)) if isinstance(ink, curve_ink.Binding) else g
    if isinstance(ink, curve_ink.Binding):
        g = ink.fabric
    F = len(bone) - 1
    A, B = bone[:-1], bone[1:]
    d = B - A
    ln2 = np.maximum((d ** 2).sum(1), 1e-9)
    px, py = xs.astype(float), ys.astype(float)
    t = np.clip(((px[None] - A[:, 0, None]) * d[:, 0, None] + (py[None] - A[:, 1, None]) * d[:, 1, None]) / ln2[:, None], 0, 1)
    dist = np.hypot(px[None] - (A[:, 0, None] + t * d[:, 0, None]), py[None] - (A[:, 1, None] + t * d[:, 1, None]))
    own_i = dist.argmin(0)
    own = -np.ones((H, W), int)
    own[ys, xs] = own_i
    thick = float(dist.min(0).max()) + 1.0               # how far the part reaches from its bone
    Q = posed_bone(bone, angles)
    phis = np.cumsum(angles)
    widths = part_actions.joint_width(angles, action) if action else None
    normals = np.column_stack((-d[:,1],d[:,0]))/np.sqrt(ln2)[:,None]

    if widths is not None:
        # Bound foreshortening by each segment's actual transverse span.
        side = (px-A[own_i,0])*normals[own_i,0]+(py-A[own_i,1])*normals[own_i,1]
        lo,hi = np.full(F,np.inf),np.full(F,-np.inf)
        np.minimum.at(lo,own_i,side)
        np.maximum.at(hi,own_i,side)
        widths = np.maximum(widths,3/np.maximum(3,hi-lo+1))

    def cross(j, x, y, inverse=False):
        if widths is None:
            return x,y
        nx,ny = normals[j,0],normals[j,1]
        gain = 1/widths[j] if inverse else widths[j]
        delta = (nx*x+ny*y)*(gain-1)
        return x+nx*delta,y+ny*delta

    U = BEND_U
    allx, ally = [float(xs.min()), float(xs.max() + 1)], [float(ys.min()), float(ys.max() + 1)]
    for j in range(F):                                   # the box the bent part can occupy
        sel = own_i == j
        if not sel.any():
            continue
        for cx in (px[sel].min() - 1, px[sel].max() + 1):
            for cy in (py[sel].min() - 1, py[sel].max() + 1):
                v = rot_vec(cross(j, cx - A[j, 0], cy - A[j, 1]), phis[j])
                allx.append(Q[j, 0] + v[0])
                ally.append(Q[j, 1] + v[1])
    x0, x1 = max(0, int(math.floor(min(allx))) - 2), min(W, int(math.ceil(max(allx))) + 3)
    y0, y1 = max(0, int(math.floor(min(ally))) - 2), min(H, int(math.ceil(max(ally))) + 3)
    hb, wb = y1 - y0, x1 - x0
    if hb <= 0 or wb <= 0:
        return -np.ones_like(g)
    big = -np.ones((hb * U, wb * U), int)
    # Restrict each inverse pass to the transformed footprint of the
    # owner segments it can sample. Long diagonal limbs otherwise allocate
    # full bounding-box float arrays twice for every fine segment.
    x_centres = x0 + (np.arange(wb * U) + .5) / U - .5
    y_centres = y0 + (np.arange(hb * U) + .5) / U - .5
    for exact in (False, True):
        for j in range(F):
            sel = own_i == j if exact else np.abs(own_i - j) == 1
            if not sel.any():
                continue
            c, s_ = math.cos(math.radians(-phis[j])), math.sin(math.radians(-phis[j]))
            ox, oy = cross(j, px[sel] - A[j, 0], py[sel] - A[j, 1])
            tx = Q[j, 0] + c * ox + s_ * oy
            ty = Q[j, 1] - s_ * ox + c * oy
            # A rotated unit pixel extends at most sqrt(2)/2 along either axis.
            left, right = np.searchsorted(x_centres, [tx.min()-1, tx.max()+1])
            top, bottom = np.searchsorted(y_centres, [ty.min()-1, ty.max()+1])
            if left >= right or top >= bottom:
                continue
            tile = big[top:bottom, left:right]
            rx = x_centres[None, left:right] - Q[j, 0]
            ry = y_centres[top:bottom, None] - Q[j, 1]
            sx, sy = cross(j,c*rx-s_*ry,s_*rx+c*ry,True)
            sx, sy = sx+A[j,0], sy+A[j,1]
            xi, yi = np.floor(sx + 0.5).astype(int), np.floor(sy + 0.5).astype(int)
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            o = np.full(xi.shape, -2)
            o[ok] = own[yi[ok], xi[ok]]
            if exact:
                hit = o == j
            else:                                         # a neighbour's pixels near the shared joint
                near = np.zeros(xi.shape, bool)
                if j > 0:
                    near |= (o == j - 1) & (np.hypot(sx - A[j, 0], sy - A[j, 1]) <= thick)
                if j < F - 1:
                    near |= (o == j + 1) & (np.hypot(sx - B[j, 0], sy - B[j, 1]) <= thick)
                hit = near & (tile < 0)
            if hit.any():
                tile[hit] = g[yi[hit], xi[hit]]
    blk = big.reshape(hb, U, wb, U).transpose(0, 2, 1, 3).reshape(hb, wb, U * U)
    opaque = (blk >= 0).sum(-1) >= int(0.45 * U * U)
    res = -np.ones((H, W), int)
    if opaque.any():
        cols = np.unique(g[g >= 0])
        K = len(cols)
        sub = blk[opaque]
        rank = np.where(sub >= 0, np.searchsorted(cols, np.maximum(sub, cols[0])), K)
        P_ = len(sub)
        cnt = np.bincount((np.arange(P_)[:, None] * (K + 1) + rank).ravel(), minlength=P_ * (K + 1)).reshape(P_, K + 1)
        box = res[y0:y1, x0:x1]
        box[opaque] = cols[cnt[:, :K].argmax(-1)]
    if ink is not None:
        def project(y,x):
            j = own[np.rint(y).astype(int), np.rint(x).astype(int)]
            a = np.deg2rad(phis[j])
            dx,dy = cross(j,x-A[j,0],y-A[j,1])
            return (Q[j,1]+np.sin(a)*dx+np.cos(a)*dy,
                    Q[j,0]+np.cos(a)*dx-np.sin(a)*dy)
        return ink_lines.restore(g,res,ink,project)
    return res


def rot_vec(v, deg):
    """Turn a vector the way transform_chain turns a picture (screen coordinates, y down)."""
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    return c * v[0] - s * v[1], s * v[0] + c * v[1]


def part_parents(part, byname):
    seen = {part["name"]}
    parent = byname.get(part.get("parent"))
    while parent is not None and parent["name"] not in seen:
        yield parent
        seen.add(parent["name"])
        parent = byname.get(parent.get("parent"))


def attachment_owner(part, setting, byname):
    owner = part
    for parent in part_parents(part, byname):
        if owner.get(setting) is not None:
            break
        owner = parent
    return owner


def pose_chain(spec, part, own=True):
    """[(pivot, keys)] of the part itself (own) and every posed part it hangs from, child first."""
    poses = spec.get("_pose") or {}
    if not poses:
        return []
    byname = {p["name"]: p for p in spec["parts"]}
    out, q, seen = [], part, set()
    while q is not None and q["name"] not in seen:
        seen.add(q["name"])
        ps = poses.get(q["name"])
        if ps and (own or q is not part):
            out.append((ps["piv"], ps["keys"]))
        q = byname.get(q.get("parent"))
    return out


def pose_pivot(p, masks, pcs=None):
    """Where a part turns when it is posed (padded coordinates): a physics part about the root of its arrow (as its
    physics does), any other about its pivot, else the middle of its top pixels."""
    if p["motion"].get("type") in ("phys", "action"):
        mk = pcs[p["name"]] >= 0 if pcs is not None and p["name"] in pcs else masks[p["name"]]
        P = phys_geometry(mk, p)[0]
        return float(P[0]), float(P[1])
    a = part_anchor(p, masks)
    return (float(a[0]), float(a[1])) if a is not None else (0.0, 0.0)


def action_interior(base, hole, selected):
    """Only fill connected cuts enclosed by body pixels, at any size.

    A cut touching transparent background, a manually erased cell or a
    different cut stays on the original limited-reach path.
    """
    active = hole & selected
    if not active.any():
        return active
    # Work on the cut only. A full-frame flood from the canvas edges would
    # miss transparent islands, for example between a raised arm and a face.
    outside = (base < 0) & ~active
    starts = active & dilate_cross(outside)
    starts[[0,-1],:] |= active[[0,-1],:]
    starts[:,[0,-1]] |= active[:,[0,-1]]
    if not starts.any():
        return active
    todo = np.pad(active, 1)
    stack = np.flatnonzero(np.pad(starts, 1)).tolist()
    width = todo.shape[1]
    flat = todo.ravel()
    while stack:
        i = stack.pop()
        if flat[i]:
            flat[i] = False
            stack.extend(j for j in (i-1, i+1, i-width, i+width) if flat[j])
    return todo[1:-1,1:-1]


def inpaint_holes(base, hole, reach=2):
    """Continue matching rows and columns, then grow neighbouring colours into the remaining gaps.

    A finite reach limits the growth from known pixels or a supported continuation. Unbounded
    growth is used by the explicit repair tool. Pixels outside the supplied gap remain untouched.
    """
    out = base.copy()
    pending = hole & (base < 0)
    if not pending.any() or reach == 0:
        return out

    # Where both ends of a gap agree, carry that colour across it before growing the surrounding
    # colour blocks. If two lines cross, prefer the shorter continuation.
    spans = np.full(base.shape, max(base.shape) + 1, dtype=int)
    for source, gaps, dest, lengths in ((base, pending, out, spans), (base.T, pending.T, out.T, spans.T)):
        for y in np.flatnonzero(gaps.any(axis=1)):
            edges = np.flatnonzero(np.diff(np.r_[False, gaps[y], False]))
            for left, right in zip(edges[::2], edges[1::2]):
                if left == 0 or right == source.shape[1]:
                    continue
                color = source[y, left - 1]
                if color >= 0 and color == source[y, right]:
                    width = right - left
                    better = lengths[y, left:right] > width
                    dest[y, left:right][better] = color
                    lengths[y, left:right][better] = width

    # Advance one layer at a time so colours have the same reach in every direction.
    grid = np.pad(out, 1, constant_values=-1)
    waiting = np.pad(pending & (out < 0), 1)
    front = np.flatnonzero(waiting & dilate_cross(grid >= 0)).tolist()
    waiting = waiting.ravel()
    pixels = grid.ravel()
    stride = grid.shape[1]
    steps = 0
    while front and (reach is None or steps < reach):
        colors = []
        for i in front:
            nearby = [int(pixels[j]) for j in (i - stride, i + stride, i - 1, i + 1) if pixels[j] >= 0]
            colors.append(max(nearby, key=nearby.count))
        pixels[front] = colors
        waiting[front] = False
        front = list({j for i in front for j in (i - stride, i + stride, i - 1, i + 1) if waiting[j]})
        steps += 1
    return grid[1:-1, 1:-1]


def composite(layers):
    out = -np.ones_like(layers[0])
    for g in layers:
        m = g >= 0
        out[m] = g[m]
    return out


def eye_boxes(mask):
    """Bounding boxes (x0, y0, x1, y1) of the 4-connected components of a boolean mask."""
    H, W = mask.shape
    seen = np.zeros_like(mask)
    boxes = []
    for y0, x0 in zip(*np.where(mask)):
        if seen[y0, x0]:
            continue
        st, xs, ys = [(y0, x0)], [], []
        while st:
            y, x = st.pop()
            if not (0 <= y < H and 0 <= x < W) or seen[y, x] or not mask[y, x]:
                continue
            seen[y, x] = True
            xs.append(x), ys.append(y)
            st += [(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


def blink(g, pal, boxes, closed, only=None, lids=None):
    """Close the eyes. closed: 0 = open, 1 = half, 2 = closed.
    Per eye (painted pieces closer than 2 px are one eye) the lid line runs through the eye a fixed share of the way from
    its top edge to its bottom edge in every column, smoothed: a tilted eye gets a tilted lid. Closed: the whole eye
    becomes skin under the line; half: only what is above the line, the lower iris stays.
    Both eyes share one skin and one lid colour (see _eye_skin / _lid_colour).
    lids: hand-drawn closed-lid lines (lists of (x, y) grid pixels). An eye a line runs across closes exactly along it;
    half closed, its lid sits halfway between the eye's top edge and that line."""
    if closed <= 0:
        return g
    g = g.copy()
    light = pal.astype(int).sum(1)
    H, W = g.shape
    if only is not None and only.any():
        groups = [c & only for c in _components(dilate_cross(dilate_cross(only)))]
        groups = [c for c in groups if c.any()]
    else:
        only = None
        groups = []
        for (x0, y0, x1, y1) in boxes:
            c = np.zeros(g.shape, bool); c[y0:y1 + 1, x0:x1 + 1] = True; groups.append(c)
    eyes = []
    for eye in groups:
        ys, xs = np.where(eye)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        ring = g[max(0, y0 - 3):y1 + 4, max(0, x0 - 3):x1 + 4]
        if not (ring >= 0).any():            # nothing drawn around this eye (e.g. it sits on a layer that was cut away)
            continue
        span = {x: (int(np.where(eye[:, x])[0].min()), int(np.where(eye[:, x])[0].max())) for x in range(x0, x1 + 1) if eye[:, x].any()}
        eyes.append((eye, (x0, y0, x1, y1), span))
    if not eyes:
        return g
    allm = np.zeros(g.shape, bool)
    for e in eyes:
        allm |= e[0]
    ys, xs = np.where(allm)
    face = g[max(0, ys.min() - 10):ys.max() + 11, max(0, xs.min() - 10):xs.max() + 11]
    face_m = allm[max(0, ys.min() - 10):ys.max() + 11, max(0, xs.min() - 10):xs.max() + 11]
    around = face[(face >= 0) & ~face_m]                 # the face (and hair) around the eyes, not the eyes
    skin = _eye_skin(g, eyes, light, around)
    lid = _lid_colour(g, eyes, light, around)
    for eye, (x0, y0, x1, y1), span in eyes:
        hand = _hand_lid(lids, span)
        if hand is None:
            pts = _lid_line(span, 0.6 if closed == 2 else 0.34)
        elif closed == 2:
            pts = hand
        else:
            gy = {}
            for x, y in hand:
                gy.setdefault(x, []).append(y)
            half = {x: (t, int(round(sum(gy[x]) / len(gy[x])))) for x, (t, b) in span.items() if x in gy}
            half = {x: (t, max(t, yb)) for x, (t, yb) in half.items()}
            pts = _lid_line(half, 0.5) if half else _lid_line(span, 0.34)
        sel = eye.copy()
        if only is not None:
            # white highlights / eye-white pixels right next to the painted pixels (they are light, not hair): skin too
            near = dilate_cross(eye) & ~only
            near &= (g >= 0) & (light[np.maximum(g, 0)] > 480)
            near[:y0, :] = False
            near[y1 + 2:, :] = False
            near[:, :max(0, x0 - 1)] = False
            near[:, x1 + 2:] = False
            sel |= near
            # a highlight / eye-white pixel the brush missed: brighter than the skin, inside the eye's box -> skin too
            box = np.zeros(g.shape, bool); box[y0:y1 + 1, x0:x1 + 1] = True
            sel |= box & (g >= 0) & (light[np.maximum(g, 0)] > light[skin]) & ~only
        if closed == 1:
            low = {}
            for x, y in pts:
                low[x] = max(low.get(x, -1), y)
            above = np.zeros(g.shape, bool)
            for x, y in low.items():
                above[:y, x] = True
            sel &= above
        g[sel] = skin
        line = np.zeros(g.shape, bool)
        for x, y in pts:
            if 0 <= y < H and 0 <= x < W:
                line[y, x] = True
        if only is not None and not (hand is not None and closed == 2):
            line &= eye | sel | (g == skin)     # on the eye or on skin, never over hair (a hand-drawn lid goes where drawn)
        g[line & (g >= 0)] = lid
    return g


def _hand_lid(lids, span):
    """The hand-drawn lid line for one eye: every drawn line that mostly runs over this eye's columns, joined."""
    if not lids:
        return None
    xs = set(span)
    pts = []
    for ln in lids:
        if not ln:
            continue
        over = sum(1 for x, y in ln if x in xs)
        if over >= max(2, 0.4 * len(set(x for x, y in ln))):
            pts += [(int(x), int(y)) for x, y in ln]
    return pts or None


def _eye_skin(g, eyes, light, around):
    """The skin colour to close the eyes with. Candidates: the light colours just below the eyes (the cheeks: skin far
    more often than the sides or the top, where bangs touch the eyes). Each is weighted by how common it is on the whole
    face around the eyes, so a small blush under the eyes loses to the real skin. Fallback: the most common light colour
    around the eyes."""
    H = g.shape[0]
    below = []
    for eye, _, span in eyes:
        for x, (t, b) in span.items():
            for y in (b + 1, b + 2):
                if y < H and not eye[y, x] and g[y, x] >= 0 and light[g[y, x]] > 380:
                    below.append(int(g[y, x]))
    if below:
        return int(max(set(below), key=lambda c: below.count(c) * (1 + int((around == c).sum()))))
    src = around if len(around) else g[g >= 0]
    cand = [c for c in np.unique(src) if light[c] > light[src].mean()]
    return int(max(cand, key=lambda c: (src == c).sum())) if cand else int(np.bincount(src).argmax())


def _lid_colour(g, eyes, light, around):
    """The colour of the closed lid: the artist's own lash line. In every column of every eye, the topmost dark pixel
    (darker than the eye's median) is taken; the colour found most often there wins. A colour that is also common
    around the eyes (hair or outline caught by a sloppy brush) is weighed down, so a brown lash line beats the navy
    hair next to it; when the lashes really are drawn in the hair colour it is the only candidate and still wins.
    No dark pixel at all -> the darkest colour inside the eyes."""
    inside = np.concatenate([g[e & (g >= 0)] for e, _, _ in eyes])
    if not len(inside):
        return int(np.argmin(light))
    thr = np.median(light[inside])
    lash = []
    for eye, _, span in eyes:
        for x, (t, b) in span.items():
            for y in range(t, b + 1):
                c = g[y, x]
                if eye[y, x] and c >= 0 and light[c] < thr:
                    lash.append(int(c))
                    break
    if not lash:
        return int(min(np.unique(inside), key=lambda c: int(light[c])))
    def score(c):
        n_in = int((inside == c).sum()); n_out = int((around == c).sum()) if len(around) else 0
        return lash.count(c) / (1.0 + 0.5 * n_out / max(1, n_in))
    return int(max(set(lash), key=score))


def _lid_line(span, frac):
    """A 1-pixel lid line across the eye, `frac` of the way from its top edge to its bottom edge in every column, smoothed
    (a gentle curve through the columns), so a tilted eye gets a tilted lid. Steps between columns stay connected."""
    xs = np.array(sorted(span), float)
    ys = np.array([span[int(x)][0] + frac * (span[int(x)][1] - span[int(x)][0]) for x in xs])
    if len(xs) >= 5:
        fit = np.polyval(np.polyfit(xs, ys, 2), xs)
    elif len(xs) >= 2:
        fit = np.polyval(np.polyfit(xs, ys, 1), xs)
    else:
        fit = ys
    pts, prev = [], None
    for x, y in zip(xs.astype(int), fit):
        t, b = span[int(x)]
        y = int(min(b, max(t, round(float(y)))))
        if prev is not None and abs(y - prev[1]) > 1:        # a steep step: fill it, half on each column
            step = 1 if y > prev[1] else -1
            mid = (prev[1] + y) / 2
            for yy in range(prev[1] + step, y, step):
                pts.append((prev[0] if (yy - mid) * step < 0 else int(x), yy))
        pts.append((int(x), y))
        prev = (int(x), y)
    return pts


def look_dx(mode, i, n):
    """Where the eyes look in frame i: -1 = to the viewer's left, +1 = right, 0 = ahead.
    'both' glances left, back, then right once per loop; 'left' / 'right' glance one way for a while."""
    u = (i / max(1, n)) % 1.0
    if mode == "both":
        return -1 if 0.10 <= u < 0.32 else (1 if 0.48 <= u < 0.70 else 0)
    if mode in ("left", "right"):
        return (-1 if mode == "left" else 1) if 0.12 <= u < 0.55 else 0
    return 0


def _components(mask):
    """4-connected components of a boolean mask, as a list of boolean masks."""
    H, W = mask.shape
    seen = np.zeros_like(mask)
    out = []
    for y0, x0 in zip(*np.where(mask)):
        if seen[y0, x0]:
            continue
        comp = np.zeros_like(mask)
        st = [(y0, x0)]
        while st:
            y, x = st.pop()
            if not (0 <= y < H and 0 <= x < W) or seen[y, x] or not mask[y, x]:
                continue
            seen[y, x] = comp[y, x] = True
            st += [(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)]
        out.append(comp)
    return out


def iris_pixels(g, pal, box, mask):
    """Locate a central iris below the lash line, excluding skin, whites and catchlights."""
    x0, y0, x1, y1 = box
    y, x = np.where(mask[y0:y1+1, x0:x1+1])
    y, x = y+y0, x+x0
    colors = pal[g[y, x]].astype(float)
    light = colors.mean(1)
    chroma = colors.max(1)-colors.min(1)
    valid = ((g[y, x] >= 0) & (light >= 34) & (light <= 185)
             & (y >= y0 + max(1, round(.25*(y1-y0))))
             & (abs(x-(x0+x1)/2) <= max(1, (x1-x0)*.36)))
    # Prefer coloured iris tones; avoid extending along a neutral eyelash.
    tinted = valid & (chroma >= 14)
    if tinted.any():
        peak = np.argmax(chroma*tinted)
        hue = colors-light[:, None]
        valid &= (chroma >= 10) & ((hue @ hue[peak]) > 0)
    else:
        valid &= light <= 142
    region = np.zeros_like(mask)
    region[y[valid], x[valid]] = True
    components = _components(region)
    return max(components, key=lambda c: int(c.sum())) if components else region


def iris_shades(g, pal, spec, masks):
    """Reserve softly tinted shades only for enabled eye parts."""
    tones = set()
    for p in spec['parts']:
        if p['motion']['type'] != 'blink' or not p['motion'].get('irisLight'):
            continue
        mask = masks[p['name']]
        for box in eye_boxes(mask):
            tones.update(g[iris_pixels(g, pal, box, mask)].tolist())
    if not tones:
        return pal, {}
    colors = list(map(tuple, pal.tolist()))
    lut = {}
    for c in sorted(tones):
        shade = tuple(np.rint(pal[c].astype(float)*.78 + .22*np.array([241,235,247])).astype(int))
        if shade not in colors:
            if len(colors) >= 255:
                continue
            colors.append(shade)
        lut[c] = colors.index(shade)
    return np.asarray(colors, np.uint8), lut


def look_eyes(g, pal, boxes, only, dx):
    """Shift the iris within the eye. Sample the local sclera for uncovered pixels."""
    if not dx:
        return g
    g = g.copy()
    light = pal.astype(int).sum(1)
    H, W = g.shape
    for (x0, y0, x1, y1) in boxes:
        top = y0 + int(math.ceil(0.4 * (y1 - y0)))          # upper lid / lashes above this row
        win = np.zeros(g.shape, bool)
        win[top:y1 + 1, max(0, x0 - 1):min(W, x1 + 2)] = True
        painted = only & (g >= 0)
        is_light = (g >= 0) & (light[np.maximum(g, 0)] > 480)
        near = dilate_cross(only) & is_light
        eye = win & (painted | near)
        ring = g[max(0, y0 - 3):y1 + 4, max(0, x0 - 3):x1 + 4]
        rc = ring[ring >= 0]
        skin = int(np.bincount(rc).argmax()) if len(rc) else -1
        whites = [c for c in np.unique(g[eye & is_light]) if c != skin]
        if not whites:
            continue
        # Move the complete iris, including its lighter tones. The vacated
        # edge uses nearby sclera shading instead of the brightest glint.
        iris = iris_pixels(g, pal, (x0, y0, x1, y1), only)
        if not iris.any():
            continue
        rgb = pal.astype(float)
        neutral = [c for c in whites if np.ptp(rgb[c]) < 22]
        if not neutral:
            continue
        sclera = eye & np.isin(g, neutral)
        white = max(neutral, key=lambda c: (np.count_nonzero(g[sclera] == c), -light[c]))
        allowed = iris | sclera
        src = np.where(iris, g, -1)
        moved = shift_nowrap(src, dx, 0)
        moved[~allowed] = -1
        new = g.copy()
        for y, x in zip(*np.where(iris & (moved < 0))):
            if not (0 <= x+dx < W and allowed[y, x+dx]):
                continue
            adjacent = [g[y, j] for j in (x-dx, x-2*dx) if 0 <= j < W and sclera[y, j]]
            new[y, x] = min([white, *adjacent], key=lambda c: light[c])
        put = moved >= 0
        new[put] = moved[put]
        g = new
    return g


# ---------------------------------------------------------------------------------------------
# Breathing moves the painted body and the parts attached to it. Without a painted body, rows
# above the divider rise and the last row above it is repeated to fill the gap.
# ---------------------------------------------------------------------------------------------
def shift_up(g, k):
    o = -np.ones_like(g)
    o[:-k] = g[k:]
    return o


def bob_region(g, region, k):
    if not k:
        return g
    static = np.where(region, -1, g)
    stay = np.where(region, g, -1)                       # cells the body vacated keep their old colour
    moved = shift_up(stay, k)
    return np.where(static >= 0, static, np.where(moved >= 0, moved, stay))


def dilate(mk, r):
    o = mk.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            o |= np.roll(np.roll(mk, dy, 0), dx, 1)
    return o


def breath_flags(spec, masks):
    """{part name: follows the breathing?}, or None when the rig has no breathing region (legacy row cut)."""
    reg = masks.get("__bob")
    if reg is None:
        return None
    near = dilate(reg, 2)
    H, W = reg.shape
    flags = {}
    for p in spec["parts"]:
        follows = p.get("breath")
        if follows is None:
            anchor = part_anchor(p, masks)
            if anchor is not None:
                x, y = anchor
                follows = 0 <= y < H and 0 <= x < W and near[y, x]
        flags[p["name"]] = bool(follows)
    return flags


# ---------------------------------------------------------------------------------------------
# Head ("head" part): the painted head is a region of the body, like the breathing body. Per frame it gets a whole-pixel
# offset on top of the breathing: it arrives a frame or two after the body (lag), dips a little further when the body
# breathes out (nod) and drifts left / right once per loop (sway). Parts that hang from the head (hair, ears, bows: their
# root is on the head) move along with it, and soft ones also get the spring's reaction to the head's moves.
# ---------------------------------------------------------------------------------------------
def bob_px(spec, i, n):
    """The whole-pixel lift shared by the body, head and physics at frame i."""
    b = spec.get("bob") or {}
    if b.get("on") and math.sin(2 * math.pi * b.get("freq", 1) * i / n + b.get("phase", 0)) > 0.25:
        return max(0, int(b.get("amp", 1)))
    return 0


def head_offsets(mo, spec, n):
    """[(dx, dy)] per frame, whole pixels, y down; relative to the (breathing) body."""
    lag = max(0, int(round(float(mo.get("lag", 1)))))
    nod, sway, ph = float(mo.get("nod", 0.0)), float(mo.get("sway", 0.0)), float(mo.get("phase", 0.0))
    bobs = [bob_px(spec, i, n) for i in range(n)]
    breathing = any(bobs)
    out = []
    for i in range(n):
        late = (i - lag) % n
        dy = bobs[i] - bobs[late]                          # the body is already up, the head is still down (and back)
        if nod:
            if breathing:                                  # breathing out: the head sinks a little further than the body
                dy += int(round(nod)) if not bobs[late] else 0
            else:
                dy += int(round(nod * (0.5 - 0.5 * math.cos(2 * math.pi * (i / n + ph)))))
        dx = int(round(sway * math.sin(2 * math.pi * (i / n + ph + 0.15)))) if sway else 0
        out.append((dx, dy))
    return out


def part_anchor(p, masks):
    """Where a part hangs from (padded coordinates): its arrow's root, its pivot, else the middle of its top pixels."""
    r = p.get("root") if p["motion"].get("type") in ("phys", "action") and p.get("root") else None
    if r is None and p.get("pivot") and (p["pivot"][0] or p["pivot"][1]):
        r = p["pivot"]
    if r is not None:
        return int(round(r[0])) + MARGIN, int(round(r[1])) + MARGIN
    ys, xs = np.nonzero(masks[p["name"]])
    if not len(ys):
        return None
    top = ys <= np.percentile(ys, 10)
    return int(round(xs[top].mean())), int(round(ys[top].mean()))


def head_setup(spec, masks, n):
    """{'mask', 'offs', 'attached'} for the head parts of a spec, or None. part["head"] True / False overrides the guess."""
    heads = [p for p in spec["parts"] if p["motion"].get("type") == "head" and p["name"] in masks]
    if not heads:
        return None
    hm = np.zeros_like(masks[heads[0]["name"]])
    for p in heads:
        hm |= masks[p["name"]]
    if not hm.any():
        return None
    near = dilate(hm, 2)
    H, W = hm.shape
    for p in spec["parts"]:                              # eyes and glints on the face are part of the head even if the head
        if p["motion"].get("type") in ("blink", "twinkle"):        # was painted around them: otherwise they would stay behind
            ys, xs = np.nonzero(masks[p["name"]])
            if len(ys) and near[int(round(ys.mean())), int(round(xs.mean()))]:
                hm = hm | masks[p["name"]]
    att = set()
    for p in spec["parts"]:
        if p["motion"].get("type") in ("head", "blink", "twinkle"):
            continue
        f = p.get("head")
        if f is None:
            a = part_anchor(p, masks)
            f = a is not None and 0 <= a[1] < H and 0 <= a[0] < W and bool(near[a[1], a[0]])
        if f:
            att.add(p["name"])
    return {"mask": hm, "offs": head_offsets(heads[0]["motion"], spec, n), "attached": att}


def shift_region(g, region, dx, dy, heal=True):
    """Move the pixels of `region` by (dx, dy) over the rest. Cells it leaves are filled from the pixels around them that
    stay (e.g. the neck under a chin that went up); cells with nothing around become transparent."""
    if not (dx or dy) or not region.any():
        return g
    piece = np.where(region, g, -1)
    static = np.where(region, -1, g)
    moved = np.roll(np.roll(piece, dy, 0), dx, 1)
    out = np.where(moved >= 0, moved, static)
    if heal:
        hole = region & (g >= 0) & (moved < 0)
        if hole.any():
            out = np.where(hole & (out < 0), inpaint_holes(static, hole, reach=2), out)
    return out


def curve_skeleton(part):
    """Polyline 'bone' of a part (the smooth curve the user drew, root -> tip), or None for a straight arrow."""
    pts = part.get("path")
    if not pts or len(pts) < 3:
        return None
    P = np.array(pts, float) + MARGIN
    d = P[1:] - P[:-1]
    ln = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    cum = np.concatenate([[0.0], np.cumsum(ln)[:-1]])
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) / ln[:, None]
    if nrm[0, 0] < 0 or (abs(nrm[0, 0]) < 1e-9 and nrm[0, 1] < 0):
        nrm[0] = -nrm[0]
    for k in range(1, len(nrm)):                           # keep the normal on the same side all along the curve
        if nrm[k] @ nrm[k - 1] < 0:
            nrm[k] = -nrm[k]
    return P[:-1], d, ln, cum, nrm, float(ln.sum())


def curve_eval(cv, sx, sy):
    """For every point: arc position 0..1 along the bone, unit normal, signed distance. The nearest segment is blended with
    the ones almost as near (soft assignment), so the normal and the arc position change smoothly across the inner side
    of a sharp bend instead of jumping -- a jump there tears the part along a line."""
    A, d, ln, cum, nrm, tot = cv
    K = len(A)
    dist = np.empty((K,) + sx.shape)
    arc = np.empty_like(dist)
    sgn = np.empty_like(dist)
    for k in range(K):
        t = np.clip(((sx - A[k, 0]) * d[k, 0] + (sy - A[k, 1]) * d[k, 1]) / ln[k] ** 2, 0, 1)
        px, py = A[k, 0] + t * d[k, 0], A[k, 1] + t * d[k, 1]
        dist[k] = np.hypot(sx - px, sy - py)
        arc[k] = (cum[k] + t * ln[k]) / tot
        sgn[k] = (sx - px) * nrm[k, 0] + (sy - py) * nrm[k, 1]
    sigma = max(2.5, 0.06 * tot)
    w = np.exp(-(((dist - dist.min(0)) / sigma) ** 2))
    w /= w.sum(0)
    un = (w * arc).sum(0)
    nx = (w * nrm[:, 0, None, None]).sum(0)
    ny = (w * nrm[:, 1, None, None]).sum(0)
    nn = np.maximum(np.hypot(nx, ny), 1e-6)
    return un, nx / nn, ny / nn, (w * sgn).sum(0)


def wv(shape, th):
    """Waveform of a phase th (radians): 'sin' = smooth sway; 'pulse' = quiet most of the loop, then a short
    two-wiggle burst (ear twitch, a flick of the tail)."""
    if shape == "pulse":
        c = (th / (2 * math.pi)) % 1.0
        if c >= 0.3:
            return 0.0
        k = c / 0.3
        return math.sin(2 * math.pi * 2 * k) * math.sin(math.pi * k)
    return math.sin(th)


def wave_geometry(mask, pivot, axis_deg=None):
    """Root, longitudinal axis, lateral axis and length of a part in padded pixels."""
    # Equal-area masks can have entirely different roots. The packed mask also keeps cache entries small.
    return _wave_geometry(mask.shape, np.packbits(mask).tobytes(), tuple(pivot) if pivot is not None else None, axis_deg)


@lru_cache(maxsize=32)
def _wave_geometry(shape, packed_mask, pivot, axis_deg):
    mask = np.unpackbits(np.frombuffer(packed_mask, dtype=np.uint8), count=math.prod(shape)).reshape(shape)
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    if pivot and (pivot[0] or pivot[1]):
        P = np.array(pivot, float) + MARGIN
    elif len(pts):
        top = pts[:, 1] <= np.percentile(pts[:, 1], 10)
        P = pts[top].mean(0)
    else:
        P = np.zeros(2)
    a = np.array([0.0, 1.0])
    if axis_deg is not None:
        a = np.array([math.cos(math.radians(axis_deg)), math.sin(math.radians(axis_deg))])
    elif len(pts):
        d = np.linalg.norm(pts - P, axis=1)
        v = pts[d >= np.percentile(d, 75)].mean(0) - P
        norm = np.linalg.norm(v)
        if norm > 1e-6:
            a = v / norm
    t = np.array([-a[1], a[0]])
    if t[0] < 0 or (abs(t[0]) < 1e-9 and t[1] < 0):
        t = -t
    L = max(1.0, float(((pts - P) @ a).max())) if len(pts) else 1.0
    return P, a, t, L


def wave_part(g0, mask, mo, pivot, t, ink=None):
    """Root-anchored wave: every pixel is displaced by (lateral * sin + lift * sin') with a profile that grows from
    0 at the root to 1 at the tip (profile^pw), plus a travelling-wave phase lag along the axis (kax) and across
    it (ktan). Backward mapping (3 fixed-point steps), so no holes appear; the part never leaves its own mask
    pixels, only moves them. Pixel-safe: no new colours."""
    P, a, tn, L = wave_geometry(mask, pivot, mo.get("axis"))
    H, W = g0.shape
    part = ink.fabric if isinstance(ink, curve_ink.Binding) else np.where(mask, g0, -1)
    oy, ox = np.mgrid[0:H, 0:W].astype(float)
    sx, sy = ox.copy(), oy.copy()
    A_lat, A_ax = float(mo.get("amp", 0)), float(mo.get("lift", 0))
    pw, kax, ktan = float(mo.get("pw", 1.5)), float(mo.get("kax", 0)), float(mo.get("ktan", 0))
    base = 2 * math.pi * mo.get("freq", 1) * t + mo.get("phase", 0)
    shape = mo.get("shape", "sin")
    for _ in range(3):
        rx, ry = sx - P[0], sy - P[1]
        u_ax = rx * a[0] + ry * a[1]
        v = rx * tn[0] + ry * tn[1]
        prof = np.clip(u_ax / L, 0, 1) ** pw if pw > 0 else np.ones_like(u_ax)
        th = base - kax * u_ax - ktan * v
        lat = A_lat * np.vectorize(lambda q: wv(shape, q))(th) if shape == "pulse" else A_lat * np.sin(th)
        lft = A_ax * (np.vectorize(lambda q: wv(shape, q + mo.get("lift_phase", 1.57)))(th) if shape == "pulse" else np.sin(th + mo.get("lift_phase", 1.57)))
        dx = prof * (lat * tn[0] + lft * a[0])
        dy = prof * (lat * tn[1] + lft * a[1])
        sx, sy = ox - dx, oy - dy
    xi, yi = np.round(sx).astype(int), np.round(sy).astype(int)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    out = -np.ones_like(g0)
    out[ok] = part[yi[ok], xi[ok]]
    if ink is not None:
        return ink_lines.field(out,part,ink,dx,dy)
    return out


# ---------------------------------------------------------------------------------------------
# Physics follow ("phys"): ONE driver (the body: breathing bob + a virtual sway), every part is a damped spring
# hanging from it. The part lags, overshoots and settles on its own -> no per-part phases to tune.
# ---------------------------------------------------------------------------------------------
def phys_params(soft, damp=None):
    """soft 0..1 -> (natural angular frequency rad/s, damping ratio, root->tip travel delay in seconds).
    0 = stiff (bow: follows almost at once), 1 = floppy (ribbon: slow, overshoots, the tip trails behind)."""
    soft = min(1.0, max(0.0, float(soft)))
    f0 = 3.2 * math.exp(-1.52 * soft)                 # 3.2 Hz .. 0.7 Hz
    zeta = 0.7 - 0.45 * soft if damp is None else min(1.0, max(0.03, float(damp)))     # low damping = rings on (bell, ahoge)
    return 2 * math.pi * f0, zeta, 0.02 + 0.18 * soft


def gust_signal(u, ng=2):
    """Periodic 'wind comes in puffs': a quiet lull with `ng` bursts per loop (0..1). One burst for a short loop, two otherwise."""
    u = np.asarray(u, float) % 1.0

    def bump(c, w):
        d = ((u - c + 0.5) % 1.0) - 0.5
        return np.where(np.abs(d) < w, 0.5 * (1 + np.cos(np.pi * d / w)), 0.0)
    if ng <= 1:
        return 0.1 + 0.9 * bump(0.3, 0.24)
    return 0.1 + 0.9 * (bump(0.18, 0.15) + 0.65 * bump(0.64, 0.19))


def body_driver(spec, n, sub):
    """Target position of the body at every sub-step of one loop, shape (n*sub, 2):
    x = virtual sway (the drawn body does not move sideways, the parts only react to it),
    y = the breathing bob exactly as drawn (whole pixels, changes at frame boundaries)."""
    N = n * sub
    tt = (np.arange(N) + 0.5) / N
    by = np.repeat([-bob_px(spec, i, n) for i in range(n)], sub)
    sx = float(spec.get("sway", 0.0)) * np.sin(2 * math.pi * tt + 0.6)
    return np.stack([sx, by], 1)


def spring_follow(target, w0, zeta, dt):
    """Steady-state periodic response x(t) of x'' = -w0^2 (x - target) - 2 zeta w0 x' (semi-implicit Euler)."""
    N = len(target)
    loops = int(min(60, max(6, math.ceil(8.0 / (zeta * w0 * N * dt)))))
    # plain floats, one loop per axis: the same operations in the same order as the 2-vector numpy version (so the same
    # numbers to the last bit), several times faster than numpy on arrays of two
    tgt = np.asarray(target, float)
    kw, kz, dt = -w0 * w0, 2 * zeta * w0, float(dt)
    rec = np.zeros((N, 2))
    for ax in range(2):
        tk = tgt[:, ax].tolist()
        x, v = tk[0], 0.0
        for _ in range(loops - 1):
            for t in tk:
                v += (kw * (x - t) - kz * v) * dt
                x = x + v * dt
        col = []
        for t in tk:
            v += (kw * (x - t) - kz * v) * dt
            x = x + v * dt
            col.append(x)
        rec[:, ax] = col
    return rec


def hem_geometry(xs, ys, width, height):
    """An attachment line across the top of a skirt, ignoring the flare below the waist."""
    top = np.full(width, height)
    np.minimum.at(top, xs, ys)
    first, last = ys.min(), ys.max()
    length = max(1.0, float(last - first))
    waist = np.flatnonzero(top <= first + max(1, 0.20 * length))
    center = 0.5 * (xs.min() + xs.max())
    half_width = max(1.0, float(xs.max() - center))
    return waist, top[waist], length, center, half_width


def phys_geometry(mask, part):
    """(P root, a unit axis, tn unit lateral, L length) from the user's arrow (root -> tip); without an arrow the
    automatic guess of wave_geometry."""
    r, tp = part.get("root"), part.get("tip")
    if r and tp and (r[0] != tp[0] or r[1] != tp[1]):
        P = np.array(r, float) + MARGIN
        a = np.array(tp, float) - np.array(r, float)
        L = max(1.0, float(np.linalg.norm(a)))
        a = a / L
        return P, a, np.array([-a[1], a[0]]), L
    return wave_geometry(mask, part.get("pivot"), None)


# Posing changes one part at a time, yet every preview used to work out every physics part again (seconds each time).
# The frames of a physics part depend only on what goes into phys_part_frames below; they are kept here, keyed by all of
# it, so an unchanged part costs a lookup. Same pixels as before by construction: a hit returns what the same inputs gave.
_PHYS_CACHE = OrderedDict()
_PHYS_LOCK = threading.Lock()
_PHYS_MAX = 40
_NOT_PHYS = ("parts", "_pose", "_head", "_breath", "frame_edits", "timeline")


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o).__name__)


def _phys_key(g0, mask, part, spec, n, hyst, anchors):
    h = hashlib.blake2b(digest_size=20)
    for a in (g0, mask):
        a = np.ascontiguousarray(a)
        h.update(repr((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    name = part["name"]
    flags, hd = spec.get("_breath"), spec.get("_head")
    extra = {"n": n, "hyst": hyst, "anchors": anchors, "part": part,
             "spec": {k: v for k, v in spec.items() if k not in _NOT_PHYS},
             "breath": None if flags is None else flags.get(name, True),
             "head": hd["offs"] if hd and name in hd["attached"] else None,
             "own": (spec.get("_pose") or {}).get(name), "chain": pose_chain(spec, part)}
    h.update(json.dumps(extra, sort_keys=True, default=_jsonable).encode())
    return h.digest()


def _pack(a):
    """Compact frame pixels or anchor offsets while preserving exact values."""
    if a.dtype.kind == "i" and a.size and a.min() >= -32768 and a.max() <= 32767:
        return (a.astype(np.int16), a.dtype)
    if a.dtype.kind == "f" and a.size and np.array_equal(a, a.astype(np.float32).astype(a.dtype)):
        return (a.astype(np.float32), a.dtype)
    return (a.copy(), a.dtype)


def phys_part_frames(g0, mask, part, spec, n, hyst=0.2, anchors=(), zout=None):
    """Cached animation frames and displacement of the attachment points, before posing."""
    key = _phys_key(g0, mask, part, spec, n, hyst, anchors)
    with _PHYS_LOCK:
        hit = _PHYS_CACHE.get(key)
        if hit is not None:
            _PHYS_CACHE.move_to_end(key)
    if hit is None:
        z = {}
        frames, shifts = phys_part_frames_uncached(g0, mask, part, spec, n, hyst, anchors, z)
        hit = ([_pack(f) for f in frames], _pack(shifts), z.get(part["name"]))
        with _PHYS_LOCK:
            _PHYS_CACHE[key] = hit
            while len(_PHYS_CACHE) > _PHYS_MAX:
                _PHYS_CACHE.popitem(last=False)
    frames = [a.astype(dt) for a, dt in hit[0]]
    if zout is not None and hit[2] is not None:
        zout[part["name"]] = list(hit[2])
    shifts, dtype = hit[1]
    return frames, shifts.astype(dtype)


def anchor_shifts(field, anchors, x0, y0):
    """Read the whole-pixel displacement of each resting attachment point from the inverse warp."""
    n, _, h, w = field.shape
    shifts = np.zeros((n, len(anchors), 2), int)
    for j, (x, y) in enumerate(anchors):
        x, y = x - x0, y - y0
        for i in range(n):
            dx, dy = 0, 0
            for _ in range(4):
                px, py = x + dx, y + dy
                if not (0 <= px < w and 0 <= py < h):
                    break
                sx, sy = field[i, :, py, px].astype(int)
                if sx == dx and sy == dy:
                    break
                dx, dy = sx, sy
            shifts[i, j] = dx, dy
    return shifts


def phys_part_frames_uncached(g0, mask, part, spec, n, hyst=0.2, anchors=(), zout=None):
    """Spring response with growing root-to-tip lag and loop-stable pixel quantization."""
    if not mask.any():
        return [-np.ones_like(g0) for _ in range(n)], np.zeros((n, len(anchors), 2), int)
    mo = part["motion"]
    fps = float(spec.get("fps", 10))
    sub = 20
    N = n * sub
    T = n / fps
    w0, zeta, delay = phys_params(mo.get("soft", 0.5), mo.get("damp"))
    P, a, tn, L = phys_geometry(mask, part)
    drv = body_driver(spec, n, sub)
    flags = spec.get("_breath")
    if flags is not None:
        if not flags.get(part["name"], True):
            drv[:, 1] = 0.0                              # hangs from something that does not breathe
    elif P[1] - MARGIN >= (spec.get("bob") or {}).get("below_row", 10 ** 9):
        drv[:, 1] = 0.0                                  # hangs from a part of the body that does not bob
    rec = spring_follow(drv, w0, zeta, T / N)
    rel = rec - drv                                      # response relative to the (virtual) body
    # sideways: keep the spring's timing (lag, shape) but make its size predictable -- the raw gain depends on
    # how close the loop length is to the spring's resonance, which nobody wants to think about
    peak = float(np.abs(rel[:, 0]).max())
    if peak > 1e-6:
        soft_ = min(1.0, max(0.0, float(mo.get("soft", 0.5))))
        rel[:, 0] *= float(spec.get("sway", 0.0)) * (0.2 + 0.9 * soft_) / peak
    rel[:, 1] = rec[:, 1]                                # vertical: relative to the DRAWN body, subtracted per frame below
    relz = rel[:, 0].copy()                              # depth is driven by the sway only, not by the wind
    wind = float(spec.get("wind", 0.0))
    if wind:
        # Wind is a FORCE that comes in gusts and goes through the part's own spring: a gust pushes it over, a soft part
        # overshoots and rings, then it springs back when the gust has passed. (Adding the lean after the spring made it a
        # constant offset: nothing moved.)  spec["wind_gust"]: 0 = a steady push, 1 = pure gusts.
        soft_w = min(1.0, max(0.0, float(mo.get("soft", 0.5))))
        gmix = min(1.0, max(0.0, float(spec.get("wind_gust", 0.8))))
        tt = (np.arange(N) + 0.5) / N
        wx, wy, shift = 1.0, 0.0, 0.0                    # no source: a plain wind towards +x
        src = spec.get("wind_src")
        if src:                                          # a wind SOURCE: blows away from the point (negative = sucks in),
            sxp, syp = float(src[0]) + MARGIN, float(src[1]) + MARGIN         # weaker far away, and each gust reaches the far parts later
            dxs, dys = float(P[0]) - sxp, float(P[1]) - syp
            dist = max(1.0, math.hypot(dxs, dys))
            hs = max(1.0, g0.shape[0] - 2.0 * (MARGIN + (spec.get("_room") or 0)))      # the drawing's own height
            fall = 1.0 / (1.0 + (dist / (0.6 * hs)) ** 2)
            wx, wy = 1.6 * fall * dxs / dist, 1.6 * fall * dys / dist
            shift = 0.5 * dist / hs
        force = (1.0 - gmix) * 0.55 + gmix * gust_signal(tt - shift, 1 if T < 1.2 else 2)
        tgt = np.stack([wx * force, wy * force], 1) * (wind * 3.4 * (0.2 + 0.9 * soft_w))        # soft parts are pushed further
        resp = spring_follow(tgt, w0, zeta, T / N)
        rel[:, 0] = rel[:, 0] + resp[:, 0]
        rel[:, 1] = rel[:, 1] + resp[:, 1]
    hd = spec.get("_head")
    if hd and part["name"] in hd["attached"] and any(o[0] or o[1] for o in hd["offs"]):
        # hangs from the head: the whole part moves with the head (frame()), and here it also lags behind the head's moves
        tgt = np.repeat(np.array(hd["offs"], float), sub, 0)
        resp = spring_follow(tgt, w0, zeta, T / N) - tgt
        kh = 0.6 + 0.8 * min(1.0, max(0.0, float(mo.get("soft", 0.5))))
        rel[:, 0] = rel[:, 0] + kh * resp[:, 0]
        rel[:, 1] = rel[:, 1] + kh * resp[:, 1]
    chain = pose_chain(spec, part)
    own = (spec.get("_pose") or {}).get(part["name"])
    follow = float(part.get("follow", 1.0))
    rk = spec.get("_root") or []
    if (chain or rk) and follow:
        # Follow-through: the posed motion (the part's own keys, those of the parts it hangs from and the whole
        # character's move) carries its tip along; the tip is a spring chasing where the pose puts it, so it lags,
        # overshoots and settles. The lag is turned into the part's own frame, because the pose turns the part as a
        # whole afterwards.
        cvt = curve_skeleton(part)
        tip0 = (cvt[0][-1] + cvt[1][-1]) if cvt is not None else (P + a * L)
        tgt, ang = np.zeros((N, 2)), np.zeros(N)
        for j in range(N):
            fj = (j + 0.5) / sub - 0.5
            px_, py_, tot = float(tip0[0]), float(tip0[1]), 0.0
            for ci, (piv, keys) in enumerate(chain):
                pa, ox_, oy_ = pose_at(keys, fj, n)
                if ci == 0 and own is not None and own.get("bone") is not None:      # its own bends move the tip too
                    bd = bends_at(keys, fj, n, own["segs"])
                    if any(bd):
                        ang_f = fine_angles(pa, bd, len(own["bone"]) - 1, part["motion"].get("focus", 50))
                        Qb = posed_bone(own["bone"], ang_f)
                        tb = own["bone"][-1]
                        dx_, dy_ = rot_vec((px_ - tb[0], py_ - tb[1]), sum(ang_f))
                        px_, py_, tot = Qb[-1][0] + dx_ + ox_, Qb[-1][1] + dy_ + oy_, tot + sum(ang_f)
                        continue
                vx, vy = rot_vec((px_ - piv[0], py_ - piv[1]), pa)
                px_, py_, tot = piv[0] + vx + ox_, piv[1] + vy + oy_, tot + pa
            if rk:                                       # the whole character moves (smoothly here: the spring sees the tween)
                _, rx_, ry_ = pose_at(rk, fj, n)
                px_, py_ = px_ + rx_, py_ + ry_
            tgt[j] = (px_ - tip0[0], py_ - tip0[1])
            ang[j] = tot
        lag = spring_follow(tgt, w0, zeta, T / N) - tgt
        ln_ = np.hypot(lag[:, 0], lag[:, 1])
        cap_ = 0.3 * max(L, 6.0)                         # a bone does not stretch: the tip trails at most a third of its length
        lag *= (np.minimum(ln_, cap_) / np.maximum(ln_, 1e-9))[:, None]
        c_, s_ = np.cos(np.radians(-ang)), np.sin(np.radians(-ang))
        k_ = follow / max(float(mo.get("amp", 1.0)), 0.05)        # the field multiplies by amp again: the lag is in pixels already
        rel[:, 0] = rel[:, 0] + k_ * (c_ * lag[:, 0] - s_ * lag[:, 1])
        rel[:, 1] = rel[:, 1] + k_ * (s_ * lag[:, 0] + c_ * lag[:, 1])

    def posed(res, i):                                   # the part's own pose on top (parents: frame())
        if own is None:
            return res
        pa, ox_, oy_ = pose_at(own["keys"], i, n)
        bd = bends_at(own["keys"], i, n, own["segs"]) if own.get("bone") is not None else []
        if any(bd):
            res = bend_part(res, own["bone"], fine_angles(pa, bd, len(own["bone"]) - 1, part["motion"].get("focus", 50)),part.get("_ink"))
        elif pa:
            res = transform_chain(res, [(own["piv"], pa)])
        return shift_nowrap(res, int(round(ox_)), int(round(oy_)))
    H, W = g0.shape
    piece = np.where(mask, g0, -1)
    guard = part.get("_ink")
    if guard is not None and part.get("curveGuard"):
        guard = curve_ink.Binding(piece, guard, part["curveGuard"])
        piece = guard.fabric
    ys, xs = np.nonzero(mask)
    vmax = max(1.0, float(np.abs((xs - P[0]) * tn[0] + (ys - P[1]) * tn[1]).max())) if len(xs) else 1.0
    gain, pw, spread = float(mo.get("amp", 1.0)), float(mo.get("pw", 1.3)), float(mo.get("spread", 0.0))

    def sample(arr, tsec):
        f = (tsec / T % 1.0) * N - 0.5
        i0 = np.floor(f).astype(int)
        w = f - i0
        return arr[i0 % N] * (1 - w) + arr[(i0 + 1) % N] * w

    if is_rigid(part):
        # Rigid part (arm, ear, tail root): it does not bend, it turns about the fixed point P. The turn is what the
        # spring's lag would do to the tip: the part of the tip's displacement across the axis, divided by the length.
        cap = float(mo.get("max_deg", 18.0 if part.get("preset") == "pendulum" else 10.0))
        Leff = max(L, 6.0)

        def rigid_frame(i):
            ts = (i + 0.5) / fps
            dx = gain * float(sample(rel[:, 0], ts))
            dy = gain * float(sample(rel[:, 1], ts) - drv[i * sub, 1])
            th = math.degrees((dx * tn[0] + dy * tn[1]) / Leff) * (-1.0 if float(mo.get("dir", 1)) < 0 else 1.0)       # dir = -1 turns the other way
            th = max(-cap, min(cap, th))
            pa, ox_, oy_ = pose_at(own["keys"], i, n) if own is not None else (0.0, 0.0, 0.0)
            res = ink_lines.rotation(piece, [(P, th + pa)], guard, transform_chain)
            return shift_nowrap(res, int(round(ox_)), int(round(oy_))), th

        frames, angles = zip(*pmap(rigid_frame, range(n)))
        shifts = np.zeros((n, len(anchors), 2))
        for j, anchor in enumerate(anchors):
            v = np.asarray(anchor) - P
            shifts[:, j] = np.asarray([rot_vec(v, th) for th in angles]) - v
        return frames, shifts

    # Fake 3D ("depth"): the part also swings towards / away from the viewer. The depth lag is the sideways lag a quarter
    # of a loop later, so sideways + depth together make a circling swish. Depth shows as (1) scale about the root,
    # closer = bigger, (2) a small downward shift when closer (perspective from slightly above), (3) the part passing in
    # front of / behind the body (zout[name][frame] = depth at the tip, used by frame() to pick the layer).
    dep = float(mo.get("depth", 0.0))
    soft2 = min(1.0, max(0.0, float(mo.get("soft", 0.5))))
    zamp = float(spec.get("sway", 0.0)) * (0.2 + 0.9 * soft2)
    if dep > 0 and zamp > 1e-6:
        def zsig(tsec):
            return sample(relz, tsec + T / 4) / zamp
        if zout is not None:
            zs = [dep * float(zsig((i + 0.5) / fps - delay)) for i in range(n)]
            cur = 1.0
            hz = []
            for _ in range(2):                              # dead band: no flicker when it hovers around the body plane
                hz = []
                for z in zs:
                    if abs(z) > 0.12 * dep:
                        cur = 1.0 if z > 0 else -1.0
                    hz.append(cur)
            zout[part["name"]] = hz
    else:
        dep = 0.0
    cv = curve_skeleton(part)
    hem = hem_geometry(xs, ys, W, H) if cv is None and mo.get("hem", part.get("preset") == "skirt") else None
    strand = hem is None and (cv is not None or part.get("preset") in ("hair_long", "ribbon"))
    flex_limit = max(1.0, 0.22 * (cv[-1] if cv is not None else L))
    if cv is not None and len(xs):                       # a drawn curve: position and direction come from the bone
        _, _, _, sd0 = curve_eval(cv, xs.astype(float), ys.astype(float))
        vmax = max(1.0, float(np.abs(sd0).max()))
    # The pixel field covers the part plus its maximum displacement and the blur radius.
    motion_range = np.abs(rel).max(axis=0).sum() + np.abs(drv[:, 1]).max()
    shift = gain * (1.3 ** pw if cv is None else 1.0) * motion_range
    if dep > 0:
        reach = float(np.hypot(xs - P[0], ys - P[1]).max()) + shift
        zmax = dep * (1.3 ** pw if cv is None else 1.0) * float(np.abs(relz).max()) / zamp
        shift += zmax * (0.12 * reach + 1.6)
    m = int(math.ceil(1.25 * shift + 1.0)) + (int(4.0 * 1.3 + 0.5) if cv is not None else 0) + 3
    y0, y1 = max(0, int(ys.min()) - m), min(H, int(ys.max()) + m + 1)
    x0, x1 = max(0, int(xs.min()) - m), min(W, int(xs.max()) + m + 1)
    oy, ox = np.mgrid[y0:y1, x0:x1].astype(float)
    ce0 = curve_eval(cv, ox, oy) if cv is not None else None       # the first step starts from the same grid in every frame

    def field(i):
        ts = (i + 0.5) / fps
        body_y = drv[i * sub, 1]
        sx, sy = ox.copy(), oy.copy()
        for it in range(3):
            if cv is not None:
                # inextensible: a bone only swings across itself, so the pull is the lateral part of the lag, along the
                # local normal of the curve (a horizontal tail then waves up and down, a hanging one sideways)
                un, nx_, ny_, sd = ce0 if it == 0 else curve_eval(cv, sx, sy)
                vn = np.clip(sd / vmax, -1, 1)
                tq = ts - delay * un - spread * (0.5 + 0.5 * vn)
                lat = gain * un ** pw * (sample(rel[:, 0], tq) + ny_ * (sample(rel[:, 1], tq) - body_y))
                dx, dy = lat * nx_, lat * ny_
                pz = un ** pw
            else:
                if hem is not None:
                    wx, wy, length, center, half_width = hem
                    un = np.clip((sy - np.interp(sx, wx, wy)) / length, 0, 1)
                    vn = np.clip((sx - center) / half_width, -1, 1)
                else:
                    rx, ry = sx - P[0], sy - P[1]
                    un = np.clip((rx * a[0] + ry * a[1]) / L, 0, 1.3)
                    vn = np.clip((rx * tn[0] + ry * tn[1]) / vmax, -1, 1)
                tq = ts - delay * un - spread * (0.5 + 0.5 * vn)
                prof = gain * un ** pw
                dx = prof * sample(rel[:, 0], tq)
                dy = prof * (sample(rel[:, 1], tq) - body_y)
                pz = un ** pw
            if strand:
                if cv is None:
                    lateral = dx * tn[0] + dy * tn[1]
                    dx, dy = lateral * tn[0], lateral * tn[1]
                limit = flex_limit / np.maximum(flex_limit, np.hypot(dx, dy))
                dx, dy = dx * limit, dy * limit
            if dep > 0:
                zn = dep * pz * zsig(tq)                       # -1 (away) .. +1 (towards the viewer) at full depth
                dx = dx + 0.12 * zn * (sx - P[0])              # scale about the root, up to +-12 %
                dy = dy + 0.12 * zn * (sy - P[1]) + 1.6 * zn   # and a little lower when closer
            sx, sy = ox - dx, oy - dy
        Di = np.empty((2,) + ox.shape)
        Di[0], Di[1] = dx, dy
        if cv is not None:                              # a bone drags its neighbourhood along: blur the field so it has no cracks
            Di = gauss_blur_hw(Di, 1.3)
            Di *= np.minimum(1.0, 0.5 * np.hypot(ox - P[0], oy - P[1]))
        return Di
    D = np.stack(pmap(field, range(n)))
    q = np.round(D[0])
    Q = np.zeros_like(D)
    for _ in range(2):                                   # twice round the loop, so frame 0 agrees with frame n-1
        for i in range(n):
            q = np.where(np.abs(D[i] - q) <= 0.5 + hyst, q, np.round(D[i]))
            Q[i] = q

    def moved(i):
        xi, yi = (ox - Q[i, 0]).astype(int), (oy - Q[i, 1]).astype(int)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        res = -np.ones_like(g0)
        box = res[y0:y1, x0:x1]
        box[ok] = piece[yi[ok], xi[ok]]
        if "_ink" in part:
            res = ink_lines.field(res,piece,guard,Q[i,0],Q[i,1],x0,y0)
        return posed(res, i)
    return pmap(moved, range(n)), anchor_shifts(Q, anchors, x0, y0)


def default_spec(sprite_path, g):
    """The hand-made cat-maid rig, expressed as a parts spec (same format the paint tool exports)."""
    parts = []
    for n, d in RIG.items():
        mk = poly_mask(g.shape, d["polygon"]) & (g >= 0)
        ys, xs = np.where(mk)
        parts.append({"name": n, "mask": [[int(x), int(y)] for x, y in zip(xs, ys)], "pivot": list(d["pivot"]),
                      "layer": "front" if n == "arm_L" else "back",
                      "motion": {"type": "swing", "amp": 11 if n == "arm_L" else 6, "phase": 0.0 if n == "arm_L" else -0.9}})
    eyes = np.zeros(g.shape, bool)
    for x0, y0, x1, y1 in EYES:
        eyes[y0:y1 + 1, x0:x1 + 1] = True
    ys, xs = np.where(eyes)
    parts.append({"name": "eyes", "mask": [[int(x), int(y)] for x, y in zip(xs, ys)], "pivot": [0, 0],
                  "layer": "front", "motion": {"type": "blink"}})
    return {"sprite": str(sprite_path), "frames": 8, "fps": 10,
            "bob": {"on": True, "below_row": BOB_BELOW, "amp": 1, "phase": -0.4}, "parts": parts}


def spec_masks(spec, shape):
    out = {}
    for p in spec["parts"]:
        mk = np.zeros(shape, bool)
        for x, y in p["mask"]:
            if 0 <= y < shape[0] and 0 <= x < shape[1]:
                mk[y, x] = True
        out[p["name"]] = pad(mk, MARGIN, False)   # False, not -1: -1 would turn the whole margin into a "part"
    bm = (spec.get("bob") or {}).get("mask")
    if bm:                                       # the painted breathing body
        mk = np.zeros(shape, bool)
        for x, y in bm:
            if 0 <= y < shape[0] and 0 <= x < shape[1]:
                mk[y, x] = True
        out["__bob"] = pad(mk, MARGIN, False)
    return out


def part_line_follows(q, masks, cut_row):
    """Legacy breathing: does the part hang from something above the cut line? (root row, else the top of its mask)"""
    r = q.get("root") if (q["motion"].get("type") == "phys" and q.get("root")) else None
    if r is None and q.get("pivot") and (q["pivot"][0] or q["pivot"][1]):
        r = q["pivot"]
    if r is not None:
        return r[1] < cut_row
    ys_ = np.nonzero(masks[q["name"]])[0]
    if not len(ys_):
        return True
    return float(ys_[ys_ <= np.percentile(ys_, 10)].mean()) - MARGIN < cut_row


def blink_level(style, i, bp):
    """0 open, 1 half closed, 2 closed, for frame i of a loop with one blink every bp frames."""
    k = i % bp
    if style == "slow" and bp >= 6:
        return {bp - 4: 1, bp - 3: 2, bp - 2: 2, bp - 1: 1}.get(k, 0)
    if style == "double" and bp >= 8:
        return 2 if k in (bp - 2, bp - 5) else (1 if k in (bp - 3, bp - 6) else 0)
    if style == "sleepy" and bp >= 4:
        return 2 if k in (bp - 3, bp - 2) else 1            # heavy lids most of the time, shuts once per period
    return 2 if k == bp - 2 else (1 if k == bp - 3 else 0)


_LIGHT = {}


def lighter_lut(pal):
    """index -> the nearest clearly lighter colour OF THE SAME PALETTE (itself if there is none, or for outlines)."""
    key = np.asarray(pal, np.uint8).tobytes()
    if key in _LIGHT:
        return _LIGHT[key]
    p = np.asarray(pal, float)
    luma = p @ np.array([0.299, 0.587, 0.114])
    lut = np.arange(len(p))
    for i in range(len(p)):
        if luma[i] < 55:
            continue                                         # dark outlines stay
        cand = np.nonzero(luma > luma[i] + 14)[0]
        if not len(cand):
            continue
        d = np.linalg.norm(p[cand] - p[i], axis=1)
        if d.min() < 140:
            lut[i] = cand[int(np.argmin(d))]
    _LIGHT[key] = lut
    return lut


def twinkle_level(mo, i, n):
    """2 = peak of a flash, 1 = fading, 0 = off; `rate` flashes per loop, shifted by `phase` (0..1)."""
    u = (i / n * float(mo.get("rate", 2)) + float(mo.get("phase", 0.0))) % 1.0
    return 2 if u < 0.12 else (1 if u < 0.30 else 0)


def squeeze_step(mo, i, n):
    """One press, hold and release. A 9-frame, 3 px press gives 0 1 2 3 3 3 2 1 0."""
    f = (i + round(n * float(mo.get("phase", 0)))) % n
    hold = min(60, max(0, float(mo.get("hold", 25)))) / 100
    ramp = max(1, min((n - 1) // 2, round(n * (1 - hold) / 2)))
    level = min(1, min(f, n - 1 - f) / ramp) if n > 2 else f
    amount = min(6, max(0, int(mo.get("amount", 3))))
    return int(amount * level + 0.5)


def _inside(mask):
    """Pixels at least one cell in from the silhouette, including around holes."""
    return mask & ~dilate_cross(np.pad(~mask, 1, constant_values=True))[1:-1, 1:-1]


def _squeeze_ink(src, inside, light):
    """Separate a dark contour from the fill. Keep its local ink colour for the new rim."""
    edge = (src >= 0) & ~inside
    fill, ink = src.copy(), np.full_like(src, -1)
    # Prefer a direct neighbour to a diagonal one. Transparent borders prevent wraparound.
    offsets = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
    def neighbours(a):
        h, w = a.shape
        padded = np.pad(a, 1, constant_values=-1)
        for dy, dx in offsets:
            yield padded[1+dy:1+dy+h, 1+dx:1+dx+w]

    for near in neighbours(np.where(inside, src, -1)):
        sel = edge & (ink < 0) & (near >= 0) & (light[near] > light[src] + 22)
        fill[sel], ink[sel] = near[sel], src[sel]
    # Under compression a pixel on the new edge may have sampled the old interior.
    for near in neighbours(ink):
        sel = inside & (ink < 0) & (near >= 0)
        ink[sel] = near[sel]
    return fill, ink


def _squeeze_shades(pal, light, colors, direction=-1):
    """One shade step, using only related colours found inside this part."""
    lut = np.arange(len(pal))
    rgb = pal.astype(float)
    chroma = rgb - light[:, None]
    for k in colors:
        diff = direction * (light[colors] - light[k])
        hue = np.linalg.norm(chroma[colors] - chroma[k], axis=1)
        ok = (diff >= 12) & (diff <= 100) & (hue < 58)
        if ok.any():
            lut[k] = colors[ok][np.argmin((diff + hue)[ok])]
    return lut


def _squeeze_map(src, axis, step, bulge):
    """Destination -> source coordinates, relative to the tight box of this part."""
    h, w = src.shape
    # Inverse sampling at pixel centres. Pinch is strongest at the waist.
    # A down press keeps the bottom row in place. A front press spreads radially.
    dx = dy = top = 0
    if axis == "x":
        dx, dy = -min(step, max(0, (w - 3) // 2), w // 4), bulge
    elif axis == "y":
        top, dx = min(step, max(0, h - 3), h // 2), bulge
    else:
        dx = dy = step
    x = np.arange(-max(0, dx), w + max(0, dx)) + .5
    y = np.arange(top - dy, h + dy)[:, None] + .5
    u = (x - w / 2) / (w / 2 + max(0, dx))
    v = 2 * (y - top + dy) / (h - top + 2 * dy) - 1
    if axis == "z":
        spread = 1 - min(.35, 2 * dx / max(w, h)) * np.maximum(0, 1 - u*u - v*v)**2
        sx = (1 + u * spread) * w / 2
        sy = (1 + v * spread) * h / 2
    else:
        profile = np.maximum(0, 1 - 3 * v*v)**2 if axis == "x" else 1 - .72 * v*v
        width = w / 2 + dx * profile
        sx = (x - w / 2) * (w / 2) / width + w / 2
        sy = (1 + v) * h / 2
    ix = np.clip(np.floor(sx).astype(int), 0, w-1)
    iy = np.clip(np.floor(sy).astype(int), 0, h-1)
    valid = (sx >= 0) & (sx < w) & (src[iy, ix] >= 0)
    return -max(0, dx), top - dy, u, v, ix, iy, valid


def squeeze_part(piece, pal, mo, step, guard=None):
    """Deform the selected layer in integer palette space, before posing and attachment."""
    if not step:
        return ink_lines.resting(piece, guard)
    ys, xs = np.nonzero(piece >= 0)
    if not len(xs):
        return ink_lines.resting(piece, guard)
    x0, y0 = xs.min(), ys.min()
    piece = ink_lines.fabric(piece, guard)
    src = piece[y0:ys.max()+1, x0:xs.max()+1]
    h, w = src.shape
    axis = mo.get("axis", "x")
    lighting = mo.get("lighting", "shade")
    bulge = int(mo.get("bulge", -1))
    if lighting == "only":
        mapping = _squeeze_map(src, axis, 0, 0)
    elif bulge < 0 and axis in ("x", "y"):
        # Measure the actual sampled silhouette, including cutouts. Prefer less
        # expansion on ties. The same pixel distance always gives the same result.
        mapping = min((_squeeze_map(src, axis, step, b) for b in range(7)),
                      key=lambda m: abs(np.count_nonzero(m[-1]) - len(xs)))
    else:
        ratio = step / max(1, int(mo.get("amount", 3)))
        mapping = _squeeze_map(src, axis, step, int(min(6, max(0, bulge)) * ratio + .5))
    left, upper, u, v, ix, iy, valid = mapping
    out = np.where(valid, src[iy, ix], -1)
    inside = _inside(src >= 0)
    inner = _inside(valid)
    light = np.asarray(pal, float) @ np.array([.299, .587, .114])
    if lighting != "only":
        fill, ink = _squeeze_ink(src, inside, light)
        out[inner] = fill[iy, ix][inner]
        rim = valid & ~inner & (ink[iy, ix] >= 0)
        out[rim] = ink[iy, ix][rim]
    if lighting != "off" and inner.any() and inside.any():
        # Drift the existing highlight by one cell, then deepen the contact shadow.
        # In 'only' mode the silhouette and every border pixel stay exactly as drawn.
        power = min(1.4, step / 3)
        if axis == "x":
            ox, oy = np.sign(u), 0
            contact = np.abs(u) < .18 * power * (1 - .8 * v*v)
        elif axis == "y":
            ox, oy = 0, -1
            contact = v < -1 + .65 * power * (1 - u*u)
        else:
            ox, oy = -np.sign(u), -np.sign(v)
            contact = u*u + v*v < (.4 * power)**2
        colors = np.unique(src[inside])
        if power >= .5 or lighting == "only":
            hx = np.clip(ix + ox, 0, w-1).astype(int)
            hy = np.clip(iy + oy, 0, h-1).astype(int)
            # Only displace accents, leaving dark interior line work in place.
            high = light[colors].max() - 28
            shift = inner & inside[hy, hx] & (np.maximum(light[out], light[src[hy, hx]]) >= high)
            out[shift] = src[hy, hx][shift]
        shadow = inner & contact
        darker = _squeeze_shades(pal, light, colors)
        out[shadow] = darker[out[shadow]]
        if axis == "z":
            # The lower lip catches light opposite the recessed centre.
            lip = inner & ~contact & (v > 0) & (u*u + v*v < (.4 * power + 2 / min(h, w))**2)
            brighter = _squeeze_shades(pal, light, colors, 1)
            out[lip] = brighter[out[lip]]
    # Crop at the frame boundary; never wrap around to the opposite edge.
    left, upper = x0 + left, y0 + upper
    clipped = np.full_like(piece, -1)
    x1, y1 = min(piece.shape[1], left + out.shape[1]), min(piece.shape[0], upper + out.shape[0])
    clipped[max(0, upper):y1, max(0, left):x1] = out[max(0, -upper):y1-upper, max(0, -left):x1-left]
    if guard is not None:
        y, x = np.indices(ix.shape)
        return ink_lines.field(clipped, piece, guard, x+left-x0-ix, y+upper-y0-iy, left, upper)
    return clipped


def cut_body(g, masks, movers, overlay):
    """Body pixels, repairable gaps, and hand-painted pixels underneath cut parts."""
    removed = np.zeros_like(g, bool)
    for p in movers:
        removed |= masks[p["name"]]
    base = np.where(removed, -1, g)
    hole = removed & (g >= 0)
    painted = None
    if overlay is not None:
        base = np.where(overlay == -2, base, overlay)
        hole &= overlay == -2
        painted = removed & (base >= 0)
    return base, hole, painted


def frame(g0, pal, spec, masks, i, n, phys=None, layers=None, passes=None, probe=None):
    """Render frame i of n from the pad-ed index grid g0, the parts spec and the per-part masks."""
    m, t = MARGIN, i / n
    movers = [p for p in spec["parts"] if p["motion"]["type"] in POSABLE]
    blinkers = [p for p in spec["parts"] if p["motion"]["type"] == "blink"]
    layers = layers or {}
    base, hole, painted = cut_body(g0, masks, movers, layers.get("__body"))

    def piece(q):
        return layers[q["name"]] if q["name"] in layers else np.where(masks[q["name"]], g0, -1)
    cache = phys if phys is not None else {}
    if "__fill" not in cache:                      # the same for every frame of the loop
        repaired = inpaint_holes(base, hole)
        if (hole & (repaired < 0)).any():
            selected = np.zeros_like(hole)
            for mover in movers:
                if mover["motion"]["type"] == "action":
                    selected |= masks[mover["name"]]
            inside = action_interior(base, hole, selected)
            if (inside & (repaired < 0)).any():
                repaired = inpaint_holes(repaired, inside, reach=None)
        cache["__fill"] = np.where(hole, repaired, -1)
    fill = cache["__fill"]                         # only the newly filled hole pixels, at the very back
    bp = int(spec.get("blink_period", n))          # frames between blinks (default: once per loop)
    closed = 2 if i % bp == bp - 2 else (1 if i % bp == bp - 3 else 0)
    for p in blinkers:                                             # glances first: a blink then closes whatever is there
        dx = look_dx(p["motion"].get("look", "none"), i, n)
        if dx:
            base = look_eyes(base, pal, eye_boxes(masks[p["name"]]), masks[p["name"]], dx)
    for style in dict.fromkeys(p["motion"].get("style", "normal") for p in blinkers):       # one pass per blink style
        grp = [p for p in blinkers if p["motion"].get("style", "normal") == style]
        boxes = [b for p in grp for b in eye_boxes(masks[p["name"]])]
        eye_only = np.zeros_like(base, bool)
        for p in grp:
            eye_only |= masks[p["name"]]
        lvl = closed if style == "normal" else blink_level(style, i, bp)
        lids = [[(x + m, y + m) for x, y in ln] for p in grp for ln in (p.get("lids") or [])]
        opened = base
        base = blink(base, pal, boxes, lvl, eye_only if eye_only.any() else None, lids)
        if lvl == 1 and spec.get("_iris_lut"):
            for p in grp:
                if not p["motion"].get("irisLight"):
                    continue
                selected = masks[p["name"]]
                for box in eye_boxes(selected):
                    iris = iris_pixels(opened, pal, box, selected) & (base == opened)
                    for c, tint in spec["_iris_lut"].items():
                        base[iris & (opened == c)] = tint
    for p in spec["parts"]:                                        # twinkle: palette colours get lighter for a moment
        if p["motion"]["type"] == "twinkle":
            lv = twinkle_level(p["motion"], i, n)
            if lv:
                lut = lighter_lut(pal)
                sel = masks[p["name"]] & (base >= 0)
                for _ in range(lv):
                    base = np.where(sel, lut[np.clip(base, 0, len(lut) - 1)], base)
    bob = bob_px(spec, i, n)
    region, flags = masks.get("__bob"), spec.get("_breath")
    cut_row = (spec.get("bob") or {}).get("below_row", BOB_BELOW)
    rows = np.arange(g0.shape[0])
    if bob and region is None:
        cut = min(len(rows), max(0, int(cut_row) + m))
        rows[:cut] = np.minimum(rows[:cut] + bob, cut - 1)

    def bobbed(g, p=None, follows=None):
        if not bob:
            return g
        if p is None and follows is None:
            return bob_region(g, region, bob) if region is not None else g[rows]
        if p is not None:
            follows = part_line_follows(p, masks, cut_row) if flags is None else flags.get(p["name"], False)
        return shift_up(g, bob) if follows else g

    byname = {p["name"]: p for p in spec["parts"]}

    def sample(q):
        # Native actions have their own contact/hold clock.
        motion = q["motion"]
        if motion["type"] == "action" and motion.get("action") != "impact":
            return i
        stride = min(max(1, int(q.get("pixelStep", 1))), 4, max(1, n//2))
        return i - i % stride

    def angle(q):
        i = sample(q)
        t = i / n
        mo = q["motion"]
        if mo["type"] == "track":                       # per-frame angles, e.g. retargeted from MMD
            a_ = mo["angles"]
            return float(a_[min(i, len(a_) - 1)])
        if mo["type"] != "swing":
            return 0.0
        return mo.get("amp", 0) * wv(mo.get("shape", "sin"), 2 * math.pi * mo.get("freq", 1) * t + mo.get("phase", 0))

    poses = spec.get("_pose") or {}

    def posing(q, ops, off):
        """Add q's pose of this frame to a chain: its turn to ops, and turn what was moved so far / add its move to off.
        (Turning a moved picture = turning it, then moving it by the turned move.)"""
        ps = poses.get(q["name"])
        if not ps:
            return
        pa, ox_, oy_ = pose_at(ps["keys"], sample(q), n)
        if pa:
            ops.append((ps["piv"], pa))
            off[0], off[1] = rot_vec(off, pa)
        off[0] += ox_
        off[1] += oy_

    def swinging(q, ops, off):
        a_ = angle(q)
        ops.append(((q["pivot"][0] + m, q["pivot"][1] + m), a_))
        if a_ and (off[0] or off[1]):
            off[0], off[1] = rot_vec(off, a_)

    def placed(res, ops, off, guard):
        res = ink_lines.rotation(res, ops, guard, transform_chain)
        return shift_nowrap(res, int(round(off[0])), int(round(off[1])))

    attachments = (phys or {}).get("__anchors", {})

    def protection(p, source):
        if not p.get("lineGuard"):
            return None
        if not p.get("curveGuard"):
            return pal
        key = ("curveGuard", p["name"])
        if key not in cache:
            cache[key] = curve_ink.Binding(source, pal, p["curveGuard"])
        return cache[key]

    def moved(p):
        i = sample(p)
        t = i / n
        off, ops = [0.0, 0.0], []
        mo = p["motion"]["type"]
        if mo == "phys":
            src = phys[p["name"]][i]                     # its own pose is already applied
        elif mo == "wave":
            pc = piece(p)
            src = wave_part(pc, pc >= 0, p["motion"], p.get("pivot"), t, protection(p, pc))
            posing(p, ops, off)
        else:
            action = p["motion"].get("action") if mo == "action" else None
            if action == "ribbon":
                motion = p["motion"]
                every = max(1, min(n, int(motion.get("every", 2))))
                tick = ((i + round(motion.get("phase", 0)*n)) % n) // every
                key = ("ribbon", p["name"], tick)
                if key not in cache:
                    pc = piece(p)
                    period = (n+every-1)//every
                    cache[key] = part_actions.ribbon(pc, phys_geometry(pc >= 0, p), motion,
                                                     tick / period, pal, protection(p, pc), ticks=period)
                src = cache[key]
            elif action == "ripple":
                motion = p["motion"]
                beat = part_actions.ripple_beat(motion, i, n)
                key = ("ripple", p["name"], beat)
                if key not in cache:
                    pc = piece(p)
                    cache[key] = part_actions.ripple(pc, phys_geometry(pc >= 0, p), motion,
                                                     beat, n, protection(p, pc))
                src = cache[key]
            elif action == "impact":
                motion = p["motion"]
                amount = part_actions.impact_step(motion, i, n)
                key = ("impact", p["name"], amount)
                if key not in cache:
                    pc = piece(p)
                    cache[key] = part_actions.impact(pc, phys_geometry(pc >= 0, p), amount,
                                                     motion.get("spreadHit", 70), protection(p, pc))
                src = cache[key]
            elif action in part_actions.MESH or action == "sweep":
                motion = p["motion"]
                step = part_actions.beat(motion, i, n)
                level = round(motion.get("distance", 4) * part_actions.envelope(step, motion.get("pause", 20)))
                key = ("mesh", p["name"], step if action == "sweep" else level)
                if key not in cache:
                    pc = piece(p)
                    axis = phys_geometry(pc >= 0, p)
                    if action == "sweep":
                        lk = ("light", p["name"])
                        if lk not in cache:
                            cache[lk] = part_actions.sweep_lut(pc, pal, lighter_lut(pal))
                        cache[key] = part_actions.sweep(ink_lines.resting(pc, protection(p, pc)), axis, step, motion.get("width", 3), cache[lk])
                    else:
                        cache[key] = part_actions.deform(pc, axis, action, level, protection(p, pc))
                src = cache[key]
            elif mo == "squeeze":
                step = squeeze_step(p["motion"], i, n)
                key = ("squeeze", p["name"], step)
                if key not in cache:
                    pc = piece(p)
                    cache[key] = squeeze_part(pc, pal, p["motion"], step, protection(p, pc))
                src = cache[key]
            else:
                src = piece(p)
            own = poses.get(p["name"])
            swinging(p, ops, off)
            bd = bends_at(own["keys"], i, n, own["segs"]) if own is not None and own.get("bone") is not None else []
            if action in part_actions.BONES and bd:
                auto = part_actions.bends(p["motion"], i, n, own["segs"])
                bd = [a+b for a,b in zip(bd, auto)]
            if any(bd):
                pa, x, y = pose_at(own["keys"], i, n)
                if action in part_actions.BONES:
                    key = ("joints", p["name"], pa, tuple(bd))
                    if key not in cache:
                        cache[key] = bend_part(src, own["bone"], fine_angles(pa, bd, len(own["bone"]) - 1, p["motion"].get("focus", 50)), protection(p, src), action)
                    src = cache[key]
                else:
                    src = bend_part(src, own["bone"], fine_angles(pa, bd, len(own["bone"]) - 1, p["motion"].get("focus", 50)), protection(p, src))
                off[0] += x
                off[1] += y
            else:
                if (p.get("curveGuard") and p.get("lineGuard")
                        and (mo == "none" or action in part_actions.BONES)):
                    binding = protection(p, src)
                    src = binding.draw(binding.fabric, lambda y, x: (y, x))
                posing(p, ops, off)

        child = p
        for parent in part_parents(p, byname):
            shifts = attachments.get(child["name"])
            if shifts is not None:
                dx, dy = shifts[sample(parent)]
                off[0] += dx
                off[1] += dy
            swinging(parent, ops, off)
            posing(parent, ops, off)
            child = parent
        guard = pal if p.get("lineGuard") else None
        if mo in ("swing", "track") and not bd:
            guard = protection(p, src)
        res = placed(src, ops, off, guard)
        if flags is None and p.get("parent"):
            owner = attachment_owner(p, "breath", byname)
            if owner.get("breath") is not None:
                return bobbed(res, follows=bool(owner["breath"]))
            return bobbed(res, owner)
        return bobbed(res, p)

    # the head: its region of the body moves by this frame's offset, and so does everything hanging from it
    hd = spec.get("_head")
    hx, hy = hd["offs"][i] if hd else (0, 0)
    att = hd["attached"] if hd else set()
    hm = hd["mask"] if hd else None
    if hm is not None and bob:                     # where the head is after the breathing
        if region is None:
            hm = hm[rows]
        else:
            lifted = np.zeros_like(hm)
            lifted[:-bob] = (hm & region)[bob:]
            hm = lifted | (hm & ~region)

    def headed(g, follows):
        return np.roll(np.roll(g, hy, 0), hx, 1) if follows and (hx or hy) else g

    def head_region(g, heal):
        return shift_region(g, hm, hx, hy, heal) if hm is not None else g

    if probe is not None:
        # Inspect the selected layer before occlusion, shadows and timeline edits.
        return headed(moved(byname[probe]), probe in att)

    zl = (phys or {}).get("__z", {})

    def lay(q):                                    # a part with depth passes in front of / behind the body frame by frame
        z = zl.get(q["name"])
        return q.get("layer") if z is None else ("front" if z[sample(q)] > 0 else "back")
    # Pixels painted by hand on the body layer inside a part's own hole are what that part used to hide, so they belong
    # right under the part. While the part is in front of the body that changes nothing; while it is behind (a back part,
    # or a part with depth swinging away) the body layer would otherwise cover the part with its own hole paint.
    back = [p for p in movers if lay(p) == "back"]
    under = {}
    if painted is not None and painted.any():
        taken = np.zeros_like(painted)
        for p in back:
            sel = painted & masks[p["name"]] & ~taken
            if sel.any():
                under[p["name"]] = np.where(sel, base, -1)
                taken |= sel
        if taken.any():
            base = np.where(taken, -1, base)
    # Record the frontmost part as the layers go down. This captures the
    # actual result of physics, parent transforms, overlaps and depth swaps.
    stack = [(None, head_region(bobbed(fill), False))]
    for p in back:
        if p["name"] in under:
            stack.append((None, head_region(bobbed(under[p["name"]]), False)))
        stack.append((p, headed(moved(p), p["name"] in att)))
    body = head_region(bobbed(base), True)
    stack.append((None, body))
    for p in movers:
        if lay(p) != "back":
            stack.append((p, headed(moved(p), p["name"] in att)))
    if passes is not None:
        owners = np.full(g0.shape, -1, np.int32)
        ids = {p["name"]: j for j, p in enumerate(spec["parts"])}
        visible = np.full_like(g0, -1)
        for p, layer in stack:
            hit = layer >= 0
            visible[hit] = layer[hit]
            owners[hit] = ids[p["name"]] if p else -1
        # Embedded effects move with the body. Never claim a foreground layer.
        exposed = (owners == -1) & (body >= 0)
        for q in spec["parts"]:
            if q["motion"]["type"] in POSABLE or not (q.get("shadow") or {}).get("enabled"):
                continue
            mark = np.where(base >= 0, masks[q["name"]].astype(int), -1)
            mask = head_region(bobbed(mark), False) == 1
            owners[exposed & mask] = ids[q["name"]]
        passes.append(owners)
        return visible
    return composite([layer for _, layer in stack])


def build_layers(g, pal, spec):
    """Hand-edited layers of the paint tool.
    part["px"]      = [[x, y, rgb], ...]  the part's OWN pixels (painted / stretched), replacing "the sprite inside
                      the mask"; the mask still says which sprite pixels were cut out of the body.
    spec["body_ov"] = [[x, y, rgb | -1], ...]  edits on the body layer (-1 = erased), e.g. what a part used to hide.
    Returns (palette possibly extended with new colours, {name: pad-ed index grid, "__body": pad-ed overlay with
    -2 = unchanged}). Coordinates are sprite pixels."""
    pal = [tuple(int(v) for v in c) for c in pal]
    index = {c: i for i, c in enumerate(pal)}

    def ci(rgb):
        c = ((rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255)
        if c not in index:
            index[c] = len(pal)
            pal.append(c)
        return index[c]

    H, W = g.shape
    out = {}
    for part in spec["parts"]:
        if part.get("px"):
            a = -np.ones((H, W), int)
            for x, y, rgb in part["px"]:
                if 0 <= x < W and 0 <= y < H:
                    a[y, x] = ci(int(rgb))
            out[part["name"]] = pad(a)
    if spec.get("body_ov"):
        a = np.full((H, W), -2, int)
        for x, y, rgb in spec["body_ov"]:
            if 0 <= x < W and 0 <= y < H:
                a[y, x] = -1 if int(rgb) < 0 else ci(int(rgb))
        out["__body"] = pad(a, MARGIN, -2)
    return np.array(pal, np.uint8), out


def guided_repair(spec, guide):
    """Generate reversible body_ov edits scoped to one cut. Never use animated pixels as donors."""
    g, pal = load_sprite(spec)
    pal, layers = build_layers(g, pal, {"parts": [], "body_ov": spec.get("body_ov")})
    masks = spec_masks(spec, g.shape)
    cuts = [masks[p["name"]][MARGIN:-MARGIN, MARGIN:-MARGIN] for p in spec["parts"]
            if p["motion"]["type"] in POSABLE]
    target = masks[guide["part"]][MARGIN:-MARGIN, MARGIN:-MARGIN]
    count = np.zeros_like(g, dtype=np.int32)
    for cut in cuts:
        count += cut
    writable = target & (count == 1) & (g >= 0)
    source = g.copy()
    if "__body" in layers:
        edits = layers["__body"][MARGIN:-MARGIN, MARGIN:-MARGIN]
        if not guide.get("replace"):
            writable &= edits == -2
        source = np.where(edits == -2, g, edits)
    rgb = pal.astype(np.int32) @ np.array([65536, 256, 1], np.int32)
    donor = np.full_like(g, -1, dtype=np.int32)
    valid = (source >= 0) & (count == 0)
    donor[valid] = rgb[source[valid]]
    return underpaint.guided(donor, target, writable, guide)


def repair_body(spec):
    """New body-layer pixels from the editor's repair command, in sprite coordinates and RGB."""
    g, pal = load_sprite(spec)
    pal, layers = build_layers(g, pal, {"parts": [], "body_ov": spec.get("body_ov")})
    base, hole, _ = cut_body(pad(g), spec_masks(spec, g.shape),
                             [p for p in spec["parts"] if p["motion"]["type"] in POSABLE], layers.get("__body"))
    result = inpaint_holes(base, hole, reach=None)
    ys, xs = np.nonzero(hole & (result >= 0))
    rgb = pal[result[ys, xs]].astype(int)
    colors = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    return np.stack((xs - MARGIN, ys - MARGIN, colors), axis=1).tolist()


def render_rgba(g, pal):
    a = np.zeros(g.shape + (4,), np.uint8)
    m = g >= 0
    a[m, :3] = pal[g[m]]
    a[m, 3] = 255
    return Image.fromarray(a, "RGBA")


def apply_style(spec):
    """Whole-character style = global multipliers on every part (spec["style"] = {"amp": x, "soft": +d}); returns a copy."""
    st = spec.get("style") or {}
    k, d = float(st.get("amp", 1.0)), float(st.get("soft", 0.0))
    if k == 1.0 and d == 0.0:
        return spec
    parts = []
    for p in spec["parts"]:
        mo = dict(p["motion"])
        t = mo.get("type")
        if t == "phys":
            mo["amp"] = float(mo.get("amp", 1.0)) * k
            mo["soft"] = min(1.0, max(0.0, float(mo.get("soft", 0.5)) + d))
        elif t == "swing":
            mo["amp"] = float(mo.get("amp", 0.0)) * k
        elif t == "wave":
            mo["amp"] = float(mo.get("amp", 0.0)) * k
            mo["lift"] = float(mo.get("lift", 0.0)) * k
        parts.append(dict(p, motion=mo))
    return dict(spec, parts=parts)


def inherit_attachment_settings(spec):
    parts = {p["name"]: p for p in spec["parts"]}
    attached = [p for p in parts.values() if p.get("parent") in parts and p["motion"]["type"] in POSABLE]
    flags, head = spec.get("_breath"), spec.get("_head")
    if flags is not None:
        flags = {**flags, **{p["name"]: flags[attachment_owner(p, "breath", parts)["name"]] for p in attached}}
        spec = dict(spec, _breath=flags)
    if head is not None:
        members = set(head["attached"])
        for p in attached:
            owner = attachment_owner(p, "head", parts)
            if owner["name"] in head["attached"] or owner["motion"]["type"] == "head":
                members.add(p["name"])
            else:
                members.discard(p["name"])
        spec = dict(spec, _head=dict(head, attached=members))
    return spec


def assign_shared_pixels(spec, g, masks, layers):
    """Give each pixel cut from the source image to the top visible part at rest."""
    parts = [p for p in spec["parts"] if p["motion"]["type"] in POSABLE]
    parts.sort(key=lambda p: p.get("layer") != "back")
    claimed = np.zeros_like(g, bool)
    for p in reversed(parts):
        name = p["name"]
        mask = masks[name]
        if name in layers:
            claimed |= mask & (layers[name] >= 0)        # keep authored layer pixels as drawn
        else:
            if (mask & claimed).any():
                layers[name] = np.where(mask & ~claimed, g, -1)
            claimed |= mask & (g >= 0)


def render_frames(spec, passes=None, probe=None):
    """Index grids (n, H, W; -1 = transparent) and the palette for a parts spec."""
    spec = with_room(apply_style(spec))
    g, pal = load_sprite(spec)
    pal, layers = build_layers(g, pal, spec)
    g0, masks = pad(g), spec_masks(spec, g.shape)
    pal, iris_lut = iris_shades(g0, pal, spec, masks)
    if iris_lut:
        spec = dict(spec, _iris_lut=iris_lut)
    flags = breath_flags(spec, masks)
    if flags is not None:
        spec = dict(spec, _breath=flags)
    n = int(spec.get("frames", 8))
    hd = head_setup(spec, masks, n)
    if hd is not None:
        spec = dict(spec, _head=hd)
    phys = {}
    pcs = {}
    for p in spec["parts"]:
        if p["motion"]["type"] == "phys":
            pcs[p["name"]] = layers[p["name"]] if p["name"] in layers else np.where(masks[p["name"]], g0, -1)
    pose = {}
    for p in spec["parts"]:
        ks = pose_keys(p, n)
        automatic = p["motion"]["type"] == "action" and p["motion"].get("action") in part_actions.BONES
        if (ks or automatic) and p["motion"]["type"] in POSABLE:
            piv = pose_pivot(p, masks, pcs)
            bent = automatic or any(any(k.get("b") or []) for k in ks)
            pose[p["name"]] = {"keys": ks, "piv": piv, "segs": part_segs(p),
                               "bone": bone_points(p, masks, pcs, piv) if bent else None}
    if pose:
        spec = dict(spec, _pose=pose)
    rkeys = root_keys(spec, n)
    if rkeys:
        spec = dict(spec, _root=rkeys)
    spec = inherit_attachment_settings(spec)
    assign_shared_pixels(spec, g0, masks, layers)
    anchors = {}
    for p in spec["parts"]:
        parent = p.get("parent")
        if parent in pcs and parent != p["name"] and p["motion"]["type"] in POSABLE:
            anchor = part_anchor(p, masks)
            if anchor is not None:
                anchors.setdefault(parent, {})[p["name"]] = anchor

    def one_part(p):
        name = p["name"]
        z = {}
        if p.get("lineGuard"):
            p = dict(p,_ink=pal)
        resting = pcs[name]
        points = tuple(anchors.get(name, {}).values())
        fr, shifts = phys_part_frames(layers.get(name, resting), resting >= 0, p, spec, n, anchors=points, zout=z)
        return fr, shifts, z

    attachments, zdepth = {}, {}
    pparts = [p for p in spec["parts"] if p["motion"]["type"] == "phys"]
    for p, (fr, shifts, z) in zip(pparts, pmap(one_part, pparts, "part")):
        name = p["name"]
        phys[name] = fr
        for j, child in enumerate(anchors.get(name, {})):
            attachments[child] = shifts[:, j]
        zdepth.update(z)
    if attachments:
        phys["__anchors"] = attachments
    if zdepth:
        phys["__z"] = zdepth
    grids = [frame(g0, pal, spec, masks, i, n, phys, layers, passes, probe) for i in range(n)]
    if probe is not None:
        return grids, pal
    if rkeys:                                            # the whole character, after everything else (hand edits: on top, as shown)
        grids = [shift_nowrap(g_, *root_px(rkeys, i, n)) for i, g_ in enumerate(grids)]
        if passes is not None:
            for i, owners in enumerate(passes):
                passes[i] = shift_nowrap(owners, *root_px(rkeys, i, n))
    return apply_frame_edits(grids, pal, spec.get("frame_edits"))


def motion_footprint(spec, name):
    """Changed cells and the most changed pose, measured against source frame 1."""
    if not any(p["name"] == name and p["motion"]["type"] in POSABLE for p in spec["parts"]):
        raise ValueError("Select a movable layer")
    frames, pal = render_frames(spec, probe=name)
    hits = np.zeros_like(frames[0], dtype=np.int32)
    peak, score = 0, 0
    for i, grid in enumerate(frames[1:], 1):
        diff = grid != frames[0]
        hits += diff
        changed = np.count_nonzero(diff)
        if changed > score:
            peak, score = i, changed
    margin = MARGIN + room(spec)
    area = np.s_[margin:-margin, margin:-margin]
    strength = hits[area] / max(1, len(frames)-1)
    rgba = np.zeros(strength.shape + (4,), np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = 206 - 145 * strength
    rgba[..., 2] = 53
    rgba[..., 3] = np.where(strength > 0, 84 + 114 * strength, 0)
    return (Image.fromarray(rgba), render_rgba(frames[peak][area], pal),
            peak, int(np.count_nonzero(strength)))


def apply_frame_edits(grids, pal, edits):
    """Hand edits on single frames, made last: {"<frame>": [[x, y, rgb], ...]} in frame-grid pixels (the frame as shown,
    margin included); rgb -1 = transparent. Colours not in the palette are added to it."""
    if not edits:
        return grids, pal
    pal = np.asarray(pal)
    index = {(int(r) << 16) | (int(g_) << 8) | int(b): k for k, (r, g_, b) in enumerate(pal.tolist())}
    extra = []
    out = []
    for i, g in enumerate(grids):
        ed = edits.get(str(i)) or edits.get(i)
        if not ed:
            out.append(g)
            continue
        g = g.copy()
        H, W = g.shape
        for x, y, c in ed:
            if not (0 <= x < W and 0 <= y < H):
                continue
            if c < 0:
                g[y, x] = -1
                continue
            if c not in index:
                index[c] = len(pal) + len(extra)
                extra.append([(c >> 16) & 255, (c >> 8) & 255, c & 255])
            g[y, x] = index[c]
        out.append(g)
    if extra:
        pal = np.vstack([pal, np.array(extra, dtype=pal.dtype)])
    return out, pal


def grid_to_p(g, pal, scale=1, bg=None):
    """Palette image from an index grid: colour i -> palette slot i+1, transparent -> slot 0.
    With `bg` (r, g, b) the transparent slot is filled with that colour instead."""
    if len(pal) > 255:
        # Imported frames can have different palettes. Reserve slot 0 for the background.
        opaque = g >= 0
        used, pixels = np.unique(g[opaque], return_inverse=True)
        pal = np.asarray(pal, dtype=np.uint8)[used]
        if len(pal) > 255:
            colors = pal[pixels][None, :, :]
            quantized = Image.fromarray(colors, "RGB").quantize(colors=255, dither=Image.Dither.NONE)
            pixels = np.asarray(quantized).ravel()
            pal = np.asarray(quantized.getpalette(), dtype=np.uint8).reshape(-1, 3)[:255]
        g = np.full(g.shape, -1, dtype=int)
        g[opaque] = pixels
    im = Image.fromarray((g + 1).astype(np.uint8), "P")
    flat = [bg[0], bg[1], bg[2]] if bg else [0, 0, 0]
    for c in pal:
        flat += [int(c[0]), int(c[1]), int(c[2])]
    im.putpalette(flat + [0] * (768 - len(flat)))
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    return im


def export_gif(grids, pal, path, fps=10, scale=4, bg=None, durations=None):
    """Looping GIF with frame durations in ms and exact colours when they fit the frame palette."""
    frames = [grid_to_p(g, pal, scale, bg) for g in grids]
    dur = [max(10, int(round(d))) for d in durations] if durations else max(1, round(1000 / fps))
    kw = dict(save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=False)
    if bg is None:
        kw.update(transparency=0, disposal=2)
    frames[0].save(path, **kw)
    return path


def export_sheet(grids, pal, path_png, path_json, fps=10, name="sprite", durations=None):
    """Horizontal sprite sheet (RGBA PNG, 1x) + Aseprite-style JSON frame table."""
    h, w = grids[0].shape
    sheet = Image.new("RGBA", (w * len(grids), h), (0, 0, 0, 0))
    for i, g in enumerate(grids):
        sheet.paste(render_rgba(g, pal), (i * w, 0))
    sheet.save(path_png)
    dur = [int(round(d)) for d in durations] if durations else [round(1000 / fps)] * len(grids)
    frames = {f"{name} {i}": {"frame": {"x": i * w, "y": 0, "w": w, "h": h}, "duration": dur[i]} for i in range(len(grids))}
    Path(path_json).write_text(json.dumps({"frames": frames, "meta": {"image": Path(path_png).name, "size": {"w": w * len(grids), "h": h},
                               "frameTags": [{"name": "loop", "from": 0, "to": len(grids) - 1, "direction": "forward"}]}}, indent=1), encoding="utf-8")


def decode_hand_frame(data_url, shape, pal, index):
    """A hand-drawn frame (PNG data URL) as an index grid of the frame size; colours not in the palette are added.
    A picture of another size is placed at the top left (the frame size changes only with the sprite)."""
    import base64
    im = Image.open(io.BytesIO(base64.b64decode(str(data_url).split(",")[-1]))).convert("RGBA")
    a = np.asarray(im)
    H, W = shape
    g = -np.ones(shape, int)
    h, w = min(H, a.shape[0]), min(W, a.shape[1])
    sub = a[:h, :w]
    for y, x in zip(*np.nonzero(sub[..., 3] > 127)):
        c = (int(sub[y, x, 0]), int(sub[y, x, 1]), int(sub[y, x, 2]))
        if c not in index:
            index[c] = len(pal)
            pal.append(c)
        g[y, x] = index[c]
    return g


def source_timeline(spec, passes=None):
    """The frames as they play: spec["timeline"] lists them in order, each {"g": k} (generated frame k of the physics
    loop, hand edits included) or {"h": "<png data url>"} (drawn by hand, the physics does not touch it), with an
    optional "ms" (default 1000 / fps). Without a timeline: the generated frames in order.
    Returns (grids, palette, durations in ms, kinds 'g' / 'h')."""
    grids, pal = render_frames(spec, passes)
    return arrange_timeline(grids, pal, spec)


def arrange_timeline(grids, pal, spec):
    """Arrange generated or external frame grids without re-rendering a sprite."""
    fps = float(spec.get("fps", 10)) or 10.0
    tl = spec.get("timeline") or None
    if not tl:
        return grids, pal, [1000.0 / fps] * len(grids), ["g"] * len(grids)
    pal = [tuple(int(v) for v in c) for c in np.asarray(pal).tolist()]
    index = {c: i for i, c in enumerate(pal)}
    n, shape = len(grids), grids[0].shape
    out, durs, kinds = [], [], []
    for e in tl:
        if "h" in e and e["h"]:
            out.append(decode_hand_frame(e["h"], shape, pal, index))
            kinds.append("h")
        else:
            out.append(grids[int(e.get("g", 0)) % n])
            kinds.append("g")
        ms = e.get("ms")
        durs.append(float(ms) if ms else 1000.0 / fps)
    if not out:
        return grids, np.asarray(pal), [1000.0 / fps] * n, ["g"] * n
    return out, np.asarray(pal), durs, kinds


def timeline_frames(spec, source_png=None):
    """Shade visible owners after timeline ordering, leaving hand frames intact."""
    parts = spec["parts"]
    if not any((p.get("shadow") or {}).get("enabled") for p in parts):
        return source_timeline(spec)
    owners = []
    grids, pal, durs, kinds = source_timeline(spec, owners)
    if source_png is not None:
        _write_sheet(grids, pal, source_png)
    timeline = spec.get("timeline")
    labels = []
    for i, kind in enumerate(kinds):
        j = int(timeline[i].get("g", 0)) % len(owners) if timeline else i
        labels.append(None if kind == "h" else owners[j])
    output, pal = part_shadow.overlay(grids, np.asarray(pal), labels, parts, shift_nowrap)
    return output, pal, durs, kinds


def _write_sheet(grids, pal, buf):
    g = np.concatenate(grids, axis=1)
    render_rgba(g, np.asarray(pal)).save(buf, "PNG", compress_level=1)
    return np.unique(g[g >= 0])


def preview_sheet(spec, source_png=None):
    """The editor's live preview: every frame side by side as PNG bytes, and the same report as run(). Nothing is written
    to disk and no GIF is made (the page plays the sheet itself), so a change in the editor shows up sooner."""
    grids, pal, durs, kinds = timeline_frames(spec, source_png)
    piv, bones = pose_pivots(spec)
    count = int(spec.get("frames", 8))
    auto = {p["name"]: [part_actions.bends(p["motion"], i, count, part_segs(p)) for i in range(count)]
            for p in spec["parts"] if p["motion"]["type"] == "action"
            and p["motion"].get("action") in part_actions.BONES}
    pal = np.asarray(pal)
    n = len(grids)
    h, w = grids[0].shape
    buf = io.BytesIO()
    used = _write_sheet(grids, pal, buf)
    cols = len(np.unique(pal[used].reshape(-1, 3), axis=0)) if len(used) else 0
    return buf.getvalue(), {"frames": n, "size": [w, h], "colors_used": cols, "palette": int(len(pal)),
                            "durations": [round(d, 2) for d in durs], "kinds": kinds, "pivots": piv, "bones": bones, "autoBends": auto, "sub": SUB}


def run(spec, out, scale=5):
    """Render a parts spec to out/: frames, sheet, preview.gif, rig.json. Returns a small report."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    grids, pal, durs, _ = timeline_frames(spec)
    n = len(grids)
    imgs = []
    for i, g in enumerate(grids):
        im = render_rgba(g, pal)
        im.save(out / f"f{i:02d}.png")
        imgs.append(im)
    w, h = imgs[0].size
    sheet = Image.new("RGBA", (w * n, h), (0, 0, 0, 0))
    for i, im in enumerate(imgs):
        sheet.paste(im, (i * w, 0))
    sheet.save(out / "sheet.png")
    gifs = [preview(im, scale) for im in imgs]
    gifs[0].save(out / "preview.gif", save_all=True, append_images=gifs[1:],
                 duration=[round(d) for d in durs], loop=0)
    cols = len(np.unique(np.concatenate([np.asarray(i)[np.asarray(i)[..., 3] > 0][:, :3] for i in imgs]), axis=0))
    (out / "rig.json").write_text(json.dumps(spec), encoding="utf-8")
    return {"frames": n, "size": [w, h], "colors_used": cols, "palette": int(len(pal))}


def trim_frames(grids, keep=1):
    """Cut the empty border every frame shares (all frames keep the same size and place), leaving `keep` pixels."""
    any_ = np.zeros(grids[0].shape, bool)
    for g in grids:
        any_ |= g >= 0
    if not any_.any():
        return grids
    ys, xs = np.nonzero(any_)
    h, w = any_.shape
    y0, y1 = max(0, ys.min() - keep), min(h, ys.max() + 1 + keep)
    x0, x1 = max(0, xs.min() - keep), min(w, xs.max() + 1 + keep)
    return [g[y0:y1, x0:x1] for g in grids]


def export(spec, out_dir, name=None, scale=4, bg=None, sheet=True, trim=False):
    """Final export: <name>.gif (transparent unless bg) and optionally <name>_sheet.png + .json.
    trim: cut the empty border all frames share (useful with a big room around the drawing)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or Path(spec["sprite"]).stem
    grids, pal, durs, _ = timeline_frames(spec)
    if trim:
        grids = trim_frames(grids)
    fps = int(spec.get("fps", 10))
    res = {"gif": str(export_gif(grids, pal, out_dir / f"{name}.gif", fps, scale, bg, durs))}
    if sheet:
        export_sheet(grids, pal, out_dir / f"{name}_sheet.png", out_dir / f"{name}_sheet.json", fps, name, durs)
        res["sheet"], res["json"] = str(out_dir / f"{name}_sheet.png"), str(out_dir / f"{name}_sheet.json")
    h, w = grids[0].shape
    res.update({"frames": len(grids), "frame_size": [w, h], "gif_size": [w * scale, h * scale], "fps": fps})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sprite")
    ap.add_argument("out")
    ap.add_argument("--parts", default="", help="parts.json exported by the paint tool; default = built-in cat-maid rig")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--scale", type=int, default=5)
    a = ap.parse_args()
    if a.parts:
        spec = json.loads(Path(a.parts).read_text(encoding="utf-8"))
        spec["sprite"] = a.sprite
    else:
        g, _ = to_index(Image.open(a.sprite))
        spec = default_spec(a.sprite, g)
    spec["frames"], spec["fps"] = a.frames, a.fps
    print(run(spec, a.out, a.scale))


if __name__ == "__main__":
    main()
