# Copyright 2026 PixelBreath contributors. Licensed under the Apache License, Version 2.0.
"""Extend a visible material underneath a cut layer, once, in the rest pose."""

import numpy as np


def guided(base, target, writable, guide):
    """Arrays are unpadded. base holds packed RGB, -1 = transparent.

    Work in oriented scanlines with the donor on the right. Never cross
    alpha, another cut, or the opposite side of a concave mask to get a
    sample. Negative output means *explicit* transparency, not a vagrant
    hole that the renderer can fill again.
    """
    mode = guide.get("mode", "texture" if guide.get("texture") else "tone")
    if mode not in ("tone", "texture", "solid", "clear"):
        raise ValueError("Unknown fill mode")
    if mode == "solid" and not 0 <= int(guide["color"]) <= 0xffffff:
        raise ValueError("Invalid paint colour")
    side = guide["side"]
    if side not in ("left", "right", "up", "down"):
        raise ValueError("Unknown donor side")
    vertical = side in ("up", "down")
    reverse = side in ("left", "up")

    def orient(a):
        a = a.T if vertical else a
        return a[:, ::-1] if reverse else a

    src, mask, edit = map(orient, (base, target, writable & target))
    height, width = src.shape
    inset = max(0, min(12, int(guide.get("inset", 1))))
    depth = max(1, min(16, int(guide.get("depth", 4))))
    points = {}
    for x, y in guide.get("line", []):
        u, v = (y, x) if vertical else (x, y)
        points[int(v)] = width-1-int(u) if reverse else int(u)
    rows = sorted(points)
    if guide.get("line") and len(rows) < 2:
        raise ValueError("Place points on two different scanlines")
    limits = np.interp(np.arange(height), rows, [points[r] for r in rows]).round() if rows else None
    outline = guide.get("ink")
    if outline is not None and not 0 <= int(outline) <= 0xffffff:
        raise ValueError("Invalid outline colour")
    result = []

    def emit(u, v, c):
        x = width-1-u if reverse else u
        result.append([int(v), int(x), int(c)] if vertical else [int(x), int(v), int(c)])

    for v in np.flatnonzero(edit.any(axis=1)):
        if rows and not rows[0] <= v <= rows[-1]:
            continue
        boundary = int(limits[v]) if rows else -1
        edges = np.flatnonzero(np.diff(np.r_[False, mask[v], False]))
        for start, end in zip(edges[::2], edges[1::2]):
            # Sample a contiguous strip. The inset skips the existing dark rim.
            strip = []
            for i in range(end, min(width, end+inset+max(3, depth))):
                if src[v, i] < 0 or mask[v, i]:
                    break
                strip.append(int(src[v, i]))
            strip = strip[inset:]
            color = None
            if strip:
                # A one-pixel rim or a stray highlight must not become an
                # entire band. Use the local median, snapped to a real
                # palette entry on the same scanline.
                samples = list(strip[:3])
                for row in (v-1, v+1):
                    if not 0 <= row < height:
                        continue
                    for i in range(end+inset, min(width, end+inset+3)):
                        if mask[row, i] or src[row, i] < 0:
                            break
                        samples.append(int(src[row, i]))
                rgb = (np.asarray(samples)[:, None] >> [16, 8, 0]) & 255
                distances = np.abs(rgb[:min(3,len(strip))] - np.median(rgb, axis=0)).sum(axis=1)
                color = strip[int(distances.argmin())]
            # Keep fine folds near the seam. Do not reflect a whole other
            # object just because it touches the chosen material.
            texture = strip[:depth] if mode == "texture" else []
            if len(texture) > 1:
                tones = (np.asarray(texture)[:, None] >> [16, 8, 0]) & 255
                jumps = np.flatnonzero(np.max(np.abs(np.diff(tones,axis=0)),axis=1) > 80)
                if len(jumps):
                    texture = texture[:jumps[0]+1]
            for u in range(start, end):
                if not edit[v,u]:
                    continue
                if mode == "clear" or u < boundary:
                    emit(u, v, -1)
                elif u == boundary and outline is not None:
                    emit(u, v, outline)
                elif mode == "solid":
                    emit(u, v, guide["color"])
                elif color is not None:
                    # Texture reflects just the adjacent strip, then falls
                    # back to the dominant colour instead of tiling a seam.
                    d = end-u-1
                    emit(u, v, texture[d] if d < len(texture) else color)
    return result
