"""Optional palette-index shadow pass on the final visibility map."""
import numpy as np


def overlay(frames, palette, owners, parts, shift):
    colors = [tuple(map(int,c)) for c in palette]
    index = {c:i for i,c in enumerate(colors)}
    tables = {}
    result = []
    for frame, labels in zip(frames, owners):
        if labels is None:
            result.append(frame)
            continue
        out = frame.copy()
        for k, part in enumerate(parts):
            s = part.get("shadow") or {}
            if not s.get("enabled"):
                continue
            opacity = np.clip(int(s.get("opacity",35)),0,100)
            if not opacity:
                continue
            mask = (labels==k) & (frame>=0)
            dx,dy = [int(np.clip(s.get(axis,2),-32,32)) for axis in ("dx","dy")]
            mode = s.get("mode","rim")
            if mode=="cast":
                hit = (shift(mask.astype(int),dx,dy)>0) & (labels==-1) & (frame>=0)
            elif mode=="solid":
                hit = mask
            else:
                hit = mask & (shift(mask.astype(int),-dx,-dy)<=0)
            if not hit.any():
                continue
            if k not in tables:
                pigment = bytes.fromhex(s.get("color","#372b53").lstrip("#"))
                if len(pigment)!=3:
                    raise ValueError("Expected six-digit shadow colour")
                tint = np.array(list(pigment),float)
                tables[k] = (tint, np.full(len(palette), -1, dtype=int))
            # Only allocate shades for colours actually covered on this part.
            tint, lut = tables[k]
            src = frame[hit]
            missing = np.unique(src[lut[src] < 0])
            if missing.size:
                rgb = np.rint(palette[missing]*(1-opacity/100)+tint*(opacity/100)).astype(int)
                for i,c in zip(missing, map(tuple, rgb.tolist())):
                    if c not in index:
                        index[c] = len(colors)
                        colors.append(c)
                    lut[i] = index[c]
            # All passes read pristine indices. Overlapping casts never compound.
            out[hit] = lut[src]
        result.append(out)
    return result,np.asarray(colors,np.uint8)
