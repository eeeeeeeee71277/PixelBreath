"""Restore only coherent high-contrast strokes from the source layer."""
import numpy as np
import curve_ink


def strokes(piece, pal):
    y,x = np.nonzero(piece>=0)
    if not len(x):
        return y,x
    lum = np.asarray(pal,float) @ [.299,.587,.114]
    base = np.where(piece>=0,lum[np.maximum(piece,0)],-1000)
    padded = np.pad(base,1,constant_values=-1000)
    c = base[y,x]
    def at(dy,dx):
        return padded[y+1+dy,x+1+dx]
    thin = np.zeros(len(c),bool)
    for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
        l,r = at(dy,dx),at(-dy,-dx)
        # Internal fold, or a dark outline with alpha on one side.
        thin |= ((l-c>44)&((r-c>44)|(r<0))) | ((r-c>44)&(l<0))
    mask = np.zeros_like(piece,bool)
    mask[y[thin],x[thin]]=True
    pad = np.pad(mask,1)
    support = np.zeros_like(c)
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dx or dy:
                support += pad[y+dy+1,x+dx+1] & (abs(at(dy,dx)-c)<68)
    keep = thin & (support>=2)
    # Restore a terminal cell only when its neighbour is already part
    # of a supported stroke. Isolated dots and two-cell specks stay out.
    core = np.zeros_like(mask)
    core[y[keep],x[keep]] = True
    core = np.pad(core,1)
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dx or dy:
                keep |= thin & (support==1) & core[y+dy+1,x+dx+1] & (abs(at(dy,dx)-c)<68)
    return y[keep],x[keep]


def restore(piece, result, pal, project):
    if isinstance(pal, curve_ink.Binding):
        result = restore(piece, result, pal.palette, project)
        return pal.draw(result, project)
    y,x = strokes(piece,pal)
    if not len(x):
        return result
    sy,sx = project(y,x)
    h,w = piece.shape
    lum = np.asarray(pal,float) @ [.299,.587,.114]
    def lay(v,u,colors):
        i,j = np.rint(v).astype(int),np.rint(u).astype(int)
        valid = (i>=0)&(i<h)&(j>=0)&(j<w)
        i,j,colors = i[valid],j[valid],colors[valid]
        old = result[i,j]
        use = (old>=0)&(lum[old]-lum[colors]>36)
        result[i[use],j[use]] = colors[use]
    colors = piece[y,x]
    lay(sy,sx,colors)
    ids = np.full_like(piece,-1)
    ids[y,x]=np.arange(len(x))
    ids = np.pad(ids,1,constant_values=-1)
    for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
        k = ids[y+1+dy,x+1+dx]
        length = np.maximum(abs(np.rint(sy)-np.rint(sy[k])),abs(np.rint(sx)-np.rint(sx[k])))
        ok = (k>=0)&(length==2)&(abs(lum[colors]-lum[colors[k]])<68)
        lay((sy[ok]+sy[k[ok]])*.5,(sx[ok]+sx[k[ok]])*.5,colors[ok])
    return result


def field(projected, original, pal, dx, dy, x0=0, y0=0):
    def project(y,x):
        i,j = y,x
        for _ in range(4):
            u = np.clip(np.rint(j-x0).astype(int),0,dx.shape[1]-1)
            v = np.clip(np.rint(i-y0).astype(int),0,dx.shape[0]-1)
            i = y+np.rint(dy[v,u]).astype(int)
            j = x+np.rint(dx[v,u]).astype(int)
        return i,j
    return restore(original,projected,pal,project)


def fabric(piece, guard):
    return guard.fabric if isinstance(guard, curve_ink.Binding) else piece


def resting(piece, guard):
    if isinstance(guard, curve_ink.Binding):
        return guard.draw(guard.fabric, lambda y, x: (y, x))
    return piece


def rotation(piece, ops, guard, transform):
    """Apply the raster transform and project strokes through the same pivots."""
    if not any(a for _, a in ops):
        return resting(piece, guard)
    src = fabric(piece, guard)
    out = transform(src, ops)
    if guard is None:
        return out

    def project(y, x):
        for (px, py), angle in ops:
            a = np.deg2rad(angle)
            c, s = np.cos(a), np.sin(a)
            u, v = x-px, y-py
            x, y = px+c*u-s*v, py+s*u+c*v
        return y, x
    return restore(src, out, guard, project)
