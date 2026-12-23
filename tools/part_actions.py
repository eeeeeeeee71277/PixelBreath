# Copyright 2026 PixelBreath contributors. Licensed under the Apache License, Version 2.0.
"""Local, stepped actions. Distances are sprite cells; turns are joint angles.
No reference to a character, pose, absolute canvas coordinates or part names.
"""
import numpy as np
import ink_lines

BONES = ('hinge', 'curl', 'flick')
MESH = ('fan', 'extend', 'inflate')


def beat(motion, i, n):
    """Sample-and-hold timing, including a rest on either side of the seam."""
    phase = round(float(motion.get('phase', 0)) * n)
    every = max(1, min(4, int(motion.get('every', 1))))
    every = min(every, max(1, n // 4))
    j = ((i + phase) % n) // every
    count = (n - 1) // every + 1
    return .5*j if count == 2 else j / max(1, count - 1)


def envelope(t, hold):
    # Compress the release interval as the hold grows. No idle oscillation.
    stop = .42 + np.clip(hold, 0, 45) / 100
    return float(np.interp(t, [0, .11, .23, .34, .42, stop, (stop+1)/2, 1],
                           [0, 0, .12, .76, 1, 1, .32, 0]))


def hinge(motion, segments):
    """Nearest handle and continuous arc-length pivot (including two-segment bones)."""
    f = float(np.clip(motion.get("joint", .5), .05, .95))
    return max(1, min(segments-1, int(f*segments+.5))), f


def bends(motion, i, n, segments):
    """Relative rotations for the inner joints. Root is pinned."""
    kind = motion['action']
    t = beat(motion, i, n)
    amount = float(np.clip(motion.get('turn', 24), -100, 100))
    count = segments - 1
    weight = np.zeros(count)
    hold = motion.get('pause', 20)
    if kind == 'hinge':
        joint = hinge(motion, segments)[0]-1
        weight[joint] = envelope(t, hold)
    else:
        for k in range(count):
            f = k / max(count-1, 1)
            if kind == 'curl':
                weight[k] = envelope((t-.22*f)/(1-.22*f), hold) * (.7+.6*f)
            elif kind == 'flick':
                # Anticipation, snap, overshoot and settle travel down the chain.
                weight[k] = np.interp(t-.26*f, [0,.08,.21,.34,.45,.58,.71],
                                      [0,0,-.42,1,.75,-.22,0])
        weight /= count
    return np.round(weight*amount, 1).tolist()


def section(angle, thickness):
    """Projected diameter of an ellipse, relative to its face-on width."""
    return np.hypot(np.cos(angle), thickness*np.sin(angle))


def transverse(stretch, response=1.):
    """Two equal transverse axes conserve volume at unit response."""
    return np.clip(np.maximum(.4, stretch)**(-.5*response), .64, 1.65)


def joint_width(angles, action):
    # Measure relative to the first segment so a rigid rotation never
    # changes thickness. Rigid hinges retain their circular cross-section.
    turn = np.deg2rad(np.cumsum(angles)-angles[0])
    if action == 'hinge':
        return np.ones_like(turn)
    roll = np.clip(turn, -np.pi/2, np.pi/2)
    return section(roll, .48 if action == 'curl' else .64)


def deform(piece, geometry, kind, amount, ink=None):
    """Couple axial and lateral strain. Use one transform for fill and ink."""
    ys, xs = np.nonzero(piece >= 0)
    if not len(xs) or not amount:
        return ink_lines.resting(piece, ink)
    p, axis, normal, length = geometry
    length = max(2., length)
    scale = float(np.clip(amount, -min(length*.35,24), min(length*.35,24)))
    lateral = (xs-p[0])*normal[0]+(ys-p[1])*normal[1]
    radius = max(2., float(np.percentile(np.abs(lateral),95)))
    gain = np.clip(scale/radius, -.45, .65)
    if kind == 'extend':
        gain = transverse(1+scale/length)-1
        if np.ptp(lateral)<3:
            gain = 0.
    # Re-space material along a fan or bulge. Integrating the local
    # transverse response then normalising keeps both endpoints fixed.
    u = np.linspace(0,1,129)
    shape = u*u if kind == 'fan' else 4*u*(1-u)
    stretch = transverse(1+gain*shape)
    arc = np.r_[0.,np.cumsum(stretch[1:]+stretch[:-1])]
    arc = length*arc/arc[-1]
    rest = length*u
    if kind == 'extend':
        arc = u*(length+scale)
        shape = u*(2-u)
    pad = int(np.ceil(np.max(abs(arc-rest))+abs(gain)*radius))+2
    y0, x0 = max(0, ys.min()-pad), max(0, xs.min()-pad)
    y1, x1 = min(len(piece), ys.max()+pad+1), min(piece.shape[1], xs.max()+pad+1)

    def transform(y, x, inverse=False):
        a = (x-p[0])*axis[0]+(y-p[1])*axis[1]
        b = (x-p[0])*normal[0]+(y-p[1])*normal[1]
        domain = arc if inverse else rest
        da = np.interp(a,domain,arc-rest)
        dw = radius*gain*np.interp(a,domain,shape)
        db = dw*np.clip(b/(radius+dw if inverse else radius),-1,1)
        dx, dy = axis[0]*da+normal[0]*db, axis[1]*da+normal[1]*db
        return (y-dy,x-dx) if inverse else (y+dy,x+dx)

    y,x = np.mgrid[y0:y1,x0:x1]
    sy,sx = (np.rint(v).astype(int) for v in transform(y,x,True))
    valid = (sx >= 0) & (sx < piece.shape[1]) & (sy >= 0) & (sy < len(piece))
    piece = ink_lines.fabric(piece, ink)
    out = np.full_like(piece, -1)
    out[y0:y1,x0:x1][valid] = piece[sy[valid], sx[valid]]
    return ink_lines.restore(piece,out,ink,transform) if ink is not None else out


def sweep_lut(piece, palette, lut):
    """Sparse palettes may have no nearby highlight. In that case use
    a brighter existing material colour from the part itself."""
    used = np.unique(piece[piece >= 0])
    if len(used) < 2 or (lut[used] != used).any():
        return lut
    result = lut.copy()
    rgb = np.asarray(palette, float)
    lum = rgb @ [0.299, 0.587, 0.114]
    for k in used:
        if lum[k] < 55:
            continue
        choices = used[lum[used] > lum[k]+14]
        if len(choices):
            result[k] = choices[np.linalg.norm(rgb[choices]-rgb[k],axis=1).argmin()]
    return result


def sweep(piece, geometry, t, width, lut):
    """A stepped highlight along the arrow, with unchanged alpha."""
    p, axis, _, length = geometry
    y,x = np.nonzero(piece >= 0)
    if not len(x) or not 0 < t < 1:
        return piece
    u = (x-p[0])*axis[0] + (y-p[1])*axis[1]
    width = max(1., width)
    d = abs(u - (t*(length+2*width)-width))
    out = piece.copy()
    for r in (width, width*.45):
        sel = d <= r
        out[y[sel],x[sel]] = lut[out[y[sel],x[sel]]]
    return out


def impact_step(motion, i, n):
    """One abrupt contact, a short dwell and alternating, decaying peaks.
    The loop seam is at rest. Short clips drop echoes rather than aliasing them.
    """
    n = max(1, n)
    f = (i + round(motion.get('phase', 0)*n)) % n
    hit = max(1, round(n*.14))
    power = max(0, min(48, motion.get('force', 9)))
    if f < hit or f == n-1:
        return 0
    dwell = min(max(0, int(motion.get('dwell', 1))), max(0, n-hit-4))
    start = hit+dwell
    if f <= start:
        return round(power)
    gap = max(1, min(8, int(motion.get('gap', 3)), max(1,(n-start-2)//3)))
    echoes = min(6, max(1, int(motion.get('echoes', 4))), (n-start-2)//gap)
    falloff = np.clip(motion.get('retention', 60), 10, 85)/100
    peak, offset = divmod(f-start, gap)
    if peak > echoes:
        return 0
    first = (-falloff)**peak
    last = -first*falloff if peak < echoes else 0.
    # Fast release off contact, decelerate into each subsequent peak.
    k = offset/gap
    weight = 1-(1-k)**2 if peak == 0 else k*k*(3-2*k)
    return round(power*(first+(last-first)*weight))


def impact(piece, geometry, step, bulge, ink=None):
    """Axis compression with a transverse bulge. Analytic inverse in the
    rest frame keeps the attachment fixed and prevents iterative drift."""
    if not step:
        return ink_lines.resting(piece, ink)
    ys, xs = np.nonzero(piece >= 0)
    if not len(xs):
        return ink_lines.resting(piece, ink)
    root, axis, normal, length = geometry
    length = max(length, 2.)
    stroke = np.clip(step/length, -.38, .54)
    width = np.max(np.abs((xs-root[0])*normal[0]+(ys-root[1])*normal[1]))
    lateral = transverse(1-stroke, np.clip(bulge,0,150)/100)-1
    pad = int(np.ceil(abs(stroke)*length+abs(lateral)*width))+2
    h,w = piece.shape
    y0,y1 = max(0,ys.min()-pad),min(h,ys.max()+pad+1)
    x0,x1 = max(0,xs.min()-pad),min(w,xs.max()+pad+1)
    y,x = np.mgrid[y0:y1,x0:x1]
    rx,ry = x-root[0],y-root[1]
    u = rx*axis[0]+ry*axis[1]
    v = rx*normal[0]+ry*normal[1]
    # Beyond the arrowhead the end cap translates without stretching.
    s = u + stroke*np.clip(u/(1-stroke),0,length)
    f = np.clip(s/length,0,1)
    r = v / (1+lateral*f*(2-f)*(1-.28*f**4))
    ix = np.rint(root[0]+axis[0]*s+normal[0]*r).astype(int)
    iy = np.rint(root[1]+axis[1]*s+normal[1]*r).astype(int)
    valid = (ix>=0)&(ix<w)&(iy>=0)&(iy<h)
    piece = ink_lines.fabric(piece, ink)
    out = np.full_like(piece,-1)
    out[y0:y1,x0:x1][valid] = piece[iy[valid],ix[valid]]
    if ink is not None:
        def project(y,x):
            a = (x-root[0])*axis[0]+(y-root[1])*axis[1]
            b = (x-root[0])*normal[0]+(y-root[1])*normal[1]
            f = np.clip(a/length,0,1)
            da,db = -stroke*length*f, b*lateral*f*(2-f)*(1-.28*f**4)
            return y+axis[1]*da+normal[1]*db, x+axis[0]*da+normal[0]*db
        return ink_lines.restore(piece,out,ink,project)
    return out


def ripple_beat(motion, i, n):
    """Contact and hit-stop share one pose. Leave room for the rest pose."""
    frame = (i+round(float(motion.get('phase',0))*n)) % n
    hit = max(1,round(.12*n))
    if frame < hit or frame == n-1:
        return -1
    stop = min(max(1,int(motion.get('stop',2))),max(1,n-hit-2))
    stride = min(max(1,int(motion.get('every',2))), max(1,(n-hit-stop-1)//5))
    return 0 if frame-hit < stop else 1+(frame-hit-stop)//stride


def ripple_profile(motion, beat, n):
    """Discrete impulse sampled at concentric control rings, inside out."""
    rings = max(3,min(10,int(motion.get('rings',5))))
    radius = max(4,min(160,int(motion.get('radius',32))))
    # Sub-cell rings collapse to zero after rounding. Keep two cells per band.
    rings = min(rings, radius//2)
    spacing = radius/rings
    power = min(float(motion.get('force',6)),spacing*.82)
    retention = np.clip(motion.get('retention',60),10,85)/100
    peaks = np.array([1., -retention, -retention*.56, retention**2, 0., -retention**3, 0.])
    r = np.arange(rings+1)
    # For short loops, propagate over several control rings per beat.
    last = ripple_beat(motion,n-2-round(float(motion.get('phase',0))*n),n)
    delay = np.ceil(r*min(1.,max(1,last-3)/rings)).astype(int)
    age = beat-delay
    amp = np.where((age>=0)&(age<len(peaks)),peaks[age.clip(0,len(peaks)-1)],0.)
    decay = np.clip(1-(r/rings)**1.6,0,1)
    return np.rint(power*amp*decay)


def ripple(piece, geometry, motion, beat, n, ink=None):
    """An inward dent at the arrow tip followed by delayed outward waves.
    Interpolate displacements in space only. Sample integer source cells.
    """
    levels = ripple_profile(motion,beat,n)
    if not levels.any():
        return ink_lines.resting(piece, ink)
    root,axis,_,length = geometry
    cx,cy = root+axis*length
    radius = max(4,min(160,int(motion.get('radius',32))))
    h,w = piece.shape
    x0,x1 = max(0,int(cx)-radius-1),min(w,int(cx)+radius+2)
    y0,y1 = max(0,int(cy)-radius-1),min(h,int(cy)+radius+2)
    if x1<=x0 or y1<=y0:
        return ink_lines.resting(piece, ink)
    y,x = np.mgrid[y0:y1,x0:x1]
    # Bound strain between consecutive rings to avoid a fold-over when
    # an inner rebound and an outer compression have opposite signs.
    spacing = radius/(len(levels)-1)
    push = float(np.clip(motion.get('spreadHit',45),0,150))/300
    strain = max(np.abs(np.diff(levels)))/spacing
    levels = levels*min(1.,.86/((1+2.1*push)*max(.001,strain)))
    def displacement(y,x):
        rx,ry = x-cx,y-cy
        r = np.hypot(rx,ry)
        u = r/spacing
        amp = np.interp(u,np.arange(len(levels)),levels)
        amp *= np.clip(np.hypot(rx+cx-root[0],ry+cy-root[1])/max(2.,length*.35),0,1)
        # A compressed core displaces the surrounding ring, then
        # contracts on rebound. No radial displacement at the centre.
        radial = push/np.maximum(spacing,r)
        radial *= 1 + .65*np.clip(amp/spacing,-.8,.8)
        return amp*(-axis[1]+ry*radial), amp*(-axis[0]+rx*radial)

    dx,dy = np.zeros_like(x,float),np.zeros_like(y,float)
    for _ in range(10):
        vy,vx = displacement(y-dy,x-dx)
        dx,dy = .3*dx+.7*vx,.3*dy+.7*vy
    dx,dy = np.rint(dx).astype(int),np.rint(dy).astype(int)
    ix,iy = x-dx,y-dy
    ok = (ix>=0)&(iy>=0)&(ix<w)&(iy<h)
    piece = ink_lines.fabric(piece, ink)
    out=piece.copy()
    tile=out[y0:y1,x0:x1]
    tile[~ok]=-1
    tile[ok]=piece[iy[ok],ix[ok]]
    if ink is not None:
        def project(y,x):
            vy,vx = displacement(y,x)
            return y+vy,x+vx
        return ink_lines.restore(piece,out,ink,project)
    return out


def ribbon_pose(t, steps, crisp=False):
    """Exposure chart: rest, flick, hold the turn, return, settle.
    Keep short loops readable instead of dropping most of their poses."""
    if steps < 8:
        if not crisp or steps < 2:
            return t, 1.
        # Even short loops need a rest and a readable extreme.
        short = {2:(0,3), 3:(0,3,7), 4:(0,3,7,10), 5:(0,3,3,7,10),
                 6:(0,3,3,7,7,10), 7:(0,1,3,3,7,7,10)}
        key = short[steps][int((t % 1)*steps)]
        return key/11, {0:0., 1:.35, 10:.18}.get(key,1.)
    # Repeated keys are deliberate holds, including across the loop seam.
    exposures = (0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 7, 8, 9, 10, 10, 0)
    if crisp:
        # More time on silhouettes; cross intermediate shapes in one beat.
        # The shorter chart keeps both extremes even with only eight ticks.
        exposures = ((0, 0, 1, 3, 3, 3, 5, 7, 7, 7, 9, 10, 10, 0, 0, 0)
                     if steps >= 16 else (0, 1, 3, 3, 5, 7, 7, 10))
    key = exposures[int((t % 1)*len(exposures))]
    strength = (0., .35, .75, 1., 1., 1., 1., .95, .78, .46, .18)[key]
    return key/11, strength


def _join_wisps(out, clean, live, ids, center, scale, shift):
    """Reconnect a strand only along an existing source edge. A silhouette
    can grow here, before ink rendering, but never across an empty slice."""
    cells = np.pad(live[ids], ((0,0),(1,1)))
    thin = cells[:,1:-1] & ~cells[:,:-2] & ~cells[:,2:]
    if not thin.any():
        return
    offset = center*(1-scale)+shift
    for direction in (-1,1):
        i,x = np.nonzero(thin)
        j = i+direction
        valid = (j>=0)&(j<len(ids))
        i,x,j = i[valid],x[valid],j[valid]
        near = cells[j[:,None],x[:,None]+np.arange(3)]
        # Reject ambiguous branches, and visit thin-to-thin pairs once.
        b = x+near.argmax(1)-1
        good = (near.sum(1)==1)&(abs(ids[i]-ids[j])==1)
        if direction<0:
            good &= ~thin[j,b.clip(0,out.shape[1]-1)]
        start = np.rint(offset[i]+x*scale[i]).astype(int)
        end = np.rint(offset[j]+b*scale[j]).astype(int)
        distance = abs(end-start)
        for k in np.flatnonzero(good & (distance>1) & (distance<=5)):
            step = int(np.sign(end[k]-start[k]))
            for n in range(1,distance[k]):
                row = ids[i[k] if n*2<=distance[k] else j[k]]
                col = start[k]+n*step
                if 0<=col<out.shape[1] and out[row,col]<0:
                    out[row,col] = clean[ids[i[k]],x[k]]


def ribbon(piece, geometry, motion, t, pal, ink=None, ticks=16):
    """Integer slices along the dominant arrow axis. Project about each slice's
    own centre so a curved lock does not straighten as it turns."""
    root, axis, _, length = geometry
    vertical = abs(axis[1]) >= abs(axis[0])
    k = int(vertical)
    rows = piece if vertical else piece.T
    live = rows >= 0
    ids = np.flatnonzero(live.any(axis=1))
    if not ids.size:
        return piece.copy()
    u = np.clip((ids-root[k])/(axis[k]*max(length, 1)), 0, 1)
    t, strength = ribbon_pose(t, ticks, motion.get("crisp", False))
    if not strength or not (motion.get('travel', 5) or motion.get('twist', 42)):
        return ink_lines.resting(piece, ink)
    # Pinned first derivative at the root. A second harmonic sharpens the crest.
    phase = 2*np.pi*(np.clip(motion.get('waves', 1), .25, 3)*u-t)
    weight = strength*u*u*(3-2*u)
    wave = np.sin(phase)*(.9+.35*np.cos(phase))
    sign = np.sign(axis[k]) * (1 if vertical else -1)
    shift = sign*weight*np.clip(motion.get('travel', 5), -32, 32)*wave
    # Twist reaches the main body of a strip before lateral travel peaks.
    # A bend travels along the strip while its depth changes more coherently.
    tilt = np.deg2rad(np.clip(motion.get('twist', 42), 0, 85))
    ramp = np.minimum(1., u/.42)
    turn = strength*ramp*ramp*(3-2*ramp)
    angle = tilt*turn*np.cos(phase)
    depth = .24*turn*np.sin(tilt)*np.cos(2*np.pi*(t-.12)-.6*u)
    # Project a thin rounded section. A near-facing surface widens, a turned
    # surface narrows; zero twist or the pinned root is exactly unit scale.
    thickness = np.clip(motion.get("thickness", 38), 0, 100)/100
    scale = section(angle, thickness)/(1-depth)
    left = live[ids].argmax(1)
    right = rows.shape[1]-1-live[ids, ::-1].argmax(1)
    center = (left+right)/2
    width = live[ids].sum(1)
    split = width < right-left+1
    # Bound compression on divided locks without forcing every neighbouring
    # slice to match the width of a one-cell tip.
    scale = np.maximum(scale, np.where(split,.48,.23))
    scale = np.maximum(scale, np.minimum(1., 3/width))
    scale[(width<=2)|(u==0)] = 1.
    # Apply the thin-tip constraint before limiting strain. Otherwise a
    # split lock can jump from half width to full width in a single row.
    for j in range(1,len(ids)):
        if ids[j]==ids[j-1]+1:
            scale[j] = max(scale[j],scale[j-1]-.075)
    for j in range(len(ids)-2,-1,-1):
        if ids[j]+1==ids[j+1]:
            scale[j] = max(scale[j],scale[j+1]-.075)
    # A stray wisp entering a row must not jerk the entire strip sideways.
    # Smooth only the pivot's contribution to the affine offset.
    pivot = center.copy()
    for _ in range(2):
        inner = (ids[2:]-ids[:-2])==2
        pivot[1:-1] += .25*np.diff(pivot,n=2)*inner
    shift += (pivot-center)*(1-scale)
    shift[width<=2] = np.rint(shift[width<=2])
    dest = np.arange(rows.shape[1])
    source = np.rint(center[:,None]+(dest-center[:,None]-shift[:,None])/scale[:,None]).astype(int)
    fabric = ink_lines.fabric(piece, ink)
    out = np.full_like(rows, -1)
    valid = (source>=0)&(source<rows.shape[1])
    clean = fabric if vertical else fabric.T
    pixels = clean[ids[:,None],source.clip(0,rows.shape[1]-1)]
    out[ids] = np.where(valid, pixels, -1)
    # Rescue subpixel runs missed by inverse sampling, without overwriting ink.
    row, col = np.nonzero(live[ids])
    pos = np.rint(center[row]+shift[row]+(col-center[row])*scale[row]).astype(int)
    ok = (pos>=0)&(pos<rows.shape[1])
    row, col, pos = ids[row[ok]],col[ok],pos[ok]
    missed = out[row,pos]<0
    out[row[missed],pos[missed]] = clean[row[missed],col[missed]]
    if ink is not None:
        _join_wisps(out,clean,live,ids,center,scale,shift)
    out = out if vertical else out.T

    def finish():
        if ink is None:
            return out
        def project(y,x):
            a,b = (y,x) if vertical else (x,y)
            # A horizontal fold crosses several strips at fractional rows.
            # Carry the continuous affine field to the final rasterization.
            pos = b*np.interp(a,ids,scale)+np.interp(a,ids,center*(1-scale)+shift)
            return (a,pos) if vertical else (pos,a)
        return ink_lines.restore(fabric,out,ink,project)

    if motion.get('lighting','shade') == 'off':
        return finish()
    # Shade the bend interior only. Keep the silhouette and separated wisps
    # unchanged, and never introduce a new shade just to force a highlight.
    view = out if vertical else out.T
    occupied = view[ids] >= 0
    inside = occupied.copy()
    inside[:, 1:] &= occupied[:, :-1]
    inside[:, :-1] &= occupied[:, 1:]
    inside[:, [0,-1]] = False
    relative = (dest-center[:,None]-shift[:,None]) / (width*scale)[:,None]
    bend = weight*np.sin(phase)*.78 - .42*np.sin(angle)
    # Taper the patch across the strip instead of recolouring a whole row.
    light = bend[:,None] * np.maximum(0., 1.-2.5*relative**2)
    rgb = np.asarray(pal,float)
    lum = rgb @ [.299,.587,.114]
    hue = rgb-lum[:,None]
    for direction in (-1,1):
        y,x = np.nonzero(inside & (direction*light > (.40 if direction < 0 else .64)))
        if not len(y):
            continue
        y = ids[y]
        lut = np.arange(len(pal))
        for c in np.unique(view[y,x]):
            delta = direction*(lum-lum[c])
            chroma = np.linalg.norm(hue-hue[c],axis=1)
            valid = (delta>=4)&(delta<=20)&(chroma<8)
            if valid.any():
                lut[c] = np.argmin(np.where(valid,delta+2*chroma,np.inf))
        view[y,x] = lut[view[y,x]]
    return finish()
