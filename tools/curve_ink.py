"""Fit palette strokes in the resting layer. All coordinates are in sprite cells."""
import numpy as np


def detect(piece, palette, contrast=38, minimum=6):
    """Track narrow luminance valleys along both raster axes. Keep silhouettes separate."""
    luma=np.asarray(palette,float) @ [.299,.587,.114]
    if not np.any(piece >= 0):
        return []
    light=np.where(piece>=0,luma[piece],-1000)
    found=[]
    for transpose in (False,True):
        a=light.T if transpose else light
        left,mid,right=a[:,:-2],a[:,1:-1],a[:,2:]
        inner=(mid>=0)&(left>mid+contrast)&(right>mid+contrast)
        edge=(mid>=0)&(((left<0)&(right>mid+contrast))|((right<0)&(left>mid+contrast)))
        for border,candidates in enumerate((inner,edge)):
            tracks=[]
            active=[]
            for y,row in enumerate(candidates):
                active=[t for t in active if y-t[-1][1]<=2]
                taken=set()
                for x in (np.flatnonzero(row)+1).tolist():
                    choices=[]
                    for t in active:
                        if id(t) in taken:
                            continue
                        u,v=t[-1]
                        if abs(x-u)>y-v:
                            continue
                        if y-v==2 and a[y-1,round((x+u)/2)]<0:
                            continue
                        choices.append((abs(u-x)+y-v,t))
                    if choices:
                        t=min(choices,key=lambda q:q[0])[1]
                    else:
                        t=[]
                        active.append(t)
                        tracks.append(t)
                    t.append([x,y])
                    taken.add(id(t))
            for t in tracks:
                if len(t)<minimum or len(t)<.68*(t[-1][1]-t[0][1]+1):
                    continue
                pts=[p[::-1] for p in t] if transpose else t
                if any(len(set(map(tuple,pts)) & set(map(tuple,q['points'])))>len(pts)*.6 for q in found):
                    continue
                found.append(dict(points=pts,axis=int(not transpose),edge=bool(border)))
    return found


def link(tracks, piece, palette, gap=3):
    """Join only mutually aligned endpoints with intact fabric in between."""
    runs=[dict(t,points=list(t['points'])) for t in tracks if not t['edge']]
    for t in runs:
        axis=t['axis']
        while True:
            a=np.array(t['points'])
            choices=[]
            for other in runs:
                if other is t or other['axis']!=axis:
                    continue
                b=np.array(other['points'])
                d=b[0]-a[-1]
                if not 1<d[axis]<=gap+1 or abs(d[1-axis])>max(1,d[axis]*.42):
                    continue
                slopes=[(z[-1,1-axis]-z[0,1-axis])/(z[-1,axis]-z[0,axis]) for z in (a[-5:],b[:5])]
                if max(abs(s-d[1-axis]/d[axis]) for s in slopes)>.5:
                    continue
                if np.linalg.norm(np.median(palette[piece[tuple(a[-5:].T[::-1])]],0)-
                                  np.median(palette[piece[tuple(b[:5].T[::-1])]],0))>115:
                    continue
                between=np.rint(np.linspace(a[-1],b[0],d[axis]+1)).astype(int)
                if np.any(piece[between[:,1],between[:,0]]<0):
                    continue
                choices.append((sum(abs(d)),other))
            if len(choices)!=1:
                break
            other=choices[0][1]
            t['points'].extend(other['points'])
            runs.remove(other)
    return runs


def fit(run, smooth=.8):
    """Approximate a monotone stroke by regularised, editable Hermite knots."""
    a=run['axis']
    pts=np.array(run['points'],float)
    x,y=pts[:,a],pts[:,1-a]
    knots=np.linspace(x[0],x[-1],max(3,int(np.ceil((x[-1]-x[0])/10))+1))
    basis=np.eye(len(knots))
    design=np.stack([np.interp(x,knots,row) for row in basis],axis=1)
    diff=np.diff(basis,n=2,axis=0)
    coeff=np.linalg.lstsq(np.vstack((design,4*smooth*diff)),np.r_[y,np.zeros(len(diff))],rcond=None)[0]
    coeff[0],coeff[-1]=y[0],y[-1]
    xy=np.column_stack((knots,coeff))
    return (xy[:,::-1] if a else xy).round(3).tolist()


def raster(knots,axis,continuous=False):
    """One sample per major-axis cell. Fill steeper steps with an 8-connected path."""
    xy=np.asarray(knots,float)
    x,y=xy[:,axis],xy[:,1-axis]
    if len(x)<2 or not np.all(np.diff(x)>0):
        raise ValueError('Keep controls ordered along the stroke')
    slopes=np.gradient(y,x)
    result=[]
    for u in range(round(x[0]),round(x[-1])+1):
        j=int(np.clip(np.searchsorted(x,u)-1,0,len(x)-2))
        h=x[j+1]-x[j]
        t=np.clip((u-x[j])/h,0,1)
        v=((1+2*t)*(1-t)**2*y[j]+t*(1-t)**2*h*slopes[j]+
           (3-2*t)*t*t*y[j+1]+(t-1)*t*t*h*slopes[j+1])
        if continuous:
            result.append((v, u) if axis else (u, v))
            continue
        end=(int(round(v)),u) if axis else (u,int(round(v)))
        if result:
            start=result[-1]
            size=max(abs(end[0]-start[0]),abs(end[1]-start[1]))
            for k in range(1,size):
                result.append(tuple(round(a+(b-a)*k/size) for a,b in zip(start,end)))
        result.append(end)
    return result


def plan(piece,pal,gap=3,minimum=10,contrast=38,smooth=.8):
    tracks=detect(piece,pal,contrast)
    runs=link(tracks,piece,pal,gap)
    result=[]
    for t in runs:
        pts=t['points']
        if len(pts)<minimum:
            continue
        knots=fit(t,smooth)
        a=t['axis']
        error=max(abs(p[1-a]-np.interp(p[a],[k[a] for k in knots],[k[1-a] for k in knots])) for p in pts)
        if error>1.6:
            continue
        result.append(dict(t,knots=knots,enabled=True))
    return result


def _tones(piece, lum, curve, path, preserve):
    """Interpolate brightness only in gaps, quantized to the original stroke."""
    points = np.asarray(curve['points'])
    axis = curve['axis']
    idx = piece[points[:, 1], points[:, 0]]
    if not curve.get('preserve_tone', preserve):
        return np.full(len(path), idx[np.argsort(lum[idx])[len(idx)//2]])
    source = points[:, axis]
    positions = path[:, axis]
    values = np.interp(positions, source, lum[idx])
    lookup = dict(zip(source, idx))
    colors = np.unique(idx)
    return [lookup[pos] if pos in lookup else colors[np.argmin(abs(lum[colors]-value))]
            for pos, value in zip(positions, values)]


def rebuild(piece,pal,curves, preserve_tone=True):
    """Locally remove the old ridge, then draw exact palette indices.
    Reject paths crossing alpha. Restore only displaced ink using transverse neighbours.
    """
    out=piece.copy()
    height,width=piece.shape
    lum=np.asarray(pal,float) @ [.299,.587,.114]
    strokes=[]
    for q in curves:
        if not q.get('enabled',True):
            continue
        a=q['axis']
        path=raster(q['knots'],a)
        valid=lambda x,y: 0<=x<width and 0<=y<height and piece[y,x]>=0
        if not all(valid(*p) for p in path+q['points']):
            continue
        keep=set(path)
        for x,y in q['points']:
            if (x,y) in keep:
                continue
            pair=[(x-a,y-(1-a)),(x+a,y+1-a)]
            samples=[piece[j,i] for i,j in pair if valid(i,j)]
            if len(samples)==2 and min(lum[samples])>lum[piece[y,x]]+25:
                out[y,x]=max(samples,key=lambda c:lum[c])
        tones = _tones(piece, lum, q, np.asarray(path), preserve_tone)
        strokes.append((path,tones))
    for path,tones in strokes:
        for (x,y),tone in zip(path,tones):
            out[y,x]=tone
    return out


class Binding:
    """One rest-space fit shared by every frame of this layer."""

    def __init__(self, piece, palette, settings):
        self.palette = palette
        self.fabric = piece.copy()
        self.paths = []
        gap = int(np.clip(settings.get('gap', 3), 1, 8))
        smooth = float(np.clip(settings.get('smooth', .8), 0, 2))
        light = np.asarray(palette, float) @ [.299, .587, .114]
        # Measure the selected part, not the whole sprite. A black lock
        # may have less total contrast than a white sleeve's ink threshold.
        used = light[piece[piece >= 0]]
        if not used.size:
            return
        span = np.ptp(np.percentile(used, [2,98]))
        contrast = float(np.clip(.45*span, 12, 38))
        curves = plan(piece, np.asarray(palette,float), gap=gap, smooth=smooth,
                      contrast=contrast, minimum=6 if span < 85 else 10)
        for curve in curves:
            axis = curve['axis']
            samples = np.asarray(raster(curve['knots'], axis, continuous=True))
            path = np.rint(samples).astype(int)
            if np.any(path < 0) or np.any(path >= piece.shape[::-1]):
                continue
            if np.any(piece[path[:, 1], path[:, 0]] < 0):
                continue
            # Remove the original ink once, before resampling the fabric.
            x, y = np.array(curve['points']).T
            left = piece[y-(1-axis), x-axis]
            right = piece[y+(1-axis), x+axis]
            self.fabric[y, x] = np.where(light[left] >= light[right], left, right)
            tones = _tones(piece, light, curve, path, settings.get("tone", True))
            self.paths.append((samples, tones))

    def draw(self, result, project):
        """Map a fitted path through the same pose as the fabric. Never paint alpha."""
        if not self.paths:
            return result
        result = result.copy()
        h, w = result.shape
        for points, colors in self.paths:
            y, x = project(points[:, 1], points[:, 0])
            mapped = np.column_stack((x,y))
            # Filter spatial displacement only, never the pose timing or the
            # original curve. Lock endpoints and skip abrupt joint boundaries.
            delta = mapped-points
            close = np.max(abs(np.diff(delta,axis=0)), axis=1) <= 2
            adjust = np.diff(delta,n=2,axis=0)*.25
            mapped[1:-1] += adjust*(close[1:] & close[:-1])[:,None]
            xy = np.rint(mapped).astype(int)
            for k, (u, v) in enumerate(xy):
                if k:
                    start = xy[k-1]
                    length = int(max(abs(xy[k]-start)))
                    # A discontinuous field must not draw a slash across the layer.
                    if 1 < length <= 5:
                        for j in range(1, length):
                            a, b = np.rint(start+(xy[k]-start)*j/length).astype(int)
                            if 0 <= a < w and 0 <= b < h and result[b, a] >= 0:
                                result[b, a] = colors[k-1 if 2*j < length else k]
                if 0 <= u < w and 0 <= v < h and result[v, u] >= 0:
                    result[v, u] = colors[k]
        return result
