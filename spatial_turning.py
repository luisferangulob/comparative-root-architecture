"""Unsigned turning location and mass on oriented axis centerlines."""
import numpy as np
from scipy.stats import wasserstein_distance

EPS = 1e-9
FLOOR = float(np.deg2rad(5))


def turn_events(points):
    """Arc locations and unsigned tangent turns; omit consecutive zero edges."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("expected finite ordered 3D points")
    ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
    p = p[np.r_[True, ds > 0]]
    if len(p) < 2:
        raise ValueError("zero-length axis")
    delta = np.diff(p, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    u = delta / lengths[:, None]
    a, b = u[:-1], u[1:]
    theta = np.arctan2(np.linalg.norm(np.cross(a,b), axis=1), np.sum(a*b, axis=1))
    s = np.cumsum(lengths)
    return p, s[-1], s[:-1] / s[-1], theta


def turn_profile(points, bins=8):
    """Deposit unsigned angular mass linearly onto adjacent bin centers."""
    _, length, t, theta = turn_events(points)
    f = np.clip(t*bins - 0.5, 0, bins-1)
    j = np.floor(f).astype(int)
    h = np.zeros(bins)
    np.add.at(h, j, theta*(1-(f-j)))
    np.add.at(h, np.minimum(j+1,bins-1), theta*(f-j))
    return length, h


def uniform_polyline(points, intervals):
    """Linearly interpolate along the input polyline; do not scale coordinates."""
    p, length, _, _ = turn_events(points)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    grid = np.linspace(0,length,intervals+1)
    return np.column_stack([np.interp(grid,s,dim) for dim in p.T])


def interpolate(p,u,v):
    return np.column_stack([np.interp(v,u,coord) for coord in p.T])


def rep(t,a):
    T=float(sum(a))
    if T<=EPS:
        return None
    t=np.asarray(t); w=np.asarray(a)/T
    r={"exact":(t,w)}
    r["hard4"]=np.bincount(np.minimum((4*t).astype(int),3),weights=w,minlength=4)
    for b in (4,8,16):
        f=np.clip(b*t-.5,0,b-1); i=f.astype(int)
        r[f"soft{b}"]=np.bincount(i,weights=w*(1-f+i),minlength=b)+np.bincount(
            np.minimum(i+1,b-1),weights=w*(f-i),minlength=b)
    r["cdf4"]=np.array([sum(w[t<=u+1e-12]) for u in (.2,.4,.6,.8)])
    # Exact mean of F over each interval [a,b]. Each atom contributes
    # clamp((b-t)/(b-a),0,1), not a step at a single query point.
    r["integrated4"]=np.clip((np.arange(1,5)[:,None]/4-t[None,:])*4,0,1)@w
    mu=float(w@t)
    r["moments2"]=np.array([mu,np.sqrt(w@((t-mu)**2))])
    return r


def dist(k,a,b):
    if k=="exact":
        return float(wasserstein_distance(a[0],b[0],a[1],b[1]))
    if k.startswith(("hard","soft")):
        return float(np.abs(np.cumsum(a-b)[:-1]).sum()/len(a))
    if k in ("cdf4","integrated4"):
        return float(np.abs(a-b).sum()*(.2 if k=="cdf4" else .25))
    return float(np.linalg.norm(a-b))


def events(p,mode):
    p,L,t,a=turn_events(p)
    if mode=="native":
        return t,a
    u=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()/L]
    x=np.linspace(0,1,129); d=.05 if mode=="window10" else .10
    q=interpolate(p,u,np.minimum(x+d,1))-interpolate(p,u,np.maximum(x-d,0))
    norm=np.linalg.norm(q,axis=1)
    if min(norm)<1e-12*L:
        return np.array([]),np.array([])
    q=q/norm[:,None]
    a=np.arctan2(np.linalg.norm(np.cross(q[:-1],q[1:]),axis=1),np.sum(q[:-1]*q[1:],axis=1))
    return (x[:-1]+x[1:])/2,a


def measurement(p,mode="native"):
    """Return location profiles and total unsigned turn in radians.

    A below-threshold turn has no normalized profile, even if total turn is
    positive.
    """
    t,a=events(p,mode)
    T=float(a.sum())
    return (rep(t,a),T) if T>=FLOOR else (None,T)


def support(p):
    p,L,t,a=turn_events(p)
    T=float(a.sum())
    u=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()/L]
    mid=(u[:-1]+u[1:])/2
    bound=max(float(a@(t-mid[:-1])),float(a@(mid[1:]-t)))/T if T>=FLOOR else None
    dominant=float(a.max()/T) if T>=FLOOR else None
    gap=float(np.diff(u).max())
    return dict(vertices=len(p),turn_opportunities=len(t),relative_median_spacing=float(np.median(np.diff(u))),
        max_relative_gap=gap,angular_mass_bound=bound,dominant_turn_share=dominant,
        proposed=bound is not None and bound<=.10 and (gap<=.20 or dominant>=.65))
