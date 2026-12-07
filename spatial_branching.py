"""Attachment measures on the declared immediate parent axis."""
import numpy as np
from scipy.stats import wasserstein_distance

BINS = (4, 8, 16)


def prepare(p):
    v=np.diff(p,axis=0)
    length=np.linalg.norm(v,axis=1)
    s=np.r_[0,length.cumsum()]
    good=length>0
    return dict(s=s,L=float(s[-1]),start=p[:-1][good],v=v[good],length=length[good],base=s[:-1][good])


def projection(x,g,epsilon,residual_limit,arc_width=.05):
    """Closest arc plus continuous near-optimal arc envelope on the declared parent."""
    L=g["L"]; l=g["length"]
    if L<=0:
        return dict(status="unavailable",reason="zero_parent_length")
    delta=x-g["start"]
    v=g["v"]; unit=v/l[:,None]
    along=np.sum(delta*unit,axis=1)
    foot=np.clip(along,0,l)
    residual=np.linalg.norm(delta-foot[:,None]*unit,axis=1)
    i=int(np.argmin(residual))
    best=float(residual[i])
    radius=best+epsilon
    perp=np.linalg.norm(delta-along[:,None]*unit,axis=1)
    half=np.sqrt(np.maximum(0,radius**2-perp**2))
    lo=np.maximum(0,along-half)
    hi=np.minimum(l,along+half)
    ok=(perp<=radius+1e-14)&(lo<=hi+1e-14)
    assert ok.any()
    span=[float(np.min(g["base"][ok]+lo[ok])),float(np.max(g["base"][ok]+hi[ok]))]
    arc=float(g["base"][i]+foot[i])
    ambiguous=(span[1]-span[0])/L>arc_width
    status="unsupported" if best>residual_limit else ("ambiguous" if ambiguous else "inferred")
    return dict(status=status,residual=best,diagnostic_best_arc=arc,diagnostic_best_relative=arc/L,
        near_optimal_arc_range=span,range_fraction=(span[1]-span[0])/L,ambiguous=bool(ambiguous),
        inferred_arc=arc if status=="inferred" else None,inferred_relative=arc/L if status=="inferred" else None)


def branching(positions,b):
    """One count per child, including multiple children at one position."""
    r=np.asarray(positions,dtype=float)
    if np.any(~np.isfinite(r)) or np.any((r<0)|(r>1)):
        raise ValueError("attachment positions must be in [0,1]")
    f=np.clip(b*r-.5,0,b-1); i=f.astype(int)
    h=np.bincount(i,weights=1-f+i,minlength=b)+np.bincount(np.minimum(i+1,b-1),weights=f-i,minlength=b)
    assert np.isclose(h.sum(),len(r))
    return dict(raw=h.tolist(),normalized=(h/len(r)).tolist() if len(r) else None)


def distances(a,b):
    """Compare normalized parent-arc positions; empty samples have no distance."""
    if not len(a) or not len(b): return None
    d={"exact":float(wasserstein_distance(a,b))}
    for n in BINS:
        x=np.asarray(branching(a,n)["normalized"])
        y=np.asarray(branching(b,n)["normalized"])
        d[f"soft{n}"]=float(np.abs(np.cumsum(x-y)[:-1]).sum()/n)
    return d
