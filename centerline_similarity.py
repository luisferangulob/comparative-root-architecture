"""Thickness-free spatial comparison; no inferred topology match."""
import math
import numpy as np
from scipy.spatial import cKDTree


def normalized(axes: list[np.ndarray], origin: np.ndarray, mode: str) -> tuple[list[np.ndarray], float]:
    """Translate from the supplied origin and divide by depth or box diagonal.

    Return dimensionless centerlines and the scale in source coordinate units.
    """
    shifted = [a - origin for a in axes]
    all_points = np.concatenate(shifted)
    depth = float(-all_points[:, 2].min())
    extent = float(np.linalg.norm(all_points.max(0) - all_points.min(0)))
    factor = depth if mode == "depth" else extent
    if factor <= 0:
        raise ValueError("Zero normalization scale")
    return [a / factor for a in shifted], factor


def segments(axes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    start = np.concatenate([a[:-1] for a in axes])
    end = np.concatenate([a[1:] for a in axes])
    length = np.linalg.norm(end - start, axis=1)
    valid = length > 0
    return start[valid], end[valid], length[valid]


def sample(axes: list[np.ndarray], n: int) -> np.ndarray:
    """Sample midpoints of equal cumulative-length intervals across valid edges."""
    start, end, length = segments(axes)
    cumulative = np.cumsum(length)
    targets = (np.arange(n) + 0.5) * (cumulative[-1] / n)
    idx = np.searchsorted(cumulative, targets)
    previous = np.r_[0, cumulative[:-1]][idx]
    fraction = ((targets - previous) / length[idx])[:, None]
    return start[idx] + fraction * (end[idx] - start[idx])


def rotate(points: np.ndarray, degrees: float) -> np.ndarray:
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    matrix = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return points @ matrix.T


def score(a: np.ndarray, b: np.ndarray, b_tree: cKDTree | None = None) -> tuple[float, float]:
    """Return symmetric mean distance and the larger directional p95."""
    if b_tree is None:
        b_tree = cKDTree(b)
    da = b_tree.query(a, workers=1)[0]
    db = cKDTree(a).query(b, workers=1)[0]
    return float((da.mean() + db.mean()) / 2), float(max(np.quantile(da, .95), np.quantile(db, .95)))


def compare(a: np.ndarray, b: np.ndarray, search_rotation: bool) -> dict:
    tree = cKDTree(b)
    if search_rotation:
        angles = list(np.arange(0, 360, 30, dtype=float))
        coarse = [(score(rotate(a, x), b, tree)[0], x) for x in angles]
        best = min(coarse)[1]
        angles = sorted(set(angles + [float((best + d) % 360) for d in (-15, -10, -5, 5, 10, 15)]))
    else:
        angles = [0.0]
    trials = [(score(rotate(a, x), b, tree), x) for x in angles]
    (chamfer, p95), angle = min(trials, key=lambda x: x[0][0])
    return {"chamfer": chamfer, "p95": p95, "rotation_deg": float(angle), "angles_tested": len(angles)}
