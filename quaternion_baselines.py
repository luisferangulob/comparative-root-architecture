"""Local formula reproduction; not the upstream graph/PLY implementation."""
import numpy as np
from scipy.spatial.transform import Rotation


def axis_turn_quaternions(points: np.ndarray) -> np.ndarray:
    """Lab-style adjacent-direction turns in explicit scalar-first order.

    This is one preliminary within-axis building block, not a whole-tree
    descriptor or a similarity score. It depends on centerline sampling.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("expected finite ordered 3D centerline points")
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths == 0):
        raise ValueError("zero-length centerline segment cannot define a turn")
    if len(vectors) < 2:
        return np.empty((0, 4), dtype=np.float64)
    directions = vectors / lengths[:, None]
    turns = []
    for before, after in zip(directions, directions[1:]):
        if np.dot(before, after) < -1 + 1e-12:
            raise ValueError("antiparallel turn has undetermined rotation axis")
        rotation, _ = Rotation.align_vectors(after[None, :], before[None, :])
        x, y, z, w = rotation.as_quat()
        quaternion = np.array([w, x, y, z], dtype=np.float64)
        if quaternion[0] < 0:
            quaternion = -quaternion
        turns.append(quaternion)
    return np.vstack(turns)


def baseline(points):
    """Reproduce path summaries; input must have nonzero edges and a defined turn."""
    vectors = np.diff(points, axis=0)
    mats = [Rotation.align_vectors(b[None], a[None])[0].as_matrix()
            for a,b in zip(vectors[:-1], vectors[1:])]
    q = Rotation.from_matrix(mats).as_quat()[:, [3,0,1,2]]
    values, basis = np.linalg.eig(q.T @ q / len(q))
    average = basis[:, np.argmax(values)].real
    comp = np.zeros(4)
    if len(q) > 1:
        comp = q[0]
        for nxt in q[1:]:
            w,x = comp[0],comp[1:]
            v,y = nxt[0],nxt[1:]
            comp = np.r_[w*v-x@y, w*y+v*x+np.cross(x,y)]
    dot = np.clip(np.sum(q[:-1]*q[1:],axis=1), -1, 1)
    chord = np.minimum(np.linalg.norm(q[:-1]-q[1:],axis=1),
                       np.linalg.norm(q[:-1]+q[1:],axis=1))
    # For unit lifts away from the exact antipode singularity, both
    # logarithm distances have the same norm. Use atan2 for roundoff.
    tangent = np.linalg.norm(q[1:]-dot[:,None]*q[:-1],axis=1)
    intrinsic = np.arctan2(tangent,dot).sum()
    return dict(avg=average, composition=comp, differential=q[0]-q[-1],
                distance=np.array([chord.sum(), intrinsic, intrinsic]))


def changes(a,b):
    return {k: float(min(np.linalg.norm(a[k]-b[k]), np.linalg.norm(a[k]+b[k]))
                     if k in ("avg","composition") else np.linalg.norm(a[k]-b[k]))
            for k in a}
