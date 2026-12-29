"""Geometry helpers. Points are (N, 3) arrays in metres, poses are 4x4 matrices."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def quaternion_to_matrix(q):
    """Rotation matrix from a quaternion (x, y, z, w)."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quaternion(R):
    """Unit quaternion (x, y, z, w) from a rotation matrix."""
    K = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    w, V = np.linalg.eigh(K)
    q = V[:, np.argmax(w)]
    return q if q[3] >= 0 else -q


def pose_matrix(translation, quaternion):
    T = np.eye(4)
    T[:3, :3] = quaternion_to_matrix(quaternion)
    T[:3, 3] = translation
    return T


def transform(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def rotation_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def backproject(depth, mask, K, zmin=0.3, zmax=5.0):
    """Points in the camera frame (x right, y down, z forward) for the masked pixels."""
    fx, fy, cx, cy = K
    ok = mask & np.isfinite(depth) & (depth > zmin) & (depth < zmax)
    v, u = np.nonzero(ok)
    z = depth[v, u].astype(np.float64)
    return np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1)


def voxel_downsample(points, size):
    """One averaged point per occupied voxel."""
    if len(points) == 0:
        return points
    keys = np.floor(points / size).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    out = np.zeros((len(counts), 3))
    for a in range(3):
        out[:, a] = np.bincount(inverse, weights=points[:, a], minlength=len(counts))
    return out / counts[:, None]


def largest_cluster(points, radius):
    """Boolean mask of the largest group of points linked by steps of at most `radius`."""
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
    _, labels = connected_components(graph, directed=False)
    return labels == np.bincount(labels).argmax()


def thin(points, limit):
    """At most `limit` points, evenly picked. Points of an object are in voxel order."""
    return points if len(points) <= limit else points[::int(np.ceil(len(points) / limit))]


def share_near(points, tree, radius, limit=500):
    """Share of `points` within `radius` of the points in a cKDTree, from an even sample."""
    if len(points) == 0 or tree.n == 0:
        return 0.0
    d, _ = tree.query(thin(points, limit), distance_upper_bound=radius)
    return float(np.isfinite(d).mean())


def boxes_apart(a, b, gap):
    """True if the bounding boxes (min, max) are more than `gap` apart on some axis."""
    return (a[0] > b[1] + gap).any() or (b[0] > a[1] + gap).any()


def overlap(a, b, radius):
    """Share of `a` lying within `radius` of `b`, and share of `b` near `a`."""
    if len(a) == 0 or len(b) == 0 or boxes_apart((a.min(0), a.max(0)), (b.min(0), b.max(0)), radius):
        return 0.0, 0.0
    return share_near(a, cKDTree(b), radius), share_near(b, cKDTree(a), radius)


# Result of looking at an old place again. OUTSIDE includes missing depth.
OUTSIDE, OCCLUDED, SURFACE, EMPTY = 0, 1, 2, 3


def look_at(points, depth, K, T_world_camera, margin=0.10, zmin=0.3, zmax=6.0):
    """Classify each world point against one depth image.

    EMPTY    the camera measured clearly beyond the point: nothing is there
    SURFACE  a surface was measured at the point
    OCCLUDED something nearer blocks the view, which says nothing about the point
    OUTSIDE  out of view, out of range, or no depth
    """
    fx, fy, cx, cy = K
    p = transform(np.linalg.inv(T_world_camera), points)
    z = p[:, 2]
    out = np.full(len(points), OUTSIDE)
    front = np.nonzero((z > zmin) & (z < zmax))[0]
    u = np.round(p[front, 0] / z[front] * fx + cx).astype(int)
    v = np.round(p[front, 1] / z[front] * fy + cy).astype(int)
    inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    front, u, v = front[inside], u[inside], v[inside]
    d = depth[v, u]
    valid = np.isfinite(d) & (d > 0)
    front, d = front[valid], d[valid]
    # Depth noise grows with distance, so the margin does too.
    m = margin + 0.01 * z[front]
    out[front] = np.where(d > z[front] + m, EMPTY, np.where(d < z[front] - m, OCCLUDED, SURFACE))
    return out
