import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree, ConvexHull


def retained(labels, scores):
    a = np.asarray(labels)
    conf = np.asarray(scores)
    if (
        a.shape != (512, 512)
        or a.dtype.kind not in "iu"
        or a.min() < 0
        or conf.ndim != 1
        or a.max() >= len(conf)
    ):
        raise ValueError(
            "Expected nonnegative 512-square instance IDs and ID-indexed confidence"
        )
    if not np.isfinite(conf).all() or (conf < 0).any() or (conf > 1).any():
        raise ValueError("Invalid instance confidence")
    ids, counts = np.unique(a, return_counts=True)
    ids = ids[(ids != 0) & (counts >= 16) & (conf[ids] > 0.80)]
    return np.where(np.isin(a, ids), np.searchsorted(ids, a) + 1, 0).astype(np.int32)


def cv(v):
    return float(np.std(v) / np.mean(v)) if len(v) > 1 and np.mean(v) > 0 else 0.0


def targets(a, grid):
    if grid < 1 or a.shape != (512, 512):
        raise ValueError("Expected positive occupancy grid and 512-square map")
    fg = (a > 0).reshape(128, 4, 128, 4).mean((1, 3))
    dist = np.zeros_like(a, dtype=float)
    den = np.zeros((128, 128))
    shapes = []
    coordinates = []
    for idx, sl in enumerate(ndimage.find_objects(a), 1):
        if sl is None:
            continue
        m = a[sl] == idx
        pts = np.argwhere(m)
        center = pts.mean(0) + np.array([sl[0].start, sl[1].start])
        coordinates.append(center)
        cov = (pts - pts.mean(0)).T @ (pts - pts.mean(0)) / len(pts)
        low, high = np.linalg.eigvalsh(cov)
        ecc = np.sqrt(np.clip(1 - low / high, 0, 1)) if high > 0 else 0.0
        pts_edges = np.argwhere(m & ~ndimage.binary_erosion(m))
        corners = np.concatenate(
            [pts_edges + [y, x] for y in (-0.5, 0.5) for x in (-0.5, 0.5)]
        )
        solidity = len(pts) / ConvexHull(corners).volume
        pad = np.pad(m, 1)
        per = sum(np.count_nonzero(np.diff(pad.astype(int), axis=k)) for k in (0, 1))
        shapes.append((len(pts), ecc, solidity, per))
        dt = ndimage.distance_transform_edt(pad)[1:-1, 1:-1]
        dist[sl][m] = dt[m] / dt.max()
        cy, cx = (center + 0.5) / 4 - 0.5
        ys = np.arange(max(0, int(np.floor(cy)) - 8), min(128, int(np.ceil(cy)) + 9))
        xs = np.arange(max(0, int(np.floor(cx)) - 8), min(128, int(np.ceil(cx)) + 9))
        kernel = np.exp(-((ys[:, None] - cy) ** 2 + (xs - cx) ** 2) / 8.0)
        den[np.ix_(ys, xs)] += kernel / kernel.sum()
    n = len(shapes)
    desc = np.zeros((2, 8))
    if n:
        ar, ec, so, pe = np.array(shapes).T
        desc[0] = [
            ar.mean(),
            cv(ar),
            ec.mean(),
            ec.std(),
            so.mean(),
            so.std(),
            pe.mean(),
            cv(pe),
        ]
    if n >= 9:
        xy = np.array(coordinates) / 512
        nn = cKDTree(xy).query(xy, k=9)[0][:, [1, 3, 8]]
        cells = np.floor(xy * grid).astype(int)
        desc[1] = [
            n / 512**2,
            *[v for col in nn.T for v in (col.mean(), cv(col))],
            len(np.unique(cells, axis=0)) / grid**2,
        ]
    # An explicit implementation choice: unambiguous pure cells only.
    return dict(
        fg=fg.astype("f"),
        valid=(fg == 0) | (fg == 1),
        density=den.astype("f"),
        dist=dist.reshape(128, 4, 128, 4).max((1, 3)).astype("f"),
        desc=desc.astype("f"),
        n=n,
    )


def read_ids(path):
    with np.load(path, allow_pickle=False) as data:
        return retained(data["ids"], data["scores"])
