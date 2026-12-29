"""Optional cell-reflection stress test. Only this diagnostic needs SciPy."""
import numpy as np


def mirror(tile, support):
    from scipy.ndimage import distance_transform_edt
    if not support.any() or support.dtype != np.bool_ or tile.ndim != 3:
        raise ValueError("a tile with a nonempty Boolean support is required")
    h, w = support.shape
    if tile.shape[1:] != (h*8, w*8):
        raise ValueError("shape mismatch")
    p, q = np.nonzero(~support)
    nearest = distance_transform_edt(~support, return_distances=False, return_indices=True)
    r, c = nearest[:, p, q]
    a, b = 2*r-p, 2*c-q
    ok = (a >= 0) & (b >= 0) & (a < h) & (b < w)
    ok[ok] &= support[a[ok], b[ok]]
    a[~ok], b[~ok] = r[~ok], c[~ok]
    result = np.ascontiguousarray(tile).copy()
    z = result.reshape(len(tile), h, 8, w, 8)
    z[:, p, :, q, :] = z[:, a, :, b, :]
    return result
