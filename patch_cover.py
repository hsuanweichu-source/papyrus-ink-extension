"""Place fully supported patches without using any score or reference labels.

The original lattice is retained. Supplement it until both the outer and
interior unions equal their respective all-integer-start unions. Ties use
row-major order. No claim of a minimum-cardinality cover is made.
"""
from __future__ import annotations
import numpy as np


def _dimensions(side, margin):
    if type(side) is not int or type(margin) is not int or not 0 <= 2 * margin < side:
        raise ValueError("require integer side > 2*margin >= 0")


def _table(mask):
    # Counters must work for wide and tall surface maps.
    z = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    z[1:, 1:] = mask
    z.cumsum(1, out=z)
    z.cumsum(0, out=z)
    return z


def _sums(table, y, x, side):
    return table[y + side, x + side] - table[y + side, x] - table[y, x + side] + table[y, x]


def legal_starts(mask, side):
    """All integer top-left coordinates with no missing pixel inside."""
    _dimensions(side, 0)
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.size:
        raise ValueError("a nonempty 2-D boolean support is required")
    if min(mask.shape) < side:
        return np.empty((0, 2), dtype=np.int64)
    tab = _table(mask)
    count = tab[side:, side:] - tab[side:, :-side] - tab[:-side, side:] + tab[:-side, :-side]
    return np.argwhere(count == side * side)


def union(shape, positions, side, margin=0):
    """Boolean union of patches or their margin-eroded interiors."""
    _dimensions(side, margin)
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("bad shape")
    p = np.asarray(positions)
    if not p.size:
        return np.zeros(shape, bool)
    if (p.ndim != 2 or p.shape[1] != 2 or p.dtype.kind not in 'iu'
            or p.min() < 0 or min(shape) < side or np.any(p.max(0) > np.array(shape) - side)):
        raise ValueError("patch coordinates out of bounds")
    y, x = p.astype(np.int64).T + margin
    inner = side - 2 * margin
    diff = np.zeros((shape[0] + 1, shape[1] + 1), np.int64)
    for dy, dx, sign in [(0, 0, 1), (inner, 0, -1), (0, inner, -1), (inner, inner, 1)]:
        np.add.at(diff, (y + dy, x + dx), sign)
    diff.cumsum(1, out=diff)
    diff.cumsum(0, out=diff)
    return diff[:-1, :-1] > 0


def lattice(mask, side=128, stride=64):
    """Use the requested stride and include the last in-bounds start on each axis."""
    _dimensions(side, 0)
    if type(stride) is not int or stride <= 0:
        raise ValueError("positive integer stride required")
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.size:
        raise ValueError("a nonempty 2-D boolean support is required")
    def seq(n):
        return sorted(set(range(0, n - side + 1, stride)) | ({n - side} if n >= side else set()))
    return np.array([(y, x) for y in seq(mask.shape[0]) for x in seq(mask.shape[1])
                     if mask[y:y+side, x:x+side].all()], dtype=np.int64).reshape(-1, 2)


def supplemental(mask, initial, side=128, margin=16):
    """Return extra (row, col) starts, attainable full mask and attainable inner mask."""
    _dimensions(side, margin)
    mask = np.asarray(mask)
    starts = legal_starts(mask, side)
    outer = union(mask.shape, starts, side)
    inner = union(mask.shape, starts, side, margin)
    already = union(mask.shape, initial, side)
    if np.any(already & ~mask):
        raise ValueError("initial patch includes missing data")
    missed = outer & ~already
    core_missed = inner & ~union(mask.shape, initial, side, margin)
    y, x = starts.T
    extra = []
    # Use a running score and update only candidate patches overlapping the selection.
    def gain(p, q, a, b):
        g = _sums(_table(p), a, b, side)
        g += _sums(_table(q), a + margin, b + margin, side - 2 * margin)
        return g
    score = gain(missed, core_missed, y, x)
    while len(score):
        j = int(score.argmax())
        if score[j] == 0:
            break
        r, c = int(y[j]), int(x[j])
        extra.append((r, c))
        missed[r:r+side, c:c+side] = False
        core_missed[r+margin:r+side-margin, c+margin:c+side-margin] = False
        near = np.flatnonzero((np.abs(y - r) < side) & (np.abs(x - c) < side))
        yy, xx = y[near], x[near]
        top, left = int(yy.min()), int(xx.min())
        crop = (slice(top, int(yy.max()) + side), slice(left, int(xx.max()) + side))
        score[near] = gain(missed[crop], core_missed[crop], yy - top, xx - left)
    if missed.any() or core_missed.any():
        raise AssertionError("incomplete cover")
    return np.array(extra, dtype=np.int64).reshape(-1, 2), outer, inner
