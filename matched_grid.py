"""Reference comparison. Restrict additional starts to a half-stride lattice."""
import numpy as np
from patch_cover import lattice, union, _table, _sums


def half_grid(support, initial):
    """Yield the highest-gain grid start until no new support or interior remains."""
    starts = lattice(support, 128, 32)
    full = union(support.shape, initial, 128)
    interior = union(support.shape, initial, 128, 16)
    if np.any(full & ~support):
        raise ValueError("original windows exceed support")
    r, c = starts.T
    while len(r):
        scores = _sums(_table(~full), r, c, 128)
        scores += _sums(_table(~interior), r+16, c+16, 96)
        i = int(np.argmax(scores))
        if not scores[i]:
            break
        y, x = int(r[i]), int(c[i])
        full[y:y+128, x:x+128] = True
        interior[y+16:y+112, x+16:x+112] = True
        yield y, x


def paired(support):
    from scroll_extend import plan
    base, extra = plan(support)
    dense = np.asarray(list(half_grid(support, base)), dtype=np.int64).reshape(-1, 2)
    k = min(len(extra), len(dense), (len(base)+1)//2)
    return base, extra[:k], dense[:k]
