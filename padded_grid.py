"""Budgeted zero-context comparator for an existing prediction map."""
import numpy as np
from patch_cover import lattice, union

def choose(support, eligible, initial, count, side=128, stride=64, stop_after=None):
    if support.ndim != 2 or support.dtype!=np.bool_ or eligible.dtype!=np.bool_ or support.shape != eligible.shape or np.any(eligible & ~support):
        raise ValueError('require a Boolean support mask and eligible subset')
    if type(count) is not int or count < 0:
        raise ValueError('expected a nonnegative integer count')
    baseline = union(support.shape, initial, side)
    if np.any(baseline & ~support):
        raise ValueError('invalid original window')
    missed = eligible & ~baseline
    unresolved = missed.copy()
    cand = []
    for r,c in lattice(np.ones_like(support),side,stride):
        box = np.s_[r:r+side,c:c+side]
        area = int(missed[box].sum())
        if area and not support[box].all():
            cand.append((int(r),int(c),area))
    result = []
    reached = 0
    while cand and len(result)<count:
        gain = [int(unresolved[r:r+side,c:c+side].sum()) for r,c,_ in cand]
        idx = int(np.argmax(gain if max(gain) else [v[2] for v in cand]))
        reached += gain[idx]
        r,c,_ = cand.pop(idx)
        unresolved[r:r+side,c:c+side] = False
        result.append((r,c))
        if stop_after is not None and reached >= stop_after:
            break
    return np.asarray(result,dtype=np.int64).reshape(-1,2)

def neutral(tile,support):
    """Copy a detector input and zero unsupported cells in normalized units."""
    if support.ndim!=2 or support.dtype!=np.bool_ or tile.ndim!=3 or tile.shape[1:]!=(support.shape[0]*8,support.shape[1]*8):
        raise ValueError('expected CT planes with eight samples per output cell')
    copy = tile.copy()
    mask = np.repeat(np.repeat(support,8,axis=0),8,axis=1)
    copy[:,~mask] = 24500
    return copy
