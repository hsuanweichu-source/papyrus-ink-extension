"""Label-based checks for fixed prediction queues. Keep separate from inference."""
import numpy as np


def take(mask, score, k):
    idx = np.flatnonzero(mask)
    if not 0 <= k <= len(idx) or not np.isfinite(score[mask]).all():
        raise ValueError("insufficient or invalid candidate scores")
    out = np.zeros_like(mask, bool)
    out.flat[idx[np.argsort(-score.ravel()[idx], kind="stable")[:k]]] = True
    return out


def by_blocks(labels, a, b, eligible, seed=1229, draws=2000, side=128):
    """Paired whole-block draws. Scores and nominations are never refitted.

    Returns changes in hits per original list length (not a ratio of rates)
    and, where both denominators are positive, precision percentage points.
    Cells are paired at the same physical location. Every block containing
    at least one eligible cell has the same probability of being drawn.
    """
    if (labels & ~eligible).any() or ((a | b) & ~eligible).any():
        raise ValueError("counts must be confined to eligible cells")

    def bins(x):
        h, w = x.shape
        y = np.pad(x, ((0, -h % side), (0, -w % side)))
        return y.reshape(y.shape[0]//side, side, -1, side).sum((1, 3)).ravel()
    active = bins(eligible) > 0
    n = int(active.sum())
    if not n:
        raise ValueError("no eligible block")
    obs = np.stack([bins(z)[active] for z in [a, b, a & labels, b & labels]], axis=1)
    stats = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), draws) @ obs
    aa, bb, u, v = stats.T
    ok = (aa > 0) & (bb > 0)
    lo, hi = np.quantile(u-v, [.025, .975])
    if ok.any():
        p, q = np.quantile(100*(u[ok]/aa[ok]-v[ok]/bb[ok]), [.025, .975])
    else:
        p = q = None
    return dict(blocks=n, hit_delta=int((a & labels).sum())-int((b & labels).sum()),
                low_hits=float(lo), high_hits=float(hi), valid_draws=int(ok.sum()),
                low_pp=None if p is None else float(p), high_pp=None if q is None else float(q))


def random_rows(labels, source, calls, seed=1229, draws=9999):
    """Sample without replacement within each row, holding row counts fixed."""
    if (calls & ~source).any():
        raise ValueError("calls outside support")
    ink = (labels & source).sum(1)
    blank = source.sum(1) - ink
    n = calls.sum(1)
    rng = np.random.default_rng(seed)
    count = np.zeros(draws, np.int64)
    for a, b, c in zip(ink, blank, n):
        if c:
            count += rng.hypergeometric(a, b, c, draws)
    low, high = np.quantile(count, [.025, .975])
    return dict(mean_hits=float(count.mean()), low=float(low), high=float(high),
                observed=int((labels & calls).sum()))


def displaced(source, calls):
    """Rotate selected positions halfway along the available cells in each row."""
    if (calls & ~source).any():
        raise ValueError("calls outside support")
    result = np.zeros_like(calls)
    for y in range(len(source)):
        ix = np.flatnonzero(source[y])
        result[y, ix] = np.roll(calls[y, ix], len(ix)//2)
    return result


def shifted_labels(ink, eligible, dy, dx):
    """Offset the native IR lookup by up to one pixel. Zero past crop edges."""
    h, w = eligible.shape
    if dy not in (-1, 0, 1) or dx not in (-1, 0, 1):
        raise ValueError("one-pixel shifts only")
    if ink.ndim != 2 or (ink.shape[0]//8, ink.shape[1]//8) != (h, w):
        raise ValueError("unexpected native dimensions")
    a = np.pad(ink > 0, 1)[1+dy:1+dy+h*8, 1+dx:1+dx+w*8]
    return (a.reshape(h, 8, w, 8).sum((1, 3)) >= 32) & eligible
