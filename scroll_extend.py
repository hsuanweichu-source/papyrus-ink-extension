"""Extend a fixed set of CT predictions on a local 2-D surface grid.

NumPy only. No labels, remote access or trained weights are used by this module.
A predictor callback supplies aligned probabilities for one window at a time.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_io import read_array, write_array
from patch_cover import lattice, supplemental, union


def _mask(a, shape, name):
    if np.ma.isMaskedArray(a) or np.asarray(a).dtype != np.bool_ or np.shape(a) != shape:
        raise ValueError(name + " must be a Boolean array of the stated shape")
    return np.asarray(a)


def plan(support, side=128, stride=64, margin=16, starts=None):
    """Return original and supplemental starts (row, column), separately."""
    if np.ndim(support) != 2:
        raise ValueError("a two-dimensional input mask is required")
    support = _mask(support, np.shape(support), "support")
    base = lattice(support, side, stride) if starts is None else np.asarray(starts)
    if base.size == 0:
        base = np.empty((0, 2), np.int64)
    if base.ndim != 2 or base.shape[1] != 2 or base.dtype.kind not in "iu":
        raise ValueError("expected integer (row, column) pairs")
    if len(np.unique(base, axis=0)) != len(base):
        raise ValueError("duplicate initial start")
    more, _, _ = supplemental(support, base, side, margin)
    return base, more


def _prob(a, shape):
    if np.ma.isMaskedArray(a):
        raise ValueError("use NaNs to mark unknown scores")
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind != "f" or np.isinf(a).any():
        raise ValueError("expected a floating score plane with NaNs for unknowns")
    if (a < 0).any() or (a > 1).any():
        raise ValueError("probabilities must be between 0 and 1")
    return a


def _top(score, use, divisor):
    pos = np.flatnonzero(use)
    k = (len(pos) + divisor - 1) // divisor
    ids = pos[np.argsort(-score.ravel()[pos], kind="stable")[:k]]
    mask = np.zeros(score.shape, bool)
    mask.flat[ids] = True
    return mask


def _visible(support, black):
    return np.where(support, np.where(black, 0, 255), 208).astype("u1")


def extend(original, proposal, eligible, prior=None):
    """Add finite, eligible proposals to missing cells. A supplied queue is frozen."""
    shape = np.shape(original)
    if len(shape) != 2 or not all(shape):
        raise ValueError("expected a nonempty plane")
    b = _prob(original, shape)
    a = _prob(proposal, shape)
    if a.dtype != b.dtype:
        raise ValueError("scores must have the same floating dtype")
    valid = _mask(eligible, shape, "eligible")
    old = np.isfinite(b)
    if (old & ~valid).any():
        raise ValueError("baseline contains excluded scores")
    new = valid & ~old & np.isfinite(a)
    score = b.copy()
    score[new] = a[new]
    keep = _top(b, old, 5) if prior is None else _mask(prior, shape, "prior").copy()
    if (keep & ~old).any():
        raise ValueError("old queue extends beyond old support")
    add = _top(a, new, 5)
    cut = float(b[_top(b, old, 20)].min()) if old.any() else None
    short = add & (score >= cut) if cut is not None else np.zeros_like(old)
    return dict(scores=score, old=old, new=new, eligible=valid.copy(),
                prior=keep, added=add, screened=short,
                baseline=_visible(old, keep), full=_visible(old | new, keep | add),
                p05=_visible(old | new, keep | short)), cut


def infer(starts, predict, eligible, side=128, exclude=None):
    """Average aligned views within model, then models, after taper-weighted fusion.

    predict(row,col) -> (n_models,n_views,side,side), or one 2-D tile.
    The caller supplies complete inputs for all starts. No implicit padding.
    """
    mask = _mask(eligible, np.shape(eligible), "eligible")
    if mask.ndim != 2 or min(mask.shape) < 1:
        raise ValueError("expected a nonempty plane")
    skip = _mask(exclude, mask.shape, "exclude") if exclude is not None else False
    starts = np.asarray(starts)
    union(mask.shape, starts, side)  # Validate bounds before calling the predictor.
    if starts.size and len(np.unique(starts, axis=0)) != len(starts):
        raise ValueError("duplicate starts")
    w = (np.sin((np.arange(side) + .5) / side * np.pi)**2 * .95 + .05).astype("f4")
    win = w[:, None] * w[None, :]
    den = np.zeros(mask.shape, "f4")
    out = np.full(mask.shape, np.nan, "f4")
    total = None
    for r, c in starts:
        r, c = int(r), int(c)
        a = np.asarray(predict(r, c))
        if a.ndim == 2:
            a = a[None, None]
        if (a.ndim != 4 or min(a.shape) == 0 or a.shape[2:] != (side, side)
                or a.dtype.kind != "f" or not np.isfinite(a).all()
                or a.min() < 0 or a.max() > 1):
            raise ValueError("predict must return finite floating probabilities")
        if total is None:
            total = np.zeros((*a.shape[:2], *mask.shape), "f4")
        if a.shape[:2] != total.shape[:2]:
            raise ValueError("inconsistent number of models or views")
        total[:, :, r:r+side, c:c+side] += a.astype("f4", copy=False) * win
        den[r:r+side, c:c+side] += win
    if total is not None:
        use = (den > 0) & mask & np.logical_not(skip)
        per_model = np.full((len(total), *mask.shape), np.nan, "f4")
        per_model[:, use] = (total[:, :, use] / den[use]).mean(axis=1)
        out = per_model.mean(axis=0)
    return out


def run(support, eligible, predict, side=128, stride=64, margin=16, limit=None,
        starts=None, original=None, prior=None):
    """Call the predictor for new starts only if original is supplied."""
    e = _mask(eligible, np.shape(support), "eligible")
    if (e & ~support).any():
        raise ValueError("eligible cells must be supported")
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("limit must be a nonnegative integer")
    old, more = plan(support, side, stride, margin, starts)
    more = more[:limit]
    b = infer(old, predict, e, side) if original is None else _prob(original, e.shape)
    if b.dtype != np.dtype("f4") or not np.array_equal(np.isfinite(b), union(e.shape, old, side) & e):
        raise ValueError("provide a float32 score at every eligible original cell only")
    proposal = infer(more, predict, e, side, np.isfinite(b))
    result, cut = extend(b, proposal, e, prior)
    return result, cut, old, more


def save(folder, arrays, cut, fmt, before=None, more=None):
    dst = Path(folder)
    dst.mkdir(parents=True, exist_ok=False)
    for name, data in arrays.items():
        write_array(dst / (name + "." + fmt), data)
    meta = {k: int(a.sum()) for k, a in arrays.items() if a.dtype == np.bool_}
    meta["cutoff"] = cut
    if before is not None:
        _save_plan(dst, before, more)
        meta.update(original_windows=len(before), additional_windows=len(more))
    (dst / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save_plan(folder, old, more):
    with (folder / "starts.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "row", "column"])
        for phase, data in (("old", old), ("add", more)):
            w.writerows((phase, int(r), int(c)) for r, c in data)


def demo():
    y, x = np.mgrid[:216, :327]
    support = (x > 8 + y // 12) & (x < 319 - y // 7) & ((y > 25) | (x < 172))
    eligible = support & (y >= 14)
    field = (.9 * np.exp(-((x - 60 - .7*y) / 9)**2) + .08 * (1 + np.sin(x/16)) / 2).astype("f4")
    def fixture(r, c):
        return field[r:r+64, c:c+64]
    return run(support, eligible, fixture, 64, 48, 8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["demo", "plan", "merge"]:
        q = sub.add_parser(name)
        q.add_argument("--out", type=Path, required=True)
        if name != "plan":
            q.add_argument("--format", choices=["npy", "zarr"], default="npy")
        if name == "plan":
            q.add_argument("--support", required=True)
            for k, default in [("side", 128), ("stride", 64), ("margin", 16)]:
                q.add_argument("--" + k, type=int, default=default)
        if name == "merge":
            for k in ["original", "proposal", "eligible", "prior"]:
                q.add_argument("--" + k, required=k != "prior")
    a = p.parse_args()
    if a.command == "plan":
        old, more = plan(read_array(a.support), a.side, a.stride, a.margin)
        a.out.mkdir(parents=True, exist_ok=False)
        _save_plan(a.out, old, more)
        return
    if a.command == "demo":
        arrays, cut, old, more = demo()
    else:
        old = more = None
        arrays, cut = extend(read_array(a.original), read_array(a.proposal),
                             read_array(a.eligible), read_array(a.prior) if a.prior else None)
    save(a.out, arrays, cut, a.format, old, more)


if __name__ == "__main__":
    main()
