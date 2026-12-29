"""Extend a complete regular grid with masked boundary windows.

Only use this path if the detector can accept missing context. A callback
receives (row, column, input_support). It must mask the unsupported input
before prediction. Scores are never emitted there. No label data are used.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_io import read_array
from patch_cover import lattice, union
from padded_grid import choose
import scroll_extend as sw


def plan(support, eligible, side=128, stride=64, percent=100,
         count=None, extra_stride=None):
    """Stop once the geometric target is met, or request a fixed window count.

    The percentage uses the reachable holes on this boundary lattice. If
    count is provided the plan may use overlapping context after all gains
    reach zero. A request above the number of candidates returns all of them.
    """
    s = sw._mask(support, np.shape(support), "support")
    e = sw._mask(eligible, s.shape, "eligible")
    if (e & ~s).any() or not s.size:
        raise ValueError("eligible must be a subset of a nonempty support grid")
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("percent must be an integer from 1 to 100")
    if count is not None and (type(count) is not int or count < 0 or percent != 100):
        raise ValueError("use a nonnegative count or a percentage, not both")
    old = lattice(s, side, stride)
    step = stride if extra_stride is None else extra_stride
    if count is not None:
        return old, choose(s, e, old, count, side, step)
    before = union(s.shape, old, side)
    candidates = lattice(np.ones_like(s), side, step)
    boundary = np.array([(r, c) for r, c in candidates
                         if not s[r:r+side, c:c+side].all()],
                        dtype=np.int64).reshape(-1, 2)
    reachable = union(s.shape, boundary, side) & e & ~before
    need = (int(reachable.sum()) * percent + 99) // 100
    if need == 0:
        return old, np.empty((0, 2), np.int64)
    extra = choose(s, e, old, len(boundary), side, step, stop_after=need)
    return old, extra


def context_fraction(support, eligible, old, extra, side=128):
    """Taper-weighted fraction of supported cells per contributing input.

    This measures geometry only. It does not estimate confidence or model
    receptive fields. Unscored positions are NaN. Original context is 1.
    """
    e = sw._mask(eligible, np.shape(support), "eligible")
    s = sw._mask(support, e.shape, "support")
    before = union(e.shape, old, side) & e
    new = union(e.shape, extra, side) & e & ~before
    weight = .95 * np.sin((np.arange(side)+.5)*np.pi/side)**2 + .05
    taper = weight[:, None] * weight[None, :]
    total = np.zeros(e.shape, float)
    den = np.zeros_like(total)
    for y, x in extra:
        sl = np.s_[y:y+side, x:x+side]
        total[sl] += taper * s[sl].mean()
        den[sl] += taper
    out = np.full(e.shape, np.nan, "f4")
    out[before] = 1
    out[new] = total[new] / den[new]
    return out


def run(support, eligible, predict, *, original=None, prior=None,
        side=128, stride=64, percent=100, count=None, extra_stride=None):
    """Use a support-aware callback. An existing float32 map avoids old calls."""
    old, extra = plan(support, eligible, side, stride, percent, count, extra_stride)
    e = np.asarray(eligible)
    before = union(e.shape, old, side) & e

    def callback(r, c):
        return predict(r, c, support[r:r+side, c:c+side].copy())

    if original is None:
        b = sw.infer(old, callback, e, side)
    else:
        b = sw._prob(original, e.shape)
        if b.dtype != np.dtype("f4") or not np.array_equal(np.isfinite(b), before):
            raise ValueError("original scores must match eligible complete windows")
    if prior is not None:
        keep = sw._mask(prior, e.shape, "prior")
        if np.any(keep & ~before):
            raise ValueError("prior outside original support")
    proposed = sw.infer(extra, callback, e, side, before)
    result, cut = sw.extend(b, proposed, e, prior)
    result["context_fraction"] = context_fraction(support, eligible, old, extra, side)
    return result, cut, old, extra


def demo():
    y, x = np.mgrid[:108, :171]
    s = (y + x > 26) & (x < 169 - y//7) & ((x < 112) | (y >= 9))
    e = s & (y >= 2)
    field = (.04 + .89*np.exp(-((x-13-y*.35)/6)**2)).astype("f4")
    old = lattice(s, 32, 16)
    original = np.where(union(s.shape, old, 32) & e, field, np.nan)
    prior = (original > .85)
    invoked = []

    def detector(r, c, support):
        invoked.append((r, c))
        return np.where(support, field[r:r+32, c:c+32], np.float32(0))

    answer = run(s, e, detector, original=original, prior=prior, side=32, stride=16)
    data, _, _, more = answer
    if invoked != list(map(tuple, more)) or not np.array_equal(data["prior"], prior):
        raise RuntimeError("unexpected rerun of old predictions or changed user decisions")
    return answer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_subparsers(dest="action", required=True)
    ex = q.add_parser("demo")
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--format", choices=["npy", "zarr"], default="npy")
    pl = q.add_parser("plan")
    pl.add_argument("--support", required=True)
    pl.add_argument("--eligible", required=True)
    pl.add_argument("--side", type=int, default=128)
    pl.add_argument("--stride", type=int, default=64)
    pl.add_argument("--extra-stride", type=int)
    g = pl.add_mutually_exclusive_group()
    g.add_argument("--count", type=int)
    g.add_argument("--percent", type=int, default=100)
    pl.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.action == "demo":
        d, cut, origin, extra = demo()
        sw.save(a.out, d, cut, a.format, origin, extra)
        print(f"{int(d['old'].sum())} old cells, {int(d['new'].sum())} new cells")
    else:
        s, e = read_array(a.support), read_array(a.eligible)
        origin, extra = plan(s, e, a.side, a.stride, a.percent, a.count, a.extra_stride)
        a.out.mkdir(parents=True, exist_ok=False)
        sw._save_plan(a.out, origin, extra)
    print(f"{len(origin)} original, {len(extra)} boundary windows")


if __name__ == "__main__":
    main()
