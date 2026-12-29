"""Trim extra windows for a fixed inference budget. No labels or CT required."""
import argparse
from pathlib import Path
import sys

import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import scroll_extend as sw
from patch_cover import union
from field_io import read_array


def reduce_plan(eligible, old, extra, side=128, margin=16,
                mode="cover", percent=100):
    """Shorten an ordered, valid plan. Return a subsequence of extra.

    A prefix first reaches the requested percentage of all previously unscored
    eligible positions reachable by extra. 'all' keeps that prefix. 'overlap'
    drops windows touching none of those new positions. 'cover' also removes
    windows in reverse order when their positions remain covered. 'interior'
    protects interior coverage of eligible positions in the prefix as well.
    Only overlap preserves every new contribution made by that prefix.
    """
    e = np.asarray(eligible)
    if np.ma.isMaskedArray(eligible) or e.dtype != np.bool_ or e.ndim != 2:
        raise ValueError("require a Boolean eligible mask")
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("percent must be an integer in [1, 100]")
    if mode not in {"all", "overlap", "cover", "interior"}:
        raise ValueError("unknown reduction mode")
    p = np.asarray(extra)
    before = union(e.shape, old, side)
    possible = union(e.shape, p, side)
    core = union(e.shape, old, side, margin)
    if not p.size:
        return np.empty((0, 2), np.int64)
    p = p.astype(np.int64)
    target = e & possible & ~before
    if percent < 100:
        unseen = target.copy()
        left = int(target.sum())
        need = (percent * left + 99) // 100
        end = 0
        while need > 0:
            y, x = p[end]
            a = unseen[y:y+side, x:x+side]
            need -= int(a.sum())
            a[:] = False
            end += 1
        p = p[:end]
    if mode == "all":
        return p.copy()
    if mode == "overlap":
        return p[[bool(target[y:y+side, x:x+side].any()) for y, x in p]].copy() if len(p) else p.copy()
    masks = [(0, target)]
    if mode == "interior" and margin:
        masks.append((margin, e & ~core))
    tables = [(k, area, np.zeros(e.shape, np.int64)) for k, area in masks]

    def views(y, x):
        for k, area, counts in tables:
            s = np.s_[y+k:y+side-k, x+k:x+side-k]
            yield area[s], counts[s]
    for y, x in p:
        for _, counts in views(y, x):
            counts += 1
    keep = np.ones(len(p), bool)
    for i in reversed(range(len(p))):
        regions = list(views(*p[i]))
        if any(((counts == 1) & area).any() for area, counts in regions):
            continue
        keep[i] = False
        for _, counts in regions:
            counts -= 1
    return p[keep]


def run(support, eligible, predict, *, mode="cover", percent=100,
        side=128, stride=64, margin=16, starts=None, original=None, prior=None):
    """Use a local detector on the reduced plan and preserve all prior scores."""
    old, extra = sw.plan(support, side, stride, margin, starts)
    if np.any(eligible & ~support):
        raise ValueError("eligible must be a subset of support")
    more = reduce_plan(eligible, old, extra, side, margin, mode, percent)
    b = sw.infer(old, predict, eligible, side) if original is None else np.asarray(original)
    if b.dtype != np.dtype("f4") or not np.array_equal(
            np.isfinite(b), union(eligible.shape, old, side) & eligible):
        raise ValueError("expected float32 original scores on eligible original support")
    prop = sw.infer(more, predict, eligible, side, np.isfinite(b))
    result, cutoff = sw.extend(b, prop, eligible, prior)
    return result, cutoff, old, more


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--support", required=True)
    p.add_argument("--eligible", required=True)
    p.add_argument("--mode", choices=["all", "overlap", "cover", "interior"], default="cover")
    p.add_argument("--percent", type=int, default=100)
    p.add_argument("--out", required=True, type=Path)
    for name, default in [("side", 128), ("stride", 64), ("margin", 16)]:
        p.add_argument("--" + name, type=int, default=default)
    a = p.parse_args()
    s, e = read_array(a.support), read_array(a.eligible)
    if s.shape != e.shape or np.any(e & ~s):
        p.error("eligible must be a subset of support with the same shape")
    old, extra = sw.plan(s, a.side, a.stride, a.margin)
    result = reduce_plan(e, old, extra, a.side, a.margin, a.mode, a.percent)
    a.out.mkdir(parents=True, exist_ok=False)
    sw._save_plan(a.out, old, result)
    print(f"{len(old)} original, {len(result)} of {len(extra)} extra windows retained")
