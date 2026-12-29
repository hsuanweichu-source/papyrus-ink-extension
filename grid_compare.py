"""Label-free comparison against a bounded grid search and an outer-only ablation."""
from pathlib import Path
import csv
import sys
import argparse
import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_io import read_array
from patch_cover import legal_starts, union, lattice, supplemental


def compare(support, eligible):
    if support.dtype != np.bool_ or eligible.dtype != np.bool_ or eligible.shape != support.shape \
            or np.any(eligible & ~support):
        raise ValueError("require Boolean input support and a subset for scoring")
    base = lattice(support)
    more, _, _ = supplemental(support, base)
    outer, _, _ = supplemental(support, base, margin=0)
    regular = np.concatenate([base, more])
    only = np.concatenate([base, outer])
    n = len(base)
    caps = [(str(k), min(n + (k*n+99)//100, len(regular))) for k in [0, 10, 25, 50, 100]]
    caps.append(("all", len(regular)))
    old = union(support.shape, base, 128) & eligible
    y, x = legal_starts(support, 128).T
    options = np.zeros((support.shape[0], support.shape[1]), bool)
    options[y, x] = True
    plans = []

    def metrics(method, starts, grid=(0, 0, 0, 0)):
        whole = union(support.shape, starts, 128) & eligible
        interior = union(support.shape, starts, 128, 16) & eligible
        return dict(method=method, windows=len(starts), covered=int(whole.sum()),
                    interior=int(interior.sum()), lost=int((old & ~whole).sum()),
                    step=grid[0], offset_y=grid[1], offset_x=grid[2], edge=grid[3])

    def indices(size, step, offset, edge):
        if size < 128:
            return np.array([], int)
        seq = np.arange(offset, size-127, step)
        if edge and (not len(seq) or seq[-1] != size - 128):
            seq = np.append(seq, size - 128)
        return seq

    # Count all candidate grids. Form expensive unions only when a budget allows.
    for step in range(1, 129):
        offsets = sorted({0, step//2})
        for dy in offsets:
            for dx in offsets:
                for edge in (0, 1):
                    iy = indices(support.shape[0], step, dy, edge)
                    ix = indices(support.shape[1], step, dx, edge)
                    ry, rx = np.nonzero(options[np.ix_(iy, ix)])
                    if len(ry) <= len(regular):
                        plans.append((len(ry), (step, dy, dx, edge), np.column_stack([iy[ry], ix[rx]])))
    # Order by cost and parameter tuple so that ties have a deterministic answer.
    best = None
    grid = sorted(plans, key=lambda g: g[:2])
    # Restrict to cells that can be hit for a fast exact bound on union size.
    j = 0
    for label, cap in caps:
        while j < len(grid) and grid[j][0] <= cap:
            k, spec, starts = grid[j]
            if best is None or k * 128**2 > best["covered"]:
                cov = int((union(support.shape, starts, 128) & eligible).sum())
                if best is None or cov > best["covered"]:
                    best = metrics("grid", starts, spec)
            j += 1
        for r in [metrics("joint", regular[:cap]), metrics("outer", only[:cap]), best]:
            if r is not None:
                yield dict(tier=label, cap=cap, **r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("support")
    p.add_argument("eligible")
    p.add_argument("report")
    args = p.parse_args()
    results = list(compare(read_array(args.support), read_array(args.eligible)))
    with Path(args.report).open("x", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, list(results[0]))
        writer.writeheader()
        writer.writerows(results)
