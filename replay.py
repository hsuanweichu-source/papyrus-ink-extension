"""Local study runner. Keep prediction and scoring in separate commands."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import scroll_extend as sw
from field_io import read_array, write_array
from matched_grid import paired
from patch_cover import union

GRIDS = {"F1": (512, 791), "F2": (496, 1188), "F3": (448, 656)}


def prepare(region, paper):
    """Use the published fragment grids. No reference labels are required."""
    h, w = GRIDS[region]
    if paper.ndim != 2 or (paper.shape[0]//8, paper.shape[1]//8) != (h, w):
        raise ValueError("expected the specified native paper crop")
    if not np.isfinite(paper).all():
        raise ValueError("nonfinite paper mask")
    valid = (paper[:8*h, :8*w] > 0).reshape(h, 8, w, 8).sum((1, 3)) >= 61
    eligible = valid.copy()
    if region == "F3":
        y = 8*np.arange(h)[:, None]
        for lo, hi in ((651, 870), (1946, 2151), (2451, 2670)):
            eligible &= (y + 8 <= lo) | (y >= hi)
    return valid, eligible


def predict(region, support, eligible, callback, out):
    """Stream the full plan and the two equal-window plans, then save scores."""
    if out.exists():
        raise FileExistsError(out)
    original, extra = sw.plan(support)
    old, target, grid = paired(support)
    if not np.array_equal(old, original) or not np.array_equal(target, extra[:len(target)]):
        raise RuntimeError("plans disagree")
    base = sw.infer(old, callback, eligible)
    if not np.array_equal(np.isfinite(base), union(eligible.shape, old, 128) & eligible):
        raise RuntimeError("unexpected coverage")
    out.mkdir(parents=True)
    write_array(out / "eligible.npy", eligible)
    write_array(out / "baseline.npy", base)
    pending = set(map(tuple, target)) | set(map(tuple, grid))
    cache = {}

    def reuse(row, col):
        k = (row, col)
        if k in cache:
            return cache[k]
        values = callback(row, col)
        if k in pending:
            cache[k] = np.asarray(values).copy()
        return values

    meta = dict(region=region, original=len(old), windows={})
    for name, starts in [("full", extra), ("flex", target), ("grid", grid)]:
        scores = sw.infer(starts, reuse, eligible, exclude=np.isfinite(base))
        write_array(out / (name + ".npy"), scores)
        meta["windows"][name] = len(starts)
    (out / "design.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def score(out, labels):
    """Only this stage accepts the registered infrared label image."""
    meta = json.loads((out / "design.json").read_text(encoding="utf-8"))
    h, w = GRIDS[meta["region"]]
    if labels.ndim != 2 or (labels.shape[0]//8, labels.shape[1]//8) != (h, w):
        raise ValueError("expected a native binary mask aligned with this crop")
    if not np.isfinite(labels).all():
        raise ValueError("nonfinite label mask")
    e = read_array(out / "eligible.npy")
    y = ((labels[:8*h, :8*w] > 0).reshape(h, 8, w, 8).sum((1, 3)) >= 32) & e
    base = read_array(out / "baseline.npy")

    def counts(m):
        return [int(m.sum()), int((m & y).sum())]

    def take(scores, mask, k):
        idx = np.flatnonzero(mask)
        if not 0 <= k <= len(idx):
            raise ValueError("insufficient candidates")
        keep = idx[np.argsort(-scores.ravel()[idx], kind="stable")[:k]]
        m = np.zeros_like(mask)
        m.flat[keep] = True
        return m

    records = {}
    for name in ["full", "flex", "grid"]:
        raw = read_array(out / (name + ".npy"))
        d, threshold = sw.extend(base, raw, e)
        if d["scores"][d["old"]].tobytes() != base[d["old"]].tobytes():
            raise RuntimeError("original score changed")
        for k in ("full", "p05"):
            if not np.array_equal(d[k][d["old"]], d["baseline"][d["old"]]):
                raise RuntimeError("original selection changed")
        records[name] = d
    z = records["full"]
    next_mask = z["old"] & ~z["prior"]
    n = min(int(records[k]["added"].sum()) for k in ("flex", "grid"))
    result = dict(region=meta["region"], units="cells", fields=["count", "positive"],
                  eligible=counts(e), original=counts(z["old"]), baseline=counts(z["prior"]),
                  p05_cutoff=threshold,
                  old_next_p05=counts(take(base, next_mask, int(z["screened"].sum()))),
                  old_next_equal=counts(take(base, next_mask, n)))
    for name, d in records.items():
        row = dict(extra_windows=meta["windows"][name], area=counts(d["new"]),
                   selected=counts(d["added"]), p05=counts(d["screened"]))
        if name in ("flex", "grid"):
            row["equal"] = counts(take(d["scores"], d["added"], n))
        result[name] = row
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    run = cmd.add_parser("predict")
    run.add_argument("region", choices=GRIDS)
    run.add_argument("ct", type=Path)
    run.add_argument("paper", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("weights", nargs="+", type=Path)
    inspect = cmd.add_parser("score")
    inspect.add_argument("folder", type=Path)
    inspect.add_argument("ink", type=Path)
    a = p.parse_args()
    if a.action == "predict":
        import ct_reference as ref
        ref.torch.set_num_threads(1)
        ref.torch.set_num_interop_threads(1)
        ct = ref._load(a.ct)
        paper = ref._load(a.paper)
        if ct.shape[1:] != paper.shape:
            raise ValueError("CT and paper shapes differ")
        support, e = prepare(a.region, paper)
        nets = [ref.load_model(f, "cpu") for f in a.weights]
        predict(a.region, support, e, ref.ct_predictor(ct, nets), a.out)
    else:
        print(json.dumps(score(a.folder, read_array(a.ink)), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
