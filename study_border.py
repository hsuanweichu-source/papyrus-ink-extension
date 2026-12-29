"""Reproduce masked-boundary and complete-window comparisons with local data.

Use predict separately from score. Reuse an existing replay.py baseline to
avoid any further inference on the original windows.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import border
from audit_tools import displaced, shifted_labels, take, by_blocks, random_rows
from replay import GRIDS, prepare
from field_io import read_array, write_array
import scroll_extend as sw

BUDGET = {"F1": (14, 6964, 13057), "F2": (8, 3072, 7367), "F3": (12, 4487, 7781)}


def predict(region, s, e, original, callback, out):
    """Use only masked inputs. Reuse all overlapping model calls."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    win, _, _ = BUDGET[region]
    cache = {}

    def cached(r, c, valid):
        if (r, c) not in cache:
            cache[r, c] = np.asarray(callback(r, c, valid)).copy()
        return cache[r, c]
    choices = {"border": {}, "matched": {"count": win}, "prefix": {"percent": 95},
               "dense": {"count": win, "extra_stride": 32}}
    meta = dict(region=region, windows={})
    for name, opts in choices.items():
        d, _, _, extra = border.run(s, e, cached, original=original, **opts)
        if d["scores"][d["old"]].tobytes() != original[d["old"]].tobytes():
            raise RuntimeError("original score changed")
        meta["windows"][name] = len(extra)
        write_array(out/(name+".npy"), np.where(d["new"], d["scores"], np.float32(np.nan)))
    write_array(out/"eligible.npy", e)
    write_array(out/"baseline.npy", original)
    meta["distinct_windows"] = len(cache)
    (out/"design.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")


def score(folder, ink):
    """Compute additional counts on frozen predictions with registered IR labels."""
    folder = Path(folder)
    m = json.loads((folder/"design.json").read_text(encoding="utf-8"))
    region = m["region"]
    seed = 1229 + list(GRIDS).index(region)
    e, b = (read_array(folder/(key+".npy")) for key in ("eligible", "baseline"))
    y = shifted_labels(ink, e, 0, 0)
    _, k, k2 = BUDGET[region]
    summary = {}

    def pair(a):
        return [int(a.sum()), int((a & y).sum())]

    for name, count in m["windows"].items():
        d, _ = sw.extend(b, read_array(folder/(name+".npy")), e)
        p = d["new"]
        result = dict(windows=count, area=pair(p), original=pair(d["prior"]),
                      fifth=pair(d["added"]), screen=pair(d["screened"]))
        for key, size in (("equal", k), ("full_quota", k2)):
            if p.sum() < size:
                continue
            a = take(p, d["scores"], size)
            c = take(d["old"] & ~d["prior"], b, size)
            result[key] = dict(selected=pair(a), old_next=pair(c),
                               displaced=pair(displaced(p, a)),
                               by_row=random_rows(y, p, a, seed),
                               paired=by_blocks(y, a, c, e, seed))
        summary[name] = result
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    run = cmd.add_parser("predict")
    run.add_argument("region", choices=GRIDS)
    for name in ("ct", "paper", "original", "out"):
        run.add_argument(name, type=Path)
    run.add_argument("weights", nargs="+", type=Path)
    evaluate = cmd.add_parser("score")
    evaluate.add_argument("folder", type=Path)
    evaluate.add_argument("ink", type=Path)
    a = p.parse_args()
    if a.action == "predict":
        import ct_reference as ref
        ref.torch.set_num_threads(1)
        ref.torch.set_num_interop_threads(1)
        ct, paper = ref._load(a.ct), ref._load(a.paper)
        if ct.shape[1:] != paper.shape:
            raise ValueError("CT and paper shapes differ")
        s, e = prepare(a.region, paper)
        nets = [ref.load_model(f, "cpu") for f in a.weights]
        predict(a.region, s, e, read_array(a.original), ref.ct_predictor(ct, nets), a.out)
    else:
        print(json.dumps(score(a.folder, read_array(a.ink)), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
