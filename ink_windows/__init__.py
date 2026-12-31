"""Turn a flattened CT ink score field into oriented character windows.

All coordinates are in score cells at 25.92 micrometres per cell.
Use propose for the template-free pass and inspect_pair only after a free read.
"""
import math

import cv2
import numpy as np
from scipy.stats import rankdata

from . import rows, local, rival


def propose(scores, paper, budget=None):
    """Return a float32 rank field and a bounded list of template-free centres."""
    scores, paper = np.asarray(scores), np.asarray(paper)
    if (scores.ndim != 2 or paper.shape != scores.shape or paper.dtype != bool
            or scores.dtype.kind not in 'fui' or not scores.size):
        raise ValueError("Need matching nonempty real scores and boolean paper in YX order")
    if min(scores.shape) < 8 or max(scores.shape) >= 32767:
        raise ValueError("Use a field with each side between 8 and 32766 cells")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("budget must be a nonnegative integer or None")
    field = np.zeros(scores.shape, np.float32)
    values = scores[paper]
    count = values.size
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite on paper")
    if not count:
        return field, []
    field[paper] = ((rankdata(values, method="average").astype(np.float64) - .5) / count) ** 4
    limit = (count + 14999) // 15000
    keep = limit if budget is None else min(budget, limit)
    if count < 256 or not keep or np.ptp(field[paper]) < 1.e-5:
        return field, []
    found = []
    for source, detector, n in (("row", rows.detect, limit),
                                ("local", local.detect, 3*limit)):
        for c in detector(field, paper, n):
            if any(math.hypot(c["x"] - p["x"], c["y"] - p["y"]) < 48 - 1e-6
                   for p in found):
                continue
            view = float(np.clip(1.5 * max(c["h"], c["w"]), 86, 246))
            found.append(dict(c, source=source, view=view))
            if len(found) == keep:
                return field, found
    return field, found


def render(field, paper):
    """Show high scores as dark ink, with unsupported paper in gray."""
    return np.where(paper, np.rint((1 - field.astype("f8")) * 240 + 15),
                    200).astype("u1")


def cut(image, center, adaptive=True, nearest=False, outside=200):
    """Sample a square at the proposed centre. Keep aspect ratio."""
    n = 248
    side = center["view"] if adaptive else 128.
    theta = math.radians(center["angle"]) if adaptive else 0.
    a, b = math.cos(theta), math.sin(theta)
    y, x = (np.indices((n, n), dtype="f4") - (n-1)/2) * (side/n)
    xx = (center["x"] + a*x - b*y).astype("f4")
    yy = (center["y"] + b*x + a*y).astype("f4")
    return cv2.remap(image, xx, yy, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=outside)


def inspect_pair(field, paper, center, first=None, second=None):
    """Find small discriminating targets. Optional Greek letters pin a comparison.

    A missing target means insufficient geometric separation or support.
    Neither the scores nor the masks establish which letter was written.
    """
    for symbol in (first, second):
        if symbol is not None and (len(symbol) != 1 or symbol not in rival.ABC):
            raise ValueError("Expected one uppercase Greek letter")
    if second is not None and (first is None or first == second):
        raise ValueError("Give a first hypothesis and a distinct second one")
    if first is None:
        result = rival.rank(field, paper, [center])[0]
        result["pair"] = result["choices"][:2]
        return result
    x, y, w, h = (float(center[k]) for k in ("x", "y", "w", "h"))
    theta = math.radians(center["angle"])
    c, s = math.cos(theta), math.sin(theta)
    g, v, cx, cy, m, ox, oy = rival._local(field, paper, x, y, w, h)
    scores = rival._matches(g, v, cx, cy, w, h, c, s)
    if second is None:
        second = next(ch for ch, _ in scores if ch != first)
    a, b = (dict(scores)[ch] for ch in (first, second))
    x0, y0, front, back, seen = rival._project(a, b, c, s, m)
    enough = min(a[3], b[3]) >= .55 and min(a[4], b[4]) >= .0009
    plus = rival._key(front, back, seen, h) if enough else np.zeros_like(seen)
    minus = rival._key(back, front, seen, h) if enough else np.zeros_like(seen)
    return dict(choices="".join(ch for ch, _ in scores[:8]),
                scores=[value[0] for _, value in scores[:8]], pair=first+second,
                x0=x0+ox, y0=y0+oy, first=front, second=back, plus=plus, minus=minus)


def targets(pair):
    """Yield integer Y,X arrays for the first and second detector requests."""
    for side in ("plus", "minus"):
        y, x = np.nonzero(pair[side])
        yield y + pair["y0"], x + pair["x0"]


def sample(pair, rescore):
    """Run an independent callback at native field indices without modifying input.

    rescore(y, x) returns one real score per requested cell. NaN marks
    unavailable data and is preserved. Empty requests skip the callback.
    """
    results = []
    for y, x in targets(pair):
        a = np.asarray(rescore(y, x)) if len(y) else np.empty(0)
        if a.shape != y.shape or a.dtype.kind not in "fui" or np.isinf(a).any():
            raise ValueError("Expected one real number or NaN per requested cell")
        results.append(a.copy())
    return tuple(results)
