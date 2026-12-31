"""Competing letter hypotheses on a local CT percentile field. No file I/O.

Angles run clockwise in the image. Scores and confidence are descriptive.
No template is a reconstruction of observed writing.
"""
from functools import lru_cache
from itertools import product
import math

import cv2
import numpy as np

ABC = 'ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ'
_SIZE = 28
_SPAN = 1.24


def _forms():
    """Hand-drawn centre lines on a 10 x 10 grid. Widths include pen radius."""
    def arc(x, y, a, b, t0=0, t1=360):
        t = np.deg2rad(np.linspace(t0, t1, 33))
        return np.column_stack((x+a*np.cos(t), y+b*np.sin(t)))

    ring = arc(5, 5, 5, 5)
    lunar = arc(5.45, 5, 5.4, 5, 318, 42)
    top = [(0, 0), (10, 0)]
    mid = [(0, 5), (10, 5)]
    end = [(0, 10), (10, 10)]
    left = [(0, 0), (0, 10)]
    right = [(10, 0), (10, 10)]
    stem = [(5, 0), (5, 10)]
    apex = [(0, 10), (5, 0), (10, 10)]
    cross = [(0, 0), (10, 10)]
    back = [(0, 10), (10, 0)]
    yield 'Α', 1.16, [apex, [(2, 6), (8, 6)]], [apex, [(1, 7), (5, 5.8), (9, 7)]]
    yield 'Β', .80, [left, [(0, 0), (6, 0), (9, 1), (9, 3), (6, 5), (0, 5)],
                     [(6, 5), (10, 6.5), (10, 8.5), (7, 10), (0, 10)]], None
    yield 'Γ', .80, [left, top], [left, [(0, 0), (10, 0), (10, 1.6)]]
    yield 'Δ', 1.16, [apex, end], None
    yield 'Ε', 1., [lunar, [(0, 5), (9, 5)]], [left, top, mid, end]
    yield 'Ζ', 1., [top, back, end], None
    yield 'Η', 1., [left, right, mid], [left, right, [(0, 4), (10, 4)]]
    yield 'Θ', 1., [ring, mid], [ring, [(3, 5), (7, 5)]]
    yield 'Ι', .43, [stem], [stem, top, end]
    yield 'Κ', 1., [left, [(0, 5.5), (10, 0)], [(2, 4.5), (10, 10)]], None
    yield 'Λ', 1.16, [apex], [[(0, 10), (4, 0), (6, 5), (10, 10)]]
    yield 'Μ', 1.16, [left, right, [(0, 0), (5, 7), (10, 0)]], [
        [(0, 10), (1, 0), (5, 9.6), (9, 0), (10, 10)]]
    yield 'Ν', 1., [left, right, cross], None
    yield 'Ξ', 1., [top, mid, end], [top, [(1.6, 5), (8.4, 5)], end]
    yield 'Ο', 1., [ring], [arc(5, 5, 5, 4.75)]
    yield 'Π', 1., [top, left, right], [top, [(1.5, 0), (.7, 10)], [(8.5, 0), (9, 10)]]
    yield 'Ρ', .80, [left, [(0, 0), (6.4, 0), (9.7, 1.2), (10, 3), (8, 4.8), (0, 5.5)]], [
        left, arc(4.5, 2.5, 5.5, 2.55)]
    yield 'Σ', 1., [lunar], [top, [(0, 0), (6, 5), (0, 10)], end]
    yield 'Τ', 1., [top, stem], None
    yield 'Υ', .80, [[(0, 0), (5, 4.5), (10, 0)], [(5, 4.5), (5, 10)]], [
        arc(5, 0, 5, 4, 0, 180), [(5, 4), (5, 10)]]
    yield 'Φ', 1., [stem, arc(5, 4.7, 5, 3.0)], [stem, arc(5, 5, 5, 3.65)]
    yield 'Χ', 1.16, [cross, back], [[(0, 0), (4.8, 5.8), (10, 10)], back]
    yield 'Ψ', 1., [stem, arc(5, .5, 5, 5.7, 0, 180)], [
        stem, [(0, 1), (.75, 5), (5, 6), (9.25, 5), (10, 1)]]
    yield 'Ω', 1.76, [arc(2.55, 4.2, 2.55, 5.6, 224, -8),
                       arc(7.45, 4.2, 2.55, 5.6, 188, -44), [(5, 0), (5, 6)]], None
    yield 'Ω', 1.16, [arc(5, 4.7, 4.9, 4.95, 127, 413),
                       [(0, 10), (3, 10), (2, 8.5)], [(10, 10), (7, 10), (8, 8.5)]], None


def _shape(paths, ratio, radius):
    h = 144
    w = round(h*ratio)
    a = np.zeros((h, w), np.uint8)
    r = round(radius*h)
    xy = [np.rint(np.asarray(p)*[(w-1-2*r)/10, (h-1-2*r)/10] + r).astype(np.int32)
          for p in paths]
    cv2.polylines(a, xy, False, 255, 2*r, cv2.LINE_AA)
    hard = a.astype(np.float32) / 255
    soft = cv2.GaussianBlur(hard, (0, 0), .037*h, borderType=cv2.BORDER_CONSTANT)
    u = ((np.arange(_SIZE, dtype=np.float32)+.5)/_SIZE-.5)*_SPAN+.5
    x, y = np.meshgrid(u*w-.5, u*h-.5)
    return hard, cv2.remap(soft, x, y, cv2.INTER_LINEAR).ravel()


@lru_cache(maxsize=1)
def _bank():
    groups = {}
    for ch, ratio, paths, alt in _forms():
        for form, radius in [(paths, .102), (alt or paths, .075)]:
            groups.setdefault(ratio, []).append((ch, *_shape(form, ratio, radius)))
    bank = []
    for ratio, entries in groups.items():
        chars, hard, soft = zip(*entries)
        t = np.stack(soft)
        bank.append((ratio, chars, hard, t.T.copy(), (t*t).T.copy(), t.sum(1)))
    return bank


@lru_cache(maxsize=1)
def _poses():
    # Coordinates in the rectified writing line. Lean > 0 moves tops to the right.
    poses = np.array(list(product([0, -.10, .10], [0, -.10, .10], [1, .85, 1.17],
                                  [1, .89, 1.125], [0, .17, -.17])), np.float32)
    dx, dy, sx, sy, lean = poses.T[:, :, None]
    u = ((np.arange(_SIZE, dtype=np.float32)+.5)/_SIZE-.5)*_SPAN
    xx, yy = (v.reshape(1, -1) for v in np.meshgrid(u, u))
    penalty = (1.15*(dx**2 + dy**2) + .45*np.log(sx)**2 +
               .75*np.log(sy)**2 + .38*lean**2)
    return poses, sx*xx, dx-lean*sy*yy, dy+sy*yy, penalty


def _local(gray, mask, x, y, w, h):
    """Validity-aware blur in a bounded ROI, including at a fragment edge."""
    margin = int(math.ceil(1.6*max(h, w)))+4
    x0, y0 = max(0, int(x)-margin), max(0, int(y)-margin)
    sl = np.s_[y0:int(y)+margin+1, x0:int(x)+margin+1]
    g = np.asarray(gray[sl], dtype=np.float32)
    m = mask[sl] & np.isfinite(g)
    field = np.sqrt(np.clip(np.where(m, g, 0), 0, .85))
    sigma = max(.6, .029*h)
    smooth = lambda a: cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    valid = smooth(m.astype(np.float32))
    field = smooth(field)/np.maximum(valid, 1e-5)
    return field, valid, x-x0, y-y0, m, x0, y0



def _matches(field, valid, x, y, w, h, c, s):
    poses, u, vx, vy, cost = _poses()
    best = {}
    for ratio, chars, hard, t, t2, area in _bank():
        # Retain the locator's actual size. Shrink uncertain widths toward a
        # broad geometric prior, with a penalty bounded for off-size writing.
        logdiff = math.log(w/h/ratio)
        width = w*math.exp(-.42*max(-1., min(1., logdiff)))
        prior = min(.32, .38*logdiff**2)
        px = x + (c*width)*u + h*(c*vx - s*vy)
        py = y + (s*width)*u + h*(s*vx + c*vy)
        g = cv2.remap(field, px, py, cv2.INTER_LINEAR)
        v = cv2.remap(valid, px, py, cv2.INTER_LINEAR)
        gv = v*g
        n = np.maximum(v.sum(1, keepdims=True), 1.)
        mean = gv.sum(1, keepdims=True)/n
        var = np.maximum((gv*g).sum(1, keepdims=True) - n*mean**2, 0)
        ink = v @ t
        response = gv @ t
        cov = response - mean*ink
        spread = np.maximum((v @ t2) - ink**2/n, 0)
        corr = cov / np.sqrt((spread + .001*n)*(var+.065**2*n))
        support = response / np.maximum(ink, .01)
        cover = np.minimum(ink/area, n/(_SIZE*_SIZE))
        # Soft per-stroke average plus correlation against the surrounding gaps.
        # The common window weights background samples as well as positive ones.
        score = (.84*corr + .16*(support-1/3) - cost - prior
                 - .36*np.maximum(.96-cover, 0))
        # Discourage isolated lucky alignments without averaging categories.
        stable = np.partition(score, -8, axis=0)[-8:].mean(axis=0)
        indexes = score.argmax(axis=0)
        for i, (ch, k) in enumerate(zip(chars, indexes)):
            value = float(.5*(score[k, i]+stable[i]))
            if ch in best and best[ch][0] >= value:
                continue
            dx, dy, sx, sy, lean = map(float, poses[k])
            pose = (x+h*(c*dx-s*dy), y+h*(s*dx+c*dy), width*sx, h*sy, lean)
            best[ch] = value, hard[i], pose, float(cover[k, i]), float(var[k, 0]/n[k, 0])
    return sorted(best.items(), key=lambda item: -item[1][0])


def _project(a, b, c, s, mask):
    """Rasterize two hypotheses into one rectangle clipped to the input."""
    bounds = []
    for _, _, (x, y, w, h, lean), *_ in (a, b):
        ex = .5*(abs(c)*w+abs(s+lean*c)*h)
        ey = .5*(abs(s)*w+abs(c-lean*s)*h)
        bounds.append((x-ex, y-ey, x+ex, y+ey))
    x0, y0 = np.maximum(np.floor(np.min(bounds, axis=0)[:2]).astype(int)-1, 0)
    x1, y1 = np.minimum(np.ceil(np.max(bounds, axis=0)[2:]).astype(int)+2, mask.shape[::-1])
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)

    def raster(shape, pose):
        x, y, w, h, lean = pose
        u = c*(xx-x)+s*(yy-y)
        v = c*(yy-y)-s*(xx-x)
        px = ((u+lean*v)/w+.5)*shape.shape[1]-.5
        py = (v/h+.5)*shape.shape[0]-.5
        return cv2.remap(shape, px, py, cv2.INTER_LINEAR) >= .5

    return (int(x0), int(y0), raster(a[1], a[2]), raster(b[1], b[2]),
            mask[y0:y1, x0:x1])


def _key(target, rival, mask, h):
    """One compact, geometrically chosen disk. No measured grey levels used."""
    unique = target & ~rival & mask
    empty = np.zeros_like(mask)
    r = max(1, int(round(h*.078)))
    if not unique.any() or not rival.any() or not target.any():
        return empty

    def depth(m):
        return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)

    core = depth(np.pad(unique, 1))[1:-1, 1:-1]
    separation = depth(~rival)
    merit = np.minimum(core, 1.6*r) + .32*np.minimum(separation, 3*r)
    usable = (core >= max(1.5, .65*r)) & (separation >= r)
    if not usable.any():
        return empty
    iy, ix = np.unravel_index(np.where(usable, merit, -1).argmax(), merit.shape)
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    disk = ((xx-ix)**2+(yy-iy)**2 <= r**2) & unique
    _, components = cv2.connectedComponents(disk.astype(np.uint8), connectivity=8)
    disk = components == components[iy, ix]
    if disk.sum() < max(5, .70*math.pi*r**2):
        return empty
    return disk


def rank(gray, mask, centers):
    """Return eight unique choices per center, highest score first.

    Input gray must be the fragment percentile raised to the fourth power.
    x0, y0 are zero-based; all four boolean masks share this origin.
    A blank field can still yield geometric candidates but has zero confidence.
    """
    gray = np.asarray(gray)
    mask = np.asarray(mask, dtype=bool)
    if gray.ndim != 2 or gray.shape != mask.shape or not gray.size:
        raise ValueError("gray and mask must be equally sized, nonempty 2D arrays")
    results = []
    for d in centers:
        x, y, w, h = (float(d[k]) for k in ('x', 'y', 'w', 'h'))
        theta = math.radians(float(d.get('angle', 0.)))
        if not (0 <= x < gray.shape[1] and 0 <= y < gray.shape[0] and
                w > 0 and h > 0 and math.isfinite(w+h+theta)):
            raise ValueError("center out of bounds or invalid size/angle")
        c, s = math.cos(theta), math.sin(theta)
        field, valid, cx, cy, m, ox, oy = _local(gray, mask, x, y, w, h)
        top = _matches(field, valid, cx, cy, w, h, c, s)[:8]
        a, b = top[0][1], top[1][1]
        x0, y0, first, second, seen = _project(a, b, c, s, m)
        enough = min(a[3], b[3]) >= .55 and min(a[4], b[4]) >= .0009
        if enough:
            plus = _key(first, second, seen, h)
            minus = _key(second, first, seen, h)
            confidence = (a[0]-b[0])*min(a[3], b[3])*min(1., max(0., a[0]/.45))
        else:
            plus, minus = np.zeros_like(seen), np.zeros_like(seen)
            confidence = 0.
        results.append(dict(choices=''.join(ch for ch, _ in top),
                            scores=[v[0] for ch, v in top], x0=x0+ox, y0=y0+oy,
                            first=first, second=second, plus=plus, minus=minus,
                            confidence=float(confidence)))
    return results

