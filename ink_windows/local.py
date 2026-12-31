"""Local character proposals from continuous CT scores. No I/O or fitted state."""
import cv2
import numpy as np

_STEP = 5
_ANGLES = (0, -6, 6, -12, 12)
_HEIGHTS = (17, 15, 21)
_WIDTHS = (17, 21, 13, 25, 9, 29)


def _mean(a, w, h):
    return cv2.boxFilter(a, -1, (w, h), normalize=True, borderType=cv2.BORDER_CONSTANT)


def _pair(a, delta, axis):
    """Mean and absolute imbalance of two flanks, neutral outside the paper."""
    l, r = np.zeros_like(a), np.zeros_like(a)
    if axis == 1:
        l[:, delta:] = a[:, :-delta]
        r[:, :-delta] = a[:, delta:]
    else:
        l[delta:] = a[:-delta]
        r[:-delta] = a[delta:]
    return (l + r) * 0.5, np.abs(l - r)


def _pool(g, mask):
    h, w = mask.shape
    after = ((0, -h % _STEP), (0, -w % _STEP))
    a = np.pad(mask.astype(np.float32), after)
    b = np.pad(np.where(mask, np.clip(g, 0., 1.), 0.).astype(np.float32), after)
    dst = (a.shape[1] // _STEP, a.shape[0] // _STEP)
    m = cv2.resize(a, dst, interpolation=cv2.INTER_AREA)
    q = cv2.resize(.65 * np.sqrt(b) + .35 * b, dst, interpolation=cv2.INTER_AREA)
    def smooth(f):
        return cv2.GaussianBlur(f, (0, 0), 14, borderType=cv2.BORDER_CONSTANT)
    den = np.maximum(.025, smooth(m))
    mu = smooth(q) / den
    std = np.sqrt(np.maximum(0, smooth(q*q / np.maximum(.01,m))/den - mu*mu))
    # Sublinear global evidence retains pale strokes. The local residual is
    # centred before masking, so a torn edge cannot masquerade as a white gap.
    u = .74 * (q - m*mu) / (.14 + std) + .26 * (q - .2867*m) / .415
    return u, m


def _axis_score(u, m):
    """Rectangular stroke groups, local y-row and bilateral x/y quiet flanks."""
    best = np.full(u.shape, -np.inf, np.float32)
    bw = np.zeros(u.shape, np.float32)
    bh = np.zeros(u.shape, np.float32)
    row_near = _mean(u, 69, 13)
    row_sides = _mean(u, 69, 7)
    for h in _HEIGHTS:
        gap, rimb = _pair(row_sides, h//2+5, 0)
        adj, _ = _pair(row_near, h+11, 0)
        row = 1.10*(row_near - gap) + .30*(adj - gap) - .10*rimb
        side = _mean(u, 3, h)
        ridge = _mean(u, 5, h)
        arc = cv2.dilate(_mean(u, 3, 3),np.ones((h-2,1),np.uint8))
        arc = np.tanh(arc*1.4)
        arc_edge = _mean(arc, 3, 1)
        for w in _WIDTHS:
            area = _mean(m, w, h)
            agap, ai = _pair(arc_edge, w//2+2, 1)
            cover = _mean(arc,w,1)
            body = _mean(u, w, h)
            xgap, xi = _pair(side, w//2+2, 1)
            xink, xb = _pair(ridge, w//2-2, 1)
            ystrip = _mean(u, w, 5)
            ygap, yi = _pair(ystrip, h//2+3, 0)
            yink, yb = _pair(ystrip, h//2-2, 0)
            tone = .52*body + .34*(body-xgap) + .23*(xink-xgap)
            tone += .24*(body-ygap) + .12*(yink-ygap)
            tone -= .14*xi + .09*xb + .09*yi + .06*yb
            tone += .38*(cover-agap) - .07*ai
            score = 1.35*row + tone * ((w*h)/324.)**.44
            score -= .31*((w-18)/10.6)**2 + .11*((h-17)/4.4)**2
            score -= .50*(1-area) + 1.1*np.maximum(0.,.65-area)
            take = score > best
            best[take], bw[take], bh[take] = score[take], w*_STEP, h*_STEP
    return best, bw, bh


def _proposals(g, mask):
    u, m = _pool(g, mask)
    h, w = u.shape
    ans = np.zeros((h, w, 4), np.float32)
    ans[:,:,0] = -np.inf
    for angle in _ANGLES:
        center = ((w-1)/2., (h-1)/2.)
        mat = cv2.getRotationMatrix2D(center, angle, 1.)
        a,b = np.abs(mat[0,:2])
        rw, rh = int(np.ceil(a*w + b*h)), int(np.ceil(b*w + a*h))
        mat[:,2] += ((rw-w)/2., (rh-h)/2.)
        def forward(z):
            return cv2.warpAffine(z, mat, (rw,rh), flags=cv2.INTER_LINEAR)
        score, width, height = _axis_score(forward(u), forward(m))
        def back(z, mode):
            return cv2.warpAffine(z,mat,(w,h), flags=mode|cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
        score = .49*score + .51*cv2.GaussianBlur(score,(0,0),2.6,sigmaY=1.6)
        rank = back(score,cv2.INTER_LINEAR) - .055*(angle/10.)**2
        update = rank > ans[:,:,0]
        ans[update,0] = rank[update]
        ans[update,1] = back(width,cv2.INTER_NEAREST)[update]
        ans[update,2] = back(height,cv2.INTER_NEAREST)[update]
        ans[update,3] = angle
    yy,xx = np.indices((h,w))
    yy = np.minimum(yy*_STEP + _STEP//2, mask.shape[0]-1)
    xx = np.minimum(xx*_STEP + _STEP//2, mask.shape[1]-1)
    good = mask[yy,xx]
    # A small surviving island can miss the sample centres. Keep its closest
    # valid cell within each partly valid 5 by 5 tile, never a point in a tear.
    by, bx = np.nonzero((m > 0) & ~good)
    if by.size:
        oy, ox = np.indices((_STEP, _STEP))
        d2 = (oy-_STEP//2)**2 + (ox-_STEP//2)**2
        for idx in np.argsort(d2.ravel(), kind="stable"):
            ty = by*_STEP + int(oy.ravel()[idx])
            tx = bx*_STEP + int(ox.ravel()[idx])
            inside = (ty<mask.shape[0]) & (tx<mask.shape[1]) & ~good[by,bx]
            cy, cx = by[inside], bx[inside]
            iy, ix = ty[inside], tx[inside]
            valid = mask[iy,ix]
            yy[cy[valid],cx[valid]] = iy[valid]
            xx[cy[valid],cx[valid]] = ix[valid]
            good[cy[valid],cx[valid]] = True
    return ans[good], xx[good], yy[good]


def _select(props, x, y, budget):
    """Greedy anisotropic suppression. Scores are monotonically non-increasing."""
    if not len(props):
        return []
    raw, w, h, angles = props.T
    q25,q50,q90 = np.percentile(raw,(25,50,90))
    rank = (raw-q50) / max(.2, q90-q25)
    hits = []
    for _ in range(budget):
        i = int(np.argmax(rank))
        if not np.isfinite(rank[i]):
            break
        hits.append(dict(x=float(x[i]), y=float(y[i]), w=float(w[i]), h=float(h[i]),
                         angle=float(angles[i]), score=float(rank[i]), line=-1))
        dx,dy = x-x[i],y-y[i]
        near = (np.abs(dx)<205) & (np.abs(dy)<205)
        dx,dy = dx[near],dy[near]
        c,s = np.cos(np.deg2rad(angles[i])), np.sin(np.deg2rad(angles[i]))
        along,across = c*dx+s*dy, c*dy-s*dx
        sx = 39 + .38*(w[i]+w[near])
        sy = 87 + .33*(h[i]+h[near])
        d2 = (along/sx)**2 + (across/sy)**2
        penalty = 1.5*np.maximum(0,1-d2)**1.50 + .22*np.maximum(0,1.-d2/2.3)
        penalty += (.3*np.exp(-.5*((np.abs(along)-98)/44.)**2)
                    * (1.-np.exp(-.5*(across/15.)**2)) * np.exp(-.5*(across/67.)**2))
        penalty[dx**2+dy**2 < 48**2] = np.inf
        rank[near] -= penalty
    return hits


def detect(gray, mask, budget):
    """Return at most budget proposals in cell-centre coordinates, clockwise degrees."""
    gray, mask = np.asarray(gray), np.asarray(mask, dtype=bool)
    if gray.ndim != 2 or gray.shape != mask.shape:
        raise ValueError("gray and mask must have identical 2-D shape")
    if budget <= 0 or not np.any(mask):
        return []
    if not np.isfinite(gray[mask]).all():
        raise ValueError("finite gray scores on the valid paper required")
    props,x,y = _proposals(gray,mask)
    return _select(props, x, y, int(budget))
