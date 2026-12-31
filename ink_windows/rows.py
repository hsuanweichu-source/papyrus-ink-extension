"""Template-free geometry for CT ink maps, in cells of 25.92 micrometres.

Use detect(gray, mask, budget). Coordinates refer to zero-based cell centres.
The caller controls process priority and single-threaded numerical libraries.
No input, output, labels, random states or learned parameters are accessed here.
"""
import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)


def _peak_step(left, middle, right):
    return float(np.clip((left-right)/(2*(left+right-2*middle)-1e-12), -.5, .5))


def _period(image, paper):
    """Fit the strongest line-frequency vector after removing local DC.

    Average power in overlapping patches for broad sheets. The weak log-normal
    weight reflects the physical scale, not the letter count of the fragment.
    """
    h, w = image.shape
    nh, nw = max(1, round(h/6)), max(1, round(w/6))
    u = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    m = cv2.resize(paper, (nw, nh), interpolation=cv2.INTER_AREA)
    f = u - m*_blur(u, 10.5)/np.maximum(_blur(m, 10.5), 1e-6)
    n = 1024
    power = np.zeros((76, 151), np.float64)
    def starts(size):
        return np.rint(np.linspace(0, max(size-240, 0),
                                   max(1, 1+math.ceil((size-240)/156)))).astype(int)
    ft = np.zeros((n, n), np.float32)
    for i in starts(nh):
        for j in starts(nw):
            a = f[i:i+240, j:j+240]
            if np.sum(a*a) < 1e-7:
                continue
            ft.fill(0)
            ft[:a.shape[0], :a.shape[1]] = a
            F = cv2.dft(ft, flags=cv2.DFT_COMPLEX_OUTPUT, nonzeroRows=a.shape[0])
            b = np.concatenate((F[:76,-75:,:], F[:76,:76,:]), axis=1)
            power += np.sum(b*b, axis=2)
    fx = (np.arange(-75, 76)/(n*w/nw))[None,:]
    fy = (np.arange(76)/(n*h/nh))[:,None]
    period = 1/np.maximum(np.hypot(fx, fy), 1e-9)
    angle = abs(np.arctan2(fx, fy))
    logp = np.log(power+1e-9) - .5*(np.log(period/138)/.244)**2
    logp -= .5*(angle/np.deg2rad(40))**2
    logp[(angle>np.deg2rad(46)) | (period<87) | (period>214)] = -1e8
    row, col = np.unravel_index(logp.argmax(), logp.shape)
    if row <= 0 or col <= 0 or row>=75 or col>=150:
        return 138., 0.
    dy = _peak_step(*logp[row-1:row+2, col])
    dx = _peak_step(*logp[row, col-1:col+2])
    ky = (row+dy)/(n*h/nh)
    kx = (col-75+dx)/(n*w/nw)
    return 1/math.hypot(kx, ky), math.atan2(-kx, ky)


def _tracks(image, paper, pitch, theta):
    """Trace repeated rows using the local phase of the deskewed ink signal."""
    h,w = image.shape
    s,c = math.sin(theta),math.cos(theta)
    # Deskew in a coordinate system whose origin is the centre of the sheet.
    ulen = abs(c)*w + abs(s)*h
    vlen = abs(s)*w + abs(c)*h
    step = pitch/24
    cols,rows = math.ceil(ulen/step),math.ceil(vlen/step)
    v = (np.arange(rows, dtype=np.float32)-.5*(rows-1))*step
    u = (np.arange(cols, dtype=np.float32)-.5*(cols-1))*step
    A = np.array([[c/step, s/step, (cols-1)/2-(c*(w-1)+s*(h-1))/(2*step)],
                  [-s/step, c/step, (rows-1)/2+(s*(w-1)-c*(h-1))/(2*step)]])
    def unroll(a):
        return cv2.warpAffine(_blur(a, step*.39), A, (cols, rows),
                              flags=cv2.INTER_LINEAR)
    m = unroll(paper)
    gray = unroll(image)
    residue = gray - m*_blur(gray, 11)/np.maximum(_blur(m, 11), 1e-6)
    wave = (2*math.pi/pitch)*v[:,None]
    re, im = residue*np.cos(wave), residue*np.sin(wave)
    z = complex(re.sum(), im.sum())
    phase = math.atan2(z.imag, z.real)
    local = _blur(re, 31) + 1j*_blur(im, 31)
    covered = _blur(m, 31)
    local /= np.maximum(.18, covered)
    anchor = z/max(1., float(m.sum()))
    offset = np.angle((local+.30*anchor)*np.exp(-1j*phase))
    offset = _blur(np.clip(offset, -1.35, 1.35).astype(np.float32), 6)
    offset *= pitch/(2*math.pi)
    local_amp = np.abs(local)
    # Use a finer sampling grid for segmentation. The end points are symmetric.
    du = pitch/64
    k = math.ceil(ulen/du)
    along = (np.arange(k, dtype=np.float32)-.5*(k-1))*du
    for row in range(math.floor(-vlen/(2*pitch)-phase/(2*math.pi)),
                     math.ceil(vlen/(2*pitch)-phase/(2*math.pi))+1):
        y0 = pitch*(row+phase/(2*math.pi))
        if abs(y0) > .5*vlen+.23*pitch:
            continue
        q = int(np.clip(round(y0/step+.5*(rows-1)), 0, rows-1))
        curve = y0+np.interp(along, u, offset[q]).astype(np.float32)
        strength = np.interp(along, u, local_amp[q])
        slope = gaussian_filter1d(np.gradient(curve)/du, 11, mode='nearest')
        x = (w-1)*.5+c*along-s*curve
        y = (h-1)*.5+s*along+c*curve
        direction = theta+np.arctan(slope)
        yield x,y,direction,strength


def _smooth(z, sigma):
    return gaussian_filter1d(z, sigma, mode='nearest')


def _islands(valid, close):
    indices = np.flatnonzero(valid)
    if not len(indices):
        return
    for piece in np.split(indices, np.flatnonzero(np.diff(indices)>close+1)+1):
        yield int(piece[0]), int(piece[-1]+1)


def _gaps(strip, weight, q):
    """Low-cost vertical/slanted cuts, measured relative to local ink volume."""
    y, x = np.indices(strip.shape, dtype=np.float32)
    y -= .5*(len(strip)-1)
    ref = _smooth(q, 17)
    cut = q.copy()
    for slope in (-.32, -.16, .16, .32):
        slanted = cv2.remap(strip, x+slope*y, y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        r = _smooth((weight*slanted).sum(axis=0), 1.55)
        cut = np.minimum(cut, r+(.27*abs(slope))*(.04+ref))
    return np.clip((.72*cut+.28*q)/(.023+ref), 0, 1.8)


def _partition(start, stop, gaps):
    """Minimum-cost variable-width partition along a row, units 64 per pitch."""
    n = stop-start
    if n < 27:
        return [(start,stop)]
    # Dense cuts avoid imposing a rigid horizontal phase or requiring a valley
    # on every damaged boundary. Edge widths get a weaker prior for torn paper.
    dp = np.full(n+1, np.inf)
    back = np.zeros(n+1, np.int32)
    dp[0] = 0
    width_cost = .72*((np.arange(83)/64.-.73)/.26)**2
    edge_cost = width_cost.copy()
    edge_cost[:47] *= .32
    for right in range(16, n+1):
        lo = max(0, right-82)
        hi = right-15
        wc = edge_cost if right==n else width_cost
        span = dp[lo:hi]+wc[right-hi+1:right-lo+1][::-1]
        if lo==0:
            span[0] = edge_cost[right]
        j = int(span.argmin())
        gap_cost = 0. if right==n else 2.3*(gaps[start+right]-.54)
        dp[right] = span[j]+gap_cost
        back[right] = lo+j
    spans = []
    r = n
    while r:
        l = int(back[r])
        spans.append((start+l, start+r))
        r = l
    return spans[::-1]


def _bounds(values):
    """Robust extent of the surviving strokes inside a proposed cell."""
    sm = _smooth(values, 1.45)
    sm = np.maximum(sm-.15*np.percentile(sm, 90), 0)
    cdf = np.cumsum(sm, dtype=np.float64)
    if cdf[-1] < 1e-8:
        return 0., float(len(sm)-1)
    return np.interp([.045,.955], (cdf-.5*sm)/cdf[-1], np.arange(len(sm)))


def _row_detections(image, paper, pitch, track):
    xc,yc,ang,confidence = track
    du = pitch/64
    t = np.arange(-29,30, dtype=np.float32)[:,None]
    xx = xc[None,:]-np.sin(ang)[None,:]*(t*du)
    yy = yc[None,:]+np.cos(ang)[None,:]*(t*du)
    cover = cv2.remap(paper, xx, yy, cv2.INTER_LINEAR)
    raw = cv2.remap(image, xx, yy, cv2.INTER_LINEAR)
    weight = np.clip((29.5-abs(t))/10,0,1)
    weight /= weight.sum()
    support = (weight*cover).sum(axis=0)
    detail = .18*raw+1.50*np.maximum(raw-.44, 0.)
    q = _smooth((weight*detail).sum(axis=0), 1.55)
    if np.max(q)<.042:
        return
    gaps = _gaps(detail, weight, q)
    active = (_smooth(q, 2.7)>.039) & (support>.25)
    for start,stop in _islands(active, 29):
        if stop-start<10:
            continue
        for a,b in _partition(start, stop, gaps):
            cell = raw[:,a:b]
            m = cover[:,a:b]
            if m.mean()<.26 or np.quantile(cell,.97)<.23:
                continue
            signal = np.maximum(0,cell-.32)*np.sqrt(weight)
            l,r = _bounds(signal.sum(axis=0))
            top,bottom = _bounds(signal.sum(axis=1))
            middle = (b-a-1)*.5
            center = a+middle+np.clip(.64*((l+r)*.5-middle),-7.,7.)
            shift = np.clip(.57*((top+bottom)*.5-29),-6.5,6.5)
            j = min(int(round(center)),len(ang)-1)
            theta = float(ang[j])
            dx = (center-j)*du
            dy = shift*du
            x = float(xc[j])+dx*math.cos(theta)-dy*math.sin(theta)
            y = float(yc[j])+dx*math.sin(theta)+dy*math.cos(theta)
            if not (0<=x<=image.shape[1]-1 and 0<=y<=image.shape[0]-1 and
                    paper[round(y),round(x)]):
                continue
            bw = min(b-a, .20*(b-a)+.80*(r-l+3.1))
            bh = np.clip(.38*37+.62*(bottom-top+3.), 22, 52)
            density = min(1., float(np.mean(q[a:b]))/.255)
            peak = min(1., float(np.percentile(q[a:b],85))/.40)
            evidence = min(1., float(signal.sum())/30.)
            intact = min(1.,float(m.mean())/.87)
            coherent = min(1.,float(confidence[j])/.050)
            separation = 1-.5*(gaps[a]+gaps[min(b,len(gaps)-1)])
            score = (.24*density+.17*peak+.15*evidence+.15*intact+
                     .15*coherent+.14*np.clip(separation,0,1))
            score *= .55+.45*intact
            yield dict(x=float(x),y=float(y),h=float(bh*du),w=float(bw*du),
                       angle=math.degrees(theta),score=float(score))


def detect(gray, mask, budget):
    """Return at most min(budget, ceil(valid/15000)) ranked body centres.

    gray is float32 ink strength in [0,1], mask marks valid paper. Positive
    angles rotate clockwise with the y-axis pointing down. Row IDs start at 0.
    """
    if np.ndim(gray)!=2 or np.shape(mask)!=np.shape(gray):
        raise ValueError("gray and mask must be equally shaped two-dimensional arrays")
    valid = np.asarray(mask, dtype=bool)
    area = int(valid.sum())
    limit = min(int(budget), (area+14999)//15000)
    if limit<=0 or area<256 or min(valid.shape)<8:
        return []
    image = np.ascontiguousarray(np.where(valid, gray, 0), dtype=np.float32)
    if not np.isfinite(image).all():
        raise ValueError("gray must be finite inside the paper")
    if np.ptp(image[valid])<1e-5:
        return []
    paper = valid.astype(np.float32)
    pitch, theta = _period(image, paper)
    rows = []
    for track in _tracks(image, paper, pitch, theta):
        candidates = list(_row_detections(image,paper,pitch,track))
        if candidates:
            rows.append(candidates)
    dets = [dict(d,line=i) for i,row in enumerate(rows) for d in row]
    dets.sort(key=lambda r:(-r['score'],r['line'],r['x']))
    return dets[:limit]
