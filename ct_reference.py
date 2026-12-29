"""Optional local PyTorch reference for flattened 18-layer EduceLab inputs.

The planner and merger work without this module. Example detector and training
routines are adapted from this project's existing detector and paired-loss code.
There is no implicit download. Use trusted local state dictionaries only.
"""
import sys
from pathlib import Path
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from contextlib import nullcontext
from copy import deepcopy
import argparse
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def paper_grid(mask, hw):
    """Use >=61 of 64 native pixels, or a supplied binary cell grid."""
    h, w = hw
    m = np.asarray(mask)
    if not np.isfinite(m).all() or m.ndim != 2:
        raise ValueError("Mask must be a finite 2-D array.")
    if m.shape == (h, w):
        out = m > 0
    elif m.shape[0] // 8 == h and m.shape[1] // 8 == w:
        out = (m[:8*h, :8*w] > 0).reshape(h, 8, w, 8).sum((1, 3)) >= 61
    else:
        raise ValueError("Mask and scan must share their origin and shape.")
    if not out.any():
        raise ValueError("Empty valid region.")
    return out



CL = torch.channels_last
CL3 = torch.channels_last_3d


def layer3(i, o, k, stride):
    return nn.Sequential(nn.Conv3d(i, o, k, stride, k//2, bias=False),
                         nn.BatchNorm3d(o), nn.SiLU())


def layer2(i, o, k):
    return nn.Sequential(nn.Conv2d(i, o, k, 1, k//2, bias=False),
                         nn.BatchNorm2d(o), nn.SiLU())


class Block(nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(32), nn.SiLU(),
                                  nn.Dropout2d(dropout) if dropout else nn.Identity(),
                                  nn.Conv2d(32, 32, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(32))

    def forward(self, x):
        return F.silu(self.conv(x) + x)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.mid = Block()
        self.d = nn.Sequential(Block(.07), Block())
        self.out = nn.Sequential(layer2(32, 24, 3), nn.Conv2d(24, 1, 1))

    def forward(self, x):
        return self.out(self.d(self.mid(x))).float().squeeze(1)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        halve = (1, 2, 2)
        self.voxel = nn.Sequential(layer3(1, 16, 5, halve), layer3(16, 24, 3, halve),
                                   layer3(24, 24, 3, 1), layer3(24, 40, 3, halve),
                                   layer3(40, 48, 3, 1))
        self.stem = layer2(96, 32, 1)
        self.tail = Head()

    def layout(self):
        self.voxel.to(memory_format=CL3)
        self.stem.to(memory_format=CL)
        self.tail.to(memory_format=CL)
        return self

    def forward(self, x):
        v = x.permute(0, 3, 1, 2).unsqueeze(1).contiguous(memory_format=CL3)
        v = self.voxel(v)
        x = torch.cat((v.amax(2), v.mean(2)), dim=1).contiguous(memory_format=CL)
        return self.tail(self.stem(x))


def autocast(device):
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def prepare(ct, paper, device):
    if len(ct.shape) != 3 or ct.shape[0] != 18 or ct.dtype != np.uint16:
        raise ValueError("Expected uint16 [18,Y,X].")
    h, w = ct.shape[1]//8, ct.shape[2]//8
    m = paper_grid(paper, (h, w))
    kind = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    x = torch.empty((8*h, 8*w, 18), dtype=kind, device=device)
    for y in range(0, 8*h, 256):
        block = ct[:, y:min(y+256, 8*h), :8*w].astype("f4")
        a = ((block - 24500.) / 9000.).transpose(1, 2, 0)
        x[y:y+256].copy_(torch.from_numpy(np.ascontiguousarray(a.astype("f2"))))
    return x, m


def transform(a, mode, undo=False):
    if not undo and mode & 1:
        a = a.transpose(1, 2)
    if mode & 2:
        a = a.flip(1)
    if mode & 4:
        a = a.flip(2)
    if undo and mode & 1:
        a = a.transpose(1, 2)
    return a


def corner(rng, loc, shape, n):
    y, x = loc[rng.integers(0, len(loc))]
    return int(np.clip(y-n//2, 0, shape[0]-n)), int(np.clip(x-n//2, 0, shape[1]-n))


def training_sheet(ct, paper, ink, device, skip=0):
    if skip < 0 or skip % 8 or ink.ndim != 2:
        raise ValueError("Use nonnegative multiples of 8 and native reference masks.")
    x, m = prepare(ct, paper, device)
    h, w = m.shape
    if (ink.shape[0]//8, ink.shape[1]//8) != m.shape:
        raise ValueError("Native reference shape mismatch.")
    labels = (ink[:h*8, :w*8] > 0).reshape(h, 8, w, 8).mean((1, 3))
    m = m[skip//8:]
    if min(m.shape) < 32 or not m.any():
        raise ValueError("No valid 256-pixel fitting region.")
    data = np.stack((labels[skip//8:], m), axis=-1).astype("f4")
    # Free storage for omitted rows before moving to the next input.
    return x[skip:].clone() if skip else x, torch.tensor(data, device=device), np.argwhere(m)


def batch(sheets, rng):
    xx, yy = [], []
    for _ in range(8):
        x, y, loc = sheets[rng.integers(0, len(sheets))]
        z = 1 if rng.random() >= .7 else int(rng.integers(0, 2))*2
        a, b = corner(rng, loc, y.shape, 32)
        mode = int(rng.integers(0, 8))
        xx.append(transform(x[None, a*8:a*8+256, b*8:b*8+256, z:z+16], mode)[0])
        yy.append(transform(y[None, a:a+32, b:b+32], mode)[0])
    x = torch.stack(xx)
    y = torch.stack(yy)
    def noise():
        return torch.randn((8, 1, 1, 1), device=x.device, dtype=x.dtype)
    x = x*(1+.09*noise()) + .09*noise()
    if rng.random() < .4:
        x = x + torch.randn_like(x)*.018
    return x, y[..., 0], y[..., 1]



def quad(a):
    return F.avg_pool2d(a.unsqueeze(1).float(),4,4).flatten(1)

@torch.no_grad()
def matching(x):
    # Four shoulder slices for each square, irrespective of absolute slab origin.
    x=torch.cat((x[...,:2],x[...,-2:]),-1).permute(0,3,1,2).float()
    def pool32(u):
        return F.avg_pool2d(u.mean(1,keepdim=True),32,32).flatten(1)
    a=pool32(x)
    sd=(pool32(x*x)-a.square()).clamp_min(1e-7).sqrt()
    g=F.pad(x,(1,1,1,1),mode="replicate")
    u=g[:,:,1:-1,2:]-g[:,:,1:-1,:-2]
    v=g[:,:,2:,1:-1]-g[:,:,:-2,1:-1]
    xx,xy,yy=pool32(u*u),pool32(u*v),pool32(v*v)
    den=xx+yy+1e-6
    cosine=(xx-yy)/den
    sine=2*xy/den
    def sq(q,scale):
        return ((q[:,None,:]-q[:,:,None])/scale)**2
    delta=sq(a,.22)+sq(sd,.17)+sq(cosine,.18)+sq(sine,.18)
    return .02+.98*torch.exp(-.5*delta)

def additional(logits,ink,mask,x,method):
    valid=quad(mask)>=.999
    q=quad(ink)
    positive=valid&(q>=.8)
    negative=valid&(q<=.05)
    pair=(positive[:,:,None]&negative[:,None,:]).float()
    weights=pair*matching(x)if method=='fiber'else pair
    mass=weights.sum((1,2))
    z=quad(logits)
    penalty=F.softplus(.35-(z[:,:,None]-z[:,None,:]))
    cost=((weights*penalty).sum((1,2))/mass.clamp_min(.001)).sum()/(mass>.0).float().sum().clamp_min(1.)
    return .20*cost,torch.stack([pair.sum(),(mass>0).float().sum(),weights.sum()])


def fit(sources, seed, steps, device="cpu", pause=lambda: None, family="baseline"):
    """sources is an iterable of (CT, paper, ink, skip_rows)."""
    if steps < 1:
        raise ValueError("steps must be positive.")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sheets = [training_sheet(ct, paper, ink, device, skip) for ct, paper, ink, skip in sources]
    if not sheets:
        raise ValueError("At least one training source is required.")
    model = Detector().to(device).layout().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.01,
                            fused=torch.device(device).type == "cuda")
    ema = deepcopy(model).requires_grad_(False).eval()
    def floats(net):
        return [v for v in net.state_dict().values() if v.dtype == torch.float32]
    current, mean = floats(model), floats(ema)
    for step in range(1, steps+1):
        t = step/steps
        mult = .12+11*t if t < .08 else .06+.47*(1+math.cos((t-.08)/.92*math.pi))
        opt.param_groups[0]["lr"] = .0018*mult
        opt.zero_grad(set_to_none=True)
        x, ink, mask = batch(sheets, rng)
        with autocast(device):
            logits = model(x)
            p = logits.sigmoid()
            ce = F.binary_cross_entropy_with_logits(logits, .01+.98*ink, reduction="none")
            dice = 1-(2*(p*ink*mask).sum()+1)/(((p+ink)*mask).sum()+1)
            loss = (ce*mask).sum()/mask.sum().clamp_min(1)+.25*dice
        if family not in {"baseline", "local", "fiber"}:
            raise ValueError("unknown loss family")
        if family != "baseline":
            loss = loss + additional(logits, ink, mask, x, family)[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., foreach=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(mean, current, max(1/(1+step), .022))
        pause()
        if step % 300 == 0 or step == steps:
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Training failed to converge.")
            print("Step", step, "last minibatch", round(value, 5), flush=True)
    return ema



def load_model(path, device):
    model = Detector().to(device).layout()
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.eval()




def ct_predictor(ct, models, side=128):
    """Return a CPU callback with the manuscript's input and orientation order."""
    if ct.ndim != 3 or ct.shape[0] != 18 or ct.dtype != np.uint16:
        raise ValueError("required CT input is uint16, depth by row by column, 18 layers")
    nets = list(models)
    if not nets or any(net.training for net in nets):
        raise ValueError("expected at least one model in evaluation mode")

    @torch.inference_mode()
    def predict(r, c, support=None):
        x = ct[1:17, 8*r:8*(r+side), 8*c:8*(c+side)].astype("f4")
        if x.shape != (16, 8*side, 8*side):
            raise ValueError("incomplete input")
        if support is not None and not support.all():
            from padded_grid import neutral
            x = neutral(x, support)
        arr = np.ascontiguousarray(((x-24500.)/9000.).transpose(1, 2, 0).astype("f2"))
        tile = torch.from_numpy(arr).unsqueeze(0).float()
        result = np.empty((len(nets), 4, side, side), "f4")
        for k in range(4):
            v = transform(tile, k)
            for j, net in enumerate(nets):
                result[j, k] = transform(net(v), k, True).sigmoid().cpu().numpy()[0]
        return result
    return predict


def _load(path):
    from field_io import read_array
    if str(path).lower().endswith(".npy"):
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(a, np.ndarray) or a.dtype.kind not in "bufi":
            raise ValueError("expected an unpickled numerical array")
        return a
    return read_array(path)


def main():
    import scroll_extend as sw
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="action", required=True)
    train = cmds.add_parser("fit")
    train.add_argument("--source", nargs=4, action="append", metavar=("CT", "PAPER", "INK", "SKIP"), required=True)
    train.add_argument("--family", choices=["baseline", "local", "fiber"], default="baseline")
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--steps", type=int, required=True)
    train.add_argument("--out", type=Path, required=True)
    predict = cmds.add_parser("infer")
    for key in ("ct", "paper", "eligible", "original", "prior", "out"):
        predict.add_argument("--"+key, type=Path, required=key in ("ct", "paper", "out"))
    predict.add_argument("--weights", type=Path, nargs="+", required=True)
    predict.add_argument("--mode", choices=["complete", "border", "compact"], default="complete")
    predict.add_argument("--limit", type=int)
    predict.add_argument("--percent", type=int, default=100)
    predict.add_argument("--format", choices=["npy", "zarr"], default="npy")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.action == "fit":
        examples = [(_load(c), _load(m), _load(i), int(s)) for c, m, i, s in a.source]
        model = fit(examples, a.seed, a.steps, family=a.family)
        with a.out.open("xb") as f:
            torch.save(model.state_dict(), f)
    else:
        ct = _load(a.ct)
        support = paper_grid(_load(a.paper), (ct.shape[1]//8, ct.shape[2]//8))
        valid = _load(a.eligible) if a.eligible else support
        prior = _load(a.prior) if a.prior else None
        b = _load(a.original) if a.original else None
        models = [load_model(f, "cpu") for f in a.weights]
        callback = ct_predictor(ct, models)
        opts = dict(original=b, prior=prior)
        if a.mode == "border":
            import border
            result = border.run(support, valid, callback, **opts, count=a.limit, percent=a.percent)
        elif a.mode == "compact":
            import compact
            if a.limit is not None:
                p.error("compact mode takes --percent only")
            result = compact.run(support, valid, callback, **opts, percent=a.percent)
        else:
            if a.percent != 100:
                p.error("complete mode takes --limit only")
            result = sw.run(support, valid, callback, **opts, limit=a.limit)
        a0, cut, old, more = result
        sw.save(a.out, a0, cut, a.format, old, more)


if __name__ == "__main__":
    main()
