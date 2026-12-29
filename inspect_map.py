"""Create a self-contained, offline review page from local extension outputs.

Run after border.py demo, ct_reference.py infer, or scroll_extend.py merge.
No images or coordinates are sent to any server. The generated page can
contain sensitive material, so keep it with your own local inputs.
"""
import argparse
import base64
import json
from pathlib import Path
import struct
import sys
import zlib
import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_io import read_array


def _png(rgb):
    """Encode a small 8-bit RGB image with standard-library PNG chunks."""
    def chunk(name, b):
        crc = zlib.crc32(name+b) & 0xffffffff
        return struct.pack(">I", len(b)) + name + b + struct.pack(">I", crc)
    h, w, channels = rgb.shape
    if channels != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected uint8 RGB")
    data = b"".join(b"\x00"+row.tobytes() for row in rgb)
    head = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b"")


def render(folder, out, alternate=None):
    folder, out = Path(folder), Path(out)
    fmt = ".npy" if (folder/"old.npy").exists() else ".zarr"

    def array(k):
        return read_array(folder/(k+fmt))

    old, new, prior, added = [array(k) for k in ("old", "new", "prior", "added")]
    if (old.ndim != 2 or any(x.dtype != np.bool_ or x.shape != old.shape
                             for x in (old, new, prior, added))
            or (old & new).any() or (prior & ~old).any() or (added & ~new).any()):
        raise ValueError("inconsistent support and selection masks")
    base = np.repeat(array("baseline")[:, :, None], 3, axis=-1)
    full = np.repeat(array("full")[:, :, None], 3, axis=-1)
    if not np.array_equal(base[old], full[old]):
        raise ValueError("original display changed")
    layer = base.copy()
    layer[new] = (225, 246, 241)
    layer[added] = (0, 122, 107)
    panels = [
        ("Original", base, "Black marks the existing review list."),
        ("Extended", full, "Original and additional selections are black."),
        ("Added area", layer, "Green marks new calls. Pale green marks other new scores."),
    ]
    if (folder/("context_fraction"+fmt)).exists():
        f = array("context_fraction")
        if f.shape != old.shape or not np.array_equal(np.isfinite(f), old | new):
            raise ValueError("context support mismatch")
        rgb = np.full_like(base, 208)
        v = np.clip(f[new, None], 0, 1)
        rgb[new] = (1-v)*np.array([213, 94, 0]) + v*np.array([0, 118, 152])
        rgb[old] = (246, 247, 249)
        panels.append(("Input support", rgb, "New cells only. Orange means less supported input, blue means more. This is geometry, not confidence."))
    report = {k: int(x.sum()) for k, x in
              (("old", old), ("new", new), ("prior", prior), ("added", added))}
    alert = ""
    if alternate is not None:
        q = read_array(alternate)
        if q.shape != old.shape or q.dtype != np.bool_:
            raise ValueError("alternative must be a co-registered Boolean selection grid")
        removed, promoted = prior & ~q, old & ~prior & q
        report.update(removed=int(removed.sum()), promoted=int(promoted.sum()))
        rgb = base.copy()
        rgb[removed] = (202, 77, 30)
        rgb[promoted] = (0, 116, 156)
        panels.append(("Alternative decisions", rgb, "Orange marks original calls removed in a separate run. Blue marks promotions on old support."))
        alert = f" Alternative on the old area removed {report['removed']:,} and promoted {report['promoted']:,}."
    figures = []
    for caption, rgb, legend in panels:
        enc = base64.b64encode(_png(rgb)).decode("ascii")
        figures.append(f'<figure><h2>{caption}</h2><img alt="{caption}" src="data:image/png;base64,{enc}"><figcaption>{legend}</figcaption></figure>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ink extension review</title><style>
body{max-width:1340px;margin:3% auto;padding:0 3%;font:17px/1.5 system-ui;color:#153343}
h1{font:600 2em Georgia;margin-bottom:.2em}h2{color:#075b60;font-size:1.24em}
main{display:grid;gap:1em;grid-template-columns:repeat(auto-fit,minmax(min(450px,100%),1fr))}
img{width:100%;image-rendering:pixelated;border:1px solid #ccd7dc}figure{margin:0}figcaption{font-size:.92em}
</style><h1>Ink extension review</h1>"""
    html += (f"<p>{report['new']:,} new scores and {report['added']:,} new calls. "
             f"All {report['prior']:,} previous selections preserved. Gray marks unscored or excluded cells."
             f"{alert}</p><main>" + "".join(figures) + "</main></html>")
    with out.open("x", encoding="utf-8") as f:
        f.write(html)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--alternate", type=Path, help="Boolean selections from a separate, co-registered run")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(render(a.folder, a.out, a.alternate), indent=2))
