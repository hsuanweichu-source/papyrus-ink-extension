"""Local entry point. Run python -m ink_windows --help at the repository root."""
import argparse
import base64
import csv
from html import escape
from pathlib import Path

import cv2
import numpy as np

from field_io import read_array, write_array
from . import propose, render, cut, inspect_pair, targets


def demo():
    """A tilted test chart of broken strokes. Contains no historical data."""
    y, x = np.indices((432, 540))
    rng = np.random.default_rng(257)
    paper = ((x-273)**2/269**2 + (y-215)**2/223**2 < 1) & ~((x > 404) & (y < 124))
    ink = np.zeros(paper.shape, "f4")
    for j in range(3):
        for i in range(5):
            k = 39+i*101
            t = 71+j*132+i*6
            h = int(rng.integers(26, 40))
            if (i+j) % 3 == 0:
                cv2.ellipse(ink, (k, t), (30, h), 4, 30, 327, .85, 9)
            elif (i+j) % 3 == 1:
                cv2.line(ink, (k, t-h), (k+4, t+h), .8, 8)
                cv2.line(ink, (k-34, t-h), (k+28, t-h+5), .9, 8)
            else:
                cv2.ellipse(ink, (k, t), (28, h), 4, 0, 360, .9, 9)
    noise = rng.normal(0, .13, ink.shape) + .07*np.sin((x+2*y)/5)
    a = cv2.GaussianBlur(ink, (0, 0), 1.2) + noise
    return np.where(paper, a, np.nan).astype("f4"), paper


def embedded(a, label):
    ok, data = cv2.imencode(".png", a)
    if not ok:
        raise ValueError("Failed to encode the local review image")
    return ('<img alt="' + escape(label) + '" src="data:image/png;base64,' +
            base64.b64encode(data).decode("ascii") + '">')


def export(scores, paper, path, budget=None, fmt="npy", synthetic=False):
    """Create new review artifacts. Report first and runner-up separately."""
    field, centers = propose(scores, paper, budget)
    image = render(field, paper)
    path = Path(path)
    path.mkdir()
    suffix = "." + fmt
    if synthetic:
        write_array(path/("scores"+suffix), scores)
        write_array(path/("paper"+suffix), paper)
    write_array(path/("rank_field"+suffix), field)
    flags = np.zeros(image.shape, "u1")
    panels = []
    overview = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    keys = ["id", "x", "y", "w", "h", "angle", "view", "source", "line", "score"]
    with (path/"windows.csv").open("x", encoding="utf-8", newline="") as cf, \
         (path/"requests.csv").open("x", encoding="utf-8", newline="") as rf, \
         (path/"rivals.csv").open("x", encoding="utf-8", newline="") as af:
        out = csv.DictWriter(cf, fieldnames=keys)
        task, pairout = csv.writer(rf), csv.writer(af)
        out.writeheader()
        task.writerow(["id", "side", "y", "x"])
        pairout.writerow(["id", "order", "first_cells", "second_cells", "margin_index"])
        for i, c in enumerate(centers, 1):
            out.writerow(dict(c, id=i))
            x, y = round(c["x"]), round(c["y"])
            cv2.circle(overview, (x,y), 8, (150, 50, 0), 2)
            cv2.putText(overview, str(i), (x+10, y-5), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (150, 50, 0), 2, cv2.LINE_AA)
            pair = inspect_pair(field, paper, c)
            cells = list(targets(pair))
            sizes = [len(iy) for iy, ix in cells]
            pairout.writerow([i, pair["choices"], *sizes, pair["confidence"]])
            adaptive = cut(image, c)
            overlay = cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR)
            for side, ((iy, ix), color) in enumerate(zip(cells, [(154, 80, 0),
                                                                (0, 102, 219)]), 1):
                flags[iy, ix] |= side
                task.writerows((i, side, int(j), int(k)) for j,k in zip(iy, ix))
                bit = np.zeros(image.shape, "u1")
                bit[iy, ix] = 1
                region = cut(bit, c, nearest=True, outside=0)
                outlines, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, outlines, -1, color, 2)
            panels.append(
                f'<article id="w{i}"><h2>Window {i}</h2>'
                f'<p>Centre ({c["x"]:.1f}, {c["y"]:.1f}) · body {c["w"]:.1f} × {c["h"]:.1f}'
                f' · {c["angle"]:.1f}° · view {c["view"]:.1f} cells</p>'
                '<div><figure>' + embedded(cut(image, c, False), "Fixed view") +
                '<figcaption>Fixed · 128 cells</figcaption></figure><figure>' +
                embedded(adaptive, "Oriented view") +
                '<figcaption>Oriented · size adjusted</figcaption></figure></div>'
                '<details><summary>Reveal competing shapes after a free reading</summary>' +
                f'<p><b>Blue {pair["pair"][0]}</b> · {sizes[0]} cells &nbsp; '
                f'<strong>Orange {pair["pair"][1]}</strong> · {sizes[1]} cells</p>' +
                embedded(overlay, "Disagreement target outlines on the oriented view") +
                '<p>Counts include targets outside this crop. Zero means no usable target. '
                'The two shapes are hypotheses. Neither is a transcription.</p>'
                '</details></article>')
    write_array(path/("target_flags"+suffix), flags)
    title = "Synthetic test chart" if synthetic else "CT score map"
    body = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>Character windows</title><style>
body{font:17px/1.5 system-ui;color:#202937;background:#f5f4ef;margin:3% auto;padding:0 4%;max-width:900px}
h1,h2{font-family:Georgia,serif;line-height:1.1}h1{font-size:2.3em}
article,section{margin:22px 0;padding:20px;background:white;border:1px solid #d8dbe0}
img{max-width:100%;height:auto}div{display:flex;gap:16px}figure{margin:0;min-width:0}
b,a{color:#00509a}strong{color:#9d4800}summary{cursor:pointer;color:#114f51;font-weight:600}
details{margin-top:16px;padding-top:12px;border-top:1px solid #eee}
</style><main>'''
    body += (f'<h1>{title} · {len(centers)} windows</h1><p>Read the unmarked views first. '
             'Both views use the same centre. Darker cells have higher scores. '
             'Outside paper is gray. Coordinates start at the upper left.</p><section>' +
             embedded(overview, "Numbered proposed centres") + '<p>Jump to ' +
             ' · '.join(f'<a href="#w{i}">{i}</a>' for i in range(1, len(centers)+1)) +
             '</p></section>' + ''.join(panels) + '</main></html>')
    if not centers:
        body = body.replace("Jump to ", "No usable centres found.")
    (path/"review.html").write_text(body, encoding="utf-8")
    return len(centers)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["demo", "run"])
    cli.add_argument("--scores", type=Path, help="2-D numeric .npy or raw Zarr v2 scores")
    cli.add_argument("--paper", type=Path, help="matching boolean .npy or raw Zarr v2 support")
    cli.add_argument("--limit", type=int, help="upper bound on the number of windows")
    cli.add_argument("--out", required=True, type=Path, help="fresh local directory")
    cli.add_argument("--format", choices=("npy", "zarr"), default="npy")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.mode == "demo":
        if args.scores or args.paper:
            cli.error("demo creates its own scores and paper")
        data = demo()
    else:
        if not args.scores or not args.paper:
            cli.error("run needs both --scores and --paper")
        data = read_array(args.scores), read_array(args.paper)
    count = export(*data, args.out, args.limit, args.format, args.mode == "demo")
    print(f"{count} windows. Open {args.out/'review.html'} locally.")


if __name__ == "__main__":
    main()
