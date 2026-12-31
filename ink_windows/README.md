# Character windows from flattened CT ink scores

**Hsuanwei chu · Vesuvius Challenge · December 2026**

A faint stroke can be part of a letter, a neighbour or the edge of a tear. This module locates possible letter bodies on an existing ink map. It preserves the continuous score field, shows a fixed view beside an oriented view, and identifies the specific cells where two proposed letters differ. A second detector can sample both sets of cells directly.

[Evidence and failure cases](EVIDENCE.md) · [Aggregate results](results.csv) · [Tests](test_windows.py) · [MIT software license](../LICENSE)

## Try it on a synthetic chart

Use Python 3.10+ with NumPy, SciPy and OpenCV. Run these commands at the repository root. Each output directory must be new.

```sh
python -m ink_windows demo --format zarr --out chart
python -m ink_windows run --scores chart/scores.zarr --paper chart/paper.zarr --out repeat
python -m unittest ink_windows.test_windows -v
```

Open `chart/review.html` locally. Pick a numbered window, compare the two views and record an initial reading, including the option to abstain. Expand the comparison to reveal the two shape hypotheses and their target outlines. The chart contains synthetic strokes, gaps and noise. There is no network access or model download. The page embeds its images. Keep it with the source data.

## Use your own detector

```sh
python -m ink_windows run --scores ink.npy --paper valid.npy --limit 40 --out my_windows
```

Supply a 2-D real array with higher values for stronger ink and a matching Boolean mask for the scored papyrus. Use NumPy or uncompressed Zarr v2 arrays. The reader is [field_io.py](../field_io.py). Exclude unscored cells from the mask. Begin with a flattened score field from your detector. No reference positions, infrared images, labels or text are required.

Use a grid pitch of **25.92 µm** on both axes. Resample other resolutions into this physical scale first. Coordinates are zero-based cell centres. The positive x axis runs right, y runs down, and angles are clockwise degrees. For 8 × 8 pooling with no top or left crop, native pixel centres are `8*x + 3.5` and `8*y + 3.5`. The locator expects roughly horizontal writing and enough area for several rows. Very small, irregular and sparsely written fields can yield misleading proposals. A constant field returns none.

| Output | Use |
|---|---|
| `windows.csv` | Centre, estimated body width and height, angle, square view size and source. Row indices start at zero. Local fallback has line −1. Scores order proposals within each source. |
| `rank_field` | Float32 midrank contrast on paper. Values outside the mask are zero. Retain the original scores and support mask. |
| `review.html` | Numbered overview and two unmarked views per centre. Fixed means 128 cells at the new centre. It does not reproduce the old template detector. |
| `rivals.csv` | Eight shape hypotheses in descending order, sizes of the top pair's targets and a descriptive margin index. The index is uncalibrated. |
| `requests.csv` | One row per window, side and requested cell in y,x order. Side 1 is the leading shape and side 2 the strongest alternative. A missing side provides no evidence. |
| `target_flags` | Full-size uint8 array. Bits 1 and 2 denote requests. Value 3 indicates requests from different windows on both sides. Use the CSV to recover individual pairs. |

## Ask a second detector where the letters differ

```python
import numpy as np
from field_io import read_array
from ink_windows import propose, inspect_pair, sample

scores = read_array("chart/scores.zarr")
paper = read_array("chart/paper.zarr")
field, windows = propose(scores, paper, budget=12)
if windows:
    # Replace the toy callback with a separately computed, co-registered field.
    # Sampling the input here demonstrates indexing only.
    def measure(y, x):
        return scores[y, x]

    pair = inspect_pair(field, paper, windows[0], first="Σ", second="Ο")
    for letter, values in zip(pair["pair"], sample(pair, measure)):
        ok = np.isfinite(values)
        print(letter, ok.sum(), values[ok].mean() if ok.any() else "unavailable")
```

Omit both letters to use the two highest shape scores. Supply only `first` to test a reader's hypothesis against its strongest alternative. A callback receives arrays of y and x indices and returns one real value per cell. Use NaN for unavailable measurements. The module leaves the original scores untouched. A separate model on the same CT can share errors. A target describes where to inspect for a stroke. It never adds a stroke.

## How the windows are chosen

1. Transform paper scores to `((average_rank - 0.5) / count) ** 4`, preserving ties and floating-point contrast. Estimate line pitch and orientation from spectral power. Follow the local phase of the row signal and find low-cost slanted cuts with a variable-width dynamic program.
2. Estimate body extent from surviving stroke mass. Admit up to one candidate per 15,000 paper cells, rounded up per field. Require 48 cells between centres. Fill remaining slots from local stroke groups at several scales and angles.
3. Keep a fixed side-by-side view because estimating a body from surviving ink can clip the missing part. The adaptive square spans 1.5 times the longer estimated dimension, limited to 86–246 cells, sampled at 248 × 248.
4. Fit schematic forms of 24 Greek capitals over multiple poses. Select small, separated regions unique to each rival shape on valid paper. These hypotheses are a prompt for another measurement. A correct letter can be absent from both choices.

The code provides the downstream window and measurement stage. The trained upstream detector, research images, per-character records and reading sessions are outside this distribution. The tests exercise geometry, input checks, opposing masks, callback behavior, local I/O and image decoding.
