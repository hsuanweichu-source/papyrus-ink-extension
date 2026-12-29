# Extend ink maps without changing prior decisions

**Hsuanwei chu · December 2026 · Vesuvius Challenge Progress Prizes**  
[Try the local demo](#try-the-local-demo) · [Methods and results](REPORT.md) · [Reproduce the comparisons](REPRODUCE.md) · [Array formats](IO.md) · [MIT software license](LICENSE)

A detector that requires a complete patch of papyrus can skip an entire window at a torn edge. This NumPy tool finds those holes, calls your detector on additional windows, and returns a separate list of cells to inspect. Every prior score and review decision stays fixed. When you need to correct the original map, compare against a fresh run before using this workflow.

![Three regions shown in order with original, dense, flexible and masked boundary predictions alongside registered infrared ink labels](results/equal-budget.png)

**Same additional inference and review counts.** Each row shows a complete study region. F1 and F2 are P.Herc.Paris. 2 fragments 47 and 143. F3 is P.Herc.Paris. 1 fragment 34. Each extension used 34 additional windows in total and selected 14,523 new cells. Original black marks were retained. The infrared labels at right were used for evaluation only. Gray indicates unscored or excluded cells. These derived comparison panels use [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084), © EduceLab / The University of Kentucky. See [data credits](DATA.md).

| Method | Extra windows | New scores | F1 hits | F2 hits | F3 hits | Ensemble hits | Single hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Next on original list | 0 | 0 | 2,563 | 779 | 852 | 4,194 | 3,801 |
| Dense complete grid | 34 | 72,608 | 3,421 | 1,527 | 651 | 5,599 | 4,819 |
| Flexible complete windows | 34 | 126,642 | 3,336 | 1,361 | 1,122 | 5,819 | 4,752 |
| Masked boundary windows | 34 | 162,937 | 3,355 | 1,320 | 1,139 | 5,814 | 4,732 |

A **hit** is one selected cell with an infrared label. F1–F3 columns use the ensemble. The denser complete grid performed best on both Paris 2 regions. The boundary method scored 36,295 more cells than flexible placement and gave five fewer pooled hits. The comparison used previously analyzed regions of two papyri. The complete-window reading experiment verified **no additional letter**. The boundary runs measured label recovery only.

## Try the local demo

Use Python 3.10+ with NumPy. From the repository root, run the following with fresh local output paths. There is no network access, CT download or model training in this example.

~~~sh
python -B border.py demo --out example --format zarr
python -B inspect_map.py example --out review.html
python -B verify_results.py
python -B verify_extension.py
~~~

Open `review.html` locally. The example uses a synthetic stripe and a fixed prior list. You can inspect the original, the extension, the additions alone and the supported fraction of the input windows. Save the HTML with your data. It contains the local review images, with no external assets or scripts. The verifier checks arithmetic on the distributed tables. It cannot independently reproduce CT scores without images and weights.

### Choose an operating point

- **Masked boundaries.** Use `border.run` when the detector can handle masked context. The geometric stop added 31 windows and scored all 164,068 missed eligible cells here. With the same 14,523 review slots as above, 5,800 carried labels. A 95% stop used 26 windows for 5,783 hits. The counts are observations on these three regions.
- **Complete inputs only.** Use `compact.run(..., percent=95)` when unsupported inputs are unacceptable. The 48-window plan reached 134,348 of 141,022 positions attainable using complete windows. Use `scroll_extend.run` for the untrimmed full plan.
- **Already scored or needs correction.** Skip extra inference if the irregular region already has scores. To compare a new whole-map selection, supply `--alternate rerun_mask.npy` to `inspect_map.py`. It reports which original calls would be removed and promoted. A historical whole-map workflow had 10,971 more hits here, but would have displaced 44,240 original selections at the same total review count.

## Connect your detector

The geometry and inference stages need no ink labels. Supply a Boolean support mask in output-cell coordinates and a Boolean eligible subset. Set excluded areas in the latter even where real CT is available for context. Your existing float32 map must contain probabilities at exactly the eligible positions reached by the original complete grid and NaN elsewhere. A separate original Boolean list can include human decisions.

~~~python
from border import run
from field_io import read_array
from scroll_extend import save

def extend_surface(predict_masked_tile):
    maps, cutoff, old, extra = run(
        read_array("support.npy"), read_array("eligible.npy"),
        predict_masked_tile, original=read_array("scores.zarr"),
        prior=read_array("reviewed.npy"), percent=95)
    save("extension", maps, cutoff, "zarr", old, extra)
~~~

The callback receives `row, col, supported_cells` for each additional tile. Use the provided mask to exclude invalid input **before** running the network. The [reference callback](ct_reference.py) sets the 8 × 8 × 16 input block of each unsupported cell to the normalization center. Fill values are artificial and can introduce discontinuities. The context fraction describes geometric support. It cannot measure confidence or identify air.

Return a float probability plane of shape (128, 128) or a stack ordered by model, aligned view, row, column. Reverse view transforms first. When original scores are supplied the callback never recomputes the original complete windows. The default grid starts at the upper left with stride 64, including terminal starts within the crop. The complete-only API also accepts custom original starts. Use [REPRODUCE.md](REPRODUCE.md) for PyTorch inference, local training, region coordinates, dataset exclusions and evaluation.

### Merge scores from a separate pipeline

To merge two existing, aligned score maps without running a model, use a Boolean prior queue if you already have one. The two scores must have the same floating dtype. Finite proposals in the old area are ignored. Use NaN for absent predictions. Omitting `--prior` computes the default original top fifth.

~~~sh
python -B scroll_extend.py merge --original original.npy --proposal proposal.npy --eligible valid.npy --prior previous.npy --format zarr --out merged
~~~

## Read the result

| Output | Meaning |
|---|---|
| scores | Original scores with additions at previously unscored eligible cells |
| old, new, eligible | Separate Boolean masks for support and analysis |
| prior | The original review list |
| added | Top fifth of new scores, rounded up, ties by row then column |
| context_fraction | Boundary mode only. Taper-weighted fraction of supported input cells in contributing windows |
| screened | Subset of added meeting the lowest score in the original top 5% |
| baseline, full, p05 | 8-bit displays for the old list, all additions and screened additions |
| summary.json | Counts and the screening cutoff |
| starts.csv | Initial and additional starts for plans or callback runs |

On every display, 0 means selected, 255 scored but unselected, and 208 unscored or excluded. A missing original leaves the screened list empty. The full and P05 maps retain every previous mark, including previous false positives. If you need to correct a previous decision, review that area separately.

The adapter supports single uncompressed local Zarr v2 arrays and NPY. See [array restrictions](IO.md). It does not open cloud URLs, compressed stores, or a multiresolution OME group directly. Supply a local aligned array, or use a callback that reads your already prepared data. Planning enumerates legal starts and is intended for local regions. Memory for inference scales with grid area times the number of detector views. For independently tiled regions, maintain the same padding, origins, and overlap rules as the source detector.

## Run the test suite

~~~sh
python -B test_extend.py
python -B test_border.py
python -B synthetic_test_io.py
python -B test_review.py
~~~

Tests use synthetic inputs. The NumPy core is independent of the optional PyTorch example. The separate cell-reflection sensitivity check requires SciPy. [Software license](LICENSE) · [Source credits and restrictions](DATA.md) · [No weights or raw CT included](REPRODUCE.md)
