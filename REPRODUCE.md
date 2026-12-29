# Reproducing the CT coverage and ink-detection comparisons

The planner is independent of the detector. Check the aggregate counts and the synthetic example first. The CT workflow uses separately obtained, authorized local arrays. The repository includes attributed comparison figures. It excludes raw images, arrays, trained weights and reader transcripts. No command retrieves data. Use a fresh destination for each run.

## 1. Decide which result to check

| Inputs | Procedure | What can be verified |
|---|---|---|
| Standard Python library | Run `python -B verify_results.py` | Pooled counts and differences reconstructed from six summary records |
| Python 3.10+ and NumPy | Run the offline commands in [README](README.md) | Coverage, fusion, preservation of original scores and calls, and local array interchange on synthetic cases |
| Native paper masks | Steps 2 and 3 | Start locations, reachability, excluded cells and the equal-window comparison |
| CT and matching state dictionaries | Step 5 | Original and additional score fields |
| Aligned infrared labels | Step 6 | Positive cells, additional selections, and hits at matched review counts |

The core checks ran under Python 3.12.14 with NumPy 2.3.5. The optional CPU model check used Python 3.13.14, NumPy 2.5.2 and PyTorch 2.13.0. PyTorch is needed only for training or calling the example detector. The study workflow is designed for local regions. Inference uses a buffer per model and view, and training holds the input regions in memory.

## 2. Prepare three local regions

Use the registered 54-keV EduceLab-Scrolls fragment surface stacks and accompanying paper and infrared ink masks. See the [data guide](https://scrollprize.org/data) and [Parsons et al.](https://doi.org/10.48550/arXiv.2304.02084). Keep the arrays in the original orientation. The slices below use zero-based indexing, including the first position and excluding the last. Crop all three arrays identically.

| Directory | Fragment | Rows | Columns | Output cells, height × width |
|---|---|---|---|---|
| F1 | PHercParis2Fr47 | [1408,5504) | [0,6330) | 512 × 791 |
| F2 | PHercParis2Fr143 | [7296,11264) | [0,9506) | 496 × 1188 |
| F3 | PHercParis1Fr34 | [2496,6080) | [0,5249) | 448 × 656 |

In each directory place `ct.npy` (uint16, depth by row by column, layers 23 through 40 inclusive), `paper.npy` and `ink.npy` (two-dimensional native binary masks). The reference inference callback uses the central 16 layers, 24 through 39. NPY inputs contain numerical arrays without pickled objects.

Count complete, nonoverlapping 8 × 8 cells from the crop origin. Ignore incomplete boundary cells. Allow a window only if all its cells contain at least 61 paper pixels. For F3, exclude any cell touching crop-relative row intervals [651,870), [1946,2151) or [2451,2670) from scoring. The CT in these bands remains available for context. Eligibility is separate from the paper mask. Score an eligible cell as positive when at least 32 pixels carry an ink annotation.

## 3. Rebuild the geometry without reading CT or ink labels

Save the following as a separate Python script in the extracted directory and run it there. The output reports original windows, all extra windows, original coverage, full coverage, paired windows per plan, and new coverage for each paired plan.

~~~python
import numpy as np
from replay import prepare
from scroll_extend import plan
from matched_grid import paired
from patch_cover import union

for tag in ("F1", "F2", "F3"):
    native = np.load(tag + "/paper.npy", allow_pickle=False)
    support, eligible = prepare(tag, native)
    base, added = plan(support)
    old, flex, grid = paired(support)
    assert np.array_equal(base, old)
    def area(starts):
        return union(eligible.shape, starts, 128) & eligible
    fixed = area(base)
    print(tag, len(base), len(added), fixed.sum(), (fixed | area(added)).sum(),
          len(flex), (area(flex) & ~fixed).sum(), (area(grid) & ~fixed).sum())
~~~

The totals are 165, 370, 843264, 984286, 34, 126642 and 72608. Each paired plan adds 14, 8 and 12 windows. One permits every legal integer start. The other permits the stride-32 lattice and the terminal in-bounds starts. Both preserve the stride-64 baseline. The number added is the smaller of the feasible list lengths and half the original count rounded up. This differs from evaluating every legal stride-32 window from scratch.

For an optional geometry sensitivity analysis, save the two Boolean arrays `support` and `eligible` for an individual region as NPY and use `python -B grid_compare.py support.npy eligible.npy search.csv`. The bounded search is exploratory and is separate from the paired inference comparison.

## 4. Use compatible weights or train local replacements

The paired detector settings were one baseline network with seed 53807 and a separate ensemble of nine. Each member used a different combination of loss and seed. The two directions used different state dictionaries. Use only trusted PyTorch state dictionaries matching `ct_reference.Detector`. The following commands illustrate the two single-model fits. The final number in each source tuple is a count of native rows omitted from training.

~~~sh
python -B ct_reference.py fit --source F3/ct.npy F3/paper.npy F3/ink.npy 0 --steps 1800 --seed 53807 --family baseline --out from3_base.pt
python -B ct_reference.py fit --source F1/ct.npy F1/paper.npy F1/ink.npy 1216 --source F2/ct.npy F2/paper.npy F2/ink.npy 1216 --steps 2100 --seed 53807 --family baseline --out to3_base.pt
~~~

For the ensemble repeat each direction for families `baseline`, `local`, `fiber`, in that order, and seeds 17423, 31415 and 62309 within each family. Give every fit its own file name. The F3 bands excluded at scoring were available when fitting on F3. Selection of the fitting regions reflected earlier observations on these papyri.

The software supplies a CPU reference implementation. Refitting is computationally expensive and need not reproduce the original weights or exact scores across devices and arithmetic implementations. During manuscript preparation we tested one training step per loss and four views of one original window per fragment with each of the ten existing detectors. We did not repeat full training.

## 5. Predict without passing the target labels

~~~sh
python -B replay.py predict F1 F1/ct.npy F1/paper.npy F1_prediction from3_base.pt
python -B replay.py predict F2 F2/ct.npy F2/paper.npy F2_prediction from3_base.pt
python -B replay.py predict F3 F3/ct.npy F3/paper.npy F3_prediction to3_base.pt
~~~

For a nine-model prediction supply the nine positional weight paths in the order above in place of the single path. Use new output directories. The baseline and each proposal are computed separately. Shared additional starts are evaluated once per run. The output includes `eligible.npy`, `baseline.npy`, `full.npy`, `flex.npy`, `grid.npy` and `design.json`. In these files the baseline contains original probabilities. The three proposal arrays contain probabilities only on newly reached eligible cells. Other cells are NaN.

To make a display from the full proposal without reading labels, run the command below. In the resulting directory, `full.zarr` is a binary review display plus the gray unsupported class. The `scores.zarr` array contains the merged probabilities.

~~~sh
python -B scroll_extend.py merge --original F1_prediction/baseline.npy --proposal F1_prediction/full.npy --eligible F1_prediction/eligible.npy --format zarr --out display
~~~

## 6. Score the frozen outputs

~~~sh
python -B replay.py score F1_prediction F1/ink.npy
python -B replay.py score F2_prediction F2/ink.npy
python -B replay.py score F3_prediction F3/ink.npy
~~~

Each printed pair records the cell count and the number of labeled positives. Compare against the corresponding region and detector in [the six local reports](results/study_results.json). The additional lists take the highest fifth in each new area, rounded up. Equal-count lists take the smaller quota within each fragment. Ties are resolved by row then column. P05 also requires a score at least as high as the lowest score in the original top 5% of the same fragment. The comparator `old_next_p05` continues the original list for exactly that count. It requires no additional model inference.

The two main control comparisons address different questions. The paired window and review budgets gave ensemble hits of 5819 versus 5599, with opposite signs across fragments. The screened full plan versus further original review gave 2333 versus 1200 at matched list lengths only. The screen was selected after exploratory comparisons. None of these counts establishes a new letter.

## What was checked in the study

Archived predictions for 535 original and additional windows and 34 distinct comparison windows were replayed for both detector settings. The six resulting reports matched the counts supplied here. A fresh run with new weights can demonstrate the workflow but cannot establish identity with those archived predictions. The code does not call a language model or attempt to recreate reader votes. The private supplementary appendix records the reading exercises separately. The public technical note summarizes their limits.

## 7. Predict only the boundary windows from a saved baseline

Use the baseline saved by step 5. The second script takes the same CT, paper and weights. It uses no label file for prediction. Keep the original and boundary runs in separate directories.

~~~sh
python -B study_border.py predict F1 F1/ct.npy F1/paper.npy F1_prediction/baseline.npy F1_boundary from3_base.pt
python -B study_border.py score F1_boundary F1/ink.npy
~~~

Repeat for F2 with the same weights, then for F3 with the other fitting direction. For the nine-detector comparison supply all nine state dictionaries in the order used in step 5. The comparison reuses duplicate starts across the following plans.

| Output in the prediction directory | Rule |
|---|---|
| border.npy | First prefix to reach the maximum attainable area on the incomplete stride-64 lattice |
| matched.npy | Exactly 14, 8 and 12 extra stride-64 starts, respectively |
| prefix.npy | First prefix reaching at least 95% of the attainable extra area in each region |
| dense.npy | The same matched budget on the incomplete stride-32 lattice |
| eligible.npy, baseline.npy | Original eligible grid and unmodified baseline |
| design.json | Window counts and fragment name |

The score command computes two fixed quotas per region, plus an independent upper fifth for each new area. The `equal` counts are 6,964, 3,072 and 4,487. The `full_quota` counts are 13,057, 7,367 and 7,781. The `screen` field is exploratory. The block analysis uses nonoverlapping blocks of side 128 with eligible cells. It draws the same blocks for both alternatives, with replacement, 2,000 times. Precision intervals omit draws with a zero denominator. Same-row controls sample without replacement within each row in each of 9,999 trials. We used NumPy default_rng seeds 1229, 1230 and 1231 respectively, separately for each analysis. Counts are conditional on these data and fixed selections.

## 8. Use a single plan in a workflow

With a registered `paper.npy`, native `ct.npy`, an eligible grid and earlier scores, the following commands run only a geometric 95% boundary prefix, then assemble a local inspection page. Omit `--percent 95` to reach every attainable cell. To freeze a previously reviewed list instead of the default top fifth, pass `--prior reviewed.npy` (a Boolean output grid).

~~~sh
python -B ct_reference.py infer --mode border --percent 95 --ct F1/ct.npy --paper F1/paper.npy --eligible F1_prediction/eligible.npy --original F1_prediction/baseline.npy --weights from3_base.pt --format zarr --out review_95
python -B inspect_map.py review_95 --out review_95.html
~~~

To prepare an alternative that accepts complete inputs only, change `--mode border` to `--mode compact` and supply a new output directory. The compact plan prunes windows in reverse only when all newly covered eligible positions are retained. This can change scores in overlapping additions. An unmodified complete plan uses `--mode complete`. You can plan without weights or CT by supplying two aligned Boolean grids.

~~~sh
python -B border.py plan --support support.npy --eligible eligible.npy --out border_starts
python -B compact.py --support support.npy --eligible eligible.npy --percent 95 --out complete_starts
~~~

## 9. Interpret the files in results/

- [Aggregate study reports](results/study_results.json) and [equal-window counts](results/equal_windows.csv) give the original complete-window comparisons. [Matched review](results/matched_review.csv) counts further selections from the original map.
- [Geometric stops](results/stops.csv) gives both boundary prefixes and [support fractions](results/context.csv) groups new cells by their taper-weighted proportion of supported input. A value of 1 on original cells records complete input. Unknown positions remain NaN. Context values cannot measure the true receptive field or confidence.
- [Boundary comparison](results/boundary.csv), [overlap](results/parts.csv), [label shifts](results/offset.csv), [matched block draws](results/blocks.csv) and [within-row controls](results/random_rows.csv) show the fixed-cost analyses. In the boundary table, `prefix` denotes the shortened **complete** plan. In the stops table it denotes the shorter **boundary** plan. `old` is the unselected original ranking. `shift` cyclically rotates selected calls within each row by half its available positions.
- [Complete plan reduction](results/reduced.csv) compares the original sequence, overlap-only filter, and reverse deletion with or without preservation of interior coverage. [Historical comparison](results/historical.csv) uses archived scores. Exact recovery of that separate pipeline is outside this release.
- [Sensitivity checks](results/sensitivity.csv) include a 32-cell boundary lattice and a cell-reflection variant. To reproduce the latter, use `mirror_test.mirror` in place of `padded_grid.neutral` on a local input block before normalization. SciPy is required for this diagnostic only. The older pipeline and exploratory depth test are separate comparisons, not components of this prediction API.
- [Alternate merge](results/donor.csv) records the number of different true hits gained and lost using an existing registered score layer. [Context changes](results/mirror_change.csv) records changed scores and calls at fixed quotas. In sensitivity.csv, a window count of −1 means that the input is an earlier archived map with unmatched cost.
- Run `python -B verify_extension.py` to check cross-file count identities without using native images. The [technical note](REPORT.md) explains what can and cannot be inferred.
