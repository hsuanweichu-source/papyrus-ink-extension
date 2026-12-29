# Extending ink predictions on CT maps of carbonized papyri

Hsuanwei chu · Technical contribution · December 2026

## What a user gains

Given an already reviewed map of a flattened surface, the software can calculate where the detector missed otherwise eligible papyrus, request additional tiles and keep every prior score and decision. Additions can be inspected separately. The planner never sees reference labels. The tool does not segment a volume, infer a missing sheet or read Greek.

The [example and comparison plate](README.md) show the original map and three ways to spend a fixed window budget. The [local workflow](REPRODUCE.md) gives coordinates, seeds, modeling details and commands. All reported counts come from the same three development regions. This report is a software evaluation, with no claim of independent adoption.

## Data, endpoint and fitting history

Data used for this study came from **EduceLab-Scrolls**. We used 18-layer CT surface stacks, paper masks and registered infrared ink labels for PHercParis2Fr47, PHercParis2Fr143 and PHercParis1Fr34 (F1, F2 and F3). The three regions come from two papyri. At least 61 of 64 pixels had to be on papyrus for an 8 × 8 cell to count as supported. We excluded three previously examined bands in F3. For evaluation a cell was positive at 32 or more labeled pixels. A selected cell with fewer than 32 labeled pixels could still include part of a thin stroke.

We fitted the F1 and F2 predictors on F3 and the F3 predictors on F1 and F2. An earlier inspection of F3 informed the exclusion of the first 1,216 native rows of each F1 and F2 training crop. Fitting direction, source papyrus and this choice are confounded. No independent validation set was used. One detector and a separate ensemble of nine networks shared the same architecture. Each received layers 24–39 and four aligned transforms. Training crops spanned 32 × 32 output cells, compared with 128 × 128 during this study’s inference.

## Methods

1. Preserve the initial stride-64 lattice of fully supported windows, including the final in-bounds start on each axis. Keep the existing selection mask or use the top fifth by score within each fragment.
2. For complete-only inputs, rank permissible starts by first coverage anywhere plus first coverage in the central 96 × 96 region. Repeatedly take the largest gain, breaking ties by row then column. A 32-cell complete lattice provides a denser alternative.
3. For a model that can process missing context, use incomplete windows on a regular lattice. Rank by new eligible area. Stop when the geometric target is reached. Under a fixed count, spend any remaining windows on those overlapping the most originally missed cells. Replace unsupported inputs by the normalization center. Never score an unsupported or excluded position.
4. Average overlapping predictions with a positive separable taper. Average views within each detector and then detectors. Fill only previously unscored eligible positions. The new calls are the top fifth of that area, rounded up, unless a comparison specifies a common quota. Review counts refer to cells, not human time.

## Three comparisons

**A small extra review queue.** We evaluated the same 6,964, 3,072 and 4,487 new nominations, respectively. These counts came from the smallest matched complete-window list within each region. At 31 extra windows (12, 9 and 10), the masked plan reached all 164,068 previously unscored eligible cells, raising coverage from 843,264 to 1,007,332. It found 5,800 infrared positives among 14,523 extra calls. Continuing the original rankings without additional inference found 4,194. Single-detector counts were 4,727 and 3,801. At 95% of reachable new area per region, the masked plan used 26 windows and found 5,783 ensemble hits. These are stopping rules based on geometric area.

| Ensemble, same 14,523 total extra calls | F1 | F2 | F3 | Total |
|---|---:|---:|---:|---:|
| Next on original list | 2,563 | 779 | 852 | 4,194 |
| Stop at boundary coverage | 3,350 | 1,320 | 1,130 | 5,800 |
| Difference | +787 | +541 | +278 | +1,606 |
| Paired spatial range for change in precision, percentage points | −10.16 to +30.70 | −6.63 to +37.23 | −10.51 to +19.85 | — |

We resampled 128 × 128 blocks within each region 2,000 times, keeping each pair of lists fixed and pooling counts within each draw. The ranges span zero. The comparison conditions on list length, with the continuation drawn below the original top-fifth cutoff. When we expanded the new queue to 32,815 calls, the ensemble gained only 175 hits over continuation (9,452 vs. 9,277). The single detector lost 23 (8,332 vs. 8,355). The utility depends strongly on review budget.

**A fixed compute proxy.** At 14, 8 and 12 extra windows, with the same 14,523 calls, the flexible complete and masked boundary plans found 5,819 and 5,814 ensemble hits. Masked boundaries added 36,295 more scores. Only 707 of these had an infrared label. Of 458 selections in the exclusive area, 98 hit. In the shared area, the boundary plan found 103 fewer hits. The pooled difference after displacing the native label lookup by at most one pixel per axis ranged from −7 to −2. Filling at the normalization center is an artificial intensity step. It does not imply a void or physical reconstruction.

**A detector requiring complete windows.** With 370 extra complete windows, coverage rose from 83.71% to 97.71%. All 168,654 original nominations remained in place. Of 28,205 new nominations, 8,758 hit and 19,447 were false positives by the stated threshold. Original continuation at that quota yielded 8,055 hits. F2 contributed 636 of the 703 additional hits. The observed new-list counts exceeded all three within-row 97.5th percentiles under 9,999 random draws. The selection lists remained spatially clustered. Each block-resampled precision difference against continuation spanned zero. A 48-window prefix covered 95.3% of reachable new positions and found 8,432 hits in 26,871 calls. The full 370-window ranking yielded 8,542 at that quota.

![Original map, full complete-window extension, exploratory screen and registered infrared annotations for all three regions](results/complete.png)

Derived full-region comparisons from EduceLab-Scrolls, © EduceLab / The University of Kentucky. The same crop and exclusions apply within each row. See [credits](DATA.md).

**Sensitivity to filling.** We repeated the boundary comparison on a 32-cell lattice and tested cell reflection instead of neutral fill at both strides. The finer boundary grid gave 5,832 ensemble hits and 4,706 with one detector. On the 64-cell boundary lattice, reflection changed 43,092 ensemble scores but changed no selection at 14,523 calls. The two fills yielded identical selections at both strides in both detector settings. When the outer 16 cells of one complete window per fragment were replaced by neutral fill, mean absolute changes within its eligible central 96 × 96 cells were 0.0228, 0.0097 and 0.0238. These checks establish sensitivity to context without validating an alternative fill as physical evidence.

## Precision, review history and reading

| Complete-window ensemble map | All calls | All hits | Precision | Recall |
|---|---:|---:|---:|---:|
| Original | 168,654 | 75,575 | 44.81% | 40.49% |
| Extended | 196,859 | 84,333 | 42.84% | 45.19% |
| Screened | 173,275 | 77,908 | 44.96% | 41.74% |

Recall uses all 186,639 eligible reference-positive cells, including unscored positions. The P05 screen retained calls above or tied with the original top-5% cutoff. It was chosen after reviewing 16 development rules and controls. Its 2,333 hits in 4,621 additional calls compare with 1,200 at matched original continuation. Regional precision-change ranges against baseline spanned zero. It removed all 134 new true hits in one letter box. The screen is exploratory.

If previous work can be replaced, consider recomputing the surface. On the same 984,286 scored positions at the same 196,859 total selections, an earlier whole-field pipeline found 95,304 hits. It would have displaced 44,240 prior selections. Simply ranking all original and extended scores together yielded 84,816 hits and displaced 1,102. These comparisons used different ranking policies or pipelines and did not hold computation fixed.

### If a second registered map already exists

The merger can also reuse a second map only at missing positions. On the same 141,022 newly reachable cells, applying the same quotas totaling 28,205 selections gave 10,105 hits from the earlier ensemble ranking and 10,203 from its texture-adjusted variant. We used the released merge command and verified all original scores and calls. The adjusted alternative gained 2,145 positives while losing 700 relative to the default additional list, a net of 1,445. The resulting combined precision was 43.57% and recall 45.96%. The paired block ranges for precision differences all included zero.

| Fragment | Extra selections | New complete-window scores | Earlier texture-adjusted scores in gaps | Difference |
|---|---:|---:|---:|---:|
| F1 | 13,057 | 4,745 | 5,331 | +586 |
| F2 | 7,367 | 2,495 | 3,076 | +581 |
| F3 | 7,781 | 1,518 | 1,796 | +278 |

This was a post hoc test of the merge interface using previously computed surfaces. Generating those surfaces incurs separate inference cost. The two maps must use the same positions, orientation, cell size and valid mask. The second map sets the order only within gaps. Its score magnitudes need not be calibrated against the first for this ranking. A mixed-map threshold such as P05 would require separate calibration.

### Reading limits

A separate model-reading exercise used the complete-window maps. Seven of 33 scored boxes gained coverage. The study verified no newly correct letter in both whole-image and isolated-crop reading. Forced top-three hits on affected binary crops rose from 8 to 13 of 21, but majority first choices fell from two to one. Grayscale top-three counts were 33 of 99 both before and after. Most references were provisional and the reader runs cannot substitute for independent papyrologists. A frozen mark can keep a gap closed even if neighboring strokes improve. No letters were scored for the boundary experiments.

An exploratory depth-contrast test also failed its decision rule. Axial troughs increased top-fifth hits on F1 and F2 and reduced them on F3. An in-plane control outperformed them in aggregate. Combining the ensemble and depth ranks at a fixed 3 to 1 ratio reduced new-area hits from 8,758 to 8,651. This feature is excluded from the inference workflow.

## Verification and limits

The local comparison used archived detector outputs for 535 original and additional complete windows, plus matched alternatives and newly computed masked windows. Original float32 scores were compared byte for byte. For all ten networks and four views the reference callback reproduced one archived complete window and one masked boundary window per region. No new full training was used in the release checks.

These tests establish properties of the supplied code and the analyzed regions. They cannot establish generalization, prove equivalence between methods, or show more readable text on an unopened scroll. A useful next test would freeze the operating point, use independent surfaces and ask readers to locate letters or connected words under a fixed review budget.

**Data reference.** Parsons S, Parker CS, Chapman C, Hayashida M, Seales WB. [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). 2023. See the [data terms and credits](DATA.md).

**Authorship.** Hsuanwei chu. AI assistants contributed to implementation, numerical checks, review and drafting. Model-based reading is reported separately from published scholarly readings.
