# Can a better window recover a letter?

**Hsuanwei chu · Technical note and supplement · December 2026**

[Run the software](README.md) · [Download aggregate counts](results.csv)

## Main finding

A CT-only row and stroke locator reduced the median absolute relative height error from **47.7% to 27.0%** at the nine positions both methods found in previously unused parts of three fragments. The two methods each located 10 of 16 provisional infrared references. Letter agreement rose from two to three and fell back to two on a reordered reading of the same new images. **No additional text has been authenticated.**

The practical use is to locate material for review and request further ink measurements while keeping both scales visible. There is no demonstrated improvement in reading accuracy on unseen scrolls.

## Comparison on real fragments

Both methods received 110 windows across the same three full surfaces. The reference set consists of locations independently proposed in separate infrared reading sessions by the same model family used for CT reading. It can omit real letters and include errors. A match requires one-to-one spatial assignment before comparing letters.

| Evaluation set | Reference sites | Old centres | New centres | Old agreement | New agreement | New reread | New centre, fixed view |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upper ends | 12 | 8 | 7 | 2 | 2 | 1 | 2 |
| Lower ends | 4 | 2 | 3 | 0 | 1 | 1 | 1 |
| **Both ends, primary** | **16** | **10** | **10** | **2** | **3** | **2** | **3** |
| Ends at least 128 cells from prior regions | 11 | 7 | 6 | 2 | 2 | 1 | 2 |
| Previously examined middles | 23 | 8 | 13 | 1 | 2 | 4 | 4 |
| All regions | 39 | 18 | 23 | 3 | 5 | 6 | 7 |

The apparent gain of five localized positions across the entire field came from the previously examined middles. At the ends, the new method missed six positions, abstained at four, disagreed at three and agreed at three. Two agreements were shared with the old method, one was gained and none was lost (two-sided exact paired P = 1). The net gain was +2, +1 and 0 at matching radii of 20, 28 and 36 cells. The 28-cell comparison was specified in advance.

| Full surface | Windows per method | Reference sites | Old → new centres | Old → new agreement | New centres, fixed view |
|---|---:|---:|---:|---:|---:|
| F4 · Paris 1 | 47 | 18 | 10 → 11 | 2 → 3 | 3 |
| F5 · 1667 | 24 | 4 | 0 → 0 | 0 → 0 | 0 |
| F6 · 51 | 39 | 17 | 8 → 12 | 1 → 2 | 4 |

At the nine shared end sites, median centre displacement decreased from 18.6 to 16.3 cells. Among seven shared middle sites the median relative height error increased from 30.4% to 33.5%. All four F5 sites fell outside the matching radius. Three of the four nearest new views were smaller than the longer infrared body dimension. The fixed view at new centres gave two additional agreements and two additional disagreements across all regions. This comparison changes rotation and scale together.

## What the competing strokes show

In one additional end-region agreement, both CT readings and the infrared reading favored sigma. The selected sigma target had 113 of 113 cells labeled as ink, compared with zero of 113 for the selected alternative, psi. These cells form one contiguous patch. Covering that patch or a displaced comparison patch left the sigma reading intact. The displaced patch contained 31 labeled cells. Neither intervention isolates a necessary stroke. The case fell just inside the 128-cell boundary exclusion.

Across the six matched end sites with an accepted new CT reading, the infrared letter appeared in the preselected reader-versus-rival pair only three times. The comparison cannot recover a missing hypothesis. An empty target has no evidential value.

### Post hoc check of automatic detector requests

For the default top two templates, 83 of 110 windows yielded usable targets on both sides. The first side had a larger labeled fraction in 19, the second in 20, and 44 tied. A separate check counted each requested cell only once per fragment, including one-sided requests.

| Surface | Unique requested cells | Labeled in requests | Labeled among as many highest CT scores |
|---|---:|---:|---:|
| F4 | 7,244 | 1,780 | 6,146 |
| F5 | 4,122 | 446 | 2,169 |
| F6 | 10,483 | 2,018 | 5,829 |
| Total | 21,849 | 4,244 | 14,144 |

Use high scores for bulk ink retrieval. The requests ask about disputed locations, including likely gaps. Their much lower label yield rules out using them as a replacement for the detector's ranked ink list. This descriptive check used already opened data and made no changes to the locator.

## Supplementary methods

**Data and credits.** EduceLab-Scrolls, © EduceLab / The University of Kentucky. Parsons et al., [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084). See the [Vesuvius Challenge data page](https://scrollprize.org/data) for source terms. The software license covers the code. The data retain their own terms.

- [F4 · PHercParis1Fr39](https://dl.ash2txt.org/fragments/Frag4/PHercParis1Fr39.volpkg/working/54keV_exposed_surface/) · 691,863 valid cells.
- [F5 · PHerc1667Cr1Fr3](https://dl.ash2txt.org/fragments/Frag5/PHerc1667Cr1Fr3.volpkg/working/PHerc1667Cr01Fr03_70keV_3.24um/surface_processing/) · 350,308 valid cells.
- [F6 · PHerc51Cr4Fr8](https://dl.ash2txt.org/fragments/Frag6/PHerc51Cr4Fr8.volpkg/working/PHerc0051Cr04Fr08_53keV_3.24um/surface_processing/) · 575,036 valid cells. The [information sheet](https://dl.ash2txt.org/other/EduceLab%20Herculaneum%20Scroll%20Data%20%282023%29%20Info%20Sheet%20v3.pdf#page=3) lists Fr48. We follow the file path and retain the discrepancy.

**Design.** The primary regions were previously unused ends of these same exposed fragments. The centres, crops, CT readings and comparison sites were recorded before this round of infrared readings and label checks. Files were hashed locally, without an external timestamp. The ends share physical objects with the middles, and the middles had already informed the research question. Model families and repeated presentations can share errors.

**Inputs.** Eighteen layers (23–40) were available. The fixed upstream nine-network ensemble used layers 24–39 and four orientations. The 8 × 8 grid required at least 61 of 64 native pixels on paper and at least 32 annotated ink pixels for a positive label. There were 1,617,207 valid cells including 791,886 in the ends. The locator used continuous CT scores and valid support alone. Ninety-seven proposals came from rows and 13 from local groups.

**Reading protocol.** B used peaks of an older grayscale template bank derived from 25 examples on two other fragments, with a fixed 128-cell window. N used new centres, rotation and size. J reordered identical N images. G used N centres with a fixed unrotated window. K showed the top fifth of scores in black and white at N windows. R placed matched sizes and angles at random valid centres. Readers saw no candidate letters or semantic prompts. Three separate sessions per view could abstain. Acceptance required two matching Greek capitals with at least one medium or high confidence vote. Lunate sigma was normalized to sigma. Free infrared readings also required pairwise distances of at most 24 cells.

**Scoring.** On each whole surface, maximize the number of matches within 28 cells, then minimize total distance. Keep abstentions in matching. Assign evaluation regions by reference centre. Window counts use the CT centre, so the primary regions contained 58 B and 59 N proposals even though the full budgets matched. In the CSV, “correct” means agreement with a provisional reading. “Wrong” means disagreement. These terms do not establish historical ground truth. The rows for overlapping subsets must not be summed.

**Reproduction boundary.** On the local frozen maps the released implementation reproduced all 110 centres and body estimates, 220 fixed and adaptive crops, 110 automatic pairs and 110 reader-conditioned or fallback pairs. This checks software fidelity. The synthetic demo and aggregate tables are portable. Repeating the historical reader experiment requires the upstream maps, reading records and local models. No raw images, coordinates of individual readings, model weights or expert authentication are provided.
