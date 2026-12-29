# DG11 run 2: hypotheses and tests, written before the results

> English translation. The original file was written in Vietnamese at the time stated below and is kept unchanged, with its history, in the repository `NNA11111111/DG11_Dongvathoangda` (commit e1f6d56, folder 4).

- **Written:** 24 December 2026, 16:47 (Vietnam time).
- **Seen so far:** only the annotation file (locations, species, boxes, capture times). No image has been opened, and there are no features or predictions for these locations.
- **For an independent time stamp:** send this file to the mentor by email before starting the notebook.

## Data

- **Source:** Caltech Camera Traps, LILA repository, file `caltech_bboxes_20200316.json`. Images are downloaded one by one from the same repository.
- **Selection:** every box at a camera location that is **not one of the 20 locations of CCT-20**, for the 12 classes with at least 200 crops in the training set. Three classes are left out because the network has hardly been trained on them: deer (44 crops), fox (5), badger (9).
- **Result:** 10,542 crops, 9,710 images, 63 locations, 4,646 sequences.
- **Main analysis:** the 53 locations with at least 20 crops (10,442 crops, 4,591 sequences).
- **SHA-256 of the list:** `14acdcc416cb9790b7bc7a678badf6166da8382b0fe4ae95fe2914910efbe2d1`. The notebook rebuilds the list and stops if the hash differs. (After the translation of the split names in this repository the same list has the hash `7004a93f07efc3cc51e550ba54655e04ef26c4e77f871430c30c98d752d842c1`.)

## Models

Nothing changes with respect to the paper: three frozen networks, a linear head trained on the 12,617 CCT-20 crops, 10 epochs, 10 seeds, reference padding 15%. No training and no parameter choice on the new data. The original images are reduced to at most 1,024 px, as in CCT-20.

## Main hypotheses (tested separately for each network)

The unit is the camera location, one vote per location. Differences are relative to 15% padding.

| | Hypothesis | Test | Counted as confirmed when |
|---|---|---|---|
| **H1** | Padding of 40% and 100% is worse than 15% | Sign flips over locations, two-sided, 200,000 draws; Holm correction over the five levels 20, 25, 40, 60, 100% | The difference is negative and the Holm-corrected p is below 0.05, at both levels |
| **H2** | Padding of 0, 5, 10% is not worse than 15% by more than 1 point | 90% confidence interval from the t distribution over locations | The lower bound is above −1 point at all three levels |

The paper says "confirmed" only if the hypothesis holds for all three networks. If it holds for one or two, the paper names them.

## Secondary analyses (not used for the main conclusion)

- Padding of 20% and 25% against 15%.
- Separating the parts due to lost detail, to the smaller animal in the frame, and to real background (part B1).
- Pooling all crops, resampling by sequence; macro-F1; all 63 locations.

## Quality checks, made before looking at the results

- **How images are reduced:** choose the filter whose output is closest to the official reduced images, measured on CCT-20 images, not on images of the new locations.
- **Bridge:** on about 1,000 crops of TRANS Test, compare our reduced images with the official ones. If the accuracy differs by more than 1 point, the paper must say so.
- **Images that cannot be downloaded:** leave them out and record the number. Stop if more than 1% are missing.

Any change after the time above must be added at the end of this file, with the reason.

## Added before the results (24 December 2026, 19:27, Vietnam time)

**Nothing seen yet:** the notebook of run 2 is running, and nobody has opened the results or the scoring log.

**Unchanged:** H1, H2, the 1-point margin, the tests, the image list, and the condition for writing "confirmed".

**How H2 is read, made explicit**, for each network and each of the levels 0, 5, 10%, from the 90% confidence interval:

- **Met:** the lower bound is above −1 point.
- **Rejected:** the upper bound is below −1 point.
- **Not enough data:** every other case. The paper reports the interval and draws no conclusion in either direction.

**Reason:** many new locations have few images. A simulation from the CCT-20 data shows that H2 would be met by all three networks only about 30% of the time, even if the new locations behaved exactly like TRANS Test.
