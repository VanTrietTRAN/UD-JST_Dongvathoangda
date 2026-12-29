# DG11: hypotheses for fine-tuned networks, written before the results

> English translation. The original file was written in Vietnamese at the time stated below and is kept unchanged, with its history, in the repository `NNA11111111/DG11_Dongvathoangda` (commit e1f6d56, folder 4).

- **Written:** 26 December 2026, 04:33 (Vietnam time). The notebook of run 6 has not been run, and no network has been fine-tuned.
- **This is a new file.** The two files `PREREGISTERED_HYPOTHESES.md` (H1, H2) and `HYPOTHESES_SERENGETI.md` (H3, H4) stay as they are.
- **For an independent time stamp:** send this file to the mentor by email before opening the results.

## Known when writing

All earlier results are for **frozen networks**: only the last classification layer is trained, the body stays as it is.

- **Padding 100% against 15%, 53 Caltech locations:** ViT-S −5.25 points, ResNet-50 −4.73 points. H5 comes from this result.
- **Padding 100% against 15%, 44 Serengeti locations:** ViT-S +1.14 points, ResNet-50 +0.72 points, neither of them clear.
- **Nine widths voting together against the 15% level:** ViT-S +1.58 points at the 53 locations and +2.10 in Serengeti; ResNet-50 +0.68 and +2.23. This was exploratory, thought of after the results. H6 comes from it, but uses four widths and averages probabilities instead of voting.
- **These test locations have been used many times with frozen networks.** H5 and H6 are therefore predictions about **new networks**, not about new locations. The paper must say so.

## Data

The fixed lists are used as they are; no crop is added or removed.

| Collection | Training | Main test |
|---|---|---|
| Caltech | 12,617 crops, 10 locations (CCT20 training set) | 53 new locations with at least 20 crops |
| Serengeti | 15,433 crops, 178 locations | 44 new locations with at least 20 crops |

The 9 new locations of TRANS Test and the 10 known locations of CIS Test are also scored. These two sets are only reported; they are not part of the hypotheses.

## Models

- **Networks:** DINOv2 ViT-S/14 and ResNet-50, with the same initial weights as in the paper, input 224 × 224.
- **Training in two steps:** the classification layer trained on frozen features, with exactly the configuration of the paper, is the starting point. The whole network is then trained for 5 epochs.
- **Details:** AdamW, weight decay 0.0001, batches of 64 images. The learning rate follows a cosine to 0 and is shared by the body and the last layer. The same class weights as in equation (2) of the paper. Random horizontal flips only. ResNet-50 keeps its BatchNorm statistics. The network at the end of epoch 5 is used; there is no early stopping.
- **Padding:** 0, 15, 40, 100%, each trained separately. Three seeds (0, 1, 2); the 15% level also has seed 3 as a control.
- **Learning rate:** three values are tried, only at 15% padding and seed 0. ViT-S: 1e-5, 3e-5, 1e-4. ResNet-50: 3e-5, 1e-4, 3e-4. They are scored on held-out training locations, never on test locations:
  - Caltech holds out 3 of the 10 training locations, picked by a fixed hash: 51, 108, 38.
  - Serengeti holds out group 0 of the ten groups of training locations made in run 5 (18 locations).
  - The value with the highest mean accuracy over locations is taken; in a tie, the smaller one. The network is then trained on all the data, and the same value is used for all four paddings.

## Hypotheses

The unit is the camera location, one vote per location; the accuracy is the mean over three seeds.

| | Hypothesis | Component tests |
|---|---|---|
| **H5** | After fine-tuning, 100% padding is still worse than 15% on Caltech | 2 tests: ViT-S and ResNet-50, at 53 locations |
| **H6** | Pooling four widths is better than using only the 15% level | 4 tests: ViT-S and ResNet-50, at 53 Caltech locations and 44 Serengeti locations |

**How H6 pools:** for each seed, average the probabilities of the four networks (padding 0, 15, 40, 100%) and take the most probable species. It is compared with the 15% network of the same seed.

**Test:** sign flips over locations, two-sided, 200,000 draws.

**How the results are read:**

- A hypothesis is **met** only if every component test has the right direction and p below 0.05.
- The largest p among the component tests is the p of the hypothesis. If any test has the wrong direction, the p of the hypothesis is set to 1. Holm correction over the two hypotheses follows; the corrected p must be below 0.05.
- Every other case is recorded as **not met**, and the paper reports each network with its confidence interval and does not write "has no effect".

**What the paper will say about H5:**

| Result | The paper says |
|---|---|
| Met | The Caltech conclusion also holds for fine-tuned networks |
| Not met, and the lower bound of the 90% interval is above −1 point for both networks | The harm of wide crops belongs to frozen features and disappears after fine-tuning. The advice must change accordingly |
| Otherwise | Each network is described separately, with its confidence interval |

**Reported only, not hypotheses:**

- **Control for pooling:** pooling four widths minus pooling four seeds at the same 15% level, to see whether the gain comes only from pooling several networks.
- **Padding 100% against 15% in Serengeti:** read by the rule of run 5.
- **Against the frozen networks:** the change after fine-tuning minus the change when frozen, by location.

Whatever the results, they are reported in the paper. Any change after the time above must be added at the end of this file, with the reason.

## Added before the run (26 December 2026, 05:20, Vietnam time)

The time at the head of the file is corrected from 04:35 to 04:33, the time at which the file was saved. The notebook of run 6 has not been run on Kaggle, only tried with fake data. The hypotheses, the data and the reading rules do not change.

## Second addition (26 December 2026, 05:27, Vietnam time)

There are no results of run 6 at the time of writing. The notebook was started once on Kaggle and stopped after about 20 seconds because the GPU was not switched on, before any data were downloaded.

One more known result for **frozen networks** is declared here, just computed from the predictions of earlier runs, because it is close to H6. Four widths (0, 15, 40, 100%) voting together, ties going to the 15% level, against the 15% level alone, mean of ten seeds, percentage points and 95% confidence interval:

| | 53 Caltech locations | 44 Serengeti locations |
|---|---|---|
| ViT-S | +1.40 [+0.99; +1.82] | +1.98 [+1.51; +2.44] |
| ResNet-50 | +0.42 [−0.01; +0.85] | +1.68 [+1.19; +2.17] |

The ResNet-50 test on Caltech is where H6 is most likely to fail. The hypotheses, the data and the reading rules do not change.
