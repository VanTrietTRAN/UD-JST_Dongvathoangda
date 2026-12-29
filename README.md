# How much background should a camera-trap crop keep?

Code, crop lists and predictions for the study

> **How Much Background Should a Camera-Trap Crop Keep? Evidence from New Camera Sites in Two Collections**
> Tran Van Triet¹, Nguyen Ngoc Anh¹, Huynh Phuong Linh², Huynh Huu Hung¹\*

¹ The University of Danang - University of Science and Technology · ² Vietnam National University Ho Chi Minh City - Ho Chi Minh City University of Technology · \* Corresponding author

## Contents

1. [The question](#1-the-question)
2. [Main results](#2-main-results)
3. [What is in this repository](#3-what-is-in-this-repository)
4. [Recompute every number without a GPU](#4-recompute-every-number-without-a-gpu)
5. [Run everything again on Kaggle](#5-run-everything-again-on-kaggle)
6. [Data](#6-data)
7. [How to read the result files](#7-how-to-read-the-result-files)
8. [Hypotheses written before the runs](#8-hypotheses-written-before-the-runs)
9. [Limits](#9-limits)
10. [Changes after the runs](#10-changes-after-the-runs)
11. [Licence and citation](#11-licence-and-citation)

---

## 1. The question

Camera traps take a picture when an animal passes. To recognise the species, the image is usually **cropped around the animal** and given to a neural network. Someone has to decide how much background to leave around the animal.

Published pipelines choose anything from 0% to 50%, mostly without a test. This study measures the effect of that choice at **new camera sites**, that is, at places the network has not seen in training.

**The padding α** is the margin added on each side, as a fraction of the side of the bounding box. α = 0.15 adds 15% on each side. With α = 1.00 the window is three times as wide as the box.

![Crops at four widths and with a gray border](5_figures/fig1_windows.png)

*(a) A squirrel in Caltech, from the left: α = 0, 0.15, 0.40, 1.00; the last tile is the 1.00 window with everything outside the 15% window in gray. (b) A rodent in Caltech that ViT-B recognises only in the narrow crop. (c) A topi in Serengeti that ViT-B recognises only in the wide crop. Wrong answers are red. The two cases were drawn at random, not chosen by hand; the images were brightened for display.*

## 2. Main results

"Significant" means that the 95% confidence interval over camera sites excludes zero.

- **With 224-pixel inputs, padding by 100% instead of 15% cost the DINOv2 networks and ResNet-50 2.75 to 5.51 percentage points** at 53 new sites in Caltech, with ten training sites. 100% is an extreme setting. At 40% the three main frozen networks (ViT-B, ViT-S, ResNet-50) lost less than one point, not significantly; ViT-L and the fine-tuned ViT-S lost 1.01 and 1.86 points, significantly.
- **With other training sites the conclusion holds, but the loss is smaller.** Trained on about 66 sites, the three frozen networks still lost 1.94 to 3.58 points at the same 53 sites, significantly, and BioCLIP 2 still gained. With 100 random sets of ten training sites these three networks lost in every set, but by how much depended on the set. The original ten sites gave a larger loss than most.
- **For the two DINOv2 networks examined, the loss came mainly from the smaller size of the animal in the input, not from lost detail.** Enlarging the crop from 224 to 518 pixels, which adds no detail, gained 4.42 (ViT-B) and 7.13 points (ViT-S) at the 53 new sites. Enlarging the 15% crop in the same way gained only 0.71 and 2.79 points, significantly less. With 518-pixel inputs these two networks no longer lost significantly at the 53 sites. ResNet-50 did not benefit from the enlargement; it lost 4.22 points.
- **Fine-tuning with random resized crops (`RandomResizedCrop`) reduced the loss.** It did not remove it. At the 53 sites, with three seeds, ViT-S still lost 4.16 ± 1.63 points. ResNet-50 lost 1.77 ± 1.77 points, which is at the very limit of significance (p = 0.0499; a rank test gives 0.14). This part was run in Caltech only.
- **In Serengeti, 100% padding caused no significant loss on average,** and six of nine networks were significantly better. Small animals gained 6.8 to 11.0 points, while some larger ones lost. Cropping tightly, without padding, cost seven of eight networks 0.98 to 3.13 points.
- **The best width depends on the network, the collection and the size of the animal,** so it should be tested on left-out sites. Without such a test, choose between 10 and 25%: averaged over the networks, the four widths tested there were nearly equal, each about one point below the best. For a single network they differed by up to 1.6 points.
- **The whole frame without cropping** was 15.8 to 23.8 points worse than 15% padding at the 53 new sites in Caltech.

![Accuracy against width](5_figures/fig2_width.png)

*Change from α = 0.15 in percentage points. (a) to (c): frozen networks on three groups of new sites. (d): fine-tuned networks. Bars are 95% confidence intervals over camera sites.*

![Three steps of the change at 100% padding](5_figures/fig3_steps.png)

*The change at α = 1.00 in three steps: lost detail (gray), smaller animal (purple), real background (green). The black diamond is the sum. The smaller animal costs every network. Real background helps all four networks in Serengeti, but in Caltech it clearly helps only BioCLIP 2.*

All tables: [`3_analysis/paper_tables.md`](3_analysis/paper_tables.md).

## 3. What is in this repository

```mermaid
flowchart LR
  A["Images on LILA BC<br/>(not in this repository)"] --> B["1_notebooks<br/>run on Kaggle with GPUs"]
  B --> C["2_results<br/>crop lists, raw predictions"]
  G["4_hypotheses<br/>written before the runs"] -.-> B
  C --> D["3_analysis<br/>computes the numbers, no GPU"]
  D --> E["5_figures and paper_tables.md"]
```

| Folder or file | Content | Size |
|---|---|---|
| [`1_notebooks/`](1_notebooks) | Eleven Kaggle notebooks: download, cropping, feature extraction, classification heads, fine-tuning | 2.4 MB |
| [`2_results/`](2_results) | Crop lists and the prediction for every crop, network and run | about 210 MB |
| [`3_analysis/`](3_analysis) | Code that computes every number from the raw predictions, and the stored results (`numbers_*.json`) | 1 MB |
| [`4_hypotheses/`](4_hypotheses) | The four hypothesis files, and the list of new sites | 0.7 MB |
| [`5_figures/`](5_figures) | Figures and the code that draws them | 2 MB |
| [`6_earlier_run/`](6_earlier_run) | Code and results of an earlier run on another split of Snapshot Serengeti (Section 4.7 of the paper) | 0.8 MB |
| `check_package.py`, `SHA256SUMS.txt` | Check that the files are intact, and repeat the whole analysis | |
| `requirements.txt`, `requirements_tested.txt` | Python packages needed, and exactly the versions used | |

**Not included:** the images (download them from LILA BC), the network weights (the notebooks download them) and intermediate features (several GB, made by the notebooks).

## 4. Recompute every number without a GPU

Python 3.11 or later. Tested with Python 3.13 on Windows.

```bash
git clone https://github.com/VanTrietTRAN/UD-JST_Dongvathoangda.git
cd UD-JST_Dongvathoangda
pip install -r requirements.txt

python check_package.py         # a few seconds: are all files intact?
python check_package.py run     # about three to five minutes: repeats everything and compares it with the stored numbers
```

Both commands must end with `OK`. The second one works in a temporary folder and overwrites nothing. For exactly the tested package versions (Python 3.13) use `pip install -r requirements_tested.txt`.

To follow single parts, run the files in `3_analysis` one by one. Later files use the results of earlier ones, so keep this order:

| Script | What it computes | Runs used |
|---|---|---|
| `numbers_paper.py`, `analysis_v4.py`, `analysis_v5.py` | Three frozen networks on CCT20, nine widths, choice of the width by leaving out sites | 1 |
| `analysis_v6.py` | 53 new sites, separation of the causes, H1 and H2 | 2 |
| `analysis_v7.py`, `analysis_v8.py` | BioCLIP 2, shifted boxes, gap in days | 1 to 4 |
| `analysis_v9.py` | How small a loss the test can detect (simulation) | 2 |
| `analysis_v10.py` | Serengeti, H3 and H4, MegaDetector boxes, CLIP, background from other sites | 2, 3, 5 |
| `analysis_v12.py` | Fine-tuning, H5 and H6, LoRA, ViT-L, voting over widths | 2, 3, 5, 6 |
| `analysis_v15.py` | Random width and H7, 518-pixel inputs, square crops, blurred border, leaving out training sites | 2, 3, 5, 6, 7 |
| `analysis_v16.py` | No padding in eight networks, macro-F1, comparison of the two collections after matching | 2, 3, 5, 6, 7 |
| `analysis_v17.py` | Error due to the training sites, real background by species | same |
| `analysis_v18.py` | Pixels on the animal against the amount of background, whole frames | same |
| `analysis_v19.py` | Change at 100% padding by the size of the animal | 2, 3, 5 |
| `analysis_v20.py` | Enlarging the input from 224 to 518 pixels without added detail | 2, 5, 6, 9 |
| `analysis_v21.py` | Distance from the best width at every width, 518-pixel inputs at 15%, training with random widths and testing at 100%, blurred border, animal size in square crops | 2, 3, 5, 6, 7, 9 |
| `analysis_run10.py` | Other sets of ten training sites in Caltech, enlargement with ResNet-50 | 2, 3, 5, 6, 7, 10 |
| `analysis_v22.py` | 100% padding at 518 pixels, single networks between 10 and 25%, without birds and rodents, larger networks against voting | 2, 3, 5, 6, 7 |
| `analysis_run11.py` | Fine-tuning with random resized crops, enlargement of the 15% crop | 2, 6, 9, 11 |
| `analysis_run12.py` | Fine-tuning with random resized crops with three seeds, and the repeated run of two of them | 2, 6, 11, 12 |
| `analysis_v24.py` | Padding by animal size, training and testing at different widths, square windows and flat boxes | 2, 3, 4, 5, 7 |
| `pick_examples_run11.py` | Random draw of 16 right and wrong cases for illustration (`examples_run11.json`) | 2, 5 |
| `paper_tables.py` | Prints the five tables of the paper, the numbers of Figure 3 and further tables | |

The numbers in the file names only give the order of writing, so some are missing.

**Where the tables and figures come from:**

| In the paper | Script |
|---|---|
| Table 1 | `paper_tables.py` (directly from the lists and predictions) |
| Table 2 | `analysis_v15.py`; the columns without padding and Macro-F1 from `analysis_v16.py` |
| Table 3 | `analysis_v18.py`, `analysis_v20.py` |
| Table 4 | `analysis_run10.py`, first row from `analysis_v15.py` |
| Table 5 | `analysis_v15.py` |
| Figure 1 | `5_figures/draw_figure_1.py`, the two cases from `pick_examples_run11.py` |
| Figure 2 | `5_figures/draw_figure_2.py` |
| Figure 3 | `5_figures/draw_figure_3.py`, numbers from `analysis_v10.py` |
| Fine-tuning with random resized crops (Section 4.3) | `analysis_run12.py` |
| Earlier run (Section 4.7) | `6_earlier_run/numbers_earlier_run.py` |

## 5. Run everything again on Kaggle

Every notebook downloads its images and weights. A Kaggle account with a verified phone number is needed for GPUs and Internet access.

1. **Create → New Notebook → File → Import Notebook**, then choose a file from `1_notebooks/`.
2. On the right: **Accelerator** = **GPU T4 x2**, **Internet** = **On**.
3. For runs 2 and 4 only: **Add Input → Your Work → Notebooks**, then choose the finished notebook of run 1. Without this the notebooks still work but need 2 to 3 hours more.
4. **Save Version → Save & Run All (Commit)**.
5. When it is done, download the single zip file from the **Output** tab.

| Notebook | What it does | Output | Time on 2 × T4 |
|---|---|---|---|
| `run1_frozen_networks` | Frozen DINOv2 ViT-B, ViT-S and ResNet-50, nine widths and three kinds of background, on CCT20 | `DG11_results.zip` | 3 to 6 hours (estimate) |
| `run2_new_locations` | Test at 53 new sites in Caltech, separation of three causes | `DG11_run2.zip` | 3 to 4 hours (estimate) |
| `run3_bioclip2` | The same with BioCLIP 2 | `DG11_run3.zip` | 2 to 4 hours (estimate) |
| `run4_shifted_boxes_day_gap` | Shifted bounding boxes; days between test and training images | `DG11_run4.zip` | 1.5 to 2 hours (estimate) |
| `run5_serengeti_megadetector` | Snapshot Serengeti, MegaDetector boxes, CLIP, background from other sites, 518-pixel inputs | `DG11_run5.zip` | nearly 8 hours |
| `run6_fine_tuning` | Fine-tuning of ViT-S and ResNet-50, LoRA for BioCLIP 2, ViT-L | `DG11_run6.zip` | 5 to 6 hours |
| `run7_random_width` | Training with random widths, square crops, blurred border, leaving out training sites | `DG11_run7.zip` | nearly 6 hours |
| `run9_magnification` | Enlarges the 100% crop itself from 224 to 518 pixels, to separate "the animal appears larger" from "more detail" | `DG11_run9.zip` | about one hour |
| `run10_other_training_locations` | Other sets of ten training sites in Caltech (100 random sets, and training on about 66 sites), enlargement with ResNet-50 | `DG11_run10.zip` | about 45 minutes |
| `run11_random_resized_crop` | Fine-tuning of ViT-S and ResNet-50 with `RandomResizedCrop`, enlargement of the 15% crop, images of right and wrong cases | `DG11_run11.zip` | about 47 minutes |
| `run12_random_resized_crop_seeds` | The fine-tuning of run 11 with seeds 1 and 2 | `DG11_run12.zip`, second run in `DG11_run12_repeat.zip` | about one hour |

There is no run 8: it was written but not made. Its part on other training sites moved to run 10.

Environment: torch 2.11.0, timm 1.0.28, numpy 2.1.3, scipy 1.16.3.

## 6. Data

| Collection | Use | Crops | Source |
|---|---|---|---|
| **CCT20** (part of Caltech Camera Traps) | Training at 10 sites, test at 9 new sites | 48,103 | [LILA BC](https://lila.science/datasets/caltech-camera-traps) |
| **Caltech Camera Traps** outside CCT20 | Further test at 53 new sites | 10,542 (10,442 at sites with at least 20 crops) | [LILA BC](https://lila.science/datasets/caltech-camera-traps) |
| **Snapshot Serengeti** | Training at 178 sites, test at 44 new sites, 32 species | 22,732 | [LILA BC](https://lila.science/datasets/snapshot-serengeti) |

Both collections state the [CDLA-Permissive 1.0](https://cdla.io/permissive-1-0/) licence. The crop lists here were made from their annotation files. If you use the data, please cite:

- S. Beery, G. Van Horn, P. Perona, "Recognition in Terra Incognita," ECCV 2018.
- A. Swanson et al., "Snapshot Serengeti, high-frequency annotated camera trap images of 40 mammalian species in an African savanna," *Scientific Data*, 2015. https://doi.org/10.1038/sdata.2015.26

The sample images `sample*.png` in the zip files and the figures show crops from these two collections, with animals only.

## 7. How to read the result files

### First look

```python
import io, json, zipfile
import numpy as np

z = zipfile.ZipFile('2_results/DG11_run2.zip')
new = json.loads(z.read('results/ds_new.json'))                              # 10,542 crops at new sites
classes = sorted({r['cat'] for r in json.loads(z.read('results/ds.json'))})   # the 15 classes of CCT20
label = np.array([classes.index(r['cat']) for r in new])
predicted = np.load(io.BytesIO(z.read('results/new_b_p15.npy')))             # ViT-B, 15% padding: 10 runs x 10,542 crops
print((predicted == label).mean())                                           # about 0.81
```

### Names of the prediction files

The names have the form `<set>_<network>_<crop style>.npy`. Every row is one run and every column is one crop, in the order of the list. The value is the index of the class in the sorted list of classes.

**Sets:**

| Name | Crops | List |
|---|---|---|
| `pred`, `pred2` | 35,486 test crops of CCT20 | `ds.json` without `split = train` |
| `p5`, `p6`, `p7`, `p9`, `p10` | 18,786 crops of TRANS Test (9 new sites) | `ds.json`, `split = trans_test` |
| `f5` | the other 16,700 test crops of CCT20 | `ds_extra.json` |
| `new`, `m5`, `m6`, `m7`, `m9`, `m10`, `m11` | 10,542 crops at new sites in Caltech | `ds_new.json` |
| `e5`, `e6`, `e7`, `e9` | 7,299 test crops of Serengeti | `ds_ser.json`, `split = check` |
| `u5`, `v5` | TRANS Test and new sites with MegaDetector boxes | `ds_corem.json`, `ds_newm.json` |
| `s7` | New sites, training images resized in the same way as the test images | `ds_new.json` |
| `b7` | New sites, leaving out each training site in turn: 10 sites × 3 runs × 10,542 crops | `ds_new.json` |
| `t10r` | Other training sites, 100 random sets of ten: 100 sets × 5,057 crops at 42 fixed test sites | `ds_place.json`, only the sites `check_draws` in `place_split.json` |
| `t10c` | Other training sites, five 5-fold splits: 5 splits × 3 runs × 29,867 crops of 83 sites | `ds_place.json` |
| `bridge` | 1,000 crops to compare two ways of resizing | `ds_bridge.json` |
| `lrsearch` | Trial of four learning rates, 10 and 30 epochs | |

**Networks:**

| Name | Network |
|---|---|
| `b`, `s`, `v` | DINOv2 ViT-B/14, ViT-S/14, ViT-L/14 |
| `r` | ResNet-50 |
| `l`, `c` | CLIP ViT-L/14 (LAION-2B), BioCLIP 2 |
| `x`, `y`, `z` | ViT-B/14, ViT-S/14 and ResNet-50 with 518-pixel inputs |

`t10r` and `t10c` use a list of 12 classes, taken from `ds_place_full.json`. The file `place_split.json` gives the ten training sites of every random set (`draws`), the 42 test sites (`check_draws`) and the 5-fold splits (`parts`).

**Crop styles:**

![Crop styles](5_figures/crop_styles.png)

| Name | Meaning |
|---|---|
| `p0` to `p100` | Padding α = 0 to 1.00 |
| `d40`, `d60`, `d100` | 15% window at the resolution it has inside the wide window |
| `k40`, `k60`, `k100` | Wide window, gray outside the 15% window |
| `m100` | 100% window, blurred outside the 15% window |
| `h15`, `h100` | 15% and 100% windows reduced to 224 pixels and enlarged to 518, without added detail |
| `n100`, `s100`, `t100` | 100% window with background from another site; from the same site but another sequence; like `s100` but mirrored |
| `q15`, `q100` | Square window that keeps the aspect ratio of the animal |
| `g25`, `b25` | 25% padding, gray or blurred outside the bounding box |
| `full` | Whole frame, no crop |

**Fine-tuned networks** (runs 6, 7 and 11) are in `.npz` files: `ft_` trained at one width, `ng_` trained with random widths, `refit_` trained again with another learning rate, `rrc_` trained with `RandomResizedCrop` (in Caltech only, so the name does not give the collection). The rest of the name gives the collection (`cal` or `ser`), the width and the number of the run. The keys `label_new`, `label_gtt` and `label_ser` are the predictions at the 63 further sites in Caltech, in TRANS Test and in Serengeti; the keys `new`, `gtt` and `ser` are the class scores. In `ng_` files the keys also give the test width, for example `label_new_p15`.

**Illustrations** of run 11 are in `results/figure/` in `DG11_run11.zip`: 16 animals, the 15% and 100% crops, and the attention maps of the last layer of ViT-B. The attention maps have many bright spots outside the animal, so the paper does not use them.

### Crop lists

Every entry in `ds*.json` is one crop:

| Key | Meaning |
|---|---|
| `id`, `img` | Identifier of the box and name of the image file in the original collection |
| `W`, `H` | Size of the original image |
| `box` | Bounding box: x, y, width, height, in pixels of the original image |
| `cat` | Species |
| `split` | Training or test set |
| `loc` | Camera site |
| `date`, `seq` | Time of capture and identifier of the sequence |

### Computed numbers

In `numbers_*.json`: `avg` is the mean, `kt95` and `kt90` are confidence intervals, `p` and `p_holm` are p values before and after Holm's correction, and `decline` is the number of sites with a loss out of all sites. `c9`, `c53` and `ser` are the 9 new sites of CCT20, the 53 further new sites and the 44 Serengeti sites.

In every zip file, `results/tk*.json` holds statistics computed by the notebook itself. The code in `3_analysis` computes them again from the raw predictions and compares them.

## 8. Hypotheses written before the runs

Seven hypotheses were written before the results existed. They were not registered publicly before the runs, so their dates cannot be checked from outside.

| | Hypothesis | Result | File |
|---|---|---|---|
| H1 | Caltech, new sites: 40% and 100% padding are both worse than 15% | **Not supported** (100% clearly worse, 40% not) | `PREREGISTERED_HYPOTHESES.md` |
| H2 | Caltech, new sites: 0, 5 and 10% are at most 1 point worse than 15% | **Not supported** (10% passes with all three networks) | `PREREGISTERED_HYPOTHESES.md` |
| H3 | Serengeti: BioCLIP 2 gains from wide crops | Supported | `HYPOTHESES_SERENGETI.md` |
| H4 | Serengeti: BioCLIP 2 loses without padding | Supported | `HYPOTHESES_SERENGETI.md` |
| H5 | Caltech: after fine-tuning, 100% is still worse than 15% | Supported | `HYPOTHESES_FINETUNE.md` |
| H6 | Voting over four widths is better than 15% alone | Supported | `HYPOTHESES_FINETUNE.md` |
| H7 | Training with random widths is at most 1 point worse than training at 15% | **Not supported** (three of four comparisons pass) | `HYPOTHESES_RUN_7.md` |

Every other analysis is exploratory, including the comparisons at 518 pixels, voting over nine widths, other training sites (run 10) and fine-tuning with random resized crops (runs 11 and 12). For runs 9 to 12 the reading of the results was fixed before the run, in the first cell of each notebook.

**Notes on runs 11 and 12.** Fifteen epochs were planned, but the machine was slow and the notebook reduced them to 10 before training, by a rule written in advance. The machine check of the notebook reported one of four places as failed, because it compared a single run with the mean of ten runs. Compared with exactly that run of run 2, all four places agree. Run 12 kept ten epochs and changed only the seed.

**Repeated run 12.** The notebook in this repository was run a second time from start to end, with the same seeds, to test it after the translation (`DG11_run12_repeat.zip`). Learning rates and the last layer on frozen features came out the same, but the fine-tuned networks did not: with the same seed, the two runs give the same label for 85 to 96% of the crops. GPU training with mixed precision is not repeatable bit by bit. The change from 15% to 100% padding at the 53 further new sites, in points, as the mean of three seeds with a 95% interval:

| Network | Run 12 (main result) | Repeated run | Both runs averaged |
|---|---|---|---|
| ViT-S | −4.16 [−5.79; −2.53] | −4.36 [−6.06; −2.65] | −4.26 [−5.91; −2.61] |
| ResNet-50 | −1.77 [−3.53; −0.00], p = 0.0499 | −2.48 [−4.45; −0.52], p = 0.014 | −2.13 [−3.89; −0.36], p = 0.019 |

Seed 0 comes from run 11 in all three columns. The repeated run was not planned as evidence, so run 12 stays the main result.

## 9. Limits

- **In Caltech, only the frozen networks at 15% and 100% padding were tested with other training sites** (run 10). Fine-tuning, 518-pixel inputs and voting over widths still rest on the original ten training sites.
- **With only ten training sites the loss depends on the set.** With the error due to the choice of the training sites included, the interval for an arbitrary set excludes zero only for ViT-S.
- **Fine-tuning with random resized crops was run in Caltech only.** Seeds 1 and 2 (run 12) were added after the result of seed 0 (run 11) was known. For ResNet-50 the remaining loss is a borderline case: in the main result the interval of the three seeds together excludes zero by less than 0.001 points. A repeated run gave a larger loss (Section 8).
- **The fine-tuning results are not repeatable bit by bit.** Only run 12 was repeated. A second run of the other fine-tuning notebooks would also give slightly different numbers.
- **ResNet-50 is the only convolutional network.** EfficientNetV2 or ConvNeXt at their own input sizes may behave differently.
- **Only the two DINOv2 networks recovered the loss when the input was enlarged.** They were pretrained with 518-pixel images, while this ResNet-50 was trained with 176-pixel images. The gain may come from the larger number of patches on the animal rather than from the number of pixels.
- **There are only two collections.** They differ in species, cameras and number of training sites. Neither comes from forests in Vietnam.
- **The boxes were drawn by people,** or are detector boxes that match them. Missed animals and false detections are not covered.
- **Not tested:** SpeciesNet, newer networks such as DINOv3, and whole frames in Serengeti.
- **Why the two collections differ** is explained only in part: in Serengeti, images with several animals gain from wide crops, while images with one animal hardly change.

## 10. Changes after the runs

The notebooks, the code and the hypothesis files were written in Vietnamese and translated into English after the runs, together with the names of files, variables and result keys. The calculation did not change. After the translation all analyses were repeated and gave the stored numbers (`python check_package.py run`). The original texts, including the hypotheses word for word, are in the first version of this work: `NNA11111111/DG11_Dongvathoangda`, commit `e1f6d56`.

Two traces of the translation remain in the code:

- Some random orders are based on hashes of short Vietnamese words. These words are kept as escape codes (for example `'\x70\x68\x61\x6e'`), because other words would give other random orders.
- The names of two sets in the crop lists changed, so the SHA-256 values with which the notebooks check their lists were computed again.

## 11. Licence and citation

The code, the notebooks, the predictions and the computed numbers are released under the [MIT licence](LICENSE).

The crop lists and the sample images come from the two original collections and keep their licence, CDLA-Permissive 1.0 (Section 6). The weights of the pretrained networks are not included and have their own licences.

The paper is in preparation. The citation will be added after publication.
