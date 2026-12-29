# DG11: hypotheses for BioCLIP 2 on Snapshot Serengeti, written before the results

> English translation. The original file was written in Vietnamese at the time stated below and is kept unchanged, with its history, in the repository `NNA11111111/DG11_Dongvathoangda` (commit e1f6d56, folder 4).

- **Written:** 25 December 2026, 16:06 (Vietnam time). The notebook of run 5 has not been run.
- **This is a new file.** The file `PREREGISTERED_HYPOTHESES.md` (H1, H2, 24 December 2026) stays as it is.
- **For an independent time stamp:** send this file to the mentor by email before opening the results.

## Known when writing

- **On Caltech:** BioCLIP 2 gains from wide crops (W = +1.94 points at 53 locations) and loses with tight crops (−3.10 points). H3 and H4 come from this result.
- **In Serengeti:** the mentor has already tried ViT-B, ViT-S and ResNet-50. Padding of 100% changes the accuracy by +0.68 / +0.49 / −1.33 points at 57 locations (on Caltech by −3.79 / −5.25 / −4.73). Tight crops cost all three networks 1.0–1.3 points. Because this is known, these three networks are only called a **recheck**, not a confirmation.
- **H4 predicts the same direction** as the tight-crop result that the mentor saw with the other three networks, so it is not a guess made without any hint.
- **Nobody in the group knows the result of BioCLIP 2 in Serengeti.** The group has only read the text files (boxes, species, locations, splits), checked whether images can be downloaded, and opened nine images to see whether the boxes lie on the animals. There are no features or predictions.
- **The training data may overlap:** BioCLIP 2 was trained on 617,800 camera-trap images, and it is not known whether Serengeti images are among them. Part D of the notebook will search for this name.

## Data

- **Source:** Snapshot Serengeti, LILA repository: boxes from `SnapshotSerengetiBboxes_20190903`, species from `consensus_data`, test locations from the `val` split provided by LILA.
- **Selection:** one frame per sequence, at most 3 animals per frame, only sequences with one species; the 32 species with at least 100 training crops.
- **Training:** 15,433 crops, 178 locations. **Test:** 7,299 crops, 45 locations entirely different from the training ones.
- **Main analysis:** the 44 test locations with at least 20 crops, counted on the full list, before leaving out images that cannot be downloaded.
- **SHA-256 of the list:** `e731fe8e1e87969e8415452d62a17bd4826481707072b1ce2f739d3266561549`. The notebook rebuilds the list; if the hash differs, this whole part is skipped. (After the translation of the split names in this repository the same list has the hash `22155285fb3c30c69123b41ac81aa0ca6626bc712972f70f743a78546c61ea86`.)
- **Images that cannot be downloaded:** about 2.6% of the images are missing from the repository. They are left out and counted; if more than 6% are missing, this whole part is skipped.

## Model

Frozen BioCLIP 2, a linear head trained on 15,433 crops, 10 epochs, learning rate 0.001, 10 seeds, images reduced to at most 1,024 px. The same recipe as in the paper, except that there are 32 classes. No parameter is chosen on these data.

## Hypotheses

The unit is the camera location, one vote per location. All differences are relative to 15% padding.

| | Hypothesis | Quantity |
|---|---|---|
| **H3** | Wide crops are better than 15% padding | W, the mean of the three levels 40, 60, 100% minus the 15% level, is above 0 |
| **H4** | Tight crops are worse than 15% padding | The 0% level minus the 15% level is below 0 |

**Test:** sign flips over locations, two-sided, 200,000 draws; Holm correction over the two hypotheses.

**How each hypothesis is read:**

- **Met:** Holm-corrected p below 0.05 and the right direction.
- **Opposite:** Holm-corrected p below 0.05 but the opposite direction.
- **Not confirmed:** every other case. The paper reports the confidence interval and does not write "has no effect".

**If the training data overlap:** if part D finds camera-trap images named Serengeti, the labels of H3 and H4 stay as they are, but the paper says so next to the result and does not call these data unseen by the network. If none is found, the paper still says that an overlap cannot be ruled out.

Whatever the results, they are reported in the paper. Any change after the time above must be added at the end of this file, with the reason.

## Added before the run (25 December 2026, 16:27, Vietnam time)

**Nothing seen yet:** the notebook of run 5 has not been run, and this file has not been sent to anyone.

**Unchanged:** H3, H4, the tests, the image list, the three reading labels.

**Edited in the file**, following comments during its review:

- The mentor's numbers for Serengeti are stated in full, because the old sentence was easy to misread.
- It is declared that H4 has the same direction as the result the mentor saw with the other three networks.
- The handling of the case in which BioCLIP 2 was trained on Serengeti images is added.
- It is declared that nine images were opened to check the boxes.
