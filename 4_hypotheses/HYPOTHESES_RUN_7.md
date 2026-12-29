# DG11: hypothesis for run 7, written before the results

> English translation. The original file was written in Vietnamese at the time stated below and is kept unchanged, with its history, in the repository `NNA11111111/DG11_Dongvathoangda` (commit e1f6d56, folder 4).

- **Written:** 26 December 2026, 20:53 (Vietnam time). The notebook of run 7 has not been written, and no network has been trained with random widths.
- **This is a new file.** The three files `PREREGISTERED_HYPOTHESES.md` (H1, H2), `HYPOTHESES_SERENGETI.md` (H3, H4) and `HYPOTHESES_FINETUNE.md` (H5, H6) stay as they are.
- **For an independent time stamp:** send this file to the mentor by email before opening the results or the run log.

## Question

Pooling several widths is better, but costs four to nine times as much at test time. Is there a way to avoid choosing a width and still pass each image through the network only once? The idea tested here: train **one** network in which every image, at every epoch, is cropped with a random width α.

## Known when writing

Results of run 6, networks fine-tuned with one fixed width, averaged over locations:

| | 53 Caltech locations, 15% | 100% − 15% | Serengeti, 15% | 100% − 15% |
|---|---|---|---|---|
| ViT-S | 83.41% | −5.51 | 83.81% | +0.48 |
| ResNet-50 | 76.56% | −5.46 | 77.72% | +2.45 |

- Pooling four networks (padding 0, 15, 40, 100%) beats the 15% level: ViT-S by +0.72 and +2.27 points; ResNet-50 by +1.51 and +4.25 points (Caltech, Serengeti).
- Training with random widths has **never been tried**, with any network.
- The test locations have been used many times. H7 is a prediction about a **new way of training**, not about new locations. The paper must say so.

## Training, fixed in advance

- **Networks:** DINOv2 ViT-S/14 and ResNet-50, on Caltech and Serengeti, three seeds (0, 1, 2).
- **Width during training:** every crop, at every epoch, takes one α drawn uniformly from [0; 1]. The two networks share these values of α. Cropping is exactly as in all earlier runs; only the value of α differs.
- **Starting point:** the last layer is trained on the frozen features of the first pass over random crops.
- **Everything else as in part G of run 6:** 5 epochs, AdamW, weight decay 0.0001, batches of 64, cosine decay to 0, random horizontal flips, the same class weights. The learning rate **is the one selected** in run 6, with no new search: ViT-S 1e-5 on both collections; ResNet-50 1e-4 on Caltech and 3e-4 on Serengeti.
- **Testing:** at padding 0, 15, 40 and 100%, on 53 locations and 9 locations of Caltech and 44 locations of Serengeti.

## Hypothesis

**H7:** a network trained with random α and tested at 15% padding is **not worse** than a network trained and tested at 15% by more than 1 point.

- Four comparisons: ViT-S and ResNet-50, at 53 Caltech locations and 44 Serengeti locations.
- The unit is the camera location, one vote per location; the accuracy is the mean over three seeds.
- A comparison is met when the lower bound of the 90% confidence interval (t distribution over locations) is above −1 point.
- H7 is **met** only if all four comparisons are met. Because all four must hold together, no correction for multiple tests is needed.
- Otherwise it is **not met**: the paper reports each comparison with its confidence interval and does not write "worse".

## Other parts of run 7: exploratory, reported only

"Clear" means that the 95% confidence interval excludes 0.

- **M, the rest:** the random-α network (tested at 15%) minus the pool of four widths; its change when tested at 100% instead of 15%.
- **N, 518 px images at the added levels 0, 40, 60%** (ViT-B, ViT-S): the change along the widths with large images; the best level of the 518 px images against the nine-width vote with 224 px images. The best level is read from the test set itself and is therefore optimistic, which must be stated.
- **P, learning-rate search at the 100% level:** the same held-out split as in run 6, with one more value at the end of the range (ViT-S 3e-6; ResNet-50 on Serengeti 1e-3). If the 100% level selects a different rate, it is trained again with three seeds. The question: is the loss at 100% still clear at the 53 locations? **If it is not, the paper must change the sentence "still holds after fine-tuning".** Both the old and the new results are reported.
- **Q, square crops that keep the aspect ratio; R, blurring outside the 15% window; S, reducing the training images in the same way as the test images:** does the direction of 100% − 15% change (for R, the comparison of a blurred border with a gray one and with real background)? If it changes for a network, the paper names that network.
- **S, leaving out each CCT20 training location in turn:** report how much 100% − 15% varies over the ten cases.

Whatever the results, they are reported in the paper or in the file that goes with it. Any change after the time above must be added at the end of this file, with the time and the reason.

## Added at 22:10 on 26 December 2026, before run 7

There are no results of run 7 yet. Hypothesis H7 and all the reading rules above stay as they are.

- **Q, one more subgroup (exploratory):** 100% − 15% with square crops, only on crops whose 100% square window is not limited by the short side of the image, that is, 3 × the long side of the box ≤ the short side of the image. Only locations with at least 20 such crops: 49 of the 53 new locations, 43 of the 44 Serengeti locations, all 9 locations of TRANS Test. The numbers of the stretched crops are computed on exactly the same crops for comparison. The result on all crops remains the main result of part Q.
- **Reason:** a square window cannot be wider than the short side of the image, so for large animals the "100%" level is in fact narrower than 100%, and for some crops equal to the 15% level. Share of limited crops: 23% in TRANS Test, 27% at the 53 new locations, 51% in Serengeti. The paper must state this limitation. In addition, 8.2%, 1.7% and 8.0% of the crops have a box longer than the short side, so that a square crop cuts off part of the animal. These shares are computed from box sizes, not from results.
- **Technical change only in the notebook:** a limit on disk use, so that the pre-cut images do not fill the disk. No image and no training step changes.
