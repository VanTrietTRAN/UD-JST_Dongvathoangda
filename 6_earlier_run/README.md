# Earlier run on another split of Snapshot Serengeti

Section 4.7 of the paper compares the main results with an earlier run of the group, made on 24 to 26 December 2026 with its own code and its own split: 21 species, 60 new test sites (57 with at least 20 crops). The networks are frozen DINOv2 ViT-B/14 and ViT-S/14 and frozen ResNet-50.

```bash
python numbers_earlier_run.py     # a few seconds, no GPU: change in accuracy from a padding of 15%, by camera site
```

| File | Content |
|---|---|
| `numbers_earlier_run.py` | Prints the numbers used in the paper, with 95% *t* intervals over sites |
| `results_earlier_run.json` | Statistics of all heads and crop styles: `ss` is Snapshot Serengeti, `cct` is CCT20; `d` holds the changes from 15% padding, `sites` one value for each test site in alphabetical order |
| `ds_ss.zip` | The crop list with sites, species, boxes and split |
| `collect_images.py`, `merge_boxes.py`, `make_split.py` | Download of the images, link between boxes and species names, split |
| `features_and_finetuning.py` | Frozen features for all crop styles, and fine-tuning of ViT-S/14 |
| `heads.py` | Linear and other classification heads, ten seeds |
| `statistics_earlier_run.py` | Computes `results_earlier_run.json` from the predictions |

The scripts were run on Kaggle and translated into English afterwards; the calculation did not change. The predictions themselves are not included.
