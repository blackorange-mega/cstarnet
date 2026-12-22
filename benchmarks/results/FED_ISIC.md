# Fine-tuning a pretrained ResNet-18 on six medical centres

Script: `benchmarks/fed_isic.py`, run on 2026-12-22 (Kaggle, Tesla T4, PyTorch 2.11, cstarnet 0.4.0). Raw rows with confusion
matrices: `fed_isic_runs.csv`. The design, in the head of the script, was fixed before the first run; the primary outcome is balanced accuracy
averaged over centres. Fed-ISIC2019, 128 x 128 pixels, n labelled images per centre, 10 draws; means in %, paired differences in points
with 95 % t intervals.

| method | balanced acc., n=50 | chosen minus it | balanced acc., n=200 | chosen minus it | accuracy, n=50 | chosen minus it | accuracy, n=200 | chosen minus it |
|---|---|---|---|---|---|---|---|---|
| cstar-chosen | 34.8 |  | 44.8 |  | 64.1 |  | 69.5 |  |
| cstar-fixed | 35.3 | -0.4 [-1.1, +0.2] | 44.1 | +0.7 [-0.6, +2.1] | 64.1 | -0.0 [-0.4, +0.4] | 69.4 | +0.2 [-0.3, +0.6] |
| pooled | 35.9 | -1.1 [-2.7, +0.5] | 44.5 | +0.3 [-2.2, +2.9] | 63.6 | +0.5 [-0.2, +1.2] | 68.8 | +0.7 [-0.5, +2.0] |
| trunk | 34.0 | +0.8 [-0.7, +2.4] | 43.6 | +1.3 [-2.6, +5.1] | 64.3 | -0.2 [-0.7, +0.4] | 69.9 | -0.3 [-1.4, +0.7] |
| finetune | 34.3 | +0.6 [-0.8, +1.9] | 42.2 | +2.7 [+0.3, +5.0] | 64.4 | -0.3 [-1.1, +0.4] | 68.4 | +1.1 [+0.3, +1.9] |
| ditto | 32.9 | +1.9 [+0.9, +2.9] | 42.6 | +2.2 [-0.8, +5.2] | 63.2 | +0.9 [+0.1, +1.6] | 67.6 | +1.9 [+1.2, +2.7] |
| penalty | 33.4 | +1.4 [+0.3, +2.5] | 41.9 | +2.9 [-0.1, +5.9] | 63.3 | +0.8 [+0.1, +1.4] | 68.6 | +0.9 [-0.2, +2.1] |
| separate | 32.6 | +2.2 [+1.3, +3.1] | 41.4 | +3.4 [-0.1, +6.9] | 62.9 | +1.2 [+0.6, +1.9] | 67.3 | +2.2 [+0.9, +3.4] |

**Reading.** The coupled net is better than separate networks (the interval for balanced accuracy with n = 200 just includes zero) and has a
higher mean than Ditto and the penalty in every column. It cannot be told apart from pooled training or from a shared trunk (FedPer). Choosing
the coupling from the training data (0.2 to 0.7, mean 0.45) did as well as a fixed 0.5 and needs no validation set; it did not do better.

**Limits.** One network, one resolution, one training budget; draws share the official test images; centres differ in their mix of diagnoses.
