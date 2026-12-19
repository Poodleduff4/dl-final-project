# Method Results

All models are ViT-S/16. Numbers are from `paper/sections/results.tex`: official SICAPv2 test split (2,122 patches), single runs.

- **Bal.**: balanced accuracy
- **rec.**: per-class recall
- **–**: not reported
- **Bold**: best test value in that column across all five models
- *Italic* rows: `val1` (mean of last 5 fine-tuning epochs), not test. `val1` patients were in the SSL pool, so these may be slightly optimistic.

## 1. Random init

No pretraining.

| Eval | Acc | Macro-F1 | QWK | Bal. | NC rec. | G3 rec. | G4 rec. | G5 rec. |
|---|---|---|---|---|---|---|---|---|
| FT | 0.651 | 0.586 | 0.678 | 0.583 | 0.856 | 0.550 | 0.642 | 0.284 |
| FT + TTA | 0.685 | 0.626 | 0.722 | 0.620 | – | – | – | – |

## 2. ImageNet

Supervised ImageNet-1k pretraining.

| Eval | Acc | Macro-F1 | QWK | Bal. | NC rec. | G3 rec. | G4 rec. | G5 rec. |
|---|---|---|---|---|---|---|---|---|
| FT | 0.755 | 0.669 | 0.820 | 0.663 | 0.944 | 0.649 | **0.794** | 0.267 |
| FT + TTA | **0.764** | 0.687 | 0.823 | 0.681 | – | – | – | – |

## 3. MoCo v3

Contrastive SSL on ~14.8k unlabelled SICAPv2 patches.

| Eval | Acc | Macro-F1 | QWK | Bal. | NC rec. | G3 rec. | G4 rec. | G5 rec. |
|---|---|---|---|---|---|---|---|---|
| k-NN (frozen) | 0.650 | 0.526 | 0.729 | 0.535 | 0.950 | 0.387 | 0.692 | 0.112 |
| FT | 0.680 | 0.589 | 0.785 | 0.583 | 0.949 | 0.445 | 0.709 | 0.228 |
| FT + TTA | 0.680 | 0.588 | 0.787 | 0.583 | – | – | – | – |

## 4. DINO (base, ours)

DINO SSL on ~14.8k unlabelled SICAPv2 patches.

| Eval | Acc | Macro-F1 | QWK | Bal. | NC rec. | G3 rec. | G4 rec. | G5 rec. |
|---|---|---|---|---|---|---|---|---|
| k-NN (frozen) | 0.658 | 0.569 | 0.725 | 0.568 | 0.935 | 0.476 | 0.657 | 0.203 |
| FT (224px) | 0.740 | 0.695 | 0.826 | 0.690 | **0.974** | 0.644 | 0.686 | **0.457** |
| FT + TTA | 0.743 | **0.696** | 0.829 | **0.691** | – | – | – | 0.453 |
| FT + TTA + G5 bias (+0.1) | 0.743 | 0.696 | 0.829 | – | – | – | – | 0.453 |
| FT 448px | 0.680 | 0.605 | 0.798 | – | – | – | – | 0.293 |
| FT 448px + TTA | 0.688 | 0.615 | 0.802 | – | – | – | – | 0.310 |
| FT 448px + TTA + G5 bias (−0.8) | 0.681 | 0.596 | 0.797 | – | – | – | – | 0.237 |
| *`val1`: FT* | *0.754* | *0.694* | *0.798* | – | – | – | – | *0.41* |

## 5. DINO from ImageNet

DINO SSL continued from ImageNet-1k weights (100 SSL epochs).

| Eval | Acc | Macro-F1 | QWK | Bal. | NC rec. | G3 rec. | G4 rec. | G5 rec. |
|---|---|---|---|---|---|---|---|---|
| k-NN (frozen) | 0.690 | 0.585 | 0.765 | – | – | – | – | – |
| FT | 0.749 | 0.674 | 0.846 | 0.665 | 0.967 | 0.606 | 0.767 | 0.319 |
| FT + TTA | 0.746 | 0.676 | **0.851** | 0.668 | – | – | – | 0.328 |
| *`val1`: FT* | *0.787* | *0.742* | *0.834* | – | – | – | – | *0.55* |

## Summary

- **Best QWK:** DINO from ImageNet (0.851 with TTA).
- **Best macro-F1, balanced accuracy, G5 recall:** base DINO.
- **Best accuracy, G4 recall:** ImageNet.
