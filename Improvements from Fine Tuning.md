# Improvements from Fine Tuning

This compares the self-supervised DINO ViT-S/16 backbone (`runs/dino_vits/checkpoint.pt`) evaluated frozen with a kNN classifier against the same backbone after supervised end-to-end fine-tuning (`runs/dino_vits/ft`). Both use the official SICAPv2 train/test partition, and the test patients were never seen during SSL pretraining.

## Setup

| | Frozen SSL (kNN) | Fine-tuned |
|---|---|---|
| Backbone | DINO ViT-S/16, 300 epochs SSL, batch 96 | same, initialised from the SSL teacher |
| Classifier | weighted kNN (k=20, cosine, T=0.07) | linear head, trained end-to-end |
| Training | none on labels | 50 epochs, AdamW, lr 1.25e-4 (bs 64), layer decay 0.65, drop path 0.1, label smoothing 0.1, class-weighted CE |
| Input | 224×224 (resized from 512×512 patches at 10×) | same |

Test set: 2,122 patches (NC 644, G3 393, G4 853, G5 232).

## Headline metrics

| Metric | Frozen SSL kNN | Fine-tuned | Change |
|---|---|---|---|
| Accuracy | 0.658 | **0.740** | +0.082 |
| Macro F1 | 0.569 | **0.695** | +0.126 |
| Quadratic weighted kappa | 0.725 | **0.826** | +0.101 |

Metrics are from the last fine-tuning epoch (no test-set checkpoint selection).

## Per-class results

| Class | Precision (kNN → FT) | Recall (kNN → FT) | F1 (kNN → FT) |
|---|---|---|---|
| NC | 0.763 → 0.871 | 0.935 → 0.974 | 0.840 → 0.919 |
| G3 | 0.465 → 0.560 | 0.476 → 0.644 | 0.470 → 0.599 |
| G4 | 0.650 → 0.732 | 0.657 → 0.686 | 0.653 → 0.708 |
| G5 | 0.681 → 0.702 | 0.203 → 0.457 | 0.312 → 0.554 |

Every class improves on every metric. The largest gains are G5 recall (+0.25, more than doubled) and G3 recall (+0.17).

## Confusion matrices

Rows are the true class, columns the prediction.

**Frozen SSL kNN**

| | NC | G3 | G4 | G5 |
|---|---|---|---|---|
| **NC** | 602 | 13 | 29 | 0 |
| **G3** | 100 | 187 | 105 | 1 |
| **G4** | 72 | 200 | 560 | 21 |
| **G5** | 15 | 2 | 168 | 47 |

**Fine-tuned**

| | NC | G3 | G4 | G5 |
|---|---|---|---|---|
| **NC** | 627 | 6 | 10 | 1 |
| **G3** | 51 | 253 | 83 | 6 |
| **G4** | 41 | 189 | 585 | 38 |
| **G5** | 1 | 4 | 121 | 106 |

What changed:

- **Cancer vs. non-cancer is largely solved.** Cancer patches predicted as NC fell from 187 to 93, and NC patches predicted as cancer fell from 42 to 17.
- **G5 is still mostly called G4.** G5 → G4 fell from 168 (72%) to 121 (52%), but this remains the largest single error relative to class size. G4 → G5 rose slightly (21 → 38), so the model trades a little G5 precision for recall.
- **G3/G4 confusion remains.** G4 → G3 is essentially unchanged (200 → 189), and G3 → G4 improved (105 → 83).
- **Most remaining errors are between adjacent grades.** This is why QWK (0.826) is much higher than accuracy (0.740).

## Training dynamics

- Almost all the test-metric gain happens within the first ~5 fine-tuning epochs. The metrics are flat afterwards (QWK ranges about 0.81–0.85).
- Train loss settles at about 0.49, the floor set by label smoothing, so the run converged without obvious overfitting.
- A shorter schedule would likely give the same result. It should be chosen on the `val1`–`val4` folds, not the test curve.

## Feature space

- **Frozen SSL features** (t-SNE) already group NC separately and form G5-rich clusters, even though labels were never used. However, the many small clusters suggest patient- or slide-level structure.
- **After fine-tuning**, NC and cancer separate cleanly and G5 forms its own groups. G3 and G4 remain intermixed.

## Error analysis

- Among the most confident errors, many are "true G4 → predicted NC" with p ≈ 0.8. These patches are mostly stroma with few or no glands.
- This is consistent with patch labels inherited from region-level annotations, so some of the remaining error may be label noise rather than model failure.

## Figures

- `runs/dino_vits/viz/`: SSL run (training curves, kNN confusion, t-SNE, attention, nearest neighbours)
- `runs/dino_vits/ft/viz/curves.png`: fine-tuning loss and per-epoch test metrics against the kNN baseline
- `runs/dino_vits/ft/viz/confusion.png`: kNN and fine-tuned confusion matrices side by side
- `runs/dino_vits/ft/viz/per_class.png`: per-class precision / recall / F1
- `runs/dino_vits/ft/viz/tsne.png`: frozen SSL and fine-tuned feature space
- `runs/dino_vits/ft/viz/errors.png`: most confident test errors
- `runs/dino_vits/ft/viz/attention.png`: fine-tuned CLS attention on the same patches as the SSL figure

Regenerate with `uv run visualize-ssl --run runs/dino_vits` and `uv run visualize-finetune --run runs/dino_vits/ft`.
