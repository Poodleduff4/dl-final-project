# Experiment Log

All runs fine-tune the same SSL backbone (`runs/dino_vits/checkpoint.pt`, DINO ViT-S/16, 300 epochs). Every fine-tune uses identical hyperparameters (50 epochs, batch 64, lr 5e-4 at bs 256, layer decay 0.65, drop path 0.1, label smoothing 0.1, class-weighted CE) unless noted.

- Test results are on the official SICAPv2 test split (2,122 patches: NC 644, G3 393, G4 853, G5 232) and use the last epoch.
- The test set was never used for tuning; the G5 bias was tuned on the `val1` fold.
- Each evaluation is also logged as a JSON row in `runs/results.jsonl`. Reproduce with `uv run eval-finetune --run <run> [--tta] [--bias-from <val run>]`.

## Results (official test split)

| # | Experiment | Acc | Macro F1 | QWK | G4 recall | G5 recall |
|---|---|---|---|---|---|---|
| 0 | Frozen SSL, kNN (reference) | 0.658 | 0.569 | 0.725 | 0.657 | 0.203 |
| 1 | **Baseline:** fine-tune at 224px | 0.740 | 0.695 | 0.826 | 0.686 | 0.457 |
| 2 | + TTA (8 flips/rotations) | **0.743** | **0.696** | **0.829** | 0.693 | 0.453 |
| 3 | + TTA + G5 bias (tuned on val1: +0.1) | 0.743 | 0.696 | 0.829 | 0.693 | 0.453 |
| 4 | Fine-tune at 448px | 0.681 | 0.605 | 0.798 | 0.657 | 0.293 |
| 5 | 448px + TTA | 0.688 | 0.615 | 0.802 | 0.662 | 0.310 |
| 6 | 448px + TTA + G5 bias (tuned on val1: −0.8) | 0.681 | 0.596 | 0.797 | 0.666 | 0.237 |
| 7 | **ImageNet-init** fine-tune at 224px (DeiT-S, no SSL) | 0.755 | 0.669 | 0.820 | 0.794 | 0.267 |
| 8 | ImageNet-init + TTA | 0.764 | 0.687 | 0.823 | 0.781 | 0.306 |
| 9 | **Random-init** fine-tune at 224px (no pretraining) | 0.651 | 0.586 | 0.678 | 0.642 | 0.284 |
| 10 | Random-init + TTA | 0.685 | 0.626 | 0.722 | 0.678 | 0.328 |
| 11 | **Ensemble** SSL (#1) + ImageNet (#7), both TTA, equal weights | 0.762 | **0.713** | **0.842** | 0.707 | 0.448 |
| 12 | **SSL continued from ImageNet** (DINO on SICAPv2 from DeiT-S weights, 100 ep) fine-tune 224px | 0.749 | 0.674 | 0.846 | 0.767 | 0.319 |
| 13 | SSL-from-ImageNet + TTA | 0.746 | 0.676 | **0.851** | 0.743 | 0.328 |

### Confusion matrices (rows = true NC, G3, G4, G5)

| Baseline 224px (#1) | 224px + TTA (#2) | 448px + TTA (#5) |
|---|---|---|
| `[627, 6, 10, 1]` | `[628, 5, 11, 0]` | `[632, 6, 6, 0]` |
| `[51, 253, 83, 6]` | `[57, 253, 77, 6]` | `[66, 190, 126, 11]` |
| `[41, 189, 585, 38]` | `[39, 183, 591, 40]` | `[36, 217, 565, 35]` |
| `[1, 4, 121, 106]` | `[1, 5, 121, 105]` | `[1, 4, 155, 72]` |

## Step 1: Test-time augmentation and G5 decision bias

**TTA:**
- Averaging softmax over the 8 dihedral transforms gives a small, consistent gain: +0.3 pt accuracy and +0.004 QWK at 224px; +0.7 pt accuracy and +0.004 QWK at 448px.
- It is free at training time and costs 8× at inference.
- Keep it.

**G5 bias:**
- A constant added to the G5 log-probability, grid-searched over [−2, 4] to maximise macro F1 on the `val1` held-out fold. This required separate fine-tunes on `val1` (`runs/dino_vits/ft_val1`, `runs/dino_vits/ft448_val1`).
- At 224px the tuned bias is +0.1, essentially zero. It does not change a single test prediction.
- At 448px it is −0.8, which *lowers* G5 recall and hurts on test.
- So the model's G4/G5 decision threshold is already roughly optimal on validation data. The low test G5 recall is a feature-quality problem, not a calibration problem.
- On `val1`, G5 recall is 0.41 (224px) and 0.41 (448px), similar to test.
- Drop the bias.

## Step 2: Higher input resolution (448px)

Fine-tuning at 448px (patches resized from 512 instead of to 224; same hyperparameters, batch 64) was **worse on test on every metric**:
- QWK fell from 0.826 to 0.798, and G5 recall from 0.457 to 0.293.
- Not end-of-training noise: over epochs 6–50 its test QWK stayed in 0.779–0.805, while the 224px run stayed in 0.804–0.847.
- Train loss is the same (0.488 against 0.487), so it fits the training set equally well but generalises worse.
- On `val1` the two resolutions are about equal (acc 0.750 against 0.754, QWK 0.785 against 0.799), with 224px still slightly ahead.

**Likely cause: scale mismatch with the SSL backbone.**
- During DINO pretraining, global crops covered 32–100% of a 512px patch and were resized to 224px, i.e. an effective magnification of roughly 4.4×–7.7× (from the native 10×).
- At 448px the network sees tissue at 8.75×, outside the range its features were learned at.
- With layer-wise lr decay 0.65 the early layers barely adapt during fine-tuning, so the backbone cannot re-learn finer-scale features.
- The extra resolution therefore isn't usable without matching the pretraining scale.

**Caveats:**
- Each configuration is a single run with no fixed seed, so run-to-run variance is unmeasured.
- The `val1` held-out patients were part of the unlabelled SSL pool, since SSL only excluded the official test patients. This may make `val1` numbers slightly optimistic.

## Step 3: Initialisation baselines (random init vs ImageNet init)

Two controls for the SSL backbone, fine-tuned with the **same recipe as #1** (50 epochs, batch 64, lr 5e-4 at bs 256, drop path 0.1, label smoothing 0.1, class-weighted CE, 224px, last epoch reported):
- **ImageNet init** (`runs/imagenet_vits/ft`): timm `deit_small_patch16_224.fb_in1k`, a supervised ImageNet-1k ViT-S/16. It has the same architecture as our backbone and uses the same ImageNet mean/std normalisation as our transforms. Layer decay 0.65, as for SSL. Run with `uv run finetune --init imagenet --out runs/imagenet_vits/ft`.
- **Random init** (`runs/random_vits/ft`): ViT-S/16 trained from scratch on the labelled training set only. Layer decay 1.0, since there are no pretrained layers to protect. Run with `uv run finetune --init random --arch vit_small --out runs/random_vits/ft`.

| Init | Acc | Macro F1 | QWK | Balanced acc | G5 recall |
|---|---|---|---|---|---|
| Random (#9) | 0.651 | 0.586 | 0.678 | 0.583 | 0.284 |
| ImageNet (#7) | **0.755** | 0.669 | 0.820 | 0.663 | 0.267 |
| SICAPv2 SSL (#1) | 0.740 | **0.695** | **0.826** | **0.690** | **0.457** |

Confusion matrices without TTA (rows = true NC, G3, G4, G5):

| Random init (#9) | ImageNet init (#7) |
|---|---|
| `[551, 36, 54, 3]` | `[608, 24, 10, 2]` |
| `[70, 216, 99, 8]` | `[47, 255, 82, 9]` |
| `[62, 193, 548, 50]` | `[30, 91, 677, 55]` |
| `[23, 14, 129, 66]` | `[4, 16, 150, 62]` |

**Findings:**
- **Pretraining matters a lot.** Both pretrained inits beat random init by about 0.14–0.15 QWK and 0.08–0.11 macro F1. A ViT trained only on the ~10k labelled patches is clearly data-starved.
- **SSL on SICAPv2 and ImageNet init are close on the ordinal metric:** QWK 0.826 against 0.820 (and 0.829 against 0.823 with TTA). That gap is within the epoch-to-epoch noise seen earlier, so the two are effectively tied on QWK.
- **They differ in which classes they get right:**
  - ImageNet init is better on G4 (recall 0.79 against 0.69). Far fewer G4 patches are predicted as G3 (91 against 189), which gives it the higher accuracy, since G4 is the largest class.
  - SSL init is much better on G5 (recall 0.46 against 0.27) and NC (0.97 against 0.94). This gives it the higher macro F1 and balanced accuracy (+0.03).
  - So in-domain SSL on 14.8k patches matches supervised ImageNet-1k pretraining on 1.28M images overall, and gives notably better minority-class (G5) detection.
- **TTA helps the weaker models more:** +0.04 QWK for random init, +0.003 for ImageNet init.

**Caveats:**
- Each configuration is a single unseeded run.
- The random-init run was still improving at epoch 50 (train loss 0.61, against about 0.49 for the pretrained inits), and the recipe was tuned for fine-tuning, not training from scratch. It is a fair "same budget" control, but not the best a from-scratch ViT could do.
- ImageNet init was not given its own hyperparameter search either.

## Step 4: Improvement experiments

Choices are made on the `val1` fold (or fixed in advance); test numbers are reported but never used for selection.

### 4a. Ensemble of SSL and ImageNet fine-tunes (#11)

- Equal-weight average of the TTA softmax of #1 and #7, with no tuned weights. Run with `uv run eval-ensemble --runs runs/dino_vits/ft runs/imagenet_vits/ft --tta --name ...`.
- **Test: acc 0.762, macro F1 0.713, QWK 0.842.** This is the best macro F1 and QWK so far: +0.013 QWK and +0.017 macro F1 over SSL + TTA (#2).
- It keeps SSL's NC (0.98) and G5 (0.45) recall and gains on G3 (0.71, the best of any run). G4 recall (0.71) sits between the two members.
- Confusion: `[631, 3, 10, 0] / [48, 279, 60, 6] / [34, 169, 603, 47] / [2, 3, 123, 104]`.
- This confirms the two initialisations make complementary errors. The cost is 2× inference.

### 4b. Domain-adaptive SSL: DINO continued from ImageNet weights (#12, #13)

**Setup** (`runs/dino_vits_in1k`):
- DINO on the same SICAPv2 pool (test patients excluded), with the backbone initialised from DeiT-S (`deit_small_patch16_224.fb_in1k`).
- 100 epochs, lr 2.5e-4 at bs 256 (half the from-scratch lr, to limit forgetting), batch 96, otherwise as the original SSL run. These settings were fixed in advance.
- Then the standard fine-tune recipe (#1).
- Run with `uv run ssl-pretrain --out runs/dino_vits_in1k --init-weights deit_small_patch16_224.fb_in1k --epochs 100 --batch-size 96 --lr 2.5e-4`.

**Frozen features:**
- kNN QWK reaches 0.78 by epoch 19–29, then drifts down to 0.765 at epoch 100. kNN macro F1 falls from 0.65 to 0.585 over the same span.
- The end point is still better than the from-scratch SSL backbone (kNN QWK 0.725, macro F1 0.569).
- The early peak suggests a shorter run (about 30 epochs) or a lower lr would keep more of the ImageNet features. That should be checked on a val fold, not read off this test-monitored curve.

**Fine-tuned (test):**
- **QWK 0.846, or 0.851 with TTA: the best single model on QWK** (+0.020 over from-scratch SSL, +0.026 over ImageNet init).
- G4 recall 0.77 and NC 0.97 are strong, and few G4 patches are predicted as G3.
- But **G5 recall is only 0.32**: G5→G4 is 156 of 232. Macro F1 (0.674) is therefore lower than from-scratch SSL (0.695).
- Its behaviour is close to ImageNet init (#7): better ordering of the large classes, worse on the rare most-severe class.
- Fine-tune test QWK over epochs 5–49 stayed in 0.84–0.87, above the from-scratch SSL range (0.80–0.85), so the gain is not a last-epoch fluke.

### 4c. Label noise and ordinal targets (val1 selection, no test run)

**Options added to `finetune.py`:**
- `--targets soft`: grade fractions from the masks.
- `--sord-sigma`: SORD ordinal soft targets.
- `--coverage-weight`: down-weights cancer patches with little annotated area.

**Mask decoding** (`data/soft_labels.py`, cache `runs/cache/soft_labels.csv`):
- The masks are not the 0–3 codes in the readme. They are 8-bit grayscale: 0 = unannotated, 50 = G3, 100 = G4, 150 = G4 cribriform, 200 = G5. Some slides use shifted levels (65 / 85 / 165 / 185), and values below 30 are edge artefacts.
- Majority vote over the decoded masks reproduces the official labels for 99.9% of train and 100% of test cancer patches.

**What the masks show:**
- Mixed-grade patches are rare: only 9% of train cancer patches have under 90% of their graded area in one grade.
- Low annotation coverage is common: the median cancer patch is 31% annotated, and 17.5% are under 10% annotated.

**Selection on `val1`** (original SSL backbone, standard recipe, mean of the last 5 epochs):

| Variant | Acc | Macro F1 | QWK | G5 recall (last ep.) |
|---|---|---|---|---|
| Baseline (hard labels, label smoothing 0.1) | 0.754 | 0.694 | **0.798** | 0.41 |
| Soft grade labels | 0.756 | **0.700** | 0.787 | 0.42 |
| SORD (σ = 0.5) | 0.751 | 0.673 | 0.782 | 0.29 |
| Soft + SORD | 0.752 | 0.686 | 0.793 | 0.32 |
| Soft + SORD + coverage weight (0.2) | 0.756 | 0.680 | 0.795 | 0.30 |

**Findings:**
- **No variant beats the baseline, so none is adopted and nothing was run on test.**
- SORD consistently hurts G5. G5 is the top class, so ordinal smoothing moves its probability mass towards G4, which compounds the main existing error.
- Soft labels slightly help macro F1 (+0.006) but cost QWK (−0.011). Both differences are within plausible seed noise.
- Mixing is too rare in SICAPv2 for these targets to matter much.
- The coverage-noise hypothesis is not confirmed by this run either. Note that the down-weighting was mild: a floor of 0.25 and a threshold of 0.2.

### 4d. Fine-tuning recipe and backbone choice (val1 selection, no test run)

**Setup:**
- New `finetune.py` options: `--ema`, `--lp-epochs` (LP-FT), `--sampler balanced`, and `--max-steps` (for smoke tests).
- Each recipe variant changes one setting from the standard recipe, using the original SSL backbone. The two backbone rows use the standard recipe.
- Runs are in `runs/step4_val1/`. Numbers are the mean of the last 5 epochs on `val1`.

| Variant | Acc | Macro F1 | QWK | G5 recall (last ep.) |
|---|---|---|---|---|
| Baseline: from-scratch SSL backbone | 0.754 | 0.694 | 0.798 | 0.41 |
| EMA 0.999 | 0.746 | 0.676 | 0.793 | 0.35 |
| LP-FT (5 head-only epochs) | 0.756 | 0.696 | 0.803 | 0.39 |
| Class-balanced sampler | 0.753 | 0.682 | 0.807 | 0.34 |
| Layer decay 0.75 | 0.755 | 0.677 | 0.815 | 0.30 |
| 20 epochs | 0.741 | 0.681 | 0.766 | 0.45 |
| *Backbone:* SSL continued from ImageNet (4b) | **0.787** | **0.742** | **0.834** | **0.55** |
| *Backbone:* ImageNet init (DeiT-S) | 0.756 | 0.690 | 0.785 | 0.36 |

**Recipe findings:**
- No recipe change gives a clear gain.
- Layer decay 0.75 and the balanced sampler raise QWK slightly (+0.017 and +0.009), but both lower G5 recall. This is the same QWK-versus-G5 trade-off seen throughout, and both gains are within plausible seed noise.
- LP-FT is neutral and EMA is slightly negative.
- 20 epochs is clearly worse (−0.03 QWK), so the 50-epoch schedule stays.
- **The recipe is left unchanged.**

**Backbone findings:**
- SSL continued from ImageNet is the only change with a large effect on `val1`: +0.036 QWK and +0.048 macro F1, with G5 recall *higher* than baseline (0.55 against 0.41).
- On test, however, its G5 recall was much lower (0.32, #12). The two evaluations disagree on G5.
- Caveat: `val1` patients were in the unlabelled SSL pool for both SSL backbones but not for ImageNet init, so `val1` flatters the SSL rows.
- Taken together, domain-adaptive SSL looks like a real improvement in overall grading (it wins on QWK on both `val1` and test), but its effect on G5 is unresolved.
- On `val1`, ImageNet init ranks below both SSL backbones.

**Step 5 (fold ensemble) was not run.** No recipe change was worth carrying forward, and the decision is to report the from-scratch DINO model as the first iteration (see conclusions).

## Conclusions and next steps

**First-iteration model to report:** from-scratch DINO ViT-S/16, fine-tuned at 224px with TTA (#2): acc 0.743, macro F1 0.696, QWK 0.829.
- **Against the baselines:** it beats random init by about 0.15 QWK and ties ImageNet init on QWK. It is better than ImageNet init on macro F1, balanced accuracy and especially G5 recall (0.46 against 0.27), and worse on G4 recall and accuracy.
- **Interpretation:** in-domain SSL on about 15k patches is competitive with supervised ImageNet-1k pretraining and finds the rarest, most severe grade better.
- Confirm with multiple seeds before calling it a win.

**Further experiments**, modest or negative, summarised:
- **Ensemble** of the SSL and ImageNet fine-tunes (#11): +0.013 QWK and +0.017 macro F1, at 2× inference cost.
- **DINO continued from ImageNet weights** (#13): best single-model QWK (0.851), and the largest `val1` gain of any change. But test G5 recall is low (0.32). It is the most promising direction for a second iteration.
- **Mask-derived soft labels, SORD ordinal targets and coverage weighting:** no `val1` gain. SORD hurts G5.
- **Recipe tweaks** (EMA, LP-FT, balanced sampler, layer decay 0.75, shorter schedule): no clear `val1` gain.
- **448px fine-tuning:** worse, likely because of a scale mismatch with the 224px SSL pretraining.

**Open issues and next steps:**
- **G5 recall is still the main weakness.** Calibration, resolution, ordinal targets and recipe changes did not fix it.
- **Higher resolution needs a matching backbone:** pretrain SSL at 448px (or with less downscaling) before fine-tuning at 448px.
- **Domain-adaptive SSL** (from ImageNet weights) is worth a shorter run: its kNN peaked at about epoch 20–30. Then resolve its `val1`/test disagreement on G5.
- **Measure seed variance** (3 seeds, or all 4 folds) before trusting differences under about 0.02 QWK.
- **For a clean `val1`, exclude `val1` patients from the SSL pool.**
