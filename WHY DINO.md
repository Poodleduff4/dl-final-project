# Why DINO? Choosing a Self-Supervised Objective for SICAPv2

This note explains why self-distillation with no labels (DINO) [1] was chosen for self-supervised pretraining in this project, instead of the contrastive alternatives SimCLR [2] and MoCo [3], [4]. The setting is as follows. A backbone is pretrained from random initialization on unlabeled prostate H&E patches from SICAPv2 [5], a dataset on the order of 10⁴ patches. Training runs on a single GPU with a batch size of 128. The learned representation is then evaluated for Gleason grading.

## 1. Method Overview

**SimCLR** [2] encodes two augmented views of each image with a shared encoder and minimizes the InfoNCE loss. Each positive pair is contrasted against the other 2(N−1) views in the batch, which serve as negatives. Representation collapse is prevented only by these negatives.

**MoCo** [3], [4] keeps the contrastive objective but separates the number of negatives from the batch size. Keys come from a momentum (EMA) encoder and are stored in a FIFO queue, typically holding 65,536 entries. MoCo v3 [6] removes the queue and adapts the framework to Vision Transformers (ViTs), and it reports training instabilities in that setting.

**DINO** [1] discards negatives entirely. A student network is trained to match the output distribution of an EMA teacher over K learned prototypes, using the cross-entropy H(P_t, P_s). Collapse is avoided by two opposing operations on the teacher output: *centering* (subtracting a running mean of the logits) and *sharpening* (a low softmax temperature). Training uses *multi-crop* [7]. The teacher sees only the two global views (224 px). The student sees those and N additional low-resolution local views (96 px), and must predict the teacher's assignment for each global view from every other view.

The present implementation follows [1]. It uses 8 local crops and K = 8192 prototypes, a teacher temperature warmed up from 0.04 to 0.07, and a student temperature of 0.1. It also adds the KoLeo regularizer [8], as in DINOv2 [9], to encourage a uniform spread of features within each batch.

## 2. Comparison for the Target Setting

| Criterion | SimCLR [2] | MoCo v2 [4] | DINO [1] |
|---|---|---|---|
| Collapse prevention | In-batch negatives | Queued negatives | Centering + sharpening |
| Sensitivity to batch size | High | Low | Low |
| False-negative exposure | High | High | None (no negatives) |
| Local-to-global correspondence | No (2 global views) | No (2 global views) | Yes (multi-crop) |
| Number of sensitive hyperparameters | Low | Low | High |
| Typical backbone | ResNet | ResNet | ViT (ResNet supported) |

### 2.1 Batch Size and Compute

SimCLR's performance degrades considerably at small batch sizes because the number of negatives scales with the batch [2]. At N = 128, each anchor is contrasted against only 254 negatives. MoCo was designed specifically to remove this dependence [3]. DINO has no negatives and is reported to remain effective at a batch size of 128 [1]. This makes both MoCo and DINO viable on a single GPU, while SimCLR is at a disadvantage.

### 2.2 False Negatives in Histopathology

Contrastive objectives treat every other image as a negative. When semantically equivalent samples are pushed apart in this way, the representation is biased [10]. This problem is acute in histopathology. Patches of the same Gleason pattern, of benign stroma, or from the same slide are often visually near-identical, so a large fraction of negatives are false negatives. Repelling them conflicts directly with the class structure that downstream grading depends on. DINO's objective only requires views to agree on a soft prototype assignment, so similar patches are free to share prototypes. This inductive bias is better aligned with the data.

### 2.3 Local-to-Global Correspondence

Gleason grading is fundamentally a judgment about local glandular architecture and nuclear morphology aggregated over a region. Multi-crop training requires the student to infer the global-view assignment from a 96 px local crop. This explicitly encourages features that capture diagnostically relevant local structure. Multi-crop can be retrofitted to contrastive methods [7], but it is integral to DINO and adds little compute: under a ViT-S/16, a 96 px crop yields 36 tokens, compared with 196 for a 224 px crop.

### 2.4 Interpretability

Self-attention maps from the CLS token of DINO-trained ViTs segment salient structure without supervision [1]. In H&E images, this provides a qualitative check that the model attends to glands and nuclei rather than to stain or acquisition artefacts. Contrastively trained CNNs offer no direct equivalent.

### 2.5 Precedent in Computational Pathology

In-domain self-supervised pretraining has been shown to outperform ImageNet transfer for histopathology. This has been demonstrated with SimCLR [11] and in a benchmark of MoCo v2, SwAV, Barlow Twins, and DINO, which additionally found domain-specific augmentations to be beneficial [12]. Recent large-scale pathology foundation models, such as UNI [13] and Virchow [14], are trained with the DINOv2 objective [9]. DINO is therefore consistent with current practice in the field.

## 3. Limitations and Mitigations

- **Data requirements of ViTs.** ViTs lack the inductive biases of CNNs and are known to require large datasets [15]. 10⁴ patches is a small corpus for training a ViT from scratch. The codebase therefore also supports a ResNet-50 backbone, and MoCo v2 with a ResNet-50 is the most appropriate baseline at this scale.
- **Training stability.** DINO is sensitive to the teacher temperature, the EMA schedule, and the prototype count. It can also collapse without the loss signalling it [1]. Feature standard deviation and periodic kNN accuracy are logged as collapse monitors. For a dataset of this size, K = 8192 may leave many prototypes unused, and smaller values (1024–4096) are a reasonable ablation.
- **Augmentation design.** In H&E, colour carries diagnostic information. Colour jitter is therefore milder than in [1], and is supplemented with HED-space stain jitter to model inter-laboratory variation [16].

## 4. Conclusion

DINO is preferred for this project because it removes the reliance on negatives. That avoids both the batch-size constraint of SimCLR and the false-negative problem of contrastive methods on histology. Its multi-crop objective also matches the local-to-global character of Gleason grading. The principal risk is the data requirement of ViTs at this dataset size. A MoCo v2 baseline with a ResNet-50, using identical augmentations and evaluation (kNN and linear probe), is therefore recommended as a controlled comparison.

## References

[1] M. Caron, H. Touvron, I. Misra, H. Jégou, J. Mairal, P. Bojanowski, and A. Joulin, "Emerging properties in self-supervised vision transformers," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 9650–9660.

[2] T. Chen, S. Kornblith, M. Norouzi, and G. Hinton, "A simple framework for contrastive learning of visual representations," in *Proc. 37th Int. Conf. Mach. Learn. (ICML)*, 2020, pp. 1597–1607.

[3] K. He, H. Fan, Y. Wu, S. Xie, and R. Girshick, "Momentum contrast for unsupervised visual representation learning," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 9729–9738.

[4] X. Chen, H. Fan, R. Girshick, and K. He, "Improved baselines with momentum contrastive learning," arXiv:2003.04297, 2020.

[5] J. Silva-Rodríguez, A. Colomer, M. A. Sales, R. Molina, and V. Naranjo, "Going deeper through the Gleason scoring scale: An automatic end-to-end system for histology prostate grading and cribriform pattern detection," *Comput. Methods Programs Biomed.*, vol. 195, Art. no. 105637, 2020.

[6] X. Chen, S. Xie, and K. He, "An empirical study of training self-supervised vision transformers," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 9640–9649.

[7] M. Caron, I. Misra, J. Mairal, P. Goyal, P. Bojanowski, and A. Joulin, "Unsupervised learning of visual features by contrasting cluster assignments," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 9912–9924.

[8] A. Sablayrolles, M. Douze, C. Schmid, and H. Jégou, "Spreading vectors for similarity search," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.

[9] M. Oquab *et al.*, "DINOv2: Learning robust visual features without supervision," *Trans. Mach. Learn. Res.*, 2024.

[10] C.-Y. Chuang, J. Robinson, Y.-C. Lin, A. Torralba, and S. Jegelka, "Debiased contrastive learning," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 8765–8775.

[11] O. Ciga, T. Xu, and A. L. Martel, "Self supervised contrastive learning for digital histopathology," *Mach. Learn. Appl.*, vol. 7, Art. no. 100198, 2022.

[12] M. Kang, H. Song, S. Park, D. Yoo, and S. Pereira, "Benchmarking self-supervised learning on diverse pathology datasets," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023, pp. 3344–3354.

[13] R. J. Chen *et al.*, "Towards a general-purpose foundation model for computational pathology," *Nat. Med.*, vol. 30, no. 3, pp. 850–862, 2024.

[14] E. Vorontsov *et al.*, "A foundation model for clinical-grade computational pathology and rare cancers detection," *Nat. Med.*, vol. 30, no. 10, pp. 2924–2935, 2024.

[15] A. Dosovitskiy *et al.*, "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.

[16] D. Tellez *et al.*, "Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology," *Med. Image Anal.*, vol. 58, Art. no. 101544, 2019.
