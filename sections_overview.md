# DL Final Project Paper

## Sections
### Section 1
- Talk about the gleeson scale a little bit and how it was developed. 
- Public datasets are small, but unlabelled are large.
- use SSL to address the small amount of labelled data. Contrastive methods are common in pathology.
	- Drawbacks are: need for negs+large batches, false negatives in similar tissue patches
- We propose DINO whichprovides the folloing:
	- why to prefer self-distillation over contrastive learning for overlapping patch-level histology pretraining
	- evaluations on SICAPv2 under frozen kNN and FT models, with rand and ImageNet inits.

### Section 2
A: Automated gleeson grading using supervised CNN and work by dataset publishers.

B: Contrastive SSL
Keep to compare both contrastive learning methods

C: Non-Contrastive + Self-distillations methods
- Compare methods SimCLR, MoCo, DINO

## Seciton 3
A: Why DINO over contrastive learning
- In contrastive learning, classes are seperated by pushing each image away fro every other image in the batch. In patches that are not IID, sharing overlapping areas and patient. These are the only emchanisms that prevent collapse. DINO instead uses sharpening and centering of the teacher output and uses no negatives. SimCLR is bad at small batch sizes. MoCO needs negatives and large batch size. DINO, with no negs, is good at small batch size.
