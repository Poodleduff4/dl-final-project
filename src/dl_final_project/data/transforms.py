"""Augmentations for histology patches: 90° rotations, HED stain jitter, and DINO multi-crop."""

import random

import torch
from PIL import Image
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Ruifrok & Johnston H&E-DAB stain vectors (same as skimage.color.rgb_from_hed)
_RGB_FROM_HED = torch.tensor([
    [0.65, 0.70, 0.29],
    [0.07, 0.99, 0.11],
    [0.27, 0.57, 0.78],
])
_HED_FROM_RGB = torch.linalg.inv(_RGB_FROM_HED)


class RandomRot90:
    """Rotate by a random multiple of 90°. Lossless for square patches (no black corners)."""

    def __call__(self, img):
        k = random.randint(0, 3)
        if k == 0:
            return img
        if isinstance(img, Image.Image):
            return img.rotate(90 * k)
        return torch.rot90(img, k, dims=(-2, -1))


class HEDJitter:
    """Stain augmentation (Tellez et al. 2018): perturb each H/E/D channel in optical-density space.

    Operates on a float tensor in [0, 1] of shape (3, H, W), before normalization.
    """

    def __init__(self, sigma: float = 0.05, p: float = 0.8):
        self.sigma = sigma
        self.p = p

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        c, h, w = img.shape
        od = -torch.log(img.clamp_min(1e-6)).reshape(3, -1)
        stains = _HED_FROM_RGB.T @ od
        alpha = 1 + (torch.rand(3, 1) * 2 - 1) * self.sigma
        beta = (torch.rand(3, 1) * 2 - 1) * self.sigma
        od = _RGB_FROM_HED.T @ (stains * alpha + beta)
        return torch.exp(-od).reshape(c, h, w).clamp(0, 1)


class MultiCropTransform:
    """DINO-style multi-crop: 2 global views + ``n_local`` small local views per image.

    Colour augmentation is milder than natural-image DINO (colour carries diagnostic signal in
    H&E), and HED jitter is added to simulate stain variation between labs/scanners.
    """

    def __init__(
        self,
        global_size: int = 224,
        local_size: int = 96,
        n_local: int = 8,
        global_scale: tuple[float, float] = (0.32, 1.0),
        local_scale: tuple[float, float] = (0.05, 0.32),
    ):
        normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

        def view(size, scale, blur_p, solarize_p):
            return T.Compose([
                T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                HEDJitter(sigma=0.05, p=0.8),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                RandomRot90(),
                T.RandomApply([T.ColorJitter(0.2, 0.2, 0.1, 0.05)], p=0.8),
                T.RandomGrayscale(p=0.1),
                T.RandomApply([T.GaussianBlur(kernel_size=9 if size < 128 else 23, sigma=(0.1, 2.0))], p=blur_p),
                T.RandomSolarize(threshold=0.5, p=solarize_p),
                normalize,
            ])

        self.global1 = view(global_size, global_scale, blur_p=1.0, solarize_p=0.0)
        self.global2 = view(global_size, global_scale, blur_p=0.1, solarize_p=0.2)
        self.local = view(local_size, local_scale, blur_p=0.5, solarize_p=0.0)
        self.n_local = n_local

    def __call__(self, img: Image.Image) -> list[torch.Tensor]:
        crops = [self.global1(img), self.global2(img)]
        crops += [self.local(img) for _ in range(self.n_local)]
        return crops
