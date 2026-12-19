"""Backbones: randomly initialised (for SSL pretraining), SSL-checkpoint, or ImageNet-pretrained (baseline)."""

from pathlib import Path

import timm
import torch
from torch import nn

ARCHS = {
    # DINO's standard ViT-S/16; dynamic_img_size lets it take 224 global and 96 local crops
    "vit_small": dict(model_name="vit_small_patch16_224", dynamic_img_size=True),
    # CNN alternative: often more data-efficient than a ViT on small datasets
    "resnet50": dict(model_name="resnet50"),
}


def build_backbone(arch: str = "vit_small", drop_path: float = 0.0) -> nn.Module:
    """Return a randomly initialised feature extractor with ``.embed_dim`` set.

    Output is a pooled feature vector (B, embed_dim): CLS token for ViT, global avg pool for ResNet.
    """
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}, choose from {list(ARCHS)}")
    model = timm.create_model(**ARCHS[arch], pretrained=False, num_classes=0, drop_path_rate=drop_path)
    model.embed_dim = model.num_features
    return model


def load_ssl_backbone(ckpt_path: str | Path, drop_path: float = 0.0) -> nn.Module:
    """Load the teacher backbone from a ``train_ssl`` checkpoint (the teacher is the better model)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_backbone(ckpt["args"]["arch"], drop_path=drop_path)
    state = {k.removeprefix("backbone."): v for k, v in ckpt["teacher"].items() if k.startswith("backbone.")}
    model.load_state_dict(state)
    return model


# Supervised ImageNet-1k ViT-S/16 (DeiT-S): same architecture as "vit_small" and trained with ImageNet
# mean/std normalisation, which matches our transforms.
IMAGENET_WEIGHTS = "deit_small_patch16_224.fb_in1k"


def load_imagenet_backbone(model_name: str = IMAGENET_WEIGHTS, drop_path: float = 0.0) -> nn.Module:
    """ImageNet-pretrained backbone from timm (downloads weights), as a non-SICAPv2 initialisation baseline."""
    model = timm.create_model(model_name, pretrained=True, num_classes=0, drop_path_rate=drop_path,
                              dynamic_img_size=True)
    model.embed_dim = model.num_features
    return model
