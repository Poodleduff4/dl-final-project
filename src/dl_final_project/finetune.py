"""Supervised evaluation of an SSL backbone on SICAPv2 Gleason labels.

Modes:
  linear    frozen backbone, linear classifier on pre-extracted features (measures representation quality)
  finetune  train the whole network end-to-end with layer-wise lr decay

Examples:
    uv run finetune --ckpt runs/dino_vits/checkpoint.pt --mode linear --out runs/dino_vits/linear
    uv run finetune --ckpt runs/dino_vits/checkpoint.pt --mode finetune --out runs/dino_vits/ft
    uv run finetune --init random --arch vit_small --mode finetune --out runs/supervised_vits   # no-SSL baseline
    uv run finetune --init imagenet --mode finetune --out runs/imagenet_vits                    # ImageNet-init baseline

Hyperparameters should be tuned on the val1..val4 folds (--partition valN); report the official
"test" partition only with the final settings. Reported metrics are from the last epoch, not the
best epoch, so the test set is never used for model selection.
"""

import argparse
import json
import math
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .data import CLASSES, default_transforms, load_dataset
from .data.soft_labels import load_soft_labels
from .evaluate import extract_features, grading_metrics
from .models import ARCHS, IMAGENET_WEIGHTS, build_backbone, load_imagenet_backbone, load_ssl_backbone
from .train_ssl import cosine_schedule


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="SICAPv2")
    p.add_argument("--partition", default="test", choices=["test", "val1", "val2", "val3", "val4"])
    p.add_argument("--out", required=True)
    p.add_argument("--init", default="ssl", choices=["ssl", "random", "imagenet"])
    p.add_argument("--ckpt", help="train_ssl checkpoint (required for --init ssl)")
    p.add_argument("--arch", default="vit_small", choices=list(ARCHS), help="only used with --init random")
    p.add_argument("--imagenet-weights", default=IMAGENET_WEIGHTS, help="timm model name, only used with --init imagenet")
    p.add_argument("--mode", default="finetune", choices=["linear", "finetune"])
    p.add_argument("--epochs", type=int, default=None, help="default: 100 linear / 50 finetune")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="default: 1e-3 linear / 5e-4 finetune (at bs 256)")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--layer-decay", type=float, default=None, help="default: 0.65 for ssl/imagenet init, 1.0 for random")
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=10)
    # Label-noise / ordinal options (all off by default = plain class-weighted CE with label smoothing)
    p.add_argument("--targets", default="hard", choices=["hard", "soft"],
                   help="soft: grade fractions from the annotation masks instead of the majority-vote label")
    p.add_argument("--sord-sigma", type=float, default=0.0,
                   help=">0: ordinal soft targets (SORD), q_k ∝ exp(-(k-y)^2 / 2σ^2); replaces label smoothing")
    p.add_argument("--coverage-weight", type=float, default=0.0,
                   help=">0: down-weight cancer patches whose annotated area is below this fraction (weight floor 0.25)")
    # Recipe options (all off by default)
    p.add_argument("--sampler", default="shuffle", choices=["shuffle", "balanced"],
                   help="balanced: class-balanced sampling with replacement (class loss weights then disabled)")
    p.add_argument("--max-steps", type=int, default=0, help="smoke tests: stop each epoch after this many steps")
    p.add_argument("--ema", type=float, default=0.0, help=">0: evaluate/save an EMA of the weights with this decay")
    p.add_argument("--lp-epochs", type=int, default=0,
                   help="extra head-only epochs (frozen backbone, constant lr 1e-3 at bs 256) before fine-tuning (LP-FT)")
    p.add_argument("--seed", type=int, default=None,
                   help="seed head/random init, shuffling, augmentation and drop path (default: unseeded)")
    return p.parse_args(argv)


def class_weights(labels: list[int]) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(labels), minlength=len(CLASSES)).float()
    return counts.sum() / (len(CLASSES) * counts)


class IndexedDataset(Dataset):
    """Wraps a dataset so items are ``(image, index)``; targets are looked up per index."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx][0], idx


def uses_custom_targets(args) -> bool:
    return args.targets != "hard" or args.sord_sigma > 0 or args.coverage_weight > 0


def build_targets(dataset, args) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample target distributions (N, 4) and loss weights (N,) for the training set."""
    k = len(CLASSES)
    labels = torch.tensor(dataset.labels)
    if args.targets == "soft" or args.coverage_weight > 0:
        fr = load_soft_labels(args.data).loc[dataset.image_names, ["frac_G3", "frac_G4", "frac_G5"]]
        fr = torch.tensor(fr.to_numpy(), dtype=torch.float32)
        coverage = fr.sum(1)
    if args.targets == "soft":
        # Cancer patches: grade mixture over annotated pixels; NC patches (no annotations) stay one-hot
        grade = torch.zeros(len(labels), k)
        grade[:, 1:] = fr / coverage.clamp_min(1e-8)[:, None]
        nc = (labels == 0) | (coverage < 1e-4)
        grade[nc] = F.one_hot(labels[nc], k).float()
    else:
        grade = F.one_hot(labels, k).float()
    if args.sord_sigma > 0:
        idx = torch.arange(k, dtype=torch.float32)
        kernel = torch.softmax(-(idx[:, None] - idx[None, :]) ** 2 / (2 * args.sord_sigma ** 2), dim=1)  # row y -> q
        targets = grade @ kernel
    else:
        targets = grade * (1 - args.label_smoothing) + args.label_smoothing / k
    weights = torch.ones(len(labels))
    if args.coverage_weight > 0:
        cancer = labels > 0
        weights[cancer] = (coverage[cancer] / args.coverage_weight).clamp(0.25, 1.0)
    return targets, weights


def layer_id(name: str, n_layers: int) -> int:
    """Depth index for layer-wise lr decay: 0 = stem/embeddings, n_layers + 1 = head."""
    if name.startswith("head") or name.startswith(("backbone.norm", "backbone.fc_norm")):
        return n_layers + 1
    if m := re.match(r"backbone\.blocks\.(\d+)\.", name):  # ViT
        return int(m.group(1)) + 1
    if m := re.match(r"backbone\.layer(\d+)\.", name):  # ResNet stages
        return int(m.group(1))
    return 0


class Classifier(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, len(CLASSES))
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.backbone(x))


def run_linear(args, backbone, device) -> dict:
    kw = dict(dataset_folder=args.data, partition=args.partition, transform=default_transforms(False, args.img_size),
              batch_size=256, shuffle=False, num_workers=args.num_workers)
    backbone.to(device)
    train_f, train_y = extract_features(backbone, load_dataset(split="train", **kw), device)
    test_f, test_y = extract_features(backbone, load_dataset(split="test", **kw), device)
    mean, std = train_f.mean(0), train_f.std(0) + 1e-6
    train_f, test_f = ((train_f - mean) / std).to(device), ((test_f - mean) / std).to(device)
    train_y, test_y = train_y.to(device), test_y.to(device)

    head = nn.Linear(train_f.shape[1], len(CLASSES)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_f) / args.batch_size)
    sched = cosine_schedule(args.lr, 0.0, args.epochs * steps_per_epoch)
    weights = class_weights(train_y.tolist()).to(device)
    step = 0
    for _ in range(args.epochs):
        for idx in torch.randperm(len(train_f), device=device).split(args.batch_size):
            for g in opt.param_groups:
                g["lr"] = sched[step]
            loss = F.cross_entropy(head(train_f[idx]), train_y[idx], weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    with torch.no_grad():
        preds = head(test_f).argmax(1)
    return grading_metrics(test_y.cpu(), preds.cpu())


def run_finetune(args, backbone, device, out: Path) -> dict:
    model = Classifier(backbone).to(device)
    train_loader = load_dataset(args.data, "train", args.partition, default_transforms(True, args.img_size),
                                batch_size=args.batch_size, num_workers=args.num_workers)
    custom = uses_custom_targets(args)
    train_set = train_loader.dataset
    sample_labels = torch.tensor(train_set.labels)
    if custom:
        sample_targets, sample_weights = build_targets(train_set, args)
    sampler = None
    if args.sampler == "balanced":
        counts = torch.bincount(sample_labels, minlength=len(CLASSES)).float()
        sampler = WeightedRandomSampler((1.0 / counts)[sample_labels].double(), len(sample_labels), replacement=True)
    train_loader = DataLoader(IndexedDataset(train_set), batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler, num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    test_loader = load_dataset(args.data, "test", args.partition, default_transforms(False, args.img_size),
                               batch_size=256, num_workers=args.num_workers)

    n_layers = len(getattr(backbone, "blocks", [])) or 4
    groups: dict[tuple[int, bool, bool], list] = {}
    for name, p in model.named_parameters():
        no_wd = p.ndim <= 1 or name.endswith(("cls_token", "pos_embed"))
        groups.setdefault((layer_id(name, n_layers), no_wd, name.startswith("head.")), []).append(p)
    opt = torch.optim.AdamW([
        {"params": ps, "lr_scale": args.layer_decay ** (n_layers + 1 - lid), "weight_decay": 0.0 if no_wd else args.weight_decay,
         "is_head": is_head}
        for (lid, no_wd, is_head), ps in groups.items()
    ])

    steps_per_epoch = len(train_loader)
    sched = cosine_schedule(args.lr, 1e-6, args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch)
    if args.sampler == "balanced":
        weights = torch.ones(len(CLASSES), device=device)  # batches are already class-balanced
    else:
        weights = class_weights(train_set.labels).to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True) if args.ema > 0 else None
    lp_lr = 1e-3 * args.batch_size / 256
    log_file = (out / "log.jsonl").open("w")
    step = 0
    for epoch in range(-args.lp_epochs, args.epochs):
        lp = epoch < 0  # linear-probe phase: only the head trains
        model.train()
        total = 0.0
        for i, (images, idx) in enumerate(train_loader):
            if args.max_steps and i >= args.max_steps:
                break
            labels = sample_labels[idx]
            if custom:
                tgt, sw = sample_targets[idx].to(device), sample_weights[idx].to(device)
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            for g in opt.param_groups:
                if lp:
                    g["lr"] = lp_lr if g["is_head"] else 0.0
                else:
                    g["lr"] = sched[step] * g["lr_scale"]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(images)
            if custom:
                w = weights[labels] * sw
                loss = (-(tgt * logits.float().log_softmax(1)).sum(1) * w).sum() / w.sum()
            else:
                loss = F.cross_entropy(logits.float(), labels, weight=weights, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if ema is not None and not lp:
                ema.update_parameters(model)
            total += loss.item()
            step += 0 if lp else 1

        eval_model = ema.module if ema is not None and not lp else model
        logits, y = extract_features(eval_model, test_loader, device)
        metrics = grading_metrics(y, logits.argmax(1))
        record = {"epoch": epoch, "train_loss": total / steps_per_epoch, **{k: v for k, v in metrics.items() if k != "confusion"}}
        print(json.dumps(record))
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    torch.save((ema.module if ema is not None else model).state_dict(), out / "model.pt")
    return metrics


def main(argv=None):
    args = parse_args(argv)
    linear = args.mode == "linear"
    args.epochs = args.epochs or (100 if linear else 50)
    base_lr = args.lr or (1e-3 if linear else 5e-4)
    args.lr = base_lr * args.batch_size / 256
    if args.layer_decay is None:
        args.layer_decay = 1.0 if args.init == "random" else 0.65
    if args.init == "ssl" and not args.ckpt:
        raise SystemExit("--init ssl requires --ckpt")
    if args.init == "random" and linear:
        raise SystemExit("a linear probe on a random backbone is meaningless; use --mode finetune")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.seed is not None:  # DataLoader workers derive their torch/random seeds from torch's
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    drop_path = 0.0 if linear else args.drop_path
    if args.init == "ssl":
        backbone = load_ssl_backbone(args.ckpt, drop_path)
    elif args.init == "imagenet":
        backbone = load_imagenet_backbone(args.imagenet_weights, drop_path)
    else:
        backbone = build_backbone(args.arch, drop_path)
    metrics = run_linear(args, backbone, device) if linear else run_finetune(args, backbone, device, out)

    print(f"\n{args.mode} | partition={args.partition} | acc={metrics['acc']:.4f} "
          f"macro_f1={metrics['macro_f1']:.4f} qwk={metrics['qwk']:.4f}")
    print("confusion (rows=true NC,G3,G4,G5):")
    for row in metrics["confusion"]:
        print("  ", row)
    (out / "results.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
