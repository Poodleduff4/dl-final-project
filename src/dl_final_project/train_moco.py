"""MoCo v3 contrastive pretraining on SICAPv2 (no labels): the contrastive baseline for the DINO model.

Uses the same unlabelled pool (test patients excluded), ViT-S/16 backbone and histology augmentations as
``train_ssl.py`` (HED stain jitter, dihedral flips/rotations, mild colour jitter, asymmetric blur/solarisation),
but with two 224px views per patch and the MoCo v3 objective (Chen, Xie & He, ICCV 2021):
  - base encoder = backbone + 3-layer projector + 2-layer predictor; momentum encoder = EMA of backbone + projector
  - symmetrised InfoNCE between predictor outputs and momentum keys; negatives are the other patches in the batch
  - frozen random patch embedding (MoCo v3's fix for ViT training instability)

The checkpoint stores the momentum encoder under ``"teacher"`` (``backbone.*`` keys), the same layout as the DINO
checkpoint, so the existing tools work unchanged, for example:
    uv run moco-pretrain --out runs/moco_vits --epochs 300 --batch-size 96
    uv run finetune --ckpt runs/moco_vits/checkpoint.pt --out runs/moco_vits/ft
    uv run visualize-ssl --run runs/moco_vits
Re-running the same command resumes from ``<out>/checkpoint.pt``.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import MultiCropTransform, UnlabeledSICAPv2Dataset
from .models import ARCHS, build_backbone, load_imagenet_backbone
from .models.moco import MoCoV3
from .train_ssl import cosine_schedule, knn_monitor, param_groups


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="SICAPv2")
    p.add_argument("--partition", default="test", help="test patients of this partition are excluded")
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="vit_small", choices=list(ARCHS))
    p.add_argument("--init-weights", default=None,
                   help="timm model name to initialise the backbone from (e.g. deit_small_patch16_224.fb_in1k); default: random")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=96, help="also the number of keys per query (1 positive + B-1 negatives)")
    p.add_argument("--lr", type=float, default=1.5e-4, help="peak lr at batch size 256 (scaled linearly); MoCo v3 ViT default")
    p.add_argument("--min-lr", type=float, default=0.0)
    p.add_argument("--warmup-epochs", type=int, default=40)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.99, help="initial EMA momentum, increased to 1 (cosine)")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--mlp-dim", type=int, default=4096)
    p.add_argument("--crop-min", type=float, default=0.08, help="min scale of the two random-resized crops")
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--no-freeze-patch-embed", dest="freeze_patch_embed", action="store_false",
                   help="train the ViT patch embedding (MoCo v3 freezes it for stability)")
    p.add_argument("--clip-grad", type=float, default=0.0, help="0 = off")
    p.add_argument("--knn-every", type=int, default=10, help="epochs between kNN monitor evals (0 = off)")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Two views with the DINO global-view pipeline (blur p=1.0 / 0.1, solarise p=0 / 0.2), no local crops
    transform = MultiCropTransform(n_local=0, global_scale=(args.crop_min, 1.0))
    dataset = UnlabeledSICAPv2Dataset(args.data, args.partition, transform)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
    )
    print(f"SSL pool: {len(dataset)} patches, {len(loader)} steps/epoch, device {device}")

    backbone = build_backbone(args.arch, drop_path=args.drop_path)
    if args.init_weights:
        backbone.load_state_dict(load_imagenet_backbone(args.init_weights).state_dict())
        print(f"backbone initialised from {args.init_weights}")
    if args.freeze_patch_embed and hasattr(backbone, "patch_embed"):
        for p in backbone.patch_embed.parameters():
            p.requires_grad_(False)
    model = MoCoV3(backbone, args.proj_dim, args.mlp_dim, args.temperature).to(device)

    optimizer = torch.optim.AdamW(param_groups(model), lr=0.0, weight_decay=args.weight_decay)
    steps_per_epoch = len(loader)
    total = args.epochs * steps_per_epoch
    lr_sched = cosine_schedule(args.lr * args.batch_size / 256, args.min_lr, total, args.warmup_epochs * steps_per_epoch)
    mom_sched = cosine_schedule(1.0, args.momentum, total)[::-1]  # increases 0.99 -> 1

    start_epoch = 0
    ckpt_path = out / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from epoch {start_epoch}")
    (out / "args.json").write_text(json.dumps({**vars(args), "method": "mocov3"}, indent=2))

    fwd = torch.compile(model) if args.compile else model
    log_file = (out / "log.jsonl").open("a")
    step = start_epoch * steps_per_epoch
    model.train()

    for epoch in range(start_epoch, args.epochs):
        t0, running = time.time(), {"loss": 0.0, "contrastive": 0.0, "feat_std": 0.0}
        for x1, x2 in loader:
            x1, x2 = x1.to(device, non_blocking=True), x2.to(device, non_blocking=True)
            for g in optimizer.param_groups:
                g["lr"] = lr_sched[step]
                g["weight_decay"] = args.weight_decay if g.get("apply_wd", True) else 0.0

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, feats = fwd(x1, x2)

            if not math.isfinite(loss.item()):
                raise RuntimeError(f"loss is {loss.item()} at step {step}, stopping")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_grad:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()
            model.update_momentum(mom_sched[step])

            # Collapse indicator: ~1 when features are spread out, -> 0 if the model collapses
            with torch.no_grad():
                feat_std = F.normalize(feats.float(), dim=-1).std(dim=0).mean().item() * math.sqrt(feats.shape[1])
            running["loss"] += loss.item()
            running["contrastive"] += loss.item()
            running["feat_std"] += feat_std
            step += 1
            if args.max_steps and step >= args.max_steps:
                break

        n = max(1, step - epoch * steps_per_epoch)
        record = {"epoch": epoch, "lr": lr_sched[step - 1], "momentum": mom_sched[step - 1],
                  "time_s": round(time.time() - t0, 1)}
        record.update({k: v / n for k, v in running.items()})
        if args.knn_every and ((epoch + 1) % args.knn_every == 0 or epoch + 1 == args.epochs):
            model.momentum.eval()
            record.update(knn_monitor(model.momentum.backbone, args, device))
            model.momentum.train()
        print(json.dumps(record))
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

        # "teacher" = momentum encoder, read by load_ssl_backbone (fine-tuning, visualisation)
        ckpt = {"model": model.state_dict(), "student": model.base.state_dict(),
                "teacher": model.momentum.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "args": {**vars(args), "method": "mocov3"}}
        torch.save(ckpt, ckpt_path)
        if (epoch + 1) % args.save_every == 0:
            torch.save(ckpt, out / f"checkpoint_{epoch + 1:04d}.pt")
        if args.max_steps and step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
