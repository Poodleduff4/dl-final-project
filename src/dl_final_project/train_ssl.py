"""DINO self-supervised pretraining on SICAPv2 (no labels). From scratch by default, or continued from
external weights with --init-weights (e.g. ImageNet, for domain-adaptive pretraining).

Example:
    uv run ssl-pretrain --data SICAPv2 --out runs/dino_vits --arch vit_small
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

from .data import MultiCropTransform, UnlabeledSICAPv2Dataset, default_transforms, load_dataset
from .evaluate import extract_features, grading_metrics, knn_predict
from .models import ARCHS, DINOHead, load_imagenet_backbone, DINOLoss, DINOModel, build_backbone, ema_update, koleo_loss, make_teacher


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="SICAPv2")
    p.add_argument("--partition", default="test", help="test patients of this partition are excluded")
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="vit_small", choices=list(ARCHS))
    p.add_argument("--init-weights", default=None,
                   help="timm model name to initialise the backbone from (e.g. deit_small_patch16_224.fb_in1k); default: random")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4, help="peak lr at batch size 256 (scaled linearly)")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--weight-decay-end", type=float, default=0.4)
    p.add_argument("--momentum-teacher", type=float, default=0.996)
    p.add_argument("--teacher-temp", type=float, default=0.07)
    p.add_argument("--warmup-teacher-temp", type=float, default=0.04)
    p.add_argument("--warmup-teacher-temp-epochs", type=int, default=30)
    p.add_argument("--out-dim", type=int, default=8192, help="number of DINO prototypes")
    p.add_argument("--n-local", type=int, default=8)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--koleo-weight", type=float, default=0.1, help="0 disables KoLeo")
    p.add_argument("--clip-grad", type=float, default=3.0)
    p.add_argument("--freeze-last-layer-epochs", type=int, default=1)
    p.add_argument("--knn-every", type=int, default=10, help="epochs between kNN monitor evals (0 = off)")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    return p.parse_args(argv)


def cosine_schedule(base: float, final: float, total: int, warmup: int = 0, warmup_start: float = 0.0) -> list[float]:
    sched = [warmup_start + (base - warmup_start) * i / warmup for i in range(warmup)]
    n = total - warmup
    sched += [final + 0.5 * (base - final) * (1 + math.cos(math.pi * i / n)) for i in range(n)]
    return sched


def param_groups(model: torch.nn.Module) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # No weight decay on biases, norms, and ViT tokens/position embeddings
        (no_decay if p.ndim <= 1 or name.endswith(("cls_token", "pos_embed")) else decay).append(p)
    return [{"params": decay}, {"params": no_decay, "apply_wd": False}]


def knn_monitor(backbone, args, device) -> dict:
    """kNN on labelled train -> test split. For monitoring only, not for picking checkpoints."""
    kw = dict(dataset_folder=args.data, partition=args.partition, transform=default_transforms(train=False),
              batch_size=256, shuffle=False, num_workers=args.num_workers)
    train_f, train_y = extract_features(backbone, load_dataset(split="train", **kw), device)
    test_f, test_y = extract_features(backbone, load_dataset(split="test", **kw), device)
    m = grading_metrics(test_y, knn_predict(train_f, train_y, test_f, n_classes=4))
    return {f"knn_{k}": v for k, v in m.items() if k != "confusion"}


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dataset = UnlabeledSICAPv2Dataset(args.data, args.partition, MultiCropTransform(n_local=args.n_local))
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
    )
    n_crops = 2 + args.n_local
    print(f"SSL pool: {len(dataset)} patches, {len(loader)} steps/epoch, device {device}")

    backbone = build_backbone(args.arch, drop_path=args.drop_path)
    if args.init_weights:
        backbone.load_state_dict(load_imagenet_backbone(args.init_weights).state_dict())
        print(f"backbone initialised from {args.init_weights}")
    student = DINOModel(backbone, DINOHead(backbone.embed_dim, args.out_dim)).to(device)
    teacher = make_teacher(student)
    dino_loss = DINOLoss(args.out_dim).to(device)

    optimizer = torch.optim.AdamW(param_groups(student), lr=0.0)
    steps_per_epoch = len(loader)
    total = args.epochs * steps_per_epoch
    lr_sched = cosine_schedule(args.lr * args.batch_size / 256, args.min_lr, total, args.warmup_epochs * steps_per_epoch)
    wd_sched = cosine_schedule(args.weight_decay_end, args.weight_decay, total)[::-1]  # increases 0.04 -> 0.4
    mom_sched = cosine_schedule(1.0, args.momentum_teacher, total)[::-1]  # increases 0.996 -> 1
    warm = args.warmup_teacher_temp_epochs
    temp_sched = [args.warmup_teacher_temp + (args.teacher_temp - args.warmup_teacher_temp) * min(e, warm) / max(warm, 1)
                  for e in range(args.epochs)]

    start_epoch = 0
    ckpt_path = out / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["student"])
        teacher.load_state_dict(ckpt["teacher"])
        optimizer.load_state_dict(ckpt["optimizer"])
        dino_loss.load_state_dict(ckpt["dino_loss"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from epoch {start_epoch}")
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    fwd_student = torch.compile(student) if args.compile else student
    fwd_teacher = torch.compile(teacher) if args.compile else teacher
    log_file = (out / "log.jsonl").open("a")
    step = start_epoch * steps_per_epoch

    for epoch in range(start_epoch, args.epochs):
        t0, running = time.time(), {"loss": 0.0, "dino": 0.0, "koleo": 0.0, "feat_std": 0.0}
        for crops in loader:
            crops = [c.to(device, non_blocking=True) for c in crops]
            for g in optimizer.param_groups:
                g["lr"] = lr_sched[step]
                g["weight_decay"] = wd_sched[step] if g.get("apply_wd", True) else 0.0

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                with torch.no_grad():
                    _, teacher_out = fwd_teacher(crops[:2])
                student_feats, student_out = fwd_student(crops)
                d_loss = dino_loss(student_out, teacher_out, n_crops, temp_sched[epoch])
                global_feats = student_feats[: 2 * args.batch_size]
                k_loss = sum(koleo_loss(f) for f in global_feats.chunk(2)) / 2 if args.koleo_weight else torch.zeros((), device=device)
                loss = d_loss + args.koleo_weight * k_loss

            if not math.isfinite(loss.item()):
                raise RuntimeError(f"loss is {loss.item()} at step {step}, stopping")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_grad:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip_grad)
            if epoch < args.freeze_last_layer_epochs:
                student.head.last_layer.weight.grad = None
            optimizer.step()
            ema_update(teacher, student, mom_sched[step])

            # Collapse indicator: ~1 when features are spread out, -> 0 if the model collapses
            with torch.no_grad():
                feat_std = F.normalize(global_feats.float(), dim=-1).std(dim=0).mean().item() * math.sqrt(global_feats.shape[1])
            running["loss"] += loss.item()
            running["dino"] += d_loss.item()
            running["koleo"] += k_loss.item()
            running["feat_std"] += feat_std
            step += 1
            if args.max_steps and step >= args.max_steps:
                break

        n = max(1, step - epoch * steps_per_epoch)
        record = {"epoch": epoch, "lr": lr_sched[step - 1], "teacher_temp": temp_sched[epoch],
                  "momentum": mom_sched[step - 1], "time_s": round(time.time() - t0, 1)}
        record.update({k: v / n for k, v in running.items()})
        if args.knn_every and ((epoch + 1) % args.knn_every == 0 or epoch + 1 == args.epochs):
            record.update(knn_monitor(teacher.backbone, args, device))
        print(json.dumps(record))
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

        ckpt = {"student": student.state_dict(), "teacher": teacher.state_dict(), "optimizer": optimizer.state_dict(),
                "dino_loss": dino_loss.state_dict(), "epoch": epoch, "args": vars(args)}
        torch.save(ckpt, ckpt_path)
        if (epoch + 1) % args.save_every == 0:
            torch.save(ckpt, out / f"checkpoint_{epoch + 1:04d}.pt")
        if args.max_steps and step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
