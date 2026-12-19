"""Evaluate a fine-tuned model with optional test-time augmentation (TTA) and a tuned G5 decision bias.

The G5 bias is a constant added to the G5 logit, trading G4 recall for G5 recall. It is tuned on the
held-out fold of a *separate* run trained on a validation partition (``--bias-from``), so the official
test set is never used for tuning.

Examples:
    uv run eval-finetune --run runs/dino_vits/ft                                   # plain
    uv run eval-finetune --run runs/dino_vits/ft --tta                             # + TTA
    uv run eval-finetune --run runs/dino_vits/ft --tta --bias-from runs/dino_vits/ft_val1
Every evaluation appends a row to ``runs/results.jsonl``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import CLASSES, default_transforms, load_dataset
from .evaluate import grading_metrics
from .finetune import Classifier
from .models import build_backbone

G5 = CLASSES.index("G5")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="finetune run directory to evaluate on its partition's test split")
    p.add_argument("--tta", action="store_true", help="average over the 8 flips/rotations")
    p.add_argument("--bias-from", default=None, help="finetune run on a val partition used to tune the G5 bias")
    p.add_argument("--bias-metric", default="macro_f1", choices=["macro_f1", "qwk", "acc"])
    p.add_argument("--name", default=None, help="label for the results log (default: derived from options)")
    p.add_argument("--log", default="runs/results.jsonl")
    p.add_argument("--num-workers", type=int, default=8)
    return p.parse_args(argv)


def load_run(run: Path, device) -> tuple[Classifier, dict]:
    ft_args = json.loads((run / "args.json").read_text())
    state = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    arch = "vit_small" if any(k.startswith("backbone.blocks.") for k in state) else "resnet50"
    model = Classifier(build_backbone(arch))
    model.load_state_dict(state)
    return model.to(device).eval(), ft_args


def dihedral(x: torch.Tensor):
    """Yield the 8 symmetries of the square (4 rotations × optional flip). Histology has no canonical orientation."""
    for flip in (False, True):
        xf = x.flip(-1) if flip else x
        for k in range(4):
            yield torch.rot90(xf, k, dims=(-2, -1))


@torch.no_grad()
def predict_log_probs(model, loader, device, tta: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Log of the (TTA-averaged) class probabilities, and labels."""
    out, labels = [], []
    for images, y in loader:
        images = images.to(device, non_blocking=True)
        views = list(dihedral(images)) if tta else [images]
        probs = 0
        for v in views:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                probs = probs + model(v).float().softmax(1)
        out.append((probs / len(views)).clamp_min(1e-8).log().cpu())
        labels.append(y)
    return torch.cat(out), torch.cat(labels)


def test_loader(ft_args: dict, num_workers: int):
    return load_dataset(ft_args["data"], "test", ft_args["partition"],
                        default_transforms(train=False, size=ft_args["img_size"]),
                        batch_size=64, shuffle=False, num_workers=num_workers)


def apply_bias(log_probs: torch.Tensor, bias: float) -> torch.Tensor:
    shifted = log_probs.clone()
    shifted[:, G5] += bias
    return shifted.argmax(1)


def tune_bias(log_probs, y, metric: str, grid=np.arange(-2.0, 4.01, 0.1)) -> tuple[float, list]:
    curve = [(round(float(b), 2), grading_metrics(y, apply_bias(log_probs, b))[metric]) for b in grid]
    best = max(curve, key=lambda t: (t[1], -abs(t[0])))  # ties → smallest |bias|
    return best[0], curve


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(args.run)
    model, ft_args = load_run(run, device)
    log_probs, y = predict_log_probs(model, test_loader(ft_args, args.num_workers), device, args.tta)

    bias, bias_info = 0.0, None
    if args.bias_from:
        val_model, val_args = load_run(Path(args.bias_from), device)
        if val_args["partition"] == "test":
            raise SystemExit("--bias-from must be a run on a val partition, not the official test split")
        if val_args["img_size"] != ft_args["img_size"]:
            print(f"warning: tuning run uses img_size {val_args['img_size']}, evaluated run {ft_args['img_size']}")
        val_lp, val_y = predict_log_probs(val_model, test_loader(val_args, args.num_workers), device, args.tta)
        bias, curve = tune_bias(val_lp, val_y, args.bias_metric)
        val_before = grading_metrics(val_y, val_lp.argmax(1))[args.bias_metric]
        val_after = dict(curve)[bias]
        bias_info = {"from": args.bias_from, "partition": val_args["partition"], "metric": args.bias_metric,
                     "val_before": val_before, "val_after": val_after}
        print(f"G5 bias tuned on {val_args['partition']}: {bias:+.1f} ({args.bias_metric} {val_before:.4f} -> {val_after:.4f})")
        del val_model

    preds = apply_bias(log_probs, bias)
    m = grading_metrics(y, preds)
    cm = np.asarray(m["confusion"])
    recall = (np.diag(cm) / cm.sum(1)).round(4).tolist()

    name = args.name or "+".join([f"{ft_args['img_size']}px"] + (["TTA"] if args.tta else []) + (["G5bias"] if args.bias_from else []))
    record = {
        "name": name, "run": str(run), "partition": ft_args["partition"], "img_size": ft_args["img_size"],
        "tta": args.tta, "g5_bias": bias, "bias_tuning": bias_info,
        "acc": m["acc"], "macro_f1": m["macro_f1"], "qwk": m["qwk"],
        "recall": dict(zip(CLASSES, recall)), "confusion": m["confusion"],
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print(f"\n{name} | {ft_args['partition']} | acc={m['acc']:.4f} macro_f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")
    print("recall:", record["recall"])
    print("confusion (rows=true NC,G3,G4,G5):")
    for row in m["confusion"]:
        print("  ", row)
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
