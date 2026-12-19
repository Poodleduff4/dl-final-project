"""Evaluate an equal-weight ensemble of fine-tuned runs (average of their softmax probabilities).

All runs must share the same partition (they are evaluated on that partition's test split). No weights
are tuned, so nothing is fitted to the evaluation set.

Example:
    uv run eval-ensemble --runs runs/dino_vits/ft runs/imagenet_vits/ft --tta --name "SSL+ImageNet ensemble"
Appends a row to ``runs/results.jsonl``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import CLASSES
from .evaluate import grading_metrics
from .evaluate_ft import load_run, predict_log_probs, test_loader


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--name", required=True)
    p.add_argument("--log", default="runs/results.jsonl")
    p.add_argument("--num-workers", type=int, default=8)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probs, y_ref, partition = 0, None, None
    for run in args.runs:
        model, ft_args = load_run(Path(run), device)
        if partition is not None and ft_args["partition"] != partition:
            raise SystemExit(f"{run} is on partition {ft_args['partition']}, expected {partition}")
        partition = ft_args["partition"]
        log_probs, y = predict_log_probs(model, test_loader(ft_args, args.num_workers), device, args.tta)
        if y_ref is not None and not torch.equal(y, y_ref):
            raise SystemExit("runs disagree on test labels/order")
        y_ref = y
        probs = probs + log_probs.exp()
        del model
    preds = probs.argmax(1)
    m = grading_metrics(y_ref, preds)
    cm = np.asarray(m["confusion"])
    recall = (np.diag(cm) / cm.sum(1)).round(4).tolist()
    record = {
        "name": args.name, "run": args.runs, "partition": partition, "tta": args.tta, "ensemble": True,
        "acc": m["acc"], "macro_f1": m["macro_f1"], "qwk": m["qwk"],
        "recall": dict(zip(CLASSES, recall)), "confusion": m["confusion"],
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print(f"{args.name} | {partition} | acc={m['acc']:.4f} macro_f1={m['macro_f1']:.4f} qwk={m['qwk']:.4f}")
    print("recall:", record["recall"])
    for row in m["confusion"]:
        print("  ", row)
    with Path(args.log).open("a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
