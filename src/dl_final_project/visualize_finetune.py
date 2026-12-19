"""Visualise a finetune run and compare it with the frozen SSL backbone it started from.

Example:
    uv run visualize-finetune --run runs/dino_vits/ft
Figures are written to ``<run>/viz/``. Only ``--mode finetune`` runs have a per-epoch log and a saved model.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import precision_recall_fscore_support

from .data import CLASSES, SICAPv2Dataset, default_transforms, load_dataset
from .evaluate import extract_features, grading_metrics, knn_predict
from .finetune import Classifier
from .models import build_backbone, load_ssl_backbone
from .visualize_ssl import CLASS_COLORS, denorm, draw_confusion, plot_attention

METRICS = [("acc", "accuracy"), ("macro_f1", "macro F1"), ("qwk", "QWK")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="output directory of `finetune --mode finetune`")
    p.add_argument("--per-class", type=int, default=3, help="example patches per class for the attention figure")
    p.add_argument("--n-errors", type=int, default=24, help="number of misclassified patches to show")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=8)
    return p.parse_args(argv)


def load_model(run: Path, args_ft: dict) -> Classifier:
    state = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    arch = "vit_small" if any(k.startswith("backbone.blocks.") for k in state) else "resnet50"
    model = Classifier(build_backbone(arch))
    model.load_state_dict(state)
    return model


def plot_curves(rows: list[dict], baseline: dict | None, out: Path) -> None:
    ep = [r["epoch"] + 1 for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(ep, [r["train_loss"] for r in rows])
    axes[0].set_title("Train loss (weighted CE + label smoothing)")
    for i, (key, label) in enumerate(METRICS):
        axes[1].plot(ep, [r[key] for r in rows], color=f"C{i}", label=f"fine-tuned {label}")
        if baseline:
            axes[1].axhline(baseline[key], color=f"C{i}", ls="--", lw=1, alpha=0.7)
    if baseline:
        axes[1].plot([], [], color="grey", ls="--", label="frozen SSL kNN")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Test metrics per epoch (monitoring only, not for model selection)")
    axes[1].legend(loc="lower right", fontsize=9)
    for ax in axes:
        ax.set_xlabel("epoch"), ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusions(panels: list[tuple[str, dict]], out: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.5), squeeze=False)
    for ax, (name, m) in zip(axes[0], panels):
        draw_confusion(ax, m, name)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_per_class(y_true, panels: list[tuple[str, np.ndarray]], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    width = 0.8 / len(panels)
    x = np.arange(len(CLASSES))
    for k, (name, preds) in enumerate(panels):
        scores = precision_recall_fscore_support(y_true, preds, labels=range(4), zero_division=0)[:3]
        for ax, s in zip(axes, scores):
            bars = ax.bar(x + (k - (len(panels) - 1) / 2) * width, s, width, label=name, color=f"C{k}")
            ax.bar_label(bars, fmt="%.2f", fontsize=7)
    for ax, title in zip(axes, ["precision", "recall", "F1"]):
        ax.set_xticks(x, CLASSES), ax.set_ylim(0, 1.05), ax.set_title(title), ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_tsnes(panels: list[tuple[str, torch.Tensor]], y: torch.Tensor, out: Path, seed: int) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 7), squeeze=False)
    for ax, (name, f) in zip(axes[0], panels):
        emb = TSNE(n_components=2, metric="cosine", init="pca", perplexity=30, random_state=seed).fit_transform(
            F.normalize(f, dim=1).numpy())
        for c, cname in enumerate(CLASSES):
            m = y.numpy() == c
            ax.scatter(emb[m, 0], emb[m, 1], s=6, alpha=0.7, color=CLASS_COLORS[c], label=f"{cname} ({m.sum()})")
        ax.set_title(name), ax.set_xticks([]), ax.set_yticks([])
        ax.legend(markerscale=3)
    fig.suptitle("t-SNE of test-patient backbone features")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_errors(ds: SICAPv2Dataset, probs: torch.Tensor, y: torch.Tensor, n: int, out: Path) -> None:
    """Most confident mistakes, worst ordinal distance first (e.g. NC↔G5 before G3↔G4)."""
    pred = probs.argmax(1)
    wrong = torch.nonzero(pred != y).flatten()
    if len(wrong) == 0:
        return
    conf = probs[wrong, pred[wrong]]
    dist = (pred[wrong] - y[wrong]).abs().float()
    order = wrong[torch.argsort(dist * 10 + conf, descending=True)][:n]
    cols = 6
    rows = math_ceil(len(order), cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.9 * rows), squeeze=False)
    for ax, i in zip(axes.flat, order.tolist()):
        ax.imshow(denorm(ds[i][0]))
        ax.set_title(f"true {CLASSES[y[i]]} → {CLASSES[pred[i]]}\np={probs[i, pred[i]]:.2f}", fontsize=9,
                     color="red" if abs(int(pred[i]) - int(y[i])) > 1 else "black")
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Most confident test errors (red = off by 2+ grades)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def math_ceil(a: int, b: int) -> int:
    return -(-a // b)


def main(argv=None):
    args = parse_args(argv)
    run = Path(args.run)
    ft_args = json.loads((run / "args.json").read_text())
    if ft_args["mode"] != "finetune":
        raise SystemExit("this run is a linear probe; it has no per-epoch log or saved model to visualise")
    out = run / "viz"
    out.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    data, partition = ft_args["data"], ft_args["partition"]
    tf = default_transforms(train=False, size=ft_args["img_size"])
    kw = dict(dataset_folder=data, partition=partition, transform=tf, batch_size=256, shuffle=False,
              num_workers=args.num_workers)
    train_loader, test_loader = load_dataset(split="train", **kw), load_dataset(split="test", **kw)

    model = load_model(run, ft_args).to(device).eval()
    logits, test_y = extract_features(model, test_loader, device)
    probs = logits.softmax(1)
    ft_pred = probs.argmax(1)
    ft_metrics = grading_metrics(test_y, ft_pred)
    ft_feats, _ = extract_features(model.backbone, test_loader, device)
    print(f"fine-tuned: { {k: round(v, 3) for k, v in ft_metrics.items() if k != 'confusion'} }")

    # Frozen SSL backbone the run started from, as a reference (skipped for --init random)
    ssl = None
    if ft_args["init"] == "ssl" and Path(ft_args["ckpt"]).exists():
        backbone = load_ssl_backbone(ft_args["ckpt"]).to(device).eval()
        train_f, train_y = extract_features(backbone, train_loader, device)
        ssl_feats, _ = extract_features(backbone, test_loader, device)
        ssl_pred = knn_predict(train_f, train_y, ssl_feats, n_classes=4)
        ssl = dict(feats=ssl_feats, pred=ssl_pred, metrics=grading_metrics(test_y, ssl_pred))
        print(f"frozen SSL kNN: { {k: round(v, 3) for k, v in ssl['metrics'].items() if k != 'confusion'} }")
        del backbone

    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines() if line.strip()]
    plot_curves(rows, ssl["metrics"] if ssl else None, out / "curves.png")
    print(f"wrote {out / 'curves.png'}")

    plot_confusions(([("frozen SSL kNN", ssl["metrics"])] if ssl else []) + [("fine-tuned", ft_metrics)],
                    out / "confusion.png")
    print(f"wrote {out / 'confusion.png'}")

    plot_per_class(test_y.numpy(), ([("frozen SSL kNN", ssl["pred"].numpy())] if ssl else [])
                   + [("fine-tuned", ft_pred.numpy())], out / "per_class.png")
    print(f"wrote {out / 'per_class.png'}")

    plot_tsnes(([("frozen SSL backbone", ssl["feats"])] if ssl else []) + [("fine-tuned backbone", ft_feats)],
               test_y, out / "tsne.png", args.seed)
    print(f"wrote {out / 'tsne.png'}")

    test_ds = SICAPv2Dataset(data, "test", partition, tf)
    plot_errors(test_ds, probs, test_y, args.n_errors, out / "errors.png")
    print(f"wrote {out / 'errors.png'}")

    if hasattr(model.backbone, "blocks"):
        # Same seed and sampling as visualize-ssl, so the patches match its attention.png
        labels = np.asarray(test_ds.labels)
        idx = [int(i) for c in range(4) for i in rng.choice(np.flatnonzero(labels == c), args.per_class, replace=False)]
        plot_attention(model.backbone, test_ds, idx, out / "attention.png", device,
                       title="Last-layer CLS attention (fine-tuned)")
        print(f"wrote {out / 'attention.png'}")


if __name__ == "__main__":
    main()
