"""Visualise a DINO pretraining run: training curves, t-SNE of features, CLS attention maps, nearest neighbours.

Example:
    uv run visualize-ssl --run runs/dino_vits
Figures are written to ``<run>/viz/``. Uses the teacher backbone from ``<run>/checkpoint.pt`` by default.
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

from .data import CLASSES, SICAPv2Dataset, default_transforms, load_dataset
from .data.transforms import IMAGENET_MEAN, IMAGENET_STD
from .evaluate import extract_features, grading_metrics, knn_predict
from .models import load_ssl_backbone

CLASS_COLORS = ["#4C9F70", "#E3B23C", "#D9643A", "#8E2C48"]  # NC, G3, G4, G5


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="output directory of ssl-pretrain")
    p.add_argument("--ckpt", default=None, help="checkpoint to load (default <run>/checkpoint.pt)")
    p.add_argument("--data", default="SICAPv2")
    p.add_argument("--partition", default="test")
    p.add_argument("--per-class", type=int, default=3, help="example patches per class for attention/neighbour figures")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=8)
    return p.parse_args(argv)


def plot_curves(log_path: Path, out: Path) -> None:
    rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    ep = [r["epoch"] + 1 for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    ax = axes[0, 0]
    # DINO logs "dino" (+ KoLeo); MoCo logs "contrastive"
    for key, label in [("dino", "DINO loss"), ("contrastive", "InfoNCE loss")]:
        if key in rows[0]:
            ax.plot(ep, [r[key] for r in rows], label=label)
    ax.plot(ep, [r["loss"] for r in rows], label="total loss", alpha=0.7)
    ax.set_title("Loss"), ax.legend()

    ax = axes[0, 1]
    ax.plot(ep, [r["feat_std"] for r in rows], color="C2")
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_ylim(0, 1.1)
    ax.set_title("Feature spread (→0 means collapse)")

    ax = axes[1, 0]
    if "koleo" in rows[0]:
        ax.plot(ep, [r["koleo"] for r in rows], color="C4")
        ax.set_title("KoLeo (lower = more uniform features)")
    else:
        ax.plot(ep, [r["momentum"] for r in rows], color="C4")
        ax.set_title("Momentum-encoder EMA")

    ax = axes[1, 1]
    knn = [r for r in rows if "knn_acc" in r]
    for key, label in [("knn_acc", "accuracy"), ("knn_macro_f1", "macro F1"), ("knn_qwk", "QWK")]:
        ax.plot([r["epoch"] + 1 for r in knn], [r[key] for r in knn], marker="o", ms=3, label=label)
    ax.set_ylim(0, 1)
    ax.set_title("kNN monitor (train → test)"), ax.legend()

    for ax in axes.flat:
        ax.set_xlabel("epoch"), ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_tsne(test_f, test_y, out: Path, seed: int) -> None:
    emb = TSNE(n_components=2, metric="cosine", init="pca", perplexity=30, random_state=seed).fit_transform(
        F.normalize(test_f, dim=1).numpy())
    fig, ax = plt.subplots(figsize=(7, 7))
    for c, name in enumerate(CLASSES):
        m = test_y.numpy() == c
        ax.scatter(emb[m, 0], emb[m, 1], s=6, alpha=0.7, color=CLASS_COLORS[c], label=f"{name} ({m.sum()})")
    ax.legend(markerscale=3)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("t-SNE of SSL teacher features, test patients (labels not used in training)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def draw_confusion(ax, metrics: dict, name: str) -> None:
    """Row-normalised confusion matrix with counts, titled with the headline metrics."""
    cm = np.asarray(metrics["confusion"])
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(4), CLASSES), ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel(f"{name} prediction"), ax.set_ylabel("true")
    ax.set_title(f"{name}: acc {metrics['acc']:.3f} · F1 {metrics['macro_f1']:.3f} · QWK {metrics['qwk']:.3f}", fontsize=10)


def plot_confusion(metrics: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    draw_confusion(ax, metrics, "kNN")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


@torch.no_grad()
def cls_attention(backbone, images: torch.Tensor) -> torch.Tensor:
    """Last-block attention from CLS to patch tokens, per head: (B, heads, H/16, W/16)."""
    blk = backbone.blocks[-1]
    captured = {}
    handle = blk.norm1.register_forward_hook(lambda m, i, o: captured.__setitem__("x", o))
    backbone(images)
    handle.remove()
    x, attn = captured["x"], blk.attn
    B, N, _ = x.shape
    qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, _ = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    a = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
    n_prefix = backbone.num_prefix_tokens
    side = int((N - n_prefix) ** 0.5)
    return a[:, :, 0, n_prefix:].reshape(B, attn.num_heads, side, side)


def denorm(img: torch.Tensor) -> np.ndarray:
    mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (img.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def plot_attention(backbone, ds, idx: list[int], out: Path, device,
                   title: str = "Last-layer CLS attention (teacher)") -> None:
    images = torch.stack([ds[i][0] for i in idx]).to(device)
    attn = cls_attention(backbone, images).float().cpu()
    n_heads = attn.shape[1]
    cols = 2 + n_heads
    fig, axes = plt.subplots(len(idx), cols, figsize=(1.6 * cols, 1.6 * len(idx)))
    for r, i in enumerate(idx):
        img = denorm(images[r])
        maps = F.interpolate(attn[r : r + 1], size=img.shape[:2], mode="nearest")[0]
        mean = maps.mean(0)
        axes[r, 0].imshow(img)
        axes[r, 0].set_ylabel(CLASSES[ds.labels[i]], rotation=0, ha="right", va="center", fontsize=11)
        axes[r, 1].imshow(img)
        axes[r, 1].imshow(mean, cmap="inferno", alpha=0.6)
        for h in range(n_heads):
            axes[r, 2 + h].imshow(maps[h], cmap="inferno")
    axes[0, 0].set_title("patch", fontsize=9)
    axes[0, 1].set_title("mean attn", fontsize=9)
    for h in range(n_heads):
        axes[0, 2 + h].set_title(f"head {h}", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_neighbours(train_ds, test_ds, train_f, test_f, idx: list[int], out: Path, k: int = 6) -> None:
    sims = F.normalize(test_f[idx], dim=1) @ F.normalize(train_f, dim=1).T
    top_s, top_i = sims.topk(k, dim=1)
    fig, axes = plt.subplots(len(idx), k + 1, figsize=(1.8 * (k + 1), 1.9 * len(idx)))
    for r, i in enumerate(idx):
        axes[r, 0].imshow(denorm(test_ds[i][0]))
        axes[r, 0].set_title(f"query: {CLASSES[test_ds.labels[i]]}", fontsize=9, fontweight="bold")
        for c in range(k):
            j = top_i[r, c].item()
            lab = train_ds.labels[j]
            ax = axes[r, c + 1]
            ax.imshow(denorm(train_ds[j][0]))
            ax.set_title(f"{CLASSES[lab]} · {top_s[r, c]:.2f}", fontsize=9,
                         color="black" if lab == test_ds.labels[i] else "red")
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Nearest training patches by cosine similarity (red = different grade)")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    run = Path(args.run)
    out = run / "viz"
    out.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    plot_curves(run / "log.jsonl", out / "curves.png")
    print(f"wrote {out / 'curves.png'}")

    backbone = load_ssl_backbone(args.ckpt or run / "checkpoint.pt").to(device).eval()
    tf = default_transforms(train=False)
    kw = dict(dataset_folder=args.data, partition=args.partition, transform=tf, batch_size=256,
              shuffle=False, num_workers=args.num_workers)
    train_f, train_y = extract_features(backbone, load_dataset(split="train", **kw), device)
    test_f, test_y = extract_features(backbone, load_dataset(split="test", **kw), device)

    metrics = grading_metrics(test_y, knn_predict(train_f, train_y, test_f, n_classes=4))
    plot_confusion(metrics, out / "knn_confusion.png")
    print(f"wrote {out / 'knn_confusion.png'}  ({ {k: round(v, 3) for k, v in metrics.items() if k != 'confusion'} })")

    plot_tsne(test_f, test_y, out / "tsne.png", args.seed)
    print(f"wrote {out / 'tsne.png'}")

    train_ds = SICAPv2Dataset(args.data, "train", args.partition, tf)
    test_ds = SICAPv2Dataset(args.data, "test", args.partition, tf)
    labels = np.asarray(test_ds.labels)
    idx = [int(i) for c in range(4) for i in rng.choice(np.flatnonzero(labels == c), args.per_class, replace=False)]

    plot_attention(backbone, test_ds, idx, out / "attention.png", device)
    print(f"wrote {out / 'attention.png'}")
    plot_neighbours(train_ds, test_ds, train_f, test_f, idx, out / "neighbours.png")
    print(f"wrote {out / 'neighbours.png'}")


if __name__ == "__main__":
    main()
