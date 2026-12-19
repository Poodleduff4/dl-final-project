"""Tests 2 & 3 for the false-negative claim (MoCo vs DINO), no training.

Test 2: class geometry of frozen backbone features (L2-normalised CLS, as used by kNN).
Test 3: do same-class patches share DINO teacher prototypes? Compared to k-means on MoCo/DINO features with same K.
Usage: uv run python scripts/fn_geometry.py
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dl_final_project.data.dataset import SICAPv2Dataset, default_transforms
from dl_final_project.evaluate import extract_features
from dl_final_project.models.backbone import load_ssl_backbone, load_imagenet_backbone
from dl_final_project.models.dino import DINOHead

dev = torch.device("cuda")
OUT = Path("runs/fn_analysis"); OUT.mkdir(parents=True, exist_ok=True)
MODELS = {
    "moco": lambda: load_ssl_backbone("runs/moco_vits/checkpoint.pt"),
    "dino": lambda: load_ssl_backbone("runs/dino_vits/checkpoint.pt"),
    "dino_in1k": lambda: load_ssl_backbone("runs/dino_vits_in1k/checkpoint.pt"),
    "imagenet": lambda: load_imagenet_backbone(),
}
PROTO_CKPTS = {"dino": "runs/dino_vits/checkpoint.pt", "dino_in1k": "runs/dino_vits_in1k/checkpoint.pt"}
# KoLeo ablation, included once its final checkpoint exists
if Path("runs/dino_vits_nokoleo/checkpoint_0300.pt").exists():
    MODELS["dino_nokoleo"] = lambda: load_ssl_backbone("runs/dino_vits_nokoleo/checkpoint.pt")
    PROTO_CKPTS["dino_nokoleo"] = "runs/dino_vits_nokoleo/checkpoint.pt"


def class_sims(z, y, C=4):
    """Mean pairwise dot within each class and between class pairs, via class sums (exact, O(n))."""
    S = torch.stack([z[y == c].sum(0) for c in range(C)]); n = torch.bincount(y, minlength=C).double()
    G = (S @ S.T).double()
    within = [(G[c, c] - (z[y == c] * z[y == c]).sum()) / (n[c] * (n[c] - 1)) for c in range(C)]
    between = [G[a, b] / (n[a] * n[b]) for a in range(C) for b in range(a + 1, C)]
    return torch.stack(within).cpu().numpy(), torch.stack(between).cpu().numpy()


def uniformity(z, t=2.0, n=6000, seed=0):
    g = torch.Generator().manual_seed(seed); idx = torch.randperm(len(z), generator=g)[:n]
    d = torch.cdist(z[idx], z[idx]).pow(2); m = ~torch.eye(len(idx), dtype=bool, device=z.device)
    return float(torch.log(torch.exp(-t * d[m]).mean()))


def geometry(f, y):
    res = {}
    for name, z in {"raw": F.normalize(f, dim=1), "centred": F.normalize(f - f.mean(0), dim=1)}.items():
        w, b = class_sims(z, y)
        res[name] = dict(within_per_class=w.round(4).tolist(), within=float(w.mean()), between=float(b.mean()),
                         gap=float(w.mean() - b.mean()), uniformity=uniformity(z),
                         silhouette=float(silhouette_score(z.cpu().numpy(), y.cpu().numpy(), metric="cosine",
                                                           sample_size=min(6000, len(y)), random_state=0)))
    return res


def share_rates(a, y):
    """P(same cluster | same class) and P(same cluster | different class), exact via contingency table."""
    K = a.max() + 1; M = np.zeros((K, 4)); np.add.at(M, (a, y), 1)
    nk, nc = M.sum(1), M.sum(0); N = len(a)
    same_cls_pairs = (nc * (nc - 1)).sum(); same_both = (M * (M - 1)).sum()
    same_clu = (nk * (nk - 1)).sum()
    p_same = same_both / same_cls_pairs
    p_diff = (same_clu - same_both) / (N * (N - 1) - same_cls_pairs)
    purity = M.max(1).sum() / N
    return dict(p_share_same_class=float(p_same), p_share_diff_class=float(p_diff),
                ratio=float(p_same / max(p_diff, 1e-12)), purity=float(purity),
                nmi=float(normalized_mutual_info_score(y, a)), ari=float(adjusted_rand_score(y, a)))


def soft_agreement(p, y):
    w, b = class_sims(p, y)
    return dict(within=float(w.mean()), between=float(b.mean()), within_per_class=w.round(4).tolist())


def main():
    SPLITS = {s: SICAPv2Dataset("SICAPv2", s, "test", default_transforms(False)) for s in ["test", "train"]}
    feats, results = {}, {"geometry": {}, "prototypes": {}}
    for m, load in MODELS.items():
        bb = load().to(dev)
        for s, ds in SPLITS.items():
            f, y = extract_features(bb, DataLoader(ds, batch_size=128, num_workers=10), dev)
            feats[m, s] = (f.to(dev), y.to(dev))
            results["geometry"].setdefault(m, {})[s] = geometry(*feats[m, s])
            print(m, s, json.dumps(results["geometry"][m][s]["raw"]), flush=True)
        del bb; torch.cuda.empty_cache()

    # Test 3: DINO teacher prototypes
    for m, ck in PROTO_CKPTS.items():
        c = torch.load(ck, map_location="cpu", weights_only=False); a_ = c["args"]
        head = DINOHead(384, a_["out_dim"]).to(dev)
        head.load_state_dict({k.removeprefix("head."): v for k, v in c["teacher"].items() if k.startswith("head.")})
        center = c["dino_loss"]["center"].to(dev); T = a_["teacher_temp"]
        for s in SPLITS:
            f, y = feats[m, s]
            with torch.no_grad():
                logits = torch.cat([head(x) for x in f.split(1024)]) - center
            p = F.softmax(logits / T, dim=1); a = logits.argmax(1).cpu().numpy(); yy = y.cpu().numpy()
            K = len(np.unique(a)); r = {"n_used_prototypes": K, "dino_protos": share_rates(np.unique(a, return_inverse=True)[1], yy),
                                        "soft_assignment_agreement": soft_agreement(p, y)}
            for other in ["moco", m]:
                z = F.normalize(feats[other, s][0], dim=1).cpu().numpy()
                km = KMeans(K, n_init=3, random_state=0).fit_predict(z)
                r[f"kmeans_{other}_K{K}"] = share_rates(km, yy)
            r["random_K"] = share_rates(np.random.default_rng(0).integers(0, K, len(yy)), yy)
            results["prototypes"].setdefault(m, {})[s] = r
            print(m, s, json.dumps(r), flush=True)

    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
