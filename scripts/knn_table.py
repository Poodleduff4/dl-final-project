"""Frozen k-NN test metrics (labelled train -> official test) for every backbone in the paper."""
import json, sys
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dl_final_project.data.dataset import SICAPv2Dataset, default_transforms
from dl_final_project.evaluate import extract_features, grading_metrics, knn_predict
from dl_final_project.models.backbone import load_ssl_backbone, load_imagenet_backbone

def main():
    dev = torch.device("cuda"); out = {}
    loaders = {s: DataLoader(SICAPv2Dataset("SICAPv2", s, "test", default_transforms(False)), batch_size=128, num_workers=10) for s in ("train", "test")}
    for m in ["moco_vits", "dino_vits", "dino_vits_nokoleo", "dino_vits_in1k", "imagenet"]:
        bb = (load_imagenet_backbone() if m == "imagenet" else load_ssl_backbone(f"runs/{m}/checkpoint.pt")).to(dev)
        ftr, ytr = extract_features(bb, loaders["train"], dev); fte, yte = extract_features(bb, loaders["test"], dev)
        r = grading_metrics(yte, knn_predict(ftr, ytr, fte, 4)); C = np.array(r["confusion"])
        r["recall"] = (C.diagonal() / C.sum(1)).tolist(); r["bal"] = float(np.mean(r["recall"])); out[m] = r
        print(m, {k: round(r[k], 3) for k in ("acc", "macro_f1", "qwk", "bal")}, np.round(r["recall"], 3), C.tolist(), flush=True)
    Path("runs/fn_analysis/knn_test.json").write_text(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
