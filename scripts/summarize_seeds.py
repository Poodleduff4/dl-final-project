"""Mean +/- sample std over fine-tuning seeds on the official test split (runs/ft_seeds/<model>/seed*)."""
import json
from pathlib import Path
import numpy as np

root, out = Path("runs/ft_seeds"), {}
for m in ["random", "imagenet", "moco", "dino", "dino_nokoleo", "dino_in1k"]:
    rows = []
    for f in sorted((root / m).glob("seed*/results.json")):
        r = json.loads(f.read_text()); C = np.array(r["confusion"]); rec = C.diagonal() / C.sum(1)
        rows.append([r["acc"], r["macro_f1"], r["qwk"], rec.mean(), *rec])
    if not rows:
        continue
    a, names = np.array(rows), ["acc", "macro_f1", "qwk", "bal", "NC", "G3", "G4", "G5"]
    sd = a.std(0, ddof=1) if len(a) > 1 else np.full(a.shape[1], np.nan)
    out[m] = {"n": len(a), **{k: {"mean": float(a[:, i].mean()), "std": float(sd[i]), "values": a[:, i].tolist()} for i, k in enumerate(names)}}
    print(f"{m:13s} n={len(a)} " + " ".join(f"{k}={a[:, i].mean():.3f}±{sd[i]:.3f}" for i, k in enumerate(names)))
(root / "summary.json").write_text(json.dumps(out, indent=2))
