"""Patch-level grade fractions derived from the SICAPv2 annotation masks.

The masks are 8-bit grayscale (JPEG-like artefacts at region edges), not the 0..3 codes in the readme.
Observed levels: 0 = unannotated, ~50 = G3, ~100 = G4, ~150 = G4 cribriform, ~200 = G5; some slides use
shifted levels (65, 85, 165, 185). Values below 30 are edge noise and treated as unannotated.

Cached as CSV: one row per image with pixel fractions ``frac_G3, frac_G4, frac_G5`` (of the whole patch).
Regenerate with ``uv run python -m dl_final_project.data.soft_labels``.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Upper bounds (exclusive) of each mask-intensity bin
BINS = [(30, None), (80, "G3"), (175, "G4"), (256, "G5")]
CACHE = Path("runs/cache/soft_labels.csv")


def grade_fractions(mask_path: Path) -> tuple[float, float, float]:
    hist = np.bincount(np.asarray(Image.open(mask_path)).ravel(), minlength=256) / (512 * 512)
    out, lo = {}, 0
    for hi, name in BINS:
        if name:
            out[name] = float(hist[lo:hi].sum())
        lo = hi
    return out["G3"], out["G4"], out["G5"]


def build_cache(root: str | Path = "SICAPv2", cache: Path = CACHE) -> pd.DataFrame:
    masks = sorted((Path(root) / "masks").iterdir())
    with ProcessPoolExecutor() as ex:
        fracs = list(ex.map(grade_fractions, masks, chunksize=64))
    df = pd.DataFrame(fracs, columns=["frac_G3", "frac_G4", "frac_G5"])
    df.insert(0, "image_name", [m.name for m in masks])
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def load_soft_labels(root: str | Path = "SICAPv2", cache: Path = CACHE) -> pd.DataFrame:
    return (pd.read_csv(cache) if cache.exists() else build_cache(root, cache)).set_index("image_name")


if __name__ == "__main__":
    df = build_cache()
    print(f"wrote {len(df)} rows to {CACHE}")
