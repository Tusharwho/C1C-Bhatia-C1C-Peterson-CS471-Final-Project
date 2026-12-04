"""Tiny synthetic stand-in for the Kaggle dataset, so the tests run anywhere in seconds.

It has exactly the Kaggle layout: ``<id>.jpg`` plus ``<id>.csv`` with columns
filename,width,height,class,xmin,ymin,xmax,ymax. Each class is a solid-coloured
rectangle on a noisy background, so a correct pipeline can learn it perfectly and a
broken one (e.g. labels attached to the wrong crop) cannot.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CLASS_COLORS = {"C130": (40, 200, 40), "F16": (220, 30, 30), "MQ9": (30, 60, 230)}
RARE_CLASS = ("X29", (230, 230, 30))   # appears only twice -> must be filtered out


def make_dataset(folder: Path, images_per_class: int = 30, seed: int = 0, size=(240, 180)) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    W, H = size
    plan = [c for c in CLASS_COLORS for _ in range(images_per_class)] + [RARE_CLASS[0]] * 2
    colors = dict(CLASS_COLORS, **{RARE_CLASS[0]: RARE_CLASS[1]})
    for i, cls in enumerate(plan):
        fid = f"img{i:04d}"
        arr = rng.integers(90, 160, size=(H, W, 3), dtype=np.uint8)
        rows = []
        n_boxes = 2 if i % 3 == 0 else 1          # some images hold two aircraft (tests the group split)
        for b in range(n_boxes):
            bw, bh = int(rng.integers(60, 100)), int(rng.integers(40, 70))
            x0 = 5 + b * (W // 2)
            y0 = int(rng.integers(5, H - bh - 5))
            x1, y1 = min(W - 1, x0 + bw), y0 + bh
            arr[y0:y1, x0:x1] = colors[cls]
            rows.append([fid, W, H, cls, x0, y0, x1, y1])
        if i % 10 == 0:                            # a tiny box (< 32 px) that must be filtered out
            arr[2:12, W - 14:W - 4] = colors[cls]
            rows.append([fid, W, H, cls, W - 14, 2, W - 4, 12])
        if i == 1:                                 # an invalid box (xmax <= xmin)
            rows.append([fid, W, H, cls, 50, 50, 40, 90])
        Image.fromarray(arr).save(folder / f"{fid}.jpg", quality=95)
        pd.DataFrame(rows, columns=["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]) \
          .to_csv(folder / f"{fid}.csv", index=False)
    # an annotation whose image is missing
    pd.DataFrame([["ghost", W, H, "F16", 0, 0, 50, 50]],
                 columns=["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]) \
      .to_csv(folder / "ghost.csv", index=False)
    return folder


if __name__ == "__main__":  # python tests/synthetic.py <folder>  -> build a dataset for a smoke test of train.py
    import sys
    print(make_dataset(Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic_data"), images_per_class=60))
