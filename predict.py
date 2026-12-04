#!/usr/bin/env python
"""Predict aircraft type with the trained model (no dataset or training needed).

    python predict.py --examples                         # run on the bundled held-out test crops in ./examples
    python predict.py my_photo.jpg                       # image already cropped to one aircraft
    python predict.py scene.jpg --box 835 526 1233 741   # full image + bounding box (xmin ymin xmax ymax)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from aircraft.config import REPO_ROOT
from aircraft.engine import get_device
from aircraft.inference import predict_aircraft
from aircraft.models import load_checkpoint

DEFAULT_CKPT = REPO_ROOT / "outputs" / "best_aircraft_classifier.pt"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*", help="image file(s)")
    p.add_argument("--box", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
    p.add_argument("--examples", action="store_true", help="predict every image in ./examples and score it")
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args(argv)

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        sys.exit(f"Checkpoint not found: {ckpt}\nTrain one first with `python train.py` (see README).")
    device = get_device()
    model, meta = load_checkpoint(ckpt, device)
    info = meta.get("extra", {})
    print(f"Loaded {meta['arch']} ({info.get('model_name', '')}) with {len(meta['classes'])} classes from {ckpt}")
    if info.get("quick_run"):
        print("NOTE: this checkpoint came from a --quick smoke-test run; predictions will be poor.")

    if args.examples:
        folder = REPO_ROOT / "examples"
        labels = pd.read_csv(folder / "labels.csv")
        correct = 0
        print(f"\n{'file':<16}{'true':<12}{'predicted':<12}{'conf':>6}   top-3")
        for _, r in labels.iterrows():
            top = predict_aircraft(model, meta, folder / r.file, top_k=args.top_k, device=device)
            ok = top[0][0] == r.true_class
            correct += ok
            top3 = ", ".join(f"{c} {p:.0%}" for c, p in top[:3])
            print(f"{r.file:<16}{r.true_class:<12}{top[0][0]:<12}{top[0][1]:>6.0%}   {top3}  {'OK' if ok else 'WRONG'}")
        print(f"\n{correct}/{len(labels)} example crops classified correctly (top-1).")
        return 0

    if not args.images:
        p.error("give an image path, or use --examples")
    for img in args.images:
        top = predict_aircraft(model, meta, img, box=args.box, top_k=args.top_k, device=device)
        print(f"\n{img}")
        for rank, (c, prob) in enumerate(top, 1):
            print(f"  {rank}. {c:<12} {prob:6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
