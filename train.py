#!/usr/bin/env python
"""Train and evaluate the aircraft type classifier end to end, in one command.

    python train.py                      # auto: full comparison on a GPU, fast linear probe on a CPU
    python train.py --models resnet18_probe            # ~20-40 min on a laptop CPU
    python train.py --models scratch_cnn resnet18_finetune   # the full comparison (GPU recommended)
    python train.py --quick              # 2-3 minute smoke test on a small subset

Everything it produces goes into ./outputs (see README, "What train.py produces").
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from aircraft import data as D  # noqa: E402
from aircraft import engine as E  # noqa: E402
from aircraft import report as R  # noqa: E402
from aircraft.config import REPO_ROOT, Config, download_dataset, resolve_data_dir, set_seed  # noqa: E402
from aircraft.models import build_model, count_params, save_checkpoint  # noqa: E402

MODEL_CHOICES = ("scratch_cnn", "resnet18_finetune", "resnet18_probe")
PRETTY = {"scratch_cnn": "Scratch CNN", "resnet18_finetune": "ResNet-18 (fine-tuned)",
          "resnet18_probe": "ResNet-18 (frozen backbone, linear probe)"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", help="folder with the Kaggle images + CSVs (default: ./data or $AIRCRAFT_DATA_DIR)")
    p.add_argument("--download", action="store_true", help="download the dataset from Kaggle first (needs a Kaggle API token)")
    p.add_argument("--models", nargs="+", default=["auto"], choices=("auto",) + MODEL_CHOICES)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "outputs"))
    p.add_argument("--cache-dir", default=str(REPO_ROOT / "crop_cache"), help="where resized crops are cached")
    p.add_argument("--epochs-scratch", type=int, default=25)
    p.add_argument("--epochs-pretrained", type=int, default=12)
    p.add_argument("--epochs-probe", type=int, default=60)
    p.add_argument("--img-size", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (try 4 on Linux/Colab)")
    p.add_argument("--quick", action="store_true", help="smoke test: <=40 boxes per class, 2 epochs")
    p.add_argument("--max-per-class", type=int, default=None, help="cap boxes per class (for experiments)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-imagenet", action="store_true",
                   help="TESTING ONLY: skip downloading ImageNet weights (ResNet starts random)")
    p.add_argument("--n-examples", type=int, default=12, help="test crops copied to ./examples for the demo")
    return p.parse_args(argv)


class Logger:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *msg):
        line = " ".join(str(m) for m in msg)
        print(line, flush=True)
        self.f.write(line + "\n"); self.f.flush()


def main(argv=None):
    args = parse_args(argv)
    cfg = Config(out_dir=Path(args.out_dir), cache_dir=Path(args.cache_dir), img_size=args.img_size, batch_size=args.batch_size,
                 num_workers=args.num_workers, seed=args.seed)
    cfg.make_dirs()
    out = Path(cfg.out_dir)
    log = Logger(out / "train_log.txt")
    set_seed(cfg.seed)
    device = E.get_device()
    t_start = time.time()

    models = args.models
    if models == ["auto"]:
        models = ["scratch_cnn", "resnet18_finetune"] if device.type == "cuda" else ["resnet18_probe"]
    if args.quick:
        args.epochs_scratch = args.epochs_pretrained = 2
        args.epochs_probe = 10
        args.max_per_class = args.max_per_class or 40

    log(f"Run started {datetime.now():%Y-%m-%d %H:%M} | device={device} | torch {torch.__version__} | "
        f"python {platform.python_version()} | {platform.system()}")
    log(f"Models to train: {models}")
    if device.type == "cpu" and any(m != "resnet18_probe" for m in models):
        log("WARNING: training CNNs end to end on a CPU takes many hours. Consider a GPU (e.g. Google Colab) "
            "or `--models resnet18_probe`. See README.")

    # ---------------------------------------------------------------- data
    data_dir = download_dataset() if args.download else resolve_data_dir(args.data_dir)
    log(f"Dataset folder: {data_dir}")
    ann = D.load_annotations(data_dir)
    df, classes, class_to_idx, filt = D.filter_boxes(ann, cfg.min_box_pixels, cfg.min_crops_per_class)
    if args.max_per_class:
        # keep up to N source images per class (whole images, so the split stays leak-free)
        keep = set()
        for _, g in df.groupby("class"):
            imgs = g.filename.drop_duplicates()
            keep.update(imgs.sample(min(len(imgs), args.max_per_class), random_state=cfg.seed))
        df = df[df.filename.isin(keep)].reset_index(drop=True)
        log(f"Subsampled to <= {args.max_per_class} images per class: {len(df):,} boxes")
    df = D.split_by_image(df, cfg.n_splits, cfg.seed)
    log("Split check passed: no source image appears in more than one split")
    df = D.build_crop_cache(df, cfg.cache_dir, cfg.img_size, cfg.box_padding, cfg.pad_color)
    train_df, val_df, test_df = [df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")]
    split_summary = df.groupby("split").agg(images=("filename", "nunique"), boxes=("label", "size"),
                                            classes=("label", "nunique"))
    log(split_summary.to_string())
    json.dump(classes, open(out / "classes.json", "w"), indent=0)

    train_tf, eval_tf = D.make_transforms(cfg.img_size, cfg.mean, cfg.std, cfg.pad_color)
    train_loader, val_loader, test_loader = D.make_loaders(train_df, val_df, test_df, train_tf, eval_tf,
                                                           cfg.batch_size, cfg.num_workers)
    # For the linear probe, features come from un-augmented images
    probe_train_loader, _, _ = D.make_loaders(train_df, val_df, test_df, eval_tf, eval_tf,
                                              cfg.batch_size, cfg.num_workers)
    cw = D.class_weights(train_df.label, len(classes))

    # ---------------------------------------------------------------- baselines (val)
    val_base, majority = D.baseline_predictions(train_df.label, len(val_df), len(classes), cfg.seed)
    val_rows = {f"Baseline: majority class ({classes[majority]})": E.metrics(val_df.label, val_base["majority"]),
                "Baseline: random by class frequency": E.metrics(val_df.label, val_base["random_by_frequency"])}

    # ---------------------------------------------------------------- train
    trained, hists, train_minutes = {}, {}, {}
    for name in models:
        t0 = time.time()
        pretrained = name.startswith("resnet18") and not args.no_imagenet
        arch = "scratch_cnn" if name == "scratch_cnn" else "resnet18"
        model = build_model(arch, len(classes), pretrained=pretrained)
        log(f"\n=== Training {PRETTY[name]} ({count_params(model):.2f}M params, ImageNet init={pretrained}) ===")
        if name == "resnet18_probe":
            model, h = E.train_linear_probe(model, probe_train_loader, val_loader, device, cw,
                                            epochs=args.epochs_probe, seed=cfg.seed, log=log)
        else:
            epochs = args.epochs_scratch if name == "scratch_cnn" else args.epochs_pretrained
            lr = cfg.lr_scratch if name == "scratch_cnn" else cfg.lr_pretrained
            model, h = E.train_model(model, train_loader, val_loader, epochs, lr, device, cw, name=name,
                                     seed=cfg.seed, resume_path=out / f"{name}_resume.pt", log=log)
        trained[name], hists[PRETTY[name]] = (model, arch), h
        train_minutes[name] = (time.time() - t0) / 60
        yv, pv, prv = E.predict(model, val_loader, device)
        val_rows[PRETTY[name]] = E.metrics(yv, pv, prv, len(classes))
        save_checkpoint(out / "models" / f"{name}.pt", model, arch, classes, cfg.img_size, cfg.mean, cfg.std,
                        cfg.pad_color, cfg.box_padding, extra={"model_name": name, "val": val_rows[PRETTY[name]]})
        log(f"{PRETTY[name]} trained in {train_minutes[name]:.1f} min | val: "
            + ", ".join(f"{k}={v:.3f}" for k, v in val_rows[PRETTY[name]].items()))

    R.learning_curves(hists, out / "learning_curves.png")
    val_table = pd.DataFrame(val_rows).T
    val_table.to_csv(out / "validation_results.csv")

    # ---------------------------------------------------------------- model selection (validation only)
    best = max(models, key=lambda n: val_rows[PRETTY[n]]["macro_F1"])
    best_model, best_arch = trained[best]
    log(f"\nSelected model (highest validation macro-F1): {PRETTY[best]}")

    # ---------------------------------------------------------------- test, used once
    test_rows, test_preds = {}, {}
    for name in models:
        y, p, pr = E.predict(trained[name][0], test_loader, device)
        test_rows[PRETTY[name]] = E.metrics(y, p, pr, len(classes))
        test_preds[name] = (y, p, pr)
    test_base, _ = D.baseline_predictions(train_df.label, len(test_df), len(classes), cfg.seed)
    test_rows[f"Baseline: majority class ({classes[majority]})"] = E.metrics(test_df.label, test_base["majority"])
    test_rows["Baseline: random by class frequency"] = E.metrics(test_df.label, test_base["random_by_frequency"])
    test_table = pd.DataFrame(test_rows).T[["accuracy", "top5", "macro_F1"]]
    test_table.to_csv(out / "test_results.csv")
    log("\nTEST results (held-out, used once):\n" + test_table.round(3).to_string())

    y_true, y_pred, y_prob = test_preds[best]
    per_class = R.per_class_table(y_true, y_pred, classes)
    per_class.to_csv(out / "per_class_metrics.csv")
    _, confused = R.confusion_figures(y_true, y_pred, classes, f"{PRETTY[best]}, TEST set", out)
    sizes = R.size_table(test_df, y_pred)
    sizes.to_csv(out / "accuracy_by_size.csv")
    R.prediction_grid(test_df, y_pred, y_prob, classes, out / "demo_test_predictions.png", seed=cfg.seed)
    wrong = np.where(y_pred != y_true)[0]
    if len(wrong):
        R.prediction_grid(test_df.iloc[wrong].reset_index(drop=True), y_pred[wrong], y_prob[wrong], classes,
                          out / "misclassified_examples.png", n=16, seed=cfg.seed,
                          title="Misclassified TEST crops (what the model gets wrong)")

    # ---------------------------------------------------------------- deliverables
    ckpt = save_checkpoint(out / "best_aircraft_classifier.pt", best_model, best_arch, classes, cfg.img_size,
                           cfg.mean, cfg.std, cfg.pad_color, cfg.box_padding,
                           extra={"model_name": best, "test": test_rows[PRETTY[best]],
                                  "trained": f"{datetime.now():%Y-%m-%d}", "quick_run": bool(args.quick)})
    log(f"Saved checkpoint: {ckpt} ({ckpt.stat().st_size / 1e6:.1f} MB)")
    export_examples(test_df, y_pred, classes, REPO_ROOT / "examples", args.n_examples, cfg.seed)

    summary = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M}", "device": str(device), "quick_run": bool(args.quick),
        "dataset": filt, "split": split_summary.to_dict(), "models_trained": models,
        "train_minutes": train_minutes, "selected_model": PRETTY[best],
        "validation": val_rows, "test": test_rows, "total_minutes": (time.time() - t_start) / 60,
    }
    json.dump(summary, open(out / "metrics.json", "w"), indent=2, default=float)
    write_results_md(out, summary, val_table, test_table, per_class, confused, sizes, PRETTY[best], args.quick)
    log(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Results summary: {out / 'RESULTS.md'}")


def export_examples(test_df, y_pred, classes, folder: Path, n: int, seed: int):
    """Copy a few held-out test crops into ./examples so `python predict.py --examples` works right after cloning."""
    if n <= 0:
        return
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    # one crop per class, from the most common classes, so the examples are varied
    picks = (test_df.assign(pred=y_pred).sample(frac=1, random_state=seed)
             .drop_duplicates("class").head(n))
    rows = []
    for i, (_, r) in enumerate(picks.iterrows(), 1):
        name = f"example_{i:02d}.jpg"
        shutil.copy(r.crop_path, folder / name)
        rows.append({"file": name, "true_class": r["class"]})
    pd.DataFrame(rows).to_csv(folder / "labels.csv", index=False)


def write_results_md(out, s, val_table, test_table, per_class, confused, sizes, best, quick):
    def md(df):
        return df.round(3).to_markdown() if hasattr(df, "to_markdown") else df.round(3).to_string()

    warn = ("\n> **This was a `--quick` smoke-test run on a small subset. These numbers are not the "
            "project results.**\n" if quick else "")
    text = f"""# Results ({s['date']})
{warn}
Device: `{s['device']}` | total run time: {s['total_minutes']:.0f} min | selected model: **{best}**

## Dataset after filtering
- {s['dataset']['boxes_after']:,} aircraft boxes in {s['dataset']['images_after']:,} images, {s['dataset']['num_classes']} classes
- removed {s['dataset']['tiny_boxes_removed']:,} tiny boxes (< 32 px) and {s['dataset']['invalid_boxes_removed']:,} invalid boxes
- rare classes removed: {s['dataset']['rare_classes_removed'] or 'none'}

## Validation set (used to pick the model)
{md(val_table)}

## Held-out TEST set (evaluated once, after model selection)
{md(test_table)}

## Accuracy by aircraft size in the image (selected model, test set)
{md(sizes)}

## Weakest 10 classes (selected model, test set)
{md(per_class.head(10))}

## Most-confused pairs (true -> predicted)
{md(confused.set_index('true_class'))}

Figures: `learning_curves.png`, `confusion_matrix_full.png`, `confusion_matrix_top25.png`,
`demo_test_predictions.png`, `misclassified_examples.png`.
"""
    (out / "RESULTS.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
