"""Data pipeline: annotations -> filtered table -> leak-free split -> cached crops -> DataLoaders."""
from __future__ import annotations

import glob
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REQUIRED_COLS = ["filename", "class", "xmin", "ymin", "xmax", "ymax"]


# --------------------------------------------------------------------------- annotations
def _read_csv_safe(p):
    try:
        return pd.read_csv(p)
    except Exception as e:  # corrupt / empty file
        print("Skipping unreadable annotation file:", p, e)
        return None


def load_annotations(data_dir: Path, workers: int = 8, progress: bool = True) -> pd.DataFrame:
    """Stack every per-image CSV into one table with one row per aircraft bounding box.

    Rows whose image file is missing are dropped (and the count is printed).
    """
    data_dir = Path(data_dir)
    csv_files = sorted(glob.glob(str(data_dir / "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No annotation CSVs in {data_dir}")

    it = csv_files
    if progress:
        from tqdm.auto import tqdm
    with ThreadPoolExecutor(workers) as ex:
        mapped = ex.map(_read_csv_safe, it)
        if progress:
            mapped = tqdm(mapped, total=len(csv_files), desc="Reading annotations")
        frames = [f for f in mapped if f is not None and len(f)]
    ann = pd.concat(frames, ignore_index=True)

    missing_cols = set(REQUIRED_COLS) - set(ann.columns)
    if missing_cols:
        raise ValueError(f"Annotation files are missing columns: {sorted(missing_cols)}")

    ann["filename"] = ann["filename"].astype(str)
    ann["img_path"] = ann["filename"].apply(lambda f: str(data_dir / f"{f}.jpg"))
    exists = ann["img_path"].apply(os.path.exists)
    n_missing = int((~exists).sum())
    if n_missing:
        print(f"Dropping {n_missing} boxes whose image file is missing")
    ann = ann[exists].reset_index(drop=True)
    return add_box_stats(ann)


def add_box_stats(ann: pd.DataFrame) -> pd.DataFrame:
    ann = ann.copy()
    ann["box_w"] = ann.xmax - ann.xmin
    ann["box_h"] = ann.ymax - ann.ymin
    ann["box_short"] = ann[["box_w", "box_h"]].min(axis=1)
    return ann


# --------------------------------------------------------------------------- filtering
def filter_boxes(ann: pd.DataFrame, min_box_pixels: int, min_crops_per_class: int, verbose: bool = True):
    """Remove invalid boxes, tiny boxes and rare classes.

    Returns (filtered_df, classes, class_to_idx, report) where ``report`` records
    what was removed, so it can be documented.
    """
    if "box_short" not in ann:
        ann = add_box_stats(ann)
    n0 = len(ann)
    valid = (ann.xmax > ann.xmin) & (ann.ymax > ann.ymin)
    big_enough = ann.box_short >= min_box_pixels
    df = ann[valid & big_enough].copy()

    counts = df["class"].value_counts()
    rare = sorted(counts[counts < min_crops_per_class].index.tolist())
    df = df[~df["class"].isin(rare)].reset_index(drop=True)

    classes = sorted(df["class"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    df["label"] = df["class"].map(class_to_idx).astype(int)

    report = {
        "boxes_before": n0,
        "invalid_boxes_removed": int((~valid).sum()),
        "tiny_boxes_removed": int((valid & ~big_enough).sum()),
        "rare_classes_removed": rare,
        "boxes_after": len(df),
        "images_after": int(df.filename.nunique()),
        "num_classes": len(classes),
    }
    if verbose:
        print(f"Removed {report['invalid_boxes_removed']:,} invalid and {report['tiny_boxes_removed']:,} tiny boxes")
        print(f"Removed {len(rare)} rare classes (< {min_crops_per_class} examples): {rare}")
        print(f"Final dataset: {len(df):,} boxes, {report['images_after']:,} images, {len(classes)} classes")
    return df, classes, class_to_idx, report


# --------------------------------------------------------------------------- split
def split_by_image(df: pd.DataFrame, n_splits: int = 7, seed: int = 42) -> pd.DataFrame:
    """Assign whole source images to train / val / test with StratifiedGroupKFold.

    Every box from one photo lands in the same split, so the model can't score well
    by recognising a background it already saw (data leakage).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    df = df.copy().reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [te for _, te in sgkf.split(df, df["label"], groups=df["filename"])]
    df["split"] = "train"
    df.loc[folds[0], "split"] = "test"
    df.loc[folds[1], "split"] = "val"
    assert_no_leakage(df)
    return df


def assert_no_leakage(df: pd.DataFrame) -> None:
    imgs = {s: set(df.loc[df.split == s, "filename"]) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = imgs[a] & imgs[b]
        assert not overlap, f"LEAKAGE: {len(overlap)} images appear in both {a} and {b}"


# --------------------------------------------------------------------------- cropping
def letterbox(img: Image.Image, size: int, pad_color=(124, 116, 104)) -> Image.Image:
    """Resize keeping the aspect ratio, then pad to a square (no stretching of wing shapes)."""
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    img = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), tuple(pad_color))
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def padded_box(box, img_w: int, img_h: int, padding: float):
    """Grow (xmin, ymin, xmax, ymax) by ``padding`` x box size on each side, clipped to the image."""
    xmin, ymin, xmax, ymax = box
    bw, bh = xmax - xmin, ymax - ymin
    x0 = max(0, int(xmin - padding * bw))
    y0 = max(0, int(ymin - padding * bh))
    x1 = min(img_w, int(round(xmax + padding * bw)))
    y1 = min(img_h, int(round(ymax + padding * bh)))
    return x0, y0, x1, y1


def crop_key(row) -> str:
    """Stable file name for one box, independent of row order or filter settings."""
    return f"{row['filename']}_{int(row['xmin'])}_{int(row['ymin'])}_{int(row['xmax'])}_{int(row['ymax'])}"


def build_crop_cache(df: pd.DataFrame, cache_dir: Path, img_size: int, padding: float,
                     pad_color=(124, 116, 104), workers: int = 8, progress: bool = True) -> pd.DataFrame:
    """Crop + letterbox every box once and save it as a JPEG. Already-cached crops are reused.

    Returns ``df`` with a ``crop_path`` column (rows whose image could not be read are dropped).
    """
    out_dir = Path(cache_dir) / f"size{img_size}_pad{int(padding * 100)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["crop_path"] = [str(out_dir / f"{crop_key(r)}.jpg") for _, r in df.iterrows()]
    todo = df[~df["crop_path"].apply(os.path.exists)]

    def process(item):
        path, rows = item
        try:
            im = Image.open(path).convert("RGB")
        except Exception:
            return list(rows.index)  # unreadable image -> report its rows as failed
        failed = []
        for idx, r in rows.iterrows():
            x0, y0, x1, y1 = padded_box((r.xmin, r.ymin, r.xmax, r.ymax), im.width, im.height, padding)
            if x1 <= x0 or y1 <= y0:
                failed.append(idx)
                continue
            letterbox(im.crop((x0, y0, x1, y1)), img_size, pad_color).save(r.crop_path, quality=95)
        return failed

    failed = []
    if len(todo):
        items = list(todo.groupby("img_path"))
        with ThreadPoolExecutor(workers) as ex:
            mapped = ex.map(process, items)
            if progress:
                from tqdm.auto import tqdm
                mapped = tqdm(mapped, total=len(items), desc="Cropping")
            for f in mapped:
                failed.extend(f)
    else:
        print(f"All {len(df):,} crops already cached in {out_dir}")
    if failed:
        print(f"Could not crop {len(failed)} boxes (unreadable image or empty box) - dropped")
    df = df.drop(index=failed).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- torch datasets
def make_transforms(img_size: int, mean, std, pad_color=(124, 116, 104)):
    from torchvision import transforms

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10, fill=tuple(pad_color)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return train_tf, eval_tf


class AircraftDataset:
    """Map-style dataset returning (image_tensor, label) for each cached crop.

    (DataLoader only needs __len__ and __getitem__, so this module stays importable without torch.)
    """

    def __init__(self, frame: pd.DataFrame, tf):
        self.paths = frame["crop_path"].tolist()
        self.labels = frame["label"].astype(int).tolist()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert("RGB")), self.labels[i]


def make_loaders(train_df, val_df, test_df, train_tf, eval_tf, batch_size, num_workers=0):
    import torch
    from torch.utils.data import DataLoader

    pin = torch.cuda.is_available()
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin)
    return (DataLoader(AircraftDataset(train_df, train_tf), shuffle=True, **kw),
            DataLoader(AircraftDataset(val_df, eval_tf), shuffle=False, **kw),
            DataLoader(AircraftDataset(test_df, eval_tf), shuffle=False, **kw))


def class_weights(train_labels, num_classes: int):
    """sqrt-inverse-frequency weights so rare aircraft count more in the loss."""
    import torch

    cnt = pd.Series(train_labels).value_counts().reindex(range(num_classes), fill_value=1).values.astype(float)
    return torch.tensor((cnt.sum() / cnt / num_classes) ** 0.5, dtype=torch.float32)


# --------------------------------------------------------------------------- baselines
def baseline_predictions(train_labels, n: int, num_classes: int, seed: int = 42):
    """Predictions of the two trivial baselines for ``n`` samples.

    Both use *training* labels only, so they never peek at the evaluation data.
    """
    train_labels = np.asarray(train_labels)
    majority = int(pd.Series(train_labels).mode()[0])
    freq = pd.Series(train_labels).value_counts(normalize=True).reindex(range(num_classes), fill_value=0).values
    rng = np.random.default_rng(seed)
    return {
        "majority": np.full(n, majority),
        "random_by_frequency": rng.choice(num_classes, size=n, p=freq),
    }, majority
