"""Figures and tables for the write-up: learning curves, confusion matrices, per-class and size analysis."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def _plt():
    # Figures are saved to disk and closed; scripts select the non-interactive "Agg" backend,
    # and the notebook shows the saved PNGs.
    import matplotlib.pyplot as plt
    return plt


def learning_curves(hists: dict, path: Path):
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    for name, h in hists.items():
        ax[0].plot(range(1, len(h["train_loss"]) + 1), h["train_loss"], label=name)
        ax[1].plot(range(1, len(h["train_acc"]) + 1), h["train_acc"], "--", label=f"{name} train")
        ax[1].plot(range(1, len(h["val_acc"]) + 1), h["val_acc"], label=f"{name} val")
        ax[2].plot(range(1, len(h["val_f1"]) + 1), h["val_f1"], label=name)
    ax[0].set_title("Training loss"); ax[1].set_title("Accuracy (dashed = train, solid = val)")
    ax[2].set_title("Validation macro-F1")
    for a in ax:
        a.set_xlabel("epoch"); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def per_class_table(y_true, y_pred, classes) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=range(len(classes)), target_names=classes,
                                output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.iloc[:len(classes)].sort_values("f1-score")


def confusion_figures(y_true, y_pred, classes, title: str, out_dir: Path):
    """Full row-normalised matrix, a readable top-25 count matrix, and the most-confused pairs."""
    import seaborn as sns
    plt = _plt()
    n = len(classes)
    cm = confusion_matrix(y_true, y_pred, labels=range(n))
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig = plt.figure(figsize=(20, 18))
    sns.heatmap(cm_norm, cmap="viridis", xticklabels=classes, yticklabels=classes,
                cbar_kws={"label": "fraction of true class"})
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion matrix (row-normalised) - {title}")
    plt.xticks(fontsize=5, rotation=90); plt.yticks(fontsize=5); plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_full.png", dpi=150); plt.close(fig)

    top_idx = np.argsort(-cm.sum(axis=1))[:25]
    fig = plt.figure(figsize=(12, 10))
    sns.heatmap(cm[np.ix_(top_idx, top_idx)], annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=[classes[i] for i in top_idx], yticklabels=[classes[i] for i in top_idx])
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion matrix (counts), 25 most frequent classes - {title}")
    plt.tight_layout(); fig.savefig(out_dir / "confusion_matrix_top25.png", dpi=150); plt.close(fig)

    pairs = [(classes[i], classes[j], int(cm[i, j])) for i in range(n) for j in range(n) if i != j and cm[i, j] > 0]
    conf = pd.DataFrame(sorted(pairs, key=lambda t: -t[2])[:15], columns=["true_class", "predicted_as", "count"])
    conf.to_csv(out_dir / "most_confused_pairs.csv", index=False)
    return cm, conf


def size_table(test_df: pd.DataFrame, y_pred) -> pd.DataFrame:
    t = test_df.copy()
    t["correct"] = t["label"].values == np.asarray(y_pred)
    t["size_bin"] = pd.cut(t.box_short, [0, 64, 128, 256, 512, np.inf],
                           labels=["<64px", "64-128", "128-256", "256-512", ">512px"])
    return t.groupby("size_bin", observed=True).agg(n=("correct", "size"), accuracy=("correct", "mean"))


def prediction_grid(test_df: pd.DataFrame, y_pred, y_prob, classes, path: Path, n: int = 24, seed: int = 42,
                    title: str = "Held-out TEST crops: model predictions"):
    """Picture of random test crops with true label, predicted label and confidence (green = right)."""
    from PIL import Image
    plt = _plt()
    n = min(n, len(test_df))
    idx = np.random.default_rng(seed).choice(len(test_df), size=n, replace=False)
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 3.0 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), idx):
        r = test_df.iloc[i]
        ok = int(y_pred[i]) == int(r["label"])
        with Image.open(r["crop_path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"true: {r['class']}\npred: {classes[int(y_pred[i])]} ({y_prob[i].max():.0%})",
                     fontsize=9, color="green" if ok else "red")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
