"""Project settings and dataset-path discovery.

No machine-specific paths live in the code. The dataset folder is resolved in
this order:
  1. an explicit path passed by the caller (e.g. ``train.py --data-dir``),
  2. the ``AIRCRAFT_DATA_DIR`` environment variable,
  3. ``./data`` inside the repository (the location the README tells you to use).
Inside whichever folder is chosen, we search for the sub-folder that actually
holds the paired ``<id>.jpg`` / ``<id>.csv`` files, so it doesn't matter
whether you point at ``archive/``, ``archive/dataset/`` or ``data/``.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"
KAGGLE_DATASET = "a2015003713/militaryaircraftdetectiondataset"


@dataclass
class Config:
    # ---------- Paths ----------
    cache_dir: Path = REPO_ROOT / "crop_cache"   # resized crops (rebuilt automatically)
    out_dir: Path = REPO_ROOT / "outputs"        # checkpoint, metrics, figures

    # ---------- Data filtering ----------
    min_box_pixels: int = 32        # drop boxes whose shorter side is smaller than this
    min_crops_per_class: int = 20   # drop classes with fewer examples than this
    box_padding: float = 0.05       # extra context around each box when cropping

    # ---------- Split (by source image) ----------
    n_splits: int = 7               # 1 fold test, 1 fold val, 5 folds train (~72/14/14)
    seed: int = 42

    # ---------- Model / training ----------
    img_size: int = 160
    batch_size: int = 64
    epochs_scratch: int = 25
    epochs_pretrained: int = 12
    lr_scratch: float = 2e-3
    lr_pretrained: float = 1e-3
    num_workers: int = 0            # 0 is safest on Windows / Jupyter

    # ImageNet normalisation (needed by the pretrained model, harmless otherwise)
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)
    pad_color: tuple = (124, 116, 104)

    extra: dict = field(default_factory=dict)

    def make_dirs(self) -> None:
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        Path(self.out_dir).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Seed every RNG we use so splits and training runs are repeatable."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _has_pairs(folder: Path, need: int = 3) -> bool:
    """True if ``folder`` directly contains at least ``need`` <id>.jpg files with a matching <id>.csv."""
    found = 0
    try:
        for csv in folder.glob("*.csv"):
            if csv.with_suffix(".jpg").exists():
                found += 1
                if found >= need:
                    return True
    except OSError:
        return False
    return False


def find_data_dir(explicit: str | os.PathLike | None = None) -> Path:
    """Return the folder holding the paired .jpg/.csv files, or raise a helpful error."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("AIRCRAFT_DATA_DIR"):
        candidates.append(Path(os.environ["AIRCRAFT_DATA_DIR"]))
    candidates.append(DEFAULT_DATA_DIR)

    for root in candidates:
        root = root.expanduser()
        if not root.exists():
            continue
        if _has_pairs(root):
            return root
        # Look up to three levels down (handles archive/ -> dataset/ etc.)
        for depth_glob in ("*", "*/*", "*/*/*"):
            for sub in sorted(root.glob(depth_glob)):
                if sub.is_dir() and _has_pairs(sub):
                    return sub

    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Could not find the aircraft dataset (paired <id>.jpg + <id>.csv files).\n"
        f"Looked in:\n  {tried}\n"
        "Fix: download it with `python train.py --download`, or unzip the Kaggle archive into ./data, "
        "or pass --data-dir / set AIRCRAFT_DATA_DIR. See README.md, step 3."
    )


def download_dataset(target: Path = DEFAULT_DATA_DIR) -> Path:
    """Download the Kaggle dataset with kagglehub (needs a free Kaggle account + API token).

    Returns the folder that holds the image/CSV pairs.
    """
    try:
        import kagglehub
    except ImportError as e:  # pragma: no cover - depends on the user's machine
        raise ImportError("Run `pip install kagglehub` first (it is in requirements.txt).") from e
    path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    print(f"Kaggle dataset downloaded to: {path}")
    # Record the location so later runs find it without re-downloading.
    target.mkdir(parents=True, exist_ok=True)
    (target / "DATASET_LOCATION.txt").write_text(str(path))
    return find_data_dir(path)


def resolve_data_dir(explicit=None) -> Path:
    """find_data_dir, plus support for the pointer file written by download_dataset."""
    pointer = DEFAULT_DATA_DIR / "DATASET_LOCATION.txt"
    if explicit is None and not os.environ.get("AIRCRAFT_DATA_DIR") and pointer.exists():
        try:
            return find_data_dir(pointer.read_text().strip())
        except FileNotFoundError:
            pass
    return find_data_dir(explicit)
