"""Correctness tests T1-T8.

Run:  python -m pytest -v
They use a small synthetic dataset with the same file layout as the Kaggle data
(tests/synthetic.py), so they need no download, no GPU and no internet, and finish
in under a minute. Each test states the behaviour it checks.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from aircraft import data as D
from aircraft.engine import metrics, predict, train_model
from aircraft.inference import predict_aircraft
from aircraft.models import build_model, load_checkpoint, save_checkpoint
from synthetic import CLASS_COLORS, RARE_CLASS

MIN_BOX, MIN_PER_CLASS = 32, 20


@pytest.fixture(scope="module")
def ann(synth_dir):
    return D.load_annotations(synth_dir, progress=False)


@pytest.fixture(scope="module")
def filtered(ann):
    return D.filter_boxes(ann, MIN_BOX, MIN_PER_CLASS, verbose=False)


@pytest.fixture(scope="module")
def split_df(filtered):
    return D.split_by_image(filtered[0], n_splits=5, seed=42)


# --------------------------------------------------------------------------------------------- T1
def test_T1_annotations_load_one_row_per_box(synth_dir, ann):
    """T1. Every per-image CSV is stacked into one table with one row per bounding box;
    each row points at its own image, and boxes whose image file is missing are dropped."""
    n_rows_on_disk = sum(len(pd.read_csv(p)) for p in synth_dir.glob("*.csv") if p.stem != "ghost")
    assert len(ann) == n_rows_on_disk
    assert "ghost" not in set(ann.filename)                      # missing image -> dropped
    assert all(p.endswith(f"{f}.jpg") for p, f in zip(ann.img_path, ann.filename))
    assert ann.groupby("filename").size().max() >= 2               # multi-aircraft images kept as separate rows
    assert (ann.box_short == np.minimum(ann.xmax - ann.xmin, ann.ymax - ann.ymin)).all()


# --------------------------------------------------------------------------------------------- T2
def test_T2_filter_removes_invalid_tiny_and_rare(ann, filtered):
    """T2. Filtering removes boxes with invalid coordinates, boxes smaller than MIN_BOX_PIXELS and
    classes with fewer than MIN_CROPS_PER_CLASS examples, reports what it removed, and maps the
    remaining class names to contiguous integer labels 0..K-1 in sorted order."""
    df, classes, class_to_idx, report = filtered
    assert (df.xmax > df.xmin).all() and (df.ymax > df.ymin).all()
    assert (df.box_short >= MIN_BOX).all()
    assert report["invalid_boxes_removed"] >= 1 and report["tiny_boxes_removed"] >= 1
    assert RARE_CLASS[0] not in classes and report["rare_classes_removed"] == [RARE_CLASS[0]]
    assert classes == sorted(CLASS_COLORS)
    assert sorted(df.label.unique()) == list(range(len(classes)))
    assert all(class_to_idx[c] == l for c, l in zip(df["class"], df.label))


# --------------------------------------------------------------------------------------------- T3
def test_T3_split_is_by_image_with_no_leakage(filtered, split_df):
    """T3. The train/val/test split keeps every box of a source image in the same split (no leakage),
    assigns every box exactly once, and gives every class examples in every split.
    The leakage check itself must fire when an image is placed in two splits."""
    assert len(split_df) == len(filtered[0])
    assert split_df.groupby("filename").split.nunique().max() == 1
    D.assert_no_leakage(split_df)
    assert set(split_df.split) == {"train", "val", "test"}
    assert (split_df.groupby("split")["class"].nunique() == len(filtered[1])).all()
    leaky = split_df.copy()
    img = leaky.loc[leaky.split == "train", "filename"].iloc[0]
    leaky.loc[leaky.index[(leaky.filename != img) & (leaky.split == "test")][0], "filename"] = img
    with pytest.raises(AssertionError, match="LEAKAGE"):
        D.assert_no_leakage(leaky)


# --------------------------------------------------------------------------------------------- T4
@pytest.mark.parametrize("w,h", [(200, 50), (50, 200), (123, 123)])
def test_T4_crop_geometry_letterbox_and_padding(w, h):
    """T4. Letterboxing returns an IMG_SIZE square without stretching the aircraft (aspect ratio
    kept, grey padding added), and padded boxes contain the original box and stay inside the image."""
    size = 64
    img = Image.new("RGB", (w, h), (255, 0, 0))
    out = np.asarray(D.letterbox(img, size, (124, 116, 104)))
    assert out.shape == (size, size, 3)
    red = (out[..., 0] > 200) & (out[..., 1] < 60)
    ys, xs = np.where(red)
    content_ratio = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    assert content_ratio == pytest.approx(w / h, rel=0.1)
    if w != h:
        assert tuple(out[0, 0]) == (124, 116, 104) or tuple(out[-1, -1]) == (124, 116, 104)

    box = (10, 20, 60, 50)
    x0, y0, x1, y1 = D.padded_box(box, 100, 80, 0.05)
    assert x0 <= box[0] and y0 <= box[1] and x1 >= box[2] and y1 >= box[3]
    assert D.padded_box((0, 0, 100, 80), 100, 80, 0.2) == (0, 0, 100, 80)   # clipped to image


# --------------------------------------------------------------------------------------------- T5
def test_T5_crop_cache_matches_labels_and_is_reused(split_df, tmp_path):
    """T5. The crop cache writes one crop per box, each crop actually shows that box's aircraft
    (label and image stay aligned), and a second run reuses the cache instead of rebuilding it."""
    df = D.build_crop_cache(split_df, tmp_path, img_size=64, padding=0.05, progress=False)
    assert len(df) == len(split_df) and df.crop_path.is_unique
    for _, r in df.sample(30, random_state=0).iterrows():
        centre = np.asarray(Image.open(r.crop_path).convert("RGB"))[32, 32].astype(int)
        assert np.abs(centre - np.array(CLASS_COLORS[r["class"]])).max() < 40, r.crop_path
    mtimes = {p: (tmp_path / p).stat().st_mtime for p in df.crop_path}
    df2 = D.build_crop_cache(split_df, tmp_path, img_size=64, padding=0.05, progress=False)
    assert list(df2.crop_path) == list(df.crop_path)
    assert all((tmp_path / p).stat().st_mtime == m for p, m in mtimes.items())


# --------------------------------------------------------------------------------------------- T6
@pytest.mark.parametrize("arch", ["scratch_cnn", "resnet18"])
def test_T6_models_output_one_score_per_class_and_checkpoint_roundtrip(arch, tmp_path):
    """T6. Both CNNs output a (batch, num_classes) score matrix, and a saved checkpoint reloads into a
    model that gives the same predictions with the same class list and preprocessing settings."""
    torch.manual_seed(0)
    k = 5
    model = build_model(arch, k, pretrained=False).eval()
    x = torch.randn(4, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, k)
    classes = [f"c{i}" for i in range(k)]
    path = save_checkpoint(tmp_path / "m.pt", model, arch, classes, 64, (0.5,) * 3, (0.25,) * 3, (1, 2, 3), 0.05)
    model2, meta = load_checkpoint(path)
    with torch.no_grad():
        out2 = model2(x)
    assert meta["classes"] == classes and meta["img_size"] == 64 and meta["box_padding"] == 0.05
    assert torch.equal(out.argmax(1), out2.argmax(1))
    assert torch.allclose(torch.softmax(out, 1), torch.softmax(out2, 1), atol=2e-2)   # float16 storage


# --------------------------------------------------------------------------------------------- T7
def test_T7_training_loop_learns_and_keeps_best_validation_weights():
    """T7. The training loop actually learns: on an easy, separable 3-class problem the loss falls,
    validation accuracy ends far above chance, and the returned weights are the best-validation ones."""
    g = torch.Generator().manual_seed(0)

    def make(n):
        y = torch.randint(0, 3, (n,), generator=g)
        x = torch.randn(n, 3, 32, 32, generator=g) * 0.3
        x[torch.arange(n), y] += 2.0            # class = which colour channel is bright
        return TensorDataset(x, y)

    train_loader = DataLoader(make(192), batch_size=32, shuffle=True)
    val_loader = DataLoader(make(96), batch_size=32)
    model, hist = train_model(build_model("scratch_cnn", 3), train_loader, val_loader, epochs=4, lr=3e-3,
                              device=torch.device("cpu"), name="T7", log=lambda *a: None)
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    y, p, prob = predict(model, val_loader, torch.device("cpu"))
    assert metrics(y, p)["accuracy"] >= 0.9                       # chance is 0.33
    assert metrics(y, p)["macro_F1"] == pytest.approx(max(hist["val_f1"]), abs=1e-9)
    assert np.allclose(prob.sum(1), 1, atol=1e-5)


# --------------------------------------------------------------------------------------------- T8
def test_T8_baselines_use_training_data_only_and_inference_returns_ranked_probabilities(tmp_path):
    """T8. (a) The majority / random-by-frequency baselines are computed from TRAINING labels only and
    the random baseline never predicts a class absent from training. (b) predict_aircraft accepts a
    full image + box, returns the top-k classes sorted by probability, with valid probabilities and
    names taken from the checkpoint's class list."""
    train_labels = [2, 2, 2, 0, 0, 1]
    preds, majority = D.baseline_predictions(train_labels, n=500, num_classes=4, seed=0)
    assert majority == 2 and (preds["majority"] == 2).all()
    assert set(preds["random_by_frequency"]) <= {0, 1, 2}           # class 3 never seen in training
    assert np.mean(preds["random_by_frequency"] == 2) == pytest.approx(0.5, abs=0.08)

    classes = ["C130", "F16", "MQ9"]
    model = build_model("scratch_cnn", len(classes))
    path = save_checkpoint(tmp_path / "m.pt", model, "scratch_cnn", classes, 64,
                           (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), (124, 116, 104), 0.05)
    model, meta = load_checkpoint(path)
    img = Image.new("RGB", (300, 200), (128, 128, 128))
    img.paste((220, 30, 30), (50, 40, 150, 120))
    img_path = tmp_path / "scene.jpg"
    img.save(img_path)
    top = predict_aircraft(model, meta, img_path, box=(50, 40, 150, 120), top_k=3)
    names, probs = [c for c, _ in top], [p for _, p in top]
    assert sorted(names) == sorted(classes)
    assert probs == sorted(probs, reverse=True)
    assert all(0 <= p <= 1 for p in probs) and sum(probs) == pytest.approx(1, abs=1e-4)
    assert len(predict_aircraft(model, meta, img_path, top_k=2)) == 2
