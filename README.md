# Aircraft Type Classification from ISR Imagery (CNN)

[![correctness-tests](https://github.com/Tusharwho/C1C-Bhatia-C1C-Peterson-CS471-Final-Project/actions/workflows/tests.yml/badge.svg)](https://github.com/Tusharwho/C1C-Bhatia-C1C-Peterson-CS471-Final-Project/actions/workflows/tests.yml)

**CS471 Artificial Intelligence, Final Project | C1C Tushar Bhatia & C1C Isabella Peterson**

Given an image of an aircraft (ground, air or overhead view) and its bounding box, the model predicts the
**aircraft type** (e.g. `F16`, `Ka52`, `Boeing737`) out of 114 classes. It predicts type only, never
friend or foe. We compare a CNN trained from scratch with a pretrained ResNet-18 (transfer learning) against two
simple baselines, using a leak-free train/validation/test split by source image.

**Results:** [`outputs/RESULTS.md`](outputs/RESULTS.md) (test-set table, per-class metrics, accuracy by aircraft size),
[`outputs/demo_test_predictions.png`](outputs/demo_test_predictions.png) (model predictions on held-out images) and
[`outputs/confusion_matrix_top25.png`](outputs/confusion_matrix_top25.png). The trained model is
[`outputs/best_aircraft_classifier.pt`](outputs/best_aircraft_classifier.pt).

---

## Quick start

You need Python 3.10 to 3.13 and several GB of free disk space for the dataset and cached crops.
All commands run from the repository folder.

### 1. Get the code
```bash
git clone https://github.com/Tusharwho/C1C-Bhatia-C1C-Peterson-CS471-Final-Project.git
cd C1C-Bhatia-C1C-Peterson-CS471-Final-Project
```

### 2. Install dependencies
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```
For an NVIDIA GPU, first install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/>, then run
the line above.

### 3. Get the dataset ([Military Aircraft Detection Dataset, Kaggle](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset))
Pick **one** option:

* **Automatic:** create a Kaggle API token (kaggle.com, *Settings*, *API*, *Create New Token*), save `kaggle.json` to
  `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`), then add `--download` the first time you run `train.py` (step 5).
* **Manual:** download the zip from the Kaggle page and unzip it into a folder named `data` inside this repository.

You do **not** need to edit any path in the code. The scripts search `./data` (any sub-folder is fine) for the paired
`<id>.jpg` / `<id>.csv` files. If the data lives somewhere else, pass `--data-dir PATH` or set the environment
variable `AIRCRAFT_DATA_DIR`.

### 4. Check that the code works (under a minute, no dataset needed)
```bash
python -m pytest -v
```
You should see `11 passed` (tests T1 to T8, a few of which run on more than one case). See
[Correctness tests](#correctness-tests-t1t8).

### 5. Train and evaluate
```bash
python train.py            # picks a sensible setup for your hardware
```

| Your hardware | What `python train.py` does | Approx. time |
|---|---|---|
| NVIDIA GPU (or Google Colab GPU) | Trains the **scratch CNN** and **fine-tunes ResNet-18**, compares them, keeps the better one | roughly 1 hour |
| CPU only (laptop) | Trains a **ResNet-18 linear probe**: pretrained backbone frozen, last layer trained | roughly 30 to 60 min |

The first run also crops every aircraft once and caches the crops in `crop_cache/`, which takes extra time.
Training saves progress after every epoch: if it stops, run the same command again and it resumes.
Other options: `python train.py --quick` (2-minute smoke test on a small subset),
`--models scratch_cnn resnet18_finetune resnet18_probe` (choose models), `--batch-size 32` (if you run out of memory),
`--num-workers 4` (faster loading on Linux/Colab). Run `python train.py --help` for the full list.

**Google Colab (free GPU):** *Runtime, Change runtime type, T4 GPU*, then run:
```python
!git clone https://github.com/Tusharwho/C1C-Bhatia-C1C-Peterson-CS471-Final-Project.git
%cd C1C-Bhatia-C1C-Peterson-CS471-Final-Project
!pip install -q -r requirements.txt
import os; os.environ["KAGGLE_USERNAME"] = "your_username"; os.environ["KAGGLE_KEY"] = "your_key"  # from kaggle.json
!python train.py --download --num-workers 2
```
Then download the `outputs/` folder and commit it (step 7).

### 6. Use the trained model
```bash
python predict.py --examples                          # held-out test crops bundled in ./examples, scored
python predict.py path/to/aircraft_crop.jpg           # image already cropped to one aircraft
python predict.py path/to/scene.jpg --box 835 526 1233 741   # full image + box (xmin ymin xmax ymax)
```
Output format (numbers illustrative):
```
path/to/scene.jpg
  1. UH60          91.2%
  2. NH90           3.1%
  ...
```
Probabilities express the model's confidence, not a guarantee. For a low-confidence top-1, look at the top-3.

### 7. Notebook walkthrough
Open `aircraft_cnn_classifier.ipynb` (VS Code or Jupyter) and *Run All*. It walks through every step (EDA,
filtering, split, baselines, models, test evaluation, confusion matrix, size analysis, demo predictions, tests) and
loads the trained model from `outputs/` rather than retraining. It calls the same `aircraft/` code as the scripts.

`aircraft_cnn_classifier_results.ipynb` is the standalone version with all cell outputs saved, so the results can be
read on GitHub without running anything. `aircraft_demo.ipynb` loads the saved weights for a quick live demo; set
`DATA_DIR` in its first code cell to your local copy of the dataset.

After training, commit the results so they're visible on GitHub:
```bash
git add outputs/ examples/ && git commit -m "Add trained model and results" && git push
```

---

## What `train.py` produces (`outputs/`)

| File | Contents |
|---|---|
| `RESULTS.md` | Summary: dataset after filtering, validation and **test** tables vs. baselines, accuracy by size, weakest classes, most-confused pairs |
| `best_aircraft_classifier.pt` | Trained model selected by validation macro-F1 (float16, about 22 MB) with its class list and preprocessing settings |
| `test_results.csv`, `validation_results.csv` | Accuracy, top-5 accuracy and macro-F1 for every model and both baselines |
| `per_class_metrics.csv`, `most_confused_pairs.csv`, `accuracy_by_size.csv` | Per-class precision/recall/F1, top confusions, size analysis |
| `confusion_matrix_full.png`, `confusion_matrix_top25.png` | Row-normalised 114x114 matrix and a readable top-25 count matrix |
| `learning_curves.png` | Loss, train/val accuracy and val macro-F1 per epoch |
| `demo_test_predictions.png`, `misclassified_examples.png` | Predictions on held-out test crops (green = right, red = wrong) |
| `metrics.json`, `train_log.txt`, `classes.json` | Machine-readable metrics, full training log, class list |

`train.py` also copies 12 held-out test crops into `examples/` for the `predict.py --examples` demo.

## Method (summary)

1. **Annotations:** one CSV per image is stacked into one table, one row per aircraft box (45,435 boxes, 25,386 images).
2. **Filtering:** drop invalid boxes and boxes whose shorter side is under 32 px; drop classes with under 20 examples
   (none in the current data). All removals are reported.
3. **Split by image** (`StratifiedGroupKFold`, about 72/14/14): all boxes from one photo stay in one split, so no
   background leaks between train and test. Checked by an assertion and by test T3.
4. **Crops:** each box is padded 5%, letterboxed to 160x160 (no stretching) and cached.
5. **Models:** (A) 4-block CNN from scratch, 1.2M parameters; (B) ImageNet-pretrained ResNet-18, 11.2M parameters,
   fine-tuned (GPU) or as a linear probe (CPU). Class-weighted cross-entropy, AdamW, one-cycle LR, augmentation (flip,
   rotation, colour jitter, random resized crop).
6. **Model selection** by validation macro-F1. The **test set is used once**, at the end.
7. **Evaluation:** accuracy, top-5 accuracy, macro-F1 (classes are imbalanced), per-class metrics, confusion matrix,
   accuracy by aircraft size, against majority-class and random-by-frequency baselines.

## Correctness tests (T1–T8)

`tests/test_correctness.py`, run with `python -m pytest -v`. They run on a small synthetic dataset with the same
file layout as Kaggle (`tests/synthetic.py`), so they need no download or GPU. GitHub Actions runs them, plus a
smoke test of `train.py` and `predict.py`, on every push (see the badge at the top and the *Actions* tab).

| Test | Expected behaviour it checks |
|---|---|
| **T1** | Annotation CSVs load as one row per box, each pointing at its own image; boxes whose image is missing are dropped |
| **T2** | Invalid, tiny (<32 px) and rare-class boxes are removed and reported; labels are contiguous `0..K-1` in sorted class order |
| **T3** | Split is by image: no image in two splits, every box assigned once, every class in every split; the leakage check fails on a deliberately leaky split |
| **T4** | Letterboxing returns a square without stretching (aspect ratio kept); padded boxes contain the box and stay inside the image |
| **T5** | Every cached crop shows its own labelled aircraft (label and image aligned), and a second run reuses the cache |
| **T6** | Both CNNs output a `(batch, num_classes)` score matrix; a saved checkpoint reloads with the same predictions, classes and settings |
| **T7** | The training loop learns: on a separable problem the loss falls, validation accuracy is at least 0.9 (chance 0.33), and best-validation weights are returned |
| **T8** | Baselines use training labels only (never predict an unseen class); `predict_aircraft` returns ranked top-k classes with valid probabilities |

To check that the tests detect bugs, we planted five faults in the pipeline (split by box instead of by image,
stretching instead of letterboxing, keeping tiny boxes, shuffled labels, a uniform "random" baseline). The tests
caught every one.

## Repository layout
```
aircraft/                 the pipeline, shared by the scripts, notebook and tests
  config.py               settings + dataset discovery (no hard-coded paths)
  data.py                 annotations, filtering, split by image, crop cache, loaders, baselines
  models.py               scratch CNN, ResNet-18, checkpoint save/load
  engine.py               training loop, linear probe, prediction, metrics
  inference.py            predict_aircraft() for new images
  report.py               confusion matrices, per-class/size tables, figures
train.py                  train + evaluate + save everything to outputs/
predict.py                run the trained model on images
aircraft_cnn_classifier.ipynb   step-by-step walkthrough
aircraft_cnn_classifier_results.ipynb   standalone notebook, fully run with outputs (full training run)
aircraft_demo.ipynb       live demo: loads saved weights and predicts, no retraining
tests/                    correctness tests T1-T8 + synthetic dataset generator
outputs/                  trained model, metrics and figures (committed after training)
examples/                 held-out test crops for the predict.py demo
.github/workflows/tests.yml     runs the tests on every push
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not find the aircraft dataset` | Unzip the Kaggle archive into `./data`, or use `--data-dir`, `AIRCRAFT_DATA_DIR` or `--download` (step 3) |
| `--download` fails with 401/403 | `kaggle.json` is missing or in the wrong folder; or set `KAGGLE_USERNAME` / `KAGGLE_KEY` |
| Training is very slow | You're on a CPU: use the default (linear probe) or Colab. Don't run `--models scratch_cnn resnet18_finetune` on a CPU |
| CUDA out of memory | `--batch-size 32` |
| Training was interrupted | Run the same command again; it resumes from the last finished epoch |
| `Checkpoint not found` in `predict.py` | Train first (step 5), or pull the committed `outputs/best_aircraft_classifier.pt` |
| You changed `--img-size` | Crops for each size are cached separately; nothing to delete |

## Team roles and responsibilities

| Area | Owner | Status |
|---|---|---|
| Problem scope, dataset selection, project plan | Both | Done |
| Data pipeline, CNN and ResNet-18 models (notebook v1) | Bella | Done |
| GitHub repository, README, file organisation | Tushar | Done |
| Refactor into `aircraft/` package, `train.py` / `predict.py`, tests T1–T8, CI | Tushar | Done |
| **Train the final models on the full dataset; commit `outputs/` + `examples/`** | Bella | Next: before Lesson 41 |
| **Fill in the results in the progress report from `outputs/RESULTS.md`** | Tushar | After training |
| Hyperparameter tuning on the validation set (learning rate, image size, augmentation, backbone) | Bella | Before Lesson 41 |
| Error analysis: weakest classes and look-alike airframes from the confusion matrix | Tushar | Before Lesson 41 |
| Robustness under degraded imagery (blur, haze, low resolution) and overhead views | Bella | Before Lesson 41, time permitting |
| Final presentation slides and rehearsal | Both (Tushar leads slides, Bella leads results/demo) | Lesson 41 |

Generative AI use: Claude (Anthropic) helped write the preliminary model code and the pipeline refactor and tests.
All code was reviewed and run by the team.

## Data and acknowledgements
Dataset: *Military Aircraft Detection Dataset* by a2015003713 on Kaggle. Images remain the property of their owners
and are used for coursework only. ResNet-18 ImageNet weights come from `torchvision`.
