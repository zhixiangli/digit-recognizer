# digit-recognizer

[![CI](https://github.com/zhixiangli/digit-recognizer/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/zhixiangli/digit-recognizer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)

`digit-recognizer` is an Apache-2.0 Python and PyTorch educational convolutional neural network (CNN) for MNIST digit recognition that trains on either public MNIST IDX files or Kaggle Digit Recognizer CSVs, with CPU-only `uv` installs on Linux and Windows and no `torchvision` dependency.

## Quick Start

### Prerequisites and Install

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)**

```bash
git clone https://github.com/zhixiangli/digit-recognizer.git && cd digit-recognizer
uv sync --locked
```

On Linux and Windows, `uv.lock` resolves `torch==2.16.0+cpu` from the explicit PyTorch CPU index (`https://download.pytorch.org/whl/cpu`) with zero `nvidia`, `cuda`, or `triton` packages. On macOS and other platforms, it resolves `torch==2.16.0` from PyPI (Apple Silicon `macosx_14_0_arm64` wheels only; see the [FAQ](#faq) for platform wheel details).

### Option A: Public MNIST IDX (No Kaggle Account)

```bash
uv run digit-recognizer --dataset mnist
```

This downloads the four public gzipped MNIST IDX archives into `./data` (verified by SHA-256 on download, falling back from `https://storage.googleapis.com/cvdf-datasets/mnist/` to `https://ossci-datasets.s3.amazonaws.com/mnist/`), trains for 20 epochs, evaluates on the MNIST test split, and writes `training_curve.png` using matplotlib's non-interactive `Agg` backend. Subsequent runs reuse and validate the cached archives offline.

In `--dataset mnist` mode, `predict_data` writes a CSV **only** when explicitly supplied as the third positional argument. Because `train_data` and `test_data` occupy the first two positional slots (ignored in `mnist` mode), pass empty-string placeholders before the output path:

```bash
uv run digit-recognizer --dataset mnist "" "" ./preds.csv
```

### Option B: Kaggle Digit Recognizer CSV

Download `train.csv` and `test.csv` from [Kaggle Digit Recognizer](https://www.kaggle.com/c/digit-recognizer/data), then run:

```bash
uv run digit-recognizer ./train.csv ./test.csv ./res.csv
```

Omitting positional arguments uses `./train.csv`, `./test.csv`, and `./result.csv` by default. `train.csv` must have 785 columns (integer label in `0..9` followed by 784 pixel values in `0..255`); `test.csv` must have 784 pixel columns.

Predictions are written before saving `training_curve.png`, so plotting never blocks CSV output.

### Expected Output

```text
Epoch 01/20 - loss: <float> - acc: <float> - val_loss: <float> - val_acc: <float>
...
Epoch 20/20 - loss: <float> - acc: <float> - val_loss: <float> - val_acc: <float>
Test loss: <float> - test_acc: <float>
```

- `val_loss` and `val_acc` are omitted when `--val-split 0` (or when only one training sample is provided).
- `Test loss: ... - test_acc: ...` is printed only in `--dataset mnist` mode (Kaggle `test.csv` is unlabeled).
- Prediction CSVs use a 1-indexed `ImageId,Label` header (`ImageId` from `1` to `N`, `Label` in `0..9`).
- When `--save-model PATH` is set, the model's `state_dict` is moved to CPU and written with `torch.save`.

### Using `DigitCNN` from Python

```python
import torch
from cnn import DigitCNN

model = DigitCNN()
model.eval()
logits = model(torch.zeros(2, 1, 28, 28))
print(logits.shape)  # torch.Size([2, 10])
```

## CLI Flags

The table below matches `uv run digit-recognizer --help` (defined in [cnn.py](cnn.py)).

| Argument / Flag | Kind | Default | Description |
| --- | --- | --- | --- |
| `train_data` | Positional (optional) | `./train.csv` | Path to Kaggle `train.csv` (ignored when `--dataset mnist`). |
| `test_data` | Positional (optional) | `./test.csv` | Path to Kaggle `test.csv` (ignored when `--dataset mnist`). |
| `predict_data` | Positional (optional) | `./result.csv` | Path to output `ImageId,Label` CSV (in `mnist` mode, written only when explicitly provided). |
| `-h`, `--help` | Option | — | Show help message and exit. |
| `--dataset {kaggle,mnist}` | Option | `kaggle` | Dataset format to load. |
| `--data-dir DATA_DIR` | Option | `./data` | Directory for caching downloaded MNIST IDX archives. |
| `--epochs EPOCHS` | Option | `20` | Number of training epochs (must be `>= 1`). |
| `--batch-size BATCH_SIZE` | Option | `64` | Mini-batch size (must be `>= 1`). |
| `--lr LR` | Option | `0.001` | Adam learning rate (must be finite and `> 0`). |
| `--val-split VAL_SPLIT` | Option | `0.1` | Fraction of training data held out for validation in `[0, 1)`. |
| `--seed SEED` | Option | `1337` | Random seed. |
| `--save-model SAVE_MODEL` | Option | `None` | Optional output path to save model `state_dict` (`.pt`). |
| `--plot-path PLOT_PATH` | Option | `training_curve.png` | Output path for the training curve PNG (empty string disables plotting). |
| `--no-plot` | Flag | `False` | Skip saving the training curve plot. |
| `--no-augment` | Flag | `False` | Disable random affine data augmentation during training. |

## Architecture

`DigitCNN` ([cnn.py](cnn.py)) maps `28×28×1` grayscale inputs (`(N, 1, 28, 28)` in PyTorch NCHW layout, `float32` scaled to `[0, 1]`) to `10` raw class logits across two convolutional blocks and an MLP head with two 256-unit hidden fully connected layers plus a 10-class linear output layer (**216,250** trainable parameters).

| Stage | Layers | Output Shape |
| --- | --- | --- |
| Input | Grayscale `[0, 1]` (+ optional `augment_batch` in training mode) | `(N, 1, 28, 28)` |
| Conv Block 1 | `Conv2d(1, 16, 3)` → `ReLU` → `BatchNorm2d(16)` → `Conv2d(16, 16, 3)` → `ReLU` → `BatchNorm2d(16)` → `MaxPool2d(2)` → `Dropout(0.25)` | `(N, 16, 12, 12)` |
| Conv Block 2 | `Conv2d(16, 32, 3)` → `ReLU` → `BatchNorm2d(32)` → `Conv2d(32, 32, 3)` → `ReLU` → `BatchNorm2d(32)` → `MaxPool2d(2)` → `Dropout(0.25)` | `(N, 32, 4, 4)` |
| Classifier | `Flatten()` → `Linear(512, 256)` → `ReLU` → `Dropout(0.25)` → `Linear(256, 256)` → `ReLU` → `Dropout(0.25)` → `Linear(256, 10)` | `(N, 10)` |

- **Augmentation:** `augment_batch` runs only when `model.training and model.augment` is true. It uses `torch.nn.functional.affine_grid` and `grid_sample` (`mode="bilinear"`, `padding_mode="zeros"`, `align_corners=False`) for random rotation (`±20°`), zoom (`0.8×` to `1.2×`), and translation (`±20%` of image extent).
- **Training and seeding:** Trains with `CrossEntropyLoss` and `Adam`. `set_seed` seeds `random`, `numpy`, `torch.manual_seed`, and `torch.cuda.manual_seed_all`; the train/validation split uses `np.random.default_rng(seed)` and `DataLoader` shuffling uses `torch.Generator().manual_seed(seed)`.

## Comparison

| Project | License | Runtime / Packaging | Core Dependencies | Key Capabilities | Maintenance / Releases |
| --- | --- | --- | --- | --- | --- |
| `digit-recognizer` (this repo) | `Apache-2.0` (code; MNIST `CC BY-SA 3.0`) | Python 3.12+, `uv` lockfile (CPU-only PyTorch index on Linux/Windows) | `torch`, `numpy`, `pandas`, `matplotlib` (no `torchvision`) | Dual-mode CLI (`--dataset mnist` SHA-256 IDX loader or Kaggle CSV), pure-PyTorch affine augmentation, validation split, headless PNG plot, `state_dict` save, Kaggle submission CSV | Active (`1.0.0` in `pyproject.toml`; no tagged GitHub release yet) |
| [`pytorch/examples`](https://github.com/pytorch/examples/tree/main/mnist) (`mnist`) | `BSD-3-Clause` | Python / PyTorch script (`pip`, no lockfile) | `torch`, `torchvision` | Official PyTorch reference using `torchvision.datasets.MNIST`, `Adadelta`, and `StepLR`; no Kaggle CSV loader or submission export | Maintained upstream (rolling `main`; no standalone per-example release) |
| [`keras-io` Simple MNIST convnet](https://github.com/keras-team/keras-io/blob/master/examples/vision/mnist_convnet.py) | `Apache-2.0` | Python / Keras 3 script and notebook (TensorFlow, JAX, or PyTorch backend) | `keras`, `numpy`, plus chosen backend | Compact two-convolution tutorial using `keras.datasets.mnist` and `model.fit`; includes interactive `keras.io` walkthrough; no CLI or Kaggle CSV export | Maintained upstream (rolling `master`; no standalone per-example release) |
| [Kaggle Digit Recognizer notebooks](https://www.kaggle.com/c/digit-recognizer/code) | `Apache-2.0` (Kaggle default for public notebooks) | Hosted Jupyter (Kaggle account required) | Varies (preinstalled Kaggle image) | Hosted datasets, optional accelerators, and direct competition submission; reproducibility outside Kaggle varies by notebook | Per-notebook (community-authored; no shared release) |

## Metrics

Wave 1 ships the CPU PyTorch migration, CLI, and offline synthetic smoke tests (`tests/test_cnn.py`). No full-MNIST training benchmark has been run yet, and no accuracy figure is claimed here.

Once a full training run completes, this section will be updated with a plain-Markdown metrics table (measured MNIST validation and test accuracy, runtime, hardware details, and exact command) alongside the saved loss/accuracy curve (`training_curve.png`).

### Planned (Not Yet Shipped)

- Trained MNIST baseline metrics and saved loss/accuracy curve.
- Google Colab quick-start notebook.
- Multi-output ONNX export and static browser-based CNN feature-map visualizer via ONNX Runtime Web.

## When NOT to Use

- **Production OCR or multi-digit, real-world photos:** `DigitCNN` accepts only single, centered `28×28` grayscale digits (`0–9`). It does not handle segmentation, deskewing, color channels, or variable image sizes.
- **Competition leaderboard optimization:** This is a single 216,250-parameter educational baseline without ensembling, test-time augmentation, hyperparameter search, or learning-rate scheduling.
- **Out-of-the-box GPU or Apple Silicon MPS training:** `uv.lock` installs CPU-only PyTorch on Linux and Windows, and `cnn.py` only checks `torch.cuda.is_available()` before falling back to `cpu` (no automatic `mps` selection or `--device` flag).
- **Pretrained weights or interactive browser use today:** Pretrained checkpoints, the Colab notebook, and the ONNX browser demo are planned and not included yet.

## FAQ

### Do I need a Kaggle account to run `digit-recognizer`?

No. Pass `--dataset mnist` to download the four public gzipped MNIST IDX archives into `./data` (or `--data-dir`) using Python's standard library (`urllib.request`, `gzip`, `struct`), with SHA-256 verification and automatic mirror fallback. Cached archives are reused offline on later runs. Use the default `--dataset kaggle` only when training on Kaggle's `train.csv` and scoring Kaggle's unlabeled `test.csv`.

### Why didn't `--dataset mnist` write `result.csv`?

In `--dataset mnist` mode, `digit-recognizer` evaluates against the labeled MNIST test split and prints `Test loss: ... - test_acc: ...` without writing a CSV by default. It writes `predict_data` only when explicitly passed as the third positional argument, for example `uv run digit-recognizer --dataset mnist "" "" ./preds.csv`. In `--dataset kaggle` mode, `./result.csv` is written by default.

### Does it run on CPU or GPU (CUDA / Apple Silicon MPS)?

On Linux and Windows, `uv sync --locked` installs CPU-only `torch==2.16.0+cpu` from `https://download.pytorch.org/whl/cpu` (zero `nvidia`, `cuda`, or `triton` packages). On macOS, it resolves `torch==2.16.0` from PyPI; note that `uv.lock` contains Apple Silicon (`macosx_14_0_arm64`) wheels only (no Intel macOS wheels), and Windows ARM64 CPU wheels cover Python 3.12–3.13 only. At runtime, `cnn.py` uses `cuda` when `torch.cuda.is_available()` is true and otherwise falls back to `cpu` (no automatic Apple `mps` selection or `--device` flag). To train on an NVIDIA GPU, point the `torch` source in [pyproject.toml](pyproject.toml) at the matching PyTorch CUDA wheel index and re-lock.

### Why PyTorch without `torchvision` instead of Keras/TensorFlow?

Migrating from Keras/TensorFlow to plain PyTorch with `uv`'s explicit `pytorch-cpu` index avoids TensorFlow Python-version wheel caps on newer Python releases (such as Python 3.14) while keeping Linux and Windows installs CPU-only. Because `cnn.py` parses IDX files with the Python standard library and implements affine augmentation with `torch.nn.functional.affine_grid` and `grid_sample`, `torchvision` is not required.

### How are the code and datasets licensed?

All source code in this repository is licensed under `Apache-2.0` ([LICENSE](LICENSE)). No dataset files are stored in or redistributed by this repository. The MNIST dataset is attributed to Yann LeCun and Corinna Cortes (with Christopher J.C. Burges) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). If you download `train.csv` and `test.csv` from Kaggle, Kaggle's competition rules apply to those files as well.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, offline test checks, and commit conventions.

## Data Attribution and License

- **Code:** Licensed under the Apache License 2.0 (`Apache-2.0`). See [LICENSE](LICENSE).
- **MNIST Dataset:** The MNIST database of handwritten digits by Yann LeCun & Corinna Cortes (with Christopher J.C. Burges), derived from NIST handwriting samples, is used under **CC BY-SA 3.0** ([https://creativecommons.org/licenses/by-sa/3.0/](https://creativecommons.org/licenses/by-sa/3.0/)). Dataset files are not committed to this repository; `--dataset mnist` fetches them at runtime from public mirrors.
- **Kaggle Data:** `train.csv` and `test.csv` are hosted separately on [Kaggle Digit Recognizer](https://www.kaggle.com/c/digit-recognizer/data).

More projects by [@zhixiangli](https://github.com/zhixiangli).
