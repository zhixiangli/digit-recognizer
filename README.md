# digit-recognizer

[![CI](https://github.com/zhixiangli/digit-recognizer/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/zhixiangli/digit-recognizer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zhixiangli/digit-recognizer/blob/master/notebooks/quickstart.ipynb)

`digit-recognizer` is an Apache-2.0 PyTorch CNN for MNIST handwritten digit recognition in a single readable file ([`cnn.py`](cnn.py), 586 SLOC / 672 lines, **216,250** parameters). It reaches **99.08%** MNIST test accuracy (`99.27%` best validation) with zero `torchvision` dependency, CPU-only `uv.lock` installs on Linux and Windows (zero CUDA/NVIDIA/Triton wheels), built-in public MNIST IDX and Kaggle CSV loaders, a Colab walkthrough, multi-output ONNX export, and a browser Conv1-Conv4 feature-map visualizer.

## Measured Baseline

Single-run default 20-epoch MNIST run (`2026-12-25`, `--dataset mnist --validation-split 0.1 --epochs 20 --batch-size 64 --lr 0.001 --seed 1337`, random affine augmentation enabled, `OMP_NUM_THREADS=3` on AMD EPYC 7B13 Linux `x86_64`, Python `3.14.10`, `torch 2.16.0+cpu`):

| Metric | Value |
| --- | --- |
| Split | 54,000 train / 6,000 validation / 10,000 test |
| Final epoch 20/20 (train / val) | `97.31%` (loss `0.0917`, augmented + dropout `0.25`) / `99.02%` (loss `0.0338`) |
| Best validation accuracy (epoch 11/20) | **`99.27%`** (loss `0.0340`) |
| Lowest validation loss (epoch 17/20) | `99.13%` (loss `0.0279`) |
| MNIST test (epoch 20/20 checkpoint) | **`99.08%`** (loss `0.0268`) |
| Wall-clock runtime / checkpoint size | `7m 16s` (`436s`, incl. download) / `856 KiB` (`876,541` bytes CPU `state_dict`) |

`cnn.py` evaluates and saves epoch 20/20 weights rather than the best-validation epoch. Datasets, `.pt`/`.onnx` weights, and `training_curve.png` are generated locally and are not committed to git.

## Quick Start

Requires Python `3.12+` and [uv](https://docs.astral.sh/uv/). On Linux and Windows, `uv sync --locked` resolves `torch==2.16.0+cpu` from the explicit PyTorch CPU index (on macOS, Apple Silicon `macosx_14_0_arm64` wheels from PyPI; Windows ARM64 CPU wheels cover Python 3.12-3.13 only).

```bash
git clone https://github.com/zhixiangli/digit-recognizer.git && cd digit-recognizer
uv sync --locked
```

**Public MNIST IDX (no Kaggle account):** downloads and SHA-256-verifies the four public gzipped IDX archives into `./data` (with automatic mirror fallback, reused offline afterward), trains 20 epochs, evaluates test accuracy, and writes `training_curve.png`:

```bash
uv run digit-recognizer --dataset mnist
# Optional: also export predictions CSV (empty placeholders skip Kaggle train/test slots)
uv run digit-recognizer --dataset mnist "" "" ./preds.csv
```

**Kaggle Digit Recognizer CSV:** download `train.csv` (785 columns: label + 784 pixels) and `test.csv` (784 pixels) from [Kaggle](https://www.kaggle.com/c/digit-recognizer/data), then run:

```bash
uv run digit-recognizer ./train.csv ./test.csv ./res.csv
```

Defaults when positional arguments are omitted: `./train.csv`, `./test.csv`, `./result.csv` (1-indexed `ImageId,Label` header, written before plotting).

**Google Colab:** open [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) to train, evaluate, save/reload checkpoints, and inspect predictions (defaults to 20 epochs on CUDA, 5 on CPU).

**Python import:**

```python
import torch
from cnn import DigitCNN

model = DigitCNN().eval()
logits = model(torch.zeros(2, 1, 28, 28))  # torch.Size([2, 10])
```

## Browser Feature-Map Visualizer (`web/`)

[`scripts/export_onnx.py`](scripts/export_onnx.py) exports a trained `DigitCNN` `.pt` checkpoint into a single-file multi-output ONNX model (`logits`, `conv1`, `conv2`, `conv3`, `conv4`) with numerical parity verification, powering the static ONNX Runtime Web visualizer in [`web/`](web/) (draw a digit and inspect softmax probabilities plus live Conv1-Conv4 activation maps):

```bash
uv run digit-recognizer --dataset mnist --save-model ./digit_cnn.pt --no-plot
uv run --no-sync --with onnx --with onnxscript --with onnxruntime \
  python scripts/export_onnx.py --checkpoint ./digit_cnn.pt --output ./web/model.onnx --verify
python3 -m http.server -d web 8000
```

[`.github/workflows/pages.yml`](.github/workflows/pages.yml) provides a manual workflow to train/export and deploy `web/` to GitHub Pages (not currently hosted).

## Architecture and CLI Flags

`DigitCNN` (`216,250` trainable parameters) maps `(N, 1, 28, 28)` `[0, 1]` grayscale inputs to 10 logits using `CrossEntropyLoss`, `Adam`, and in-model `affine_grid`/`grid_sample` augmentation (`±20°` rotation, `0.8×`-`1.2×` zoom, `±20%` translation; active only during training unless `--no-augment` is set):

| Stage | Layers | Output Shape |
| --- | --- | --- |
| Conv Block 1 | `Conv2d(1,16,3) -> ReLU -> BN -> Conv2d(16,16,3) -> ReLU -> BN -> MaxPool2d(2) -> Dropout(0.25)` | `(N, 16, 12, 12)` |
| Conv Block 2 | `Conv2d(16,32,3) -> ReLU -> BN -> Conv2d(32,32,3) -> ReLU -> BN -> MaxPool2d(2) -> Dropout(0.25)` | `(N, 32, 4, 4)` |
| Classifier | `Flatten -> Linear(512,256) -> ReLU -> Dropout(0.25) -> Linear(256,256) -> ReLU -> Dropout(0.25) -> Linear(256,10)` | `(N, 10)` |

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `train_data` `test_data` `predict_data` | `./train.csv` `./test.csv` `./result.csv` | Kaggle CSV paths (`predict_data` in `mnist` mode writes only when explicitly supplied) |
| `--dataset {kaggle,mnist}` / `--data-dir` | `kaggle` / `./data` | Dataset loader and MNIST IDX cache directory |
| `--epochs` / `--batch-size` / `--lr` | `20` / `64` / `0.001` | Training schedule (`epochs >= 1`, `batch-size >= 1`, finite `lr > 0`) |
| `--val-split` (`--validation-split`) / `--seed` | `0.1` / `1337` | Validation fraction in `[0, 1)` and RNG seed |
| `--save-model` / `--plot-path` / `--no-plot` / `--no-augment` | `None` / `training_curve.png` / `False` / `False` | Optional `.pt` CPU `state_dict` export, curve PNG path, or disable plot/augmentation |

## Limitations

- **Single centered `28×28` grayscale digits only:** not suited for multi-digit OCR, segmentation, deskewing, or real-world color photos.
- **Educational single-model baseline:** no ensembling, test-time augmentation, or learning-rate scheduling.
- **CPU-only `uv.lock` on Linux/Windows and no MPS auto-select:** `cnn.py` checks `torch.cuda.is_available()` and otherwise uses `cpu` (point `torch` in [pyproject.toml](pyproject.toml) to a CUDA wheel index to train on NVIDIA GPUs).
- **No committed pretrained weights:** run `digit-recognizer --dataset mnist --save-model ...` locally to produce `.pt` and `.onnx` files.

## Attribution and License

- **Code:** [Apache-2.0](LICENSE) ([Contributing](CONTRIBUTING.md))
- **MNIST dataset:** Yann LeCun, Corinna Cortes, and Christopher J.C. Burges under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) (fetched at runtime; not redistributed in this repo)
- **Kaggle data:** hosted separately on [Kaggle Digit Recognizer](https://www.kaggle.com/c/digit-recognizer/data)
- [More projects by @zhixiangli](https://github.com/zhixiangli)
