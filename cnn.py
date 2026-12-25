"""Minimal PyTorch CNN for MNIST and Kaggle Digit Recognizer."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import math
import os
import random
import struct
import tempfile
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

IMAGE_SIZE = 28
NUM_CLASSES = 10
IDX_IMAGE_MAGIC = 2051
IDX_LABEL_MAGIC = 2049

MNIST_MIRRORS: tuple[str, ...] = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

MNIST_FILES: dict[str, str] = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

MNIST_SHA256: dict[str, str] = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment_batch(
    x: torch.Tensor,
    max_degrees: float = 20.0,
    max_zoom: float = 0.2,
    max_translate: float = 0.2,
) -> torch.Tensor:
    """Apply random rotation, zoom, and translation to an (N, C, H, W) tensor."""
    batch_size = x.shape[0]
    if batch_size == 0:
        return x

    device = x.device
    dtype = x.dtype

    max_rad = math.radians(max_degrees)
    angles = torch.empty(batch_size, device=device, dtype=dtype).uniform_(
        -max_rad, max_rad
    )
    zoom = torch.empty(batch_size, device=device, dtype=dtype).uniform_(
        1.0 - max_zoom, 1.0 + max_zoom
    )
    inv_scale = 1.0 / zoom
    # affine_grid uses normalized coordinates in [-1, 1] (span 2.0).
    shift = 2.0 * max_translate
    tx = torch.empty(batch_size, device=device, dtype=dtype).uniform_(-shift, shift)
    ty = torch.empty(batch_size, device=device, dtype=dtype).uniform_(-shift, shift)

    cos_a = torch.cos(angles) * inv_scale
    sin_a = torch.sin(angles) * inv_scale

    theta = torch.zeros((batch_size, 2, 3), device=device, dtype=dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, size=list(x.size()), align_corners=False)
    return F.grid_sample(
        x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )


class DigitCNN(nn.Module):
    """Two-block convolutional network for 28x28 grayscale digit classification."""

    def __init__(self, augment: bool = True) -> None:
        super().__init__()
        self.augment = augment
        self.features = nn.Sequential(
            # Block 1: (N, 1, 28, 28) -> (N, 16, 12, 12)
            nn.Conv2d(1, 16, kernel_size=3),
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 16, kernel_size=3),
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(0.25),
            # Block 2: (N, 16, 12, 12) -> (N, 32, 4, 4)
            nn.Conv2d(16, 32, kernel_size=3),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=3),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.augment:
            x = augment_batch(x)
        x = self.features(x)
        return self.classifier(x)


def load_kaggle_train(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load Kaggle Digit Recognizer train.csv into (N, 1, 28, 28) float32 and (N,) int64."""
    expected_cols = 1 + IMAGE_SIZE * IMAGE_SIZE
    df = pd.read_csv(path)
    if df.shape[1] != expected_cols:
        raise ValueError(
            f"Expected {expected_cols} columns in Kaggle train CSV, got {df.shape[1]}."
        )
    pixels = df.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)
    x = pixels.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE) / 255.0
    y = df.iloc[:, 0].to_numpy(dtype=np.int64, copy=True)
    if len(y) > 0 and (y.min() < 0 or y.max() >= NUM_CLASSES):
        raise ValueError(f"Labels must be in [0, {NUM_CLASSES - 1}].")
    return x, y


def load_kaggle_test(path: str | Path) -> np.ndarray:
    """Load Kaggle Digit Recognizer test.csv into (N, 1, 28, 28) float32."""
    expected_cols = IMAGE_SIZE * IMAGE_SIZE
    df = pd.read_csv(path)
    if df.shape[1] != expected_cols:
        raise ValueError(
            f"Expected {expected_cols} columns in Kaggle test CSV, got {df.shape[1]}."
        )
    pixels = df.to_numpy(dtype=np.float32, copy=True)
    return pixels.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE) / 255.0


def _download_mnist_file(
    filename: str,
    dest: Path,
    mirrors: Sequence[str],
    expected_sha256: str | None = None,
    timeout: float = 60.0,
) -> None:
    """Download a single MNIST archive atomically with mirror fallback and SHA-256 verification."""
    errors: list[str] = []
    for mirror in mirrors:
        if not mirror.startswith(("https://", "http://")):
            raise ValueError(f"Unsupported mirror URL scheme: {mirror!r}")
        url = f"{mirror.rstrip('/')}/{filename}"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{filename}.", suffix=".tmp", dir=dest.parent
        )
        tmp_path = Path(tmp_name)
        try:
            digest = hashlib.sha256()
            with (
                os.fdopen(fd, "wb") as out_f,
                urllib.request.urlopen(url, timeout=timeout) as resp,
            ):
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    digest.update(chunk)
                    out_f.write(chunk)
            actual_sha256 = digest.hexdigest()
            if expected_sha256 is not None and actual_sha256 != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {filename}: expected {expected_sha256}, "
                    f"got {actual_sha256}"
                )
            os.replace(tmp_path, dest)
            return
        except (urllib.error.URLError, OSError, ValueError) as exc:
            tmp_path.unlink(missing_ok=True)
            errors.append(f"{url}: {exc}")

    detail = "; ".join(errors) if errors else "no mirrors configured"
    raise RuntimeError(f"Failed to download {filename}: {detail}")


def _read_idx_images(path: Path) -> np.ndarray:
    """Parse a gzipped IDX3 image archive with magic, shape, and byte-length validation."""
    with gzip.open(path, "rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError(f"Truncated IDX image header in {path}.")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != IDX_IMAGE_MAGIC:
            raise ValueError(
                f"Invalid IDX image magic in {path}: expected {IDX_IMAGE_MAGIC}, got {magic}."
            )
        if rows != IMAGE_SIZE or cols != IMAGE_SIZE:
            raise ValueError(
                f"Unexpected image shape in {path}: expected {IMAGE_SIZE}x{IMAGE_SIZE}, "
                f"got {rows}x{cols}."
            )
        payload = f.read()
    expected_bytes = count * rows * cols
    if len(payload) != expected_bytes:
        raise ValueError(
            f"Unexpected IDX image payload size in {path}: expected {expected_bytes}, "
            f"got {len(payload)}."
        )
    return (
        np.frombuffer(payload, dtype=np.uint8)
        .astype(np.float32)
        .reshape(count, 1, rows, cols)
        / 255.0
    )


def _read_idx_labels(path: Path) -> np.ndarray:
    """Parse a gzipped IDX1 label archive with magic, length, and range validation."""
    with gzip.open(path, "rb") as f:
        header = f.read(8)
        if len(header) != 8:
            raise ValueError(f"Truncated IDX label header in {path}.")
        magic, count = struct.unpack(">II", header)
        if magic != IDX_LABEL_MAGIC:
            raise ValueError(
                f"Invalid IDX label magic in {path}: expected {IDX_LABEL_MAGIC}, got {magic}."
            )
        payload = f.read()
    if len(payload) != count:
        raise ValueError(
            f"Unexpected IDX label payload size in {path}: expected {count}, got {len(payload)}."
        )
    labels = np.frombuffer(payload, dtype=np.uint8).astype(np.int64)
    if count > 0 and (labels.min() < 0 or labels.max() >= NUM_CLASSES):
        raise ValueError(f"Labels in {path} must be in [0, {NUM_CLASSES - 1}].")
    return labels


def load_mnist_idx(
    data_dir: str | Path,
    mirrors: Sequence[str] = MNIST_MIRRORS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load cached MNIST IDX files from `data_dir`, downloading missing archives if needed."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    for key, filename in MNIST_FILES.items():
        dest = root / filename
        if not dest.exists():
            _download_mnist_file(
                filename,
                dest,
                mirrors=mirrors,
                expected_sha256=MNIST_SHA256.get(filename),
            )
        paths[key] = dest

    train_x = _read_idx_images(paths["train_images"])
    train_y = _read_idx_labels(paths["train_labels"])
    test_x = _read_idx_images(paths["test_images"])
    test_y = _read_idx_labels(paths["test_labels"])

    if len(train_x) != len(train_y):
        raise ValueError(
            f"MNIST train count mismatch: {len(train_x)} images vs {len(train_y)} labels."
        )
    if len(test_x) != len(test_y):
        raise ValueError(
            f"MNIST test count mismatch: {len(test_x)} images vs {len(test_y)} labels."
        )
    return train_x, train_y, test_x, test_y


def evaluate_model(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[float, float]:
    """Compute average cross-entropy loss and accuracy on (x, y)."""
    if len(x) == 0:
        raise ValueError("Evaluation set is empty.")
    model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            total_loss += float(criterion(logits, batch_y).item())
            correct += int((logits.argmax(dim=1) == batch_y).sum().item())

    return total_loss / len(x), correct / len(x)


def _validate_hyperparameters(
    epochs: int, batch_size: int, lr: float, val_split: float
) -> None:
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"lr must be a finite positive number, got {lr}.")
    if not math.isfinite(val_split) or not (0.0 <= val_split < 1.0):
        raise ValueError(f"val_split must be in [0.0, 1.0), got {val_split}.")


def train_model(
    model: nn.Module,
    train_x: np.ndarray,
    train_y: np.ndarray,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_split: float = 0.1,
    seed: int = 1337,
    device: torch.device | None = None,
) -> dict[str, list[float]]:
    """Train `model` with Adam and CrossEntropyLoss, returning per-epoch metrics."""
    _validate_hyperparameters(
        epochs=epochs, batch_size=batch_size, lr=lr, val_split=val_split
    )
    if len(train_x) != len(train_y):
        raise ValueError(
            f"train_x and train_y length mismatch: {len(train_x)} vs {len(train_y)}."
        )
    n_samples = len(train_x)
    if n_samples == 0:
        raise ValueError("Training set is empty.")

    target_device = device if device is not None else torch.device("cpu")
    n_val = int(n_samples * val_split)
    if val_split > 0.0 and n_val == 0 and n_samples >= 2:
        n_val = 1

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    val_indices = indices[:n_val]
    fit_indices = indices[n_val:]

    fit_x = np.ascontiguousarray(train_x[fit_indices], dtype=np.float32)
    fit_y = np.ascontiguousarray(train_y[fit_indices], dtype=np.int64)
    fit_dataset = TensorDataset(torch.from_numpy(fit_x), torch.from_numpy(fit_y))
    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)
    fit_loader = DataLoader(
        fit_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_gen,
    )

    val_x = train_x[val_indices] if n_val > 0 else None
    val_y = train_y[val_indices] if n_val > 0 else None

    model.to(target_device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    width = len(str(epochs))

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        seen = 0

        for batch_x, batch_y in fit_loader:
            batch_x = batch_x.to(target_device)
            batch_y = batch_y.to(target_device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            count = batch_y.shape[0]
            running_loss += float(loss.item()) * count
            correct += int((logits.argmax(dim=1) == batch_y).sum().item())
            seen += count

        train_loss = running_loss / seen
        train_acc = correct / seen
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        if val_x is not None and val_y is not None:
            val_loss, val_acc = evaluate_model(
                model, val_x, val_y, target_device, batch_size=batch_size
            )
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            print(
                f"Epoch {epoch:0{width}d}/{epochs} - "
                f"loss: {train_loss:.4f} - acc: {train_acc:.4f} - "
                f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"
            )
        else:
            print(
                f"Epoch {epoch:0{width}d}/{epochs} - "
                f"loss: {train_loss:.4f} - acc: {train_acc:.4f}"
            )

    return history


def save_history_plot(history: dict[str, list[float]], plot_path: str | Path) -> None:
    """Save a non-interactive PNG plot of training (and optional validation) curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))

    ax_loss.plot(epochs, history["train_loss"], label="train")
    if history.get("val_loss"):
        ax_loss.plot(epochs, history["val_loss"], label="val")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.legend()

    ax_acc.plot(epochs, history["train_acc"], label="train")
    if history.get("val_acc"):
        ax_acc.plot(epochs, history["val_acc"], label="val")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend()

    fig.tight_layout()
    output = Path(plot_path)
    if str(output.parent) not in ("", "."):
        output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def predict(
    model: nn.Module,
    test_x: np.ndarray,
    result_csv: str | Path,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Run batched inference on `test_x` and write Kaggle-format `ImageId,Label` CSV."""
    model.to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    if len(test_x) > 0:
        dataset = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(test_x, dtype=np.float32))
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            for (batch_x,) in loader:
                logits = model(batch_x.to(device))
                chunks.append(logits.argmax(dim=1).cpu().numpy())

    preds = np.concatenate(chunks, axis=0) if chunks else np.empty((0,), dtype=np.int64)
    output = Path(result_csv)
    if str(output.parent) not in ("", "."):
        output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ImageId": np.arange(1, len(preds) + 1), "Label": preds}).to_csv(
        output, index=False, header=True
    )
    return preds


def _build_parser(
    predict_default: str | None = "./result.csv",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="digit-recognizer",
        description="Train and evaluate a minimal PyTorch CNN on Kaggle Digit Recognizer or MNIST.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "train_data",
        nargs="?",
        default="./train.csv",
        help="Path to Kaggle train.csv (ignored when --dataset mnist).",
    )
    parser.add_argument(
        "test_data",
        nargs="?",
        default="./test.csv",
        help="Path to Kaggle test.csv (ignored when --dataset mnist).",
    )
    parser.add_argument(
        "predict_data",
        nargs="?",
        default=predict_default,
        help=(
            "Path to output ImageId,Label CSV (in mnist mode, written only when "
            "explicitly provided)."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=("kaggle", "mnist"),
        default="kaggle",
        help="Dataset format to load.",
    )
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Directory for caching downloaded MNIST IDX archives.",
    )
    parser.add_argument(
        "--epochs", type=int, default=20, help="Number of training epochs."
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument(
        "--val-split",
        "--validation-split",
        type=float,
        default=0.1,
        help="Fraction of training data held out for validation in [0, 1).",
    )
    parser.add_argument("--seed", type=int, default=1337, help="Random seed.")
    parser.add_argument(
        "--save-model",
        default=None,
        help="Optional output path to save model state_dict (.pt).",
    )
    parser.add_argument(
        "--plot-path",
        default="training_curve.png",
        help="Output path for the training curve PNG (empty string disables plotting).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip saving the training curve plot.",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable random affine data augmentation during training.",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    return _build_parser(predict_default="./result.csv")


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_hyperparameters(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=args.val_split,
    )

    predict_data_given = False
    if args.dataset == "mnist":
        predict_data_given = (
            _build_parser(predict_default=None).parse_args(argv).predict_data
            is not None
        )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_y: np.ndarray | None = None
    if args.dataset == "mnist":
        train_x, train_y, test_x, test_y = load_mnist_idx(args.data_dir)
    else:
        train_x, train_y = load_kaggle_train(args.train_data)
        test_x = load_kaggle_test(args.test_data)

    model = DigitCNN(augment=not args.no_augment)
    history = train_model(
        model,
        train_x,
        train_y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=args.val_split,
        seed=args.seed,
        device=device,
    )

    if args.dataset == "mnist":
        assert test_y is not None
        test_loss, test_acc = evaluate_model(
            model, test_x, test_y, device, batch_size=args.batch_size
        )
        print(f"Test loss: {test_loss:.4f} - test_acc: {test_acc:.4f}")
        if predict_data_given and args.predict_data:
            predict(
                model, test_x, args.predict_data, device, batch_size=args.batch_size
            )
    else:
        predict(model, test_x, args.predict_data, device, batch_size=args.batch_size)

    if args.save_model:
        save_path = Path(args.save_model)
        if str(save_path.parent) not in ("", "."):
            save_path.parent.mkdir(parents=True, exist_ok=True)
        state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(state_dict, save_path)

    if not args.no_plot and args.plot_path:
        save_history_plot(history, args.plot_path)


if __name__ == "__main__":
    main()
