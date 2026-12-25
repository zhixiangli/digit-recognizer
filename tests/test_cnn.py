"""Offline unit and smoke tests for cnn.py."""

from __future__ import annotations

import gzip
import hashlib
import io
import struct
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import cnn


def _write_idx_images(path: Path, images: np.ndarray, magic: int = 2051) -> None:
    count, rows, cols = images.shape
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">IIII", magic, count, rows, cols))
        f.write(images.astype(np.uint8).tobytes())


def _write_idx_labels(path: Path, labels: np.ndarray, magic: int = 2049) -> None:
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">II", magic, len(labels)))
        f.write(labels.astype(np.uint8).tobytes())


def _write_synthetic_mnist(
    data_dir: Path,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_idx_images(data_dir / cnn.MNIST_FILES["train_images"], train_images)
    _write_idx_labels(data_dir / cnn.MNIST_FILES["train_labels"], train_labels)
    _write_idx_images(data_dir / cnn.MNIST_FILES["test_images"], test_images)
    _write_idx_labels(data_dir / cnn.MNIST_FILES["test_labels"], test_labels)


def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args, **kwargs):
        raise AssertionError("Network access is forbidden in tests.")

    monkeypatch.setattr(urllib.request, "urlopen", _fail)


def test_model_output_shape() -> None:
    model = cnn.DigitCNN()
    batch = torch.randn(4, 1, 28, 28)

    model.train()
    train_out = model(batch)
    assert train_out.shape == (4, 10)

    model.eval()
    with torch.no_grad():
        eval_out = model(batch)
    assert eval_out.shape == (4, 10)


def test_parser_defaults() -> None:
    args = cnn.build_parser().parse_args([])
    assert args.train_data == "./train.csv"
    assert args.test_data == "./test.csv"
    assert args.predict_data == "./result.csv"
    assert args.dataset == "kaggle"
    assert args.data_dir == "./data"
    assert args.epochs == 20
    assert args.batch_size == 64
    assert args.lr == pytest.approx(1e-3)
    assert args.val_split == pytest.approx(0.1)
    assert args.seed == 1337
    assert args.save_model is None
    assert args.plot_path == "training_curve.png"
    assert args.no_plot is False
    assert args.no_augment is False


def test_validation_split_alias() -> None:
    args = cnn.build_parser().parse_args(["--validation-split", "0.2"])
    assert args.val_split == pytest.approx(0.2)


def test_kaggle_csv_end_to_end_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    train_pixels = rng.integers(0, 256, size=(12, 784), dtype=np.uint8)
    train_labels = np.arange(12, dtype=np.int64) % 10
    pixel_cols = [f"pixel{i}" for i in range(784)]

    train_df = pd.DataFrame(train_pixels, columns=pixel_cols)
    train_df.insert(0, "label", train_labels)
    train_csv = tmp_path / "train.csv"
    train_df.to_csv(train_csv, index=False)

    test_pixels = rng.integers(0, 256, size=(5, 784), dtype=np.uint8)
    test_csv = tmp_path / "test.csv"
    pd.DataFrame(test_pixels, columns=pixel_cols).to_csv(test_csv, index=False)

    out_csv = tmp_path / "preds.csv"
    model_path = tmp_path / "model.pt"
    plot_path = tmp_path / "curve.png"

    cnn.main(
        [
            str(train_csv),
            str(test_csv),
            str(out_csv),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--val-split",
            "0.25",
            "--seed",
            "7",
            "--save-model",
            str(model_path),
            "--plot-path",
            str(plot_path),
        ]
    )

    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "ImageId,Label"
    assert len(lines) == 6
    preds_df = pd.read_csv(out_csv)
    assert list(preds_df.columns) == ["ImageId", "Label"]
    assert preds_df["ImageId"].tolist() == [1, 2, 3, 4, 5]
    assert preds_df["Label"].between(0, 9).all()

    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    reloaded = cnn.DigitCNN()
    reloaded.load_state_dict(state_dict)

    plot_bytes = plot_path.read_bytes()
    assert len(plot_bytes) > 0
    assert plot_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_plot_runs_after_predict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pixel_cols = [f"pixel{i}" for i in range(784)]
    train_df = pd.DataFrame(np.zeros((4, 784), dtype=np.uint8), columns=pixel_cols)
    train_df.insert(0, "label", [0, 1, 2, 3])
    train_csv = tmp_path / "train.csv"
    train_df.to_csv(train_csv, index=False)

    test_csv = tmp_path / "test.csv"
    pd.DataFrame(np.zeros((2, 784), dtype=np.uint8), columns=pixel_cols).to_csv(
        test_csv, index=False
    )

    events: list[str] = []
    orig_predict = cnn.predict
    orig_plot = cnn.save_history_plot

    def _wrapped_predict(*args, **kwargs):
        events.append("predict")
        return orig_predict(*args, **kwargs)

    def _wrapped_plot(*args, **kwargs):
        events.append("plot")
        return orig_plot(*args, **kwargs)

    monkeypatch.setattr(cnn, "predict", _wrapped_predict)
    monkeypatch.setattr(cnn, "save_history_plot", _wrapped_plot)

    cnn.main(
        [
            str(train_csv),
            str(test_csv),
            str(tmp_path / "out.csv"),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--val-split",
            "0.0",
            "--plot-path",
            str(tmp_path / "curve.png"),
        ]
    )
    assert events == ["predict", "plot"]


def test_mnist_idx_parser_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_network(monkeypatch)
    rng = np.random.default_rng(123)
    raw_train_x = rng.integers(0, 256, size=(6, 28, 28), dtype=np.uint8)
    raw_train_y = np.array([0, 1, 2, 7, 8, 9], dtype=np.uint8)
    raw_test_x = rng.integers(0, 256, size=(3, 28, 28), dtype=np.uint8)
    raw_test_y = np.array([3, 4, 5], dtype=np.uint8)

    _write_synthetic_mnist(tmp_path, raw_train_x, raw_train_y, raw_test_x, raw_test_y)

    train_x, train_y, test_x, test_y = cnn.load_mnist_idx(tmp_path)

    assert train_x.shape == (6, 1, 28, 28)
    assert train_x.dtype == np.float32
    assert np.allclose(train_x[:, 0], raw_train_x.astype(np.float32) / 255.0)
    assert train_y.shape == (6,)
    assert train_y.dtype == np.int64
    assert np.array_equal(train_y, raw_train_y.astype(np.int64))

    assert test_x.shape == (3, 1, 28, 28)
    assert test_x.dtype == np.float32
    assert np.allclose(test_x[:, 0], raw_test_x.astype(np.float32) / 255.0)
    assert test_y.shape == (3,)
    assert test_y.dtype == np.int64
    assert np.array_equal(test_y, raw_test_y.astype(np.int64))


def test_mnist_idx_invalid_magic_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_network(monkeypatch)
    imgs = np.zeros((2, 28, 28), dtype=np.uint8)
    labels = np.array([0, 1], dtype=np.uint8)
    _write_synthetic_mnist(tmp_path, imgs, labels, imgs, labels)
    _write_idx_images(tmp_path / cnn.MNIST_FILES["train_images"], imgs, magic=9999)

    with pytest.raises(ValueError, match="magic"):
        cnn.load_mnist_idx(tmp_path)


def test_mnist_end_to_end_smoke_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _block_network(monkeypatch)
    data_dir = tmp_path / "mnist"
    rng = np.random.default_rng(9)
    _write_synthetic_mnist(
        data_dir,
        rng.integers(0, 256, size=(8, 28, 28), dtype=np.uint8),
        np.arange(8, dtype=np.uint8) % 10,
        rng.integers(0, 256, size=(3, 28, 28), dtype=np.uint8),
        np.array([0, 1, 2], dtype=np.uint8),
    )

    run_dir = tmp_path / "cwd"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)

    cnn.main(
        [
            "--dataset",
            "mnist",
            "--data-dir",
            str(data_dir),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--val-split",
            "0.25",
            "--no-plot",
        ]
    )
    captured = capsys.readouterr()
    assert "test_acc:" in captured.out
    assert not (run_dir / "result.csv").exists()
    assert not (run_dir / "training_curve.png").exists()

    out_csv = tmp_path / "mnist_preds.csv"
    cnn.main(
        [
            "--dataset",
            "mnist",
            "--data-dir",
            str(data_dir),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--no-plot",
            "--no-augment",
            "",
            "",
            str(out_csv),
        ]
    )
    assert out_csv.exists()
    preds_df = pd.read_csv(out_csv)
    assert len(preds_df) == 3
    assert preds_df["Label"].between(0, 9).all()


def test_determinism() -> None:
    def _first_step_logits(seed: int) -> torch.Tensor:
        cnn.set_seed(seed)
        x = torch.randn(4, 1, 28, 28)
        model = cnn.DigitCNN(augment=True)
        model.train()
        return model(x).detach()

    logits_a = _first_step_logits(1337)
    logits_b = _first_step_logits(1337)
    assert torch.equal(logits_a, logits_b)


@pytest.mark.parametrize("bad_split", [-0.1, 1.0, 1.5, float("nan")])
def test_invalid_val_split_raises(bad_split: float) -> None:
    model = cnn.DigitCNN()
    x = np.zeros((4, 1, 28, 28), dtype=np.float32)
    y = np.zeros((4,), dtype=np.int64)

    with pytest.raises((ValueError, SystemExit)):
        cnn.train_model(model, x, y, epochs=1, batch_size=2, val_split=bad_split)

    with pytest.raises((ValueError, SystemExit)):
        cnn.main(["--val-split", str(bad_split)])

    with pytest.raises((ValueError, SystemExit)):
        cnn.main(["--validation-split", str(bad_split)])


def test_download_mnist_fallback_and_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"synthetic-mnist-bytes"
    expected = hashlib.sha256(payload).hexdigest()
    requested: list[str] = []

    class _FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(url: str, timeout: float = 60.0):
        requested.append(url)
        if url.startswith("https://mirror1.example/"):
            raise urllib.error.URLError("down")
        if url.startswith("https://mirror2.example/"):
            return _FakeResponse(b"corrupted")
        return _FakeResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    dest = tmp_path / "sample.gz"
    cnn._download_mnist_file(
        "sample.gz",
        dest,
        mirrors=(
            "https://mirror1.example/",
            "https://mirror2.example",
            "https://mirror3.example/",
        ),
        expected_sha256=expected,
    )
    assert dest.read_bytes() == payload
    assert requested == [
        "https://mirror1.example/sample.gz",
        "https://mirror2.example/sample.gz",
        "https://mirror3.example/sample.gz",
    ]
    assert list(tmp_path.iterdir()) == [dest]
