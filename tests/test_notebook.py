"""Offline validation and smoke tests for notebooks/quickstart.ipynb."""

from __future__ import annotations

import ast
import gzip
import json
import shutil
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "quickstart.ipynb"


def _cell_source(cell: dict) -> str:
    source = cell["source"]
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def _write_synthetic_mnist(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    train_images = rng.integers(0, 256, size=(20, 28, 28), dtype=np.uint8)
    train_labels = np.arange(20, dtype=np.uint8) % 10
    test_images = rng.integers(0, 256, size=(10, 28, 28), dtype=np.uint8)
    test_labels = np.arange(10, dtype=np.uint8) % 10

    with gzip.open(data_dir / "train-images-idx3-ubyte.gz", "wb") as f:
        f.write(struct.pack(">IIII", 2051, 20, 28, 28))
        f.write(train_images.tobytes())
    with gzip.open(data_dir / "train-labels-idx1-ubyte.gz", "wb") as f:
        f.write(struct.pack(">II", 2049, 20))
        f.write(train_labels.tobytes())
    with gzip.open(data_dir / "t10k-images-idx3-ubyte.gz", "wb") as f:
        f.write(struct.pack(">IIII", 2051, 10, 28, 28))
        f.write(test_images.tobytes())
    with gzip.open(data_dir / "t10k-labels-idx1-ubyte.gz", "wb") as f:
        f.write(struct.pack(">II", 2049, 10))
        f.write(test_labels.tobytes())


def test_quickstart_notebook_schema_and_clean_outputs() -> None:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook at {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 5
    cells = nb["cells"]
    assert isinstance(cells, list) and len(cells) >= 4

    seen_ids: set[str] = set()
    code_sources: list[str] = []
    markdown_sources: list[str] = []

    for idx, cell in enumerate(cells):
        cell_type = cell["cell_type"]
        assert cell_type in {"markdown", "code"}
        cell_id = cell.get("id")
        assert isinstance(cell_id, str) and cell_id, f"Cell {idx} missing id"
        assert cell_id not in seen_ids, f"Duplicate cell id: {cell_id}"
        seen_ids.add(cell_id)

        source = _cell_source(cell)
        if cell_type == "code":
            assert cell["outputs"] == [], f"Code cell {cell_id} has committed outputs"
            assert (
                cell["execution_count"] is None
            ), f"Code cell {cell_id} has non-null execution_count"
            ast.parse(source, filename=f"{NOTEBOOK_PATH.name}:{cell_id}")
            code_sources.append(source)
        else:
            markdown_sources.append(source)

    joined_code = "\n".join(code_sources)
    for symbol in (
        "DigitCNN",
        "load_mnist_idx",
        "train_model",
        "evaluate_model",
        "set_seed",
    ):
        assert symbol in joined_code, f"Notebook missing reference to {symbol}"

    joined_markdown = "\n".join(markdown_sources)
    assert "CC BY-SA 3.0" in joined_markdown


def test_quickstart_notebook_executes_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    def _forbid(*args, **kwargs):
        raise AssertionError("Network or subprocess calls are forbidden in this test.")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid)
    monkeypatch.setattr(subprocess, "run", _forbid)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    matplotlib.use("Agg")

    shutil.copy2(REPO_ROOT / "cnn.py", tmp_path / "cnn.py")
    _write_synthetic_mnist(tmp_path / "data")
    monkeypatch.chdir(tmp_path)

    namespace: dict = {}
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = _cell_source(cell)
            exec(compile(source, f"{NOTEBOOK_PATH.name}:{cell['id']}", "exec"), namespace)
            if "EPOCHS" in namespace and "history" not in namespace:
                namespace["EPOCHS"] = 1
                namespace["BATCH_SIZE"] = 4
    finally:
        plt.close("all")

    assert 0.0 <= float(namespace["test_acc"]) <= 1.0
    assert (tmp_path / "digit_cnn_mnist.pt").is_file()
    plot_bytes = (tmp_path / "training_curve.png").read_bytes()
    assert plot_bytes.startswith(b"\x89PNG\r\n\x1a\n")
