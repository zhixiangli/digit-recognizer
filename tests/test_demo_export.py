"""Offline tests for the multi-output ONNX export and static browser demo."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

import cnn

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "export_onnx.py"
MAX_ONNX_BYTES = 1_048_576
EXPECTED_OUTPUT_NAMES = ("logits", "conv1", "conv2", "conv3", "conv4")


def _load_export_module() -> ModuleType:
    if not EXPORT_SCRIPT.is_file():
        pytest.fail(f"Missing export script: {EXPORT_SCRIPT}")
    spec = importlib.util.spec_from_file_location("export_onnx", EXPORT_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _require_optional(package: str) -> ModuleType:
    if os.environ.get("REQUIRE_ONNX_TESTS") == "1":
        return __import__(package)
    return pytest.importorskip(package, reason=f"{package} not installed in base env")


def _save_scratch_checkpoint(path: Path, seed: int = 1234) -> cnn.DigitCNN:
    cnn.set_seed(seed)
    model = cnn.DigitCNN(augment=True)
    # Give BatchNorm running stats non-trivial values so eval folding is exercised.
    model.train()
    with torch.no_grad():
        model(torch.rand(8, 1, 28, 28))
    model.eval()
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state_dict, path)
    return model


@pytest.mark.parametrize("batch_size", [1, 4])
def test_wrapper_shapes_and_post_relu_taps(batch_size: int) -> None:
    export_onnx = _load_export_module()
    cnn.set_seed(7)
    base = cnn.DigitCNN(augment=True)
    base.train()
    with torch.no_grad():
        base(torch.rand(6, 1, 28, 28))

    # Leave base in train() mode to verify wrapper forces deterministic eval output.
    wrapped = export_onnx.DigitCNNWithFeatures(base)
    x = torch.rand(batch_size, 1, 28, 28)

    with torch.no_grad():
        outputs = wrapped(x)

    assert len(outputs) == 5
    logits, conv1, conv2, conv3, conv4 = outputs
    assert logits.shape == (batch_size, 10)
    assert conv1.shape == (batch_size, 16, 26, 26)
    assert conv2.shape == (batch_size, 16, 24, 24)
    assert conv3.shape == (batch_size, 32, 10, 10)
    assert conv4.shape == (batch_size, 32, 8, 8)

    # Post-ReLU activations must be non-negative.
    for fmap in (conv1, conv2, conv3, conv4):
        assert float(fmap.min().item()) >= 0.0

    # Compare directly against step-by-step execution of DigitCNN.eval().
    base.eval()
    with torch.no_grad():
        h = x
        taps: list[torch.Tensor] = []
        for idx, layer in enumerate(base.features):
            h = layer(h)
            if idx in (1, 4, 9, 12):
                taps.append(h)
        ref_logits = base.classifier(h)

    assert torch.allclose(logits, ref_logits, atol=1e-6, rtol=0.0)
    for actual, expected in zip((conv1, conv2, conv3, conv4), taps, strict=True):
        assert torch.allclose(actual, expected, atol=1e-6, rtol=0.0)


def test_export_onnx_single_file_schema_size_and_parity(tmp_path: Path) -> None:
    onnx = _require_optional("onnx")
    _require_optional("onnxscript")
    ort = _require_optional("onnxruntime")
    export_onnx = _load_export_module()

    ckpt_path = tmp_path / "scratch.pt"
    out_path = tmp_path / "model.onnx"
    ref_model = _save_scratch_checkpoint(ckpt_path, seed=42)

    exported = export_onnx.export_model(ckpt_path, out_path)
    assert exported == out_path
    assert out_path.is_file()
    assert not out_path.with_suffix(".onnx.data").exists()
    assert not Path(f"{out_path}.data").exists()

    size_bytes = out_path.stat().st_size
    assert 0 < size_bytes <= MAX_ONNX_BYTES, f"ONNX size {size_bytes} > {MAX_ONNX_BYTES}"

    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    assert proto.ir_version <= 10, f"IR version {proto.ir_version} may break older ORT Web"

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(out_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    assert [inp.name for inp in session.get_inputs()] == ["input"]
    assert tuple(out.name for out in session.get_outputs()) == EXPECTED_OUTPUT_NAMES

    wrapped = export_onnx.DigitCNNWithFeatures(ref_model)
    rng = np.random.default_rng(99)
    samples = [
        rng.random((1, 1, 28, 28), dtype=np.float32),
        rng.random((5, 1, 28, 28), dtype=np.float32),
        np.zeros((1, 1, 28, 28), dtype=np.float32),
    ]
    for sample in samples:
        with torch.no_grad():
            pt_outs = [t.numpy() for t in wrapped(torch.from_numpy(sample))]
        ort_outs = session.run(None, {"input": sample})
        assert len(ort_outs) == 5
        for name, pt_val, ort_val in zip(
            EXPECTED_OUTPUT_NAMES, pt_outs, ort_outs, strict=True
        ):
            assert ort_val.shape == pt_val.shape, f"{name} shape mismatch"
            assert np.allclose(ort_val, pt_val, atol=1e-4, rtol=1e-4), (
                f"{name} max abs diff={np.max(np.abs(ort_val - pt_val)):.3e}"
            )


def test_export_cli_verify_and_size_guard(tmp_path: Path) -> None:
    _require_optional("onnx")
    _require_optional("onnxscript")
    _require_optional("onnxruntime")

    ckpt_path = tmp_path / "scratch.pt"
    out_path = tmp_path / "nested" / "model.onnx"
    _save_scratch_checkpoint(ckpt_path, seed=11)

    ok = subprocess.run(
        [
            sys.executable,
            str(EXPORT_SCRIPT),
            "--checkpoint",
            str(ckpt_path),
            "--output",
            str(out_path),
            "--verify",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, f"stdout:\n{ok.stdout}\nstderr:\n{ok.stderr}"
    assert out_path.is_file()
    assert "parity" in ok.stdout.lower() or "verified" in ok.stdout.lower()

    too_small = subprocess.run(
        [
            sys.executable,
            str(EXPORT_SCRIPT),
            "--checkpoint",
            str(ckpt_path),
            "--output",
            str(tmp_path / "tiny.onnx"),
            "--max-bytes",
            "1024",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert too_small.returncode != 0
    assert not (tmp_path / "tiny.onnx").exists()

    missing = subprocess.run(
        [
            sys.executable,
            str(EXPORT_SCRIPT),
            "--checkpoint",
            str(tmp_path / "does_not_exist.pt"),
            "--output",
            str(tmp_path / "missing.onnx"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode != 0
