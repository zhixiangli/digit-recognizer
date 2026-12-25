"""Export a trained DigitCNN state_dict checkpoint to multi-output ONNX."""

from __future__ import annotations

import argparse
import copy
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cnn import DigitCNN, IMAGE_SIZE  # noqa: E402

INPUT_NAMES: tuple[str, ...] = ("input",)
OUTPUT_NAMES: tuple[str, ...] = ("logits", "conv1", "conv2", "conv3", "conv4")
EXPECTED_CONV_TAPS = 4
DEFAULT_OPSET = 18
DEFAULT_MAX_IR_VERSION = 10
DEFAULT_MAX_BYTES = 1_048_576


def _find_conv_relu_indices(features: nn.Sequential) -> tuple[int, ...]:
    """Return indices of each ReLU layer immediately following a Conv2d layer."""
    layers = list(features)
    indices = [
        idx
        for idx in range(1, len(layers))
        if isinstance(layers[idx - 1], nn.Conv2d) and isinstance(layers[idx], nn.ReLU)
    ]
    if len(indices) != EXPECTED_CONV_TAPS:
        raise ValueError(
            f"Expected {EXPECTED_CONV_TAPS} Conv2d->ReLU pairs in DigitCNN.features, "
            f"found {len(indices)}."
        )
    return tuple(indices)


class DigitCNNWithFeatures(nn.Module):
    """Eval-only wrapper returning logits plus post-ReLU Conv1-Conv4 feature maps."""

    def __init__(self, model: DigitCNN) -> None:
        super().__init__()
        cloned = copy.deepcopy(model)
        cloned.augment = False
        cloned.eval()
        self.model = cloned
        self.tap_indices = _find_conv_relu_indices(self.model.features)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = x
        taps: list[torch.Tensor] = []
        for idx, layer in enumerate(self.model.features):
            h = layer(h)
            if idx in self.tap_indices:
                taps.append(h)
        logits = self.model.classifier(h)
        return logits, taps[0], taps[1], taps[2], taps[3]


def load_digit_cnn(checkpoint_path: str | Path) -> DigitCNN:
    """Load a DigitCNN CPU state_dict checkpoint written by cnn.py."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Expected a state_dict mapping in {path}, got {type(state_dict).__name__}."
        )
    model = DigitCNN(augment=False)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _ensure_single_file_and_ir(onnx_path: Path, max_ir_version: int) -> tuple[int, int]:
    """Validate ONNX proto, ensure no external data sidecar, and clamp IR if safe."""
    import onnx

    proto = onnx.load(str(onnx_path), load_external_data=True)
    sidecar = Path(f"{onnx_path}.data")
    rewrote = False

    if proto.ir_version > max_ir_version:
        proto.ir_version = max_ir_version
        rewrote = True

    if sidecar.exists() or rewrote:
        onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
        sidecar.unlink(missing_ok=True)
        proto = onnx.load(str(onnx_path), load_external_data=False)

    onnx.checker.check_model(proto)
    opset = max((imp.version for imp in proto.opset_import if imp.domain == ""), default=0)
    return int(proto.ir_version), int(opset)


def export_model(
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    opset_version: int = DEFAULT_OPSET,
    max_ir_version: int = DEFAULT_MAX_IR_VERSION,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Path:
    """Export checkpoint to a single-file multi-output ONNX model within `max_bytes`."""
    if max_bytes < 1:
        raise ValueError(f"max_bytes must be >= 1, got {max_bytes}.")

    model = load_digit_cnn(checkpoint_path)
    wrapped = DigitCNNWithFeatures(model)
    wrapped.eval()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Use batch size 2 for the sample input to avoid torch.export 0/1 specialization.
    sample_input = torch.zeros((2, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)
    batch_dim = torch.export.Dim("batch", min=1)

    fd, tmp_name = tempfile.mkstemp(prefix=".export_", suffix=".onnx", dir=out.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    tmp_sidecar = Path(f"{tmp_path}.data")
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapped,
                (sample_input,),
                str(tmp_path),
                input_names=list(INPUT_NAMES),
                output_names=list(OUTPUT_NAMES),
                opset_version=opset_version,
                dynamo=True,
                external_data=False,
                optimize=True,
                dynamic_shapes={"x": {0: batch_dim}},
            )
        _ensure_single_file_and_ir(tmp_path, max_ir_version=max_ir_version)

        size_bytes = tmp_path.stat().st_size
        if size_bytes > max_bytes:
            raise ValueError(
                f"Exported ONNX model is {size_bytes} bytes, exceeding limit of {max_bytes} bytes."
            )
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out)
        Path(f"{out}.data").unlink(missing_ok=True)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        tmp_sidecar.unlink(missing_ok=True)
        raise
    return out


def verify_parity(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    *,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    seed: int = 0,
    num_threads: int = 2,
) -> dict[str, float]:
    """Compare PyTorch vs ONNX Runtime outputs across batch=1, batch=4, and zero inputs."""
    import onnxruntime as ort

    wrapped = DigitCNNWithFeatures(load_digit_cnn(checkpoint_path))
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    actual_inputs = tuple(inp.name for inp in session.get_inputs())
    actual_outputs = tuple(out.name for out in session.get_outputs())
    if actual_inputs != INPUT_NAMES:
        raise AssertionError(f"Expected inputs {INPUT_NAMES}, got {actual_inputs}")
    if actual_outputs != OUTPUT_NAMES:
        raise AssertionError(f"Expected outputs {OUTPUT_NAMES}, got {actual_outputs}")

    rng = np.random.default_rng(seed)
    batches = (
        rng.random((1, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
        rng.random((4, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
        np.zeros((1, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
    )

    max_diffs: dict[str, float] = {name: 0.0 for name in OUTPUT_NAMES}
    for batch in batches:
        with torch.no_grad():
            pt_outs = [tensor.numpy() for tensor in wrapped(torch.from_numpy(batch))]
        ort_outs = session.run(None, {INPUT_NAMES[0]: batch})
        for name, pt_val, ort_val in zip(OUTPUT_NAMES, pt_outs, ort_outs, strict=True):
            if ort_val.shape != pt_val.shape:
                raise AssertionError(
                    f"Shape mismatch for {name}: expected {pt_val.shape}, got {ort_val.shape}"
                )
            diff = float(np.max(np.abs(ort_val - pt_val)))
            max_diffs[name] = max(max_diffs[name], diff)
            if not np.allclose(ort_val, pt_val, atol=atol, rtol=rtol):
                raise AssertionError(
                    f"Parity check failed for {name}: max abs diff {diff:.3e} "
                    f"(atol={atol}, rtol={rtol})"
                )
    return max_diffs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="export_onnx",
        description="Export a DigitCNN state_dict checkpoint to multi-output ONNX.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the PyTorch state_dict checkpoint (.pt).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination path for the single-file ONNX model (.onnx).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help="Target ONNX opset version.",
    )
    parser.add_argument(
        "--max-ir-version",
        type=int,
        default=DEFAULT_MAX_IR_VERSION,
        help="Maximum ONNX IR version for browser ONNX Runtime compatibility.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help="Maximum allowed ONNX file size in bytes.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run PyTorch-vs-ONNX Runtime numerical parity verification after export.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Absolute tolerance for --verify parity check.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-4,
        help="Relative tolerance for --verify parity check.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(min(2, max(1, torch.get_num_threads())))

    out_path = export_model(
        args.checkpoint,
        args.output,
        opset_version=args.opset,
        max_ir_version=args.max_ir_version,
        max_bytes=args.max_bytes,
    )
    size_bytes = out_path.stat().st_size
    print(f"Exported {out_path} ({size_bytes} bytes, opset={args.opset})")

    if args.verify:
        max_diffs = verify_parity(
            args.checkpoint, out_path, atol=args.atol, rtol=args.rtol
        )
        summary = ", ".join(f"{name}={diff:.2e}" for name, diff in max_diffs.items())
        print(f"Parity verified (max abs diff): {summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
