"""Offline tests for the multi-output ONNX export and static browser demo."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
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
    assert out_path.stat().st_mode & 0o444 == 0o444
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
    assert out_path.stat().st_mode & 0o444 == 0o444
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


WEB_DIR = REPO_ROOT / "web"
SITE_URL = "https://zhixiangli.github.io/digit-recognizer/"
REPO_URL = "https://github.com/zhixiangli/digit-recognizer"
OG_IMAGE_URL = f"{SITE_URL}og.png"
FORBIDDEN_BINARY_SUFFIXES = {
    ".onnx",
    ".png",
    ".pt",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".ico",
    ".wasm",
    ".ttf",
    ".woff",
    ".woff2",
}


class _HeadParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.title_parts: list[str] = []
        self.in_jsonld = False
        self.jsonld_parts: list[str] = []
        self.jsonld_blocks: list[str] = []
        self.metas: list[dict[str, str]] = []
        self.links: list[dict[str, str]] = []
        self.scripts: list[dict[str, str]] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])
        if tag == "title":
            self.in_title = True
        elif tag == "meta":
            self.metas.append(attr_map)
        elif tag == "link":
            self.links.append(attr_map)
        elif tag == "script":
            self.scripts.append(attr_map)
            if attr_map.get("type") == "application/ld+json":
                self.in_jsonld = True
                self.jsonld_parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        elif tag == "script" and self.in_jsonld:
            self.in_jsonld = False
            self.jsonld_blocks.append("".join(self.jsonld_parts))

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_parts.append(data)
        if self.in_jsonld:
            self.jsonld_parts.append(data)


def test_web_bundle_files_and_no_binaries() -> None:
    expected = {
        "index.html",
        "styles.css",
        "app.js",
        "preprocessing.js",
        "og.svg",
        "favicon.svg",
        "robots.txt",
        "sitemap.xml",
        "llms.txt",
    }
    assert WEB_DIR.is_dir(), f"Missing web directory: {WEB_DIR}"
    present = {p.relative_to(WEB_DIR).as_posix() for p in WEB_DIR.rglob("*") if p.is_file()}
    missing = sorted(expected - present)
    assert not missing, f"Missing files in web/: {missing}"
    for path in WEB_DIR.rglob("*"):
        if path.is_file():
            assert path.suffix.lower() not in FORBIDDEN_BINARY_SUFFIXES, (
                f"Binary asset must not be committed under web/: {path}"
            )


def test_web_index_seo_geo_and_contract() -> None:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    parser = _HeadParser()
    parser.feed(html)

    title = "".join(parser.title_parts).strip()
    assert 0 < len(title) <= 60, f"Title length {len(title)} exceeds 60: {title!r}"

    def _meta(key: str, value: str) -> str:
        matches = [m.get("content", "") for m in parser.metas if m.get(key) == value]
        assert matches, f"Missing <meta {key}={value!r}>"
        return matches[0]

    desc = _meta("name", "description")
    assert 0 < len(desc) <= 155, f"Description length {len(desc)} exceeds 155: {desc!r}"

    canonicals = [lnk.get("href", "") for lnk in parser.links if lnk.get("rel") == "canonical"]
    assert canonicals == [SITE_URL]

    assert _meta("property", "og:title")
    assert _meta("property", "og:description")
    assert _meta("property", "og:image") == OG_IMAGE_URL
    assert _meta("property", "og:image:width") == "1280"
    assert _meta("property", "og:image:height") == "640"
    assert _meta("property", "og:url") == SITE_URL
    assert _meta("property", "og:type") == "website"

    assert _meta("name", "twitter:card") == "summary_large_image"
    assert _meta("name", "twitter:title")
    assert _meta("name", "twitter:description")
    assert _meta("name", "twitter:image") == OG_IMAGE_URL

    assert parser.jsonld_blocks, "Missing JSON-LD script block"
    ld = json.loads(parser.jsonld_blocks[0])
    nodes = ld.get("@graph", [ld])
    by_type = {node.get("@type"): node for node in nodes if isinstance(node, dict)}
    assert "SoftwareSourceCode" in by_type
    assert "WebApplication" in by_type
    src = by_type["SoftwareSourceCode"]
    assert src.get("license") == "https://www.apache.org/licenses/LICENSE-2.0"
    assert src.get("codeRepository") == REPO_URL
    assert src.get("programmingLanguage")
    assert src.get("author", {}).get("name") == "Zhixiang Li"
    app = by_type["WebApplication"]
    assert app.get("url") == SITE_URL

    ort_scripts = [s for s in parser.scripts if "onnxruntime-web" in s.get("src", "")]
    assert len(ort_scripts) == 1
    assert ort_scripts[0].get("integrity", "").startswith("sha384-")
    assert ort_scripts[0].get("crossorigin") == "anonymous"

    for required_id in (
        "draw-canvas",
        "preview-canvas",
        "prob-bars",
        "feature-maps",
        "pred-digit",
        "status-banner",
    ):
        assert required_id in parser.ids, f"Missing element id={required_id!r}"

    assert "99%" not in html, "Do not claim unverified accuracy in web/index.html"
    assert "LeCun" in html and "CC BY-SA 3.0" in html


def test_web_robots_sitemap_llms_and_svgs() -> None:
    robots = (WEB_DIR / "robots.txt").read_text(encoding="utf-8")
    assert "User-agent: *" in robots
    assert "Allow: /" in robots
    assert f"Sitemap: {SITE_URL}sitemap.xml" in robots

    sitemap_root = ET.fromstring((WEB_DIR / "sitemap.xml").read_text(encoding="utf-8"))
    locs = [el.text for el in sitemap_root.iter() if el.tag.endswith("loc")]
    assert SITE_URL in locs

    llms = (WEB_DIR / "llms.txt").read_text(encoding="utf-8")
    assert llms.startswith("# ")
    assert REPO_URL in llms
    assert SITE_URL in llms
    assert "99%" not in llms

    og_text = (WEB_DIR / "og.svg").read_text(encoding="utf-8")
    og_root = ET.fromstring(og_text)
    assert og_root.tag.endswith("svg")
    assert og_root.attrib.get("width") == "1280"
    assert og_root.attrib.get("height") == "640"
    assert og_root.attrib.get("viewBox") == "0 0 1280 640"
    assert "http://" not in og_text or "www.w3.org/2000/svg" in og_text
    assert "<image" not in og_text

    fav_root = ET.fromstring((WEB_DIR / "favicon.svg").read_text(encoding="utf-8"))
    assert fav_root.tag.endswith("svg")


def test_web_js_syntax_and_preprocessing_unit() -> None:
    node = shutil.which("node")
    if node is None:
        if os.environ.get("REQUIRE_DEMO_NODE_TESTS") == "1":
            pytest.fail("node executable is required when REQUIRE_DEMO_NODE_TESTS=1")
        pytest.skip("node not installed")

    for js_file in ("preprocessing.js", "app.js"):
        check = subprocess.run(
            [node, "--check", str(WEB_DIR / js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"{js_file} syntax error:\n{check.stderr}"

    script = f"""
import assert from "node:assert/strict";
import {{
  LAYER_SPECS,
  colorizeFeatureMap,
  computeStats,
  downsampleTo28x28,
  softmax,
}} from { (WEB_DIR / "preprocessing.js").resolve().as_uri()!r };

// 1. LAYER_SPECS matches DigitCNN post-ReLU Conv1-Conv4 shapes.
assert.deepEqual(
  LAYER_SPECS.map((s) => [s.name, s.channels, s.height, s.width]),
  [
    ["conv1", 16, 26, 26],
    ["conv2", 16, 24, 24],
    ["conv3", 32, 10, 10],
    ["conv4", 32, 8, 8],
  ]
);

// 2. softmax uniform + numerical stability.
const uniform = softmax(new Float32Array(10));
assert.equal(uniform.length, 10);
assert.ok(Math.abs(uniform.reduce((a, b) => a + b, 0) - 1.0) < 1e-6);
assert.ok(Math.abs(uniform[0] - 0.1) < 1e-6);

const shifted = softmax(new Float32Array([1000, 1002, 999]));
assert.ok(shifted.every((v) => Number.isFinite(v) && v >= 0 && v <= 1));
assert.ok(Math.abs(shifted.reduce((a, b) => a + b, 0) - 1.0) < 1e-6);
assert.ok(shifted[1] > shifted[0] && shifted[0] > shifted[2]);

// 3. Blank canvas returns empty zero tensor.
const blank = new Uint8ClampedArray(280 * 280 * 4);
const blankRes = downsampleTo28x28(blank, 280, 280);
assert.equal(blankRes.isEmpty, true);
assert.equal(blankRes.tensor.length, 784);
assert.ok(blankRes.tensor.every((v) => v === 0));

// Helper to paint an opaque white rectangle onto a 280x280 RGBA buffer.
function paintRect(x0, y0, x1, y1) {{
  const buf = new Uint8ClampedArray(280 * 280 * 4);
  for (let y = y0; y < y1; y++) {{
    for (let x = x0; x < x1; x++) {{
      const i = (y * 280 + x) * 4;
      buf[i] = 255; buf[i + 1] = 255; buf[i + 2] = 255; buf[i + 3] = 255;
    }}
  }}
  return buf;
}}

// 4. Off-center square gets centered near (13.5, 13.5) with centerOfMass=true.
const offCenter = paintRect(10, 10, 60, 60);
const centered = downsampleTo28x28(offCenter, 280, 280, {{ centerOfMass: true }});
assert.equal(centered.isEmpty, false);
let sum = 0, cx = 0, cy = 0;
for (let y = 0; y < 28; y++) {{
  for (let x = 0; x < 28; x++) {{
    const v = centered.tensor[y * 28 + x];
    assert.ok(v >= 0 && v <= 1);
    sum += v; cx += x * v; cy += y * v;
  }}
}}
assert.ok(sum > 0);
assert.ok(Math.abs(cx / sum - 13.5) < 1.5, `cx=${{cx / sum}}`);
assert.ok(Math.abs(cy / sum - 13.5) < 1.5, `cy=${{cy / sum}}`);

// 5. With centerOfMass=false, top-left square stays in top-left quadrant.
const raw = downsampleTo28x28(offCenter, 280, 280, {{ centerOfMass: false }});
let rSum = 0, rCx = 0, rCy = 0;
for (let y = 0; y < 28; y++) {{
  for (let x = 0; x < 28; x++) {{
    const v = raw.tensor[y * 28 + x];
    rSum += v; rCx += x * v; rCy += y * v;
  }}
}}
assert.ok(rCx / rSum < 8 && rCy / rSum < 8, `raw center=(${{rCx / rSum}}, ${{rCy / rSum}})`);

// 6. Tall skinny stroke preserves aspect ratio.
const skinny = paintRect(100, 20, 120, 220);
const skinnyRes = downsampleTo28x28(skinny, 280, 280, {{ centerOfMass: true }});
let minX = 28, maxX = -1, minY = 28, maxY = -1;
for (let y = 0; y < 28; y++) {{
  for (let x = 0; x < 28; x++) {{
    if (skinnyRes.tensor[y * 28 + x] > 0.05) {{
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }}
  }}
}}
assert.ok((maxY - minY) > (maxX - minX) * 3, `bbox ${{maxX - minX}}x${{maxY - minY}}`);

// 7. Constant-zero map colorization produces valid opaque pixels without NaN.
const zeros = new Float32Array(16);
const zStats = computeStats(zeros, 0, 16);
assert.deepEqual(zStats, {{ min: 0, max: 0, mean: 0 }});
const rgba = new Uint8ClampedArray(16 * 4);
colorizeFeatureMap(zeros, 0, 16, 0, 0, "inferno", rgba);
for (let i = 0; i < 16; i++) {{
  assert.equal(rgba[i * 4 + 3], 255);
  assert.equal(rgba[i * 4], 0);
}}

// 8. Colormap monotonicity on grayscale and inferno.
const ramp = new Float32Array([0, 0.5, 1.0, 2.0]);
for (const cmap of ["grayscale", "viridis", "inferno"]) {{
  const out = new Uint8ClampedArray(16);
  colorizeFeatureMap(ramp, 0, 4, 0, 2.0, cmap, out);
  for (let i = 0; i < 4; i++) assert.equal(out[i * 4 + 3], 255);
  if (cmap !== "viridis") {{
    const lum = (i) => out[i * 4] + out[i * 4 + 1] + out[i * 4 + 2];
    assert.ok(lum(0) < lum(1) && lum(1) < lum(2) && lum(2) < lum(3), cmap);
  }}
}}
console.log("JS_UNIT_OK");
"""
    run = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    assert "JS_UNIT_OK" in run.stdout

