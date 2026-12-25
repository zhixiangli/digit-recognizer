/**
 * Pure preprocessing, softmax, and feature-map colorization helpers for DigitCNN.
 * Zero DOM dependencies so tests can run directly under Node.js.
 */

export const INPUT_SIZE = 28;
const MNIST_BOX_SIZE = 20;
const TARGET_CENTER = 13.5;

export const LAYER_SPECS = Object.freeze([
  Object.freeze({
    name: "conv1",
    label: "Conv 1",
    channels: 16,
    height: 26,
    width: 26,
    detail: "Conv2d(1 -> 16, 3x3) + ReLU",
  }),
  Object.freeze({
    name: "conv2",
    label: "Conv 2",
    channels: 16,
    height: 24,
    width: 24,
    detail: "Conv2d(16 -> 16, 3x3) + ReLU",
  }),
  Object.freeze({
    name: "conv3",
    label: "Conv 3",
    channels: 32,
    height: 10,
    width: 10,
    detail: "Conv2d(16 -> 32, 3x3) + ReLU",
  }),
  Object.freeze({
    name: "conv4",
    label: "Conv 4",
    channels: 32,
    height: 8,
    width: 8,
    detail: "Conv2d(32 -> 32, 3x3) + ReLU",
  }),
]);

/**
 * Numerically stable softmax returning float32 probabilities summing to 1.
 */
export function softmax(logits) {
  const n = logits.length;
  const probs = new Float32Array(n);
  if (n === 0) return probs;

  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }

  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] - maxVal);
    probs[i] = e;
    sum += e;
  }

  const inv = sum > 0 ? 1 / sum : 1 / n;
  for (let i = 0; i < n; i++) {
    probs[i] *= inv;
  }
  return probs;
}

/**
 * Extract normalized grayscale [0, 1] from an RGBA pixel buffer (premultiplied by alpha).
 */
function rgbaToGray(rgba, width, height) {
  const gray = new Float32Array(width * height);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    const alpha = rgba[p + 3] / 255;
    if (alpha === 0) continue;
    const lum =
      (0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]) / 255;
    gray[i] = lum * alpha;
  }
  return gray;
}

/**
 * Box-filter (area-average) resample a sub-rectangle of `src` into `(dstW, dstH)`.
 */
function areaResample(src, srcW, srcH, sx0, sy0, sw, sh, dstW, dstH) {
  const dst = new Float32Array(dstW * dstH);
  if (dstW <= 0 || dstH <= 0 || sw <= 0 || sh <= 0) return dst;

  const scaleX = sw / dstW;
  const scaleY = sh / dstH;

  for (let dy = 0; dy < dstH; dy++) {
    const yStart = sy0 + dy * scaleY;
    const yEnd = Math.min(srcH, yStart + scaleY);
    const iy0 = Math.max(0, Math.floor(yStart));
    const iy1 = Math.min(srcH - 1, Math.ceil(yEnd) - 1);

    for (let dx = 0; dx < dstW; dx++) {
      const xStart = sx0 + dx * scaleX;
      const xEnd = Math.min(srcW, xStart + scaleX);
      const ix0 = Math.max(0, Math.floor(xStart));
      const ix1 = Math.min(srcW - 1, Math.ceil(xEnd) - 1);

      let acc = 0;
      let weight = 0;
      for (let sy = iy0; sy <= iy1; sy++) {
        const wy = Math.min(sy + 1, yEnd) - Math.max(sy, yStart);
        if (wy <= 0) continue;
        const row = sy * srcW;
        for (let sx = ix0; sx <= ix1; sx++) {
          const wx = Math.min(sx + 1, xEnd) - Math.max(sx, xStart);
          if (wx <= 0) continue;
          const w = wx * wy;
          acc += src[row + sx] * w;
          weight += w;
        }
      }
      dst[dy * dstW + dx] = weight > 0 ? Math.min(1, Math.max(0, acc / weight)) : 0;
    }
  }
  return dst;
}

/**
 * Bilinearly shift a patch into a 28x28 canvas so its top-left maps to (offsetX, offsetY).
 */
function blitBilinear28(patch, pw, ph, offsetX, offsetY) {
  const out = new Float32Array(INPUT_SIZE * INPUT_SIZE);
  for (let y = 0; y < INPUT_SIZE; y++) {
    const py = y - offsetY;
    if (py <= -1 || py >= ph) continue;
    const y0 = Math.floor(py);
    const fy = py - y0;
    for (let x = 0; x < INPUT_SIZE; x++) {
      const px = x - offsetX;
      if (px <= -1 || px >= pw) continue;
      const x0 = Math.floor(px);
      const fx = px - x0;

      const sample = (ix, iy) =>
        ix >= 0 && ix < pw && iy >= 0 && iy < ph ? patch[iy * pw + ix] : 0;

      const v =
        sample(x0, y0) * (1 - fx) * (1 - fy) +
        sample(x0 + 1, y0) * fx * (1 - fy) +
        sample(x0, y0 + 1) * (1 - fx) * fy +
        sample(x0 + 1, y0 + 1) * fx * fy;
      out[y * INPUT_SIZE + x] = Math.min(1, Math.max(0, v));
    }
  }
  return out;
}

/**
 * Convert an RGBA drawing buffer into a 28x28 float32 tensor in [0, 1].
 * When `centerOfMass` is true, applies MNIST-style 20x20 aspect-preserving
 * bounding-box fit and center-of-mass translation inside 28x28.
 */
export function downsampleTo28x28(
  rgba,
  width,
  height,
  { centerOfMass = true, inkThreshold = 0.04 } = {}
) {
  const gray = rgbaToGray(rgba, width, height);

  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (gray[row + x] > inkThreshold) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return { tensor: new Float32Array(INPUT_SIZE * INPUT_SIZE), isEmpty: true };
  }

  if (!centerOfMass) {
    const tensor = areaResample(
      gray,
      width,
      height,
      0,
      0,
      width,
      height,
      INPUT_SIZE,
      INPUT_SIZE
    );
    return { tensor, isEmpty: false };
  }

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const scale = MNIST_BOX_SIZE / Math.max(bw, bh);
  const dstW = Math.max(1, Math.round(bw * scale));
  const dstH = Math.max(1, Math.round(bh * scale));

  const patch = areaResample(gray, width, height, minX, minY, bw, bh, dstW, dstH);

  let mass = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < dstH; y++) {
    const row = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const v = patch[row + x];
      mass += v;
      sumX += x * v;
      sumY += y * v;
    }
  }

  const comX = mass > 0 ? sumX / mass : (dstW - 1) / 2;
  const comY = mass > 0 ? sumY / mass : (dstH - 1) / 2;
  const offsetX = TARGET_CENTER - comX;
  const offsetY = TARGET_CENTER - comY;

  return {
    tensor: blitBilinear28(patch, dstW, dstH, offsetX, offsetY),
    isEmpty: false,
  };
}

export function computeStats(data, offset, count) {
  if (count <= 0) return { min: 0, max: 0, mean: 0 };
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  for (let i = 0; i < count; i++) {
    const v = data[offset + i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  return { min, max, mean: sum / count };
}

function buildLut(stops) {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s = 0;
    while (s < stops.length - 2 && t > stops[s + 1][0]) s++;
    const [t0, r0, g0, b0] = stops[s];
    const [t1, r1, g1, b1] = stops[s + 1];
    const f = t1 > t0 ? (t - t0) / (t1 - t0) : 0;
    lut[i * 3] = Math.round(r0 + (r1 - r0) * f);
    lut[i * 3 + 1] = Math.round(g0 + (g1 - g0) * f);
    lut[i * 3 + 2] = Math.round(b0 + (b1 - b0) * f);
  }
  return lut;
}

const COLORMAPS = Object.freeze({
  grayscale: buildLut([
    [0.0, 0, 0, 0],
    [1.0, 255, 255, 255],
  ]),
  inferno: buildLut([
    [0.0, 0, 0, 4],
    [0.14, 27, 12, 66],
    [0.29, 74, 12, 107],
    [0.43, 120, 28, 109],
    [0.57, 165, 44, 96],
    [0.71, 207, 68, 70],
    [0.86, 244, 136, 73],
    [1.0, 252, 255, 164],
  ]),
  viridis: buildLut([
    [0.0, 68, 1, 84],
    [0.17, 68, 57, 131],
    [0.33, 49, 104, 142],
    [0.5, 33, 145, 140],
    [0.67, 53, 183, 121],
    [0.83, 144, 215, 67],
    [1.0, 253, 231, 37],
  ]),
});

/**
 * Write normalized RGBA pixels into `outRgba` for a slice of a feature-map tensor.
 */
export function colorizeFeatureMap(
  data,
  offset,
  count,
  minVal,
  maxVal,
  cmapName,
  outRgba
) {
  const lut = COLORMAPS[cmapName] ?? COLORMAPS.inferno;
  const span = maxVal - minVal;
  const invSpan = span > 1e-12 ? 255 / span : 0;

  for (let i = 0, p = 0; i < count; i++, p += 4) {
    let idx = invSpan > 0 ? Math.round((data[offset + i] - minVal) * invSpan) : 0;
    if (idx < 0) idx = 0;
    else if (idx > 255) idx = 255;
    const c = idx * 3;
    outRgba[p] = lut[c];
    outRgba[p + 1] = lut[c + 1];
    outRgba[p + 2] = lut[c + 2];
    outRgba[p + 3] = 255;
  }
}
