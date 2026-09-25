import { Tensor } from "../../core/tensor.js";

function rowsAndCols(input: Tensor): readonly [Tensor, number, number] {
  if (input.rank < 1) throw new Error("operation expects at least rank 1");
  const x = input.contiguous();
  const cols = x.shape[x.rank - 1];
  if (cols <= 0) throw new Error("final dimension must be non-empty");
  return [x, x.numel / cols, cols] as const;
}

function assertVector(v: Tensor, cols: number, name: string): Tensor {
  const x = v.contiguous();
  if (x.numel !== cols) {
    throw new Error(`${name} must contain ${cols} elements, got ${x.numel}`);
  }
  return x;
}

/** Numerically stable row softmax over the final dimension. */
export function softmaxCPU(input: Tensor): Tensor {
  const [x, rows, cols] = rowsAndCols(input);
  const out = new Float32Array(x.numel);
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let max = -Infinity;
    for (let c = 0; c < cols; c++) max = Math.max(max, x.data[base + c]);
    let sum = 0;
    for (let c = 0; c < cols; c++) {
      const e = Math.exp(x.data[base + c] - max);
      out[base + c] = e;
      sum += e;
    }
    for (let c = 0; c < cols; c++) out[base + c] /= sum;
  }
  return Tensor.fromArray(out, x.shape);
}

/** Fused LayerNorm over the final dimension: (x-mean)/sqrt(var+eps)*gamma+beta. */
export function layerNormCPU(
  input: Tensor,
  gammaInput: Tensor,
  betaInput: Tensor,
  eps = 1e-5,
): Tensor {
  const [x, rows, cols] = rowsAndCols(input);
  const gamma = assertVector(gammaInput, cols, "gamma");
  const beta = assertVector(betaInput, cols, "beta");
  const out = new Float32Array(x.numel);
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let sum = 0;
    for (let c = 0; c < cols; c++) sum += x.data[base + c];
    const mean = sum / cols;
    let varSum = 0;
    for (let c = 0; c < cols; c++) {
      const diff = x.data[base + c] - mean;
      varSum += diff * diff;
    }
    const inv = 1 / Math.sqrt(varSum / cols + eps);
    for (let c = 0; c < cols; c++) {
      out[base + c] = (x.data[base + c] - mean) * inv * gamma.data[c] + beta.data[c];
    }
  }
  return Tensor.fromArray(out, x.shape);
}

/** RMSNorm over the final dimension: x*rsqrt(mean(x^2)+eps)*gamma. */
export function rmsNormCPU(input: Tensor, gammaInput: Tensor, eps = 1e-5): Tensor {
  const [x, rows, cols] = rowsAndCols(input);
  const gamma = assertVector(gammaInput, cols, "gamma");
  const out = new Float32Array(x.numel);
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let sq = 0;
    for (let c = 0; c < cols; c++) sq += x.data[base + c] * x.data[base + c];
    const inv = 1 / Math.sqrt(sq / cols + eps);
    for (let c = 0; c < cols; c++) out[base + c] = x.data[base + c] * inv * gamma.data[c];
  }
  return Tensor.fromArray(out, x.shape);
}
