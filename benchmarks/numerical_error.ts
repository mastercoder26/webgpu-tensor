import { Tensor } from "../src/index.js";
import type { BrowserGpuSession } from "./browser_session.js";

export interface NumericalErrorMeasurement {
  readonly kernel: string;
  readonly configuration: string;
  readonly maxAbsError: number;
  readonly reference: "float64 TypeScript";
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) throw new Error(`length mismatch ${a.length} vs ${b.length}`);
  let max = 0;
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
  return max;
}

function values(t: Tensor): number[] {
  return Array.from(t.data);
}

function matmulF64(a: ArrayLike<number>, b: ArrayLike<number>, m: number, n: number, k: number): number[] {
  const out = new Array<number>(m * n).fill(0);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let p = 0; p < k; p++) sum += a[i * k + p] * b[p * n + j];
      out[i * n + j] = sum;
    }
  }
  return out;
}

function softmaxF64(x: ArrayLike<number>, rows: number, cols: number): number[] {
  const out = new Array<number>(x.length).fill(0);
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let max = -Infinity;
    for (let c = 0; c < cols; c++) max = Math.max(max, x[base + c]);
    let sum = 0;
    for (let c = 0; c < cols; c++) {
      const e = Math.exp(x[base + c] - max);
      out[base + c] = e;
      sum += e;
    }
    for (let c = 0; c < cols; c++) out[base + c] /= sum;
  }
  return out;
}

function layerNormF64(
  x: ArrayLike<number>,
  gamma: ArrayLike<number>,
  beta: ArrayLike<number>,
  rows: number,
  cols: number,
  eps = 1e-5,
): number[] {
  const out = new Array<number>(x.length).fill(0);
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let sum = 0;
    for (let c = 0; c < cols; c++) sum += x[base + c];
    const mean = sum / cols;
    let varSum = 0;
    for (let c = 0; c < cols; c++) varSum += (x[base + c] - mean) ** 2;
    const inv = 1 / Math.sqrt(varSum / cols + eps);
    for (let c = 0; c < cols; c++) out[base + c] = (x[base + c] - mean) * inv * gamma[c] + beta[c];
  }
  return out;
}

function rmsNormF64(x: ArrayLike<number>, gamma: ArrayLike<number>, rows: number, cols: number, eps = 1e-5): number[] {
  const out = new Array<number>(x.length).fill(0);
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let sq = 0;
    for (let c = 0; c < cols; c++) sq += x[base + c] ** 2;
    const inv = 1 / Math.sqrt(sq / cols + eps);
    for (let c = 0; c < cols; c++) out[base + c] = x[base + c] * inv * gamma[c];
  }
  return out;
}

function geluF64(x: ArrayLike<number>): number[] {
  const c = Math.sqrt(2 / Math.PI);
  return Array.from(x, (v) => 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v ** 3))));
}

function attentionF64(
  q: ArrayLike<number>,
  k: ArrayLike<number>,
  v: ArrayLike<number>,
  heads: number,
  seq: number,
  dim: number,
): number[] {
  const out = new Array<number>(q.length).fill(0);
  const scale = 1 / Math.sqrt(dim);
  for (let h = 0; h < heads; h++) {
    for (let i = 0; i < seq; i++) {
      const qBase = (h * seq + i) * dim;
      const scores = new Array<number>(seq);
      let max = -Infinity;
      for (let j = 0; j < seq; j++) {
        const kBase = (h * seq + j) * dim;
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += q[qBase + d] * k[kBase + d];
        scores[j] = dot * scale;
        max = Math.max(max, scores[j]);
      }
      let sum = 0;
      for (let j = 0; j < seq; j++) {
        scores[j] = Math.exp(scores[j] - max);
        sum += scores[j];
      }
      for (let j = 0; j < seq; j++) scores[j] /= sum;
      const oBase = (h * seq + i) * dim;
      for (let d = 0; d < dim; d++) {
        let acc = 0;
        for (let j = 0; j < seq; j++) acc += scores[j] * v[(h * seq + j) * dim + d];
        out[oBase + d] = acc;
      }
    }
  }
  return out;
}

/** Run small GPU kernels and compare every output element with a float64 reference. */
export async function measureNumericalErrors(session: BrowserGpuSession): Promise<NumericalErrorMeasurement[]> {
  const results: NumericalErrorMeasurement[] = [];
  const push = (kernel: string, configuration: string, actual: ArrayLike<number>, expected: ArrayLike<number>) => {
    results.push({
      kernel,
      configuration,
      maxAbsError: maxAbsDiff(actual, expected),
      reference: "float64 TypeScript",
    });
  };

  const a = Tensor.randn([33, 17], 50_001);
  const b = Tensor.randn([17, 29], 50_002);
  const gpuMm = await session.call("matmul", values(a), [...a.shape], values(b), [...b.shape], "tiled", 16);
  push("matmul_tiled", "33x17 @ 17x29", gpuMm, matmulF64(a.data, b.data, 33, 29, 17));

  const rows = 7;
  const cols = 103;
  const x = Tensor.randn([rows, cols], 50_003);
  const gamma = Tensor.randn([cols], 50_004);
  const beta = Tensor.randn([cols], 50_005);
  const gpuSoftmax = await session.call("softmax", values(x), [...x.shape]);
  push("softmax", "7x103 rows", gpuSoftmax, softmaxF64(x.data, rows, cols));
  const gpuLn = await session.call("layerNorm", values(x), [...x.shape], values(gamma), values(beta));
  push("layernorm", "7x103 rows", gpuLn, layerNormF64(x.data, gamma.data, beta.data, rows, cols));
  const gpuRms = await session.call("rmsNorm", values(x), [...x.shape], values(gamma));
  push("rmsnorm", "7x103 rows", gpuRms, rmsNormF64(x.data, gamma.data, rows, cols));

  const act = Tensor.randn([1027], 50_006);
  const gpuGelu = await session.call("activation", values(act), [...act.shape], "gelu");
  push("gelu", "1027 elements", gpuGelu, geluF64(act.data));

  const heads = 2;
  const seq = 19;
  const dim = 32;
  const q = Tensor.randn([heads, seq, dim], 50_007);
  const k = Tensor.randn([heads, seq, dim], 50_008);
  const v = Tensor.randn([heads, seq, dim], 50_009);
  const expectedAttention = attentionF64(q.data, k.data, v.data, heads, seq, dim);
  const gpuNaive = await session.call("attentionNaive", values(q), values(k), values(v), [...q.shape]);
  push("attention_naive", "H2 S19 D32", gpuNaive, expectedAttention);
  const gpuFlash = await session.call("flashAttention", values(q), values(k), values(v), [...q.shape]);
  push("attention_flash", "H2 S19 D32", gpuFlash, expectedAttention);

  return results;
}
