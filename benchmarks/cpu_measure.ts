import {
  attentionNaiveCPU,
  geluCPU,
  layerNormCPU,
  matmulBlockedCPU,
  matmulNaiveCPU,
  reluCPU,
  rmsNormCPU,
  siluCPU,
  softmaxCPU,
  Tensor,
} from "../src/index.js";

export interface CpuTiming {
  readonly samplesMs: readonly number[];
  readonly medianMs: number;
  readonly minMs: number;
  readonly maxMs: number;
  readonly reps: number;
  readonly warmup: number;
}

export function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Time a synchronous CPU kernel with a fixed median-of-reps protocol. */
export function timeCpu(fn: () => unknown, warmup: number, reps: number): CpuTiming {
  if (!Number.isInteger(reps) || reps < 10) throw new RangeError("CPU timing requires at least 10 repetitions");
  for (let i = 0; i < warmup; i++) fn();
  const samples: number[] = [];
  for (let i = 0; i < reps; i++) {
    const start = performance.now();
    const result = fn();
    samples.push(performance.now() - start);
    // Keep the result live until after the clock stops. The typed-array writes
    // are real side effects; this also prevents accidental dead-code removal.
    if (result instanceof Tensor && result.numel === 0) throw new Error("empty benchmark result");
  }
  return {
    samplesMs: Object.freeze([...samples]),
    medianMs: median(samples),
    minMs: Math.min(...samples),
    maxMs: Math.max(...samples),
    reps,
    warmup,
  };
}

function matmulInputs(n: number, seedBase: number): readonly [Tensor, Tensor] {
  return [Tensor.randn([n, n], seedBase), Tensor.randn([n, n], seedBase + 1)] as const;
}

export function measureCpuMatmul(n: number, kind: "naive" | "blocked", warmup: number, reps: number): CpuTiming & { gflops: number } {
  const [a, b] = matmulInputs(n, 10_000 + n);
  const timing = timeCpu(() => (kind === "naive" ? matmulNaiveCPU(a, b) : matmulBlockedCPU(a, b)), warmup, reps);
  return { ...timing, gflops: (2 * n ** 3) / (timing.medianMs * 1e6) };
}

export function measureCpuRowwise(
  kind: "softmax" | "layernorm" | "rmsnorm",
  rows: number,
  cols: number,
  warmup: number,
  reps: number,
): CpuTiming {
  const x = Tensor.randn([rows, cols], 20_000 + rows + cols);
  const gamma = Tensor.randn([cols], 21_000 + cols);
  const beta = Tensor.randn([cols], 22_000 + cols);
  return timeCpu(() => {
    if (kind === "softmax") return softmaxCPU(x);
    if (kind === "layernorm") return layerNormCPU(x, gamma, beta);
    return rmsNormCPU(x, gamma);
  }, warmup, reps);
}

export function measureCpuActivation(
  kind: "gelu" | "silu" | "relu",
  numel: number,
  warmup: number,
  reps: number,
): CpuTiming {
  const x = Tensor.randn([numel], 23_000 + numel);
  return timeCpu(() => {
    if (kind === "gelu") return geluCPU(x);
    if (kind === "silu") return siluCPU(x);
    return reluCPU(x);
  }, warmup, reps);
}

export function measureCpuAttention(
  heads: number,
  seq: number,
  dim: number,
  warmup: number,
  reps: number,
): CpuTiming {
  const q = Tensor.randn([heads, seq, dim], 24_000 + seq);
  const k = Tensor.randn([heads, seq, dim], 25_000 + seq);
  const v = Tensor.randn([heads, seq, dim], 26_000 + seq);
  return timeCpu(() => attentionNaiveCPU(q, k, v), warmup, reps);
}
