import type { BrowserGpuSession } from "./browser_session.js";
import type { SerializableGpuTiming } from "./harness_types.js";

export interface GpuMeasurement {
  readonly timing: SerializableGpuTiming;
  readonly gflops?: number;
}

export interface MatmulSizeMeasurements {
  readonly n: number;
  readonly variants: Record<string, GpuMeasurement>;
}

async function releaseBuffers(session: BrowserGpuSession, ids: readonly number[]): Promise<void> {
  for (const id of ids) await session.call("releaseBuffer", id);
}

function measured(timing: SerializableGpuTiming, flops?: number): GpuMeasurement {
  return flops === undefined ? { timing } : { timing, gflops: flops / (timing.medianMs * 1e6) };
}

/** Measure all matmul variants at one square size while sharing the same input buffers. */
export async function measureGpuMatmulSize(
  session: BrowserGpuSession,
  n: number,
  warmup: number,
  reps: number,
  variants: readonly ("naive" | "tiled" | "register")[] = ["naive", "tiled", "register"],
): Promise<MatmulSizeMeasurements> {
  const a = await session.call("uploadRandom", n * n, 30_000 + n, "input", `matmul_${n}:a`);
  const b = await session.call("uploadRandom", n * n, 31_000 + n, "input", `matmul_${n}:b`);
  const out = await session.call("allocate", n * n, "output", `matmul_${n}:out`);
  try {
    const entries: [string, GpuMeasurement][] = [];
    for (const variant of variants) {
      const op = await session.call("prepareMatmul", a, b, out, n, n, n, variant, 16);
      try {
        const timing = await session.call("timeOperation", op, warmup, reps);
        entries.push([variant, measured(timing, 2 * n ** 3)]);
      } finally {
        await session.call("releaseOp", op);
      }
    }
    return { n, variants: Object.fromEntries(entries) };
  } finally {
    await releaseBuffers(session, [a, b, out]);
  }
}

/** Measure one tiled-matmul tile-size specialization at one matrix size. */
export async function measureGpuTiledMatmul(
  session: BrowserGpuSession,
  n: number,
  tileSize: number,
  warmup: number,
  reps: number,
): Promise<GpuMeasurement> {
  const a = await session.call("uploadRandom", n * n, 32_000 + n, "input", `sweep_${n}:a`);
  const b = await session.call("uploadRandom", n * n, 33_000 + n, "input", `sweep_${n}:b`);
  const out = await session.call("allocate", n * n, "output", `sweep_${n}:out`);
  try {
    const op = await session.call("prepareMatmul", a, b, out, n, n, n, "tiled", tileSize);
    try {
      return measured(await session.call("timeOperation", op, warmup, reps), 2 * n ** 3);
    } finally {
      await session.call("releaseOp", op);
    }
  } finally {
    await releaseBuffers(session, [a, b, out]);
  }
}

/** Measure a unary GPU activation over numel contiguous elements. */
export async function measureGpuActivation(
  session: BrowserGpuSession,
  kind: "gelu" | "silu" | "relu",
  numel: number,
  warmup: number,
  reps: number,
): Promise<GpuMeasurement> {
  const input = await session.call("uploadRandom", numel, 34_000 + numel, "input", `${kind}:input`);
  const out = await session.call("allocate", numel, "output", `${kind}:out`);
  try {
    const op = await session.call("prepareActivation", input, out, numel, kind);
    try {
      return measured(await session.call("timeOperation", op, warmup, reps));
    } finally {
      await session.call("releaseOp", op);
    }
  } finally {
    await releaseBuffers(session, [input, out]);
  }
}

/** Measure softmax/LayerNorm/RMSNorm for a [rows,cols] matrix. */
export async function measureGpuRowwise(
  session: BrowserGpuSession,
  kind: "softmax" | "layernorm" | "rmsnorm",
  rows: number,
  cols: number,
  warmup: number,
  reps: number,
): Promise<GpuMeasurement> {
  const numel = rows * cols;
  const input = await session.call("uploadRandom", numel, 35_000 + rows + cols, "input", `${kind}:input`);
  const gamma = await session.call("uploadRandom", cols, 36_000 + cols, "input", `${kind}:gamma`);
  const beta = await session.call("uploadRandom", cols, 37_000 + cols, "input", `${kind}:beta`);
  const out = await session.call("allocate", numel, "output", `${kind}:out`);
  try {
    let op: number;
    if (kind === "softmax") op = await session.call("prepareSoftmax", input, out, rows, cols);
    else if (kind === "layernorm") op = await session.call("prepareLayerNorm", input, gamma, beta, out, rows, cols);
    else op = await session.call("prepareRmsNorm", input, gamma, out, rows, cols);
    try {
      return measured(await session.call("timeOperation", op, warmup, reps));
    } finally {
      await session.call("releaseOp", op);
    }
  } finally {
    await releaseBuffers(session, [input, gamma, beta, out]);
  }
}

/** Measure naive or flash attention at a fixed [heads,seq,dim] shape. */
export async function measureGpuAttention(
  session: BrowserGpuSession,
  heads: number,
  seq: number,
  dim: number,
  flash: boolean,
  warmup: number,
  reps: number,
): Promise<GpuMeasurement> {
  const numel = heads * seq * dim;
  const tag = flash ? "flash" : "naive";
  const q = await session.call("uploadRandom", numel, 38_000 + seq, "input", `${tag}:q`);
  const k = await session.call("uploadRandom", numel, 39_000 + seq, "input", `${tag}:k`);
  const v = await session.call("uploadRandom", numel, 40_000 + seq, "input", `${tag}:v`);
  const out = await session.call("allocate", numel, "output", `${tag}:out`);
  try {
    const op = await session.call("prepareAttention", q, k, v, out, heads, seq, dim, flash);
    try {
      return measured(await session.call("timeOperation", op, warmup, reps));
    } finally {
      await session.call("releaseOp", op);
    }
  } finally {
    await releaseBuffers(session, [q, k, v, out]);
  }
}

export interface AttentionMemoryMeasurement {
  readonly seq: number;
  readonly heads: number;
  readonly dim: number;
  readonly implementation: "naive" | "flash";
  readonly peakBytes: number;
  readonly peakMiB: number;
  readonly poolStatsAfterRelease: unknown;
}

/**
 * Measure pooled live-memory high-water mark for one complete attention op,
 * including inputs, output and implementation-owned temporaries.
 */
export async function measureGpuAttentionMemory(
  session: BrowserGpuSession,
  heads: number,
  seq: number,
  dim: number,
  flash: boolean,
): Promise<AttentionMemoryMeasurement> {
  await session.call("resetPoolStats");
  const numel = heads * seq * dim;
  const tag = flash ? "mem-flash" : "mem-naive";
  const q = await session.call("uploadRandom", numel, 41_000 + seq, "input", `${tag}:q`);
  const k = await session.call("uploadRandom", numel, 42_000 + seq, "input", `${tag}:k`);
  const v = await session.call("uploadRandom", numel, 43_000 + seq, "input", `${tag}:v`);
  const out = await session.call("allocate", numel, "output", `${tag}:out`);
  const op = await session.call("prepareAttention", q, k, v, out, heads, seq, dim, flash);
  try {
    await session.call("runOperation", op);
  } finally {
    await session.call("releaseOp", op);
    await releaseBuffers(session, [q, k, v, out]);
  }
  const stats = await session.call("poolStats");
  return {
    seq,
    heads,
    dim,
    implementation: flash ? "flash" : "naive",
    peakBytes: stats.peakBytes,
    peakMiB: stats.peakBytes / (1024 * 1024),
    poolStatsAfterRelease: stats,
  };
}
