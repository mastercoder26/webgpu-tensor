import { WGSL_SOURCES } from "../kernels/wgsl/index.js";
import {
  assertPositiveInts,
  bufferBinding,
  ceilDiv,
  createUniformBuffer,
  makePreparedOp,
  STORAGE_ONLY_USAGE,
  type GpuOpContext,
  type PreparedGpuOp,
} from "./gpu_ops_common.js";
import { prepareSoftmax } from "./gpu_norm.js";

function validateAttentionDims(heads: number, seq: number, dim: number): void {
  assertPositiveInts({ heads, seq, dim });
}

/** Prepare pass 1 of naive attention: scaled QK^T into [H,S,S]. */
export function prepareAttentionScores(
  ctx: GpuOpContext,
  q: GPUBuffer,
  k: GPUBuffer,
  scores: GPUBuffer,
  heads: number,
  seq: number,
  dim: number,
): PreparedGpuOp {
  validateAttentionDims(heads, seq, dim);
  const uniforms = createUniformBuffer(ctx.device, ctx.pool, [seq, heads, dim, 0], "attention_scores:uniforms");
  const pipeline = ctx.pipelines.get(WGSL_SOURCES.attention_scores, "main", "attention_scores");
  const bindGroup = ctx.device.createBindGroup({
    label: "attention_scores:bindGroup",
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: bufferBinding(uniforms) },
      { binding: 1, resource: bufferBinding(q) },
      { binding: 2, resource: bufferBinding(k) },
      { binding: 3, resource: bufferBinding(scores) },
    ],
  });
  const xy = ceilDiv(seq, 16);
  return makePreparedOp(
    "attention_scores",
    [{ buffer: uniforms, bytes: 16 }],
    (buffer) => ctx.pool.release(buffer),
    (encoder) => {
      const pass = encoder.beginComputePass({ label: "attention_scores" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(xy, xy, heads);
      pass.end();
    },
  );
}

/** Prepare pass 3 of naive attention: probabilities times V. */
export function prepareAttentionOutput(
  ctx: GpuOpContext,
  probs: GPUBuffer,
  v: GPUBuffer,
  out: GPUBuffer,
  heads: number,
  seq: number,
  dim: number,
): PreparedGpuOp {
  validateAttentionDims(heads, seq, dim);
  const uniforms = createUniformBuffer(ctx.device, ctx.pool, [seq, heads, dim, 0], "attention_output:uniforms");
  const pipeline = ctx.pipelines.get(WGSL_SOURCES.attention_output, "main", "attention_output");
  const bindGroup = ctx.device.createBindGroup({
    label: "attention_output:bindGroup",
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: bufferBinding(uniforms) },
      { binding: 1, resource: bufferBinding(probs) },
      { binding: 2, resource: bufferBinding(v) },
      { binding: 3, resource: bufferBinding(out) },
    ],
  });
  return makePreparedOp(
    "attention_output",
    [{ buffer: uniforms, bytes: 16 }],
    (buffer) => ctx.pool.release(buffer),
    (encoder) => {
      const pass = encoder.beginComputePass({ label: "attention_output" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(ceilDiv(dim, 16), ceilDiv(seq, 4), heads);
      pass.end();
    },
  );
}

/**
 * Prepare naive three-pass attention. Scores and probabilities are operation-
 * owned temporaries and therefore contribute to peak memory accounting.
 */
export function prepareAttentionNaive(
  ctx: GpuOpContext,
  q: GPUBuffer,
  k: GPUBuffer,
  v: GPUBuffer,
  out: GPUBuffer,
  heads: number,
  seq: number,
  dim: number,
): PreparedGpuOp {
  validateAttentionDims(heads, seq, dim);
  const scoreBytes = heads * seq * seq * 4;
  const scores = ctx.pool.acquire(scoreBytes, STORAGE_ONLY_USAGE, "attention_naive:scores");
  const probs = ctx.pool.acquire(scoreBytes, STORAGE_ONLY_USAGE, "attention_naive:probs");
  const scoreOp = prepareAttentionScores(ctx, q, k, scores, heads, seq, dim);
  const softmaxOp = prepareSoftmax(ctx, scores, probs, heads * seq, seq);
  const outputOp = prepareAttentionOutput(ctx, probs, v, out, heads, seq, dim);
  const ops = [scoreOp, softmaxOp, outputOp];
  let released = false;
  const ownedBytes = scoreBytes + scoreBytes + ops.reduce((sum, op) => sum + op.ownedBytes, 0);
  return {
    label: "attention_naive",
    ownedBytes,
    encode: (encoder) => {
      for (const op of ops) op.encode(encoder);
    },
    release: () => {
      if (released) return;
      released = true;
      for (const op of ops) op.release();
      ctx.pool.release(scores);
      ctx.pool.release(probs);
    },
  };
}

/** Prepare fused online-softmax flash attention. head_dim must be at most 64. */
export function prepareFlashAttention(
  ctx: GpuOpContext,
  q: GPUBuffer,
  k: GPUBuffer,
  v: GPUBuffer,
  out: GPUBuffer,
  heads: number,
  seq: number,
  dim: number,
): PreparedGpuOp {
  validateAttentionDims(heads, seq, dim);
  if (dim > 64) {
    throw new RangeError(`flash attention supports head_dim <= 64, got ${dim}`);
  }
  const uniforms = createUniformBuffer(ctx.device, ctx.pool, [seq, heads, dim, 0], "flash_attention:uniforms");
  const pipeline = ctx.pipelines.get(WGSL_SOURCES.flash_attention, "main", "flash_attention");
  const bindGroup = ctx.device.createBindGroup({
    label: "flash_attention:bindGroup",
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: bufferBinding(uniforms) },
      { binding: 1, resource: bufferBinding(q) },
      { binding: 2, resource: bufferBinding(k) },
      { binding: 3, resource: bufferBinding(v) },
      { binding: 4, resource: bufferBinding(out) },
    ],
  });
  return makePreparedOp(
    "flash_attention",
    [{ buffer: uniforms, bytes: 16 }],
    (buffer) => ctx.pool.release(buffer),
    (encoder) => {
      const pass = encoder.beginComputePass({ label: "flash_attention" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(ceilDiv(seq, 16), heads, 1);
      pass.end();
    },
  );
}
