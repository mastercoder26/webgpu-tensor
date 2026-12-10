import { WGSL_SOURCES } from "../kernels/wgsl/index.js";
import {
  assertPositiveInts,
  bufferBinding,
  createUniformBuffer,
  makePreparedOp,
  type GpuOpContext,
  type PreparedGpuOp,
} from "./gpu_ops_common.js";

function makeRowwiseOp(
  ctx: GpuOpContext,
  label: string,
  source: string,
  buffers: readonly GPUBuffer[],
  rows: number,
  cols: number,
): PreparedGpuOp {
  assertPositiveInts({ rows, cols });
  const uniforms = createUniformBuffer(ctx.device, ctx.pool, [rows, cols, 0, 0], `${label}:uniforms`);
  const pipeline = ctx.pipelines.get(source, "main", label);
  const entries = [
    { binding: 0, resource: bufferBinding(uniforms) },
    ...buffers.map((buffer, index) => ({ binding: index + 1, resource: bufferBinding(buffer) })),
  ];
  const bindGroup = ctx.device.createBindGroup({
    label: `${label}:bindGroup`,
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });
  return makePreparedOp(
    label,
    [{ buffer: uniforms, bytes: 16 }],
    (buffer) => ctx.pool.release(buffer),
    (encoder) => {
      const pass = encoder.beginComputePass({ label });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(rows, 1, 1);
      pass.end();
    },
  );
}

/** Prepare numerically stable row softmax for a [rows,cols] contiguous matrix. */
export function prepareSoftmax(
  ctx: GpuOpContext,
  input: GPUBuffer,
  out: GPUBuffer,
  rows: number,
  cols: number,
): PreparedGpuOp {
  return makeRowwiseOp(ctx, "softmax", WGSL_SOURCES.softmax, [input, out], rows, cols);
}

/** Prepare row LayerNorm with per-column gamma and beta. */
export function prepareLayerNorm(
  ctx: GpuOpContext,
  input: GPUBuffer,
  gamma: GPUBuffer,
  beta: GPUBuffer,
  out: GPUBuffer,
  rows: number,
  cols: number,
): PreparedGpuOp {
  return makeRowwiseOp(ctx, "layernorm", WGSL_SOURCES.layernorm, [input, gamma, beta, out], rows, cols);
}

/** Prepare row RMSNorm with per-column gamma. */
export function prepareRmsNorm(
  ctx: GpuOpContext,
  input: GPUBuffer,
  gamma: GPUBuffer,
  out: GPUBuffer,
  rows: number,
  cols: number,
): PreparedGpuOp {
  return makeRowwiseOp(ctx, "rmsnorm", WGSL_SOURCES.rmsnorm, [input, gamma, out], rows, cols);
}
