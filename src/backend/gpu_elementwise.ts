import { Tensor } from "../core/tensor.js";
import { WGSL_SOURCES } from "../kernels/wgsl/index.js";
import {
  assertPositiveInts,
  bufferBinding,
  ceilDiv,
  createU32StorageBuffer,
  createUniformBuffer,
  makePreparedOp,
  type GpuOpContext,
  type PreparedGpuOp,
} from "./gpu_ops_common.js";

export type ElementwiseBinaryOp = "add" | "mul";
export type ActivationOp = "gelu" | "silu" | "relu";

function rowMajorStrides(shape: readonly number[]): number[] {
  const strides = new Array<number>(shape.length);
  let acc = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    strides[i] = acc;
    acc *= shape[i];
  }
  return strides;
}

function alignedStrides(shape: readonly number[], outputShape: readonly number[]): number[] {
  const strides = rowMajorStrides(shape);
  const rankOffset = outputShape.length - shape.length;
  if (rankOffset < 0) throw new Error(`cannot broadcast [${shape}] to lower-rank [${outputShape}]`);
  return outputShape.map((extent, i) => {
    const srcDim = i - rankOffset;
    if (srcDim < 0) return 0;
    if (shape[srcDim] === extent) return strides[srcDim];
    if (shape[srcDim] === 1) return 0;
    throw new Error(`shape [${shape}] cannot broadcast to [${outputShape}]`);
  });
}

function broadcastMetadata(aShape: readonly number[], bShape: readonly number[]): number[] {
  const outShape = Tensor.broadcastShape(aShape, bShape);
  if (outShape.length > 4) {
    throw new Error(`GPU broadcast elementwise supports rank <= 4, got rank ${outShape.length}`);
  }
  const aAligned = alignedStrides(aShape, outShape);
  const bAligned = alignedStrides(bShape, outShape);
  const pad = 4 - outShape.length;
  const shape4 = [...new Array<number>(pad).fill(1), ...outShape];
  const a4 = [...new Array<number>(pad).fill(0), ...aAligned];
  const b4 = [...new Array<number>(pad).fill(0), ...bAligned];
  const numel = outShape.reduce((acc, d) => acc * d, 1);
  return [numel, 4, ...shape4, ...a4, ...b4, 0, 0];
}

/** Prepare broadcast elementwise addition or multiplication for contiguous inputs. */
export function prepareElementwiseBinary(
  ctx: GpuOpContext,
  a: GPUBuffer,
  b: GPUBuffer,
  out: GPUBuffer,
  aShape: readonly number[],
  bShape: readonly number[],
  op: ElementwiseBinaryOp,
): PreparedGpuOp {
  const metaValues = broadcastMetadata(aShape, bShape);
  const numel = metaValues[0];
  assertPositiveInts({ numel });
  const meta = createU32StorageBuffer(ctx.device, ctx.pool, metaValues, `elementwise_${op}:meta`);
  const pipeline = ctx.pipelines.get(WGSL_SOURCES.elementwise, op, `elementwise_${op}`);
  const bindGroup = ctx.device.createBindGroup({
    label: `elementwise_${op}:bindGroup`,
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: bufferBinding(meta) },
      { binding: 1, resource: bufferBinding(a) },
      { binding: 2, resource: bufferBinding(b) },
      { binding: 3, resource: bufferBinding(out) },
    ],
  });
  const groups = ceilDiv(numel, 256);
  return makePreparedOp(
    `elementwise_${op}`,
    [{ buffer: meta, bytes: metaValues.length * 4 }],
    (buffer) => ctx.pool.release(buffer),
    (encoder) => {
      const pass = encoder.beginComputePass({ label: `elementwise_${op}` });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(groups, 1, 1);
      pass.end();
    },
  );
}

/** Prepare a unary activation over exactly n contiguous elements. */
export function prepareActivation(
  ctx: GpuOpContext,
  input: GPUBuffer,
  out: GPUBuffer,
  numel: number,
  op: ActivationOp,
): PreparedGpuOp {
  assertPositiveInts({ numel });
  const uniforms = createUniformBuffer(ctx.device, ctx.pool, [numel, 0, 0, 0], `${op}:uniforms`);
  const pipeline = ctx.pipelines.get(WGSL_SOURCES.activations, op, `activation_${op}`);
  const bindGroup = ctx.device.createBindGroup({
    label: `activation_${op}:bindGroup`,
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: bufferBinding(uniforms) },
      { binding: 1, resource: bufferBinding(input) },
      { binding: 2, resource: bufferBinding(out) },
    ],
  });
  const groups = ceilDiv(numel, 256);
  return makePreparedOp(
    `activation_${op}`,
    [{ buffer: uniforms, bytes: 16 }],
    (buffer) => ctx.pool.release(buffer),
    (encoder) => {
      const pass = encoder.beginComputePass({ label: `activation_${op}` });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(groups, 1, 1);
      pass.end();
    },
  );
}

/** Prepare batched SwiGLU for rows of [gate(width) | up(width)]. */
export function prepareSwiglu(
  ctx: GpuOpContext,
  input: GPUBuffer,
  out: GPUBuffer,
  rows: number,
  width: number,
): PreparedGpuOp {
  assertPositiveInts({ rows, width });
  const numel = rows * width;
  const uniforms = createUniformBuffer(ctx.device, ctx.pool, [numel, width, 0, 0], "swiglu:uniforms");
  const pipeline = ctx.pipelines.get(WGSL_SOURCES.activations, "swiglu", "activation_swiglu");
  const bindGroup = ctx.device.createBindGroup({
    label: "activation_swiglu:bindGroup",
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: bufferBinding(uniforms) },
      { binding: 1, resource: bufferBinding(input) },
      { binding: 2, resource: bufferBinding(out) },
    ],
  });
  const groups = ceilDiv(numel, 256);
  return makePreparedOp(
    "activation_swiglu",
    [{ buffer: uniforms, bytes: 16 }],
    (buffer) => ctx.pool.release(buffer),
    (encoder) => {
      const pass = encoder.beginComputePass({ label: "activation_swiglu" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(groups, 1, 1);
      pass.end();
    },
  );
}
