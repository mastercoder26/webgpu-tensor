import type { GPUBufferPool } from "../core/memory.js";
import type { ComputePipelineCache } from "./gpu_pipelines.js";

/** Shared dependencies needed to prepare GPU operations. */
export interface GpuOpContext {
  readonly device: GPUDevice;
  readonly pool: GPUBufferPool;
  readonly pipelines: ComputePipelineCache;
}

// WebGPU buffer usage bits are stable constants in the WebGPU specification.
// Numeric constants let this module load before a runtime installs GPUBufferUsage.
export const GPU_USAGE = {
  mapRead: 0x0001,
  copySrc: 0x0004,
  copyDst: 0x0008,
  uniform: 0x0040,
  storage: 0x0080,
} as const;

export const INPUT_STORAGE_USAGE = GPU_USAGE.storage | GPU_USAGE.copyDst;
export const OUTPUT_STORAGE_USAGE = GPU_USAGE.storage | GPU_USAGE.copySrc;
export const IO_STORAGE_USAGE = INPUT_STORAGE_USAGE | GPU_USAGE.copySrc;
export const UNIFORM_USAGE = GPU_USAGE.uniform | GPU_USAGE.copyDst;
export const STORAGE_ONLY_USAGE = GPU_USAGE.storage;
export const READBACK_USAGE = GPU_USAGE.mapRead | GPU_USAGE.copyDst;

/** A reusable encoded operation. release() returns only op-owned temporaries. */
export interface PreparedGpuOp {
  readonly label: string;
  readonly ownedBytes: number;
  encode(encoder: GPUCommandEncoder): void;
  release(): void;
}

export function ceilDiv(n: number, divisor: number): number {
  return Math.ceil(n / divisor);
}

export function assertPositiveInts(values: Record<string, number>): void {
  for (const [name, value] of Object.entries(values)) {
    if (!Number.isInteger(value) || value <= 0) {
      throw new RangeError(`${name} must be a positive integer, got ${value}`);
    }
  }
}

/** Create an idempotently released operation object from pooled resources. */
export function makePreparedOp(
  label: string,
  resources: readonly { buffer: GPUBuffer; bytes: number }[],
  releaseResource: (buffer: GPUBuffer) => void,
  encode: (encoder: GPUCommandEncoder) => void,
): PreparedGpuOp {
  let released = false;
  const ownedBytes = resources.reduce((sum, r) => sum + r.bytes, 0);
  return {
    label,
    ownedBytes,
    encode,
    release: () => {
      if (released) return;
      released = true;
      for (const resource of resources) releaseResource(resource.buffer);
    },
  };
}

/** Allocate and populate a small uniform buffer through the pool. */
export function createUniformBuffer(
  device: GPUDevice,
  pool: GPUBufferPool,
  values: readonly number[],
  label: string,
): GPUBuffer {
  const byteLength = Math.max(16, Math.ceil((values.length * 4) / 16) * 16);
  const buffer = pool.acquire(byteLength, UNIFORM_USAGE, label);
  const data = new Uint32Array(byteLength / 4);
  data.set(values);
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

/** Allocate and populate a u32 storage metadata buffer through the pool. */
export function createU32StorageBuffer(
  device: GPUDevice,
  pool: GPUBufferPool,
  values: readonly number[],
  label: string,
): GPUBuffer {
  const byteLength = Math.max(16, Math.ceil((values.length * 4) / 16) * 16);
  const buffer = pool.acquire(byteLength, GPU_USAGE.storage | GPU_USAGE.copyDst, label);
  const data = new Uint32Array(byteLength / 4);
  data.set(values);
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

export function bufferBinding(buffer: GPUBuffer): GPUBindGroupEntry["resource"] {
  return { buffer };
}
