import { GPUBufferPool } from "../core/memory.js";
import { Tensor } from "../core/tensor.js";
import { ComputePipelineCache } from "./gpu_pipelines.js";
import {
  INPUT_STORAGE_USAGE,
  OUTPUT_STORAGE_USAGE,
  READBACK_USAGE,
  type GpuOpContext,
  type PreparedGpuOp,
} from "./gpu_ops_common.js";
import type { MatmulVariant } from "./gpu_matmul.js";
import type { ActivationOp } from "./gpu_elementwise.js";
import {
  activationTensor,
  addTensor,
  attentionNaiveTensor,
  flashAttentionTensor,
  layerNormTensor,
  matmulTensor,
  mulTensor,
  rmsNormTensor,
  softmaxTensor,
  swigluTensor,
} from "./webgpu_tensor_ops.js";

export interface WebGPUBackendOptions {
  /** Optional GPU implementation injection (used by the Node Dawn bindings). */
  readonly gpu?: GPU;
  readonly powerPreference?: GPUPowerPreference;
  readonly requestTimestampQueries?: boolean;
  /** Raise storage/buffer limits to at most this many bytes when the adapter allows it. */
  readonly desiredMaxBufferBytes?: number;
}

export interface GpuTimingResult {
  readonly method: string;
  readonly warmup: number;
  readonly reps: number;
  readonly samplesMs: readonly number[];
  readonly medianMs: number;
  readonly minMs: number;
  readonly maxMs: number;
}

const TIMING_METHOD = "wall clock around GPUQueue.submit + GPUQueue.onSubmittedWorkDone";

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function adapterInfoRecord(adapter: GPUAdapter): Record<string, string | number | boolean | undefined> {
  const info = adapter.info;
  return {
    vendor: info?.vendor,
    architecture: info?.architecture,
    device: info?.device,
    description: info?.description,
    subgroupMinSize: info?.subgroupMinSize,
    subgroupMaxSize: info?.subgroupMaxSize,
    isFallbackAdapter: info?.isFallbackAdapter,
  };
}

const LIMIT_KEYS = [
  "maxBufferSize",
  "maxStorageBufferBindingSize",
  "maxComputeWorkgroupStorageSize",
  "maxComputeInvocationsPerWorkgroup",
  "maxComputeWorkgroupSizeX",
  "maxComputeWorkgroupSizeY",
  "maxComputeWorkgroupSizeZ",
  "maxComputeWorkgroupsPerDimension",
  "maxStorageBuffersPerShaderStage",
  "maxUniformBufferBindingSize",
  "maxBindGroups",
] as const;

function limitsRecord(limits: GPUSupportedLimits): Record<string, number> {
  const out: Record<string, number> = {};
  const asRecord = limits as unknown as Record<string, unknown>;
  for (const key of LIMIT_KEYS) {
    const value = asRecord[key];
    if (typeof value === "number") out[key] = value;
  }
  return out;
}

/**
 * WebGPU backend with pooled device buffers, reusable encoded kernels,
 * optional command batching, tensor convenience APIs and synchronized timing.
 */
export class WebGPUBackend {
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly pool: GPUBufferPool;
  readonly pipelines: ComputePipelineCache;
  readonly context: GpuOpContext;
  readonly adapterInfo: Record<string, string | number | boolean | undefined>;
  readonly adapterLimits: Record<string, number>;
  readonly deviceLimits: Record<string, number>;
  readonly adapterFeatures: readonly string[];
  readonly deviceFeatures: readonly string[];
  readonly timingMethod = TIMING_METHOD;

  private batchEncoder: GPUCommandEncoder | null = null;

  private constructor(adapter: GPUAdapter, device: GPUDevice) {
    this.adapter = adapter;
    this.device = device;
    this.pool = new GPUBufferPool(device);
    this.pipelines = new ComputePipelineCache(device);
    this.context = Object.freeze({ device, pool: this.pool, pipelines: this.pipelines });
    this.adapterInfo = Object.freeze(adapterInfoRecord(adapter));
    this.adapterLimits = Object.freeze(limitsRecord(adapter.limits));
    this.deviceLimits = Object.freeze(limitsRecord(device.limits));
    this.adapterFeatures = Object.freeze([...adapter.features].sort());
    this.deviceFeatures = Object.freeze([...device.features].sort());
  }

  /** Request a real GPU adapter/device, optionally with raised storage limits. */
  static async create(options: WebGPUBackendOptions = {}): Promise<WebGPUBackend> {
    const runtimeGpu = options.gpu ?? (globalThis as { navigator?: { gpu?: GPU } }).navigator?.gpu;
    if (!runtimeGpu) {
      throw new Error("WebGPU is unavailable: no navigator.gpu or injected GPU implementation");
    }
    const adapter = await runtimeGpu.requestAdapter(
      options.powerPreference ? { powerPreference: options.powerPreference } : undefined,
    );
    if (!adapter) throw new Error("WebGPU is unavailable: requestAdapter() returned null");

    const requiredFeatures: GPUFeatureName[] = [];
    if (options.requestTimestampQueries !== false && adapter.features.has("timestamp-query" as GPUFeatureName)) {
      requiredFeatures.push("timestamp-query" as GPUFeatureName);
    }
    const desired = options.desiredMaxBufferBytes ?? 512 * 1024 * 1024;
    const requiredLimits: Record<string, number> = {};
    const adapterLimits = adapter.limits as unknown as Record<string, unknown>;
    for (const key of ["maxBufferSize", "maxStorageBufferBindingSize"] as const) {
      const supported = adapterLimits[key];
      if (typeof supported === "number" && supported >= desired) requiredLimits[key] = desired;
    }

    const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    return new WebGPUBackend(adapter, device);
  }

  /** Allocate a buffer and upload a float32 view or array through the pool. */
  uploadF32(data: ArrayLike<number>, usage = INPUT_STORAGE_USAGE, label = "upload"): GPUBuffer {
    const f32 = data instanceof Float32Array ? data : Float32Array.from(data);
    const buffer = this.pool.acquire(f32.byteLength, usage, label);
    this.device.queue.writeBuffer(buffer, 0, f32);
    return buffer;
  }

  /** Allocate an uninitialized float32 device buffer through the pool. */
  allocateF32(numel: number, usage = OUTPUT_STORAGE_USAGE, label = "tensor"): GPUBuffer {
    if (!Number.isInteger(numel) || numel <= 0) throw new RangeError(`numel must be positive, got ${numel}`);
    return this.pool.acquire(numel * 4, usage, label);
  }

  releaseBuffer(buffer: GPUBuffer): void {
    this.pool.release(buffer);
  }

  /** Read exactly numel float32 values from a device buffer. */
  async readF32(buffer: GPUBuffer, numel: number): Promise<Float32Array> {
    if (this.batchEncoder) throw new Error("cannot read back while a command batch is open");
    const bytes = numel * 4;
    const staging = this.pool.acquire(bytes, READBACK_USAGE, "readback:staging");
    let mapped = false;
    try {
      const encoder = this.device.createCommandEncoder({ label: "readback" });
      encoder.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
      this.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(1, 0, bytes);
      mapped = true;
      const range = staging.getMappedRange(0, bytes);
      const copy = new Uint8Array(bytes);
      copy.set(new Uint8Array(range, 0, bytes));
      staging.unmap();
      mapped = false;
      return new Float32Array(copy.buffer, 0, numel);
    } finally {
      if (mapped) staging.unmap();
      this.pool.release(staging);
    }
  }

  /** Begin command batching; prepared operations encode without immediate submit. */
  beginBatch(label = "command-batch"): void {
    if (this.batchEncoder) throw new Error("a command batch is already open");
    this.batchEncoder = this.device.createCommandEncoder({ label });
  }

  /** Encode an operation into the open batch, or submit it immediately if no batch is open. */
  encodeOperation(op: PreparedGpuOp): void {
    if (this.batchEncoder) {
      op.encode(this.batchEncoder);
      return;
    }
    const encoder = this.device.createCommandEncoder({ label: op.label });
    op.encode(encoder);
    this.device.queue.submit([encoder.finish()]);
  }

  /** Submit the open command batch. Synchronization remains explicit. */
  submitBatch(): void {
    if (!this.batchEncoder) throw new Error("no command batch is open");
    const encoder = this.batchEncoder;
    this.batchEncoder = null;
    this.device.queue.submit([encoder.finish()]);
  }

  /** Convenience helper that batches several prepared operations in one submission. */
  async executeBatched(ops: readonly PreparedGpuOp[], label = "command-batch"): Promise<void> {
    this.beginBatch(label);
    try {
      for (const op of ops) this.encodeOperation(op);
    } finally {
      this.submitBatch();
    }
    await this.synchronize();
  }

  async synchronize(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }

  /**
   * Time repeated synchronized submissions of an already prepared operation.
   * Encoding happens before the clock starts; the clock brackets submit and
   * onSubmittedWorkDone, so small kernels include fixed queue submission cost.
   */
  async timeOperation(op: PreparedGpuOp, warmup = 2, reps = 10): Promise<GpuTimingResult> {
    if (this.batchEncoder) throw new Error("cannot time operations while a command batch is open");
    if (!Number.isInteger(reps) || reps < 10) throw new RangeError("GPU timing requires at least 10 repetitions");
    for (let i = 0; i < warmup; i++) {
      this.encodeOperation(op);
      await this.synchronize();
    }
    const samples: number[] = [];
    for (let i = 0; i < reps; i++) {
      const encoder = this.device.createCommandEncoder({ label: `${op.label}:timed` });
      op.encode(encoder);
      const commandBuffer = encoder.finish();
      const start = performance.now();
      this.device.queue.submit([commandBuffer]);
      await this.device.queue.onSubmittedWorkDone();
      samples.push(performance.now() - start);
    }
    return {
      method: TIMING_METHOD,
      warmup,
      reps,
      samplesMs: Object.freeze([...samples]),
      medianMs: median(samples),
      minMs: Math.min(...samples),
      maxMs: Math.max(...samples),
    };
  }

  /** Submit an operation, synchronize, read its output and release owned buffers. */
  async executeReadRelease(
    op: PreparedGpuOp,
    out: GPUBuffer,
    numel: number,
    owned: readonly GPUBuffer[],
  ): Promise<Float32Array> {
    if (this.batchEncoder) {
      throw new Error("tensor convenience APIs cannot read results while a command batch is open");
    }
    try {
      this.encodeOperation(op);
      await this.synchronize();
      return await this.readF32(out, numel);
    } finally {
      op.release();
      for (const buffer of owned) this.pool.release(buffer);
    }
  }

  async matmul(a: Tensor, b: Tensor, variant: MatmulVariant = "tiled", tileSize = 16): Promise<Tensor> {
    return matmulTensor(this, a, b, variant, tileSize);
  }

  async add(a: Tensor, b: Tensor): Promise<Tensor> {
    return addTensor(this, a, b);
  }

  async mul(a: Tensor, b: Tensor): Promise<Tensor> {
    return mulTensor(this, a, b);
  }

  async activation(input: Tensor, kind: ActivationOp): Promise<Tensor> {
    return activationTensor(this, input, kind);
  }

  async swiglu(input: Tensor): Promise<Tensor> {
    return swigluTensor(this, input);
  }

  async softmax(input: Tensor): Promise<Tensor> {
    return softmaxTensor(this, input);
  }

  async layerNorm(input: Tensor, gamma: Tensor, beta: Tensor): Promise<Tensor> {
    return layerNormTensor(this, input, gamma, beta);
  }

  async rmsNorm(input: Tensor, gamma: Tensor): Promise<Tensor> {
    return rmsNormTensor(this, input, gamma);
  }

  async attentionNaive(q: Tensor, k: Tensor, v: Tensor): Promise<Tensor> {
    return attentionNaiveTensor(this, q, k, v);
  }

  async flashAttention(q: Tensor, k: Tensor, v: Tensor): Promise<Tensor> {
    return flashAttentionTensor(this, q, k, v);
  }

  /** Destroy free pooled buffers and the device. Callers must release live buffers first. */
  destroy(): void {
    this.pool.destroyFree();
    this.device.destroy?.();
  }
}

export { prepareMatmul, type MatmulVariant } from "./gpu_matmul.js";
export {
  prepareActivation,
  prepareElementwiseBinary,
  prepareSwiglu,
  type ActivationOp,
  type ElementwiseBinaryOp,
} from "./gpu_elementwise.js";
export { prepareLayerNorm, prepareRmsNorm, prepareSoftmax } from "./gpu_norm.js";
export {
  prepareAttentionNaive,
  prepareAttentionOutput,
  prepareAttentionScores,
  prepareFlashAttention,
} from "./gpu_attention.js";
export {
  GPU_USAGE,
  INPUT_STORAGE_USAGE,
  IO_STORAGE_USAGE,
  OUTPUT_STORAGE_USAGE,
  READBACK_USAGE,
  STORAGE_ONLY_USAGE,
  UNIFORM_USAGE,
  type GpuOpContext,
  type PreparedGpuOp,
} from "./gpu_ops_common.js";
export * from "./webgpu_tensor_ops.js";
