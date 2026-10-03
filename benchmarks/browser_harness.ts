import {
  INPUT_STORAGE_USAGE,
  IO_STORAGE_USAGE,
  OUTPUT_STORAGE_USAGE,
  STORAGE_ONLY_USAGE,
  WebGPUBackend,
  prepareActivation,
  prepareAttentionNaive,
  prepareFlashAttention,
  prepareLayerNorm,
  prepareMatmul,
  prepareRmsNorm,
  prepareSoftmax,
  type ActivationOp,
  type MatmulVariant,
  type PreparedGpuOp,
} from "../src/backend/webgpu_backend.js";
import { Tensor } from "../src/core/tensor.js";
import { SHADER_NAMES, WGSL_SOURCES } from "../src/kernels/wgsl/index.js";
import { validateWGSLWithDevice } from "../src/kernels/wgsl_validator.js";
import { specializeTiledMatmul } from "../src/backend/gpu_pipelines.js";
import type { HarnessApi, ShaderValidationEntry, UsageKind } from "./harness_types.js";

interface HarnessState {
  backend: WebGPUBackend | null;
  buffers: Map<number, GPUBuffer>;
  ops: Map<number, PreparedGpuOp>;
  nextId: number;
}

const state: HarnessState = {
  backend: null,
  buffers: new Map(),
  ops: new Map(),
  nextId: 1,
};

function usageFor(kind: UsageKind): number {
  if (kind === "input") return INPUT_STORAGE_USAGE;
  if (kind === "output") return OUTPUT_STORAGE_USAGE;
  if (kind === "io") return IO_STORAGE_USAGE;
  if (kind === "storage") return STORAGE_ONLY_USAGE;
  throw new Error(`unknown buffer usage kind ${kind}`);
}

async function backend(): Promise<WebGPUBackend> {
  if (!state.backend) {
    state.backend = await WebGPUBackend.create({
      powerPreference: "high-performance",
      desiredMaxBufferBytes: 512 * 1024 * 1024,
    });
  }
  return state.backend;
}

function storeBuffer(buffer: GPUBuffer): number {
  const id = state.nextId++;
  state.buffers.set(id, buffer);
  return id;
}

function storeOp(op: PreparedGpuOp): number {
  const id = state.nextId++;
  state.ops.set(id, op);
  return id;
}

function buffer(id: number): GPUBuffer {
  const buf = state.buffers.get(id);
  if (!buf) throw new Error(`unknown buffer handle ${id}`);
  return buf;
}

function op(id: number): PreparedGpuOp {
  const operation = state.ops.get(id);
  if (!operation) throw new Error(`unknown operation handle ${id}`);
  return operation;
}

function tensor(values: number[], shape: number[]): Tensor {
  return Tensor.fromArray(values, shape);
}

function arrayOut(t: Tensor): number[] {
  return Array.from(t.data);
}

function asMatmulVariant(value: string): MatmulVariant {
  if (value === "naive" || value === "tiled" || value === "register") return value;
  throw new Error(`unknown matmul variant ${value}`);
}

function asActivation(value: string): ActivationOp {
  if (value === "gelu" || value === "silu" || value === "relu") return value;
  throw new Error(`unknown activation ${value}`);
}

async function validateOne(source: string, name: string): Promise<ShaderValidationEntry> {
  const b = await backend();
  const result = await validateWGSLWithDevice(b.device, source, name);
  return { name, valid: result.valid, errors: result.errors, warnings: result.warnings };
}

const api: HarnessApi = {
  async init() {
    const b = await backend();
    const nav = globalThis.navigator;
    return {
      adapterInfo: b.adapterInfo,
      adapterLimits: b.adapterLimits,
      deviceLimits: b.deviceLimits,
      adapterFeatures: b.adapterFeatures,
      deviceFeatures: b.deviceFeatures,
      timingMethod: b.timingMethod,
      userAgent: nav.userAgent,
      platform: nav.platform,
      hardwareConcurrency: nav.hardwareConcurrency,
    };
  },

  async validateShaders() {
    const out: ShaderValidationEntry[] = [];
    for (const name of SHADER_NAMES) out.push(await validateOne(WGSL_SOURCES[name], name));
    return out;
  },

  async validateTiledSpecializations() {
    const out: ShaderValidationEntry[] = [];
    for (const tile of [4, 8, 16]) {
      out.push(await validateOne(specializeTiledMatmul(WGSL_SOURCES.matmul_tiled, tile), `matmul_tiled_${tile}`));
    }
    return out;
  },

  async matmul(a, aShape, b, bShape, variant, tileSize) {
    const be = await backend();
    return arrayOut(await be.matmul(tensor(a, aShape), tensor(b, bShape), asMatmulVariant(variant), tileSize));
  },

  async add(a, aShape, b, bShape) {
    const be = await backend();
    return arrayOut(await be.add(tensor(a, aShape), tensor(b, bShape)));
  },

  async mul(a, aShape, b, bShape) {
    const be = await backend();
    return arrayOut(await be.mul(tensor(a, aShape), tensor(b, bShape)));
  },

  async activation(input, shape, kind) {
    const be = await backend();
    return arrayOut(await be.activation(tensor(input, shape), asActivation(kind)));
  },

  async softmax(input, shape) {
    const be = await backend();
    return arrayOut(await be.softmax(tensor(input, shape)));
  },

  async layerNorm(input, shape, gamma, beta) {
    const be = await backend();
    return arrayOut(await be.layerNorm(tensor(input, shape), tensor(gamma, [gamma.length]), tensor(beta, [beta.length])));
  },

  async rmsNorm(input, shape, gamma) {
    const be = await backend();
    return arrayOut(await be.rmsNorm(tensor(input, shape), tensor(gamma, [gamma.length])));
  },

  async attentionNaive(q, k, v, shape) {
    const be = await backend();
    return arrayOut(await be.attentionNaive(tensor(q, shape), tensor(k, shape), tensor(v, shape)));
  },

  async flashAttention(q, k, v, shape) {
    const be = await backend();
    return arrayOut(await be.flashAttention(tensor(q, shape), tensor(k, shape), tensor(v, shape)));
  },

  async batchingTest() {
    const be = await backend();
    const xb = be.uploadF32([-1, 2, -3, 4], INPUT_STORAGE_USAGE, "harness-batch:x");
    const reluOut = be.allocateF32(4, OUTPUT_STORAGE_USAGE, "harness-batch:relu");
    const siluOut = be.allocateF32(4, OUTPUT_STORAGE_USAGE, "harness-batch:silu");
    const reluOp = prepareActivation(be.context, xb, reluOut, 4, "relu");
    const siluOp = prepareActivation(be.context, xb, siluOut, 4, "silu");
    try {
      await be.executeBatched([reluOp, siluOp], "harness-batch");
      return {
        relu: Array.from(await be.readF32(reluOut, 4)),
        silu: Array.from(await be.readF32(siluOut, 4)),
      };
    } finally {
      reluOp.release();
      siluOp.release();
      be.releaseBuffer(xb);
      be.releaseBuffer(reluOut);
      be.releaseBuffer(siluOut);
    }
  },

  async poolTest() {
    const be = await backend();
    be.pool.resetStats();
    const usage = 0x0004 | 0x0008;
    const first = be.pool.acquire(123_456, usage, "harness-pool-test");
    be.pool.release(first);
    const second = be.pool.acquire(123_456, usage, "harness-pool-test");
    const sameBuffer = second === first;
    be.pool.release(second);
    const stats = be.pool.stats();
    be.pool.destroyFree();
    return { ...stats, sameBuffer };
  },

  async uploadArray(values, usage, label) {
    const be = await backend();
    return storeBuffer(be.uploadF32(values, usageFor(usage), label));
  },

  async uploadRandom(numel, seed, usage, label) {
    const be = await backend();
    const data = Tensor.randn([numel], seed).data;
    return storeBuffer(be.uploadF32(data, usageFor(usage), label));
  },

  async allocate(numel, usage, label) {
    const be = await backend();
    return storeBuffer(be.allocateF32(numel, usageFor(usage), label));
  },

  async releaseBuffer(id) {
    const be = await backend();
    be.releaseBuffer(buffer(id));
    state.buffers.delete(id);
  },

  async readBuffer(id, numel) {
    const be = await backend();
    return Array.from(await be.readF32(buffer(id), numel));
  },

  async prepareMatmul(a, b, out, m, n, k, variant, tileSize) {
    const be = await backend();
    return storeOp(prepareMatmul(be.context, buffer(a), buffer(b), buffer(out), m, n, k, asMatmulVariant(variant), tileSize));
  },

  async prepareActivation(input, out, numel, kind) {
    const be = await backend();
    return storeOp(prepareActivation(be.context, buffer(input), buffer(out), numel, asActivation(kind)));
  },

  async prepareSoftmax(input, out, rows, cols) {
    const be = await backend();
    return storeOp(prepareSoftmax(be.context, buffer(input), buffer(out), rows, cols));
  },

  async prepareLayerNorm(input, gamma, beta, out, rows, cols) {
    const be = await backend();
    return storeOp(prepareLayerNorm(be.context, buffer(input), buffer(gamma), buffer(beta), buffer(out), rows, cols));
  },

  async prepareRmsNorm(input, gamma, out, rows, cols) {
    const be = await backend();
    return storeOp(prepareRmsNorm(be.context, buffer(input), buffer(gamma), buffer(out), rows, cols));
  },

  async prepareAttention(q, k, v, out, heads, seq, dim, flash) {
    const be = await backend();
    const args = [buffer(q), buffer(k), buffer(v), buffer(out), heads, seq, dim] as const;
    return storeOp(flash ? prepareFlashAttention(be.context, ...args) : prepareAttentionNaive(be.context, ...args));
  },

  async releaseOp(id) {
    op(id).release();
    state.ops.delete(id);
  },

  async runOperation(id) {
    const be = await backend();
    be.encodeOperation(op(id));
    await be.synchronize();
  },

  async timeOperation(id, warmup, reps) {
    const be = await backend();
    return be.timeOperation(op(id), warmup, reps);
  },

  async resetPoolStats() {
    (await backend()).pool.resetStats();
  },

  async poolStats() {
    return (await backend()).pool.stats();
  },

  async destroyFreePoolBuffers() {
    (await backend()).pool.destroyFree();
  },
};

(globalThis as unknown as { __webgpuTensorHarness: HarnessApi }).__webgpuTensorHarness = api;
