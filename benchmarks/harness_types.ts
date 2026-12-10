import type { GpuPoolStats } from "../src/core/memory.js";

export interface SerializableGpuTiming {
  readonly method: string;
  readonly warmup: number;
  readonly reps: number;
  readonly samplesMs: readonly number[];
  readonly medianMs: number;
  readonly minMs: number;
  readonly maxMs: number;
}

export interface HarnessInitResult {
  readonly adapterInfo: Record<string, string | number | boolean | undefined>;
  readonly adapterLimits: Record<string, number>;
  readonly deviceLimits: Record<string, number>;
  readonly adapterFeatures: readonly string[];
  readonly deviceFeatures: readonly string[];
  readonly timingMethod: string;
  readonly userAgent: string;
  readonly platform: string;
  readonly hardwareConcurrency: number;
}

export interface ShaderValidationEntry {
  readonly name: string;
  readonly valid: boolean;
  readonly errors: readonly string[];
  readonly warnings: readonly string[];
}

export type UsageKind = "input" | "output" | "io" | "storage";

export interface HarnessApi {
  init(): Promise<HarnessInitResult>;
  validateShaders(): Promise<readonly ShaderValidationEntry[]>;
  validateTiledSpecializations(): Promise<readonly ShaderValidationEntry[]>;

  matmul(a: number[], aShape: number[], b: number[], bShape: number[], variant: string, tileSize: number): Promise<number[]>;
  add(a: number[], aShape: number[], b: number[], bShape: number[]): Promise<number[]>;
  mul(a: number[], aShape: number[], b: number[], bShape: number[]): Promise<number[]>;
  activation(input: number[], shape: number[], kind: string): Promise<number[]>;
  softmax(input: number[], shape: number[]): Promise<number[]>;
  layerNorm(input: number[], shape: number[], gamma: number[], beta: number[]): Promise<number[]>;
  rmsNorm(input: number[], shape: number[], gamma: number[]): Promise<number[]>;
  attentionNaive(q: number[], k: number[], v: number[], shape: number[]): Promise<number[]>;
  flashAttention(q: number[], k: number[], v: number[], shape: number[]): Promise<number[]>;
  batchingTest(): Promise<{ relu: number[]; silu: number[] }>;
  poolTest(): Promise<GpuPoolStats & { sameBuffer: boolean }>;

  uploadArray(values: number[], usage: UsageKind, label: string): Promise<number>;
  uploadRandom(numel: number, seed: number, usage: UsageKind, label: string): Promise<number>;
  allocate(numel: number, usage: UsageKind, label: string): Promise<number>;
  releaseBuffer(id: number): Promise<void>;
  readBuffer(id: number, numel: number): Promise<number[]>;

  prepareMatmul(a: number, b: number, out: number, m: number, n: number, k: number, variant: string, tileSize: number): Promise<number>;
  prepareActivation(input: number, out: number, numel: number, kind: string): Promise<number>;
  prepareSoftmax(input: number, out: number, rows: number, cols: number): Promise<number>;
  prepareLayerNorm(input: number, gamma: number, beta: number, out: number, rows: number, cols: number): Promise<number>;
  prepareRmsNorm(input: number, gamma: number, out: number, rows: number, cols: number): Promise<number>;
  prepareAttention(q: number, k: number, v: number, out: number, heads: number, seq: number, dim: number, flash: boolean): Promise<number>;
  releaseOp(id: number): Promise<void>;
  runOperation(id: number): Promise<void>;
  timeOperation(id: number, warmup: number, reps: number): Promise<SerializableGpuTiming>;

  resetPoolStats(): Promise<void>;
  poolStats(): Promise<GpuPoolStats>;
  destroyFreePoolBuffers(): Promise<void>;
}
