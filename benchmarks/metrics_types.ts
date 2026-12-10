import type { NumericalErrorMeasurement } from "./numerical_error.js";

export interface MeasuredKernel {
  readonly median_ms: number;
  readonly min_ms: number;
  readonly max_ms: number;
  readonly samples_ms: readonly number[];
  readonly reps: number;
  readonly warmup: number;
  readonly gflops?: number;
}

export interface MatmulScalingEntry {
  readonly n: number;
  readonly gpu_naive: MeasuredKernel;
  readonly gpu_tiled: MeasuredKernel;
  readonly gpu_register: MeasuredKernel;
  readonly cpu_naive?: MeasuredKernel;
  readonly cpu_blocked: MeasuredKernel;
}

export interface SpeedupEntry {
  readonly op: string;
  readonly shape: string;
  readonly cpu_variant: string;
  readonly gpu_variant: string;
  readonly cpu: MeasuredKernel;
  readonly gpu: MeasuredKernel;
  readonly speedup: number;
}

export interface AttentionScalingEntry {
  readonly seq: number;
  readonly heads: number;
  readonly dim: number;
  readonly naive: MeasuredKernel;
  readonly flash: MeasuredKernel;
  readonly flash_speedup: number;
}

export interface AttentionMemoryEntry {
  readonly seq: number;
  readonly heads: number;
  readonly dim: number;
  readonly naive_peak_bytes: number;
  readonly flash_peak_bytes: number;
  readonly naive_peak_mib: number;
  readonly flash_peak_mib: number;
  readonly memory_ratio: number;
}

export interface AutotuneEntry {
  readonly matrix_size: number;
  readonly tile_size: number;
  readonly median_ms: number;
  readonly gflops: number;
  readonly samples_ms: readonly number[];
}

export interface BenchmarkCoreResults {
  readonly matmul_scaling: readonly MatmulScalingEntry[];
  readonly speedups: readonly SpeedupEntry[];
  readonly attention_scaling: readonly AttentionScalingEntry[];
  readonly attention_memory: readonly AttentionMemoryEntry[];
  readonly autotune: readonly AutotuneEntry[];
  readonly numerical_errors: readonly NumericalErrorMeasurement[];
}
