import type { BenchmarkCoreResults } from "./metrics_types.js";

function round4(value: number): number {
  if (!Number.isFinite(value) || value === 0) return value;
  const digits = 4 - Math.floor(Math.log10(Math.abs(value))) - 1;
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function rounded(values: readonly number[]): number[] {
  return values.map(round4);
}

/** Build the exact six-panel chart contract from measured benchmark results. */
export function buildChartData(results: BenchmarkCoreResults, generatedAt: string): Record<string, unknown> {
  const matmulX = results.matmul_scaling.map((row) => Math.log2(row.n));
  const matmulSeries = [
    ["GPU naive", results.matmul_scaling.map((row) => row.gpu_naive.gflops ?? 0)],
    ["GPU tiled 16x16", results.matmul_scaling.map((row) => row.gpu_tiled.gflops ?? 0)],
    ["GPU register 4x4", results.matmul_scaling.map((row) => row.gpu_register.gflops ?? 0)],
    ["CPU cache-blocked", results.matmul_scaling.map((row) => row.cpu_blocked.gflops ?? 0)],
  ].map(([name, y]) => ({ name: name as string, x: matmulX, y: rounded(y as number[]) }));

  const attentionX = results.attention_scaling.map((row) => row.seq);
  const tileSizes = [...new Set(results.autotune.map((row) => row.tile_size))].sort((a, b) => a - b);
  const matrixSizes = [...new Set(results.autotune.map((row) => row.matrix_size))].sort((a, b) => a - b);
  const heatMatrix = tileSizes.map((tile) =>
    matrixSizes.map((n) => {
      const row = results.autotune.find((entry) => entry.tile_size === tile && entry.matrix_size === n);
      if (!row) throw new Error(`missing autotune measurement tile=${tile} n=${n}`);
      return round4(row.gflops);
    }),
  );

  return {
    project: "webgpu-tensor",
    title: "WebGPU Tensor",
    generated_at: generatedAt,
    panels: [
      {
        kind: "line",
        title: "(a) Matmul throughput vs matrix size",
        x_label: "log2(matrix dimension N)",
        y_label: "GFLOP/s",
        series: matmulSeries,
      },
      {
        kind: "bar",
        title: "(b) GPU speedup over CPU by operation",
        x_label: "Operation",
        y_label: "Speedup over CPU (x)",
        groups: results.speedups.map((row) => row.op),
        series: [{ name: "GPU / CPU", values: rounded(results.speedups.map((row) => row.speedup)) }],
      },
      {
        kind: "line",
        title: "(c) Attention latency vs sequence length",
        x_label: "Sequence length",
        y_label: "Latency (ms)",
        x_scale: "log",
        series: [
          { name: "Naive 3-pass", x: attentionX, y: rounded(results.attention_scaling.map((row) => row.naive.median_ms)) },
          { name: "Flash attention", x: attentionX, y: rounded(results.attention_scaling.map((row) => row.flash.median_ms)) },
        ],
      },
      {
        kind: "bar",
        title: "(d) Peak GPU memory: naive vs flash attention",
        x_label: "Sequence length",
        y_label: "Peak pooled memory (MiB)",
        groups: results.attention_memory.map((row) => String(row.seq)),
        series: [
          { name: "Naive 3-pass", values: rounded(results.attention_memory.map((row) => row.naive_peak_mib)) },
          { name: "Flash attention", values: rounded(results.attention_memory.map((row) => row.flash_peak_mib)) },
        ],
      },
      {
        kind: "heatmap",
        title: "(e) Tiled matmul autotune sweep",
        x_label: "Matrix size",
        y_label: "Workgroup tile size",
        x_labels: matrixSizes.map(String),
        y_labels: tileSizes.map(String),
        matrix: heatMatrix,
        value_format: ".1f",
      },
      {
        kind: "bar",
        title: "(f) Numerical error vs float64 reference",
        x_label: "Kernel",
        y_label: "Max abs error (units of 1e-7)",
        groups: results.numerical_errors.map((row) =>
          row.kernel.replace("attention_naive", "attn naive").replace("attention_flash", "attn flash").replace("matmul_tiled", "matmul"),
        ),
        series: [{ name: "GPU max abs error", values: rounded(results.numerical_errors.map((row) => row.maxAbsError * 1e7)) }],
      },
    ],
  };
}
