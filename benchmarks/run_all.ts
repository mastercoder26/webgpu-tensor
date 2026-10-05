import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import { join } from "node:path";
import { buildChartData } from "./chart_data.js";
import { BrowserGpuSession } from "./browser_session.js";
import {
  measureCpuActivation,
  measureCpuAttention,
  measureCpuMatmul,
  measureCpuRowwise,
  type CpuTiming,
} from "./cpu_measure.js";
import {
  measureGpuActivation,
  measureGpuAttention,
  measureGpuAttentionMemory,
  measureGpuMatmulSize,
  measureGpuRowwise,
  measureGpuTiledMatmul,
  type GpuMeasurement,
} from "./gpu_measure.js";
import { measureNumericalErrors } from "./numerical_error.js";
import type {
  AttentionMemoryEntry,
  AttentionScalingEntry,
  AutotuneEntry,
  MatmulScalingEntry,
  MeasuredKernel,
  SpeedupEntry,
} from "./metrics_types.js";

interface BenchConfig {
  readonly quick: boolean;
  readonly reps: number;
  readonly warmup: number;
  readonly matmulSizes: readonly number[];
  readonly attentionSeqs: readonly number[];
  readonly memorySeqs: readonly number[];
  readonly autotuneSizes: readonly number[];
  readonly autotuneTiles: readonly number[];
  readonly speedupRows: number;
  readonly speedupCols: number;
  readonly speedupMatmulN: number;
  readonly speedupAttentionSeq: number;
  readonly attentionHeads: number;
  readonly attentionDim: number;
}

const QUICK = process.argv.includes("--quick");
const CONFIG: BenchConfig = {
  quick: QUICK,
  reps: 10,
  warmup: QUICK ? 1 : 2,
  matmulSizes: QUICK ? [64, 128, 256] : [64, 128, 256, 512, 1024, 2048],
  attentionSeqs: QUICK ? [128, 256] : [128, 256, 512, 1024, 2048, 4096],
  memorySeqs: QUICK ? [128, 256] : [128, 256, 512, 1024, 2048, 4096],
  autotuneSizes: QUICK ? [256] : [256, 512, 1024, 2048],
  autotuneTiles: QUICK ? [8, 16] : [4, 8, 16],
  speedupRows: QUICK ? 512 : 4096,
  speedupCols: QUICK ? 256 : 1024,
  speedupMatmulN: QUICK ? 256 : 1024,
  speedupAttentionSeq: QUICK ? 128 : 512,
  attentionHeads: 4,
  attentionDim: 64,
};

function log(message: string): void {
  process.stdout.write(`[bench] ${message}\n`);
}

function cpuKernel(t: CpuTiming, gflops?: number): MeasuredKernel {
  return {
    median_ms: t.medianMs,
    min_ms: t.minMs,
    max_ms: t.maxMs,
    samples_ms: t.samplesMs,
    reps: t.reps,
    warmup: t.warmup,
    ...(gflops === undefined ? {} : { gflops }),
  };
}

function gpuKernel(m: GpuMeasurement): MeasuredKernel {
  return {
    median_ms: m.timing.medianMs,
    min_ms: m.timing.minMs,
    max_ms: m.timing.maxMs,
    samples_ms: m.timing.samplesMs,
    reps: m.timing.reps,
    warmup: m.timing.warmup,
    ...(m.gflops === undefined ? {} : { gflops: m.gflops }),
  };
}

function versionCommand(command: string, args: readonly string[]): string {
  try {
    return execFileSync(command, [...args], { encoding: "utf8" }).trim();
  } catch {
    return "unavailable";
  }
}

async function destroyFree(session: BrowserGpuSession): Promise<void> {
  await session.call("destroyFreePoolBuffers");
}

async function main(): Promise<void> {
  const started = performance.now();
  log(`starting ${CONFIG.quick ? "quick" : "full"} benchmark`);
  const session = await BrowserGpuSession.create();
  const matmulScaling: MatmulScalingEntry[] = [];
  const speedups: SpeedupEntry[] = [];
  const attentionScaling: AttentionScalingEntry[] = [];
  const attentionMemory: AttentionMemoryEntry[] = [];
  const autotune: AutotuneEntry[] = [];

  try {
    log("measuring numerical error against float64 references");
    const numericalErrors = await measureNumericalErrors(session);

    log("measuring matmul scaling (GPU naive/tiled/register and CPU naive/blocked)");
    for (const n of CONFIG.matmulSizes) {
      const gpu = await measureGpuMatmulSize(session, n, CONFIG.warmup, CONFIG.reps);
      // The deliberately strided naive CPU kernel is cubic and provides no
      // additional scaling information at 2048; it is measured through 1024,
      // while the stronger cache-blocked baseline is measured at every size.
      const cpuNaive = n <= 1024 ? measureCpuMatmul(n, "naive", CONFIG.warmup, CONFIG.reps) : undefined;
      const cpuBlocked = measureCpuMatmul(n, "blocked", CONFIG.warmup, CONFIG.reps);
      matmulScaling.push({
        n,
        gpu_naive: gpuKernel(gpu.variants.naive),
        gpu_tiled: gpuKernel(gpu.variants.tiled),
        gpu_register: gpuKernel(gpu.variants.register),
        ...(cpuNaive ? { cpu_naive: cpuKernel(cpuNaive, cpuNaive.gflops) } : {}),
        cpu_blocked: cpuKernel(cpuBlocked, cpuBlocked.gflops),
      });
      await destroyFree(session);
      log(`matmul N=${n} complete`);
    }

    log("measuring per-operation GPU speedups over CPU");
    const mm = matmulScaling.find((row) => row.n === CONFIG.speedupMatmulN);
    if (!mm) throw new Error(`missing matmul scaling row for speedup N=${CONFIG.speedupMatmulN}`);
    speedups.push({
      op: "matmul",
      shape: `${CONFIG.speedupMatmulN}^3`,
      cpu_variant: "cache-blocked TS",
      gpu_variant: "register-blocked WGSL",
      cpu: mm.cpu_blocked,
      gpu: mm.gpu_register,
      speedup: mm.cpu_blocked.median_ms / mm.gpu_register.median_ms,
    });

    for (const kind of ["softmax", "layernorm", "rmsnorm"] as const) {
      const cpu = measureCpuRowwise(kind, CONFIG.speedupRows, CONFIG.speedupCols, CONFIG.warmup, CONFIG.reps);
      const gpu = await measureGpuRowwise(session, kind, CONFIG.speedupRows, CONFIG.speedupCols, CONFIG.warmup, CONFIG.reps);
      await destroyFree(session);
      speedups.push({
        op: kind,
        shape: `${CONFIG.speedupRows}x${CONFIG.speedupCols}`,
        cpu_variant: "plain TS",
        gpu_variant: kind,
        cpu: cpuKernel(cpu),
        gpu: gpuKernel(gpu),
        speedup: cpu.medianMs / gpu.timing.medianMs,
      });
      log(`${kind} speedup complete`);
    }

    const cpuGelu = measureCpuActivation("gelu", CONFIG.speedupRows * CONFIG.speedupCols, CONFIG.warmup, CONFIG.reps);
    const gpuGelu = await measureGpuActivation(session, "gelu", CONFIG.speedupRows * CONFIG.speedupCols, CONFIG.warmup, CONFIG.reps);
    await destroyFree(session);
    speedups.push({
      op: "gelu",
      shape: `${CONFIG.speedupRows}x${CONFIG.speedupCols}`,
      cpu_variant: "plain TS",
      gpu_variant: "gelu WGSL",
      cpu: cpuKernel(cpuGelu),
      gpu: gpuKernel(gpuGelu),
      speedup: cpuGelu.medianMs / gpuGelu.timing.medianMs,
    });

    const cpuAttention = measureCpuAttention(CONFIG.attentionHeads, CONFIG.speedupAttentionSeq, CONFIG.attentionDim, CONFIG.warmup, CONFIG.reps);
    const gpuAttention = await measureGpuAttention(
      session,
      CONFIG.attentionHeads,
      CONFIG.speedupAttentionSeq,
      CONFIG.attentionDim,
      true,
      CONFIG.warmup,
      CONFIG.reps,
    );
    await destroyFree(session);
    speedups.push({
      op: "attention",
      shape: `H${CONFIG.attentionHeads} S${CONFIG.speedupAttentionSeq} D${CONFIG.attentionDim}`,
      cpu_variant: "naive 3-pass TS",
      gpu_variant: "flash WGSL",
      cpu: cpuKernel(cpuAttention),
      gpu: gpuKernel(gpuAttention),
      speedup: cpuAttention.medianMs / gpuAttention.timing.medianMs,
    });
    log("operation speedups complete");

    log("measuring attention latency scaling");
    for (const seq of CONFIG.attentionSeqs) {
      const naive = await measureGpuAttention(session, CONFIG.attentionHeads, seq, CONFIG.attentionDim, false, CONFIG.warmup, CONFIG.reps);
      await destroyFree(session);
      const flash = await measureGpuAttention(session, CONFIG.attentionHeads, seq, CONFIG.attentionDim, true, CONFIG.warmup, CONFIG.reps);
      await destroyFree(session);
      attentionScaling.push({
        seq,
        heads: CONFIG.attentionHeads,
        dim: CONFIG.attentionDim,
        naive: gpuKernel(naive),
        flash: gpuKernel(flash),
        flash_speedup: naive.timing.medianMs / flash.timing.medianMs,
      });
      log(`attention S=${seq} complete`);
    }

    log("measuring pooled peak memory for attention implementations");
    for (const seq of CONFIG.memorySeqs) {
      const naive = await measureGpuAttentionMemory(session, CONFIG.attentionHeads, seq, CONFIG.attentionDim, false);
      await destroyFree(session);
      const flash = await measureGpuAttentionMemory(session, CONFIG.attentionHeads, seq, CONFIG.attentionDim, true);
      await destroyFree(session);
      attentionMemory.push({
        seq,
        heads: CONFIG.attentionHeads,
        dim: CONFIG.attentionDim,
        naive_peak_bytes: naive.peakBytes,
        flash_peak_bytes: flash.peakBytes,
        naive_peak_mib: naive.peakMiB,
        flash_peak_mib: flash.peakMiB,
        memory_ratio: naive.peakBytes / flash.peakBytes,
      });
      log(`attention memory S=${seq} complete`);
    }

    log("measuring tiled matmul autotune sweep");
    for (const n of CONFIG.autotuneSizes) {
      for (const tile of CONFIG.autotuneTiles) {
        const measurement = await measureGpuTiledMatmul(session, n, tile, CONFIG.warmup, CONFIG.reps);
        autotune.push({
          matrix_size: n,
          tile_size: tile,
          median_ms: measurement.timing.medianMs,
          gflops: measurement.gflops ?? 0,
          samples_ms: measurement.timing.samplesMs,
        });
      }
      await destroyFree(session);
      log(`autotune N=${n} complete`);
    }

    const generatedAt = new Date().toISOString();
    const core = {
      matmul_scaling: matmulScaling,
      speedups,
      attention_scaling: attentionScaling,
      attention_memory: attentionMemory,
      autotune,
      numerical_errors: numericalErrors,
    };
    const pkg = JSON.parse(readFileSync(join(process.cwd(), "package.json"), "utf8")) as { devDependencies?: Record<string, string> };
    const wallSeconds = (performance.now() - started) / 1000;
    const metrics = {
      project: "webgpu-tensor",
      generated_at: generatedAt,
      quick: CONFIG.quick,
      seeds: {
        tensor_randn_base: "fixed integer seeds per input; see benchmarks/*_measure.ts",
        matmul_inputs: [30_000, 31_000],
        correctness_inputs: [50_001, 50_009],
      },
      methodology: {
        gpu_timing: session.init.timingMethod,
        cpu_timing: "performance.now() around synchronous TypeScript kernel calls",
        warmup_reps: CONFIG.warmup,
        timed_reps: CONFIG.reps,
        statistic: "median",
        inputs: "deterministic mulberry32/Box-Muller N(0,1) f32 tensors",
        machine_sharing: "Other jobs shared the machine and GPU during benchmarking; timings are noisy single-machine measurements.",
        baseline_library: "No third-party GPU tensor-library baseline is included; CPU naive and cache-blocked TypeScript baselines are measured.",
      },
      hardware: {
        cpu: os.cpus()[0]?.model ?? "unknown",
        logical_cpus: os.cpus().length,
        total_memory_bytes: os.totalmem(),
        platform: os.platform(),
        arch: os.arch(),
        os_version: os.version(),
      },
      runtime: {
        path: "Playwright Chromium headless shell on localhost (secure context), WebGPU Metal backend",
        browser_user_agent: session.init.userAgent,
        browser_platform: session.init.platform,
        browser_hardware_concurrency: session.init.hardwareConcurrency,
        adapter_info: session.init.adapterInfo,
        adapter_limits: session.init.adapterLimits,
        device_limits: session.init.deviceLimits,
        adapter_features: session.init.adapterFeatures,
        device_features: session.init.deviceFeatures,
      },
      versions: {
        node: process.version,
        npm: versionCommand("npm", ["--version"]),
        os_kernel: os.release(),
        package_dev_dependencies: pkg.devDependencies ?? {},
      },
      wall_time_seconds: wallSeconds,
      config: CONFIG,
      ...core,
    };

    mkdirSync("results", { recursive: true });
    writeFileSync("results/metrics.json", `${JSON.stringify(metrics, null, 2)}\n`, "utf8");
    writeFileSync("results/chart_data.json", `${JSON.stringify(buildChartData(core, generatedAt), null, 2)}\n`, "utf8");
    log(`wrote results/metrics.json and results/chart_data.json in ${wallSeconds.toFixed(1)} s`);
  } finally {
    await session.close();
  }
}

await main();
