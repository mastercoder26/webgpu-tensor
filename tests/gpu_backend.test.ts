import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { BrowserGpuSession } from "../benchmarks/browser_session.js";
import {
  attentionNaiveCPU,
  geluCPU,
  layerNormCPU,
  matmulBlockedCPU,
  reluCPU,
  rmsNormCPU,
  siluCPU,
  softmaxCPU,
  Tensor,
} from "../src/index.js";
import { expectCloseArrays } from "./helpers/compare.js";
import { createTestBrowserSession } from "./helpers/gpu.js";

let session: BrowserGpuSession;

function values(t: Tensor): number[] {
  return Array.from(t.data);
}

function shape(t: Tensor): number[] {
  return [...t.shape];
}

beforeAll(async () => {
  session = await createTestBrowserSession();
}, 60_000);

afterAll(async () => {
  const stats = await session.call("poolStats");
  expect(stats.outstanding).toBe(0);
  await session.close();
});

describe("real WebGPU adapter and shader compilation", () => {
  it("uses a non-fallback Apple Metal adapter in Chromium", () => {
    expect(session.init.adapterInfo.isFallbackAdapter).toBe(false);
    expect(String(session.init.adapterInfo.vendor)).toMatch(/apple/i);
    expect(String(session.init.adapterInfo.architecture)).toMatch(/metal/i);
    expect(session.init.deviceLimits.maxComputeWorkgroupStorageSize).toBeGreaterThanOrEqual(16384);
    expect(session.init.userAgent).toMatch(/Chrome/i);
  });

  it("compiles every WGSL kernel with the real WebGPU implementation", async () => {
    const results = await session.call("validateShaders");
    for (const result of results) {
      expect(result.errors, `${result.name}: ${result.errors.join("\n")}`).toEqual([]);
      expect(result.valid).toBe(true);
    }
  });

  it("compiles autotuned tiled matmul specializations", async () => {
    const results = await session.call("validateTiledSpecializations");
    expect(results.map((r) => r.name)).toEqual(["matmul_tiled_4", "matmul_tiled_8", "matmul_tiled_16"]);
    for (const result of results) expect(result.valid, result.errors.join("\n")).toBe(true);
  });
});

describe("GPU kernels agree with CPU references", () => {
  it("matmul naive/tiled/register agree on non-multiple edges", async () => {
    const a = Tensor.randn([33, 17], 101);
    const b = Tensor.randn([17, 29], 102);
    const expected = matmulBlockedCPU(a, b, 8);
    for (const variant of ["naive", "tiled", "register"] as const) {
      const got = await session.call("matmul", values(a), shape(a), values(b), shape(b), variant, 8);
      expectCloseArrays(got, expected.data, 2e-4, `matmul ${variant}`);
    }
  });

  it("broadcast add and mul agree with CPU broadcasting", async () => {
    const x = Tensor.fromArray([1, 2, 3, 4, 5, 6], [2, 3]);
    const row = Tensor.fromArray([10, 20, 30], [3]);
    const col = Tensor.fromArray([100, 200], [2, 1]);
    const added = await session.call("add", values(x), shape(x), values(row), shape(row));
    expectCloseArrays(added, [11, 22, 33, 14, 25, 36], 0, "gpu broadcast add");
    const multiplied = await session.call("mul", values(x), shape(x), values(col), shape(col));
    expectCloseArrays(multiplied, [100, 200, 300, 800, 1000, 1200], 0, "gpu broadcast mul");
  });

  it("GELU, SiLU and ReLU agree with CPU elementwise references", async () => {
    const x = Tensor.randn([517], 103);
    expectCloseArrays(await session.call("activation", values(x), shape(x), "gelu"), geluCPU(x).data, 2e-5, "gpu gelu");
    expectCloseArrays(await session.call("activation", values(x), shape(x), "silu"), siluCPU(x).data, 2e-5, "gpu silu");
    expectCloseArrays(await session.call("activation", values(x), shape(x), "relu"), reluCPU(x).data, 0, "gpu relu");
  });

  it("softmax, LayerNorm and RMSNorm agree for rows larger than one warp", async () => {
    const x = Tensor.randn([7, 103], 104);
    const gamma = Tensor.randn([103], 105);
    const beta = Tensor.randn([103], 106);
    expectCloseArrays(await session.call("softmax", values(x), shape(x)), softmaxCPU(x).data, 2e-5, "gpu softmax");
    expectCloseArrays(
      await session.call("layerNorm", values(x), shape(x), values(gamma), values(beta)),
      layerNormCPU(x, gamma, beta).data,
      3e-4,
      "gpu layernorm",
    );
    expectCloseArrays(
      await session.call("rmsNorm", values(x), shape(x), values(gamma)),
      rmsNormCPU(x, gamma).data,
      2e-4,
      "gpu rmsnorm",
    );
  });

  it("naive and flash attention agree with the CPU reference at non-tile sequence length", async () => {
    const q = Tensor.randn([2, 19, 32], 111);
    const k = Tensor.randn([2, 19, 32], 112);
    const v = Tensor.randn([2, 19, 32], 113);
    const expected = attentionNaiveCPU(q, k, v);
    const naive = await session.call("attentionNaive", values(q), values(k), values(v), shape(q));
    const flash = await session.call("flashAttention", values(q), values(k), values(v), shape(q));
    expectCloseArrays(naive, expected.data, 4e-4, "gpu naive attention");
    expectCloseArrays(flash, expected.data, 4e-4, "gpu flash attention");
  });
});

describe("GPU command batching and memory pool", () => {
  it("encodes multiple kernels into one command-buffer submission", async () => {
    const got = await session.call("batchingTest");
    expectCloseArrays(got.relu, [0, 2, 0, 4], 0, "batched relu");
    expectCloseArrays(
      got.silu,
      [-1 / (1 + Math.exp(1)), 2 / (1 + Math.exp(-2)), -3 / (1 + Math.exp(3)), 4 / (1 + Math.exp(-4))],
      2e-6,
      "batched silu",
    );
  });

  it("reuses GPU buffer buckets and reports correct live/peak bytes", async () => {
    const stats = await session.call("poolTest");
    expect(stats.sameBuffer).toBe(true);
    expect(stats.hits).toBe(1);
    expect(stats.misses).toBe(1);
    expect(stats.hitRate).toBeCloseTo(0.5);
    expect(stats.peakBytes).toBe(131_072);
    expect(stats.currentBytes).toBe(0);
  });
});
