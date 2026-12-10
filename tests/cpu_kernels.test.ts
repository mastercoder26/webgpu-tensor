import { describe, expect, it } from "vitest";
import {
  addCPU,
  attentionNaiveCPU,
  flashAttentionCPU,
  geluCPU,
  layerNormCPU,
  matmulBlockedCPU,
  matmulNaiveCPU,
  mulCPU,
  reluCPU,
  rmsNormCPU,
  siluCPU,
  softmaxCPU,
  swigluCPU,
  Tensor,
} from "../src/index.js";
import { expectCloseArrays } from "./helpers/compare.js";

function matmulReference(a: Tensor, b: Tensor): Float32Array {
  const [m, k] = a.shape;
  const n = b.shape[1];
  const out = new Float32Array(m * n);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let p = 0; p < k; p++) sum += a.data[i * k + p] * b.data[p * n + j];
      out[i * n + j] = sum;
    }
  }
  return out;
}

describe("CPU matmul kernels", () => {
  it("naive and cache-blocked matmul agree with independent reference math", () => {
    const a = Tensor.randn([5, 7], 11);
    const b = Tensor.randn([7, 3], 12);
    const expected = matmulReference(a, b);
    expectCloseArrays(matmulNaiveCPU(a, b).data, expected, 1e-5, "naive matmul");
    expectCloseArrays(matmulBlockedCPU(a, b, 3).data, expected, 1e-5, "blocked matmul");
  });
});

describe("CPU elementwise kernels", () => {
  it("broadcast add and mul follow numpy trailing-dimension rules", () => {
    const x = Tensor.fromArray([1, 2, 3, 4, 5, 6], [2, 3]);
    const row = Tensor.fromArray([10, 20, 30], [3]);
    const col = Tensor.fromArray([100, 200], [2, 1]);
    expectCloseArrays(addCPU(x, row).data, [11, 22, 33, 14, 25, 36], 0, "add row");
    expectCloseArrays(mulCPU(x, col).data, [100, 200, 300, 800, 1000, 1200], 0, "mul col");
  });

  it("activation functions match their defining equations", () => {
    const x = Tensor.fromArray([-1, 0, 0.5], [3]);
    expectCloseArrays(reluCPU(x).data, [0, 0, 0.5], 0, "relu");
    expectCloseArrays(
      siluCPU(x).data,
      [-1 / (1 + Math.exp(1)), 0, 0.5 / (1 + Math.exp(-0.5))],
      1e-7,
      "silu",
    );
    const geluDef = (v: number) => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v ** 3)));
    expectCloseArrays(geluCPU(x).data, [geluDef(-1), geluDef(0), geluDef(0.5)], 1e-7, "gelu");
  });

  it("batched SwiGLU consumes adjacent gate/up halves", () => {
    const x = Tensor.fromArray([1, 2, 3, 4, 0.5, -0.5, 2, -2], [2, 4]);
    const got = swigluCPU(x);
    expect([...got.shape]).toEqual([2, 2]);
    const silu = (v: number) => v / (1 + Math.exp(-v));
    expectCloseArrays(got.data, [silu(1) * 3, silu(2) * 4, silu(0.5) * 2, silu(-0.5) * -2], 1e-7, "swiglu");
  });
});

describe("CPU normalization kernels", () => {
  it("softmax is stable and rows sum to one", () => {
    const x = Tensor.fromArray([1000, 1001, 1002, -1000, -1001, -1002], [2, 3]);
    const y = softmaxCPU(x);
    for (let r = 0; r < 2; r++) {
      let sum = 0;
      for (let c = 0; c < 3; c++) sum += y.data[r * 3 + c];
      expect(sum).toBeCloseTo(1, 6);
    }
    expect(y.data[2]).toBeGreaterThan(y.data[1]);
  });

  it("LayerNorm and RMSNorm match row-wise definitions", () => {
    const x = Tensor.fromArray([1, 2, 4, 8, -1, 0.5], [2, 3]);
    const gamma = Tensor.fromArray([1.5, 0.5, 2], [3]);
    const beta = Tensor.fromArray([0.25, -0.5, 1], [3]);
    const ln = layerNormCPU(x, gamma, beta);
    const mean = (1 + 2 + 4) / 3;
    const variance = ((1 - mean) ** 2 + (2 - mean) ** 2 + (4 - mean) ** 2) / 3;
    const inv = 1 / Math.sqrt(variance + 1e-5);
    expectCloseArrays(
      ln.data.slice(0, 3),
      [(1 - mean) * inv * 1.5 + 0.25, (2 - mean) * inv * 0.5 - 0.5, (4 - mean) * inv * 2 + 1],
      2e-6,
      "layernorm first row",
    );
    const rms = rmsNormCPU(x, gamma);
    const rmsInv = 1 / Math.sqrt((1 + 4 + 16) / 3 + 1e-5);
    expectCloseArrays(rms.data.slice(0, 3), [1 * rmsInv * 1.5, 2 * rmsInv * 0.5, 4 * rmsInv * 2], 2e-6, "rmsnorm");
  });
});

describe("CPU attention kernels", () => {
  it("naive attention matches direct scaled dot-product attention", () => {
    const q = Tensor.fromArray([1, 0, 0, 1], [1, 2, 2]);
    const k = Tensor.fromArray([1, 0, 0, 1], [1, 2, 2]);
    const v = Tensor.fromArray([2, 4, 6, 8], [1, 2, 2]);
    const got = attentionNaiveCPU(q, k, v);
    const scale = 1 / Math.sqrt(2);
    const scores = [1 * scale, 0, 0, 1 * scale];
    const p00 = Math.exp(scores[0]) / (Math.exp(scores[0]) + Math.exp(scores[1]));
    const p11 = Math.exp(scores[3]) / (Math.exp(scores[2]) + Math.exp(scores[3]));
    expectCloseArrays(
      got.data,
      [p00 * 2 + (1 - p00) * 6, p00 * 4 + (1 - p00) * 8, (1 - p11) * 2 + p11 * 6, (1 - p11) * 4 + p11 * 8],
      1e-6,
      "direct attention",
    );
  });

  it("flash online-softmax attention agrees with the naive three-pass result", () => {
    const q = Tensor.randn([2, 19, 32], 31);
    const k = Tensor.randn([2, 19, 32], 32);
    const v = Tensor.randn([2, 19, 32], 33);
    const naive = attentionNaiveCPU(q, k, v);
    const flash = flashAttentionCPU(q, k, v, 5);
    expectCloseArrays(flash.data, naive.data, 2e-5, "flash vs naive cpu");
  });
});
