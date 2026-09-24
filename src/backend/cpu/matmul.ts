import { Tensor } from "../../core/tensor.js";

function assertMatmulOperands(a: Tensor, b: Tensor): readonly [number, number, number] {
  if (a.rank !== 2 || b.rank !== 2) {
    throw new Error(`matmul expects rank-2 tensors, got ranks ${a.rank} and ${b.rank}`);
  }
  const m = a.shape[0];
  const k = a.shape[1];
  const n = b.shape[1];
  if (b.shape[0] !== k) {
    throw new Error(`matmul inner dimensions differ: [${a.shape}] x [${b.shape}]`);
  }
  return [m, n, k] as const;
}

/**
 * Naive row-major CPU SGEMM. The innermost loop walks K, deliberately leaving
 * B column accesses strided; this is the simple baseline used for comparison.
 */
export function matmulNaiveCPU(aInput: Tensor, bInput: Tensor): Tensor {
  const [m, n, k] = assertMatmulOperands(aInput, bInput);
  const a = aInput.contiguous();
  const b = bInput.contiguous();
  const out = new Float32Array(m * n);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let p = 0; p < k; p++) {
        sum += a.data[i * k + p] * b.data[p * n + j];
      }
      out[i * n + j] = sum;
    }
  }
  return Tensor.fromArray(out, [m, n]);
}

/**
 * Cache-blocked CPU SGEMM. ii/jj/kk tiling keeps the active slices cache
 * resident; the eight-column microkernel amortizes loop overhead, reuses each
 * scalar A value across eight contiguous B values, and keeps C partial sums in
 * registers while walking a K block. TypeScript cannot explicitly use SIMD,
 * but this is a genuine cache-blocked scalar baseline rather than the
 * deliberately naive strided kernel above.
 */
export function matmulBlockedCPU(
  aInput: Tensor,
  bInput: Tensor,
  blockSize = 64,
): Tensor {
  const [m, n, k] = assertMatmulOperands(aInput, bInput);
  if (!Number.isInteger(blockSize) || blockSize <= 0) {
    throw new RangeError(`blockSize must be a positive integer, got ${blockSize}`);
  }
  const a = aInput.contiguous();
  const b = bInput.contiguous();
  const out = new Float32Array(m * n);
  const ad = a.data;
  const bd = b.data;

  for (let ii = 0; ii < m; ii += blockSize) {
    const iEnd = Math.min(ii + blockSize, m);
    for (let jj = 0; jj < n; jj += blockSize) {
      const jEnd = Math.min(jj + blockSize, n);
      for (let kk = 0; kk < k; kk += blockSize) {
        const kEnd = Math.min(kk + blockSize, k);
        for (let i = ii; i < iEnd; i++) {
          const aRow = i * k;
          const outRow = i * n;
          let j = jj;

          // Eight columns per iteration. These are scalar operations, not a
          // vector intrinsic, but the contiguous B loads map well to cache
          // lines and the independent accumulators expose instruction-level
          // parallelism to the JIT and CPU.
          for (; j + 7 < jEnd; j += 8) {
            let c0 = out[outRow + j];
            let c1 = out[outRow + j + 1];
            let c2 = out[outRow + j + 2];
            let c3 = out[outRow + j + 3];
            let c4 = out[outRow + j + 4];
            let c5 = out[outRow + j + 5];
            let c6 = out[outRow + j + 6];
            let c7 = out[outRow + j + 7];
            for (let p = kk; p < kEnd; p++) {
              const av = ad[aRow + p];
              const bRow = p * n + j;
              c0 += av * bd[bRow];
              c1 += av * bd[bRow + 1];
              c2 += av * bd[bRow + 2];
              c3 += av * bd[bRow + 3];
              c4 += av * bd[bRow + 4];
              c5 += av * bd[bRow + 5];
              c6 += av * bd[bRow + 6];
              c7 += av * bd[bRow + 7];
            }
            out[outRow + j] = c0;
            out[outRow + j + 1] = c1;
            out[outRow + j + 2] = c2;
            out[outRow + j + 3] = c3;
            out[outRow + j + 4] = c4;
            out[outRow + j + 5] = c5;
            out[outRow + j + 6] = c6;
            out[outRow + j + 7] = c7;
          }

          // Generic edge columns for non-multiple-of-eight matrix widths.
          for (; j < jEnd; j++) {
            let sum = out[outRow + j];
            for (let p = kk; p < kEnd; p++) {
              sum += ad[aRow + p] * bd[p * n + j];
            }
            out[outRow + j] = sum;
          }
        }
      }
    }
  }
  return Tensor.fromArray(out, [m, n]);
}
