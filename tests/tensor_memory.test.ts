import { describe, expect, it } from "vitest";
import { BufferPool, f16BitsToF32, f32ToF16Bits, Tensor } from "../src/index.js";

describe("Tensor views", () => {
  it("packs transposed views in logical row-major order", () => {
    const t = Tensor.fromArray([0, 1, 2, 3, 4, 5], [2, 3]);
    const tr = t.transpose();
    expect([...tr.shape]).toEqual([3, 2]);
    const packed = tr.contiguous();
    expect(Array.from(packed.data)).toEqual([0, 3, 1, 4, 2, 5]);
  });

  it("creates strided slices without copying and reshapes packed data", () => {
    const t = Tensor.fromArray([0, 1, 2, 3, 4, 5], [2, 3]);
    const s = t.slice([[0, 2], [1, 3]]);
    expect([...s.shape]).toEqual([2, 2]);
    expect(Array.from(s.contiguous().data)).toEqual([1, 2, 4, 5]);
    expect([...s.reshape([4]).shape]).toEqual([4]);
  });

  it("broadcasts trailing and leading dimensions", () => {
    const v = Tensor.fromArray([10, 20, 30], [3]);
    const b = v.broadcastTo([2, 3]).contiguous();
    expect(Array.from(b.data)).toEqual([10, 20, 30, 10, 20, 30]);
    const scalarCol = Tensor.fromArray([2, 3], [2, 1]);
    expect([...Tensor.broadcastShape(scalarCol.shape, [2, 3])]).toEqual([2, 3]);
  });

  it("round-trips finite FP16 values with expected precision", () => {
    for (const x of [0, 1, -2, 0.5, 3.14159265, 2048]) {
      expect(Math.abs(f16BitsToF32(f32ToF16Bits(x)) - x)).toBeLessThanOrEqual(Math.max(1e-3, Math.abs(x) * 1e-3));
    }
  });
});

describe("BufferPool", () => {
  it("reuses size buckets and tracks current/peak live bytes", () => {
    const pool = new BufferPool();
    const first = pool.acquire(100);
    expect(pool.stats().currentBytes).toBe(128);
    pool.release(first);
    expect(pool.stats().currentBytes).toBe(0);
    const second = pool.acquire(120);
    expect(second).toBe(first);
    expect(pool.stats().hits).toBe(1);
    expect(pool.stats().hitRate).toBeCloseTo(0.5);
    expect(pool.stats().peakBytes).toBe(128);
    pool.release(second);
    pool.assertNoLeaks();
  });

  it("rejects foreign buffers and detects leaks", () => {
    const pool = new BufferPool();
    expect(() => pool.release(new ArrayBuffer(8))).toThrow(/not acquired/);
    const leaked = pool.acquire(16);
    expect(pool.leakCount()).toBe(1);
    pool.release(leaked);
    pool.assertNoLeaks();
  });
});
