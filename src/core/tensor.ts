/**
 * N-dimensional tensor with strided views, immutable ops and FP16 codecs.
 *
 * A Tensor is a lightweight view: `data` is the shared Float32Array buffer,
 * `shape`/`strides`/`offset` describe the logical element window. All
 * operations return new Tensor objects; the underlying buffer is never
 * mutated in place by tensor ops (kernels may write into owned buffers).
 */

export type Shape = readonly number[];

function rowMajorStrides(shape: Shape): number[] {
  const strides = new Array<number>(shape.length);
  let acc = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    strides[i] = acc;
    acc *= shape[i];
  }
  return strides;
}

function numelOf(shape: Shape): number {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

/** mulberry32 — small deterministic PRNG for reproducible randn(). */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller standard normal from a uniform source. */
function makeRandn(seed: number): () => number {
  const rand = mulberry32(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    let s = 0;
    do {
      u = rand() * 2 - 1;
      v = rand() * 2 - 1;
      s = u * u + v * v;
    } while (s >= 1 || s === 0);
    const mul = Math.sqrt((-2 * Math.log(s)) / s);
    spare = v * mul;
    return u * mul;
  };
}

// ------------------------------------------------------------ FP16 codec ----
const f32Buf = new DataView(new ArrayBuffer(4));

/** IEEE-754 binary32 -> binary16 bits (round-to-nearest-even). */
export function f32ToF16Bits(f: number): number {
  f32Buf.setFloat32(0, f, false);
  const x = f32Buf.getUint32(0, false);
  const sign = (x >> 16) & 0x8000;
  let exp = (x >> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) {
    return sign | 0x7c00 | (mant !== 0 ? 1 : 0); // Inf / NaN
  }
  exp = exp - 127 + 15;
  if (exp >= 31) return sign | 0x7c00; // overflow -> Inf
  if (exp <= 0) {
    if (exp < -10) return sign; // underflow -> signed zero
    mant |= 0x800000;
    const shift = 14 - exp;
    const halfMant = mant >> shift;
    const rem = mant & ((1 << shift) - 1);
    const half = halfMant + (rem > 1 << (shift - 1) || (rem === 1 << (shift - 1) && (halfMant & 1) === 1) ? 1 : 0);
    return sign | half;
  }
  const halfMant = mant >> 13;
  const rem = mant & 0x1fff;
  let h = sign | (exp << 10) | halfMant;
  if (rem > 0x1000 || (rem === 0x1000 && (halfMant & 1) === 1)) h += 1;
  return h & 0xffff;
}

/** IEEE-754 binary16 bits -> binary32. */
export function f16BitsToF32(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const mant = h & 0x3ff;
  if (exp === 0) return sign * mant * 2 ** -24;
  if (exp === 31) return mant === 0 ? sign * Infinity : NaN;
  return sign * (1 + mant / 1024) * 2 ** (exp - 15);
}

// ---------------------------------------------------------------- Tensor ---
export class Tensor {
  readonly data: Float32Array;
  readonly shape: Shape;
  readonly strides: number[];
  readonly offset: number;

  constructor(
    data: Float32Array,
    shape: Shape,
    strides?: number[],
    offset = 0,
  ) {
    this.data = data;
    this.shape = Object.freeze([...shape]) as number[];
    this.strides = strides ? [...strides] : rowMajorStrides(shape);
    this.offset = offset;
    const need = this.offset + this._span();
    if (need > data.length) {
      throw new RangeError(`tensor view [${need}] exceeds buffer [${data.length}]`);
    }
  }

  /** Max element index touched by the view (exclusive bound check helper). */
  private _span(): number {
    let span = 0;
    for (let i = 0; i < this.shape.length; i++) {
      span += (this.shape[i] - 1) * this.strides[i];
    }
    return span + 1;
  }

  get numel(): number {
    return numelOf(this.shape);
  }

  get byteLength(): number {
    return this.numel * Float32Array.BYTES_PER_ELEMENT;
  }

  get rank(): number {
    return this.shape.length;
  }

  /** True when the view is a packed row-major window with offset 0. */
  isContiguous(): boolean {
    if (this.offset !== 0) return false;
    const rm = rowMajorStrides(this.shape);
    for (let i = 0; i < rm.length; i++) if (rm[i] !== this.strides[i]) return false;
    return true;
  }

  /** Linear index -> logical element via strides (bounds-checked). */
  private _offsetOf(index: number): number {
    // Decompose linear index into coords using shape (row-major logical order).
    let rem = index;
    let off = this.offset;
    for (let d = this.rank - 1; d >= 0; d--) {
      const coord = rem % this.shape[d];
      rem = Math.floor(rem / this.shape[d]);
      off += coord * this.strides[d];
    }
    return off;
  }

  get(index: number): number {
    if (index < 0 || index >= this.numel) {
      throw new RangeError(`index ${index} out of range for numel ${this.numel}`);
    }
    return this.data[this._offsetOf(index)];
  }

  set(index: number, value: number): void {
    if (index < 0 || index >= this.numel) {
      throw new RangeError(`index ${index} out of range for numel ${this.numel}`);
    }
    this.data[this._offsetOf(index)] = value;
  }

  /** Packed Float32Array copy/view suitable for kernels (offset 0). */
  contiguous(): Tensor {
    if (this.isContiguous()) return this;
    const out = new Float32Array(this.numel);
    for (let i = 0; i < this.numel; i++) {
      out[i] = this.data[this._offsetOf(i)];
    }
    return new Tensor(out, this.shape, rowMajorStrides(this.shape), 0);
  }

  /** Reshape to `shape` (same numel). Non-contiguous views are packed first. */
  reshape(shape: Shape): Tensor {
    const target = [...shape];
    if (numelOf(target) !== this.numel) {
      throw new RangeError(
        `cannot reshape numel ${this.numel} to shape [${target}] (numel ${numelOf(target)})`,
      );
    }
    const packed = this.contiguous();
    return new Tensor(packed.data, target, rowMajorStrides(target), 0);
  }

  /** Permute dimensions. `perm[i]` = source dim that lands at position i. */
  transpose(perm?: number[]): Tensor {
    // Default: reverse all dims (a full transpose; for 2-D this swaps axes).
    const order = perm ?? Array.from({ length: this.rank }, (_, i) => this.rank - 1 - i);
    if (order.length !== this.rank || new Set(order).size !== this.rank || order.some((d) => d < 0 || d >= this.rank)) {
      throw new RangeError(`transpose permutation [${order}] is invalid for rank ${this.rank}`);
    }
    const newShape = order.map((d) => this.shape[d]);
    const newStrides = order.map((d) => this.strides[d]);
    return new Tensor(this.data, newShape, newStrides, this.offset);
  }

  /** Narrow each dim to [start, end). Returns a view sharing the buffer. */
  slice(ranges: ReadonlyArray<readonly [number, number?]>): Tensor {
    if (ranges.length !== this.rank) {
      throw new RangeError(`slice expects ${this.rank} ranges, got ${ranges.length}`);
    }
    const newShape: number[] = [];
    let off = this.offset;
    for (let d = 0; d < this.rank; d++) {
      const [start, end] = ranges[d];
      const s = start ?? 0;
      const e = end ?? this.shape[d];
      if (s < 0 || e > this.shape[d] || s > e) {
        throw new RangeError(`bad slice range dim ${d}: [${s}, ${e}) of ${this.shape[d]}`);
      }
      off += s * this.strides[d];
      newShape.push(e - s);
    }
    return new Tensor(this.data, newShape, [...this.strides], off);
  }

  /** Broadcast two tensors' shapes (numpy rules, trailing alignment). */
  static broadcastShape(a: Shape, b: Shape): number[] {
    const ra = [...a].reverse();
    const rb = [...b].reverse();
    const n = Math.max(ra.length, rb.length);
    const out: number[] = new Array(n);
    for (let i = 0; i < n; i++) {
      const da = i < ra.length ? ra[i] : 1;
      const db = i < rb.length ? rb[i] : 1;
      if (da !== db && da !== 1 && db !== 1) {
        throw new Error(`shapes [${a}] and [${b}] are not broadcastable`);
      }
      out[i] = Math.max(da, db);
    }
    return out.reverse();
  }

  /** Return a broadcasted *view* of this tensor to `targetShape`. */
  broadcastTo(targetShape: Shape): Tensor {
    const target = [...targetShape];
    // Align trailing dims.
    const offsetRank = target.length - this.rank;
    const newStrides: number[] = [];
    for (let i = 0; i < target.length; i++) {
      const srcDim = i - offsetRank;
      if (srcDim < 0) {
        // Missing leading source dimensions behave as size-1 dimensions.
        newStrides.push(0);
      } else {
        const cur = this.shape[srcDim];
        if (cur === target[i]) newStrides.push(this.strides[srcDim]);
        else if (cur === 1) newStrides.push(0);
        else throw new Error(`cannot broadcast dim ${srcDim}: ${cur} -> ${target[i]}`);
      }
    }
    return new Tensor(this.data, target, newStrides, this.offset);
  }

  // ------------------------------------------------------------ factories --
  static fromArray(values: ArrayLike<number>, shape: Shape): Tensor {
    const data = values instanceof Float32Array ? values : Float32Array.from(values);
    const n = numelOf(shape);
    if (data.length !== n) {
      throw new RangeError(`fromArray got ${data.length} values for numel ${n}`);
    }
    return new Tensor(data, shape, rowMajorStrides(shape), 0);
  }

  static zeros(shape: Shape): Tensor {
    return new Tensor(new Float32Array(numelOf(shape)), shape, rowMajorStrides(shape), 0);
  }

  static ones(shape: Shape): Tensor {
    const t = Tensor.zeros(shape);
    t.data.fill(1);
    return t;
  }

  static randn(shape: Shape, seed = 42): Tensor {
    const n = numelOf(shape);
    const randn = makeRandn(seed);
    const data = new Float32Array(n);
    for (let i = 0; i < n; i++) data[i] = randn();
    return new Tensor(data, shape, rowMajorStrides(shape), 0);
  }

  // -------------------------------------------------------------- FP16 -----
  /** Pack elements to IEEE-754 binary16, returned as raw bytes (Uint8Array). */
  toFP16Bytes(): Uint8Array {
    const c = this.contiguous();
    const u16 = new Uint16Array(c.numel);
    for (let i = 0; i < c.numel; i++) u16[i] = f32ToF16Bits(c.data[i]);
    return new Uint8Array(u16.buffer);
  }

  /** Unpack IEEE-754 binary16 bytes back to a contiguous float32 Tensor. */
  static fromFP16Bytes(bytes: Uint8Array | Uint16Array | number[], shape?: Shape): Tensor {
    let u16: Uint16Array;
    if (bytes instanceof Uint16Array) {
      u16 = bytes;
    } else if (bytes instanceof Uint8Array) {
      if (bytes.byteLength % 2 !== 0) throw new RangeError("odd FP16 byte length");
      u16 = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    } else {
      u16 = Uint16Array.from(bytes);
    }
    const n = u16.length;
    const shp = shape ?? [n];
    if (numelOf(shp) !== n) {
      throw new RangeError(`FP16 data has ${n} elements but shape numel is ${numelOf(shp)}`);
    }
    const data = new Float32Array(n);
    for (let i = 0; i < n; i++) data[i] = f16BitsToF32(u16[i]);
    return new Tensor(data, shp, rowMajorStrides(shp), 0);
  }

  toString(): string {
    return `Tensor(shape=[${this.shape.join(",")}], numel=${this.numel}, offset=${this.offset}, strides=[${this.strides.join(",")}])`;
  }
}
