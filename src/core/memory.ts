/**
 * BufferPool — slab allocator over power-of-two size buckets.
 *
 * `acquire(bytes)` rounds the request up to the next power of two and reuses
 * a freed slab of that bucket when available (a "hit"); otherwise it allocates
 * a fresh ArrayBuffer (a "miss"). `release(buf)` returns the slab to its
 * bucket. Telemetry tracks hit rate, current/peak live bytes and the number of
 * outstanding (acquired but not released) buffers for leak detection.
 */

export interface PoolStats {
  /** Fraction of acquires served from the free list (0..1). */
  hitRate: number;
  hits: number;
  misses: number;
  acquires: number;
  /** Bytes currently checked out (sum of bucket sizes). */
  currentBytes: number;
  /** High-water mark of currentBytes since reset. */
  peakBytes: number;
  /** Number of acquire() calls that have not been released. */
  outstanding: number;
  /** Largest bucket size the pool will serve (larger requests bypass pooling). */
  maxBucketBytes: number;
}

const DEFAULT_MAX_BUCKET = 1 << 20; // 1 MiB

export class BufferPool {
  private readonly maxBucketBytes: number;
  private readonly freeLists = new Map<number, ArrayBuffer[]>();
  private readonly outstandingSizes = new Map<ArrayBuffer, number>();
  private hits = 0;
  private misses = 0;
  private currentBytes = 0;
  private peakBytes = 0;
  private totalAcquires = 0;

  constructor(maxBucketBytes = DEFAULT_MAX_BUCKET) {
    this.maxBucketBytes = maxBucketBytes;
  }

  private static nextPow2(n: number): number {
    if (n <= 0) return 1;
    let p = 1;
    while (p < n) p <<= 1;
    return p;
  }

  /** Acquire a byte buffer of at least `bytes`, rounded up to a pow2 bucket. */
  acquire(bytes: number): ArrayBuffer {
    if (!Number.isInteger(bytes) || bytes < 0) {
      throw new RangeError(`acquire() expects a non-negative integer, got ${bytes}`);
    }
    const bucket = BufferPool.nextPow2(Math.max(bytes, 1));
    this.totalAcquires++;
    // Oversized requests bypass reuse but remain in the live-byte accounting.
    if (bucket > this.maxBucketBytes) {
      const buf = new ArrayBuffer(bytes);
      this.misses++;
      this.outstandingSizes.set(buf, buf.byteLength);
      this.currentBytes += buf.byteLength;
      if (this.currentBytes > this.peakBytes) this.peakBytes = this.currentBytes;
      return buf;
    }
    const list = this.freeLists.get(bucket);
    if (list && list.length > 0) {
      const buf = list.pop() as ArrayBuffer;
      this.hits++;
      this.outstandingSizes.set(buf, bucket);
      this.currentBytes += bucket;
      if (this.currentBytes > this.peakBytes) this.peakBytes = this.currentBytes;
      return buf;
    }
    this.misses++;
    const buf = new ArrayBuffer(bucket);
    this.outstandingSizes.set(buf, bucket);
    this.currentBytes += bucket;
    if (this.currentBytes > this.peakBytes) this.peakBytes = this.currentBytes;
    return buf;
  }

  /** Return a buffer previously obtained from acquire(). Idempotent-safe:
   *  releasing an unknown/foreign buffer throws to surface misuse. */
  release(buf: ArrayBuffer): void {
    const bucket = this.outstandingSizes.get(buf);
    if (bucket === undefined) {
      throw new Error("BufferPool.release(): buffer was not acquired from this pool");
    }
    this.outstandingSizes.delete(buf);
    // currentBytes tracks checked-out bytes; resident free-list slabs do not count.
    this.currentBytes -= bucket;
    if (buf.byteLength <= this.maxBucketBytes) {
      let list = this.freeLists.get(buf.byteLength);
      if (!list) {
        list = [];
        this.freeLists.set(buf.byteLength, list);
      }
      list.push(buf);
    }
  }

  /** Bytes currently checked out (live), for telemetry. */
  get liveBytes(): number {
    return this.currentBytes;
  }

  /** Drop all free slabs (keeps telemetry counters). */
  reset(): void {
    this.freeLists.clear();
    // Outstanding buffers are still valid; only free slabs are dropped.
    this.currentBytes = 0;
    for (const b of this.outstandingSizes.values()) this.currentBytes += b;
    this.peakBytes = this.currentBytes;
  }

  /** Reset hit/miss and peak telemetry without invalidating live or free slabs. */
  resetStats(): void {
    this.hits = 0;
    this.misses = 0;
    this.totalAcquires = 0;
    this.currentBytes = 0;
    for (const b of this.outstandingSizes.values()) this.currentBytes += b;
    this.peakBytes = this.currentBytes;
  }

  stats(): PoolStats {
    const total = this.hits + this.misses;
    return {
      hitRate: total === 0 ? 0 : this.hits / total,
      hits: this.hits,
      misses: this.misses,
      acquires: this.totalAcquires,
      currentBytes: this.currentBytes,
      peakBytes: this.peakBytes,
      outstanding: this.outstandingSizes.size,
      maxBucketBytes: this.maxBucketBytes,
    };
  }

  /** Number of buffers acquired but not yet released (>0 indicates a leak). */
  leakCount(): number {
    return this.outstandingSizes.size;
  }

  /** Throw if any acquired buffer was never released. */
  assertNoLeaks(): void {
    if (this.outstandingSizes.size > 0) {
      throw new Error(`BufferPool leak: ${this.outstandingSizes.size} buffer(s) still checked out`);
    }
  }
}

/** Telemetry for the GPU buffer pool. */
export interface GpuPoolStats {
  readonly hitRate: number;
  readonly hits: number;
  readonly misses: number;
  readonly acquires: number;
  readonly currentBytes: number;
  readonly peakBytes: number;
  readonly outstanding: number;
  readonly freeBytes: number;
}

/**
 * GPUBufferPool reuses device buffers by (usage, power-of-two size bucket).
 * Live-byte telemetry is independent of reuse, so peakBytes represents the
 * high-water mark of memory simultaneously required by executing operations.
 */
export class GPUBufferPool {
  private readonly device: GPUDevice;
  private readonly freeLists = new Map<string, GPUBuffer[]>();
  private readonly freeSizes = new Map<GPUBuffer, number>();
  private readonly outstandingSizes = new Map<GPUBuffer, number>();
  private hits = 0;
  private misses = 0;
  private totalAcquires = 0;
  private currentBytes = 0;
  private peakBytes = 0;

  constructor(device: GPUDevice) {
    this.device = device;
  }

  private static bucketFor(bytes: number): number {
    if (!Number.isFinite(bytes) || bytes < 0) {
      throw new RangeError(`GPUBufferPool.acquire() expects non-negative bytes, got ${bytes}`);
    }
    const aligned = Math.max(16, Math.ceil(bytes / 16) * 16);
    let bucket = 16;
    while (bucket < aligned) bucket *= 2;
    return bucket;
  }

  private static key(usage: number, bucket: number): string {
    return `${usage}:${bucket}`;
  }

  private noteAcquire(bytes: number): void {
    this.totalAcquires++;
    this.currentBytes += bytes;
    if (this.currentBytes > this.peakBytes) this.peakBytes = this.currentBytes;
  }

  /** Acquire a GPU buffer of at least `bytes` with exactly the requested usage flags. */
  acquire(bytes: number, usage: number, label?: string): GPUBuffer {
    const bucket = GPUBufferPool.bucketFor(bytes);
    const key = GPUBufferPool.key(usage, bucket);
    const free = this.freeLists.get(key);
    const reused = free?.pop();
    if (reused) {
      this.freeSizes.delete(reused);
      this.hits++;
      this.outstandingSizes.set(reused, bucket);
      this.noteAcquire(bucket);
      return reused;
    }
    this.misses++;
    const descriptor: GPUBufferDescriptor = { size: bucket, usage };
    if (label !== undefined) descriptor.label = label;
    const buf = this.device.createBuffer(descriptor);
    this.outstandingSizes.set(buf, bucket);
    this.bufferKeys.set(buf, key);
    this.noteAcquire(bucket);
    return buf;
  }

  /** Return a buffer to the reuse pool. */
  release(buf: GPUBuffer): void {
    const bucket = this.outstandingSizes.get(buf);
    if (bucket === undefined) {
      throw new Error("GPUBufferPool.release(): buffer was not acquired from this pool");
    }
    this.outstandingSizes.delete(buf);
    this.currentBytes -= bucket;
    const record = this.bufferKeys.get(buf);
    if (record === undefined) {
      throw new Error("GPUBufferPool.release(): missing buffer usage record");
    }
    let list = this.freeLists.get(record);
    if (!list) {
      list = [];
      this.freeLists.set(record, list);
    }
    this.freeSizes.set(buf, bucket);
    list.push(buf);
  }

  private readonly bufferKeys = new Map<GPUBuffer, string>();

  /** Reset telemetry while preserving free-list memory and outstanding buffers. */
  resetStats(): void {
    this.hits = 0;
    this.misses = 0;
    this.totalAcquires = 0;
    this.currentBytes = 0;
    for (const bytes of this.outstandingSizes.values()) this.currentBytes += bytes;
    this.peakBytes = this.currentBytes;
  }

  /** Destroy all currently free buffers. Outstanding buffers remain valid. */
  destroyFree(): void {
    for (const list of this.freeLists.values()) {
      for (const buf of list) {
        buf.destroy();
        this.freeSizes.delete(buf);
        this.bufferKeys.delete(buf);
      }
    }
    this.freeLists.clear();
  }

  /** Destroy free buffers and forget telemetry. Does not destroy checked-out buffers. */
  reset(): void {
    this.destroyFree();
    this.resetStats();
  }

  stats(): GpuPoolStats {
    let freeBytes = 0;
    for (const bytes of this.freeSizes.values()) freeBytes += bytes;
    const total = this.hits + this.misses;
    return {
      hitRate: total === 0 ? 0 : this.hits / total,
      hits: this.hits,
      misses: this.misses,
      acquires: this.totalAcquires,
      currentBytes: this.currentBytes,
      peakBytes: this.peakBytes,
      outstanding: this.outstandingSizes.size,
      freeBytes,
    };
  }

  leakCount(): number {
    return this.outstandingSizes.size;
  }

  assertNoLeaks(): void {
    if (this.outstandingSizes.size > 0) {
      throw new Error(`GPUBufferPool leak: ${this.outstandingSizes.size} buffer(s) still checked out`);
    }
  }
}
