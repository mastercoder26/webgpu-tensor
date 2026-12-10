# webgpu-tensor

A from-scratch strict TypeScript + WGSL tensor-computation library with a CPU
reference backend, a real WebGPU backend, pooled GPU-memory accounting,
correctness tests, and reproducible benchmarks. The measured GPU backend is a
non-fallback Apple Metal WebGPU adapter running in Playwright Chromium; it is
not a mock, a CPU emulation layer, or a WebGPU-only-on-paper demo.

![Benchmark dashboard](results/dashboard.png)

## Implemented kernels

| Area | CPU reference | WGSL/WebGPU implementation | Notes |
| --- | --- | --- | --- |
| Matrix multiply | scalar naive and cache-blocked eight-column-microkernel SGEMM | naive, 16x16 shared-memory tiled, 4x4 register-blocked | tiled shader is also specialized to 4x4 and 8x8 for the autotune sweep |
| Elementwise | broadcast add/mul | broadcast add/mul | rigid pointwise activation shader is separate |
| Activations | exact double-precision scalar reference | GELU (tanh), SiLU, ReLU, SwiGLU | public batch API plus low-level buffer preparation |
| Softmax | rowwise max/sum/normalize | one workgroup per row, cross-lane reductions | non-power-of-two rows tested |
| LayerNorm | mean/variance/affine reference | two cross-lane reduction stages plus affine | fixed epsilon `1e-5` |
| RMSNorm | root-mean-square reference | cross-lane reduction plus scale | fixed epsilon `1e-5` |
| Attention | naive three-pass and online-softmax CPU references | naive three-pass and fused online-softmax flash attention | flash supports `head_dim <= 64`; no `S x S` matrix is materialized |
| Tensor core | immutable strided views, reshape/transpose/broadcast/contiguous packing, seeded RNG, FP16 codecs | dense f32 storage buffers | FP16 conversion helpers are CPU reference utilities, not mixed-precision GPU kernels |
| Memory | CPU pool accounting | power-of-two bucketed `GPUBufferPool` | tracks hits/misses, current/free/peak bytes and leaks |

## Why the browser harness?

The project originally probed the Node-native `webgpu` Dawn binding. It did
expose the Apple Metal adapter, but repeated nontrivial shader compilation and
dispatch caused nondeterministic native exits (`SIGSEGV` and mutex failures),
including crashes after otherwise successful output. That made it unsuitable
for a correctness suite or reproducible benchmark.

Final measurements therefore use Playwright's pinned Chromium headless shell
on a localhost page. Localhost is a secure context, `--enable-unsafe-webgpu`
enables WebGPU in that Chromium build, and Chromium selects the real
non-fallback Metal adapter. One device is created per benchmark session with
512 MiB `maxBufferSize` and `maxStorageBufferBindingSize`; tests and benchmark
operations reuse that device because a WebGPU adapter is consumed by device
creation. This is still real GPU execution on Apple Metal: shader compilation,
command encoding, dispatch, buffer copies, and synchronization all go through
Chromium's WebGPU implementation.

## Benchmark methodology

- Inputs are deterministic seeded `N(0,1)` tensors converted to f32.
- Every timed operation uses warmup followed by **10 timed repetitions**;
  reported times are medians and raw samples are retained in
  `results/metrics.json`.
- GPU timing measures wall time around `device.queue.submit()` followed by
  `queue.onSubmittedWorkDone()`. It therefore includes per-submit queueing and
  synchronization overhead, which is the honest application-visible cost of a
  single isolated dispatch. Pipeline creation, input upload, output readback,
  and buffer allocation are outside the timed region.
- CPU timing uses `performance.now()` around the complete synchronous
  TypeScript kernel. The cache-blocked matmul baseline includes the complete blocked
  eight-column-microkernel kernel; no preprocessing is excluded.
- GFLOP/s for square SGEMM is `2N^3 / median_seconds`.
- Peak attention memory is the GPU buffer pool's live-byte high-water mark,
  including inputs, output, uniforms, and operation-owned temporaries. The
  naive implementation owns two `[H,S,S]` f32 matrices; flash attention does
  not materialize either matrix.
- Numerical error is max absolute difference against independently written
  float64 TypeScript references on small irregular shapes.
- The machine and GPU were shared with other jobs. These are noisy
  single-machine measurements, not controlled laboratory numbers; absolute
  milliseconds can move, while large asymptotic and memory trends should be
  more stable.

## Measured results

Values below are rounded for readability; `results/metrics.json` contains full-precision medians and all raw samples. The full suite completed in 104.4 s wall time. The deliberately naive CPU matmul baseline is measured through N=1024; at N=2048 the chart uses the stronger cache-blocked baseline, which is measured at every size.

_Final full-mode measurements are inserted from `results/metrics.json`._

### Matmul

| N | GPU naive GFLOP/s | GPU tiled GFLOP/s | GPU register GFLOP/s | CPU blocked GFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 166 | 488 | 429 | 4.77 |
| 2048 | 187 | 424 | 615 | 4.29 |

### GPU speedup over CPU (median latency ratio)

| Operation | Shape | Speedup |
| --- | ---: | ---: |
| matmul | `1024^3` | 90.0x |
| softmax | `4096x1024` | 34.1x |
| layernorm | `4096x1024` | 19.0x |
| rmsnorm | `4096x1024` | 11.6x |
| gelu | `4096x1024` | 202.8x |
| attention | `H4 S512 D64` | 64.7x |

### Attention at sequence length 4096

| Implementation | Median latency | Peak pooled memory |
| --- | ---: | ---: |
| naive three-pass | 91.9 ms | 528 MiB |
| flash attention | 46.1 ms | 16 MiB |

### Numerical error

The largest max-absolute error measured among the float64 comparisons was
`2.98e-06` (tiled matmul). See panel `(f)` and `results/metrics.json` for per-kernel values.

## Dashboard panels

`results/chart_data.json` contains exactly six panels in the shared renderer's
contract:

1. `(a)` SGEMM GFLOP/s vs log2 matrix dimension for GPU naive/tiled/register
   and CPU cache-blocked.
2. `(b)` GPU speedup over the measured CPU baselines for matmul, softmax,
   LayerNorm, RMSNorm, GELU, and attention.
3. `(c)` naive vs flash attention latency for sequence lengths 128 through
   4096.
4. `(d)` pooled peak memory for naive vs flash attention.
5. `(e)` tiled-matmul GFLOP/s over matrix size and workgroup tile size.
6. `(f)` max absolute numerical error vs float64 references.

The numbers in the dashboard are generated by the benchmark; they are not
manually edited. Rendering changes presentation only.

## Reproduce

```bash
npm ci
npm run build
npm test
npm run typecheck

# fast smoke benchmark; still uses 10 timed repetitions but small shapes
npm run bench:quick

# complete benchmark used for committed results (several minutes on this machine)
npm run bench

# render the committed chart contract into results/dashboard.png
python3 scripts/render_dashboard.py
```

The benchmark expects a Playwright Chromium/headless-shell install. This
workspace used the pre-cached `chromium_headless_shell-1228`; a fresh machine
may need `npx playwright install chromium` first. No browser interaction is
required.

`npm test` launches the same real browser WebGPU path and checks GPU/CPU
agreement for matmul, broadcasting, activations, normalization, softmax,
naive attention, flash attention, command batching, shader compilation, and
buffer-pool accounting. It is not a mocked GPU test.

## Runtime and dependency versions

| Component | Version / value | Publication date or source |
| --- | --- | --- |
| Hardware | Apple M3 Pro, 11 logical CPUs, 18 GiB unified memory | measured machine |
| OS | Darwin arm64 kernel 27.2.0 | measured machine |
| Node.js | v26.13.0 | measured runtime |
| npm | 11.20.0 | measured runtime |
| Chromium | HeadlessChrome/149.0.7827.55 | Playwright browser build |
| WebGPU adapter | vendor `apple`, architecture `metal-3`, non-fallback | measured adapter info |
| TypeScript | 5.9.3 | npm, 2025-09-30 |
| vitest | 4.1.12 | npm, 2026-10-15 |
| Playwright | 1.61.1 | npm, 2026-06-23 |
| tsx | 4.21.1 | npm, 2026-05-14 |
| esbuild | 0.28.2 | npm, 2026-08-08 |
| @webgpu/types | 0.1.68 | npm, 2025-12-13 |
| @types/node | 22.19.1 | npm, 2025-11-11 |

All dependency entries are exact pins. The initial install used vitest 3.x;
vitest 4.1.12 was selected because it was more than seven days old and
removes the critical tinypool advisories affecting the 3.x line. One low
severity transitive esbuild advisory remains in tsx's pinned esbuild 0.27.x;
it affects running esbuild's development server on Windows, which this
macOS benchmark project never does. No third-party GPU tensor-library
baseline is included: integrating tfjs/onnxruntime WebGPU would have added a
large runtime dependency and a different execution/input model, so the honest
measured comparisons here are the implemented GPU kernels against scalar and
cache-blocked TypeScript CPU baselines.

## Repository layout

```text
src/core/                  immutable strided tensor core and memory pools
src/backend/cpu/           CPU reference kernels
src/backend/               WebGPU operation preparation and high-level API
src/kernels/wgsl/          handwritten WGSL plus generated inline bundle
benchmarks/                CPU/GPU measurement and browser harness
tests/                     CPU, tensor/pool, static-WGSL, and real-GPU tests
scripts/                   WGSL generation, browser bundling, dashboard renderer
results/                   raw metrics, normalized chart contract, dashboard
```

## Limitations

- GPU kernels are dense f32 only. FP16 utilities are conversion/reference
  helpers, not half-precision GPU kernels.
- The high-level browser harness returns dense host arrays. Direct browser
  embedding can use the lower-level buffer/pipeline API but the npm package is
  private scaffolding rather than a published library.
- Flash attention is specialized for `head_dim <= 64` because its padded
  shared-memory tiles must fit the 16 KiB device workgroup-storage limit.
- A single isolated submit includes browser/queue synchronization overhead;
  a production model would batch many ops before synchronizing. The backend
  supports that batching and has a test for it, but benchmark numbers here use
  the conservative per-operation protocol.
- Results are from one shared Apple M3 Pro machine. Treat small timing
  differences as noise and use the committed raw samples before comparing
  across machines.
