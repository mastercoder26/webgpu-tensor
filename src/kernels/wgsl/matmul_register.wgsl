// matmul_register.wgsl — register-blocked SGEMM.
// Each workgroup computes a 32x32 output tile using 8x8 threads. Every thread
// owns a 4x4 register tile, so each shared-memory operand feeds four FMAs.
// Shared-memory rows are padded to 33 floats to reduce bank conflicts.

const TILE: u32 = 32u;
const STRIDE: u32 = 33u;
const THREADS: u32 = 8u;
const REG: u32 = 4u;

struct MatmulUniforms {
  m: u32,
  n: u32,
  k: u32,
  _pad: u32,
};

var<workgroup> tileA: array<f32, 32 * 33>;
var<workgroup> tileB: array<f32, 32 * 33>;

@group(0) @binding(0) var<uniform> dims: MatmulUniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(8, 8)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let tileRow = wid.y * TILE;
  let tileCol = wid.x * TILE;
  let localRow = lid.y * REG;
  let localCol = lid.x * REG;
  let linearTid = lid.y * THREADS + lid.x;

  var acc00 = 0.0;
  var acc01 = 0.0;
  var acc02 = 0.0;
  var acc03 = 0.0;
  var acc10 = 0.0;
  var acc11 = 0.0;
  var acc12 = 0.0;
  var acc13 = 0.0;
  var acc20 = 0.0;
  var acc21 = 0.0;
  var acc22 = 0.0;
  var acc23 = 0.0;
  var acc30 = 0.0;
  var acc31 = 0.0;
  var acc32 = 0.0;
  var acc33 = 0.0;

  let kTiles = (dims.k + TILE - 1u) / TILE;
  for (var t = 0u; t < kTiles; t = t + 1u) {
    // 64 threads cooperatively load two 32x32 tiles (16 elements/thread).
    for (var idx = linearTid; idx < TILE * TILE; idx = idx + THREADS * THREADS) {
      let tr = idx / TILE;
      let tc = idx - tr * TILE;

      let aRow = tileRow + tr;
      let aCol = t * TILE + tc;
      var aVal = 0.0;
      if (aRow < dims.m && aCol < dims.k) {
        aVal = A[aRow * dims.k + aCol];
      }
      tileA[tr * STRIDE + tc] = aVal;

      let bRow = t * TILE + tr;
      let bCol = tileCol + tc;
      var bVal = 0.0;
      if (bRow < dims.k && bCol < dims.n) {
        bVal = B[bRow * dims.n + bCol];
      }
      tileB[tr * STRIDE + tc] = bVal;
    }
    workgroupBarrier();

    for (var p = 0u; p < TILE; p = p + 1u) {
      let a0 = tileA[(localRow + 0u) * STRIDE + p];
      let a1 = tileA[(localRow + 1u) * STRIDE + p];
      let a2 = tileA[(localRow + 2u) * STRIDE + p];
      let a3 = tileA[(localRow + 3u) * STRIDE + p];
      let b0 = tileB[p * STRIDE + localCol + 0u];
      let b1 = tileB[p * STRIDE + localCol + 1u];
      let b2 = tileB[p * STRIDE + localCol + 2u];
      let b3 = tileB[p * STRIDE + localCol + 3u];

      acc00 = acc00 + a0 * b0;
      acc01 = acc01 + a0 * b1;
      acc02 = acc02 + a0 * b2;
      acc03 = acc03 + a0 * b3;
      acc10 = acc10 + a1 * b0;
      acc11 = acc11 + a1 * b1;
      acc12 = acc12 + a1 * b2;
      acc13 = acc13 + a1 * b3;
      acc20 = acc20 + a2 * b0;
      acc21 = acc21 + a2 * b1;
      acc22 = acc22 + a2 * b2;
      acc23 = acc23 + a2 * b3;
      acc30 = acc30 + a3 * b0;
      acc31 = acc31 + a3 * b1;
      acc32 = acc32 + a3 * b2;
      acc33 = acc33 + a3 * b3;
    }
    workgroupBarrier();
  }

  let row = tileRow + localRow;
  let col = tileCol + localCol;
  if (row + 0u < dims.m && col + 0u < dims.n) { C[(row + 0u) * dims.n + col + 0u] = acc00; }
  if (row + 0u < dims.m && col + 1u < dims.n) { C[(row + 0u) * dims.n + col + 1u] = acc01; }
  if (row + 0u < dims.m && col + 2u < dims.n) { C[(row + 0u) * dims.n + col + 2u] = acc02; }
  if (row + 0u < dims.m && col + 3u < dims.n) { C[(row + 0u) * dims.n + col + 3u] = acc03; }
  if (row + 1u < dims.m && col + 0u < dims.n) { C[(row + 1u) * dims.n + col + 0u] = acc10; }
  if (row + 1u < dims.m && col + 1u < dims.n) { C[(row + 1u) * dims.n + col + 1u] = acc11; }
  if (row + 1u < dims.m && col + 2u < dims.n) { C[(row + 1u) * dims.n + col + 2u] = acc12; }
  if (row + 1u < dims.m && col + 3u < dims.n) { C[(row + 1u) * dims.n + col + 3u] = acc13; }
  if (row + 2u < dims.m && col + 0u < dims.n) { C[(row + 2u) * dims.n + col + 0u] = acc20; }
  if (row + 2u < dims.m && col + 1u < dims.n) { C[(row + 2u) * dims.n + col + 1u] = acc21; }
  if (row + 2u < dims.m && col + 2u < dims.n) { C[(row + 2u) * dims.n + col + 2u] = acc22; }
  if (row + 2u < dims.m && col + 3u < dims.n) { C[(row + 2u) * dims.n + col + 3u] = acc23; }
  if (row + 3u < dims.m && col + 0u < dims.n) { C[(row + 3u) * dims.n + col + 0u] = acc30; }
  if (row + 3u < dims.m && col + 1u < dims.n) { C[(row + 3u) * dims.n + col + 1u] = acc31; }
  if (row + 3u < dims.m && col + 2u < dims.n) { C[(row + 3u) * dims.n + col + 2u] = acc32; }
  if (row + 3u < dims.m && col + 3u < dims.n) { C[(row + 3u) * dims.n + col + 3u] = acc33; }
}
