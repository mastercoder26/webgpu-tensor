// matmul_tiled.wgsl — shared-memory tiled SGEMM, 16x16 tiles by default.
// Shared tiles use a padded row stride to avoid bank conflicts. The backend
// can specialize the three integer constants below to autotune smaller tiles.
// Workgroup computes a TILE x TILE output tile; K is walked in TILE-wide chunks.

const TILE: u32 = 16u;
const STRIDE: u32 = 17u; // padded stride: TILE data + 1 pad
const THREADS: u32 = 16u;

struct MatmulUniforms {
  m: u32,
  n: u32,
  k: u32,
  _pad: u32,
};

var<workgroup> tileA: array<f32, 16 * 17>;
var<workgroup> tileB: array<f32, 16 * 17>;

@group(0) @binding(0) var<uniform> dims: MatmulUniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let row = wid.y * TILE + lid.y;
  let col = wid.x * TILE + lid.x;
  var acc = 0.0;

  let kTiles = (dims.k + TILE - 1u) / TILE;
  for (var t = 0u; t < kTiles; t = t + 1u) {
    // Cooperative tile loads with zero-fill on out-of-range edges.
    let aCol = t * TILE + lid.x;
    var aVal = 0.0;
    if (row < dims.m && aCol < dims.k) {
      aVal = A[row * dims.k + aCol];
    }
    tileA[lid.y * STRIDE + lid.x] = aVal;

    let bRow = t * TILE + lid.y;
    var bVal = 0.0;
    if (bRow < dims.k && col < dims.n) {
      bVal = B[bRow * dims.n + col];
    }
    tileB[lid.y * STRIDE + lid.x] = bVal;

    workgroupBarrier();

    for (var p = 0u; p < TILE; p = p + 1u) {
      acc = acc + tileA[lid.y * STRIDE + p] * tileB[p * STRIDE + lid.x];
    }
    workgroupBarrier();
  }

  if (row < dims.m && col < dims.n) {
    C[row * dims.n + col] = acc;
  }
}
