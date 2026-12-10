// flash_attention.wgsl — tiled online-softmax scaled dot-product attention.
// The shader never materializes the SxS score matrix. Each workgroup owns
// BR=16 query rows for one head. Four lanes cooperate on every query row: each
// lane covers 16 of the up-to-64 feature dimensions, score partials are
// reduced through shared memory, and the output accumulator is distributed
// across those same four lanes. K/V are streamed in BC=16-row tiles shared by
// all 16 query rows in the workgroup.
//
// Layouts (all row-major f32): Q,K,V,O [H,S,HD]. head_dim may be <= 64.
// Workgroup grid: (ceil(S/BR), H). workgroup_size = 64.

const BR: u32 = 16u;   // query rows per workgroup
const BC: u32 = 16u;   // kv rows per streamed tile
const HDMAX: u32 = 64u;
const LANES_PER_ROW: u32 = 4u;
const DIMS_PER_LANE: u32 = 16u;
const WG: u32 = 64u;
const NEG_INF: f32 = -3.0e38;

var<workgroup> k_tile: array<f32, 16 * 64>;  // 4096 B
var<workgroup> v_tile: array<f32, 16 * 64>;  // 4096 B
// [query row][key][lane] partial-score storage; lane 0 slots are later reused
// for tile probabilities after the cross-lane reduction.
var<workgroup> score_parts: array<f32, 16 * 16 * 4>; // 4096 B
// total shared memory ~= 12 KiB <= 16 KiB default budget.

struct AttnUniforms {
  seq_len: u32,
  n_heads: u32,
  head_dim: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: AttnUniforms;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let S = dims.seq_len;
  let D = dims.head_dim;
  let head = wid.y;
  let rowInTile = lid.x / LANES_PER_ROW;
  let lane = lid.x - rowInTile * LANES_PER_ROW;
  let row = wid.x * BR + rowInTile;
  let rowActive = row < S && head < dims.n_heads && D <= HDMAX;
  // Inactive edge rows use a clamped row so every lane still executes the same
  // barrier-free loads/stores and all workgroup barriers remain uniform.
  let loadRow = min(row, S - 1u);
  let scale = 1.0 / sqrt(f32(D));
  let qBase = (head * S + loadRow) * D;
  let kvBaseHead = head * S * D;
  let dimBase = lane * DIMS_PER_LANE;

  // Registers for this lane's 16 feature dimensions of one query row.
  var qreg: array<f32, 16>;
  var acc: array<f32, 16>;
  for (var t = 0u; t < DIMS_PER_LANE; t = t + 1u) {
    let d = dimBase + t;
    if (d < D) {
      qreg[t] = Q[qBase + d];
    } else {
      qreg[t] = 0.0;
    }
    acc[t] = 0.0;
  }

  // The four lanes of a query row redundantly maintain identical online
  // softmax scalars. They read the same reduced values in the same order, so
  // no cross-lane scalar broadcast or extra shared-memory synchronization is
  // needed for m/l/alpha.
  var m = NEG_INF;
  var l = 0.0;

  let kvTiles = (S + BC - 1u) / BC;
  for (var tileIndex = 0u; tileIndex < kvTiles; tileIndex = tileIndex + 1u) {
    // Cooperative zero-padded load of K/V. The trip count is a multiple of
    // WG, keeping workgroupBarrier control flow uniform.
    for (var idx = lid.x; idx < BC * HDMAX; idx = idx + WG) {
      let kt = idx / HDMAX;
      let kd = idx - kt * HDMAX;
      let kvRow = tileIndex * BC + kt;
      let valid = kvRow < S && kd < D;
      var kVal = 0.0;
      var vVal = 0.0;
      if (valid) {
        kVal = K[kvBaseHead + kvRow * D + kd];
        vVal = V[kvBaseHead + kvRow * D + kd];
      }
      k_tile[idx] = kVal;
      v_tile[idx] = vVal;
    }
    workgroupBarrier();

    // Compute one 16-dimensional partial dot product per lane for each key.
    for (var j = 0u; j < BC; j = j + 1u) {
      var partial = 0.0;
      for (var t = 0u; t < DIMS_PER_LANE; t = t + 1u) {
        let d = dimBase + t;
        partial = partial + qreg[t] * k_tile[j * HDMAX + d];
      }
      score_parts[(rowInTile * BC + j) * LANES_PER_ROW + lane] = partial;
    }
    workgroupBarrier();

    // Every lane in the query-row group redundantly reduces the same four
    // partials in the same order and computes the same online-softmax scalars.
    var scores: array<f32, 16>;
    var tileMax = NEG_INF;
    for (var j = 0u; j < BC; j = j + 1u) {
      let base = (rowInTile * BC + j) * LANES_PER_ROW;
      let keyRow = tileIndex * BC + j;
      var score = NEG_INF;
      if (keyRow < S) {
        let sum = (score_parts[base] + score_parts[base + 1u]) +
          (score_parts[base + 2u] + score_parts[base + 3u]);
        score = sum * scale;
      }
      scores[j] = score;
      tileMax = max(tileMax, score);
    }
    let mNew = max(m, tileMax);
    let alpha = exp(m - mNew); // exp(-inf) -> 0 on the first tile
    var rowsum = 0.0;
    for (var j = 0u; j < BC; j = j + 1u) {
      rowsum = rowsum + exp(scores[j] - mNew);
    }

    // Only lane 0 materializes the tile probabilities in shared memory. All
    // lanes already know rowsum/alpha because they computed them redundantly.
    if (lane == 0u) {
      for (var j = 0u; j < BC; j = j + 1u) {
        let base = (rowInTile * BC + j) * LANES_PER_ROW;
        score_parts[base] = exp(scores[j] - mNew);
      }
    }
    l = l * alpha + rowsum;
    m = mNew;
    workgroupBarrier();

    // Each lane accumulates its own 16 output feature dimensions.
    for (var t = 0u; t < DIMS_PER_LANE; t = t + 1u) {
      let d = dimBase + t;
      var vsum = 0.0;
      for (var j = 0u; j < BC; j = j + 1u) {
        let p = score_parts[(rowInTile * BC + j) * LANES_PER_ROW];
        vsum = vsum + p * v_tile[j * HDMAX + d];
      }
      acc[t] = acc[t] * alpha + vsum;
    }
    workgroupBarrier(); // protect k/v/score tiles before the next load
  }

  if (rowActive) {
    let invL = 1.0 / l;
    for (var t = 0u; t < DIMS_PER_LANE; t = t + 1u) {
      let d = dimBase + t;
      if (d < D) {
        O[qBase + d] = acc[t] * invL;
      }
    }
  }
}
