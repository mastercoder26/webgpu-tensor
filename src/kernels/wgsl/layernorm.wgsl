// layernorm.wgsl — fused LayerNorm: y = (x - mean) / sqrt(var + eps) * gamma + beta.
// One workgroup per row; two shared-memory tree reductions (sum, sumsq).

struct NormUniforms {
  rows: u32,
  cols: u32,
  _p0: u32,
  _p1: u32,
};

const EPS: f32 = 1e-5;
const WG: u32 = 256u;

var<workgroup> sumRed: array<f32, 256>;
var<workgroup> sqRed: array<f32, 256>;

@group(0) @binding(0) var<uniform> dims: NormUniforms;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Gamma: array<f32>;
@group(0) @binding(3) var<storage, read> Beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

fn reduce_sum(arr: ptr<workgroup, array<f32, 256>>, lid: u32) -> f32 {
  var stride = WG / 2u;
  while (stride > 0u) {
    if (lid < stride) {
      arr[lid] = arr[lid] + arr[lid + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  return arr[0];
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.x;
  if (row >= dims.rows) {
    return;
  }
  let cols = dims.cols;
  let base = row * cols;

  var sum = 0.0;
  var sq = 0.0;
  var i = lid.x;
  while (i < cols) {
    let v = X[base + i];
    sum = sum + v;
    sq = sq + v * v;
    i = i + WG;
  }
  sumRed[lid.x] = sum;
  sqRed[lid.x] = sq;
  workgroupBarrier();

  let total = reduce_sum(&sumRed, lid.x);
  let totalSq = reduce_sum(&sqRed, lid.x);
  let mean = total / f32(cols);
  // E[x^2] - mean^2, clamped non-negative for numerical safety.
  let varr = max(totalSq / f32(cols) - mean * mean, 0.0);
  let inv = 1.0 / sqrt(varr + EPS);

  i = lid.x;
  while (i < cols) {
    Y[base + i] = (X[base + i] - mean) * inv * Gamma[i] + Beta[i];
    i = i + WG;
  }
}
