// softmax.wgsl — numerically stable row softmax.
// One workgroup per row (256 threads). Two shared-memory tree reductions:
// running max (for stability) then sum of exp(x - max).

struct SoftmaxUniforms {
  rows: u32,
  cols: u32,
  _p0: u32,
  _p1: u32,
};

const WG: u32 = 256u;
const NEG_INF: f32 = -3.0e38;

var<workgroup> red: array<f32, 256>;

@group(0) @binding(0) var<uniform> dims: SoftmaxUniforms;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

fn tree_max(lid: u32) -> f32 {
  var stride = WG / 2u;
  while (stride > 0u) {
    if (lid < stride) {
      red[lid] = max(red[lid], red[lid + stride]);
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  return red[0];
}

fn tree_sum(lid: u32) -> f32 {
  var stride = WG / 2u;
  while (stride > 0u) {
    if (lid < stride) {
      red[lid] = red[lid] + red[lid + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  return red[0];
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

  // Pass 1: row max.
  var m = NEG_INF;
  var i = lid.x;
  while (i < cols) {
    m = max(m, X[base + i]);
    i = i + WG;
  }
  red[lid.x] = m;
  workgroupBarrier();
  let rowMax = tree_max(lid.x);
  workgroupBarrier();

  // Pass 2: sum of exp(x - max).
  var s = 0.0;
  i = lid.x;
  while (i < cols) {
    s = s + exp(X[base + i] - rowMax);
    i = i + WG;
  }
  red[lid.x] = s;
  workgroupBarrier();
  let total = tree_sum(lid.x);
  workgroupBarrier();

  // Pass 3: normalize.
  i = lid.x;
  while (i < cols) {
    Y[base + i] = exp(X[base + i] - rowMax) / total;
    i = i + WG;
  }
}
