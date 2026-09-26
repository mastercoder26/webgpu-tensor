// rmsnorm.wgsl — fused RMSNorm: y = x * rsqrt(mean(x^2) + eps) * gamma.
// One workgroup per row; 256 threads perform a shared-memory tree reduction
// of the sum of squares, then scale-and-write in a second pass.

struct NormUniforms {
  rows: u32,
  cols: u32,
  _p0: u32,
  _p1: u32,
};

const EPS: f32 = 1e-5;
const WG: u32 = 256u;

var<workgroup> red: array<f32, 256>;

@group(0) @binding(0) var<uniform> dims: NormUniforms;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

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

  // Pass 1: partial sum of squares.
  var acc = 0.0;
  var i = lid.x;
  while (i < cols) {
    let v = X[base + i];
    acc = acc + v * v;
    i = i + WG;
  }
  red[lid.x] = acc;
  workgroupBarrier();

  // Tree reduction over shared array.
  var stride = WG / 2u;
  while (stride > 0u) {
    if (lid.x < stride) {
      red[lid.x] = red[lid.x] + red[lid.x + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  let meanSq = red[0] / f32(cols);
  let inv = 1.0 / sqrt(meanSq + EPS);

  // Pass 2: scale and store.
  i = lid.x;
  while (i < cols) {
    Y[base + i] = X[base + i] * inv * Gamma[i];
    i = i + WG;
  }
}
