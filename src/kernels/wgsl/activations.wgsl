// activations.wgsl — elementwise GELU, SiLU, ReLU and fused SwiGLU entry points.
// SwiGLU consumes an interleaved [gate | up] row of width 2*d_ff and writes
// silu(gate) * up of width d_ff; all launches use one thread per element.

struct ActUniforms {
  n: u32,     // total output element count
  width: u32, // output row width (used by swiglu; zero for unary entries)
  _p1: u32,
  _p2: u32,
};

const FRAC_2_SQRT_PI: f32 = 0.7978845608028654; // sqrt(2/pi)
const K: f32 = 0.044715;

@group(0) @binding(0) var<uniform> dims: ActUniforms;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;

fn gelu_f(x: f32) -> f32 {
  // tanh approximation of the exact GELU.
  let x3 = x * x * x;
  let inner = FRAC_2_SQRT_PI * (x + K * x3);
  let t = tanh(inner);
  return 0.5 * x * (1.0 + t);
}

fn silu_f(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

@compute @workgroup_size(256)
fn gelu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < dims.n) {
    Y[i] = gelu_f(X[i]);
  }
}

@compute @workgroup_size(256)
fn silu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < dims.n) {
    Y[i] = silu_f(X[i]);
  }
}

@compute @workgroup_size(256)
fn relu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < dims.n) {
    Y[i] = max(X[i], 0.0);
  }
}

// SwiGLU: each input row is [gate(width) | up(width)] contiguous and each
// output row is silu(gate) * up. dims.n is the total output element count.
@compute @workgroup_size(256)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < dims.n) {
    let width = dims.width;
    let row = i / width;
    let col = i - row * width;
    let inBase = row * 2u * width;
    Y[i] = silu_f(X[inBase + col]) * X[inBase + width + col];
  }
}
