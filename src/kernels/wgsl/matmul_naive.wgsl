// matmul_naive.wgsl — reference tiled-free SGEMM.
// C[M,N] = A[M,K] * B[K,N], row-major f32 storage.
// One thread computes one output element; inner loop over K.

struct MatmulUniforms {
  m: u32,
  n: u32,
  k: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: MatmulUniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  if (row >= dims.m || col >= dims.n) {
    return;
  }
  var acc = 0.0;
  for (var p = 0u; p < dims.k; p = p + 1u) {
    acc = acc + A[row * dims.k + p] * B[p * dims.n + col];
  }
  C[row * dims.n + col] = acc;
}
