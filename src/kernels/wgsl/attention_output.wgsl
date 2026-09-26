// attention_output.wgsl — pass 3 of naive scaled dot-product attention.
// Computes O[h, i, d] = sum_j P[h, i, j] * V[h, j, d].
// Layouts are row-major: P [H,S,S], V/O [H,S,D].

struct AttnUniforms {
  seq_len: u32,
  n_heads: u32,
  head_dim: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: AttnUniforms;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;

@compute @workgroup_size(16, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  let query = gid.y;
  let head = gid.z;
  let S = dims.seq_len;
  let D = dims.head_dim;
  if (query >= S || d >= D || head >= dims.n_heads) {
    return;
  }

  let pBase = (head * S + query) * S;
  let vHead = head * S * D;
  var acc = 0.0;
  for (var key = 0u; key < S; key = key + 1u) {
    acc = acc + P[pBase + key] * V[vHead + key * D + d];
  }
  O[(head * S + query) * D + d] = acc;
}
