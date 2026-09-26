// attention_scores.wgsl — pass 1 of naive scaled dot-product attention.
// Computes scores[h, i, j] = dot(Q[h, i, :], K[h, j, :]) / sqrt(head_dim).
// Layouts are row-major: Q/K [H,S,D], scores [H,S,S].

struct AttnUniforms {
  seq_len: u32,
  n_heads: u32,
  head_dim: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: AttnUniforms;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> Scores: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let key = gid.x;
  let query = gid.y;
  let head = gid.z;
  let S = dims.seq_len;
  let D = dims.head_dim;
  if (query >= S || key >= S || head >= dims.n_heads) {
    return;
  }

  let qBase = (head * S + query) * D;
  let kBase = (head * S + key) * D;
  var dot = 0.0;
  for (var d = 0u; d < D; d = d + 1u) {
    dot = dot + Q[qBase + d] * K[kBase + d];
  }
  Scores[(head * S + query) * S + key] = dot / sqrt(f32(D));
}
