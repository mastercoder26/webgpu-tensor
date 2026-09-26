// elementwise.wgsl — broadcast add/mul for contiguous row-major f32 tensors.
// The backend right-aligns input strides and pads all shapes to rank 4.
// Metadata u32 layout: [n, rank, shape0..3, strideA0..3, strideB0..3, pad, pad].

@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

fn offsets_for(linear: u32) -> vec2<u32> {
  var rem = linear;
  var ao = 0u;
  var bo = 0u;
  for (var dd = 0u; dd < 4u; dd = dd + 1u) {
    let dim = 3u - dd;
    let extent = params[2u + dim];
    let coord = rem % extent;
    rem = rem / extent;
    ao = ao + coord * params[6u + dim];
    bo = bo + coord * params[10u + dim];
  }
  return vec2<u32>(ao, bo);
}

@compute @workgroup_size(256)
fn add(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params[0u]) {
    let offs = offsets_for(i);
    Y[i] = A[offs.x] + B[offs.y];
  }
}

@compute @workgroup_size(256)
fn mul(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params[0u]) {
    let offs = offsets_for(i);
    Y[i] = A[offs.x] * B[offs.y];
  }
}
