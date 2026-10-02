import { Tensor } from "../core/tensor.js";
import { prepareAttentionNaive, prepareFlashAttention } from "./gpu_attention.js";
import {
  prepareActivation,
  prepareElementwiseBinary,
  prepareSwiglu,
  type ActivationOp,
  type ElementwiseBinaryOp,
} from "./gpu_elementwise.js";
import { prepareMatmul, type MatmulVariant } from "./gpu_matmul.js";
import { prepareLayerNorm, prepareRmsNorm, prepareSoftmax } from "./gpu_norm.js";
import { INPUT_STORAGE_USAGE, OUTPUT_STORAGE_USAGE } from "./gpu_ops_common.js";
import type { WebGPUBackend } from "./webgpu_backend.js";

function rowsCols(input: Tensor): readonly [Tensor, number, number] {
  if (input.rank < 1) throw new Error(`expected rank >= 1, got [${input.shape}]`);
  const x = input.contiguous();
  const cols = x.shape[x.rank - 1];
  return [x, x.numel / cols, cols] as const;
}

function assertAttentionShapes(q: Tensor, k: Tensor, v: Tensor): void {
  if (q.rank !== 3 || k.rank !== 3 || v.rank !== 3) {
    throw new Error(`attention expects rank-3 [heads,seq,dim], got ${q.rank}/${k.rank}/${v.rank}`);
  }
  if (k.shape.join(",") !== q.shape.join(",") || v.shape.join(",") !== q.shape.join(",")) {
    throw new Error(`attention shape mismatch Q[${q.shape}] K[${k.shape}] V[${v.shape}]`);
  }
}

/** Upload, dispatch and read back a tensor matmul. */
export async function matmulTensor(
  backend: WebGPUBackend,
  aInput: Tensor,
  bInput: Tensor,
  variant: MatmulVariant = "tiled",
  tileSize = 16,
): Promise<Tensor> {
  if (aInput.rank !== 2 || bInput.rank !== 2) throw new Error("matmul expects rank-2 tensors");
  const a = aInput.contiguous();
  const b = bInput.contiguous();
  const [m, k] = a.shape;
  const n = b.shape[1];
  if (b.shape[0] !== k) throw new Error(`matmul shape mismatch [${a.shape}] x [${b.shape}]`);
  const ab = backend.uploadF32(a.data, INPUT_STORAGE_USAGE, "matmul:a");
  const bb = backend.uploadF32(b.data, INPUT_STORAGE_USAGE, "matmul:b");
  const cb = backend.allocateF32(m * n, OUTPUT_STORAGE_USAGE, "matmul:c");
  const op = prepareMatmul(backend.context, ab, bb, cb, m, n, k, variant, tileSize);
  const data = await backend.executeReadRelease(op, cb, m * n, [ab, bb, cb]);
  return Tensor.fromArray(data, [m, n]);
}

async function elementwiseBinaryTensor(
  backend: WebGPUBackend,
  aInput: Tensor,
  bInput: Tensor,
  opKind: ElementwiseBinaryOp,
): Promise<Tensor> {
  const a = aInput.contiguous();
  const b = bInput.contiguous();
  const shape = Tensor.broadcastShape(a.shape, b.shape);
  const numel = shape.reduce((acc, d) => acc * d, 1);
  const ab = backend.uploadF32(a.data, INPUT_STORAGE_USAGE, `elementwise_${opKind}:a`);
  const bb = backend.uploadF32(b.data, INPUT_STORAGE_USAGE, `elementwise_${opKind}:b`);
  const ob = backend.allocateF32(numel, OUTPUT_STORAGE_USAGE, `elementwise_${opKind}:out`);
  const op = prepareElementwiseBinary(backend.context, ab, bb, ob, a.shape, b.shape, opKind);
  const data = await backend.executeReadRelease(op, ob, numel, [ab, bb, ob]);
  return Tensor.fromArray(data, shape);
}

export async function addTensor(backend: WebGPUBackend, a: Tensor, b: Tensor): Promise<Tensor> {
  return elementwiseBinaryTensor(backend, a, b, "add");
}

export async function mulTensor(backend: WebGPUBackend, a: Tensor, b: Tensor): Promise<Tensor> {
  return elementwiseBinaryTensor(backend, a, b, "mul");
}

/** Upload, dispatch and read back a unary activation. */
export async function activationTensor(backend: WebGPUBackend, input: Tensor, kind: ActivationOp): Promise<Tensor> {
  const x = input.contiguous();
  const xb = backend.uploadF32(x.data, INPUT_STORAGE_USAGE, `activation_${kind}:x`);
  const yb = backend.allocateF32(x.numel, OUTPUT_STORAGE_USAGE, `activation_${kind}:y`);
  const op = prepareActivation(backend.context, xb, yb, x.numel, kind);
  const data = await backend.executeReadRelease(op, yb, x.numel, [xb, yb]);
  return Tensor.fromArray(data, x.shape);
}

/** Upload, dispatch and read back batched SwiGLU over the final dimension. */
export async function swigluTensor(backend: WebGPUBackend, input: Tensor): Promise<Tensor> {
  const x = input.contiguous();
  const width = x.shape[x.rank - 1];
  if (width % 2 !== 0) throw new Error(`swiglu expects even final dimension, got ${width}`);
  const outWidth = width / 2;
  const rows = x.numel / width;
  const xb = backend.uploadF32(x.data, INPUT_STORAGE_USAGE, "swiglu:x");
  const yb = backend.allocateF32(rows * outWidth, OUTPUT_STORAGE_USAGE, "swiglu:y");
  const op = prepareSwiglu(backend.context, xb, yb, rows, outWidth);
  const data = await backend.executeReadRelease(op, yb, rows * outWidth, [xb, yb]);
  return Tensor.fromArray(data, [...x.shape.slice(0, -1), outWidth]);
}

/** Upload, dispatch and read back row softmax. */
export async function softmaxTensor(backend: WebGPUBackend, input: Tensor): Promise<Tensor> {
  const [x, rows, cols] = rowsCols(input);
  const xb = backend.uploadF32(x.data, INPUT_STORAGE_USAGE, "softmax:x");
  const yb = backend.allocateF32(x.numel, OUTPUT_STORAGE_USAGE, "softmax:y");
  const op = prepareSoftmax(backend.context, xb, yb, rows, cols);
  const data = await backend.executeReadRelease(op, yb, x.numel, [xb, yb]);
  return Tensor.fromArray(data, x.shape);
}

/** Upload, dispatch and read back LayerNorm. */
export async function layerNormTensor(
  backend: WebGPUBackend,
  input: Tensor,
  gammaInput: Tensor,
  betaInput: Tensor,
): Promise<Tensor> {
  const [x, rows, cols] = rowsCols(input);
  const gamma = gammaInput.contiguous();
  const beta = betaInput.contiguous();
  if (gamma.numel !== cols || beta.numel !== cols) {
    throw new Error(`gamma/beta must have ${cols} elements`);
  }
  const xb = backend.uploadF32(x.data, INPUT_STORAGE_USAGE, "layernorm:x");
  const gb = backend.uploadF32(gamma.data, INPUT_STORAGE_USAGE, "layernorm:gamma");
  const bb = backend.uploadF32(beta.data, INPUT_STORAGE_USAGE, "layernorm:beta");
  const yb = backend.allocateF32(x.numel, OUTPUT_STORAGE_USAGE, "layernorm:y");
  const op = prepareLayerNorm(backend.context, xb, gb, bb, yb, rows, cols);
  const data = await backend.executeReadRelease(op, yb, x.numel, [xb, gb, bb, yb]);
  return Tensor.fromArray(data, x.shape);
}

/** Upload, dispatch and read back RMSNorm. */
export async function rmsNormTensor(backend: WebGPUBackend, input: Tensor, gammaInput: Tensor): Promise<Tensor> {
  const [x, rows, cols] = rowsCols(input);
  const gamma = gammaInput.contiguous();
  if (gamma.numel !== cols) throw new Error(`gamma must have ${cols} elements`);
  const xb = backend.uploadF32(x.data, INPUT_STORAGE_USAGE, "rmsnorm:x");
  const gb = backend.uploadF32(gamma.data, INPUT_STORAGE_USAGE, "rmsnorm:gamma");
  const yb = backend.allocateF32(x.numel, OUTPUT_STORAGE_USAGE, "rmsnorm:y");
  const op = prepareRmsNorm(backend.context, xb, gb, yb, rows, cols);
  const data = await backend.executeReadRelease(op, yb, x.numel, [xb, gb, yb]);
  return Tensor.fromArray(data, x.shape);
}

async function attentionTensor(
  backend: WebGPUBackend,
  qInput: Tensor,
  kInput: Tensor,
  vInput: Tensor,
  flash: boolean,
): Promise<Tensor> {
  assertAttentionShapes(qInput, kInput, vInput);
  const q = qInput.contiguous();
  const k = kInput.contiguous();
  const v = vInput.contiguous();
  const [heads, seq, dim] = q.shape;
  const numel = heads * seq * dim;
  const qb = backend.uploadF32(q.data, INPUT_STORAGE_USAGE, "attention:q");
  const kb = backend.uploadF32(k.data, INPUT_STORAGE_USAGE, "attention:k");
  const vb = backend.uploadF32(v.data, INPUT_STORAGE_USAGE, "attention:v");
  const ob = backend.allocateF32(numel, OUTPUT_STORAGE_USAGE, "attention:o");
  const op = flash
    ? prepareFlashAttention(backend.context, qb, kb, vb, ob, heads, seq, dim)
    : prepareAttentionNaive(backend.context, qb, kb, vb, ob, heads, seq, dim);
  const data = await backend.executeReadRelease(op, ob, numel, [qb, kb, vb, ob]);
  return Tensor.fromArray(data, [heads, seq, dim]);
}

export async function attentionNaiveTensor(
  backend: WebGPUBackend,
  q: Tensor,
  k: Tensor,
  v: Tensor,
): Promise<Tensor> {
  return attentionTensor(backend, q, k, v, false);
}

export async function flashAttentionTensor(
  backend: WebGPUBackend,
  q: Tensor,
  k: Tensor,
  v: Tensor,
): Promise<Tensor> {
  return attentionTensor(backend, q, k, v, true);
}
