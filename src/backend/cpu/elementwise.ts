import { Tensor } from "../../core/tensor.js";

function rowMajorStrides(shape: readonly number[]): number[] {
  const strides = new Array<number>(shape.length);
  let acc = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    strides[i] = acc;
    acc *= shape[i];
  }
  return strides;
}

/** Return element strides for `input` aligned to `outputShape` (numpy broadcasting). */
export function alignedBroadcastStrides(input: Tensor, outputShape: readonly number[]): number[] {
  const rankOffset = outputShape.length - input.rank;
  if (rankOffset < 0) {
    throw new Error(`cannot align rank ${input.rank} tensor to lower-rank shape [${outputShape}]`);
  }
  const aligned = new Array<number>(outputShape.length);
  for (let i = 0; i < outputShape.length; i++) {
    const srcDim = i - rankOffset;
    if (srcDim < 0) {
      aligned[i] = 0;
      continue;
    }
    const srcExtent = input.shape[srcDim];
    if (srcExtent === outputShape[i]) {
      aligned[i] = input.strides[srcDim];
    } else if (srcExtent === 1) {
      aligned[i] = 0;
    } else {
      throw new Error(`shape [${input.shape}] cannot broadcast to [${outputShape}]`);
    }
  }
  return aligned;
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function elementwiseBinary(aInput: Tensor, bInput: Tensor, op: (x: number, y: number) => number): Tensor {
  const shape = Tensor.broadcastShape(aInput.shape, bInput.shape);
  const a = aInput.contiguous();
  const b = bInput.contiguous();
  const numel = shape.reduce((acc, d) => acc * d, 1);
  const out = new Float32Array(numel);

  if (sameShape(a.shape, shape) && sameShape(b.shape, shape)) {
    for (let i = 0; i < numel; i++) out[i] = op(a.data[i], b.data[i]);
    return Tensor.fromArray(out, shape);
  }

  const stridesA = alignedBroadcastStrides(a, shape);
  const stridesB = alignedBroadcastStrides(b, shape);
  const outStrides = rowMajorStrides(shape);
  for (let linear = 0; linear < numel; linear++) {
    let rem = linear;
    let ao = 0;
    let bo = 0;
    for (let d = shape.length - 1; d >= 0; d--) {
      const coord = Math.floor((rem % (outStrides[d] * shape[d])) / outStrides[d]);
      ao += coord * stridesA[d];
      bo += coord * stridesB[d];
      rem -= coord * outStrides[d];
    }
    out[linear] = op(a.data[ao], b.data[bo]);
  }
  return Tensor.fromArray(out, shape);
}

/** Broadcast elementwise addition. */
export function addCPU(a: Tensor, b: Tensor): Tensor {
  return elementwiseBinary(a, b, (x, y) => x + y);
}

/** Broadcast elementwise multiplication. */
export function mulCPU(a: Tensor, b: Tensor): Tensor {
  return elementwiseBinary(a, b, (x, y) => x * y);
}

function elementwiseUnary(input: Tensor, op: (x: number) => number): Tensor {
  const x = input.contiguous();
  const out = new Float32Array(x.numel);
  for (let i = 0; i < x.numel; i++) out[i] = op(x.data[i]);
  return Tensor.fromArray(out, x.shape);
}

/** tanh-approximated Gaussian error linear unit. */
export function geluCPU(input: Tensor): Tensor {
  const c = Math.sqrt(2 / Math.PI);
  return elementwiseUnary(input, (x) => 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x))));
}

/** Sigmoid linear unit, x * sigmoid(x). */
export function siluCPU(input: Tensor): Tensor {
  return elementwiseUnary(input, (x) => x / (1 + Math.exp(-x)));
}

/** Rectified linear unit. */
export function reluCPU(input: Tensor): Tensor {
  return elementwiseUnary(input, (x) => Math.max(x, 0));
}

/** SwiGLU over the final dimension: silu(gate) * up for [.., 2d] -> [.., d]. */
export function swigluCPU(input: Tensor): Tensor {
  if (input.rank < 1 || input.shape[input.rank - 1] % 2 !== 0) {
    throw new Error(`swiglu expects an even final dimension, got [${input.shape}]`);
  }
  const x = input.contiguous();
  const width = x.shape[x.rank - 1];
  const d = width / 2;
  const rows = x.numel / width;
  const out = new Float32Array(rows * d);
  for (let r = 0; r < rows; r++) {
    const base = r * width;
    const ob = r * d;
    for (let i = 0; i < d; i++) {
      const gate = x.data[base + i];
      const up = x.data[base + d + i];
      out[ob + i] = (gate / (1 + Math.exp(-gate))) * up;
    }
  }
  return Tensor.fromArray(out, [...x.shape.slice(0, -1), d]);
}
