import { Tensor } from "../../core/tensor.js";

function assertAttentionInputs(q: Tensor, k: Tensor, v: Tensor): readonly [number, number, number] {
  if (q.rank !== 3 || k.rank !== 3 || v.rank !== 3) {
    throw new Error(`attention expects rank-3 [heads,seq,dim] tensors, got ${q.rank}/${k.rank}/${v.rank}`);
  }
  const [heads, seq, dim] = q.shape;
  if (k.shape[0] !== heads || k.shape[1] !== seq || k.shape[2] !== dim) {
    throw new Error(`K shape [${k.shape}] does not match Q shape [${q.shape}]`);
  }
  if (v.shape[0] !== heads || v.shape[1] !== seq || v.shape[2] !== dim) {
    throw new Error(`V shape [${v.shape}] does not match Q shape [${q.shape}]`);
  }
  if (dim <= 0 || seq <= 0 || heads <= 0) throw new Error("attention dimensions must be positive");
  return [heads, seq, dim] as const;
}

/**
 * Naive three-pass attention: materialize scaled QK^T, row-wise softmax,
 * then multiply probabilities by V. This is the numerical and memory baseline.
 */
export function attentionNaiveCPU(qInput: Tensor, kInput: Tensor, vInput: Tensor): Tensor {
  const [heads, seq, dim] = assertAttentionInputs(qInput, kInput, vInput);
  const q = qInput.contiguous();
  const k = kInput.contiguous();
  const v = vInput.contiguous();
  const scores = new Float32Array(heads * seq * seq);
  const probs = new Float32Array(heads * seq * seq);
  const out = new Float32Array(heads * seq * dim);
  const scale = 1 / Math.sqrt(dim);

  for (let h = 0; h < heads; h++) {
    for (let i = 0; i < seq; i++) {
      const qBase = (h * seq + i) * dim;
      const sBase = (h * seq + i) * seq;
      for (let j = 0; j < seq; j++) {
        const kBase = (h * seq + j) * dim;
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += q.data[qBase + d] * k.data[kBase + d];
        scores[sBase + j] = dot * scale;
      }
    }
  }

  for (let row = 0; row < heads * seq; row++) {
    const base = row * seq;
    let max = -Infinity;
    for (let j = 0; j < seq; j++) max = Math.max(max, scores[base + j]);
    let sum = 0;
    for (let j = 0; j < seq; j++) {
      const e = Math.exp(scores[base + j] - max);
      probs[base + j] = e;
      sum += e;
    }
    for (let j = 0; j < seq; j++) probs[base + j] /= sum;
  }

  for (let h = 0; h < heads; h++) {
    for (let i = 0; i < seq; i++) {
      const pBase = (h * seq + i) * seq;
      const oBase = (h * seq + i) * dim;
      for (let d = 0; d < dim; d++) {
        let acc = 0;
        for (let j = 0; j < seq; j++) {
          acc += probs[pBase + j] * v.data[(h * seq + j) * dim + d];
        }
        out[oBase + d] = acc;
      }
    }
  }
  return Tensor.fromArray(out, [heads, seq, dim]);
}

/**
 * CPU reference implementation of online-softmax flash attention. It uses the
 * same running max/sum rescaling recurrence as the WGSL kernel but never
 * materializes the full score matrix.
 */
export function flashAttentionCPU(
  qInput: Tensor,
  kInput: Tensor,
  vInput: Tensor,
  kvBlock = 16,
): Tensor {
  const [heads, seq, dim] = assertAttentionInputs(qInput, kInput, vInput);
  if (!Number.isInteger(kvBlock) || kvBlock <= 0) {
    throw new RangeError(`kvBlock must be a positive integer, got ${kvBlock}`);
  }
  const q = qInput.contiguous();
  const k = kInput.contiguous();
  const v = vInput.contiguous();
  const out = new Float32Array(heads * seq * dim);
  const scale = 1 / Math.sqrt(dim);

  for (let h = 0; h < heads; h++) {
    for (let i = 0; i < seq; i++) {
      const qBase = (h * seq + i) * dim;
      const acc = new Float64Array(dim);
      let runningMax = -Infinity;
      let runningSum = 0;
      for (let j0 = 0; j0 < seq; j0 += kvBlock) {
        const jEnd = Math.min(j0 + kvBlock, seq);
        const tileScores = new Float64Array(jEnd - j0);
        let tileMax = -Infinity;
        for (let j = j0; j < jEnd; j++) {
          const kBase = (h * seq + j) * dim;
          let dot = 0;
          for (let d = 0; d < dim; d++) dot += q.data[qBase + d] * k.data[kBase + d];
          const score = dot * scale;
          tileScores[j - j0] = score;
          tileMax = Math.max(tileMax, score);
        }
        const newMax = Math.max(runningMax, tileMax);
        const alpha = Math.exp(runningMax - newMax);
        let rowSum = 0;
        for (let jj = 0; jj < tileScores.length; jj++) {
          const p = Math.exp(tileScores[jj] - newMax);
          tileScores[jj] = p;
          rowSum += p;
        }
        runningSum = runningSum * alpha + rowSum;
        for (let d = 0; d < dim; d++) {
          let vsum = 0;
          for (let jj = 0; jj < tileScores.length; jj++) {
            const j = j0 + jj;
            vsum += tileScores[jj] * v.data[(h * seq + j) * dim + d];
          }
          acc[d] = acc[d] * alpha + vsum;
        }
        runningMax = newMax;
      }
      const oBase = (h * seq + i) * dim;
      for (let d = 0; d < dim; d++) out[oBase + d] = acc[d] / runningSum;
    }
  }
  return Tensor.fromArray(out, [heads, seq, dim]);
}
