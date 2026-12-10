// CPU reference kernel exports. Implementations are plain TypeScript loops and
// serve both as correctness references and as host-side benchmark baselines.

export {
  matmulNaiveCPU,
  matmulBlockedCPU,
} from "./cpu/matmul.js";

export {
  alignedBroadcastStrides,
  addCPU,
  mulCPU,
  geluCPU,
  siluCPU,
  reluCPU,
  swigluCPU,
} from "./cpu/elementwise.js";

export {
  softmaxCPU,
  layerNormCPU,
  rmsNormCPU,
} from "./cpu/norm.js";

export {
  attentionNaiveCPU,
  flashAttentionCPU,
} from "./cpu/attention.js";
