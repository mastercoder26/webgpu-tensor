import { WGSL_SOURCES } from "../kernels/wgsl/index.js";
import {
  assertPositiveInts,
  bufferBinding,
  ceilDiv,
  createUniformBuffer,
  makePreparedOp,
  type GpuOpContext,
  type PreparedGpuOp,
} from "./gpu_ops_common.js";
import { specializeTiledMatmul } from "./gpu_pipelines.js";

export type MatmulVariant = "naive" | "tiled" | "register";

function matmulShader(variant: MatmulVariant, tileSize: number): { source: string; workgroup: number; label: string } {
  if (variant === "naive") {
    return { source: WGSL_SOURCES.matmul_naive, workgroup: 16, label: "matmul_naive" };
  }
  if (variant === "tiled") {
    return {
      source: specializeTiledMatmul(WGSL_SOURCES.matmul_tiled, tileSize),
      workgroup: tileSize,
      label: `matmul_tiled_${tileSize}`,
    };
  }
  if (variant === "register") {
    return { source: WGSL_SOURCES.matmul_register, workgroup: 32, label: "matmul_register" };
  }
  throw new Error(`unknown matmul variant ${variant}`);
}

/**
 * Prepare C[M,N]=A[M,K]B[K,N]. The caller retains ownership of A/B/C;
 * only the small uniform buffer is operation-owned.
 */
export function prepareMatmul(
  ctx: GpuOpContext,
  a: GPUBuffer,
  b: GPUBuffer,
  c: GPUBuffer,
  m: number,
  n: number,
  k: number,
  variant: MatmulVariant,
  tileSize = 16,
): PreparedGpuOp {
  assertPositiveInts({ m, n, k });
  if (variant === "tiled" && (tileSize < 1 || tileSize > 16)) {
    throw new RangeError(`tiled matmul tile size must be in [1,16], got ${tileSize}`);
  }
  const shader = matmulShader(variant, tileSize);
  const uniforms = createUniformBuffer(ctx.device, ctx.pool, [m, n, k, 0], `${shader.label}:uniforms`);
  const pipeline = ctx.pipelines.get(shader.source, "main", shader.label);
  const bindGroup = ctx.device.createBindGroup({
    label: `${shader.label}:bindGroup`,
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: bufferBinding(uniforms) },
      { binding: 1, resource: bufferBinding(a) },
      { binding: 2, resource: bufferBinding(b) },
      { binding: 3, resource: bufferBinding(c) },
    ],
  });
  const workgroupsX = ceilDiv(n, shader.workgroup);
  const workgroupsY = ceilDiv(m, shader.workgroup);

  return makePreparedOp(
    shader.label,
    [{ buffer: uniforms, bytes: 16 }],
    (buffer) => ctx.pool.release(buffer),
    (encoder) => {
      const pass = encoder.beginComputePass({ label: shader.label });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(workgroupsX, workgroupsY, 1);
      pass.end();
    },
  );
}
