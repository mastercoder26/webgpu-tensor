/** Cache for compute pipelines keyed by shader source and entry point. */
export class ComputePipelineCache {
  private readonly device: GPUDevice;
  private readonly pipelines = new Map<string, GPUComputePipeline>();

  constructor(device: GPUDevice) {
    this.device = device;
  }

  get(source: string, entryPoint: string, label: string): GPUComputePipeline {
    const key = `${label}:${entryPoint}:${source.length}:${hashString(source)}`;
    const existing = this.pipelines.get(key);
    if (existing) return existing;
    const module = this.device.createShaderModule({ label, code: source });
    const pipeline = this.device.createComputePipeline({
      label: `${label}:${entryPoint}`,
      layout: "auto",
      compute: { module, entryPoint },
    });
    this.pipelines.set(key, pipeline);
    return pipeline;
  }

  get size(): number {
    return this.pipelines.size;
  }
}

function hashString(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function replaceRequired(source: string, needle: string, replacement: string): string {
  if (!source.includes(needle)) {
    throw new Error(`tiled matmul template does not contain ${JSON.stringify(needle)}`);
  }
  return source.replace(needle, replacement);
}

/** Specialize the valid 16x16 tiled shader to a smaller square workgroup tile. */
export function specializeTiledMatmul(source: string, tileSize: number): string {
  if (!Number.isInteger(tileSize) || tileSize < 1 || tileSize > 16 || (tileSize & (tileSize - 1)) !== 0) {
    throw new RangeError(`tileSize must be a power of two in [1,16], got ${tileSize}`);
  }
  if (tileSize === 16) return source;
  const stride = tileSize + 1;
  let out = replaceRequired(source, "const TILE: u32 = 16u;", `const TILE: u32 = ${tileSize}u;`);
  out = replaceRequired(out, "const STRIDE: u32 = 17u;", `const STRIDE: u32 = ${stride}u;`);
  out = replaceRequired(out, "const THREADS: u32 = 16u;", `const THREADS: u32 = ${tileSize}u;`);
  out = out.replaceAll("array<f32, 16 * 17>", `array<f32, ${tileSize} * ${stride}>`);
  out = replaceRequired(
    out,
    "@compute @workgroup_size(16, 16)",
    `@compute @workgroup_size(${tileSize}, ${tileSize})`,
  );
  return out;
}
