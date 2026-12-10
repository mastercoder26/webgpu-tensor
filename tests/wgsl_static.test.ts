import { describe, expect, it } from "vitest";
import { SHADER_NAMES, WGSL_SOURCES } from "../src/kernels/wgsl/index.js";
import { validateWGSLStatic } from "../src/kernels/wgsl_validator.js";
import { specializeTiledMatmul } from "../src/backend/gpu_pipelines.js";

describe("WGSL source registry", () => {
  it("contains all required kernel sources", () => {
    for (const name of [
      "matmul_naive",
      "matmul_tiled",
      "matmul_register",
      "elementwise",
      "activations",
      "softmax",
      "layernorm",
      "rmsnorm",
      "attention_scores",
      "attention_output",
      "flash_attention",
    ]) {
      expect(SHADER_NAMES).toContain(name);
      expect(WGSL_SOURCES[name as keyof typeof WGSL_SOURCES].length).toBeGreaterThan(100);
    }
  });

  it("passes structural validation for every shader", () => {
    for (const name of SHADER_NAMES) {
      const result = validateWGSLStatic(WGSL_SOURCES[name], name);
      expect(result.errors, `${name}: ${result.errors.join("\n")}`).toEqual([]);
      expect(result.valid).toBe(true);
    }
  });

  it("specializes tiled matmul workgroup constants without leaving default values", () => {
    const s8 = specializeTiledMatmul(WGSL_SOURCES.matmul_tiled, 8);
    expect(s8).toContain("const TILE: u32 = 8u;");
    expect(s8).toContain("array<f32, 8 * 9>");
    expect(s8).toContain("@compute @workgroup_size(8, 8)");
    expect(validateWGSLStatic(s8, "matmul_tiled_8").valid).toBe(true);
  });
});
