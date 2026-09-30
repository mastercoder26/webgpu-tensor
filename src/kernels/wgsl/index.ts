// WGSL shader registry. Sources are inlined by scripts/generate_wgsl.ts so the
// library is browser-bundleable without node:fs or nonstandard asset loaders.

import { GENERATED_WGSL_SOURCES } from "./generated.js";

export const WGSL_SOURCES = GENERATED_WGSL_SOURCES;
export type ShaderName = keyof typeof WGSL_SOURCES;
export const SHADER_NAMES = Object.keys(WGSL_SOURCES) as ShaderName[];
