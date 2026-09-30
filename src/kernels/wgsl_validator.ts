/** Structured result for WGSL source validation. */
export interface WgslValidationResult {
  readonly valid: boolean;
  readonly errors: readonly string[];
  readonly warnings: readonly string[];
}

function stripComments(source: string): string {
  return source.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "");
}

/**
 * Dependency-free structural validation. This is intentionally conservative:
 * it catches empty sources, unbalanced delimiters, missing compute entries and
 * duplicate bindings before asking a WebGPU implementation to compile WGSL.
 */
export function validateWGSLStatic(source: string, label = "shader"): WgslValidationResult {
  const errors: string[] = [];
  const warnings: string[] = [];
  if (source.trim().length === 0) errors.push(`${label}: shader source is empty`);

  const stripped = stripComments(source);
  const pairs = new Map([
    ["}", "{"],
    [")", "("],
    ["]", "["],
  ]);
  const stack: string[] = [];
  for (const ch of stripped) {
    if (ch === "{" || ch === "(" || ch === "[") stack.push(ch);
    const expected = pairs.get(ch);
    if (expected !== undefined) {
      const actual = stack.pop();
      if (actual !== expected) {
        errors.push(`${label}: delimiter ${ch} does not match ${actual ?? "end of source"}`);
        break;
      }
    }
  }
  if (stack.length > 0) errors.push(`${label}: ${stack.length} delimiter(s) remain unclosed`);

  if (!/@compute\s/.test(stripped)) errors.push(`${label}: no @compute entry point found`);
  if (!/fn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(/.test(stripped)) {
    errors.push(`${label}: no function declaration found`);
  }

  const bindings = new Map<string, string>();
  const bindingRe = /@group\((\d+)\)\s*@binding\((\d+)\)\s*var(?:<[^>]+>)?\s+([A-Za-z_][A-Za-z0-9_]*)/g;
  for (const match of stripped.matchAll(bindingRe)) {
    const key = `${match[1]}:${match[2]}`;
    const previous = bindings.get(key);
    if (previous !== undefined) {
      errors.push(`${label}: duplicate group ${match[1]} binding ${match[2]} (${previous}, ${match[3]})`);
    } else {
      bindings.set(key, match[3]);
    }
  }

  if (/console\.log/.test(source)) warnings.push(`${label}: contains console.log`);
  return { valid: errors.length === 0, errors, warnings };
}

/** Compile WGSL with a real WebGPU device and collect compiler diagnostics. */
export async function validateWGSLWithDevice(
  device: GPUDevice,
  source: string,
  label = "shader",
): Promise<WgslValidationResult> {
  const staticResult = validateWGSLStatic(source, label);
  const module = device.createShaderModule({ label, code: source });
  const info = await module.getCompilationInfo();
  const errors = [...staticResult.errors];
  const warnings = [...staticResult.warnings];
  for (const message of info.messages) {
    const text = `${label}:${message.lineNum}:${message.linePos} ${message.message}`;
    if (message.type === "error") errors.push(text);
    else warnings.push(text);
  }
  return { valid: errors.length === 0, errors, warnings };
}

/** Compile or throw an Error containing all WGSL compiler diagnostics. */
export async function compileWGSL(
  device: GPUDevice,
  source: string,
  label = "shader",
): Promise<GPUShaderModule> {
  const result = await validateWGSLWithDevice(device, source, label);
  if (!result.valid) {
    throw new Error(`WGSL validation failed for ${label}:\n${result.errors.join("\n")}`);
  }
  return device.createShaderModule({ label, code: source });
}
