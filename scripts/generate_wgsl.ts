import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = dirname(here);
const wgslDir = join(root, "src", "kernels", "wgsl");
const outputPath = join(wgslDir, "generated.ts");

const files = readdirSync(wgslDir)
  .filter((name) => name.endsWith(".wgsl"))
  .sort();

const entries = files.map((file) => {
  const key = file.replace(/\.wgsl$/, "");
  const source = readFileSync(join(wgslDir, file), "utf8");
  return `  ${JSON.stringify(key)}: ${JSON.stringify(source)},`;
});

const generated = `// GENERATED FILE — do not edit by hand.
// Produced by scripts/generate_wgsl.ts so shader sources can be bundled for
// browsers without node:fs or nonstandard asset loaders.

export const GENERATED_WGSL_SOURCES = {
${entries.join("\n")}
} as const;

export type GeneratedShaderName = keyof typeof GENERATED_WGSL_SOURCES;
`;

writeFileSync(outputPath, generated, "utf8");
process.stdout.write(`generated ${outputPath} from ${files.length} WGSL files\n`);
