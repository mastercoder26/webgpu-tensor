import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { buildSync } from "esbuild";

const here = dirname(fileURLToPath(import.meta.url));
export const projectRoot = dirname(here);
export const browserHarnessOutfile = join(projectRoot, "dist-browser", "browser_harness.js");

/** Bundle the browser benchmark/test harness into a single dependency-free IIFE. */
export function buildBrowserHarness(): string {
  mkdirSync(dirname(browserHarnessOutfile), { recursive: true });
  buildSync({
    entryPoints: [join(projectRoot, "benchmarks", "browser_harness.ts")],
    outfile: browserHarnessOutfile,
    bundle: true,
    platform: "browser",
    format: "iife",
    target: "es2022",
    sourcemap: false,
    minify: true,
    logLevel: "silent",
  });
  return browserHarnessOutfile;
}
