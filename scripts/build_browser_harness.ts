import { buildBrowserHarness } from "./browser_harness_build.js";

const outfile = buildBrowserHarness();
process.stdout.write(`built ${outfile}\n`);
