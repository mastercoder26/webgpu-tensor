import { BrowserGpuSession } from "../../benchmarks/browser_session.js";

/** Create a real Chromium/Metal WebGPU session for tests (never a shader-only mock). */
export async function createTestBrowserSession(): Promise<BrowserGpuSession> {
  return BrowserGpuSession.create();
}
