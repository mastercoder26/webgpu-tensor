import { createServer, type Server } from "node:http";
import { readFileSync } from "node:fs";
import type { AddressInfo } from "node:net";
import { chromium, type Browser, type Page } from "playwright";
import { buildBrowserHarness } from "../scripts/browser_harness_build.js";
import type { HarnessApi, HarnessInitResult } from "./harness_types.js";

const HTML = `<!doctype html>
<meta charset="utf-8">
<title>webgpu-tensor harness</title>
<script src="/browser_harness.js"></script>
`;

/** Running local browser session with the bundled library harness. */
export class BrowserGpuSession {
  readonly browser: Browser;
  readonly page: Page;
  readonly server: Server;
  readonly init: HarnessInitResult;
  readonly pageErrors: string[] = [];

  private constructor(browser: Browser, page: Page, server: Server, init: HarnessInitResult) {
    this.browser = browser;
    this.page = page;
    this.server = server;
    this.init = init;
    page.on("pageerror", (error) => this.pageErrors.push(String(error)));
  }

  static async create(): Promise<BrowserGpuSession> {
    const bundle = readFileSync(buildBrowserHarness(), "utf8");
    const server = createServer((req, res) => {
      if (req.url === "/browser_harness.js") {
        res.writeHead(200, { "content-type": "application/javascript; charset=utf-8" });
        res.end(bundle);
      } else {
        res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
        res.end(HTML);
      }
    });
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => resolve());
    });
    const port = (server.address() as AddressInfo).port;
    const browser = await chromium.launch({
      headless: true,
      args: [
        "--enable-unsafe-webgpu",
        "--ignore-gpu-blocklist",
        "--enable-features=Vulkan",
        "--use-angle=metal",
      ],
    });
    try {
      const page = await browser.newPage();
      await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "load" });
      await page.waitForFunction(() => {
        return (globalThis as unknown as { __webgpuTensorHarness?: unknown }).__webgpuTensorHarness !== undefined;
      });
      const init = (await page.evaluate(async () => {
        const api = (globalThis as unknown as { __webgpuTensorHarness: HarnessApi }).__webgpuTensorHarness;
        return api.init();
      })) as HarnessInitResult;
      if (init.adapterInfo.isFallbackAdapter !== false) {
        throw new Error(`expected a hardware WebGPU adapter, got ${JSON.stringify(init.adapterInfo)}`);
      }
      return new BrowserGpuSession(browser, page, server, init);
    } catch (error) {
      await browser.close();
      server.close();
      throw error;
    }
  }

  /** Invoke a serializable harness API method inside the browser page. */
  async call<K extends keyof HarnessApi>(
    method: K,
    ...args: Parameters<HarnessApi[K]>
  ): Promise<Awaited<ReturnType<HarnessApi[K]>>> {
    const result = await this.page.evaluate(async ([m, a]: readonly [string, unknown[]]) => {
      const api = (globalThis as unknown as {
        __webgpuTensorHarness: Record<string, (...xs: unknown[]) => Promise<unknown>>;
      }).__webgpuTensorHarness;
      const fn = api[m];
      if (!fn) throw new Error(`missing harness method ${m}`);
      return fn(...a);
    }, [method as string, args] as const);
    return result as Awaited<ReturnType<HarnessApi[K]>>;
  }

  async close(): Promise<void> {
    await this.browser.close();
    await new Promise<void>((resolve) => this.server.close(() => resolve()));
  }
}
