import { defineConfig } from 'vitest/config'

/**
 * The GPU half (`*.gpu.test.ts`): headless Chrome with WebGPU through Playwright, a real adapter (Metal on the Mac).
 * Run one file at a time: `npx vitest run -c vitest.gpu.config.ts src/engine/tsl`.
 */
export default defineConfig({
  server: { fs: { strict: false } },   // a test may write its page check to a path outside the repository (VITE_NXR_TSL_SCREENSHOT)
  test: {
    include: ['src/**/*.gpu.test.ts'],
    testTimeout: 60_000,
    browser: {
      enabled: true,
      provider: 'playwright',
      headless: true,
      screenshotFailures: false,
      instances: [{
        browser: 'chromium',
        launch: {
          channel: 'chrome',
          args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', ...(process.platform === 'darwin' ? ['--use-angle=metal'] : ['--enable-features=Vulkan'])],
        },
      }],
    },
  },
})
