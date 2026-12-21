import { defineConfig } from 'vitest/config'

/**
 * The unit half only.
 *
 * The package's suite is split in two: `*.test.ts` is pure logic in Node, and `*.gpu.test.ts` needs headless Chromium
 * and a real adapter. The GPU half needs a browser provider and Chromium flags this
 * repository does not configure. Collected here it would fail
 * for the environment rather than for a defect.
 */
export default defineConfig({
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
    exclude: ['**/node_modules/**', 'src/**/*.gpu.test.ts'],
  },
})
