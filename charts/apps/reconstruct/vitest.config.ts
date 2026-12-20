import path from 'node:path'
import { defineConfig, mergeConfig } from 'vitest/config'
import gpu from '../../vitest.gpu.config'

/** the app's browser check: NXR_NEURO_PACKAGE (the built WebAssembly face), NXR_SCREENSHOT (optional: a folder for the screenshots), NXR_PYTHON (optional:
 *  a Python with the core's binding; the native half of the check runs only with it), NXR_CHECK_FOLDER (optional: where its synthetic dataset is made).
 *  Run: npx vitest run -c apps/reconstruct/vitest.config.ts */
const neuro = process.env.NXR_NEURO_PACKAGE
if (!neuro) throw new Error('NXR_NEURO_PACKAGE must be set')
const merged = mergeConfig(gpu, defineConfig({
  define: {
    __NXR_NEURO__: JSON.stringify('/@fs' + path.resolve(neuro)),
    __NXR_COLORMAPS__: JSON.stringify('/@fs' + path.resolve(__dirname, '../../public/colormaps/default')),
    __NXR_SCREENSHOT__: JSON.stringify(process.env.NXR_SCREENSHOT ?? ''),
    __NXR_NATIVE__: JSON.stringify(!!process.env.NXR_PYTHON),
  },
  server: { proxy: { '/api': `http://127.0.0.1:${process.env.NXR_SESSION_PORT ?? '8799'}` } },
  worker: { format: 'es' },
}))
merged.test!.include = ['apps/reconstruct/reconstruct.gpu.test.ts', 'apps/reconstruct/barrier.gpu.test.ts']
if (process.env.NXR_PYTHON) merged.test!.globalSetup = [path.resolve(__dirname, 'native.setup.ts')]
export default merged
