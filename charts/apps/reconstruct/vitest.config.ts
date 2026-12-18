import path from 'node:path'
import { defineConfig, mergeConfig } from 'vitest/config'
import gpu from '../../vitest.gpu.config'

/** the app's browser check: NXR_NEURO_PACKAGE (the built WebAssembly face), NXR_SCREENSHOT (optional: a folder for the screenshots).
 *  Run: npx vitest run -c apps/reconstruct/vitest.config.ts */
const neuro = process.env.NXR_NEURO_PACKAGE
if (!neuro) throw new Error('NXR_NEURO_PACKAGE must be set')
const merged = mergeConfig(gpu, defineConfig({
  define: {
    __NXR_NEURO__: JSON.stringify('/@fs' + path.resolve(neuro)),
    __NXR_COLORMAPS__: JSON.stringify('/@fs' + path.resolve(__dirname, '../../public/colormaps/default')),
    __NXR_SCREENSHOT__: JSON.stringify(process.env.NXR_SCREENSHOT ?? ''),
  },
  worker: { format: 'es' },
}))
merged.test!.include = ['apps/reconstruct/reconstruct.gpu.test.ts']
export default merged
