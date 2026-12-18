import path from 'node:path'
import { defineConfig, mergeConfig } from 'vitest/config'
import gpu from '../../vitest.gpu.config'

/** the TSL engine's parity check against the core's C++ engine: NXR_NEURO_PACKAGE (the built WebAssembly face, the folder holding web.mjs).
 *  Run: NXR_NEURO_PACKAGE=... npx vitest run -c examples/composition/vitest.config.ts */
const neuro = process.env.NXR_NEURO_PACKAGE
if (!neuro) throw new Error('NXR_NEURO_PACKAGE must be set')
const merged = mergeConfig(gpu, defineConfig({
  define: { __NXR_NEURO__: JSON.stringify('/@fs' + path.resolve(neuro)) },
}))
merged.test!.include = ['examples/composition/composition.gpu.test.ts']   // this check only (merging would add the package's GPU tests)
export default merged
