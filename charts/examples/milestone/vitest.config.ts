import fs from 'node:fs'
import path from 'node:path'
import { defineConfig, mergeConfig } from 'vitest/config'
import gpu from '../../vitest.gpu.config'

/** the milestone's browser check: NXR_NEURO_PACKAGE (the built WebAssembly face), NXR_DATASET (a dataset folder; copied into the page's file system),
 *  NXR_SCREENSHOT (optional: where to write the figure). Run: npx vitest run -c examples/milestone/vitest.config.ts */
const neuro = process.env.NXR_NEURO_PACKAGE, dataset = process.env.NXR_DATASET
if (!neuro || !dataset) throw new Error('NXR_NEURO_PACKAGE and NXR_DATASET must be set')
const list = (dir: string, at = ''): string[] => fs.readdirSync(dir, { withFileTypes: true })
  .flatMap((e) => (e.isDirectory() ? list(path.join(dir, e.name), `${at}${e.name}/`) : [`${at}${e.name}`]))
const merged = mergeConfig(gpu, defineConfig({
  define: {
    __NXR_NEURO__: JSON.stringify('/@fs' + path.resolve(neuro)),
    __NXR_DATASET__: JSON.stringify({ root: '/@fs' + path.resolve(dataset), files: list(path.resolve(dataset)) }),
    __NXR_COLORMAPS__: JSON.stringify('/@fs' + path.resolve(__dirname, '../../public/colormaps/default')),
    __NXR_SCREENSHOT__: JSON.stringify(process.env.NXR_SCREENSHOT ?? ''),
  },
}))
merged.test!.include = ['examples/milestone/milestone.gpu.test.ts']   // this check only (merging would add the package's GPU tests)
export default merged
