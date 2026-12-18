import path from 'node:path'
import { defineConfig, mergeConfig } from 'vitest/config'
import gpu from '../../vitest.gpu.config'

/** the field-view check: FIELD_VIEW_EXPORT (the export folder), FIELD_VIEW_SHOTS (optional: a folder for the screenshots).
 *  Run: npx vitest run -c examples/field-view/vitest.config.ts */
const exported = process.env.FIELD_VIEW_EXPORT
if (!exported) throw new Error('FIELD_VIEW_EXPORT must be set')
const merged = mergeConfig(gpu, defineConfig({
  define: {
    __FIELD_VIEW_EXPORT__: JSON.stringify('/@fs' + path.resolve(exported)),
    __NXR_COLORMAPS__: JSON.stringify('/@fs' + path.resolve(__dirname, '../../public/colormaps/default')),
    __FIELD_VIEW_SHOTS__: JSON.stringify(process.env.FIELD_VIEW_SHOTS ?? ''),
  },
}))
merged.test!.include = [process.env.FIELD_VIEW_TEST ?? 'examples/field-view/fieldView.gpu.test.ts']
export default merged
