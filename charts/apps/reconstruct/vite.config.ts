import path from 'node:path'
/** NXR_NEURO_PACKAGE: the core's WebAssembly face as built (the folder holding web.mjs), served where it was built, never bundled */
const neuro = process.env.NXR_NEURO_PACKAGE
if (!neuro) throw new Error('NXR_NEURO_PACKAGE: set it to the built @nxr/neuro folder (the one holding web.mjs)')
export default {
  root: __dirname,
  publicDir: path.resolve(__dirname, '../../public'),   // the colour maps' atlas
  define: { __NXR_NEURO__: JSON.stringify('/@fs' + path.resolve(neuro)) },
  server: { fs: { strict: false } },
  worker: { format: 'es' },
}
