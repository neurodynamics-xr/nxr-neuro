import path from 'node:path'
/** NXR_NEURO_PACKAGE: the core's WebAssembly face as built (the folder holding web.mjs), served where it was built, never bundled.
 *  NXR_SESSION_PORT: the native session's port (serve.py; default 8765), reached by the page at /api through this server. */
const neuro = process.env.NXR_NEURO_PACKAGE
if (!neuro) throw new Error('NXR_NEURO_PACKAGE: set it to the built @nxr/neuro folder (the one holding web.mjs)')
const port = process.env.NXR_SESSION_PORT ?? '8765'
export default {
  root: __dirname,
  publicDir: path.resolve(__dirname, '../../public'),   // the colour maps' atlas
  define: { __NXR_NEURO__: JSON.stringify('/@fs' + path.resolve(neuro)) },
  server: { fs: { strict: false }, proxy: { '/api': `http://127.0.0.1:${port}` } },
  worker: { format: 'es' },
  build: { rollupOptions: { input: { app: path.resolve(__dirname, 'index.html') } } },
}
