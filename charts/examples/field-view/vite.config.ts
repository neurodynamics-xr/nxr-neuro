import path from 'node:path'
/** FIELD_VIEW_EXPORT: the folder holding scene.json and arrays.bin (the export script's output), served where it is */
const exported = process.env.FIELD_VIEW_EXPORT
if (!exported) throw new Error('FIELD_VIEW_EXPORT: set it to the export script\'s output folder')
export default {
  root: __dirname,
  publicDir: path.resolve(__dirname, '../../public'),   // the colour maps' atlas
  define: { __FIELD_VIEW_EXPORT__: JSON.stringify('/@fs' + path.resolve(exported)) },
  server: { fs: { strict: false } },
}
