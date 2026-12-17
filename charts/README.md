# charts (`@nxr/charts`)

The rendering and GPU face of nxr-neuro, in TypeScript on three.js WebGPU. A MATLAB-style graphics-object system: a `Figure` owns `Axes`, an `Axes`
owns drawables (`Image`, `Line`, `Surface`, `Volume`, `Quiver`, `Lic`, glyphs, markers, ...) and illustrations (colorbar, legend, scale bar), with a shared
animation `Clock`, a self-contained colormap atlas (`public/colormaps`) and a render root that owns the WebGPU device (the renderer can be injected so
compute and storage buffers live outside it). `src/engine/tsl/describedOperator.ts` runs a described operator through three's TSL on the renderer the
charts draw with.

The package is being refactored onto nxr-neuro's four classes (Manifold, Field, Selection, Operator): a chart reads the same objects and the same
buffers as the core, instead of keeping classes of its own. Until that is done, parts of the object model here (`src/domain`, `src/objects`,
`src/field`, `src/selection`) carry their own names and are being mapped onto the four classes.

## Tests

Install once: `npm install` in this folder (three is a peer dependency and a dev dependency).

- Unit tests: `npx vitest run`
- GPU tests (`*.gpu.test.ts`): `npx vitest run -c vitest.gpu.config.ts <file>`, e.g. `src/engine/tsl/chartReadsResult.gpu.test.ts`.
  They run in headless Chrome with WebGPU through Playwright (installed Google Chrome, channel `chrome`; a real adapter, Metal on a Mac). Run one file at
  a time.

## Licence

BSD-3-Clause, as the rest of nxr-neuro.
