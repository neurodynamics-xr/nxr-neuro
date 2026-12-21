# charts (`@nxr/charts`)

The rendering and GPU face of nxr-neuro, in TypeScript on three.js WebGPU. A MATLAB-style graphics-object system: a `Figure` owns `Axes`, an `Axes`
owns drawables (`Image`, `Line`, `Surface`, `Volume`, `Quiver`, `Lic`, glyphs, markers, ...) and illustrations (colorbar, legend, scale bar), with a shared
animation `Clock`, a self-contained colormap atlas (`public/colormaps`) and a render root that owns the WebGPU device (the renderer can be injected so
compute and storage buffers live outside it). `src/engine/tsl/describedOperator.ts` runs a described operator, and `src/engine/tsl/describedComposition.ts` runs the session's description of a
composition (expression, threshold, add, multiply, maximum, dense, neighbour sum, restriction; a form it lacks is refused by name), through three's TSL on the
renderer the charts draw with; the held fields keep their own storage buffers, which a chart reads without a copy (`compositionObjects.ts`).

The package is typed against nxr-neuro's four classes (Manifold, Field, Selection, Operator; `src/objects/core.ts` re-exports the types of
`bindings/wasm-io/js/core.d.ts`, type only: the page loads the WebAssembly module and hands its objects in). `axes.draw(object, options)` chooses the
drawable from the object's attributes (a Field on a surface, a volume, points or a product of points and a line; a Selection; a Manifold alone) and
refuses a combination with no drawing, naming it. `src/objects/fromManifold.ts` is the one place a Manifold becomes what a drawable needs on the GPU
(a `Placement`: where each address sits). Colour map, range, opacity and visibility are options of the chart.

## Tests

Install once: `npm install` in this folder (three is a peer dependency and a dev dependency).

- Unit tests: `npx vitest run`; types: `npx tsc --noEmit -p .`
- GPU tests (`*.gpu.test.ts`): `npx vitest run -c vitest.gpu.config.ts <file>`, e.g. `src/engine/tsl/chartReadsResult.gpu.test.ts`.
- The TSL engine against the core's C++ engine (the same compositions through the WebAssembly face, compared within 2e-5 of the peak, and a timing of each
  kind of step on realistic shapes): `NXR_NEURO_PACKAGE=<the built WebAssembly face> npx vitest run -c examples/composition/vitest.config.ts`.
  They run in headless Chrome with WebGPU through Playwright (installed Google Chrome, channel `chrome`; a real adapter, Metal on a Mac). Run one file at
  a time.

## Licence

BSD-3-Clause, as the rest of nxr-neuro.
