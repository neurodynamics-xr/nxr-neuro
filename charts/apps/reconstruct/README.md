# Reconstruct: open a volume, reconstruct surfaces through the session, view them on the slices, save them back

A small app built from reusable components of the charts (`src/views`):

| Component | What it is |
|---|---|
| `volumeSlices.ts` | a volume as three slices and a 3-D view, a crosshair; each slice is the session's restriction (L-M14) run by the TSL engine on the volume held on the device once |
| `levelCurves.ts`, `surfaceOverlay.ts` | surfaces in 3-D and their level curves on the slices (L-DR03), following the crosshair; visibility and opacity |
| `pipelineRunner.ts` | named steps, each with where it ran (device, session, worker) and its time |
| `sessionWorker.ts` | the core's browser module in a Web Worker: a long geometry step does not block the page (the module has no threads, so it is not faster) |
| `saveResults.ts` | store through the session with the run's producer; `replace` only after the page has listed the conflicts and the user confirmed |

`standinPipeline.ts` is the pipeline the page runs until the released network's reader is in the core: from the volume's attributes a parametric white sphere, a pial by a formula
(TSL engine), then the repair of the pair and the thickness in the worker. `stepsFor(name)` is the one place a pipeline is chosen.

The page (a Chromium with WebGPU and File System Access; the folder is a dataset with a subject holding a volume and a field on it):

    NXR_NEURO_PACKAGE=<the built WebAssembly face, the folder holding web.mjs> npx vite apps/reconstruct

The check (headless Chrome; makes its own synthetic subject in the page's private file system; `NXR_SCREENSHOT` a folder for the images):

    NXR_NEURO_PACKAGE=... NXR_SCREENSHOT=<folder> npx vitest run -c apps/reconstruct/vitest.config.ts
