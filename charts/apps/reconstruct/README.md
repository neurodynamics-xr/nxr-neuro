# The nxr-neuro app: open objects by their attributes

A small app built from reusable components of the charts (`src/views`, `src/spacetime`). It lists the objects of an opened container (a package of a
dataset: manifolds by kind, fields, operators, selections), each from its row only, with an icon chosen from its attributes. Clicking an object opens
the view the association table chooses for it; "open with" offers the other views that accept it. Every view is a window that closes; all views share
one chart session (its clock and renderer), so views with time move together.

## Launch

One command starts the core's native session (a small local server over the core's Python binding) and the page's server, then prints the address
to open in a Chromium with WebGPU:

    python apps/reconstruct/launch.py [--data <dataset folder>] [--objects <folder of object files> ...] --wasm <built WebAssembly face: the folder holding web.mjs> \
        [--templates <folder of released packages> ...] [--package name@version#content_hash] [--container <package name> ...] \
        [--port 8765] [--page-port 5173]

The Python is one with the core's binding installed (`bindings/python`). `--package` names the released model package the reconstruction opens by
reference; `--templates` the folder it is found in. `--container` limits the packages offered (default: every one of the dataset). Then open
`http://localhost:5173/`.

## Object files as containers

A folder of object files (`nxr_neuro.save_object` writes one object to a file of its own: a Zarr group, the object's rows in its `zarr.json`) is a container like a
package: `--objects <folder>` (repeatable) at launch, or "Open folder" in the side panel (a path on the machine of the native session). The server lists it
with `nxr_neuro.open_object_folder`: one small `zarr.json` a file, no array read (`test_serve_objects.py` makes every chunk file unreadable and lists the folder
all the same). Each object is put in the native session as a made object, so the tree, the icons, the association table and the views treat it as any other:
arrays are read by region from the file only when a view asks. A field whose manifold is embedded in its file, or beside it in the folder, is listed on it
(the embedded manifold is listed too, marked embedded); one whose manifold is in neither is listed with "cannot open" and the class, id and content hash of
the object it names, and opens as its card only. A field on a lattice volume opens its slices; the reconstruction action is offered only on a subject's package.

Why the native server and not the WebAssembly face: the page's WebAssembly module does not expose `open_object` or `ObjectFolder`, a browser-picked folder
reaches it only through a copy into its private file system, and the native server already is the session's pass-through for packages. It adds two routes
(`/api/objectfolder`, `/api/saveobject`) and no parser of the format: the format is read once, by the core.

"Save as object file" (the arrow beside each object of a native container) calls the core's `save_object` on the object in the native session and refuses with
the core's reason (an object whose rows are only in a package's database is refused: export it from the package). It is not offered for the runtime
container's objects: they live in the page's own session, whose WebAssembly face has no `save_object`.

## The association table (`viewTable.ts`)

| Object, by attributes | View | Tool |
|---|---|---|
| manifold, surface (positions and faces stored) | 3-D surface with its attribute card; the scalar fields on it are layers that colour it | geometry |
| field, scalars on a surface's vertices | its surface, coloured by it | geometry |
| field on a lattice volume | three slices and 3-D, with the reconstruction as its action | anatomy |
| manifold, lattice volume | slices of the first stored field on it | anatomy |
| operator | its card (from, to, kind, family, layout, sizes); its eigenvalue spectrum when it holds one | operators |
| manifold, surface (open with) | a synthetic space-time segment on it: the field at the clock's instant, the prism patch (a patch in its local chart, time upward, level surfaces of the phase), a kymograph along a path, a seed map (coherence, lag), traces with a stated paper speed | space-time |

A row is added only when its view exists. The icons (`icons.ts`) are placeholders drawn as inline SVG from one table (`GLYPHS`): points, line, surface,
lattice, volume mesh, line x line (an image grid), surface x line (a prism), other products; a field carries its manifold's icon with a badge for its
value (scalar, vector, complex, a form's degree); operators a function mark.

## The runtime container (`runtime.ts`)

The first entry of the container list, `runtime (made in the page)`, holds objects made in the page's own session from expressions, with no stored
data: the runtime test of the views. Its form names the operation each maker is and shows every parameter filled in.

| Maker | Operation |
|---|---|
| sphere | `parametric` on the icosahedral domain |
| torus, plane | `parametric` on a lattice domain; the torus is periodic along both axes (the domain's `periodic` option glues the last row to the first), so it has no seam and no boundary |
| volume | `Manifold.volume` |
| line | `Manifold.line` |
| product of two manifolds | `product` |
| field by formula | an `expression` operator run by the TSL engine |
| field spectrally on a lattice | `noise_field` (by its seed) or `delta_field` at the centre voxel, `lattice_fourier`, then `lattice_bank` with one member of the gain library |
| field spectrally on a surface | `eigensolve` and `exterior_calculus` (the vertex mass) of the surface, `noise_field` or `delta_field` on it, then `eigenmode_gain`: one shape of lambda of the gain library applied through the eigenmodes (analysis, gain, synthesis composed once) |
| distance ball | `make_selection`, distance form (centre, radius, heat time coefficient, boundary, mass) |
| span | `Selection.spans` |
| exterior calculus | `exterior_calculus` (d0, d1, the Hodge stars, the Laplacian) |
| an operator to a field | a composition run by the C++ engine in the page (`operations.execute`) |

Every object opens in its view; an object no other view accepts opens as its card.

## Where each step runs

The reconstruction is a list of named steps (`nativePipelines.ts`), each shown with where it ran:
- **native** (the core on the machine, through `serve.py`): opening the released model package by reference, the affine registration and the network
  (pipeline `reconstruct_cortex`), the surfaces made from the network's vertices on the template meshes, the white and pial repair, storing the start
  surfaces, the surface fit (pipeline `surface_fit`), the thickness;
- **page** (the core's WebAssembly face and the charts on WebGPU): the slices (the session's restriction on the volume held on the device once), the
  surfaces and their level curves on the slices, the space-time views' makes (selection by heat distance, the local chart, restriction to a path, the
  seed map).

**The network's engine** (the Reconstruct action's second choice): `native` (the default) runs the package's stored composition in the core's C++ engine by
the pipeline `reconstruct_cortex`; `page` runs the pipeline `register_to_package` (the registration's values, stated once: `reconstruct_cortex` runs it as the input its transition is made by), has the core
describe the stored composition (`POST /api/describe`: the definition read, the bindings made from the transition, the composition made, checked and described),
reads its arrays and input fields by id (`GET /api/described`), runs the description on the TSL engine on the charts' renderer, reads the held vertices back
once, and makes them a field in the native session (`POST /api/fieldvalues`), so the steps after it are the native path's. The description's check without a
browser: `python -m pytest apps/reconstruct/test_serve_describe.py`.

**The repair's engine** (`repairEngine` of the native options): `native` (the default) runs the whole white and pial repair in the core; `page` has the core
make the repair's start (`repair_white_pial` with `max_steps: 0`: the white untangled, the pial regrown outside it), reads the start and the network's
surfaces back, has the page's session describe the flow back toward the network's surfaces (the form `barrier_flow`, the white and the pial as one mesh),
runs it on the TSL engine (`runBarrierFlow`: the state on the device, the positions read back once), checks the result for crossings (`check_shells`) and
makes each surface's rows in the native session (`POST /api/fieldvalues`, `POST /api/surface`). The engine's parity with the core's flow:
`apps/reconstruct/barrier.gpu.test.ts`.

`serve.py` is a face: it forwards session operations, runs named pipelines, has the core describe a stored composition, and serves objects' attributes and
arrays by region; it computes nothing of its own. `standinPipeline.ts` keeps a pipeline that runs entirely in the page (no native session) for the check.

## The check

Headless Chrome; makes its own synthetic package in the page's private file system, and, when `NXR_PYTHON` names a Python with the core's binding, a
synthetic dataset (`synthetic_subject.py`) served by `serve.py`, on which the fit runs in the native core:

    NXR_NEURO_PACKAGE=... NXR_PYTHON=... [NXR_SCREENSHOT=<folder>] npx vitest run -c apps/reconstruct/vitest.config.ts

With `NXR_PYTHON` the check also writes synthetic object files (`synthetic_objects.py`: a surface, a field on it embedding it, a selection naming it, a lattice
field, a trace on a line, a dense operator, and in a second folder a field whose manifold is nowhere), opens both folders as containers, asserts the tree, the
default view of each object and the missing manifold's message, opens the views, and saves a field to a new object file and opens that folder. The listing's
check without a browser: `python -m pytest apps/reconstruct/test_serve_objects.py`.
