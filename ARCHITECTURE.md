# Architecture of nxr-neuro

nxr-neuro is a set of libraries for spatiotemporal dynamics and flow: a general scientific analysis toolbox first (the four classes kept from storage to
rendering, Zarr storage, compute chains compiled from the objects' attributes before any data is read, several bindings and several compute engines, and
interactive charts that compute and draw on the GPU), with an attached neuro toolbox for neuroimaging, primarily MEG/EEG (file formats and importers,
anatomy, source imaging and the neuro pipelines). The general libraries never depend on the neuro toolbox. Today's folders do not yet follow that split
everywhere: neuroimaging formats and importers sit in `io/`, and the `anatomy` and `meeg` toolboxes in `compute/`; they move into the neuro toolbox. This document is the architecture every change must follow. It is
the first thing to read before contributing; the practical workflow (building, testing, adding a verb, style) is in `CONTRIBUTING.md`, and every verb and
method is described in `docs/reference.md`.

## The architecture is paramount

**Every change follows the architecture below. It is never broken. If a change seems to need breaking it, stop and ask the maintainers before writing any code;
a workaround, a "temporary" exception or a shortcut is a breach.** Every other rule in this file and in CONTRIBUTING.md applies inside it.

Four parts (resident store → device plan → passes / compute nodes → readback):
1. **Data loading (io).** Recordings come as blocks through the chunk service; stored nodes (kernels, surfaces, cross-spectra) are read by name.
   Nothing is computed here.
2. **Preparation and orchestration (host, `pipelines/`).** Select and match the inputs (e.g. the MEG channels a kernel uses, in its order); TYPE-CHECK
   everything before any data flows (field types ℝ/ℂ/ℍ, shapes, units, channels against kernel, surface against kernel, each node's output against the
   next node's input: a mismatch is refused with its reason); build the expression from the caller's request; bind the constants once (kernel, mesh
   operators, normals).
3. **The pipeline: an EXPRESSION of pure functions.** Each node is a pure function of matrices with typed input and output
   ports (in `compute/`, `meeg/`; the same function a test calls directly). Edges carry data from one node's output to the next node's input; per block
   the data flows through the expression. Nodes are POINTWISE: a reduction across time or space is never a node's own; it is a measurement over a
   partition (the cardinal rule below). The expression knows nothing of files, chunks or subjects, and decides nothing about which data it is given.
4. **Readback → io.** Outputs are gathered and either materialized (stored as Fields: frames, series, source maps) or reduced by the measurement
   functions over partition Selections (time and/or space), and stored by io with their provenance (the expression and its inputs), or handed to the next
   analysis.

**REDUCTIONS BELONG TO THE SELECTION SYSTEM.** This keeps the whole system modular and
composable.
- **A compute chain produces POINTWISE outputs:** values per element (vertex, channel) per sample (frame, segment). No step sums, averages or otherwise
  reduces across time or space on its own.
- **At the end of a chain, its outputs are either MATERIALIZED or REDUCED:**
  - materialized: stored as Fields (time frames, a time-resolved source map, a series);
  - reduced: through **partition Selections and the measurement functions**, the one reduction system (the
    measure registry, the lookup).
- **Time is partitioned as space is.** A chunk is a time partition (the chunk grid `<recording>_chunks` is a Selection), as are a window or a frame
  tiling. A reduction over time, over space, or both is a measurement over a partition, never a bespoke loop or accumulator.
- **A ratio of reduced quantities** (a power-weighted phase gradient = mean phase current / mean power; a speed; a travelling index; a normal share) is a
  **derived measure**, computed at read from its stored ingredients, as the lookup derives `sd` from `mean` and `mean_square`. Never a reduction of the
  ratio itself.
- **Names say what a function computes** (`phaseCurrent`, `power`, `phaseGradient`), never how the code is organised (`sums`, `readout`).
- **One measurement system, no competing definitions** (`docs/specs/2026-11-17-consolidation.md`). Every selection is made by one of five maker nodes
  (`grid.dyadic_surface`, `grid.time_grid`, `grid.bands`, `grid.product`, `selection.events.*`); every reduction is one of four operations, each with ONE
  implementation (`nxr::selection`: `reduce`, `roll_up`; `nxr::statistics`: `summarize`, `estimate`); values over a selection's members are a Field on its parts (a labelling's lookup table, a tiling's tiles), found by the measurement's key (a statistic is a
  Field on the spaces its axes are, in the object store below; schema 56's `selection_measurement` and `statistic` tables are still written and read, and are retired in the last step of the class switch); every measuring pipeline is the one `measure` definition fed by a field chain, its presets only named parameter sets.
  A retired name is refused with the name of what replaces it, never kept as an alias. Every selection parameter is a quantity with a unit in a named chart (a band
  in Hz, a tile in mm, a duration in s), never a bare level index; levels are resolved from quantities in closed form and recorded with the snapped quantity.
  **Roll-ups exist in io's query AND in compute**: each measure's merge rule (sum, max, min, mean via sum and count, ratios derived at read) is DATA in the measures
  registry, applied by io in SQL (for group analysis and statistical modelling: filters by selection, member, level in physical units, subject or group, and roll-ups
  through a grid's hierarchy and across subjects) and by compute in memory, with a parity test between the two, so there is one definition of each rule.
  **The glued cortex**: the imported mesh is the manifold of record; results made on the derived glued surface (Fields, selections, measurements) are restricted back
  to it for storage, export and display, the bridge dropped. **An operator a node builds** is stored through io with its provenance and found by its key, never held
  in a process-wide cache.

The detailed rules are below: the dependency table, **the architecture policy** (what each layer may decide), **pipelines as chains of passes over
blocks**, the chunk service, and the PR checklist. Design a new pipeline as its expression first (nodes, ports, inputs, outputs), and only then write code.

## Storage: arrays are files, the database is rows; nothing but array I/O costs (never broken)

- **Array bytes are never stored in SQLite.** Every chunk, shard and `zarr.json` is a file of the Zarr tree; `subject.sqlite`, `dataset.sqlite` and the
  catalogue hold rows only (metadata for search and discovery). Few files on a cluster come from Zarr sharding, never from a table of blobs.
- **Nothing but reading and writing arrays (and the computation) may cost time.** Opening, closing, planning, a cache lookup, replacing an output and
  recovery read only the rows they need, through an index: no scan of a whole table, no pass over every row of a subject, no all-against-all
  comparison, no hash of the whole package at a close (the content hash is made on request only). A per-element result is an array, not a row a value.
  A change that adds a cost which grows with the size of a subject is a defect.
- **A stored result is reused by what it is, never by the code that made it.** The cache key is the pipeline, its resolved parameters and its inputs; the
  code's version (release and commit) is recorded beside it in the provenance (`made_with`) and never compared. A result stored by another commit is reused.
- **A spans set's members are ONE array** `[k x 3]` float64 (start, stop, code; NaN no code) of the store, named by the selection's `params_json.spans_path`;
  no `selection_span` row is written. A store written before keeps its rows until its first writable open, which makes them arrays once; every reader
  (`selection::spans_of(db, store, id)`, the task layer's `spans`) takes both forms. A bundle carries the rows of the old form only: a reader of an array-form
  set reads its array.

## Objects are made from their properties; storing is optional (decided structure, 2026-12-11)

- **A Manifold or a Field is its properties plus one array source per array it has** (`nxr/io/classes/classes.h`). Reading the store is one way to make one
  (properties from its row, each array a STORE source read lazily and by region); the runtime constructors are the others: `Manifold::line` (count,
  spacing, unit), `Manifold::surface` (its mesh), `product` (its factors: the stored product when there is one, else a made one), `Field::made` (its
  values on any manifold). A made object has a UUIDv7 id (or a derivation's id), its rows in the process's memory store (the same rows a package's
  store keeps, so a made and a stored object answer their attributes the same way), and MEMORY sources that hold the caller's buffer without a copy, in
  its own dtype.
- **The other classes are made the same way**: a made Selection (`Selection::cells`, `spans`: its manifold and its one array), a made LABELLING
  (`Field::labelling`: an integer field, a code a cell, into its lookup table; the table is its PARTS, `Field::parts`, a points manifold whose point k
  is code k, its id the table's content), a made Operator (`Operator::made` dense, real or complex; `Operator::csr`; `Operator::function` of a declared
  form). MEASUREMENTS of a selection's parts are FIELDS on those parts (and on the rows' manifold when a part has a row of values): stored by `add
  measurements` or by the session (`keep_object`), read by `Subject::measurements` under the measurement's key (selection / measure / field / rows'
  manifold). Made points (`Manifold::points`) and complex fields (`Field::made` keeps
  complex64 / complex128; stored as their parts, read back as complex). Their maths lives where io and compute meet (`nxr/session/objects.h`): the
  selection algebra (union, intersection, difference, toggle) returning made selections, and the composition of linear Operators (`compose`), which an engine applies to a
  field from its description ("Decided structure (2026-12-16): one way to compute", below).
- **The stored eigenmodes are one object** (`Manifold::eigenmodes()` → `Eigenmodes`): the eigenvectors operator, the eigenvalue line, the eigenvalues field,
  the kinds labelling (an integer field: exact, harmonic, coexact), the triangulation and the surface solved on, and the solve's parameters, from rows only; its synthesis and analysis are operators
  whose engine form is compute's mode form (the constant, then the exact 0-form parts at unit vertex mass by default), built from the stored solve and its
  vertex mass, never re-solved.
- **A recording's rate, samples and channels are properties of its Field** (`rate`, `n_samples`, `n_channels`; `time_line()`, `channels()`), from the rows
  of the manifold it lies on; no sample is read.
- **Every consumer reads an array through the object** (`Node::array(name)`: shape, dtype, a region), never by a separate path for stored and made objects;
  every metadata-based step (the grid's structure, `filterbank_of`, type checks) works on both.
- **Storing a made object** (the session's `store`) writes its memory sources under its id, a product's factors and a field's manifold first, then switches
  its sources to the store: the same instance, the same id.
- **Where an object is written is the caller's choice, never a definition's or a node's** (the STORE OPTION, `nxr/io/store_option.h`): every run (the
  command line's `--store NAME=VALUE`, `--store-default`, `--store-intermediates`; Python's and the session's `run_pipeline(store=...)`; the web app's
  pipeline call) takes, for any object it makes, by the name the definition gives it, `subject` (written to the subject package), `session` (held in the
  session's objects in play, written later by `store`) or `run` (held for the run only). The default: what the definition gives back (`outputs:`) is
  written, the intermediates are held for the run. A definition's `outputs:` says what a pipeline gives back, not where it goes; a node computes and
  never writes, offers to write or decides what is written: an operator a step composes once (a fused kernel, a mode operator's parts) is an ordinary
  output, written under its key by the same option. The option is never part of a cache key, a derivation or an id: an object has the same id written,
  held or not made yet.
- **A written object's unwritten inputs are kept as RECIPES**: their rows and derivation, no arrays, so the store never names an input it has no row
  for and every object answers its attributes from its rows. A recipe is never a cache hit; written later, it is filled in place under the same id; a
  manifold a written object lies on is written with it. A session run that needs a recipe's values makes it again from its derivation or refuses, by the
  caller's `missing` option (`recompute`, the default, or `refuse`), saying the recipe and the bytes it makes either way.
- **Copies of a session are kept identical by messages over a transport** (`nxr/session/replica.h`; docs/specs/2026-12-12-replica-protocol.md): one copy
  orders (the sequencer, holding the write handle) and echoes every operation numbered; the others propose and apply the echoes; arrays travel once under
  their id or are read by region or grid cell. The protocol knows no host: a host is a binding plus a transport (`send`, `receive`, `closed`).
  Only the sequencer writes: a follower ADOPTS what a store wrote (a made object it makes from its description and arrays, sent once). A copy that reads
  no dataset makes the objects in play from their ROWS, sent by its sequencer (`Subject::remote`, `Subject::describe`): an object is made from its
  properties, and a file is one way to supply them.
- **The grid belongs to the manifold**: a line's or a lattice's grid is closed form, from its rows; a surface's (a graph manifold's) tree is stored ON
  the manifold, made by the writer when the manifold is stored: its codes and order beside the positions in the manifold's node, its record (method,
  version, depth, slots, pieces, occupied cells of each level, measure) in the manifold's row. Its structure (levels, scales) is read from the row
  alone on any copy; its grid reads the codes (one small integer array) and the geometry only when a step first needs it. A manifold stored before
  grids were stored with it gets its grid once (io's `add_grid`, the session's `store_grid_tree`). That the method remakes the stored tree is a
  test's check, not every open's.
- **A filterbank with one member is a filter**: one grid level gives the all-pass filter of its kind (time, graph, joint), and the gains are evaluated for
  the members asked only.

## The stored chunk FFT; filters in the frequency domain (decided structure)

- **A recording's FFT is stored, at full resolution, and read.** The pipeline `rfft` stores each chunk's transform with its overlap, every bin from 0 to
  Nyquist, for the whole recording; a pipeline that needs the spectrum reads the chunks and bins it needs (`region:`), and one that finds none stored runs
  `rfft` first (`made_by … span: recording`). No pipeline computes a private FFT of the same samples.
- **A filter defaults to the frequency domain.** `bandpass`, `bandstop`, `highpass`, `lowpass` and `notch` take `domain: frequency | time`. Frequency (the
  default) stores the design's zero-phase gain on the stored FFT's bins (`spectral.filter_gain`, the statistic `<name>_gain`) and writes no recording; a reader
  applies it on read (the bins times the gain, one inverse: `bandSignal`). The design must reach no further than the FFT's overlap (refused otherwise).
  `gain_from: frequency_line` (default `stored_fft`) makes the same gain from the recording's sampling rate and the chunk transform's `overlap_samples`, `transform_samples` and
  `frequency_span` alone: no sample is read and no FFT is made or stored; the gain records the same producer fields.
  Time writes the filtered recording, as before.
- **A band's analytic signal reads the stored FFT too.** `band_analytic` (and the chains composing it: `cortical_band`, `band_outer`, the `measure` presets) takes
  `domain: frequency | time`. Frequency (the default) reads the recording's stored chunk FFT for the run's chunks and the bins of `frequency_span`, applies the
  projector of its `operators.projector` step to its bins, and inverts each band's gain (`spectral.analytic_stored`): no
  sample is read and no transform computed. A band whose gain is still there at the edge of the bins read is refused. Time transforms each block with its overlap.

## Inputs made first (decided structure)

- **An input a pipeline needs and finds missing is made first, by its own pipeline, as its own run** (`made_by: {pipeline, with}`). `span: recording` (the stored chunk FFT) is
  PRECOMPUTED ONCE: a stored one made with exactly the parameters this run would make it with is read as it is and its pipeline is not run at all (never re-made over
  runs or chunk loops); missing, or made otherwise (another overlap, transform or frequency span), it is made once over the whole recording, replacing the other; `span: whole` makes it over the whole recording only when none is stored and never replaces it (a
  maker that needs a span: a time grid). A value of `with` may name an input of the run (`"{recording} atoms q12"`) or a parameter (`${surface}`); a related input resolves with
  the inputs it names. `sensor_flow` makes its whole chain this way from one command (the sensor surface on the channels picked, its solve, the atoms and bands, their
  products, the time grid and cells, the FFT), every value stated as a parameter.
- **A name never says `null`**: a name template that names an input the run has none of, or a parameter left null, is refused (give the name).

## Projectors are a step of the pipeline (decided structure)

> **LEGACY (deprecated 2026-12-21):** this section describes the node and pipeline-runner route, which is retired. The one way is "Decided structure (2026-12-16): one way to compute" below and `docs/system.md`. Do not build on it; it is rewritten once the session runs every composition.

- **The runner reads the samples as recorded.** It applies no projector (SSP, ICA) on load; an FFT, a filter or any other node does only what it is named for.
- **A pipeline that projects says so.** `project: true` on its recording input writes out two steps: `operators.projector` composes the projectors the run chose
  (`--projectors active | none | NAME,...`, default active, Brainstorm's rule: the status-1 SSP vectors stacked and re-orthogonalised) into one operator P
  [channels x channels], and `operators.project` applies it at the head of the chunk loop (y = P x). A reader of the stored FFT applies P to the bins instead
  (`spectral.analytic_stored`'s `projector`) or composes it into its operator first (`spectral.apply_to_spectra`: O P). What was applied is in the run's provenance
  (`run.projectors`) and its cache key.

## Compose first; never transform an outer product (never broken)

How every computation is ordered, in compute nodes, pipelines and any executor of the same graphs alike:
1. **Compose linear operators first.** A chain of linear maps (a kernel, an analysis onto eigenmodes, gains on a level, a synthesis) is multiplied into
   one operator at its smallest size and applied once; nothing re-applies the chain per segment, per cell or per frame.
2. **Never form an outer product to transform it.** A single sample's or segment's cross-spectrum x xᴴ holds nothing more than x, and
   A (x xᴴ) Aᴴ = (A x)(A x)ᴴ: transform the coefficients. A matrix is formed only as a SUM (over samples, segments, bins), which holds what no single
   vector does.
3. **No round trip that does (almost) nothing.** An analysis followed by a synthesis over (nearly) a whole basis is (nearly) the identity; only what
   changes something (gains on a level) is applied.
4. **State every intermediate's size and rank and the order of the products before building**, and keep the cheapest order.
5. **The forward transform is io's and compute's**: recordings are read and transformed (decimation, the chunk's FFT with its overlap) by nxr-neuro, not
   re-implemented by a client.
The runner (and any executor of the same graphs) checks a plan's sizes, ranks and costs and refuses one that transforms an outer product it could
apply to vectors, applies two linear operators without composing them, or costs more than the cheapest order of the same products.

## Layout and the dependency rule (never broken)

| folder | library | may depend on |
|---|---|---|
| `compute/` | `nxr_compute` | Eigen, Spectra, geometry-central, pocketfft (vendored). **Mathematics lives here, never in io; the toolbox may call io (and io the toolbox), with no link cycle.** Its own guide: `compute/CONTRIBUTING.md` |
| `io/` (`io/formats/`: `nxr_io_formats`, pure file formats) | `nxr_io` | SQLite, zstd/blosc/zlib, matio, HDF5, nlohmann/json, rapidyaml (vendored; 2026-11-12). **Mathematics lives in the toolbox, never in io**: io may call toolbox functions (today header-only ones, such as the operations library's declarations in `nxr/core/operation.h` and the Kunneth product in `nxr/core/kunneth.h`, reached through the `nxr_operations` include path), and the toolbox may call io; the two must not form a link cycle (a toolbox library never links an io library that links it back) |
| `core/` (`compute/src/core/parallel.cpp`, `linear_algebra/` algebra, congruence and pcg, `optimisation/fminsearch.cpp`) | `nxr_core` | Eigen and the platform's threads only (added 2026-11-17): core types, errors, cancellation, progress, parallel, general algebra (congruence, row scaling) and the general solvers of optimisation. **No file I/O, never `compute`, `meeg` or `io`.** Linked by `nxr_compute` and `nxr_meeg` |
| `meeg/` | `nxr_meeg` | Eigen and `nxr_core` (amended 2026-11-17): the MEG and EEG toolbox (layer 2) in its parts, one header folder each: `kernels/` (head and forward models, whitening, depth weighting, minimum norm, LCMV), `mapping/` (a kernel applied to sensor data), `analysis/` (analysis of source maps: scouts); its sensor space (`sensors/`: channel positions, the EEG montage) needs geometry and is compiled in `nxr_compute` under `nxr/meeg/sensors/`. Mathematics is never written here: a covariance, a resolution of a linear map, a fit come from the mathematics layer, called with the toolbox's arrays. **No file I/O, never `compute` or `io`** (the pipelines hand it arrays) |
| `pipelines/expression/` | `nxr_expression` | **Deprecated (2026-12-16): computation is the session's (`session/`); nothing new is built on this library, kept until the session's operations replace its callers.** `compute`, `meeg`, Eigen, nlohmann/json (amended 2026-11-17). **No file I/O, never `io`**: the expression checker and executor (a computation is an EXPRESSION of nodes; its written form is a definition), which knows arrays and parameters only |
| `pipelines/` | `nxr_pipelines` | `compute`, `io` (**only io's task API**, `nxr/io/task/`, plus the chunk service), `meeg`: **the only place they meet**. Its definitions are the mathematics' own (`definitions/*.yaml`) and THE METHODS, by family (`definitions/<family>/`: `flow`, `opticalflow`, `bursts`, `meeg`) |
| `session/` | `nxr_session` | `compute` (whose `grids` toolbox holds every manifold's grid, from its count and spacing; amended 2026-12-11: `nxr_grid` folded into it), io's classes and task API, the pipelines' face; above the pipelines like `cli/`, so compute and io still meet only in `pipelines/` (amended 2026-12-11) |
| `cli/` | `nxr-neuro` | argument parsing and output only, with no maths and no SQL: each command parses, makes ONE call to its library function (`io/include/nxr/io/task/commands.h`, or `pipelines/include/nxr/pipelines/face.h` for a command that needs compute) and prints its result; the bindings call the same functions |
| `bindings/` | MEX, Node, wasm, Python | every library (`compute`, `meeg`, `io`, `pipelines`), as `cli/` does: **faces only**. A binding converts arguments and results and calls the library, with no maths, no SQL and no logic of its own (amended 2026-11-17: the earlier "`compute` only" came from the old nxr-compute repository) |

## The architecture policy: three layers, each knowing only its own job

Code that needs to know another layer's business is in the wrong place. **Compute** transforms matrices, **data** loads and stores, **orchestration**
composes what the caller asks for. The dependency table says what a library may import; this says what each layer may decide.

1. **Compute (`compute/`, `meeg/`): functions of matrices.**
   - In: arrays and the parameters of the maths. Out: arrays. Nothing else.
   - A function never reads or writes a file or a row, never knows where an input came from (a recording, a stored cross-spectrum, a kernel, a
     synthetic array), never knows about chunks, spans or the run's time window, and never picks its own input.
   - No mode options that only choose inputs or time handling (`signal=normal|ambient`, `mode=frames|average`): the caller passes a different input,
     or calls the function more times.
   - No function reduces across time or space: reductions are measurements over partition Selections (the cardinal rule, top of this file).
   - General algebra stays general (e.g. A M Aᴴ on a sparsity pattern), its own function, never buried inside a domain function.
   - The test: the function can be called with a matrix made anywhere.
2. **Data (`io/`): loading and storing.**
   - Recordings are read only through the chunk service (span, overlap, chunks, the job). Stored nodes are read by name; results are written with their
     provenance and cache key.
   - Data never does maths beyond decoding, and never decides what a run computes.
3. **Orchestration (`pipelines/`, `cli/`): composition only.**
   - A pipeline is a chain: named inputs (from io) → compute steps → named outputs (to io).
   - Which inputs and which steps are the caller's request, named on the command line. A pipeline never hard-wires a source ("always the stored sensor
     cross-spectrum"), a signal, or a span.
   - Orchestration never loops over samples or chunks (the chunk service's job), never does maths (compute's), never knows file layouts (io's).
   - Defaults exist only for a method's reference parameters (the method rule: Brainstorm's bands, Welch's window), never for which data is used.
   - The command line parses and prints. It composes nothing the library doesn't.
4. **Reuse before building.** Before building a loading, looping, orchestration or compute structure, look for the one nxr-neuro already has and
   extend it; never build a second one beside it.
5. **Before every PR, each answer must be yes** (and the PR description says so):
   - Can each new compute function be called with a matrix from anywhere?
   - Can the pipeline run the same chain on another input of the same kind just by naming it?
   - Is every loop over samples or chunks, and every file access, inside io?
   - Is every choice of which data (signal, source, span) made by the caller, not inside a function?
6. **Enforced by** the dependency table, the layering guard tests (`cmake/check_layering.cmake`: recordings read only by the chunk service; no io
   include in `meeg/` (the Eigen-only library); `layering_sql_only_in_io`: SQL, `database.h` and `nxr/io/records/` only inside io; `layering_nodes_without_io` (node purity, not layering: a node is a pure function on what it is handed, and only the runner reads and writes): the registered nodes include no io header and hold no
   database, subject, dataset or file: what a node needs beside its inputs is bound by the runner and handed over as data, `nxr::pipelines::expression::Bound`), and the checklist in each PR.

**Pipelines are chains of passes over blocks.** Design every pipeline as a device chain, so the same expression runs on a CPU or a GPU, in nxr-neuro or
in a program that reads it, with no redesign.
- **Host: loading and orchestration.** The chunk service (residency, the chunk loop, the overlap) delivers blocks; the
  orchestration picks the chain from the caller's request and runs it block by block.
- **Device: the chain.** An ordered series of pure stages, each a pass over a block (a chunk plus its overlap):
  - members (a linear spatial map) → filter (zero-phase sections, a band, a Meyer or Morlet wavelet band) → transform (none · envelope ·
    wavelet power or complex · spectrum, with the output shapes `xt`, `xft`, `xf`);
  - a linear map (a kernel, a form's operator) reads the chain BEFORE any non-linear transform (D106); consecutive linear maps of the rows are composed ONCE
    into one operator (the type system's compose move: a kernel's `pre_operator`, e.g. a surrogate's zero-lag mixing, which commutes with the per-channel time
    filters before it), and a value that awaits its operator reaches no non-linear step or reduction before it is applied (`docs/specs/2026-11-17-surrogates.md`);
  - then the field's forms and the measures (reductions as sums folded across blocks).
  - State carried between blocks is an accumulator, as a device chain's is.
- **Readback (gather):** the chain's outputs come back to the host, which stores them (io) or hands them to the next analysis.
- A new pipeline is first written as its chain (stages, inputs, outputs) before any code.
- The chain is an EXPRESSION of pure nodes with typed ports (the paramount architecture, top of this file); its executor is generic: it validates types,
  binds constants, runs the nodes over each block, folds reducing nodes and gathers outputs, with no analysis-specific code.

**Recordings are read only by io's chunk service.**
- `io/include/nxr/io/chunk_loop.h` is the one place a recording is loaded and looped over: the span of a run (always stated by the caller; never defaulted), whole chunks read in order, one at a time with bounded memory,
  the rows asked for, the bad-sample mask, progress.
- A pipeline only declares what it reads (the recording, its rows, its span: `span_of`, `source_of`) and passes a `visit` that folds each chunk into its accumulators.
  A run that makes its own values from the sample index (a surrogate draw) declares the recording `read: shape`: the service hands the shape and the good samples, never a sample
  (`shape_source_of`); only a node that reads no sample (`reads_shape_only`) may take it.
  It never opens a recording's array, loops over its samples, or works out chunks.
- Compute (`compute/`, `meeg/`) receives a data matrix and never knows its size or where it came from.
- Enforced by the test `layering_recordings_read_by_chunk_service` (`cmake/check_layering.cmake`). A new recording reader goes through the service, never around the guard.

## Decided structure (2026-12-16): one way to compute, from the objects to a drawn result

A computation is made of OPERATORS, all of ONE class (`io/include/nxr/io/classes/classes.h`, `Operator`), stored, made or a function alike. An
Operator is its FORM (the program each engine runs by name: `dense`, `sparse`, `convolution`, `add`, `multiply`, `maximum`, `neighbour_sum`,
`sample_at_points`, `channel_map`, `reduce`, ...), its BOUND ARGUMENTS (arrays by role; numbers in its params) and its ATTRIBUTES (library id, linear or not, from and to
manifold and cells, value types), copied from the declaration of the operation that names the form (`findOperationOfForm`), never typed by hand.
Making an Operator of a form no operation declares, or on manifolds whose kind does not fit the declaration, is refused. Only linear Operators
compose (`nxr::session::compose`), and their composition is an Operator. The C++ engine's realisation of the linear forms (compute's
`nxr::operators::LinearOperator`, reached through `nxr::session::linear`) is internal: compute never sees io's classes, so the class with attributes
lives in io and the engine's forms stay behind it; no binding exposes the engine's type.

TWO PHASES: PROCURE, THEN COMPILE AND RUN. Geometry and sparse operations (triangulations, exterior calculus, eigensolves, sparse operators, the
selections and fields a pipeline reads) are made on the CPU by the session's makes and kept in the store, where later runs find them by how they were
made. A pipeline whose input is missing procures it first, on the CPU (an eigensolve before anything that reads eigenmodes). Only then is the
composition checked and described, from the procured objects' attributes. The GPU engines (PyTorch, TSL, WebGPU) run dense and spectral forms only: a
sparse operator is marked `cpu_only` in the description, and a run of it on any device but `cpu` is refused before anything is uploaded.

A COMPOSITION is Operators applied to Fields by id (`session/include/nxr/session/describe.h`). There is ONE `check_fits` and ONE `describe`, both over
the session's objects: `check_fits` checks every Operator on attributes (its form declared, its inputs present and on its from manifold, its manifold
kind the declaration's, its shapes, its result on its to manifold; nothing is read, wherever the values are) and returns the fields; `describe`
composes consecutive linear Operators first (recorded under `composed`) and writes THE document an engine runs (`$defs.description`, version 1:
arrays by id, fields, operators each with its form, library id, linearity and whether it is stored, the fields held, the bytes). A field's values are
[cells x channels]. The session's `run` operation (a description and a device) is proposed, sequenced and logged like any operation; the copy that
holds an engine for the device (`set_engine`) applies it: `admit_run` first (its bytes against the device's budget), then the held outputs are put
back as made objects. The result is a field whose array is held where the engine wrote it (its GPU source), read back only when asked. Every other
route is deprecated and warns: the expression checker and executor (`pipelines/expression`), and `Operator.apply` (computed on the CPU outside the
description). A layering test (`layering_expression_users`) refuses new users of `pipelines/expression`.

A MEASUREMENT IS AN OPERATION, NOT A PIPELINE (2026-12-21). Reducing a field over the members of a selection (L-ME01: a sum, mean or other merge
rule per member, and the roll-up of those values across a grid's levels or onto the whole) is one Operator of the form `reduce`, applied in a
composition like any other. The definition `measure` bundles that operation with jobs that are not the measurement: making the selection it is over,
running a chain in front of it, a pointwise form, the roll-up and summaries. It is not extended or repaired as a pipeline. Each of those jobs becomes
its own object or Operator in the session: the selection an object made from its attributes (including "the whole" a roll-up targets), the chain a
composition, the roll-up the same operation onto the coarser selection, and storing the result the io option every object has.

## Decided structure (2026-12-16): the operations library is declared in code

Every operation of the library that this repository realises is DECLARED with the operator attributes (`compute/include/nxr/core/operation.h`,
the list in `compute/src/core/operation_library.cpp`): its library id (`L-...`), name, ONE family (what it changes), its HOME toolbox and that
toolbox's layer (0 mathematics: linear algebra, signal processing, statistics, optimisation; 1 spaces: geometry, exterior calculus, spectral geometry,
grids and selections; 2 domain compositions: anatomy, MEG and EEG; 3 analyses), tags from a controlled list, its two ends (manifold kind, cells, value
type), linear or not, its forms per basis (the cell form and the spectral form, each with where it is exact and the functions that realise it; the cell
form is never a duplicate of the spectral one) and its realisations per engine (C++ here with the function and its file; other engines by name). The
library's table is written from the declarations (`libraryTable`), and the bindings read the same list (`nxr_neuro.operations`; WebAssembly
`operators.operationLibrary` / `operators.findOperation` / `operators.libraryTable`). A new operation, or a new realisation of one, adds or extends its declaration in the same change; the test
`test_operation_library` keeps the declarations consistent (controlled lists, layers, every named function present in its file).

## Decided structure (2026-12-17): the object store; four classes and nothing else

Each subject package holds an OBJECT STORE beside its schema-56 database (`store.sqlite`, `io/schema/store.sql`, format 103;
`io/include/nxr/io/object_store.h`). Schema 56 is still written beside it and the classes read the store; its tables `statistic` and `selection_measurement` are retired in the last step of the class switch. The writers keep the store when they close
(`subject_package.cpp`): each write's changed rows are mapped before its commit and kept after it. A write with a row the store cannot keep (a
complete row whose array is missing) is refused at its commit, naming the row and the reason; a keep that fails after a commit is reported and tried
again at the next one. The store is never set aside for one row. `nxr-neuro migrate store` makes or remakes it for a package written before.
- **Four classes, one base.** Every row of `object` is a Manifold, Field, Selection or Operator, and is either MADE (the Operator that made it, its
  `input` rows by slot, its `parameters`, `code_version` and `output`) or IMPORTED (`import_source`): exactly one, enforced by CHECKs. How an object
  was made is part of the object; there is no separate derivation or realisation table. Names are `ref` rows (subject, acquisition, name);
  an object of another package is named with its `home`.
- **Cells are rows.** `cells(manifold_id, degree, dual, n)` lists a manifold's cells; the `factor` rows (a product's factors, and the cells a Field lives on), an Operator's ends (`in_` and
  `out_` manifold, degree, dual, value structure) reference them by a composite key, so a degree or a dual a manifold does not
  have cannot be named. Every other table is a controlled list (value structures, number systems, bundles, families, toolboxes, layouts, dtypes).
- **A statistic is a Field** on the product of the spaces its axes are, made by the Operator that estimated it; there is no statistic class. (New statistics are still written to the table until the last step of the class switch.)
  The conversion places each schema-56 axis: a manifold of the axis's size; a selection's parts (a pick's members, made by restriction); a stated
  consecutive range of another manifold (a Selection, the Field on its members); listed chunk windows (the tiles of the line's tiling); a last axis
  of named components (the Field's channels); listed values (a line when evenly spaced, else points); an index axis (an index line). What
  cannot be placed is left out with its reason. A converted statistic keeps how schema 56 described it (`import_source.made_as`).
- **One object per content.** Manifolds of equal content are one object (content-keyed), so axes repeated by many statistics are stored once.
- **Queries read rows through indexes** (`io/include/nxr/io/store/`: `column.h`, `query.h`, `orm.h`): `orm::query<Class>(db).filter(...)`; an
  object's properties come from its rows (`properties_of`), never from its arrays.
- **Fields from formulas.** The form `expression` (L-P11) makes a Field from a formula in its manifold's coordinates: a line's dimension (`time`),
  a volume's `i j k` and `x y z` (millimetres, through `voxel_to_mm`), points' `x y z`; a coordinate the manifold does not have is refused by
  `check_fits`. With `threshold` (L-S05: the cells with values in `[low, high)`, or in a set of codes) and `laplacian` (L-E02: `D - A` of a line's or
  a lattice's grid graph), a field is defined, operated on and selected from in one composition, run by the C++ engine
  (`session/src/cpu_engine.cpp`) and reached from Python as `nxr_neuro.operations.execute(composition)`.
- **Drawing reads the same attributes.** A chart receives each object's description once, in these attribute names (kind, rank, cells, coordinate
  system, unit, a line's origin and spacing, a volume's shape and `voxel_to_mm`, a product's factors; a Field's cells, value type and components),
  and builds what it draws on from it; nothing between the store and the chart re-derives an attribute from an array.

## Decided structure (2026-11-17): data access, verbs, pipelines, faces

> **LEGACY (deprecated 2026-12-21):** this section describes the node and pipeline-runner route, which is retired. The one way is "Decided structure (2026-12-16): one way to compute" below and `docs/system.md`. Do not build on it; it is rewritten once the session runs every composition.

These rules complete the three layers above. Some of the code is still being migrated to them (see "Transition" at the end of this section); new code
follows them from the start, and no change may move existing code further from them.

**1. Data access: io in two levels** (spec `docs/specs/2026-11-17-io-record-api.md`).
- **Inside io: the repositories** (`nxr::io::records`: row structs, `Where` filters, read/list/find/create/update/remove). Only io, the WebAssembly binding of io (`bindings/wasm-io`) and io's own tests and record tools use them.
- **For everyone else: io's task API** (`nxr/io/task/`), named by task, never as rows: **find** inputs (by kind, relation, parameters; one match or a
  clear error), **open** arrays for streaming, **commit** a result as one atomic unit (rows, arrays, provenance, cache key and measurements together, or
  nothing), **look up the cache**, **query measurements** (selections, members, levels in physical units, subjects and groups; roll-ups through a grid's hierarchy and across subjects, in SQL, with each measure's merge rule read from the registry: the same rule compute applies in memory, checked by a parity test).
- **Only io writes SQL or includes `database.h` or a `records/` header.** Pipelines and the command line never name a row, a table or a column.
- The SQLite engine is always the pinned amalgamation built with the project, never the system's.

**2. Two verbs, the same in every face** (spec `docs/specs/2026-11-17-compute-and-run.md`).
- **`compute`** applies a NODE or an EXPRESSION of nodes to data handed to it: arrays in Python and MATLAB; files in and out on the command line (with a
  provenance sidecar). It finds nothing and stores nothing in a dataset. What can be computed alone is exactly what can be chained in a definition: the
  list comes from the node registry.
- **`run`** runs a PIPELINE on a subject: it finds the inputs, streams the stated time range chunk by chunk, and stores the outputs with provenance and
  cache key. That is all it does: io around the expression.
- The command line, the Python wheel and the MATLAB binding have the same verbs and names (`nxr-neuro compute …` = `nxr.compute.…`; `nxr-neuro run …`
  = `nxr.run(…)`), plus `io` readers in the bindings.

**3. Every pipeline is a definition.**
- A pipeline is a YAML definition: its inputs, parameters (each with meaning, default and unit, from which `run <pipeline> --help` is generated),
  steps wired port to port, and outputs. Built-in pipelines ship as definitions in `pipelines/definitions/`; users write their own.
- **List ports** (accepted 2026-11-20): a node input declared `many` (`nxr::expression::PortSpec::many`) takes a list of values in order, wired `<port>.0`, `<port>.1`, ... A definition writes
  it `in: {<port>: {for: {band: $band_names}, each: "spectrum_{band}"}}`, written out in the list's order before anything else reads the definition; the node reads them with
  `nxr::expression::many_inputs`. It is how one node takes one value per member of a set whose size is a parameter (the bands' statistics of `fingerprint_features`).
- **No pipeline is a hand-wired C++ chain.** A new analysis is new nodes (pure functions, registered with their ports, parameters and traits) plus a
  definition. Never a `<x>_compute` function that finds its own inputs, loops and stores.
- **An expression of pure functions is itself a pure function.** Its executor (arrow and port checks, the overlap composed from the nodes' traits, state
  carried across chunks as (block, state) → (output, state)) is pure and io-free (`pipelines/expression/`). An accumulating node may declare an overlap to the RIGHT (a segment family's n - 1 samples): the planner adds it to the loop's overlap, the executor hands the block with it and the span's end (`Place`), and a segment belongs to the chunk that holds its start, so a Welch estimate carries no segment state between chunks. The runner only finds, streams and stores.
- **An expression can be wrapped as a new node** (a composite, as TSL's `Fn` composes nodes), reusable in other expressions and by `compute`.
- A missing derived input the pipeline needs (e.g. a surface's eigenmodes) is made by its own run first, with a message saying what was made and why;
  never stored silently inside another run.

**4. Bindings are faces, exactly like the command line.** They may use every library layer, convert arguments and results, and call the library.
They hold no maths, no SQL and no logic of their own.
Every function a user would call on data (a transform and its inverse, a bank's design, a detector, a fit, a measure, a statistic) is bound in every face: as a registered node, or directly while the generated bindings are not built. Only implementation helpers stay internal, each listed by name in the coverage test's exception list. A binding uses the C++ word verbatim (camelCase), in every face.

**5. Interoperability.**
- File formats are read and written natively in `io/formats/` (pure: bytes in, objects out; no store, no database). A library is used only when its
  licence is compatible with BSD-3-Clause and it is clearly easier than writing the format; GPL code is never copied or linked.
- Reference implementations (MNE-Python, nibabel, scipy, Brainstorm) only GENERATE synthetic goldens; they are never run-time dependencies.
- Readers parse every header field. What an import keeps is the user's choice: nxr-neuro is a toolbox and imposes no data policy on its users
  (`--anonymize` drops identifying fields). The repository itself never contains real or identifying data.
- Imported recordings are copied into the subject package by default; reading in place from the source file is an option.

**6. The template holds the cohort** (format 56). A dataset has ONE template subject, its own copy. A subject package is self-contained: it names no
template and carries none of its rows. The template holds each subject's registration onto it, each subject's results carried onto it, and the averages
and statistics over them; it refers to its subjects, never the reverse. A cohort result is written into the template (one cohort writer at a time) and
records its members with their content hashes, so a member changed since is flagged. There is no group package.

**Transition** (to be removed when done): some pipelines are still hand-wired C++ verbs and some files still reach the database directly. They are
listed in the layering check's allowlist, which only shrinks. A hand-wired verb is converted into a definition; it is never extended. `run <name>`
dispatches to the hand-wired verbs until they are converted.

## Backends and node traits

> **LEGACY (deprecated 2026-12-21):** this section describes the node and pipeline-runner route, which is retired. The one way is "Decided structure (2026-12-16): one way to compute" below and `docs/system.md`. Do not build on it; it is rewritten once the session runs every composition.

Two cheap steps toward running an expression on a GPU. They change no result: the CPU is still the only backend, and every number is what it was.

**Every node declares its traits, where it is registered** (`NodeTraits`, `pipelines/include/nxr/pipelines/registry.h`):
- **Time behaviour**, one of:
  - `pointwise`: each timestep (frame, tile or event) is computed on its own, so any block split or block order gives the same values;
  - `windowed`: each timestep needs an overlap or window around it (an FIR or FFT filter, the analytic signal, a Welch segment, an event's margin); the node states its window rule in `window_rule`;
  - `stateful`: carries state forward in time (a recursive filter, a state machine over frames, an accumulation that depends on the order of the blocks); its blocks must meet in time order.
- **Numeric precision**: the precision the node computes in, and what it outputs. The rule is that stored precision follows the input. Where a node computes in double on float32 input, `computes_double_on_float_input()` flags it. A node that outputs double whatever its input is (an accumulated statistic, a table of events) declares `float64` output.
- `uncertain` marks a classification that is a judgement the maintainers should confirm.
- The executor reads the declaration and refuses a node that has none. A new node must declare its traits (the test `test_node_traits` fails naming it). A `stateful` node is refused in a block-parallel context (`DispatchContext::block_parallel`); no executor sets that yet.

**One dispatch point.** The executor never calls a node's functions itself. It describes the call (`NodeCall`: the phase, the node's prepared state, its inputs) and hands it to `dispatch` (`pipelines/include/nxr/pipelines/dispatch.h`, `pipelines/src/dispatch.cpp`), which checks the traits and runs the phase on the context's backend (`Backend::cpu`). A GPU backend is added in that one place, without touching a pipeline, a node or the runner. Enforced by the test `dispatch_is_the_only_call_path` (`cmake/check_dispatch.cmake`), which fails when any other file calls a node's `prepare`, `start`, `chunk`, `chunk_at`, `fold`, `finish` or `run` through a step.

A new dependency, or a new modality folder (e.g. `pet/`), needs the maintainers' OK and a dated amendment in the table in `docs/reference.md`.
Namespaces follow the folder: one namespace per grouping, `nxr::<grouping>` (`nxr::spectral`, `nxr::geometry`, `nxr::operators`, …), `nxr::io`, `nxr::bst`, `nxr::meeg`, `nxr::pipelines`; functions are flat in their grouping's namespace (`nxr::spectral::rfft`; amended 2026-12-16: the folders are the toolboxes ("The toolboxes"), the namespaces keep the groupings' names until they are renamed apart), and a type whose name two headers of one grouping share lives in a sub-namespace named after its header (`nxr::spectral::timefilterbank::Family`).

## The toolboxes: the mathematics, then the methods (compute's folders follow the operations library's toolboxes, 2026-12-16; grouped by mathematics 2026-12-11; first cut 2026-11-17)

The compute library is cut into the TOOLBOXES of the operations library (`compute/include/nxr/core/operation.h`: each operation's home toolbox and its
layer). `compute/include/nxr/<toolbox>/` and `compute/src/<toolbox>/` hold one toolbox each, flat (the MEG and EEG sensor space keeps `meeg/sensors/`, the
operator and field registries `spectral_geometry/registry/`); no header stays at the top of `compute/include/nxr/`, and there is no umbrella header. A file
sits in the home toolbox of the operations it realises; one realising several sits in the lowest; one that includes a header of a later toolbox sits with
that header (a forced placement, listed as a split to make). The includes run one way, down the table: a toolbox includes only itself, the toolboxes
before it in its own layer, and the layers below.

| layer | folder | holds |
|---|---|---|
| - | `core` | types, errors, cancellation, progress, parallel, quantities with units, the operations library's declarations (`operation.h`) |
| 0 | `linear_algebra` | THE ENGINE'S LINEAR FORMS `LinearOperator` (internal; the class with attributes is io's `Operator`; `linear_operator.h`: spaces with their metrics, forms, combinators, fusion, the dot test; an adjoint is computed in the metrics, never stored), general matrix algebra (the Hermitian and antisymmetric factors, congruence, row scaling), the complex linear map of channels, the conjugate-gradient solve, PCA and the SVD, the cross-spectrum's eigen-factors, the resolution of a linear estimate |
| 0 | `statistics` | summaries, histograms, estimates over a partition of the stream, covariance, circular statistics, lags, nulls and the lag-free surrogates, spans of a series, bandwidths |
| 0 | `signal` | signal processing: the gain library (`shapes.h`), Fourier, time filterbanks and wavelets, the filters, Welch and the cross-spectra, decimation, the aperiodic fit, polarisation, bispectra; filterbank design on any line (the graph and joint banks' gains, the space-time kernels, Chebyshev on a sparse operator) |
| 0 | `optimisation` | the general solvers (`fminsearch`; library `nxr_core`), the Gabor fit |
| 1 | `geometry` | meshes, the intrinsic triangulation, charts and frames, curvature, geodesics and distances, transport, parametrisation, point-set meshes, repair, volume lattices and their registration, connected regions and cores, nearest vertices |
| 1 | `exterior_calculus` | the DEC complex (d, stars), Laplacians, weak forms, the factorisations of the complex's systems, the trivial connection, the Hodge split, the surface calculus (Whitney, isolines, streamlines), forms on the complex |
| 1 | `spectral_geometry` | the Dirac family, the Hodge-Dirac pencil and the eigensolves, mode analysis and synthesis and their linear forms, the modes' forms and the split into the gradient potential and the rotational stream function, graph and joint wavelets, generators of fields on a mesh, the operator and field registries, the flow of a cross-spectrum on modes, the optical flow's variational solve |
| 1 | `grids` | grids and selections: THE GRID of a manifold (from its count and spacing, never stored), its levels and addresses, the dyadic ladder, rule-made partitions and band sets, the constant-Q arithmetic; the Selection class and its resolution, set algebra, peaks, edges, rise and fall, tracks; the reductions over a selection's members (measures, `reduce`, `roll_up`) |
| 2 | `anatomy` | gluing two hemispheres, resampling between surfaces and the sphere registration, the structural connectome |
| 2 | `meeg` | MEG and EEG: in `nxr_compute`, the sensor space (`meeg/sensors/`: channel positions, the EEG montage); the library `nxr_meeg` (`meeg/`) holds the head and forward models and the inverse kernels and includes only `core` and `optimisation` (never compute) |

The library's layer 3 (analyses: flow, events, fibres) has no folder in compute: a file realising only such operations sits in the lowest toolbox its
includes allow, and the analyses themselves are methods (below). Namespaces, the Python submodules `nxr_neuro.compute.<grouping>`, the MATLAB packages,
the Node and WebAssembly entries and the node prefixes keep the earlier grouping names (`nxr::spectral`, `nxr::geometry`, `nxr::selection`, `nxr::grid`,
`nxr::statistics`, `nxr::operators`, `nxr::optimisation`, `nxr::core`; `spectral.`, `geometry.`, ...): they name stored records and the bindings' faces, and
are renamed apart, with the old names still read.

THE PIPELINES are not compute groupings: a pipeline is a named composition of operations on the four classes, written in YAML and shipped by family in
`pipelines/definitions/<family>/` (`flow`, `opticalflow`, `bursts`, `meeg`; `nxr::pipelines::expression::methods()`). The sleep detectors and the
slow oscillations are presets of `bursts`, not a family. A pipeline reproduces a published method through its preset; it is prototyped in Python on
synthetic data (CONTRIBUTING, *Python first*) and written here.
Old node names (before 2026-12-11: `signal.*`, `select.*`, `measurement.*`, `meeg.*`, `stats.*`, `synthesis.*`) are found through the registry's map of old
names (the document `pipelines/renamed_nodes.tsv`, read only for stored records and definitions written before a rename), so those keep working; new code and definitions use the new names.

Enforced by the test `layering_toolboxes_follow_the_dag` (`cmake/check_toolboxes.cmake`, with its WILL_FAIL twin `layering_toolboxes_catches`). An include that predates the order and runs against it (the factored inverse form of `linear_operator.cpp` keeps the factorisations of the complex's systems) is counted in `cmake/toolboxes_allow.txt`: the count may only fall, and a new one fails the test. One word names a thing in every layer: the C++ function, the registered node (`<grouping>.<function>`) and the binding entry (the test `names_across_layers`, `pipelines/test/names.tsv`).
