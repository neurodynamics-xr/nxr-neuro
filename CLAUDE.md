# CLAUDE.md

nxr-neuro is a set of libraries for spatiotemporal dynamics and flow: a general scientific analysis toolbox first, with an attached neuro toolbox
(neuroimaging, primarily MEG/EEG). What makes it distinct, and what every change preserves, is listed in `README.md` (*What makes it distinct*).

## The design in eight sentences (read first; every other sentence in this repository yields to these)

1. **The core is a general, domain-agnostic mathematics engine.** It has no word of any application (no brain, cortex, sensor, burst, sleep). Domains are separate optional toolboxes built on top; the core never depends on one and builds alone. Nothing domain-specific is built or moved until the core runs a composition end to end.
2. **Four classes are everything that exists:** Manifold (a space, a graph or cell complex), Field (values on its cells), Operator (a map of fields to fields), Selection (a choice of cells). Each carries its properties; no array is read to learn what an object is.
3. **Every operation is an Operator**, without exception: a stored matrix or a written function (an FFT, a gain, an eigensolve, a triangulation, a convolution, a peak), linear or not. All carry the same attributes (ends, value type, unit, linear or not, family, forms, implementation per engine). Engines differ in which forms they implement; that is an implementation gap, never a class of function that is not an Operator. Internal helpers (a factorisation, a k-d tree) are not operations and are never exposed.
4. **The operations library is the catalogue** of operations (id, family, home toolbox, ends, linearity, forms, implementations). It holds no mathematics. Each library (mathematics, each toolbox) declares its own operations beside its code.
5. **The session is the one place a computation happens:** it checks a composition on attributes (`check_fits`), composes the linear steps, describes it (`describe`), hands it to an engine, and records how each result was made. Engines only execute.
6. **io stores, finds and reads the four classes and computes nothing; charts and faces (command line, Python, WebAssembly, MATLAB) hold no maths, SQL or logic.**
7. **Retired words: "make", "node", "pipeline runner", "expression checker".** There is no such mathematical thing as a make: building an object by computation (an eigensolve, a triangulation) is an operation like any other. New code, comments, names and docs never use these words for new work; existing uses are removed (the audit's roadmap), never extended.
8. **A recipe is a composition definition:** Operators applied to Fields by id, run by the session. If something seems to need a node, a make or a second route, stop and ask.

The full system page follows, imported so it is in context at the start of every session:

@docs/system.md

Before changing anything, read:

- `ARCHITECTURE.md`: the architecture every change follows (layers, the dependency rule, reductions belong to the selection system, the session as the one way to compute, the chunk service). It is never broken; if a change seems to need breaking it, stop and ask.
- `CONTRIBUTING.md`: the method rule, how to add a verb, building and testing (scoped tests through `tools/tests.py`), code style, git workflow.
- `docs/reference.md`: every verb and method; `docs/specs/`: the designs behind them.
- `docs/vocabulary.md`: one meaning per word (manifold, cell, rank, level, the four classes, reduction and expansion); the target vocabulary every change adopts.

## Find what exists before building or answering

nxr-neuro already has most of what a new piece needs (121 compute headers, the registered nodes, the definitions). Duplicating one is a defect,
however well the copy works. Before writing a compute function, a node, a node option or a pipeline, and before answering a question about how the
code does something:
1. Run `tools/what_exists.py <what you are about to build, in words>` (and its synonyms: `mexican hat`, `hat`, `bank`), and read the entries it
   finds, in the code, not in a commit's diff.
2. Use what exists: call it, offer it as a node's option, or name it in the definition. Extend it only if it lacks something, in its own place.
3. Write a new one only when nothing fits, and say so: the commit (or the brief) names the searches run and why what they found does not fit.
A commit that adds a compute function, a node or a node option without that line is sent back.

## Storage: arrays are files, the database is rows; nothing but array I/O costs (ARCHITECTURE.md; never broken)

- **Array bytes are never stored in SQLite.** Every chunk, shard and `zarr.json` is a file of the Zarr tree; `subject.sqlite`, `dataset.sqlite` and the
  catalogue hold rows only (metadata for search and discovery). Few files on a cluster come from Zarr sharding, never from a table of blobs.
- **Nothing but reading and writing arrays (and the computation) may cost time.** Opening, closing, planning, a cache lookup, replacing an output and
  recovery read only the rows they need, through an index: no scan of a whole table, no pass over every row of a subject, no all-against-all
  comparison, no hash of the whole package at a close (the content hash is made on request only). A per-element result is an array, not a row a value.
  A change that adds a cost which grows with the size of a subject is a defect.

## No problem left silent

Every problem found while working (a bug, a wrong refusal, a duplication, a page that says what the code does not do, a breach of these rules) is
either fixed or filed, never only mentioned in a report, a commit message or a conversation:
1. **Fix it in place** when it is small and inside the change's scope; the commit says what it fixed.
2. **Otherwise file it at once** as a GitHub issue (CONTRIBUTING, *Issues*: one problem an issue, a plain title, the smallest synthetic
   reproduction, the area labels) and name the issue numbers in the report.
3. **Duplications are filed, not fixed piecemeal:** they are removed together in one survey-and-consolidation pass (label `duplicate`).

## How a new compute or pipeline is developed: Python first

For compute functions, nodes and pipelines (not io, file formats or storage), in this order:
1. **Find what exists** (`tools/what_exists.py`). If the nodes exist, the pipeline is a YAML definition: no Python, no C++.
2. **Prototype in Python on synthetic data**, built from library references (scipy, MNE-Python, numpy, PyGSP, …): iterate, troubleshoot and
   plot there, with no build. A published method with a library implementation is used as it is; the prototype only wires references together
   (it is not itself a reference: the method rule's reference stays the published method or the library).
3. **Benchmark in Python before porting:** state each intermediate's size and rank, time it on synthetic data and on one chunk of real data, and
   record the cost. Compose first and spectral first are proven here.
4. **The prototype becomes the golden generator** (`*/test/golden/gen_<method>.py`), committed with its golden. Never in a results folder.
5. **Port:** the compute function and its node, one parity test against the golden, the definition. One build, asked for first (workspace
   rule 1), and one test run.

## Before designing a node or a pipeline

Write it as its expression first (nodes, typed ports, the inputs it is handed, the outputs it gives back), each piece in its part (loading · preparation ·
expression · readback). The spec of the work says what it does; these five rules say how every node and pipeline is built. They make every expression typed,
cheap and suited to a GPU, so the same expression runs on a CPU or a GPU, in nxr-neuro or in a client. Check the expression against each before writing code; if a piece fits none, stop and ask.
1. **The four classes, everywhere.** Every input, intermediate and output is a manifold, a field, an operator or a selection, with its full type
   (`docs/vocabulary.md`, *The four classes*). Nothing travels as an untyped array, a JSON attribute or a class of its own.
2. **Spectral first.** Work in frequency and eigenmode coordinates for as much of the pipeline as possible: transform once (the chunk's Fourier
   transform, the analysis onto eigenmodes), do the work there as weightings and gains on bins and modes, which are cheap, diagonal and suited to a
   GPU, and return to time or to the cortex only where an output needs it. Compose linear operators first (`ARCHITECTURE.md`, *Compose first*).
3. **Nodes offer, pipelines choose.** A node takes arrays and offers every choice (a method, a width, a boundary condition, a tolerance) as a named
   parameter with its meaning, default and unit; it hard-codes no value and never picks its own input. A pipeline puts nodes together and makes the
   choices: it may fix a parameter, and every value it fixes is stated in its definition.
4. **The type system.** Every port is typed (the four classes: manifold, rank, level, number type, components, unit) and the runner checks each edge
   before any data flows: a mismatch is refused with its reason, never converted silently.
5. **The vocabulary.** Every name (node, port, parameter, stored kind, document) uses the words of `docs/vocabulary.md` in their one meaning. A new
   concept gets its word there first; a retired word is not used in new work.

## nxr-neuro is the authority; earlier code bases are deprecated

- **nxr-neuro is the authority** for its methods, its schema and its stored data. Programs built on it (notebooks, the charts' page, applications)
  reach it through its bindings only.
- **Earlier code bases are deprecated** (the Python package nxr, the Cortical Flow Studio, Rheome): they duplicate most of the compute logic and are
  to be written anew on nxr-neuro's bindings. Nothing new is ported from them or to them; their goldens stay as regression checks until replaced.
- **Storage.** nxr-neuro owns the schema, migrations, integrity, the one writer, transactions and queries: one schema, one dataset layout (a catalogue
  plus self-contained subject packages). No program opens the database or the arrays; it uses nxr-neuro's queries (read a subject, list or read a
  class, query measurements, add, run) and receives the four classes with their metadata. A program adapts to nxr-neuro, never the reverse, and no
  second copy of the schema is kept anywhere.
- **Who computes what.** nxr-neuro builds and solves (eigensolves, factorisations, triangulations); its results are stored and bound as constants. Any
  engine (C++, PyTorch, TSL, WebGPU) runs the descriptions of the same compositions.
- **Methods.** A method's reference is the published method or an external implementation (CONTRIBUTING, the method rule).

## Templates and reference maps

(The design: `docs/specs/2026-11-16-subject-centred-datasets.md`, section 4.)
1. **A template is a subject**: a subject package of kind `template`, opened and read exactly as any subject is. Its reference maps (receptor or
   tracer maps, cortical gradients) are fields on its cortex. No special reader, store or layout for templates or maps.
2. **Never a default template.** The template a dataset uses is the one its data were computed in, named by the caller or the importer and recorded
   by name, version and content hash; no code picks one (not fsaverage, not any other). The search path says only where to look, never which.
3. **Provenance on every item.** Every template item and every reference map carries its `origin` record (source, URL, version, checksum, citation,
   licence, attribution, processing; no local paths), carried into everything derived from it. An item without one is not released.
4. **Released templates are read-only.** A released version is never written again; a change is a new version. A subject moves to a new version only
   when the caller asks (a re-registration).
5. **Compare through registrations, never by converting.** Datasets in different template spaces are compared by carrying their results through a
   registration between the templates (e.g. one template's sphere to the other's). A dataset is never converted to another template (re-imported or
   recomputed there) to make it comparable; it stays in the template it was computed in.

## The rules most often broken, all in those documents
- NO WASTE in builds and tests (CONTRIBUTING.md, *No waste*): build only the targets you changed; `tools/tests.py status` and `run REGEX` never build (`tools/tests.py build REGEX`, asked for first, is the only command that compiles); `run` runs only
  the named tests and never reruns a green one; edit, build once, test once; the full build and suite only with `--suite`, at the end of a round.
- io, orchestration and compute are separate. Only io writes SQL or touches the database; pipelines and the command line use io's task API.
- **Deprecated, never built on or extended:** registered nodes and the node registry, the pipeline runner and `pipelines/expression`, hand-wired C++ pipelines, "makes", `Operator.apply`, the bare-function layer of the bindings. A new computation is an operation declared in the library, implemented as an Operator form, run by the session. Sentences elsewhere in this repository that teach the old path (nodes, pipelines of nodes, makes) are legacy and yield to the design above.
- The one way to compute is the session's description: Operators applied to Fields, `check_fits`, `describe`, an engine runs the description (`ARCHITECTURE.md`, "Decided structure (2026-12-16): one way to compute"). The expression checker and executor (`pipelines/expression`) are deprecated for new work.
- `compute` = an Operator on data handed to it; `run` = a composition on a subject (find, stream, store) (legacy: the old runner still answers these verbs until the session replaces it). The same verbs in the command line,
  Python and MATLAB. Bindings are faces: no maths, SQL or logic.
- Reductions are measurements over partitions. Recordings are streamed one chunk at a time; the time range is always the caller's.
- Native file formats in `io/formats/`; references only generate goldens; no GPL code.
- Precision follows the input; names are descriptive; data choices are never defaulted.

Write nothing into this repository that is not meant for the public: no real-data results, no private paths, no names of people, no quoted decisions.
