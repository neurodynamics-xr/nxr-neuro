# nxr-neuro (Python)

The Python face of nxr-neuro: **the four classes** (manifolds, fields, selections, operators) and **compositions** of operators applied to fields
(`nxr_neuro.operations`: checked on attributes, described as the one document every engine runs, run by the C++ engine), **every command of the
`nxr-neuro` command line as a function** (the dataset API: reading and writing datasets, `run`), and the readers of the field's file formats
(`nxr_neuro.io`), as one compiled module over the same C++ library as the command line. Install a wheel and `import nxr_neuro as nn`. See
`docs/reference.md`, section "The Python face", in the repository.

```python
import numpy as np
import nxr_neuro as nn

# the objects: built from their rows, no array read to learn what they are
cortex = nn.open_dataset("study").subject("sub-01").manifold("cortex")
cortex.kind, cortex.n_vertices                                  # "surface", its count of vertices

# a session; geometry and sparse operators are made in it on the CPU (procured before anything is compiled)
session = nn.Session()
session.open_subject("study", "sub-01")
made = session.exterior_calculus(cortex, mesh="embedded")["arguments"]["made"]
d0 = session.object(made["d0"])                                 # the exterior derivative: values on vertices -> values on edges
mesh = d0.from_manifold                                         # the cortex's own vertices, edges and faces

# a field made at runtime (not stored): one value a vertex
f = nn.Field.made(mesh, np.asarray(mesh.array("positions"))[:, 0], name="f")

# a composition: Operators applied to Fields by id; `held` names the results kept
composition = {"fields": [f], "steps": [{"operator": d0, "inputs": {"x": f.id}, "output": "gradient"}], "held": ["gradient"]}
nn.operations.check_fits(composition)                           # checked on attributes, nothing read: the gradient lies on the edges
description, arrays = nn.operations.describe(composition)       # the document every engine runs (C++, PyTorch, TSL, WGSL)
gradient = nn.operations.execute(composition)["gradient"]       # run by the C++ engine: a Field, one value an edge (tip minus tail)
```

The bare functions over NumPy arrays (`nxr_neuro.compute`) and `Operator @ Field` compute outside the description: they are deprecated, kept until the
faces call the session for everything, and listed below only for reading older code.

## The dataset API: the command line as functions

`nxr-neuro <verb> <noun> --option VALUE` is `nn.<verb>.<noun>(option=VALUE)` (spec `docs/specs/2026-11-19-io-service.md`):

- the same verbs, nouns and option names, dashes as underscores (`--from-sphere` is `from_sphere`, `export bids-derivatives` is `nn.export.bids_derivatives`);
- a Python keyword takes a trailing underscore: the verb `import` is the module `nn.import_`, the option `--from` is `from_`;
- the command's positional argument (`import subject PROTOCOL`, `read dataset FOLDER`, `compile DEFINITION`) is the one positional parameter; every option is given by name;
- a flag is a boolean, a repeatable option a list (an option the command line takes comma-separated, `--subjects A,B`, also takes a list); required options are required, and
  an option left out takes the command line's default;
- what comes back is the command's result object as an `nn.Result` (a dict). Where the command line writes an array to a file or prints its checksum, the array is in
  `.arrays` (NumPy, in its stored precision). `export ...` writes its files and returns their paths. `progress=callable` receives each progress line as a dict;
- arrays go in as NumPy arrays (any array-like, kept in its precision; or a path to a .npy file): `add field --values FILE.npy` is `nn.add.field(values=array)`;
- refusals raise `nn.Error` subclasses with io's code: `InvalidArgumentError` (the command line's usage error), `NoSuchRow`, `AlreadyExists`, `Ambiguous`,
  `WriterLockHeld`, `NotWritable`, `SchemaVersionError`, `NotADatabaseError`, `NotFound`.

```python
import numpy as np
import nxr_neuro as nn

nn.create.dataset(dataset="study")                                   # a catalogue of subject packages
nn.create.subject(dataset="study", name="sub-01")
nn.list.subjects(dataset="study")["subjects"]
nn.add.points(dataset="study", subject="sub-01", name="electrodes", positions=np.random.rand(8, 3))
nn.add.field(dataset="study", subject="sub-01", name="w", manifold="electrodes", values=np.ones(8, np.float32))
nn.read.field(dataset="study", subject="sub-01", name="w").arrays["values"]          # float32, as stored
nn.read.field(dataset="study", subject="sub-01", name="rest", from_=0.0, to=10.0)  # a recording: its time range is always stated (or all=True)
nn.import_.recording(from_="rec.fif", package="study/sub-01.nxr.zarr")
nn.compile("psd", dataset="study", subject="sub-01", set={"recording": "rest"})    # type-checked, not run
r = nn.run("psd", "study", "sub-01", recording="rest", from_=0.0, to=60.0)         # a pipeline: the command line's `run`
r["stored"], r["cache"]                                                            # what was stored; "computed" | "hit"
nn.list.pipelines()                                                                # what run takes, each parameter with its meaning, default and unit
nn.read.subject(dataset="study", subject="S1")                                  # every node's description (manifolds, fields, ...), no arrays
nn.list.fields(dataset="study", subject="S1", name="rest", limit=20, columns="name,unit")   # the nodes of one class: filtered, paged (`next` -> `after=`), only the columns asked for
```

`nn.run(pipeline, dataset, subject, from_=, to= | all=True, replace=, dry_run=, preset=, **parameters)`: the time range is required (seconds on the recording's clock);
a group definition takes `subjects=[...]` and `into=`. `nn.open(dataset)` gives a handle whose methods are the same functions with the dataset bound
(`d.read.field(subject=..., name=..., all=True)`, `d.run("psd", "sub-01", all=True)`); `nn.open(dataset, mode="write")` takes the dataset's writer lock and holds it until
`close()` (a context manager): the handle's own commands borrow it, another process's write is refused meanwhile (`WriterLockHeld`).

**Changed from the first wheel (refused, naming the new form; no aliases):** `nn.read(dataset, subject, name, ...)` is `nn.read.field | statistic | operator | selection |
manifold(dataset=, subject=, name=, ...)` (a recording's range as `from_`/`to` in seconds, not `start`/`stop` in samples); `nn.run(..., start=, stop=)` is `from_=`, `to=`;
`nn.list.results(dataset, subject, kind)` is `nn.list.results | recordings | kernels(dataset=, subject=)`; `nn.list.subjects(names=)` is `subjects=`; the lists return the
command's result dict (`nn.list.datasets(datastore=d)["datasets"]`). `nn.Stored` and `nn.RunResult` are gone (results are `nn.Result` dicts).

## The surface and its operators (deprecated: bare functions; the session's `exterior_calculus` and `eigensolve` make these as objects)

```python
s = nn.compute.geometry.surfaceArrays(V, F)          # made once: the intrinsic Delaunay triangulation and its record, a dict of arrays
c = nn.compute.geometry.complex(s)                   # intrinsic faces, edges (tail -> tip), signed face edges, lengths
dec = nn.compute.geometry.assembleDECOperators(s)   # d0, d1, hodge0..2, hodge1Inverse (scipy.sparse)
h = nn.compute.geometry.hodgedirac.assemble(s)      # the pencil (K, M), the topology, the star1 counts
m = nn.compute.geometry.hodgeDiracEigensolve(h, 60)      # mu, vectors (0-, 1-, 2-form rows), kind
ic = nn.compute.spectral.intrinsicComplex(s)          # the intrinsic complex, built once, passed to the forms
v = nn.compute.spectral.sharp(ic, w)                   # a 1-form on the intrinsic edges -> tangent vectors at the vertices

md = nn.compute.spectral.modesOf(m, h)                 # the modes as the forms read them (P, X2, mu, kind)
J = nn.compute.spectral.phaseCurrent(ic, z)             # z [nV, frames] complex -> J [nE, frames]
c = nn.compute.spectral.projectOneForm(ic, md, J)       # coefficients [K, frames]; zero rows by kind or by mu to split or band-limit
Phi = nn.compute.spectral.exactPotential(md, c)        # the potential of the exact part
Psi = nn.compute.spectral.coexactStream(ic, md, c)      # the stream function of the coexact part
```

Every surface function takes the dict `surfaceArrays` made; none triangulates again. See `docs/reference.md` for the full list.

## The objects: manifolds, fields, selections and operators

`nn.open_dataset(folder)` gives a `nn.Dataset`; its subjects give the four classes as instances built from the object store's rows (no array is read to learn a kind, a size or a shape):
`nn.Manifold`, `nn.Field`, `nn.Selection` (the class of a stored selection, also `nn.StoredSelection`) and `nn.Operator`. Arrays are fetched by region only when their values are needed.
A made object is built in memory with the same properties (`Manifold.line`, `Field.made`, `Operator.function`, ...).

- **A labelling is an integer field** into its lookup table: `Field.labelling(manifold, codes, names=...)` makes one, `field.parts` is its lookup table (a points manifold whose point k is code k).
  A selection no longer has a `labelling` property.
- **Measurements of a selection's parts are fields on those parts**: `subject.measurements(selection, measure, field=None, rows_on=None)`, and `selection.measurements(measure)`. (The `statistic` and
  `selection_measurement` tables of schema 56 still exist and their commands, `nn.add.statistic`, `nn.read.statistic`, `nn.query.measurements`, still work; they are being retired.)
- `nxr_neuro.Session` and `nxr_neuro.Replica` hold the objects in play and keep copies of a session identical.

## Computing: `nxr_neuro.operations`

One way to compute: Operators applied to Fields, checked on attributes, described, and run by an engine (`ARCHITECTURE.md`, "Decided structure (2026-12-16): one way to compute").

```python
ops = nn.operations
ops.get("L-P11")                      # the declaration of one operation of the library (`ops.all()`, `ops.of_toolbox(...)`, `ops.table()`)
fields = ops.check_fits(composition)  # the fields of a composition, checked on attributes; nothing is read
description, arrays = ops.describe(composition)   # composed first: the document an engine runs, and its host arrays by id
held = ops.execute(composition)       # run by the C++ engine: the held outputs as Fields (or a Selection for a threshold)
one = ops.compose(outer, inner)       # two linear Operators as one Operator
```

A `composition` is `{"fields": [...], "steps": [{"operator": op, "inputs": {...}, "output": name}, ...], "held": [...]}`. `Operator.apply` is deprecated (it warns); the classes `LinearOperator`
and `Space` and `Operator.linear()` are not exposed.

## A local build

`pip install ./bindings/python` (from the repository root) builds the module with CMake and installs it; `-C build-dir=<folder>` keeps the build tree,
so a second install recompiles only what changed.
