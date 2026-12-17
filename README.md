# nxr-neuro

A set of libraries for **spatiotemporal dynamics and flow**: a general scientific analysis toolbox first, with an attached domain module for
neuroimaging, primarily MEG and EEG. It measures how values organised in space, time and scale move, rotate and stand, in physical units, at declared
scales, and stores every result with its full provenance.

## What makes it distinct

1. **Four classes, from storage to rendering.** Everything is a manifold (a space and its cells), a field (values on a manifold's cells), an operator (a
   map between cells) or a selection (a set of cells). The same four classes, with the same attributes, are stored, computed on and drawn.
2. **Zarr storage.** Arrays are files of a Zarr v3 tree; the databases hold rows only, for search and discovery.
3. **The compute chain is compiled without loading data.** An object's attributes come from its rows and its relationships to other objects in the object
   store, so a chain of operators is checked, composed and described before any array is read.
4. **Several bindings.** Python, MATLAB, Node and WebAssembly are faces of the same libraries, with no maths of their own.
5. **Several compute engines.** A description runs on the CPU (C++) or on a GPU through PyTorch, TSL or WebGPU.
6. **Interactive charts as the flagship.** nxr charts draws dynamic, animated and interactive scientific charts that are at once a GPU compute engine and
   a renderer: a chart reads the result where the engine wrote it. It is developed beside these libraries and will be published with them.
7. **A neuro toolbox.** The domain module for neuroimaging, primarily MEG and EEG: file formats and importers, anatomy, head models and source imaging,
   and the pipelines that measure travelling, rotating and standing patterns of cortical activity on each subject's own cortex.

## Why

Brain activity is organised in space, time and scale: patterns move across the cortex as waves, rotate around cores and stand in place. These patterns are
proposed to underlie perception, memory, action and cognition, and to change with development, ageing and disease. The field cannot yet measure them
reliably. Patterns often lack physical units and are hard to detect in single events; the measurement (sensors, source estimation) can manufacture
apparent waves; ground truth is rare; scales do not link; and results are hard to compare across people.

The general toolbox measures size, direction, speed, path, divergence and rotation of any field on any manifold; the neuro toolbox applies it to the cortex,
places every measurement on a shared space-time atlas and says what limits the measurement. Every method reproduces a named reference (the published
method, or an external implementation such as Brainstorm, MNE-Python or SciPy), and a test on synthetic data proves the match. The toolbox does not claim
more than it measures.

## What is in it

| Folder | Library | What it does |
|---|---|---|
| `compute/` | `nxr_compute` | the maths on a cortical surface: operators, eigenmodes, filterbanks, flow, events (Eigen, Spectra, geometry-central, pocketfft; no file I/O) |
| `io/` | `nxr_io` | the nxr dataset format (SQLite rows plus Zarr v3 arrays; a subject is a self-contained package (rows in `subject.sqlite` and in the object store `store.sqlite`, format 103; arrays in Zarr v3), a dataset a catalogue of packages, and a template a released, versioned package found on a search path), a chunked recording reader, and a Brainstorm protocol importer |
| `meeg/` | `nxr_meeg` | MEG/EEG source imaging: head models, noise covariance, minimum-norm kernels |
| `pipelines/` | `nxr_pipelines` | the glue: read with `io`, compute with `compute` and `meeg`, write with `io`, cached |
| `session/` | `nxr_session` | the objects in play (manifolds, fields, selections, operators, made or stored), `check_fits`, `describe`, the engines that run a description, and the copies of a session kept identical |
| `cli/` | `nxr-neuro` | the command |
| `charts/` | `@nxr/charts` | the rendering and GPU face (TypeScript, three.js WebGPU): figures, axes, drawables; being refactored onto the four classes |
| `bindings/` | | the faces of every library: Python, MATLAB, Node and WebAssembly; no maths or logic of their own |

The architecture is strict and documented in [ARCHITECTURE.md](ARCHITECTURE.md): data loading, preparation and type checks, a graph of pure functions, and
read-back, with reductions done only through partition measurements. Every verb and method is described in [the documentation](#documentation); the
designs behind them are in [docs/specs/](docs/specs/).

## Build

You need CMake 3.20 or newer, Ninja and a C++17 compiler, plus SQLite, zlib and zstd from your system (for example `brew install zstd`). Eigen, Spectra,
c-blosc, HDF5 and matio are fetched into the build directory; geometry-central is a git submodule, so clone with submodules:

    git clone --recurse-submodules <repository URL>
    cd nxr-neuro
    cmake -S . -B build -G Ninja
    cmake --build build
    ctest --test-dir build

The tests use synthetic data only. Tests that need data of your own (a real recording, a Brainstorm protocol, reference checkouts) read it from environment
variables and are skipped, with a reason, when the variables are not set; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Install a release

Each release (https://github.com/neurodynamics-xr/nxr-neuro/releases) has a tarball for Linux (`nxr-neuro-<version>-linux-x86_64.tar.gz`, x86_64, glibc 2.28
or newer; no other library is needed) and for macOS (`nxr-neuro-<version>-macos-arm64.tar.gz`, Apple silicon, macOS 13.3 or newer), and a `SHA256SUMS` file.

    sha256sum -c --ignore-missing SHA256SUMS        # macOS: shasum -a 256 -c --ignore-missing SHA256SUMS
    tar -xzf nxr-neuro-<version>-<platform>.tar.gz
    mkdir -p ~/.local/bin && cp nxr-neuro-<version>-<platform>/nxr-neuro ~/.local/bin/     # and have ~/.local/bin on your PATH
    nxr-neuro --version

The macOS binary is **not signed or notarised yet**, so Gatekeeper may refuse a downloaded copy ("cannot be opened because the developer cannot be
verified"). After checking the SHA-256 sum, remove the quarantine mark once with `xattr -d com.apple.quarantine nxr-neuro`, or allow it in System Settings,
Privacy & Security.

## Python (the wheel)

A Python face over the same C++ library as the command: the four classes of the object store (manifolds, fields, selections, operators), compositions of
operators run through `nxr_neuro.operations`, every command of the command line as a function, and the readers of the field's file formats (see
`bindings/python/README.md`). Wheels for Linux x86_64 (manylinux_2_28) and macOS arm64 (13.3 or newer) are built by the `wheels` workflow (Actions,
"wheels", on a version tag or by hand) and attached to the run as artefacts; nothing is published to PyPI yet. One wheel per platform serves every
Python 3.12 or newer. Only NumPy is required.

    pip install wheel-linux-x86_64/nxr_neuro-<version>-cp312-abi3-manylinux_2_28_x86_64.whl      # or the macOS wheel

Every computation is a composition of operators applied to fields, checked on attributes before anything is read, described as one document, and run by
an engine. The gradient of a field on a cortical surface:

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

Pipelines run on a subject: `nn.run("eigensolve", "study", "sub-01", surface="cortex", modes=300)`. The readers: `nn.io.open_edf("rest.edf")` (the header
now, samples by block, the span always yours), `nn.io.read_nifti("t1.nii.gz")`. The bare functions on arrays (`nn.compute.*`) and `Operator @ Field`
compute outside the description and are deprecated. Everything is listed in [docs/reference.md](docs/reference.md), section "The Python face".

## JavaScript (WebAssembly, Node)

Every command of the command line is a function too, `nxr.<verb>.<noun>({ option: value })`, returning a Promise; arrays go in and come back as typed arrays with `shape` and
`dtype`, a refusal is an `NxrError` with the library's `.code`, and `nxr.open(dataset, mode)` gives a handle that keeps the dataset open. Built from the same C++ library as the
command (`bindings/wasm-io`; nothing is published to npm yet).

    import { nxrNeuro } from '@nxr/neuro'
    const nxr = await nxrNeuro()
    await nxr.create.dataset({ dataset: 'study/demo' })
    const psd = await nxr.read.statistic({ dataset: 'study/demo', subject: 'sub-01', name: 'rest_psd_welch' })   // psd.arrays.values: a Float32Array with .shape and .dtype

See [docs/reference.md](docs/reference.md), section "The JavaScript face".

## The command

One command, verb first: `nxr-neuro <verb> <what> [options]`.

    nxr-neuro --help                         # the verbs
    nxr-neuro run --help                     # the pipelines, by topic
    nxr-neuro run psd --help                 # one command: every option with its meaning, default and unit, and an example
    nxr-neuro run psd --dataset store/demo --subject S1 --recording rest --from 0:10 --to 1:10

| verb | what it does |
|---|---|
| `run <pipeline>` | every pipeline on a subject: the built-in computations (psd, crossspectrum, phasegradient, nulls, ...), the selection makers (`select_dyadic_surface`, `select_time_grid`, `select_bands`, `select_product`, `glue`), the one measuring definition `measure` with its presets, and the shipped definitions (`run global_bursts --band "8-16 Hz" --all`, `run gabor_bursts --band "8-35 Hz" --all`: bursts per channel matched by Gabor atoms of free width) and your own definition file (`run my.yaml ...`); a definition's parameters are options, each with its meaning, default and unit in `--help` |
| `compute <node>` | reserved for applying a node or a graph to arrays and files (not available yet) |
| `list datasets\|subjects\|recordings\|kernels\|results\|pipelines` | what exists |
| `list manifolds\|fields\|selections\|operators\|statistics\|dictionaries\|spaces\|acquisitions\|jobs` | the nodes of a subject, one description each, filtered and paged (`--name`, `--kind`, `--on`, `--limit`, `--after`, `--columns`) |
| `show dataset\|subject`, `read`, `query`, `export` | one thing in detail (`show dataset` counts each class of node; `read subject` describes every node of a subject, no arrays), stored arrays, measurements, a table for statistics |
| `import <what>` | from a Brainstorm protocol |
| `migrate measurements` | bring a dataset made before schema 53 to one measurement table (in place, resumable, `--dry-run`; the old statistics are kept) |
| `migrate store` | make or remake the object store (`store.sqlite`, format 103) of a package written before it (`--dry-run`, `--replace`) |
| `migrate transitions` | repair a subject's transitions in place: numbers in the target coordinate system's unit over voxel indices counted from 0 (`--dry-run`) |
| `create`, `delete`, `compact`, `recover`, `add` | a dataset's and a subject's housekeeping (`delete subject --node CLASS:NAME` removes one node with what it owns and refuses one others depend on; `add field\|statistic --begin\|--append\|--commit` writes large values in pieces as one unit; `run` and `import` leave a job row, read by `list jobs`) (a group's reduce is `run roll_up`); `add` stores what was computed elsewhere (a field, selection, operator, line, product, dictionary, ...) |
| `edit manifold\|dictionary` | change a manifold's label, description and primary flag, or a dictionary's entries, without touching any array |

A dataset is a folder, named by its path with `--dataset <folder>`, and subjects `--subject <id>`. Results are written into the dataset with their provenance and a cache key, so a repeated
run with the same options is a cache hit. **A computation over a recording states its time range**: `--from <s> --to <s>` (seconds or `m:ss`) or `--all`; without one it refuses.
Recordings are streamed one chunk at a time with bounded memory whatever the range, and the range actually used is recorded with the result.

In a terminal the output is readable (a progress bar on stderr, a result line, what was stored); with `--json`, or when stdout is not a terminal, it is JSON lines, one per event,
unchanged. `--quiet` prints only the result line; colour only in a terminal and never with `NO_COLOR`. Man pages and shell completion for bash, zsh and fish are built with the command
(`nxr-neuro completion bash|zsh|fish`). The old spellings of the pipelines (`psd compute`, `compute psd`, `run DEFINITION --set NAME=VALUE`, ...) are refused with the new spelling named; the other old two-word spellings (`dataset list`, `convert subject`, ...) are refused with the new one named too (nxr-neuro is unreleased: no deprecation period). `nxr-neuro <verb> --help` describes every command, [docs/pipelines/](docs/pipelines/README.md) every pipeline and [docs/reference.md](docs/reference.md) every method (its reference, what it stores, what it cannot resolve); the grammar is in [docs/specs/2026-11-16-command-line.md](docs/specs/2026-11-16-command-line.md).

## Documentation

- [docs/guide.md](docs/guide.md): the user's guide: install, the dataset, run a pipeline, read results, in the command line, Python and MATLAB.
- Tutorials, on synthetic data: [the power spectrum of a recording](docs/tutorials/01-psd.md), [from a recording to the cortex](docs/tutorials/02-source-map.md), [bursts of a band](docs/tutorials/03-bursts.md).
- [docs/pipelines/](docs/pipelines/README.md): every pipeline, one page each (inputs, parameters with meaning, default and unit, presets, the chain of nodes, outputs), generated from the definitions by `tools/gen_docs.py`.
- [docs/nodes.md](docs/nodes.md): every node and its ports, generated from the node registry.
- [docs/reference.md](docs/reference.md): every verb and method: why each is measured, the reference it follows, what it stores and what it cannot resolve.
- [ARCHITECTURE.md](ARCHITECTURE.md): the layers and the rules that are never broken; [CONTRIBUTING.md](CONTRIBUTING.md): how to add a method, build, test and contribute; [docs/specs/](docs/specs/): the designs.

## Contributing

Read [ARCHITECTURE.md](ARCHITECTURE.md) and [CONTRIBUTING.md](CONTRIBUTING.md) first. Contributions are made under the project licence; there is no CLA.

## Licence

BSD-3-Clause, Copyright (c) 2026, the Neurodynamics-XR contributors: see [LICENSE](LICENSE). Third-party software and its licences:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Contributors are listed in [AUTHORS](AUTHORS).
