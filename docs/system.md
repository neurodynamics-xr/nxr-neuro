# The system: one way from file to chart

Every design, brief and answer about computing or drawing is checked against this page first. What is not here is a proposal, labelled as one.
The current code is not the design: where it differs, that is a gap to close, and it is called one.

nxr-neuro is a general, domain-agnostic mathematics engine built on four classes. It is built and structured first. Application domains
(anatomy, MEG and EEG, and others) are separate optional toolboxes on top; the core never depends on one.

1. **One set of objects.** Manifold, Field, Selection, Operator, built from their attributes; the same objects from file to runtime to compute to
   render. Nothing reads an array to learn what an object is. There is no other class: a statistic is a Field on the product of the spaces its
   axes are, made by an Operator; manifolds of equal content are one object; how an object was made is part of it (the object store).
2. **Every operation is an Operator.** A stored matrix or a written function (an FFT, a gain, an eigensolve, a triangulation, a convolution, a
   magnitude, a peak), linear or not, carries the same attributes: from manifold and cells, to manifold and cells, value type, unit, the factor it
   acts on, family and tags, its forms in each basis, its implementation for each engine. There is no function that is not an Operator and no
   separate category for building objects by computation (the word "make" is retired). Engines differ in which forms they implement; that is an
   implementation gap, never a kind of function outside the system. Internal helpers (a factorisation, a k-d tree) are not operations and are
   never exposed. Linear Operators also compose algebraically (one Operator before applying; the adjoint).
3. **The operations library is the catalogue.** It lists every operation (id, family, layer, home toolbox, ends, linearity, forms, implementations)
   and holds no mathematics (`io/schema/operations.csv`; `compute/src/core/operation_library.cpp`). Each library (mathematics, each toolbox)
   declares its own operations beside its code. Layers: 0 mathematics (linear algebra, signal processing, statistics, optimisation); 1 spaces
   (geometry, exterior calculus, spectral geometry, grids and selections); 2 domain compositions, built from layers 0 and 1 with no maths of their
   own; 3 analyses. Execution (runners, plans, device moves) and rendering are not operations.
4. **Classify before naming.** Before naming, designing, porting or reporting any operation, find its library row (layer, toolbox, id) and say
   which of four it is: a implementation of an existing operation on another engine; an existing operation on a new manifold; a new operation (a
   proposal until agreed); or execution or rendering. Never group operations by code package or file.
5. **Compiled from attributes alone.** Operators connected into a computation are checked from attributes before any array is read
   (`check_fits`); a connection that does not fit is refused; the output's attributes are known then.
6. **The session plans; an engine only executes.** The session is the one place a computation happens. It describes the computation
   (`describe`: the form tree, each array once by id, the uniforms an engine binds and never builds in) and records how each result was made.
   Engines: C++ (CPU); PyTorch; TSL (in a page, on the same GPU device as the charts); WGSL (raw WebGPU on its own device). TSL and WGSL are never
   mixed: no shared buffers, device or code.
7. **The GPU source.** Every array lives where it is; the session names which GPU buffer holds what. A result is a new Field whose array is the
   buffer the engine wrote; it is read back to the CPU only when asked, by its field id, counted.
8. **The chart reads the result.** The chart receives each object's description once, in the core's attribute names, and draws from the buffer
   that holds the result; nothing between the core and the chart re-derives an attribute.
**Who does what.** compute is mathematics on arrays and holds no input or output concern (no files, no database, no stored objects). io stores, finds and reads the four classes and computes nothing; it may call compute. The session materialises the four classes: it fetches Operators from the library or from files through io, puts them together into a computation, runs it and holds the state; its controls are run, stop, redo and undo, like the cell controls of a notebook. A pipeline is a declared process, a composition definition (the code of the notebook): which Operators apply to which Fields and Selections. A session runs a pipeline; a pipeline never runs itself, and different pipelines define different sessions. (Guards: `layering_placement_io`, `_session`, `_compute`.)

9. **One way only.** Every other route (registered nodes, the pipeline runner, the expression checker, hand-wired pipelines, "makes") is
   deprecated and refused for new code.

**GPU work is written for the GPU:** bytes moved before operations, each value read once and reused, elementwise steps fused into their producer,
one program per kind of step and shape, no serial chains of small dispatches, measured per step.
