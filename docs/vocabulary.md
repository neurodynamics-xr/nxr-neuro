# Vocabulary

One meaning per word, for nxr-neuro and the programs that read it. **Status: the target vocabulary.** Code, schema keys and documents adopt it
during the consolidation; until a part is converted it may still use a retired word (the table at the end says what each one becomes).

## Spaces

| word | means |
|---|---|
| **manifold** | A space as a chain complex: its cells of every rank, and the boundary map between consecutive ranks. A surface, a volume, a line (time, frequency, eigenvalues), a set of points (channels), or a **product** of these (channels x time). |
| **cell** | One element of a manifold: a vertex, an edge, a face or a tetrahedron. Every cell used is a product of simplices (see **simplex**, **simplotope**). |
| **rank** | A cell's dimension: 0, 1, 2, 3. On a product, one rank per factor. A **dual cell** stands for a cell of the complementary rank (a vertex's Voronoi area). |
| **product cell**, **bidegree** | A cell of a product manifold is a product of one cell of each factor: a vertex x an edge is an edge, an edge x an edge a square, a triangle x an edge a prism, a triangle x a triangle a 4-cell. Its **bidegree** is its rank in each factor, (p, q); its rank is their sum. A field on a product lies on the cells of one bidegree (one rank per factor). A product's rank may exceed 3 (a volume x a line: 4, its top cells a cube x an edge); each factor's stays at most 3, and its counts by bidegree (its f-vector) and its Euler characteristic come from its factors'. A product cell is a **simplotope** (its `signature` lists the simplex dimensions). |
| **cell type** | The shape of a manifold's top cells, read from its attributes (its `cell_type`): **cubical** (a lattice: a line, an image, a volume of voxels), **simplicial** (triangles, tetrahedra), **points** (no cells above rank 0), **mixed** (a mesh of several shapes). A product's comes from its factors': points add no shape, an edge is a 1-cube, so cubical x cubical is cubical, simplicial x cubical **prismatic** (a triangle x an edge is a prism), and two simplicial factors or more a **simplex product**. A product's `bidegree` is its top cells' rank in each factor; points x a line is as many separate lines as there are points (its `n_components`). It is derived from the **signature** (see **simplotope**): one derivation, not two. |
| **simplex** | The base cell, $\Delta^n$: the convex hull of $n+1$ affinely independent vertices (a vertex $\Delta^0$, an edge $\Delta^1$, a triangle $\Delta^2$, a tetrahedron $\Delta^3$). It has $\binom{n+1}{k+1}$ faces of dimension $k$, and each point of it has **barycentric coordinates**: $n+1$ non-negative weights summing to 1, one per vertex. Simplices are the base layer: every space is a simplicial complex (stored, or in closed form when it is regular) or a product of them. |
| **simplotope**, **product of simplices**, **signature** | A cell that is a product of simplices $\Delta^{n_1}\times\dots\times\Delta^{n_m}$: a cube is $(\Delta^1)^3$, a triangular prism $\Delta^2\times\Delta^1$, a tesseract $(\Delta^1)^4$, a tetrahedral prism $\Delta^3\times\Delta^1$. A manifold's **signature** (its `signature`) is the list $(n_1,\dots,n_m)$ of the simplex dimensions of its top cell, read from attributes only: a line or path (1), a triangle mesh (2), a tetrahedral mesh (3), a voxel lattice (1,1,1), a surface x time (2,1), voxels x time (1,1,1,1), points (0), a surface x a surface (2,2); null when not known or when the mesh mixes shapes. A point factor adds nothing to a signature. The **cell type** is derived from it. The topology kinds of the schema are special cases: `none` is a simplicial complex of rank 0 (points, signature (0)); `graph` a stored one of rank 1 (1); `path` and `circle` a closed-form one of rank 1, open or periodic (1); `simplicial` a stored one of rank 2 or 3 ((2) or (3)); `lattice` a closed-form product of paths ((1,...,1), one per axis); `product` a product of any of these (its factors' side by side). |
| **spectral basis** | The eigenmodes of a manifold's Laplacian, read from its attributes (its `basis`): **closed form** where the space has a symmetry (Fourier modes on a lattice or a line of uniform spacing, periodic on a cycle and open otherwise, where a gain chooses the boundary: periodic extension, cosine or sine modes; spherical harmonics on a round sphere), **stored** where it has none (the stored eigenmodes, up to the largest solved eigenvalue: see coverage), or **none** (points, an irregular line, a mesh whose eigenmodes are not stored yet). A product's is the product of its factors'. A gain on a spectrum chooses how it is applied from it. A product keeps no conversion between its factors' coordinates: each factor keeps its own unit (`factor_units`), and a speed relating space to time is a parameter of the operation that needs it, never an attribute of the product. Each factor of a simplotope has its own basis (see **simplex**). |
| **placement** | A map from one space to another with a scale: a line or a lattice placed in a length space, one scale an axis with its unit (`<target>/<source>`) and an offset (`Operator::placement`; its `placement` property). For a time line the scale is a **speed** (m/s; a chart's paper speed in mm/s or px/s); a value axis placed in mm is an amplitude scale. It holds no array and is chosen and stated beside a product, never one of its attributes. (The charts' `Placement` of a drawable, where each address sits in space, is another use of the word, to be reconciled.) |
| **regular** | Of a product with its placements: every edge of its top cells has one length (`regular_cells`). A lattice x a time line is regular (a hypercube complex) when a placement's speed $c$ makes $c\,\Delta t$ equal the voxel spacing $h$; without a speed a time step is no length and the product is a box of rectangles. |
| **volume complex**, **tetrahedral mesh**, **prism layer** | A volume complex is a cell complex of rank 3 placed in space, its 3-cells tetrahedra and triangular prisms (its faces triangles and quadrilaterals). A **tetrahedral mesh** is one of tetrahedra only. Every volume complex is a manifold of kind `volume`; its topology_kind says how it is meshed: `simplicial` (tetrahedra), `cellular` (prisms among its cells; proposed), as a lattice is `lattice`. A **prism layer** is the layer between two surfaces of one triangulation, vertex i of the one joined to vertex i of the other, cut into k prisms through its thickness: the product of the surface and a path of k edges, placed by its own positions (its metric is not the product's). A **lattice** (kind `volume`, topology_kind `lattice`) is a volume of voxels. |
| **Whitney mass**, **dual (circumcentric, barycentric)** | Two metrics of a complex. The **diagonal stars** are ratios of a dual cell's measure to its cell's, the dual made through the cells' **circumcentres** or their **barycentres** (vertex means); the **Whitney mass** matrices are the integrals of the products of the Whitney forms (the lowest-order finite elements). A conductivity on the 3-cells weights the 1-form metric. |
| **phase line** | A line of phase in radians over one cycle [0, 2π): a cycle (its last point joins the first). |
| **parameter line** | A line whose coordinate is a parameter's value in its unit (histogram bins, deciles, planted values): the axis of a statistic over that parameter. |
| **vertex, edge, face** | The cells of rank 0, 1 and 2. On a line, a vertex is a sample (a time sample, a frequency bin, an eigenmode) and an edge the interval between two consecutive ones. |
| **homology, Betti number** | The homology of a manifold counts its holes by rank, from its boundary maps: its **Betti number** $b_k$ is how many independent $k$-dimensional cycles bound nothing ($b_0$ pieces, $b_1$ independent loops or tunnels, $b_2$ cavities), found over the field with two elements, so no orientation is needed. The **Euler characteristic** is $b_0 - b_1 + b_2 - \dots$. A manifold's Betti numbers are its `betti` property, null when not computed. |
| **index** | A cell's address: its number among the cells of its rank, at its level. |
| **level** | A resolution of a manifold, itself a manifold. **Level 0** is the manifold as sampled or meshed, its finest discretization. A coarser level comes with its **reduction** operator from the finer level and its **expansion** operator back. |
| **width** | How much of the finer level each cell of a coarser level takes in (a kernel's width). Width divided by spacing is how much neighbouring cells overlap. |

The cells of a cell are its boundary, rank by rank: a face is bounded by edges, an edge by two vertices. Each rank's cells are stored as their
vertex lists, which are also the boundary map; the discrete derivatives are its transpose (d0: vertices to edges, d1: edges to faces).

## Coordinates

| word | means |
|---|---|
| **coordinates** | Each vertex's position. **Stored per vertex** where irregular (a surface's positions, the eigenvalues). **Origin and spacing** where regular: vertex i is at origin + i x spacing. A level's resolution is its spacing: 2 Hz on a linear frequency level, 1/8 octave on a logarithmic one. |
| **coordinate system** | What coordinates are measured in: its axes, linear or logarithmic, and its unit (metres, seconds, hertz). |
| **transition** | An operator of kind transition: an affine map from one coordinate system of a space to another (voxel index to the scanner frame, the scanner frame to the head frame). Its numbers are in the target system's unit, over the source system's numbers; a lattice's indices count from 0 (an importer converts a format that counts from 1). Positions are moved by it; nothing is assumed about a system without one. |
| **axes** (of a coordinate system) | The directions of a head frame's x, y and z, three letters of R/L, A/P, S/I: SCS is ALS, the scanner, NCS and MNI frames are RAS. With the unit, what a reader needs to place a volume or a surface in any frame without assuming one. |
| **resample** | Read a field onto the cells of another manifold through a chain of transitions: trilinear or nearest on a lattice; the cells outside the source take a stated fill value or the border's. The chain is composed first and the source read once. |
| **model** (a package of kind `model`) | A released package that holds a learned or designed computation: its operators (each of a declared form, with its numbers), the manifolds they act on, the fields it starts from, and its **composition**, the definition that applies the operators to the fields step by step (a stored definition, read and run by the session; never rebuilt by a program). It is released, versioned, found and frozen exactly as a template is: `NAME@VERSION`, a content hash, `NXR_TEMPLATE_PATH`, every item with an origin record. A run opens it where it stands, by reference (name, version and hash), and imports nothing. |
| **register** | Bring a subject's data to a template: find the transition between them (an affine registration of a volume to a template volume; the sphere registration of a surface) and read the subject's data through it. |
| **tangent frame** | The two tangent directions at each vertex of a surface. |
| **heading** | A tangent direction at a vertex of a surface: one angle in the vertex's tangent frame (counter-clockwise about the outward normal). The session's address holds one at its anchor vertex. |
| **navigation preset** | How a heading is measured and carried from vertex to vertex: a frame and a connection, with the vertices where it is undefined. **screen** (the screen's up projected on each tangent plane, the directions a move is given by the host that draws; the session holds no camera; undefined edge-on), **anatomical** (the anterior axis projected; undefined where its projection is short), **geodesic** (the surface's parallel transport; defined everywhere), **field** (a vector field's direction; undefined where it vanishes). Where a preset is undefined, the heading is carried by the geodesic rule and the move says so. |
| **display layer** | One entry of what is drawn, bottom to top, in a session's shared state: it shows one thing by id (a field's forms, a selection, a labelling, a manifold's grid cells at a level, the address, the heading, a manifold itself) with its visibility, opacity, mask, slots and looks. Always "display layer", never a bare "layer" (an architecture layer is another thing). |
| **look** | How one form of a field (or the one thing another kind of display layer shows) is drawn: its colormap (a built-in one of the atlas, by name), range, arrows, isolines, gate. Stored and checked by the session; drawn by a host. |
| **gesture** | One continuous act of a user (a slider's drag, a stroke): the operations it sends carry one gesture id and are one undo step. |

## The four classes

| word | means | its type |
|---|---|---|
| **manifold** | As above. | Its cells of each rank, its coordinates, its level (and the manifold it is a level of). |
| **field** | Values on the cells of a manifold. | **Manifold** (with its factors), **rank** (one per factor), **level**; then the **number type**, the **components** per cell, what geometric components are expressed in (**a tangent frame or a coordinate system**), the **unit** and the **quantity**. |
| **operator** | A map, linear or not (each operation of the library declares which), from the cells of one (manifold, rank, level) to the cells of another: across manifolds (an inverse kernel, the eigenvectors), across ranks (d0, d1), across levels (**reduction**, **expansion**). | **From:** manifold, rank, level. **To:** manifold, rank, level. Its number type, its components per cell at each end, its unit in and out. |
| **selection** | A set of cells: picking only. | The manifold, rank and level of the cells it holds. |
| **labelling** | A **field** of integer codes, one a cell (-1: none), whose values lie in a **lookup table**: a parcellation, sleep stages, the kinds of the eigenmodes. Not a selection: picking the cells of one code is a selection made from it. | Its manifold and rank, as a field's; its values in its lookup table. |
| **lookup table** | A points manifold whose point k is code k, each point named (and optionally coloured): the **parts** of the labellings that use it. Its identity is its content, so labellings with the same codes and names share one. | Its points and their names. |
| **parts** | The cells a labelling or a tiling divides its manifold into, as a manifold of their own: a labelling's lookup table, a tiling's tiles. A **measurement** of a selection is a field on its parts. | A manifold. |

Every object, stored or made, is its **rows**: a stored object's in its subject's **object store** (`store.sqlite`, beside its arrays), a made object's in the
process's memory store, with the same columns. An object's attributes (a manifold's kind and cell counts, a field's unit and the manifold it lies on, an
operator's two ends) are read from those rows; arrays are files of the subject's Zarr tree, read only when their values are needed.

## Level operators and measurements

| word | means |
|---|---|
| **reduction** | The operator from a finer level to a coarser one: each row a coarse cell, holding its finer cells' weights. **Sharp** when each finer cell is in one coarse cell (weights 0 or 1, or 1/n for a mean); **soft** when rows overlap (kernel weights: frequency kernels, wavelets). |
| **expansion** | The operator from a coarser level back to a finer one: the synthesis. It undoes the reduction when the kernels form a partition of unity; otherwise it is the reduction's recorded pair. |
| **measurement** | A **field on a coarser level**, made by reducing a field with a named measure: the reduction operator applied to the field (sum, mean), or to a pointwise function of it (power: the mean of the squares), or, for order statistics (maximum, median), computed over each coarse cell's finer cells from the reduction's pattern. Its provenance names the field, the reduction and the measure. A ratio of measurements is derived when read. |

## Values

| word | means |
|---|---|
| **number type** | Real, complex or quaternion. |
| **components** | How many numbers each cell holds: 1 (a scalar), 2 (a tangent vector), 3 (a vector in a coordinate system). |
| **features** | The value type of a field of more than three channels that are not a vector, a matrix or a tensor: the feature channels a convolution or a channel map makes (`value_type` `features`; its channels are its components, any number above three). A `vector2`, `vector3`, `quaternion`, `matrix3` or `hermitian3` keeps its geometric meaning and a fixed count of numbers; features have none. |
| **quantity** | What the values are: power, current, phase current (the words of the flow analysis: *Phase and amplitude*, above). |
| **unit** | The values' unit: T, nA·m, m/s. |
| **thickness** | The cortex's thickness at a vertex: the mean of the distance from the white surface to the closest point of the pial and from the pial to the closest point of the white, capped (5 mm by default). A field on the pial, in mm. |
| **self-intersection** | A face of a surface that crosses another face it shares no vertex with. Measured on request (the surface measures), stored as a selection of the faces. |

## Phase and amplitude: the words of the flow analysis

One name each, used the same way in the code, its docs and its outputs.

| word | means |
|---|---|
| **phase** θ | Where in its cycle a band signal is, at one place and time: w = \|w\| e^{iθ}. |
| **power** | \|w\|², the band signal's amplitude squared, at one place and time. |
| **phase gradient** | ∇θ: how fast the phase changes across the surface, and in which direction (rad/m). For one wave, its wavenumber. |
| **phase current** | P = \|w\|² ∇θ = Im(w̄ ∇w): the phase gradient weighted by power, at one place and time. |
| **total phase current** | P̄: the phase current summed over a stated span (a time cell, or the whole recording). Through a linear read-out it is a closed form of the cross-spectrum's imaginary part, Im C. |
| **cross-spectrum** | A field on the product M x M x F (with time cells, M x M x F x T): C(x, y, f) = E[u(x) conj(u(y))], u the band coefficient of a field on M. Hermitian: swapped, it is its own conjugate. Its **representation** is how its values are held, never a different field: **dense** (small manifolds only), **factored** (a sum of draws, C = sum w_s u_s conj(u_s): the stored chunk spectra) or **in product modes** (coefficients on the products of eigenmodes). |
| **swap** | The involution of M x M that exchanges the factors: (swap C)(x, y) = C(y, x). A cross-spectrum's real part is even under it, its imaginary part odd. |
| **diagonal pullback** | A field on M x M read at the pairs (x, x): a field on M. Of a cross-spectrum, the power. |
| **transverse derivative** | The derivative of a field on M x M across the diagonal, read on the diagonal: of a cross-spectrum, the phase current, Im C(tip, tail) on each oriented edge (A² dθ to first order). |
| **near-diagonal** | The pairs of a manifold's vertices within a stated number of rings of each other: a selection of the vertices of M x M (the diagonal and its neighbours). |
| **standing part**, **travelling part** | The two parts of a cross-spectrum: the real part (in-phase coupling, standing patterns) and the imaginary, lagged part (from which the phase current comes). A whole-recording cross-spectrum keeps only the net travelling part: motion that cancels over the span appears as standing. |
| **gradient part**, **rotational part**, **harmonic part** | The Helmholtz–Hodge split of a phase current: the gradient of a potential α (exact; no rotation), the circulation of a stream function ψ (coexact; no sources or sinks), and the remainder. On a mesh they are the exact, coexact and harmonic parts of the edge 1-form. |
| **gradient**, **divergence**, **curl** | The standard operators on the surface: ∇f, the steepest increase of a function f; div v, the outflow of a tangent field v per unit area; curl v, its circulation per unit area about the outward normal n (n · curl v, a scalar on a surface). |
| **potential** α | The function whose gradient is the gradient part of a phase current: P̄_gradient = ∇α. |
| **stream function** ψ | The function that gives the rotational part: P̄_rotational = n × ∇ψ (n the outward normal). |
| **source**, **sink** | Where the phase direction −P̄ diverges (div(−P̄) > 0) or converges (< 0). Defined on the phase direction, not on P̄: the gradient part's −P̄ = −∇α has div = −Δα, positive at α's maxima, so a **source is a maximum of α** and a **sink a minimum of α** (on P̄ itself the signs flip). |
| **right-handed (counterclockwise)**, **left-handed (clockwise)** | The sense of rotation of the phase direction about the outward normal, seen from outside the surface: n · curl(−P̄_rotational) = −Δψ, positive (right-handed, counterclockwise) at a **maximum of ψ**, negative (left-handed, clockwise) at a **minimum of ψ**. The extrema decide the sense, not the sign of ψ (ψ is defined up to a constant). The **rotation centres** are ψ's extrema. |
| **energy shares** | Each part's fraction of the total phase current's energy (\|P̄\|² over the surface); the parts are orthogonal, so the shares sum to 1. |
| **phase direction** | −P̄ / \|P̄\|: the way the phase travels (the phase current points toward where the phase is ahead). |
| **phase speed** | 2πf · power / \|P̄\| (m/s), f the frequency member's. Exact for one travelling wave; standing parts and mixtures inflate it. |
| **phase velocity** | Phase speed times phase direction: −2πf · power · P̄ / \|P̄\|². Read only where the phase current is consistent. |
| **amplitude lag** | The lag between two places' amplitude envelopes (orthogonalised, so zero-lag leakage is removed): a separate method from the phase current. |
| **group speed**, **group direction**, **group velocity** | The motion of the amplitude envelope, from amplitude lags. Equal to the phase velocity only for a packet moving rigidly. |
| **envelope flow** | The optical flow of the amplitude envelope. Not a phase current. |

## Storage, not scale

| word | means |
|---|---|
| **chunk** | The unit a recording is loaded in: 2^15 samples (by construction, the cells of level 15 of the time line). |
| **shard** | The unit a recording is stored in: 2^17 samples. |
| **atom** | One cell of a joint level of frequency and eigenvalue: a wavelet on the frequency line times a band of eigenmodes on the eigenvalue line, applied as one gain on a spectrum in eigenmode coordinates. Its frequency gain is also its taper in time. An atom has no cross-spectrum of its own: it is a weighting of the cross-spectrum (eigenmode x eigenmode x frequency). |
| **filter** | A gain over a spectral domain (frequency, eigenvalue, or both), applied to a field's spectrum: one member of a filterbank. |
| **filterbank** | A set of filters covering a spectral domain: a **time filterbank** on the frequency line, a **graph filterbank** on a manifold's eigenvalue line (surfaces and graph manifolds alike), a **joint filterbank** on their product (its filters are atoms). Designed by the shared gain shapes; applied through the operator forms (analysis, synthesis, dual). A manifold's method designs one of the three from its grid: one filter per grid level. |
| **band** | A range of frequencies or eigenvalues, in the bandpass sense (a bandwidth, a bandstop, a named band such as alpha). |
| **coverage** | Of a filter applied through stored eigenmodes: the fraction of its gain energy over the domain that lies within the largest solved eigenvalue. A filter not covered is applied by its Chebyshev polynomial or refused, never dropped. |
| **store** (the option) | Where a run puts an object it makes, chosen by the caller for any object by the name the definition gives it: `subject` (written to the subject package), `session` (held in the session, written later by `store`), `run` (held for the run only). Never a definition's or a node's choice; never part of an object's id or a cache key. |
| **recipe** | An object kept by its rows and its derivation, with no arrays: an input of a written object that was not itself written. It answers its attributes from its rows; its values are made again from its derivation when a run needs them (`missing: recompute`) or the run is refused (`missing: refuse`). Never a cache hit. |
| **overlap** | The samples a chunk's transform takes in beyond the chunk, on each side, from the neighbouring chunks (mirrored at the recording's two ends), so that a kernel applied to the chunk is correct inside it; the overlapping samples are dropped from the chunk's results. Stated in samples. Neighbouring chunks' transforms then share samples, as overlapping segments do in Welch's estimate: with an overlap of half a chunk on each side the transform is two chunks long (a power of two) and every sample is taken in exactly twice. |

## Recordings

| word | means |
|---|---|
| **channel** | One recorded signal: a row of a recording (MEG, reference, EOG, ECG, stimulus). Data. |
| **subjects** | The template's manifold of its subjects: points, one element a subject (no geometry, no coordinate system), named by a dictionary; subjects are appended, never renumbered. A **group** of subjects is a set on it (each subject its own member). |
| **sensor** | A physical detector with a position and an orientation (an MEG gradiometer or magnetometer, an EEG electrode). Geometry. A sensor surface's vertices are sensors; a selection says which channel records each. |

## The library: the mathematics, then the methods

| word | meaning |
|---|---|
| **the mathematics** | The compute library, in folders by toolbox: `core`, `linear_algebra`, `statistics`, `signal`, `optimisation`, `geometry`, `exterior_calculus`, `spectral_geometry`, `grids`, `anatomy`, `meeg`. The namespaces `nxr::<grouping>`, node prefixes and binding submodules keep the earlier grouping names (`operators`, `selection`, `spectral`, `grid`, ...). |
| **method** | A published scientific procedure with its named reference (Brainstorm's minimum norm, Welch's PSD): what a pipeline reproduces, through its preset. Never a word for the computation itself. |
| **pipeline** | A named composition of operations on the four classes, written in YAML: its inputs and outputs (each a manifold, field, selection or operator), its parameters with defaults and presets, and its steps (each an operation of the library). The session runs it: it reads the inputs (a recording chunk by chunk over its time line), checks the composition on attributes (`check_fits`), writes its description (`describe`) and hands it to an engine. A pipeline **family** (`flow`, `opticalflow`, `bursts`, `meeg`) groups pipelines by purpose. The pipelines still run by the older runner and expression executor move to the session. |
| **graph** | A graph manifold only: vertices and edges, the topology under meshes and complexes. Never a computation. |
| **optical flow** | The apparent motion of a map between frames (a variational solve), always named as such; it is not the phase or amplitude flow of a cross-spectrum. |

## Retired words and what they become

| retired | becomes |
|---|---|
| domain, target (in types) | manifold, rank, level; from / to for an operator's ends |
| frame (on its own) | tangent frame; coordinate system; or a level of the time line |
| tile | a cell of a coarser level: always a Selection of a grid, never a private array of labels or a private struct (a time window is a Selection of the time lattice) |
| partition, kernel set | a coarser level and its reduction operator (sharp, soft) |
| separable / joint level | a product of levels / a level of a product manifold |
| flow (alone, for the phase current), flow map, total flow, lag flow, lagged flow, phase-gradient flux | phase current; total phase current (with its span) |
| summed phase current | total phase current |
| travel part, rotation part (of a phase current) | gradient part, rotational part (exact, coexact) |
| travel direction, travel speed (of the phase) | phase direction, phase speed |
| voices per octave, cells per octave | a level's spacing on a logarithmic axis |
| member, leaf, rung | a cell of a level, or a level |
| pyramid, ladder (of levels), roll-up | the levels of a manifold and their reductions |
| segment, window (as time units) | a cell of a level of the time line; overlapping ones (Welch's) are a soft level |
| scale (as a noun for a level) | level |
| halo | overlap |
| gather | a measurement |
| cell (anything other than a manifold's cell) | the word above that fits |
| group package (a package of kind `group`) | the dataset's **template**: a cohort's results are written into it (format 56) |
| template reference (a subject naming its template) | none: a subject names no template; the template refers to its subjects (format 56) |
| graph (of nodes), compute graph, pipeline graph, graph executor, expression, definition (of a pipeline) | a pipeline (its YAML file); its run is the session's (the expression checker and executor in `pipelines/expression/` are deprecated) |
| toolbox `signal`, `select`, `measurement`, `stats`, `synthesis`, `quantity`; library `meeg` (`nxr_meeg`) | the grouping of the mathematics each function is (`spectral`, `grid` or `selection`, `selection` or `statistics`, `statistics`, `geometry` or `statistics`, `core`; `meeg`, `nxr_meeg`) |

## The operations library and the one way to compute (2026-12-21)

| word | meaning |
|---|---|
| **operation** | One entry of the operations library, declared once with its id, family, layer, home toolbox, the manifold, cells and value type at its two ends, whether it is linear, its forms in each basis and its implementations. The library is a catalogue and holds no mathematics. Every operation is an Operator. |
| **implementation** | A function that runs an operation on one engine (the engine, the function, its file), and the callable the session runs when a layer has bound one. An operation has one implementation per engine. |
| **composition** | Operators applied to Fields by id, checked on attributes (`check_fits`), described as one document (`describe`) and run by an engine. A recipe is a composition definition. |
| **form** | How an operation is given in a basis: its cells (the manifold's own cells) or its spectrum (gains on a basis). A form may be a stored matrix or a function an engine runs by name. |

**Retired words** (not used in new code, comments, names or docs; existing uses are removed, never extended): **make** (building an object by computation is an operation like any other), **node**, **pipeline runner**, **expression checker**, **realisation** (say implementation), and any time-specific loop or class (time is a lattice; the loop over a long lattice is the session's, organised by Selections).

