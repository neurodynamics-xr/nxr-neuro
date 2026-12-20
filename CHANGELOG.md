# Changelog

## Unreleased (0.5.26 to 0.5.39)

### Added
- THE STORE OPTION FOR EVERY OBJECT: where a run writes an object (subject, session or run) is the caller's option by the object's name, in both runners
  and every face (`--store`, `--store-default`, `--store-intermediates`; `run_pipeline(store=...)` in Python and the session; the web app's pipeline call);
  the outputs are written and the intermediates held by default. A written object's unwritten inputs are kept as recipes (rows and derivation, no arrays).
  `--missing recompute|refuse` (Python and the session: `missing=`): an input kept as a recipe is made again from its derivation, said with its recipe and
  bytes, or the run is refused naming them. Tests: `test_store_option`, `test_object_store`, `test_rfft_store`, `test_pipeline_product`,
  `test_source_flow_store`, `test_runner_execute`, Python `test_run_pipeline_store`.
- THE DESCRIPTION'S BYTES BY DATA TYPE (#463): arrays, inputs, held, workspace and peak count each array by its dtype and each field by its data_type (8 bytes a
  float64 value, 4 a float32 or int32); a data type with no known width is refused. Test: `test_release` (a float64 run counts twice the float32 one).
- THE GRID'S NEAR FIELD (#464): `volume_biot_savart` and the magnetic `volume_streamlines` with `field: grid` take `grid_exact_within` (lattice spacings, default 0:
  the grid alone): the tetrahedra whose centroid is within it of a read point are summed in closed form and their share of the grid removed
  (particle-particle particle-mesh; `latticeShareOfElements` gives the grid's share by its stencils, exact to rounding against the transform). Inside a 40 mm
  sphere at 3 mm against Ampere: 4.5% / 106% (median / 95th percentile) alone; 4 spacings 2.5% / 19%; 6 spacings 1.0% / 3.1%. The grid's share is composed
  first: per point, its read stencil and the curl are applied to the kernel once over the box of deposit nodes its elements reach (three two-tap passes), so an
  element costs 48 table reads instead of 768 kernel reads (the share at 6 spacings: about 2 ms a point before, 0.09 ms now, equal to the transform to 1e-15).
  At 6 spacings the correction now costs about 0.5 ms a point, most of it the closed-form tetrahedra (0.34 ms) and their lists (0.05 ms); the default stays 0.
- THE FORM `barrier_flow` (L-M29): the flow toward targets under the non-crossing barrier as a described form, the vertices' start `x` and `target` on a surface (several as
  one mesh), its faces an array of the description and an optional `surface` labelling, every option stated (the separation has no default). The C++ engine runs flowToward
  in double and records each flow's measures (`barrier_flows`); the type schema's forms list it. Test: `test_form_barrier_flow`.
  Its result is held in float32, so it raises the resolution to 32 float32 spacings at the coordinates' largest magnitude (recorded), and rounding cannot make a crossing.
  The charts' TSL engine runs the same description (`runBarrierFlow`, nine compute programs, the state on the device); browser test `apps/reconstruct/barrier.gpu.test.ts`.
- THE BARRIER'S BAND LEAVES NO ROOM AND IS AT LEAST THE RESOLUTION WIDE (L-M29, #462): a pair with separation - max(band separation, resolution) <= d0 <= separation is not
  brought closer (its floor is d0; before, the band's lower end). Pairs pressed against the gap close a share of the room above it each step, so their room shrinks to the
  rounding of their distance; the floor then left no room just above the separation and the band's width just below it, so the last bits decided whether a vertex slid along
  the other surface or stopped, and two realisations (double with absolute or relative coordinates, float32) ended far apart (2,548, 2,013 and 1,945 of 5,124 vertices on
  their inputs after 500 steps on the tight folds). Now the floor leaves no room on either side and the outcomes agree (2,019, 2,018, 1,993). The TSL engine holds each vertex
  as its displacement from its target, so a move is rounded relative to it (1,993 to 2,020). The browser test's parity holds over the whole 500 steps (C++ 1,960, TSL 1,947).
- The parallel helpers (`forRanges`, `orderedPieces`) start no thread in a WebAssembly build, whatever count the caller asks for (the white and pial repair was refused there).
- THE BARRIER'S BAND AT THE GAP AND ITS RESOLUTION (L-M29, #455): `surface_barrier::Options` takes `band` (relative, default 1e-6) and `resolution` (a distance, default 0). A pair with
  separation (1 - band) <= d0 <= separation counts as at the separation and keeps the gap (its floor the band's lower end): before, the floor jumped at d0 = separation from the
  separation to a tenth of it, so a pair regrown at the gap kept it or closed to a tenth of it by the last bit of its distance, and a double and a float32 realisation kept different
  pairs. A pair closer than `resolution` is not brought closer at all (the float32 guard of a GPU realisation; 0 in C++). Both are options of `repair_white_pial` (derivation
  "repair_white_pial 6") and `surface_noncrossing` (node `geometry.surface_noncrossing`), stated back in their derivations, and of the Python face's `repairWhitePial`.
- SURFACE_NONCROSSING'S GAP BETWEEN THE SURFACES ONLY (L-M29, #409): the make `surface_noncrossing` (node `geometry.surface_noncrossing`) takes `gap_within_surface` (default true, as
  before), passed to the repair's flow. The definition `anatomy/surface_fit` states it false (`repair_gap_within_surface`), with its reason.
- THE LINES OF A FIELD ON A TETRAHEDRAL MESH (L-DR04): the makes `volume_streamlines` and `volume_seeds` (`nxr::geometry::volume_field_lines`). `volume_streamlines` traces the lines of the volume current (`kind` current: a vector a tetrahedron,
  `interpolation` cell or vertex) or of the magnetic field (`kind` magnetic: B evaluated along the line from the current elements, with the primary dipole and the subtraction's interface currents as in `volume_biot_savart`), both ways from given
  seeds, by the fourth-order Runge-Kutta rule with steps of `step` mm of arc, each way cut at `max_length` or on leaving the mesh; a forward way that returns to its seed ends there, the line closed (`closing`). All lines advance together: four batched
  reads of the field a step. It makes the paths (points), their line labelling and magnitude, and per seed whether the line closed and its length. `volume_seeds` makes the seeds of the field view: `source_sphere` (points of a sphere round the
  source, each carrying the same outflow of the current) and `moment_circles` (circles round the moment's axis, for the magnetic field). Tests: `test_make_volume_lines` (the current's lines against the invariant of the dipole in a sphere with an insulating boundary; the magnetic field's lines close round the axis).
- `volume_streamlines` (`kind` current) and `volume_seeds` (`source_sphere`) read the current `recovered` by default (`interpolation`: recovered | vertex | cell): at each
  vertex the vector fitted by least squares as a linear function of position to the tetrahedra's vectors at their centroids (superconvergent patch recovery,
  Zienkiewicz and Zhu 1992; the patch grown a ring where it is too small or flat), linear in each tetrahedron; second order (on the Kuhn lattice's symmetric stars it
  equals the vertex mean). An optional `conductivity` makes the tetrahedra of one conductivity a region: a vertex on an interface takes one value a side (vertex and
  recovered). `test_make_volume_lines` holds the drift of the sphere's line invariant to a bound derived from the mesh size (K h^2 |D^3 phi| / |grad phi| along the
  line, K = 0.737 for the Kuhn star and the linear reading) at 4, 2.83 and 2 mm, and the drift falls as h^2.
- `volume_streamlines` (`kind` magnetic) and `volume_biot_savart` take `field`: `grid` or `direct` (L-M33). `grid` deposits the current's elements (and the subtraction's
  interface elements, `unboundedCurrentElements`) once on a lattice of `grid_spacing` mm (default 3) with `grid_padding` mm (default 20) round them and the points
  (`lattice_conduction::depositElements`, `latticeAround`: counts of factors 2, 3 and 5), takes A = mu_0 G * J by the FFT on twice the lattice and B = dA, and reads B at
  each point trilinearly (O(1) a point; a point off the lattice is summed directly); `direct` sums every element at every point (O(E) a point). The default is `grid`
  for the lines (read at every Runge-Kutta stage) and `direct` for `volume_biot_savart` (a sensor's reading). Outside the current the grid's error is within the
  derived bound mu_0 / (4 pi) 5.5 h^2 sum_e |I_e| / (d_e - 4 h)^4; inside the conductor it is nearer the exact field than the sum over point elements, whose
  near field made the magnetic lines jagged. Test: `test_make_volume_lines`.
- `volume_biot_savart` takes `normals` (a vector field on `points`: a coil's normal at each sensor) and then also makes `normal_component`, B . n / |n| at each point.
- `volume_read_points` reads NaN outside the mesh (before: a value clamped to the nearest tetrahedron near the mesh, NaN farther) and makes `inside` (1 where a value was read). `outside_distance` (mm, default 0) keeps the clamped read within that distance, for
  a sensor on a faceted scalp.
- charts: `Surface.colorKey` (the clim while the surface is painted by the colormap) and `Axes.colorbarLabel` (the colorbar's unit label); `Volume` reads a voxel that is not a number as `voidValue` (default the range's floor); `Traces` strides a sample-major buffer by the buffer's channel count.
- THE REPAIR'S GAP BETWEEN THE SURFACES ONLY (L-M29): `repair_white_pial` takes `gap_within_surface` (default true, as before: every pair keeps the gap, within the white, within the pial and
  between them; false: the gap is kept between the white and the pial only, a pair within one surface still never crossing and keeping `least`). The barrier's `Options::surface` (a label a
  vertex) carries it. With a gap near the mesh's edge length (the reconstruction app's 0.5 mm on surfaces of about 0.6 mm edges) the pairs within one surface hold most vertices short of their
  inputs: on a synthetic folded pair of 163,842 vertices a surface at gap 0.5, false brought 319,962 of 327,684 vertices back onto their inputs in 110 s where true brought 230,489 in 994 s. The
  derivation text is `repair_white_pial 5`; the Python face and the web typings take it.
- DERIVED IDS FOR WHAT THE RECONSTRUCTION APP BRINGS BACK FROM THE PAGE (#447): the server's `/api/describe` takes the held outputs' roles (`outputs`) and returns `made`, the ids
  `run_stored_composition` gives those outputs for the same subject, composition, transition and input fields; `/api/fieldvalues` takes that `id` and returns the field already in play
  under it; `/api/surface` gives the surface made from a field's rows an id derived from its arguments. A second Reconstruct of the same image in one session finds the four surfaces,
  and so the white and pial repair, instead of recomputing them. The Python face's `Field.made` and `Manifold.surface` take `id`; `derivation_id` and `made_id` (identity by derivation) are exposed.
- THE MAKE `interpolate_sensors` (L-M23, topography interpolation) and `nxr::meeg::sphericalSplineMatrix`: the spherical spline of Perrin et al. (1989) of the values at a points manifold (the sensors) onto a surface or
  points manifold in the same coordinate system, as one dense operator [target cells x sensors] that composes with a chain; options `stiffness` (4), `legendre_terms` (50), `regularization` (1e-5), `centre` (none: the sphere
  fitted to the sensors). Equal to MNE-Python's interpolation matrix to 1e-11 (golden on synthetic sensors). Python `Session.interpolate_sensors`, web `session.interpolate_sensors`. Tests: `test_spherical_spline`, `test_make_interpolate_sensors`.
- THE SURFACE FIT'S TWO-PASS MASK (L-C07): options `weights_margin` (the given weights' region grown by that distance, mm), `mask_from_pial` with `pial_mask_margin` (the weights rebuilt as the interior of the
  start pial surfaces grown by that distance, mm) and `statistics_in_weights` (the intensity quantile over the voxels inside the weights). The `surface_fit` definition grows the carried mask by
  `weights_margin` (5 mm) for the first two fits, then runs a third fit (`iterations_mask`) from the second's surfaces in the mask rebuilt from their pial (`pial_mask_margin`, 5 mm), the statistics inside the mask.
- THE SURFACE FIT'S STOPPING RULE (L-C07): `energy_tolerance` (a share of the last accepted energy, default 0.0001; 0: off): an accepted iteration whose energy changed by less than it ends its smoothing
  stage (the next of `smoothing_times` starts at once) and the last stage ends the fit; `iterations` (`iterations_white`, `iterations_pial` in the pipeline) is the step cap. The point spread stays
  an option at 0.5 mm. The result says whether the rule ended the fit (`converged`).
- THE REPAIR FLOW'S STALL STOP (L-M29): `flowToward` and `repair_white_pial` take `stall_steps` (a whole number of 0 or more, default 0: off): the flow also ends when the count of vertices at their
  inputs has not improved over that many steps (`stalled` says so). The make's derivation text is `repair_white_pial 4` (the parameter is stated back); the Python face takes `stall_steps` and returns `stalled`.
- THE NON-CROSSING FLOW'S STOPPING RULE (L-M29): `flowToward` and `repair_white_pial` take `move_tolerance` (a share of the mean edge, default 0.001, above 0): the flow ends after
  the first step in which no vertex moved further than that, or when every vertex is on its target, or after `max_steps`. (`tolerance` served for this before and still says when
  a vertex is on its target, counted in `reached`; both defaults are as before.) The result says whether the rule ended it (`settled`), the last step's largest move and the
  barrier's wall time by phase (grid, pairs, rounds); the record is unchanged and the derivation text is `repair_white_pial 3`. The barrier's pair search and rounds take
  their work in small units from one shared counter (an even load across threads whatever the crowding), and the rounds keep each pair's start distance instead of
  computing it again every round.
- THE MAKE `carry_by_transition` (L-M23, L-M25): what lies in a transition's from volume carried into its to volume: surfaces vertex by vertex through the
  affine (faces kept, in the to volume's coordinate system) and a field on the from lattice read at every voxel of the to lattice through the composed inverse
  (`interpolation` nearest or trilinear with no default, `fill`, and `level` for a mask). With register_affine's transition it carries a template's surfaces and
  brain mask onto a subject's volume. Python `Session.carry_by_transition`, web `session.carry_by_transition`. Test: `test_make_carry_by_transition`.
- THE NON-CROSSING BARRIER (L-M29, `nxr/geometry/surface_barrier.h`): `limitStep(positions, faces, step, options)` returns the part of a proposed step a triangle mesh may take
  without any point coming closer to a face, or edge to an edge, than its floor (conservative advancement of point-face and edge-edge pairs, per-vertex shares of the step), and
  `flowToward` moves a mesh toward targets under it; Python `limitStep`. Its candidate pairs are bounded for any shares of the step (two surfaces moving together, one
  stopped, are still tested), and `least` (a thousandth of the mean edge by default) is the least distance a pair is let come to, so a pair pulled together step after
  step does not close down to rounding. `closestOnTriangle` and `segmentDistanceSquared` are public in `surface_measures.h`.
  Its pair search is indexed and batched: one grid of the step's swept boxes (inflated by a quarter of the reach, cells of the reach), each cell's points against
  its faces and edges against its edges on the process's threads, each pair tested once, and a pair kept only when its distance less the most its distance can
  fall under any shares of the step, max(|u_i|, |u_j|, |u_i - u_j|) over a vertex of each side, is below its floor (a pair whose vertices do not move is never
  kept). A smooth step of two 163,842-vertex spheres takes about 0.6 s.
  `repairWhitePial` starts the white from a crossing-free state: where the untangling leaves crossings (or a crease folded past a half turn), the white is
  smoothed over those vertices, widening to the whole surface (and there doubling the last time while it is not enough, at most 16 times), until it crosses
  nothing, then flows back toward its input under the barrier with the pial.
- **Cross-spectra as fields on a product M x M** (#388; `nxr/exterior_calculus/product_complex.h`, `product_fields.h`; L-M40, L-D11, L-H03, L-E13, L-E14, L-M41, L-D12, L-M42, L-E15, proposals): the product of cell complexes with the Leibniz derivative, star and Laplacian; a field on a product held dense, factored (its draws) or in modes, with swap, pullback to the diagonal, phase current, near-diagonal pairs, separable gain and product Laplacian; the session makes `cross_spectrum`, `product_swap`, `diagonal_pullback`, `phase_current`, `near_diagonal`, `product_gain`, `product_laplacian` and `product_complex`, the nodes `geometry.product_*`, and the Python and web methods of the same names. The sensor, source and connectome flow nodes read their cross-spectra through the product's operators (`readPairs`); their outputs are unchanged.
- SMALL GEOMETRY FUNCTIONS ON ARRAYS: `homology(faces, n_vertices)` and `homologyOfMask(mask)` (L-ME19, with `verticesInNoFace`); `eulerCharacteristic(faces, n_vertices)` on arrays; `surfaceArrays(..., isolated_vertices)`
  (`"refuse"` by default, naming the vertices in no face; `"drop"` builds on the others and returns `vertexMap` and `isolatedVertices`, which count in b0 and in chi); `sampleMillimetres` and
  `sampleWithGradient` (L-M25: a volume read at millimetre points, with the trilinear interpolant's gradient in millimetres); `signedDistanceGrid` (L-ME18: the signed distance of a closed surface
  at a lattice's voxels, in batches of planes); and the make `exterior_calculus` gains `laplacian` (the cotangent stiffness) and `bending` (the bending operator, L hodge0^-1 L) as operators
  (L-E01). The Python `repairWhitePial` takes the smoothing fallback's `smoothing_times` and `smoothing_rings` and returns its record (the Python face is not built in this change).
- THE SMOOTHING FALLBACK of `repair_white_pial` (L-M29, `repairWhitePial`): when the passes leave crossings, the crossing patches of both surfaces (the vertices of the crossing faces
  and of the wrong-side vertices, grown by `smoothing_rings` rings, default 2) are smoothed implicitly, `(I + t L) x = x0` with the others held, for each of `smoothing_times` in turn
  (default 1, 2, 4, 8, 16, 32, 64; the empty list: none; all stated in the derivation), the passes run again after each, and the first time that leaves nothing is kept. The record gains
  `white_pial_crossing_before` and `_after` (a face crossing the other surface, which the passes did not count), `smoothing_time` and `smoothed_vertices`. The golden is the prototype
  (`gen_repair_smoothing.py`: noisy synthetic pairs the passes leave crossing each other with every vertex on its right side). On every face.
- THE MAKES `repair_shells` and `check_shells` (L-M29, `nxr::geometry::nested_shells`): an ordered list of closed surfaces, each with its own faces (an inner skull, an outer skull, a scalp),
  repaired to a gap (one number, or one for each neighbouring pair; no default) or only measured. The repair is `repairWhitePial`'s passes for N shells: every vertex of an inner shell at
  least `gap` inside the next and every vertex of an outer at least `gap` outside the inner, vertex to surface (the gap between two edges is not guaranteed: the check measures it
  exactly, edge to edge, with `leastDistance`); holes and handles are reported, not repaired; the barrier fit is not ported. The check's record has, per shell, closed, the Betti
  numbers, the self-crossing faces and the boundary and non-manifold edges, and per pair the crossings, the nesting violations, the vertices within the gap and the least gap.
  The golden is the prototype's orchestration on synthetic shells with planted defects (`gen_nested_shells.py`). On every face (Python `Session.repair_shells` and
  `Session.check_shells`, web the same, the types).
- THE MAKE `homology` (L-ME19): a manifold's Betti numbers on request, kept as its rows, for a manifold already stored (the io task `keep homology` writes its subject's
  package) or made. Rows present answer without reading an array; a product's numbers are its factors' multiplied; a surface whose edges an operator names (an intrinsic
  triangulation) takes `boundary`, its operator of cells 1 to 2 (`bettiOfNamedEdgeSurface`). With `field` and `threshold` a voxel mask's numbers are made as a record
  (a manifold of one point with the fields `b0`, `b1`, `b2`). A made product now records its cells' counts by rank. On every face (Python `Session.homology`, web
  `session.homology` and `homology_of_mask`, the types).
- A MANIFOLD'S HOMOLOGY (L-ME19): its Betti numbers by rank, from the boundary maps over the field with two elements (exact, no orientation; equal to the rational
  numbers when the homology has no 2-torsion: a projective plane is (1, 1, 1) here and (1, 0, 0) over the rationals). `nxr::geometry::homology` finds them by sparse
  column elimination from the top rank (clearing), with exact fast paths: points, a product of paths and circles (Kunneth), a graph (components and E - V + b0), a
  triangle mesh (vertex components, closed sheets, b1 = b0 + b2 - chi, O(F log F); an edge in three faces takes the general route) and a voxel set of a lattice taken
  as the closed cubes of its voxels (components of the set under 26-connectivity and of its complement under 6, the Euler characteristic counted once a cell; O(N)).
  The object store gains the table `homology (manifold_id, rank, betti)`, rows only, deleted with the manifold; a record's `betti` writes them with the manifold,
  `ObjectStore::keep_homology` keeps them for a manifold already stored without (on request, never at open); a store made before the table gains it when opened for
  writing and reads null when opened read-only. A manifold's properties `betti` (an array by rank) and `euler_characteristic` read the rows and are null when none were
  kept, on every face that lists properties (Python, web). A made line, points and a volume carry theirs; a surface made by `parametric` or `repair_white_pial` finds
  them from its faces. io never links compute, so a writer that holds the boundary maps hands the numbers in.
- A POINTWISE FORMULA READS FIELDS (closes #372): the variables of the form `expression` may name input fields of its step (the step's `inputs` roles, a role being
  the variable's name) besides the manifold's coordinates. A field on the expression's manifold is read at each cell; a field of one cell (a `reduce` step's
  output, one value a channel) is broadcast to every cell; one channel each. Min-max rescaling is `reduce` (minimum), `reduce` (maximum), then
  `(value - low) / (high - low)`. A role that is also a coordinate (`x`, `y`, `z`, an axis name) is refused, not shadowed; so are a field of several channels, a
  field on another manifold of more than one cell, an input no formula reads and the role `positions`. The C++ engine evaluates it; the description's operator
  states each input in `inputs`.
- THE MAKE `thickness` (L-ME18's composite, `nxr::geometry::surface_measures::thickness`): the cortex's thickness from a white and a pial surface of one topology
  and a `cap` (no default), a scalar field on the pial's vertices in the positions' unit (the mean of the two closest distances, capped); the id derives from the
  inputs and the cap. On every face (Python `Session.thickness`, web `session.thickness`, the types).
- THE MAKE `repair_white_pial` (L-M29, `nxr::geometry::surface_repair::repairWhitePial`): a white and a pial surface of one topology made two repaired surfaces (the
  self-intersections removed, the white put inside the pial by `gap`, which has no default) and a record, a manifold of one point with the passes and the counts of
  crossing faces and of vertices on the wrong side, before and after; `max_rounds` and `max_passes` stated in the derivation. The ids derive from the inputs and the
  options. On every face (Python `Session.repair_white_pial`, web `session.repair_white_pial`, the types).
- THE MAKE `register_affine` (L-M28, `nxr::geometry::registerAffine`): a moving volume's field registered affinely to a template volume's, with the template's brain
  field (the cut share, refused naming `cut_fraction` above `max_cut`), every option of `AffineOptions` stated in the derivation. It makes a transition operator
  from the template volume's millimetres to the moving volume's (new `Operator::transition`: one affine [3 x 4], a stored transition's kind, no form) and a record,
  a manifold of one point with the fields `loss`, `start_pitch`, `start_rise` and `cut_fraction`; ids derive from the inputs and the options. On every face
  (Python `Session.register_affine`, web `session.register_affine`, the types).
- THE FORM `reduce` (L-ME01's rules `minimum` and `maximum`) runs on the C++ engine: a field reduced over all the cells of its manifold, one value a channel on a
  one-cell manifold, by the measures registry's merge rules (`roll_values`); a NaN gives NaN. The description's `form` enum gains it (schema, web types).
  Goldens from torch's `amin` and `amax`.
- THE FORM `channel_map` (L-O02) runs on the C++ engine: a dense map on the channel factor, the identity on the cells (`y = W x + bias`, an added field and the
  rectifier fused in the same pass): a folded batch normalisation, a linear layer on vertex features. The description's `form` enum and `params` text gain it
  (the schema, the web types). Goldens from torch's linear layer.
- THE FORM `sample_at_points` RUNS ON THE C++ ENGINE (L-M25): a volume's field read trilinear, corners aligned, at the positions of a points manifold or a surface (in
  the volume's millimetres, through the inverse of its voxel-to-mm), at a field of positions (millimetres, voxel indices or torch's normalised grid) or at the voxels
  of another volume through a stated affine map (the patch read). The document states `outside` (`clamp` or `zero`), `coordinates` and `affine`; the realisation
  reuses `geometry::lattice::sample` and `resample`. The row L-M25 now reads onto any manifold (its to end is `any`). Goldens from torch's `grid_sample`.
- THE FORM `convolution` RUNS ON THE C++ ENGINE (L-F02 on a lattice): `Cin` to `Cout` channels, a cubic kernel, a stride, zero padding, or transposed (torch's
  `conv3d` and `conv_transpose3d`), with the bias, an added field and the rectifier fused in the same pass. The document states every parameter (`kernel`,
  `stride`, `pad`, `transpose`, `relu`); `convolution_grid` makes the output volume, placed where its windows are centred, and `check_fits` refuses a to volume
  placed or sized otherwise, a flag that is no flag, weights, bias or added field of another shape. Goldens from torch (`session/test/golden/gen_convolution.py`).
- TYPED EXPRESSIONS AND PARAMETRIC MANIFOLDS: an analytic field is an expression on a manifold and an analytic manifold is cells plus an expression, never a library
  row a shape. An `expression` operator takes one formula or a list of formulas (one a component) and DECLARES its result: `components`, `value_type`
  (scalar, vector, labelling; complex refused for now), `frame` (ambient, or tangent for 2 or 3 components on a surface), `unit` (default dimensionless, recorded,
  never inferred) and `rank`. `check_fits` checks the declaration against the manifold's attributes before anything runs and refuses naming the attribute: a
  count of components other than the formulas', a tangent frame off a surface, a rank the manifold has no cells of, and any rank above 0 (a formula gives point
  values; a 1-form is d0 of a vertex expression, composed). A formula on a PRODUCT reads the coordinates of every factor (sensors x time offers x y z and time).
  `Session.parametric(domain, positions, coordinate_system?)` (Python `Session.parametric`, web `session.parametric`) makes a surface from the cells of a
  domain, the triangulated lattice (`{"lattice": {"vertices", "origin", "spacing"}}`, coordinates u v, L-M26) or the icosahedral subdivision of the unit sphere
  (`{"icosahedral": {"subdivisions"}}`, coordinates x y z, L-M27), with positions given by three formulas of the domain's coordinates, evaluated once on the CPU;
  the same domain and formulas make the same id. It replaces the session's `analytic_surface` (a sphere and a plane), which had one library row for two shapes:
  a sphere of radius 50 is `parametric({"icosahedral": {"subdivisions": 4}}, ["50*x", "50*y", "50*z"])`.
- A VOLUME'S FACTORS: `Manifold.factor_manifolds()` (C++, Python, web) gives the three lines whose product is a volume's lattice, made from its attributes alone (no
  array is read): each has the axis' count, spacing, origin and unit, a name from the volume and its axis, and the id `<volume id>#<axis>` (the same volume, the
  same lines); the volume's `factors` attribute lists their ids. A made and a stored volume answer alike.
- A VOLUME'S SLICE: `Session.slice(volume, axis, index)` (Python, web) makes the cells of a volume's lattice with one axis at one voxel: the two remaining factor lines,
  the slice manifold (their product, the later axis first, placed in millimetres from the volume's voxel-to-mm transform and carrying `slice_of`: the volume, the
  axis and the index) and a `restriction` operator (L-M14, a new named form) from the volume to it. `check_fits` and `describe` handle the form and the C++ engine
  runs it as a gather (no matrix), keeping the two remaining axes in the stored order (the last axis fastest). Every id is derived from the volume, axis and index.
  Refused: an axis the volume lacks, an index outside it, a manifold that is no volume, a field on another manifold, a to manifold that is the slice of another
  volume or index. Not on the TSL engine yet.
- A volume is storable: `add volume` (`io::task::add_volume`, `nn.add.volume`, `nxr.add.volume`, MATLAB) stores a lattice of voxels with its voxel-to-mm
  transform in the form the MRI importer stores a volume (now one shared function, `lattice_volume_spec`); a stored volume reads back its `shape`, `axes` and
  `voxel_to_mm`. The session stores a made volume (and a made field on it) under its own id, as it stores a made line, surface, points or product.
- Sparse operators run on the CPU only: the description marks them `cpu_only` and `admit_run` refuses them on any other device. Geometry and
  sparse operations are procured on the CPU and stored before a run is compiled (ARCHITECTURE.md, "Two phases").
- The session runs pipelines (`nxr::session::run_pipeline`): it reads the definition, finds the inputs through the subject's objects (an input
  `made_by` another pipeline is made first), looks each step's outputs up by their derivation in the subject's store before computing, and keeps
  the declared outputs there with their derivations and names. A second run with the same inputs and parameters computes nothing. In this step it
  runs pipelines whose steps it realises (the Hodge-Dirac eigensolve) and that have no chunk loop; the others still run on the runner.
  `Subject::made_by(derivation, output)` finds what a derivation made. The intrinsic Delaunay triangulation (`intrinsic`) runs on the session
  too, its exterior calculus made on the CPU as sparse operators, so `eigensolve` runs end to end there, making its triangulation first.
  `Node::derivation()` gives how an object was made (operation, parameters, inputs), and the eigensolve reads its triangulation's construction
  options from it. `Field::made` takes the rank of the cells a field lies on.
  A description's fields carry the rank of the cells they lie on (`rank`: vertices, edges, faces, volumes) and its manifolds their count of cells
  of each rank (`cells`), so an operator between cells of different ranks composes: d0 then d1 on a field, checked, described and run by the C++
  engine. The README, the user's guide and the Python binding's README open with the four classes and a composition; the bare functions on arrays
  and `Operator @ Field` are marked deprecated there.
- SEARCHING THE OPERATIONS LIBRARY (`nxr/core/operation.h`: `searchOperations` by words, ends, linearity, engine, layer and toolbox;
  `operationCoverage`, `operationEngines`): `nxr-neuro list operations`, Python `operations.search` / `coverage` / `engines`, WebAssembly
  `operators.searchOperations` / `operationCoverage`. `tools/what_exists.py` finds the declared operations (kind `operation`) and the pipelines in the
  family folders of `pipelines/definitions/`, which it missed.
- THE ONE OPERATOR CLASS (`Operator`, `io/include/nxr/io/classes/classes.h`): stored, made or a function of a declared form (`Operator::function`;
  Python `Operator.function`, wasm `Operator.function`), with its form, its arrays by role, its numbers and its attributes (`form`, `library`,
  `linear`) copied from the operation that declares the form; an undeclared form or a manifold whose kind does not fit is refused. Only linear
  Operators compose (`nxr::session::compose`; Python `operations.compose`), into one Operator. ONE `check_fits` and ONE `describe` over the session's
  objects (Operators applied to Fields by id); the document is `$defs.description` (version 1: `operators`, consecutive linear ones composed first and
  recorded under `composed`). The session's `run` operation (a description and a device), applied by the copy that holds an engine for the device
  (`Session::set_engine`): admitted on its bytes, its held outputs put back as made objects. The operations library's declarations are their own
  library (`nxr_operations`), linked by io's classes. Version 0.5.38.
- THE FOURIER TRANSFORM OF A FIELD ON A LATTICE (L-B01 extended from a recording to a lattice's three axes; `nxr::geometry::lattice_spectrum`): the real FFT over a volume's
  axes (`forward`, numpy `rfftn`'s half spectrum, last axis half), `inverse`, and `embed`, the spectrum placed in that of a finer lattice by zero padding (an axis'
  Nyquist bin shared between the two frequencies it stands for) so that a read of it is the band-limited interpolation of the field; `frequencyRadius` is |k| of every
  bin in cycles per length, the coordinate every gain on a lattice is a function of. THE MAKE `lattice_fourier` (`direction` forward or inverse, no default): forward
  makes the frequencies (a points manifold, one a bin, its positions the signed frequencies along the lattice's axes), the complex spectrum and the radius; inverse
  makes the real field on the volume or, with `read_shape`, on a finer lattice made with the same first point and the step divided by the count ratio. On every face
  (Python `Session.lattice_fourier`, web `session.lattice_fourier`, the types). Cost O(N log N) for N voxels, the whole field on the host in one pass; no device engine yet.
- BANKS ON A LATTICE'S FREQUENCY RADIUS (L-F02 on a volume; `nxr::geometry::lattice_spectrum::readBank`, `bandGain`; the shape `log_gabor` of the shared gain library): a member is a real
  shape of one coordinate of `nxr/signal/shapes.h` with its parameters and a stated multiplier, read at the half spectrum's wavenumber |k| (a shape of a wavenumber or of any
  coordinate) or at the Laplacian's eigenvalue (2 pi |k|)^2 (a shape of lambda), never a filter of its own. `riesz_order` 0 reads the band, 1 the band and its three Riesz parts
  i k_a / |k| (the monogenic signal's even and odd parts), 2 the Riesz transform twice, -k_a k_b / |k|^2 (six components; the Hessian of a Gaussian when the band is lambda e^(-lambda s^2 / 2)).
  One inverse transform a member and component, read at the volume's points or, `read_shape`, at a finer lattice (the spectrum zero padded). `bandGain` is the factor white noise of
  unit variance is scaled by (the root mean square of the gain over the source lattice's frequencies). THE MAKE `lattice_bank` (made.band | even, odd_0..2 | h_00 ... h_12: fields of
  [voxels x levels]; made.levels and made.noise_gain). The new shape `log_gabor` (`logGabor`): exp(-ln^2(x / centre) / (2 ln^2 kappa)), unit peak at the centre.
- THE POINTWISE STEPS OF A BANK'S READS (`nxr::geometry::lattice_pointwise`): `symmetricEigen` (L-P12: the eigenvalues of a symmetric 3 x 3 field, descending, and the unit eigenvector of the
  largest, at every voxel and level), `argmaxLevels` (L-P13: the best level of a bank and a parabolic refinement between levels, on the logarithm of the values when asked) and `monogenic`
  (L-T02 on a lattice: amplitude, phase in [0, pi] with pi at the centre of a dark sheet, and the orientation, through riesz.h's `amplitude`, `phase` and `orientation`, the functions the cortex uses).
  THE MAKES `lattice_symmetric_eigen`, `lattice_argmax_levels` and `lattice_monogenic`. On every face (Python and web methods of the same names, the types). L-P12 and L-P13 are proposals for the library.
- THE SHEET DETECTOR: where thin dark sheets lie in a volume (a sulcus gap) and how wide they are. `clip`, `sheetPosition` (phase congruency of a bank's monogenic reads, a ridge across the sheet along the normal of the smoothed structure tensor) and `sheetWidth` (the mass of a blurred box at one fixed scale from the Hessian's largest eigenvalue) in `nxr/geometry/lattice_sheets.h`; THE MAKES `lattice_clip` (L-P02), `sheet_position` (L-S13) and `sheet_width` (L-ME20), on every face; THE DEFINITION `sheet_detection` (a pipeline of nodes the session runs, every value stated), tested on a stored synthetic volume against a numpy golden. A pipeline now keeps what its outputs were derived through, and a step is kept whole. L-S13 and L-ME20 are proposals for the library.

### Fixed
- THE DIRECT BIOT-SAVART SUM (#458): `volume_biot_savart` and the magnetic `volume_streamlines` with `field: direct` take each tetrahedron whose centroid is within
  `exact_within` (default 5) of its longest edges of the point in closed form (`tetrahedronInverseSquareIntegral`: the divergence theorem over its four faces, each
  `triangleInverseSquareIntegral`), the others as point elements. Inside a conducting sphere the field of a centred dipole's volume current is now within 0.3%
  (median) of Ampère's, against 28% with point elements only and 4.5% on the 3 mm grid. Test: `test_make_volume_lines`.
- PRECISION FOLLOWS THE INPUT in the C++ engine (#461): the description states each field's `data_type` (an input field's, its values' type; a made field's, the run's
  precision: float64 when any input field is float64, float32 when the input fields' real values are all float32), and the engine holds each made field in it; before,
  every held field was rounded to float32. `barrier_flow` raises its resolution to 32 float32 spacings only when its result is held in float32. Tests:
  `test_stored_function_operator`, `test_form_barrier_flow`.
- A made points manifold keeps `coordinate_system.axes` when given (three letters of R L A P S I) and fills them from the known axes of a known frame name (scs is ALS); `properties()` returns them in the C++ core, the Python
  face and the web face (#448). Charts: `axes.draw` of a field on a product of points and a line reads the product's layout, its first factor fastest (#449); axis labels are kept as given, and the colorbar takes its
  range from any layer coloured by the colormap, not only an Image (#450).
- A COMPONENT'S ARRAYS ARE ITS OWN: a hemisphere of a stored cortex (a manifold with `component_of`, `from_index` and its own `n_vertices`) read the whole cortex's arrays through
  `array("positions")` and `array("faces")` (the property said a hemisphere, the array the union: Python `m.array`, and every make that reads a surface's arrays). `positions` is now
  its rows `[from_index, from_index + n_vertices)` of the parent's and `faces` the faces wholly inside them, numbered from 0; a manifold made on a component reads the component's
  rows of `positions`. A region read of a component's rows is the parent's rows. The union reads back whole, and the stored layout is unchanged. Test: `test_component_arrays`.

### Changed
- NODES NEVER DECIDE WRITING: `operators.apply_kernel` gives its fused operator as a second output, `operator`, which every definition using it names
  (`fused_operator`) and the store option writes (the outputs' default: written, as before). `NodeSpec::stored_by_key` and `Bound::offer_operator` are
  removed; which steps are found by their key is the runner's rule from the steps' types and the names the definition gives their outputs. The source
  flow with `columns: sensor_coordinates` no longer writes its mode operator's parts by default (none is given back); `--store left_operator=subject`
  writes them.
- `repair_white_pial` (L-M29, `repairWhitePial`) REGROWS THE PIAL FROM THE WHITE under the non-crossing barrier: the white untangled (its smoothing fallback when averaging leaves
  crossings, and its creases folded past a half turn smoothed), the pial started just outside it (each vertex along a direction on the outer side of every face around it),
  and both flowed back toward the inputs, so no crossing appears and the white stays inside the pial. This fixes the white faces left
  crossing the pial on tight folds (#385). The passes and `max_passes` are gone; the options `share`, `least`, `step_share`, `tolerance` and `max_steps` are new; the record's `passes` is
  replaced by `untangle_rounds`, `fold_time`, `fold_vertices`, `offset`, `steps`, `held`, `reached`, `mean_moved` and `largest_moved`. The derivation is `repair_white_pial 2`: ids made before differ.
- A LABELLING IS AN INTEGER FIELD into its lookup table (`Field::labelling`, its parts `Field::parts`; Python `Field.labelling`, `.parts`; wasm
  `Field.labelling`, `.parts`), and the MEASUREMENTS of a selection's parts are FIELDS on those parts: `Subject::measurements` returns the field kept
  under the measurement's key (`measurement_key`); the session stores a field on a lookup table with `keep_object`. A lookup table's id is its
  content's. A made sparse operator keeps its layout, a made volume is of kind `volume`. Version 0.5.39.

### Removed
- `Measurements` (C++, Python, wasm) and `Selection::labelling` (Python `StoredSelection.labelling`, wasm `Selection.labelling`): a labelling is a
  field and a measurement is a field on its parts (above).
- `LinearOperator` and `Space` from the bindings (Python `nn.LinearOperator`, `Operator.linear()`; wasm `LinearOperator`, `Operator.linear()`): the
  C++ engine's linear forms stay internal behind the one Operator. `describe(LinearOperator)`, `describe(Json)`, `check_fits(Json)`,
  `check_fits(Field, Space)`, `$defs.linear_description`, `$defs.linear_space`, `$defs.linear_node` and `$defs.compute_graph` (version 0).

- A stored volume states its conventions (`coordinate_system.axes`, `nxr/io/coordinate_axes.h`): the directions of a head frame's axes (SCS ALS; the scanner,
  NCS, MNI, Talairach and FreeSurfer surface frames RAS), exposed with a manifold's coordinate system, an operator's ends (with the unit) and a space's
  systems; added in place to older databases, and answered by name for a read-only older package. Every transition's numbers are in its target system's
  unit over indices counted from 0: the Brainstorm T1 frames gain the voxel they missed (Brainstorm counts from 1) and `T1_scs` is in metres; the NIfTI
  transition into `scanner-ras` is in metres. `nxr-neuro migrate transitions` repairs a package written before. Version 0.5.33.
- Volumes and surface measures (`nxr/geometry/lattice.h`, `volume_registration.h`, `surface_measures.h`; Python `nn.compute.geometry`): a field on a
  lattice read at points or resampled onto another lattice through composed transitions (trilinear or nearest, border or fill outside); the head of a
  volume (what the dark voxels, below a share of its 99.9th percentile, connected to its border cannot reach); a volume registered affinely to a template (1 - NCC, Adam on the analytic
  gradient coarse to fine, a search of starting pitches and rises; refused when the template's brain falls outside the head); the closest point on a
  surface with its normal (angle-weighted at a vertex, so a point's side is exact on a closed surface), the cortex's thickness, the points outside a surface, self-intersecting faces and the distance between two surfaces; the
  head frame from landmarks (`scsFromLandmarks`). Version 0.5.31 (develop wheel; 0.5.30 averaged the faces' normals at a vertex alike, which can give the wrong side at a saddle; 0.5.29 took the head's level from the maximum, which one bright voxel set).
- Surface repair (`nxr/geometry/surface_repair.h`; Python `nn.compute.geometry.removeSelfIntersections`, `repairWhitePial`): a surface's
  self-intersections removed by local averaging (the crossing faces' vertices and their rings, each place reaching one more ring while it
  persists, at most 4; only faces touching a moved vertex tested again), and a white and pial pair put on the right sides of each other (each
  white vertex outside the pial moved along the pial's normal until it lies a gap inside, each pial vertex inside the white until it lies a gap
  outside, by the signed distance, so neighbours sharing a closest point are not collapsed onto it). Closest points and self-intersections run on
  the process's threads.
  `selfIntersections(positions, faces, active)` tests only the pairs with an active face. `outside()` documents that its side is exact only on
  a surface that does not cross itself. Version 0.5.32 (develop wheel).
- `add surface --sphere FILE.npy --atlas-codes FILE.npy --atlases JSON` (Python `sphere=`, `atlas_codes=`, `atlases=`): a reconstruction made elsewhere
  stores its registration sphere (the sibling `<name>_sphere`) and its parcellations (the set `<name>_atlases`) as a Brainstorm import stores them, so glue
  and eigensolve run on it. Version 0.5.28 (develop wheel).
- `nxr/spectral/shapes.h` (`nxr::spectral::shapes`): the gain library. Every shape a filter or bank member is made of is written once, by family:
  diffusion (`heat`, `resolvent`), propagators (`wave`, `waveVelocity`, `dampedWave`, `kleinGordon`, `schrodinger`), Green's functions (`green`, `screened`,
  `fractional`, `diracInverse`), derivatives (`derivative`, `integral`, `delay`, `quadrature`, `leakyIntegrator`, `dirac`), windows (`gaussian`, `box`,
  `meyerNu`, `meyerBand`, `morletBand`, `mexicanHat`, `mexicanHatReach`, `mexhatScale`, `gspScaling`, `itersine`, `morse`, `amor`, `bump`,
  `gaborUnitEnergy`, `raisedCosineBand`, `temporalBandpass`, `kindIndicator`) and joint shapes (`gaborPacket`, `travellingWave`, `resonator`, `matern`);
  by name: `gain`, `gainOf`, `gainShapes`, `shape`. Python: `compute.spectral.gain`, `gainShapes`.
- `graphfilterbank::shapeBank(shape, members)`: a graph bank of one shape at several parameter sets; one member is a filter. `Member` records its
  `shape` and `parameters`.
- `graphtransforms::impulses` (the analysis of impulses: an atom) and `graphtransforms::denseEigenTransform` (the one dense generalised eigensolve of a
  small operator, the `exact` transform's).
- `nxr::spectral::hodgePotentialGain`: the Hodge split as a gain (kind indicator times 1/mu) on the stored modes.
- `nxr::session::filterbank_analysis`, `filterbank_synthesis` (Python `Filterbank.analysis`, `.synthesis`; the web session's the same): a manifold's
  bank applied to spectral coefficients; the synthesis by the canonical duals.

### Removed or moved
- `timefilterbank::meyerBand`, `timefilterbank::morletBand` moved to `shapes::meyerBand`, `shapes::morletBand`.
- `graphfilterbank::meyerNu`, `mexicanHat`, `mexicanHatReach` moved to `shapes::`.
- `nxr/spectral/joint/kernels.h`: `enum class Variant` and the `Variant` overloads of `wave`, `dampedwave`, `kleingordon` (the Chebyshev-angle
  convention) are removed: one convention a name, the continuum `cos(t c sqrt(lambda))`.
- `hodgeAtoms` is the analysis of impulses times the kind indicator and the member's gains; its output is unchanged.
