#pragma once
// nxr::operators — THE OPERATIONS LIBRARY IN CODE: every operation of the library that this repository realises, DECLARED with the operator attributes, read
// only. An operation is an operator, linear or not: it maps a field on one manifold's cells to a field on another's (or on the same), and is declared by
//
//   id, name        the library's id (L-...) and its name
//   family          ONE, read from what it changes (differential, duality, representation, pointwise, endomorphism, basis, manifold-op, map, measure, select,
//                   draw, other)
//   layer, toolbox  its HOME toolbox and that toolbox's layer: 0 mathematics (linear algebra, signal processing, statistics, optimisation), 1 spaces (geometry,
//                   exterior calculus, spectral geometry, grids and selections), 2 domain compositions (anatomy, MEG and EEG), 3 analyses (flow, events,
//                   sleep, fibres, group, validations, analyses). A toolbox builds only on the layers below it.
//   tags            the toolboxes and uses that find it (several), from one controlled list
//   from, to        its two ends: the manifold's kind, the cells and the value type ("any" where it acts on any; to == from for an endomorphism)
//   linear          whether it is linear in its input
//   part_of         the operation it is a member of, when it is one shape or one use of a more general one (a heat filter is the filter of a one-member bank)
//   forms           its forms per BASIS: the cell form (on the manifold's cells: the differential forms, incidence, stars, sparse operators, solves) and the
//                   spectral form (gains on a basis: the stored modes, the frequency line), each with where it is exact and the functions that realise it.
//                   The cell form is never a duplicate of the spectral one: both are kept.
//   realisations    every implementation, per engine: here, C++ (the function and its file in this repository); other engines (PyTorch, TSL, WGSL, numpy,
//                   TypeScript) by name only.
//
// The library's table is WRITTEN from these declarations (libraryTable); a test keeps them complete and consistent (ids unique, families, toolboxes, layers
// and tags from the controlled lists, every named C++ function present in its file). PURE DATA: nothing here computes.
//
// AN IMPLEMENTATION'S CALLABLE: an entry may also carry what RUNS it, bound into the entry by the layer that knows the objects the operation takes (the
// session binds its C++ implementations at start-up, by library id, engine and function). This library knows only that a callable is there: its kind
// (what it takes and gives) is the binding layer's, derived from OperationCallable and checked by that layer when it calls. So the library stays the one
// place that says which function implements an operation, and compute depends on no layer above it.
#include <complex>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace nxr::operators {

/** one end of an operation: the manifold's kind (surface, line, points, graph, volume, product, any), its cells ("0", "1", "2", "0+1+2", ..., "any") and the
 *  value type (real, integer, complex, vector3, quaternion, hermitian3, monogenic, any; or, for an end that is an object rather than a field: manifold,
 *  operator, selection, measurements) */
struct OperationEnd {
  std::string manifold;
  std::string cells;
  std::string value;
};

/** a function of this repository that realises a form (its name as written in the file, a namespace or a binding's prefix included) */
struct OperationFunction {
  std::string function;
  std::string file;   // relative to the repository's root
};

/** an operation's form in one basis: "cells" (the manifold's cells) or "spectral" (gains on a basis), where it is exact, and what realises it here.
 *  `name`: the name an engine runs the form by from a description (a compute graph's node form: "convolution", "dense", "add"); empty for a form called
 *  only through its functions. A named form may have no function here: it is then realised by other engines only, under its name. */
struct OperationForm {
  std::string basis;
  std::string exact;
  std::vector<OperationFunction> functions;
  std::string name;
};

/** what runs an implementation: the base of the binding layer's callable kinds (nothing here calls it) */
struct OperationCallable {
  virtual ~OperationCallable() = default;
};

/** one implementation: the engine ("C++" here; "PyTorch", "TSL", "WGSL", "numpy", "TS CPU", "WebGPU"... elsewhere), the function, its file (C++ only), and
 *  the callable that runs it when a layer has bound one (bindOperationCallable; null otherwise) */
struct OperationRealisation {
  std::string engine;
  std::string function;
  std::string file;
  std::shared_ptr<const OperationCallable> callable;
};

/** A PARAMETER an implementation run as a step reads (the step's `params`): its name, its kind (number, whole, flag, text, texts, numbers, named: names to
 *  numbers; flags: a list of flags; formulas: texts, each a formula, stated in its canonical text; frame: a coordinate system, its name or {name, unit};
 *  label: a text that names what is made, never part of how it is made), its fallback as JSON text ("": none, the step states it; "null": not stated, the
 *  implementation's own rule, and a count of cells in it known only when the step runs), its meaning, and for a list the number of entries it holds (0: any).
 *  The session states every parameter in the description. */
struct OperationParameter {
  std::string name;
  std::string kind;
  std::string fallback;
  std::string meaning;
  int count = 0;
};

/** AN OBJECT an implementation run as a step reads or makes, by its role, with the attributes the session knows before anything runs.
 *    role, object     the role ("surface", "x", "eigenvectors") and the class: manifold, field or operator
 *    arrays           a read object: the arrays the implementation reads ("positions", "values"); a made object: the arrays the implementation gives it, or
 *                     "name=role/array" for an array it holds of a read object (the same array, no copy)
 *    on, cell         a read field or operator: the manifold it must lie on (or act from) and its cells, when constrained; a made field: its manifold and cells;
 *                     a made operator: its `from` manifold and cells (a made field's cell "=role": the cells the read field `role` lies on). A manifold is named by a role, or "role.from", "role.to" (an operator's ends) or
 *                     "role.on" (a field's manifold); a cell key may hold "{parameter}" (a whole parameter's value: "{rank}")
 *    to, to_cell      an operator's `to` manifold and cells
 *    value            a made field's or operator's value type (scalar, complex; labelling: integer codes named by `labels`, or by the texts of a parameter: "@name")
 *    layout           a made operator's: dense (`values` [rows x columns]) or csr (`data`, `indices`, `indptr`)
 *    kind, cells      a made manifold's kind (surface, points) and its counts of cells of rank 0, 1, 2, ...: formulas in the step's number parameters and its
 *                     inputs' counts ("10 * 4 ^ subdivisions + 2", "surface_cells1"; a read object R offers R_cells0.., R_shape0.., R_channels, R_rows,
 *                     R_columns)
 *    frame            a made manifold's coordinate system: a read role's ("surface"), a name ("=eigenvalue": the name and the made id; "=eigenvalue:{surface}": the
 *                     name as written, with the substitutions of `name`) or a frame parameter's ("@coordinate_system")
 *    intrinsic        a made surface: "parameter=value" when it is an intrinsic triangulation for that value
 *    optional         a read object: it may be left out; a made object: made when the step names its id, or, when a read object has the same role, when that
 *                     read object is left out (the implementation then makes it, and every object that names the role names the made one)
 *    name             a made object's name ("": the step's name, or the function, then the role): "{role}" is the name of the object of that role, "{role.unit}"
 *                     its unit (a field's; a manifold's coordinate system's), "{parameter}" a text parameter's value
 *    unit             a made field's unit, with the substitutions of `name`; empty when a substitution in it is empty (no unit stated, none made up);
 *                     "{role.root_unit}": the unit whose square the role's is (lane loop-wiring: "V^2" gives "V")
 *    dtype            a made field's or operator's number type: "@parameter" (a text parameter's value); empty: float64 (int32 for a labelling)
 *    record           a made object's record of how it was made, from arrays the implementation gives: "key=array" (the array's values, one number or a list)
 *                     (lane route-inputs) or from the stated parameters: "key=@parameter", "key{a,b|text}=@" (an object of them, `text` for one unstated),
 *                     "key='text'" (a text)
 *                     or "key{a,b,c[3]}=array" (an object of the named entries in order, c three numbers); a made surface's "sphere" is its round sphere.
 *                     An array not given leaves its key out.
 *    homology         a made manifold: the array the implementation gives with its Betti numbers, kept as its homology
 *    count            A LIST ROLE: the role holds several objects of its class, named role_0, role_1, ... (the step's inputs or outputs by those roles; a face
 *                     passes a list of ids under the role). A read: "*" any number of at least one, or a formula; every read list states `<role>_count`, its
 *                     length, and its objects' attributes under their own roles (inside_0_cells, ...). A made list: a formula of the whole parameters and
 *                     the read lists' lengths ("surfaces_count"), so its roles, and their ids, are known from the step's arguments alone. Empty: one object.
 *    channels         a made field's channels: a formula of the parameters and the reads' attributes ("3", "count"); empty: 3 for a vector3, else 1
 *    form             a made operator of layout "function": the declared form it applies (no array; the entries of its `record` are its parameters)
 *    pieces           A STEP RUN OVER THE PIECES OF A PARTITION (OperationSignature::pieces): a made object's "cells" (each piece's own cells: the implementation
 *                     gives [pieces of the batch x m x ...], m rows of the made field's first axis a piece (its cells at the output's spacing x the values a
 *                     cell), the session keeps ceil(own m / width) rows of each, concatenated; it lies on a line or a product whose
 *                     last factor is a line), "each" (one entry a piece, stacked on axis 0; kept as its parts, whose first axis is the piece axis) or "sum" (the
 *                     reduction over the partition's parts: the implementation gives its batch's sum, the session adds the batches; on no manifold that has the
 *                     partition's line as a factor); a read's "each": a per-piece array an earlier step made over the same partition, handed its batch's rows
 *    when             a made object that exists only for some parameters: "parameter" (the step states it), "parameter=value" (its stated value, a whole
 *                     number or a text, is that value) or "+role" (the step reads the object `role`; a list: its first entry). Two made objects of one role may differ by `when` (one exists at a time)
 *                     list's entry of the same index with "[]" in a name, a cell formula or an array's source ("{surfaces[]} carried", "surfaces[]_cells0",
 *                     "faces=surfaces[]/faces"). A read object also states its coordinate system's name as `<role>_frame` when it has one.
 *
 *  A MADE MANIFOLD'S KIND: surface (positions, faces; edges when named), points (positions [n] or [n x 3]: a line of coordinates is points of one coordinate),
 *  volume (a tetrahedral mesh: positions, volumes [m x 4]), lattice (`cells` the lattice's shape along its three axes, formulas; arrays: voxel_to_mm, the
 *  sixteen numbers row-major, given or "voxel_to_mm=role/voxel_to_mm" a read lattice's); and two kinds IO DERIVES from the attributes of what the step reads,
 *  no array given, their ids io's (the same object wherever it is made; a step naming another id for one is refused): slice (io's Manifold::slice of the read
 *  lattice `on` at the stated text parameter `axis` and whole parameter `index`) and factor (`on` "role.N": the factor N of a product read or made before it).
 *  A made object's `record` entry "key=@role.attribute.key": an attribute of an object of the step known when planned (read, or a manifold io derives). A READ LATTICE states `<role>_shape`, `<role>_spacing` and
 *  `<role>_voxel_to_mm` (its transform, sixteen numbers) as parameters; a read field on one states them under its own role.
 *  lane route-products-2: A LINE'S COORDINATES AS AN ARRAY: a manifold read (given, made before the step, or derived: `on` "role.on.N", the factor N of the
 *  product a read field lies on, e.g. a cross-spectrum's frequency line) may read the array "coordinates", float64 [n]: a closed-form line's origin + k spacing,
 *  or the positions of points of one coordinate. Refused when planned for any other manifold.
 *  lane route-products-2: AN ENTRY WITH SEVERAL SIGNATURES, a step naming none: a signature run over pieces (`pieces`) fits only a step that names a partition
 *  (`over`), any other only a step that names none. */
struct OperationObject {
  std::string role;
  std::string object;
  std::vector<std::string> arrays;
  std::string on;
  std::string cell;
  std::string to;
  std::string to_cell;
  std::string value = "scalar";
  std::string layout;
  std::string kind;
  std::vector<std::string> cells;
  std::string frame;
  std::string intrinsic;
  std::vector<std::string> labels;
  bool optional = false;
  std::string name;
  std::string unit;
  std::string dtype;
  std::vector<std::string> record;
  std::string homology;
  std::string count;
  std::string channels;
  std::string form;
  std::string when;
  std::string pieces;
  // lane loop-wiring: A MADE LINE (kind "line", a closed form: count, spacing, origin, unit, dimension). Its count is `cells[0]`; `spacing` and `origin` are
  // formulas of the stated numbers and the reads' attributes (a read field's factors' `<role>_factor_spacing<N>`, a partition's `pieces_spacing`), or "=array":
  // the one number the implementation gives as `role/array` when the step runs (a count "=array" likewise: the line's count left to the run, as a decimation
  // the implementation chooses). `dimension` names what it measures (time, frequency); its unit is `unit`.
  std::string spacing;
  std::string origin;
  std::string dimension;
  // lane route-inputs: WHAT A STEP READS ABOUT A READ OBJECT AND HOW IT IS TOLD
  //   names      a read object: its NAMES stated to the implementation as the text parameter `<role>_names` (a list role's entries under their own roles):
  //              a labelling's names of its codes, a selection's names of its codes, a manifold's names of its cells (a channels manifold's channels);
  //              refused when the object states none. A made labelling or selection whose names its implementation gives: `labels` {"&array"} (the given
  //              array `<role>/<array>` of dtype "text"); its names are then known when the step runs, and a later read of them is stated then.
  //   frame unit a read manifold (or a read field's manifold) whose coordinate system states its unit states it as the text `<role>_frame_unit` beside
  //              `<role>_frame` (the unit its positions are in: an implementation that works in another unit converts and gives back in this one); a made
  //              list's entry takes its `frame` per entry ("whites[]": the frame of the read list's entry of the same index).
  //   kind       a READ manifold's kind, when stated: a manifold of another kind is refused before anything runs
  //   attributes a read object's attributes stated to the implementation on request (each only when the object states it):
  //              "name" `<role>_name` (its name, a text); "unit" `<role>_unit` (a field's unit, a text); "vertex_blocks" `<role>_vertex_blocks` (the blocks of
  //              rows its package states for the manifold, a read field's manifold: records {mesh, first, count}, a mesh named by a surface's name);
  //              (lane route-inputs-2) "intrinsic" `<role>_intrinsic` (a surface's flag: an intrinsic triangulation, its edges named); "manifold" (a field's
  //              manifold: `<role>_manifold` its id, `<role>_manifold_name`); "transition" (an operator from one coordinate system to another, a given one:
  //              `<role>_kind`, `<role>_from_manifold` (an id), `<role>_from_frame`, `<role>_to_frame`, `<role>_to_frame_unit`, each when it states it).
  //              An attribute of several entries states each as `<role>_<entry>`.
  //              A made manifold's `frame` "<manifold>;unit=@<parameter>" is the frame of the manifold named ("role", "role.on") with its unit the stated
  //              parameter's text (e.g. "positions.on;unit=@positions_unit").
  bool names = false;
  std::vector<std::string> attributes;
  // lane route-inputs-2: A MADE TRANSITION (layout "transition"): an operator mapping points of its `from` manifold (`on`) to points of its `to` manifold by
  // one affine [3 x 4] the implementation gives as `values` (io's Operator::transition); its `record` is its parameters, `producer` (the record's syntax) what
  // its numbers mean (convention, units, method).
  std::vector<std::string> producer;
  // lane loop-wiring-2: A READ BY REGION: the arrays of a read named here (as in `arrays`, without "?") are handed with their dtype and shape but no values
  // (OperationArray::region): the implementation reads the regions its parameters choose (readRegion: a band's bins, a member's column), each value of a
  // region read once; nothing else of the array is read. The bytes read are counted by the session (the step's record, dispatch::bytes_read).
  std::vector<std::string> regions;
};

/** A FACE'S NAME of an implementation run as a step: the name the faces (command line, Python, WebAssembly, a pipeline) apply it by, declared in the library row
 *  itself (no table elsewhere).
 *    name       the face's name ("eigensolve", "flow_split")
 *    selector   "argument=key": the face's name runs this implementation when the argument `argument` is an object of the one key `key`, whose entries are
 *               then the step's parameters (a parametric surface's {"domain": {"lattice": {...}}}), or when the argument is the text `key` (direction:
 *               "forward"; the argument then names only the implementation); empty: the name runs it alone.
 *               lane route-inputs-2: "+argument": the face's name runs this implementation when the arguments name `argument` (an object it reads),
 *               the first such row in the library's order; a row of the same name with no selector runs when none of them is named
 *    renames    an argument's name and the role it names ("intrinsic" -> "triangulation"), for a face whose older argument names differ from the roles
 *    lifts      "parameter.key" and a read list's role ("factors.gain" -> "gains"): in each record of the records parameter, the object id the entry `key` holds is
 *               lifted into the list (gains_0, gains_1, ...) and the entry becomes its index, for a face whose older argument names an object inside a record */
struct OperationFace {
  std::string name;
  std::string selector;
  std::vector<std::pair<std::string, std::string>> renames;
  std::vector<std::pair<std::string, std::string>> lifts;
  // lane loop-wiring: A FACE THAT MAKES THE PARTITION its step runs over (OperationSignature::pieces), from its older arguments, when they name none (`over`):
  // the line ("role.on.N": factor N of the manifold the read `role` lies on; "role.on"; "role"), and the pieces' width and overlap in the line's cells, formulas
  // of the step's whole parameters ("samples_a_chunk"). The partition (io classes::Selection::pieces) has the id derived from the line, the width and the
  // overlap (the same arguments, the same partition in every copy) and is made with the step's objects. Empty: the face makes none.
  std::string pieces_line;
  std::string pieces_width;
  std::string pieces_overlap;
};

/** AN IMPLEMENTATION RUN AS A STEP of a composition: the function (one of the entry's C++ implementations, whose callable is an ArrayCallable), the objects it
 *  reads and makes, its parameters. The session checks a step on these alone (check_fits) and hands the implementation its arrays (session/src/dispatch.cpp).
 *    answer   AN ANSWER that is no object (a fitted sphere's radius and centre, a count): entries as a made object's `record` ("key=array",
 *             "key{a,b,c[3]}=array"), read from the arrays the implementation gives under the role "answer" ("answer/radius"); the session returns it and
 *             records it in the run's record, and stores nothing. An entry "key:=text" is a text of the step instead, with a made object's name substitutions
 *             ("cost:={cost}", "unit:={points.unit}"), left out when a substitution is empty
 *    faces    the faces' names that run it (OperationFace)
 *    pieces   RUN OVER THE PIECES OF A PARTITION SELECTION of a line (the step names it: Step::over; io classes::Selection::pieces): the role of the ONE read
 *             field the partition cuts (it lies on the partition's line or on a product whose last factor is that line). The implementation is written for
 *             ONE BATCH of pieces: that field's values [b x (overlap + width + overlap) x values a cell of the line] (zeros outside the line) and the arrays
 *             "pieces/index", "pieces/left", "pieces/own", "pieces/right" (int64 [b]: each piece's number and the cells present before, owned and after);
 *             the parameters pieces_width, pieces_overlap, pieces_count (the partition's pieces) and pieces_cells (the line's). The session loops over the
 *             batches (the only serialisation) and gathers or sums what it gives by each made object's `pieces`. Empty: not run over pieces.
 *    piece_bytes  with `pieces`: the device bytes ONE piece needs, a formula of the stated parameters and the reads' attributes (the memory plan:
 *             batch = bytes available / piece_bytes, checked before anything runs)
 *
 *  lane loop-wiring, the run over pieces continued (#491):
 *    - `pieces` may name a read whose own `pieces` is "each" (a field an earlier step made one draw a piece, kept as its parts): the step then cuts no
 *      line; it runs over the partition that field was made over (the step's `over`, or, from a face, the partition the field keeps: io partition_of) and
 *      hands it its batch's rows. check_fits refuses a field made over another partition. The partition's `pieces_spacing` and `pieces_origin` (its line's)
 *      are stated with the other pieces_ numbers.
 *    - A made field of `pieces` "each" keeps the partition it was made over (io factored_source), so a later composition runs over the same pieces.
 *    - A made field of `pieces` "cells" on a product (the line its slowest factor): the implementation gives [b x m x (the other factors' cells) x values]
 *      and the session keeps ceil(own m / width) cells of each piece, laid out as the product's cells (the line slowest).
 *    - KEPT BETWEEN BATCHES: arrays an implementation gives under the role "kept" ("kept/bins") are no object: the session hands them back to every later
 *      batch of the same step as reads of the same name (what is designed once, a bank's bins and gains, is not designed again a batch).
 *  Read attributes stated to the implementation: a read field's `<role>_factor_cells`, `<role>_factor_spacing`, `<role>_factor_origin` (numbers, one a factor
 *  of its manifold, null where a factor states none: a line's count, spacing and origin) and `<role>_factor_unit` (texts).
 *  Parameter kinds (OperationParameter): "intervals" (a list of [lo, hi] pairs, handed to the implementation as the numbers lo0, hi0, lo1, ...; its
 *  `<name>_count` the pairs), "whole_or_text" (a whole number or a word, the implementation reads which). A made object's `when` "!parameter": the step
 *  leaves the parameter unstated.
 *
 *  lane loop-wiring-2:
 *    - A read field made one draw a piece over a partition (io partition_of; or a field this composition makes so) states its partition's numbers:
 *      `<role>_partition_width`, `_overlap`, `_count`, `_cells` (in the line's cells), `_spacing`, `_origin` (the line's): piece k owns the line's cells
 *      [k width, min((k + 1) width, cells)), at origin + cell x spacing. Not stated for a field made over no partition.
 *    - A made object's `on` that is a product may name an OPTIONAL FACTOR "role?" ("spectrum.on.0*spectrum.on.0*members?"): left out when the step neither
 *      reads nor makes `role` (one cross-spectrum a member when the members are made, one alone otherwise).
 *    - A made field kept as its parts may give `members` (int64 [draws], the member of each draw, "members?"): one cross-spectrum a member (io factored_source).
 *    - A read's `regions` (OperationObject::regions): arrays read by region, never whole. */
struct OperationSignature {
  std::string function;
  std::vector<OperationParameter> parameters;
  std::vector<OperationObject> reads;
  std::vector<OperationObject> gives;
  std::vector<std::string> answer;
  std::vector<OperationFace> faces;
  std::string pieces;
  std::string piece_bytes;
  // lane route-inputs-2: WHAT A STEP KEEPS ON THE OBJECTS IT READS, AND ANSWERS FROM THEM WITHOUT RUNNING
  //   answered_by  answer entries "key=@role.attribute": when every one is stated by the read object `role` (io's attribute, from its rows: a product's from
  //                its factors' rows, as io states it), the step answers from them and nothing runs (no array is read)
  //   by_factors   a read role: when that read is a product whose `answered_by` attributes are not stated, the step runs on each factor first (each
  //                keeping what it keeps), then answers from the product's attributes (its factors', as io states them); never run on the product itself
  //   keeps        "role.attribute=key": after the step runs, the answer's entry `key` is kept as the read object `role`'s attribute `attribute`, on its
  //                rows (a stored object's in its package, by the copy that orders the operations; a made object's in place). io says which attributes
  //                it keeps ("homology": a manifold's Betti numbers by rank); another is refused.
  //   An answer entry "key[]=array" is always a list (one value too); an answer's integer array gives whole numbers.
  std::vector<std::string> answered_by;
  std::string by_factors;
  std::vector<std::string> keeps;
  // lane loop-wiring-2: A FINISH (an accumulating operation over pieces): the C++ function of the same row (a realisation, no signature of its own) run ONCE
  // after the last batch. Each batch gives sums under the role "sum" ("sum/power", "sum/count": no object; the session adds the batches' arrays, as for a
  // made object's "sum"); the finish is handed the step's whole reads (the cut field left out), what was kept between batches ("kept/..."), the summed
  // "sum/..." arrays and the parameters, and gives the arrays of the made objects whose `pieces` is "finish" (a mean is a summed count beside a summed
  // value, then the divide here; a refusal of an empty partition is the finish's). Empty: no finish.
  std::string finish;
};

struct OperationDeclaration {
  std::string id;
  std::string name;
  std::string family;
  int layer = 0;
  std::string toolbox;
  std::vector<std::string> tags;
  OperationEnd from;
  OperationEnd to;
  bool linear = false;
  std::string part_of;
  std::vector<OperationForm> forms;
  std::vector<OperationRealisation> realisations;
  std::vector<OperationSignature> signatures;   // the implementations run as steps (OperationSignature), by function
};

/** AN ARRAY an implementation reads or gives: its dtype (float64, float32, int32, int64, complex128), its shape and its values in C order, read in place
 *  (`owner` keeps `data` alive: no copy in or out). Texts an implementation gives (the names of a made labelling's codes: `labels` {"&array"}) are an array
 *  of dtype "text", its values std::string (lane route-inputs). */
struct OperationArray {
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::shared_ptr<const void> owner;
  const void* data = nullptr;
  /** lane loop-wiring-2: an array read by region (OperationObject::regions): no `data`; this reads the region [start, stop) of every axis, in C order */
  std::function<OperationArray(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop)> region;
  std::int64_t size() const;
  /** an array owning `values` (moved in): double, float, std::int32_t, std::int64_t, std::complex<double> or std::complex<float> */
  template <class T>
  static OperationArray of(std::vector<T> values, std::vector<std::int64_t> shape);
};
using OperationArrays = std::map<std::string, OperationArray>;   // by "role/array"
/** one entry of a record: a number, a flag, a text, numbers, or numbers by name */
using OperationEntry = std::variant<double, bool, std::string, std::vector<double>, std::map<std::string, double>>;
/** a parameter of kind "records": a list of records, each its entries by name (a bank's members, each {shape, parameters, multiplier}) */
using OperationRecords = std::vector<std::map<std::string, OperationEntry>>;
/** a parameter's value: a number (number, whole), a flag, a text, texts, numbers, numbers by name, or records */
using OperationValue = std::variant<double, bool, std::string, std::vector<double>, std::vector<std::string>, std::map<std::string, double>, OperationRecords>;
using OperationParameters = std::map<std::string, OperationValue>;

/** THE CALLABLE OF AN IMPLEMENTATION RUN AS A STEP: arrays in ("role/array"), parameters (stated, with the read objects' attributes the signature needs), arrays
 *  out ("role/array", one each the signature's `gives` names). std::invalid_argument with the reason for arrays or parameters that do not fit. Bound into the
 *  library by the toolbox that holds the maths (each toolbox's bindOperationImplementations). */
struct ArrayCallable final : OperationCallable {
  std::function<OperationArrays(const OperationArrays& reads, const OperationParameters& parameters)> call;
};
/** the signature of the implementation `function` of the operation `id` run as a step, or null */
const OperationSignature* findSignature(std::string_view id, std::string_view function);
/** the values of an array as doubles (a real dtype; std::invalid_argument naming `what` otherwise), and as std::int64_t (an integer dtype) */
std::vector<double> realsOf(const OperationArray& array, const std::string& what);
std::vector<std::int64_t> integersOf(const OperationArray& array, const std::string& what);
/** the texts of an array of dtype "text" (std::invalid_argument naming `what` otherwise) */
std::vector<std::string> textsOfArray(const OperationArray& array, const std::string& what);
/** lane loop-wiring-2: THE REGION [start, stop) of every axis of an array, in C order: copied from its values when it holds them, else read by its `region` */
OperationArray readRegion(const OperationArray& array, const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop);
/** a parameter's value of one kind; std::invalid_argument naming it when it is absent or of another kind */
double numberOf(const OperationParameters& parameters, const std::string& name);
const std::string& textOf(const OperationParameters& parameters, const std::string& name);
const std::vector<double>& numbersOf(const OperationParameters& parameters, const std::string& name);
const std::vector<std::string>& textsOf(const OperationParameters& parameters, const std::string& name);
const std::map<std::string, double>& namedOf(const OperationParameters& parameters, const std::string& name);
const OperationRecords& recordsOf(const OperationParameters& parameters, const std::string& name);
bool flagOf(const OperationParameters& parameters, const std::string& name);
/** whether the step states the parameter (a parameter whose fallback is "null" and that the step leaves out is not handed to the implementation) */
bool hasParameter(const OperationParameters& parameters, const std::string& name);

/** every declared operation, in the library's order */
const std::vector<OperationDeclaration>& operationLibrary();
/** the operation with this id, or null */
const OperationDeclaration* findOperation(std::string_view id);
/** BIND THE CALLABLE of the implementation `function` on `engine` declared by the operation `id`, into that entry. std::invalid_argument when the library
 *  declares no such implementation, when the entry has another callable already, or when another operation's entry of the same engine and function has one
 *  (a function name runs one operation). Binding the same callable again does nothing. Safe to call from several threads. */
void bindOperationCallable(std::string_view id, std::string_view engine, std::string_view function, std::shared_ptr<const OperationCallable> callable);
/** the operation with a form of this name (OperationForm::name), or null */
const OperationDeclaration* findOperationOfForm(std::string_view form);
/** the operations of a family, a home toolbox, or carrying a tag (the home toolbox counts as a tag) */
std::vector<const OperationDeclaration*> operationsOfFamily(std::string_view family);
std::vector<const OperationDeclaration*> operationsOfToolbox(std::string_view toolbox);
std::vector<const OperationDeclaration*> operationsTagged(std::string_view tag);

/** THE CONTROLLED LISTS: families; toolboxes with their layers (in layer order); tags; manifold kinds; value types */
const std::vector<std::string>& operationFamilies();
struct Toolbox {
  std::string name;
  int layer;
};
const std::vector<Toolbox>& operationToolboxes();
const std::vector<std::string>& operationTags();
const std::vector<std::string>& operationManifoldKinds();
const std::vector<std::string>& operationValueTypes();

/** A SEARCH OF THE LIBRARY: every filter given must hold (an empty or unset one matches any).
 *  `words`: each word matches a whole word or the start of one, in any case, in the id, name, family, toolbox, tags, a form's name or a realising
 *  function's name (split at `_`, `.`, `::` and camelCase); words found in the name or id rank first. `from`, `to`: an end's manifold kind, cells and
 *  value type, each empty for any (a declaration whose end is "any" matches every value asked). `linear`: -1 any, 0 not linear, 1 linear.
 *  `engine` / `lacks_engine`: has, or has no, realisation on that engine ("C++", "torch", "numpy", "TS CPU", "WebGPU", "TSL"). `layer` -1 for any. */
struct OperationQuery {
  std::vector<std::string> words;
  OperationEnd from;
  OperationEnd to;
  int linear = -1;
  std::string engine;
  std::string lacks_engine;
  int layer = -1;
  std::string toolbox;
};
/** the operations a query finds, best first (then in the library's order) */
std::vector<const OperationDeclaration*> searchOperations(const OperationQuery& query);

/** WHICH ENGINE REALISES WHAT: one row an operation: its id, name, home toolbox, whether a form has a NAME an engine runs from a description, and the
 *  engines with a realisation (every engine named anywhere in the declarations, in `operationEngines()` order) */
struct OperationCoverage {
  std::string id;
  std::string name;
  std::string toolbox;
  bool named_form = false;
  std::vector<std::string> engines;
};
std::vector<OperationCoverage> operationCoverage();
/** every engine named in the declarations' realisations, "C++" first, then by first appearance */
std::vector<std::string> operationEngines();

/** the library's table written from the declarations: CSV, one row an operation, columns op_id, name, family, layer, home_toolbox, tags, from, to, linear,
 *  part_of, canonical_cell, cell_form_exact, canonical_spectral, spectral_form_exact, realisations (an end as kind:cells:value; lists joined by "; ",
 *  engines by " || ") */
std::string libraryTable();

}  // namespace nxr::operators
