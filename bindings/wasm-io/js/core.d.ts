// The core's objects and session (core.mjs): the same classes, operations and names as the Python face. The session's JSON (state, operations, display layers,
// grid mode) is typed by session_types.d.ts, GENERATED from the type schema (tools/session_types.mjs).
import type { Description, DisplayLayer, GridMode, ReplicaMessage as ReplicaMessageType, SessionOperation, SessionState } from './session_types';

export type { DisplayLayer, GridMode, SessionOperation, SessionState };

export type Dtype = 'float32' | 'float64' | 'int8' | 'int16' | 'int32' | 'int64' | 'uint8' | 'uint16' | 'uint32' | 'uint64' | 'bool' | 'complex64' | 'complex128';
type Typed = Float32Array | Float64Array | Int8Array | Int16Array | Int32Array | BigInt64Array | Uint8Array | Uint16Array | Uint32Array | BigUint64Array;
/** an array handed back: a made object's a view of its memory in the module's heap (copied false), a stored one's read (copied true); complex as interleaved parts */
export type NxrArray<T extends Typed = Typed> = T & { readonly shape: number[]; readonly dtype: Dtype; readonly copied?: boolean };
/** memory of the module's heap (nxr.alloc): held by the object it is given to, without a copy */
export type HeapArray<T extends Typed = Typed> = NxrArray<T> & { readonly heap: unknown; view(): HeapArray<T> };
/** bytes elsewhere (a GPU buffer), read by region: C order, little-endian */
/** THE GPU SOURCE: values in an executor's buffer on a device, read to RAM by region only when asked (an asynchronous readback prepared first) */
export interface DeviceArray {
  dtype: Dtype; shape: number[]; device: string; layout: 'C' | 'F'; executor: string; owner: unknown;
  read(start: number[], stop: number[]): Uint8Array;
  /** read a region back to RAM (no arguments: the whole array), so that `read` (synchronous) finds it */
  prepare(start?: number[], stop?: number[]): Promise<Uint8Array>;
  release(): void;
  /** the engine's free step, run once when the session releases the object holding it (null: none) */
  free: (() => void) | null;
}
/** what an array argument may be */
export type ArrayIn = Typed | { data: Typed; shape?: number[]; dtype?: Dtype } | HeapArray | DeviceArray;

export declare class Instance {
  readonly id: string;
  readonly name: string;
  readonly class_name: string;
  /** stored in its subject (false for one made and not stored yet) */
  readonly stored: boolean;
  readonly row: Record<string, unknown>;
  properties(): Record<string, unknown>;
  relations(): Record<string, unknown>;
  /** the browser module: `relations()` of an object of a granted folder (a Promise) */
  relations_io?(): Promise<Record<string, unknown>>;
  /** the generated properties and relations (the schema's columns and foreign keys) */
  readonly [property: string]: unknown;
}
export declare class Node extends Instance {
  array_names(): string[];
  array(name: string, start?: number | number[], stop?: number | number[]): NxrArray;
  array_source(name: string): { shape: number[]; dtype: Dtype; in_memory: boolean };
  /** the browser module: `array` of a granted folder's object */
  array_io?(name: string, start?: number | number[], stop?: number | number[]): Promise<NxrArray>;
}
export declare class Dataset extends Instance {
  readonly folder: string;
  subjects(): Subject[];
  subject(name_or_id: string): Subject;
  /** the browser module: `subject` of a dataset in a granted folder */
  subject_io?(name_or_id: string): Promise<Subject>;
  subjects_io?(): Promise<Subject[]>;
}
export declare class Subject extends Instance {
  manifold(name_or_id: string): Manifold;
  field(name_or_id: string): Field;
  selection(name_or_id: string): Selection;
  operator(name_or_id: string): Operator;
  manifolds(): Manifold[];
  fields(): Field[];
  selections(): Selection[];
  operators(): Operator[];
  measurements(selection: Selection, measure: string, field?: Field | null): Field;
  // the browser module, a granted folder: the same reads, each a Promise
  manifold_io?(name_or_id: string): Promise<Manifold>;
  field_io?(name_or_id: string): Promise<Field>;
  selection_io?(name_or_id: string): Promise<Selection>;
  operator_io?(name_or_id: string): Promise<Operator>;
  measurements_io?(selection: Selection, measure: string): Promise<Field>;
  manifolds_io?(): Promise<Manifold[]>;
  fields_io?(): Promise<Field[]>;
  selections_io?(): Promise<Selection[]>;
  operators_io?(): Promise<Operator[]>;
}
export interface MadeBy<T> { operation: string; of: T[]; levels?: (number | null)[] }
export declare class Manifold extends Node {
  static line(count: number, spacing: number, unit?: string, origin?: number, name?: string, dimension?: string): Manifold;
  /** `tree`: its grid tree made elsewhere (`grid().tree()`, e.g. in a worker by the same module), so its grid is read from it, not made here */
  static surface(positions: ArrayIn, faces: ArrayIn, name?: string, tree?: GridTree | null, coordinate_system?: { name: string; unit?: string } | Manifold | null): Manifold;
  static points(positions: ArrayIn, name?: string, coordinate_system?: { name: string; unit?: string } | Manifold | null): Manifold;
  /** a MADE VOLUME: a lattice of voxels [i, j, k] with its voxel-to-mm transform (16 numbers, row major) and axes' names */
  static volume(shape: [number, number, number], options?: { voxel_to_mm?: ArrayLike<number> | null; axes?: [string, string, string]; name?: string; coordinate_system?: { name: string; unit?: string } | Manifold | null }): Manifold;
  readonly made_by: MadeBy<Manifold> | null;
  cells(rank: number): number | null;
  /** a VOLUME's factors: the three lines whose product is its lattice (its axes in order), made from its attributes alone; the line along an axis has the id `<volume id>#<axis>` */
  factor_manifolds(): Manifold[];
  eigenmodes(): Eigenmodes;
  grid(through?: [Manifold, ArrayLike<number>] | null): FactorGrid | ProductGrid;
  grid_structure(mode?: Partial<GridMode> | null): Record<string, unknown>;
  filterbank(mode?: Partial<GridMode> | null, half_width?: number | null): Filterbank;
}
export declare class Field extends Node {
  static made(manifold: Manifold, values: ArrayIn, name?: string, value_type?: string, unit?: string, rank?: number, bidegree?: number[]): Field;
  static labelling(manifold: Manifold, codes: ArrayIn, names?: string[], rank?: number, name?: string, bidegree?: number[]): Field;
  readonly parts: Manifold;
  readonly values: NxrArray;
  time_line(): Manifold | null;
  channels(): Manifold | null;
}
export declare class Selection extends Node {
  static cells(manifold: Manifold, cells: ArrayIn, rank?: number, name?: string, bidegree?: number[]): Selection;
  static spans(line: Manifold, spans: ArrayIn, names?: string[], name?: string): Selection;
  readonly made_by: MadeBy<Selection> | null;
  measurements(measure: string, field?: Field | null): Field;
  union(other: Selection, name?: string): Selection;
  intersection(other: Selection, name?: string): Selection;
  difference(other: Selection, name?: string): Selection;
  toggle(other: Selection, name?: string): Selection;
}
export declare class Operator extends Node {
  static made(source: Manifold, target: Manifold, matrix: ArrayIn, name?: string, to_value_type?: string): Operator;
  static csr(source: Manifold, target: Manifold, data: ArrayIn, indices: ArrayIn, indptr: ArrayIn, name?: string, to_value_type?: string): Operator;
  apply(field: Field, name?: string): Field;
  /** an operator of a declared form, its numbers and its arrays by role; its library id and linearity are its declaration's */
  static function(form: string, source: Manifold, target: Manifold, params?: Record<string, unknown>, arrays?: Record<string, ArrayIn>, name?: string): Operator;
}
/** a composition of Operators applied to Fields by id (nxr/session/describe.h) */
export type Composition = { fields?: Field[]; steps: { operator: Operator; inputs?: Record<string, string>; output?: string; name?: string }[]; held?: string[] };
export declare class Eigenmodes {
  readonly stem: string;
  readonly of: Manifold;
  readonly eigenvectors: Operator;
  readonly line: Manifold;
  readonly triangulation: Manifold;
  readonly surface: Manifold;
  readonly eigenvalues: Field;
  readonly kinds: Selection;
  readonly largest_eigenvalue: number;
  properties(): Record<string, unknown>;
  synthesis(kinds?: string, normalisation?: string): Operator;
  analysis(kinds?: string, normalisation?: string): Operator;
}

/** a surface's grid tree: each vertex's finest code (h 2^depth + t) and the record of the method that made it */
export interface GridTree { codes: Int32Array; record: { method: string; version: number; depth: number; slots: number } }
export interface JointCell { space_level: number; space_cell: number; time_level: number; time_cell: number }
type Mode = Partial<GridMode> | null;
export declare class FactorGrid {
  readonly kind: 'time' | 'space' | 'point';
  readonly name: string;
  readonly elements: number;
  readonly levels: number[];
  readonly order: { count: number; identity: boolean; order: Int32Array; rank: Int32Array };
  levels_in(mode?: Mode): number[];
  has(k: number, mode?: Mode): boolean;
  cells(k: number): number;
  cell_of(k: number): Int32Array;
  cell_of(k: number, element: number): number;
  range(k: number, cell: number): [number, number];
  parent(k: number, cell: number, mode?: Mode): [number, number] | null;
  children(k: number, cell: number, mode?: Mode): { level: number; codes: number[] };
  neighbours(k: number, cell: number): number[];
  measure(k: number, cell: number): number;
  scale(k: number): number;
  level_for(scale: number, mode?: Mode): number;
  coarser(k: number, mode?: Mode): number | null;
  finer(k: number, mode?: Mode): number | null;
  frequency(k: number): number;
  span(k: number, cell: number): [number, number];
  seconds(k: number, cell: number): [number, number];
  chunk_level(samples: number, mode?: Mode): number;
  band(k: number, mode?: Mode): [number, number];
  diameter(j: number): number;
  occupied(j: number): number;
  members(j: number, cell: number): Int32Array;
  centre(j: number, cell: number): number;
  /** a surface's tree (its finest codes and the method's record), as Manifold.surface takes it */
  tree(): GridTree;
}
export declare class ProductGrid {
  readonly space: FactorGrid;
  readonly time: FactorGrid;
  readonly name: string;
  cells(space_level: number, time_level: number): number;
  code(cell: JointCell): number;
  neighbours(cell: JointCell): JointCell[];
}
export interface ComplexBlock { re: ArrayLike<number>; im?: ArrayLike<number>; shape: [number, number] }
export interface FilterDomain { kind: string; coordinate: string; top: number; count: number; mode: string; levels: number[]; scales: number[]; source: string }
export declare class Filterbank {
  readonly size: number;
  readonly factors: { domain: FilterDomain; bank: 'graph' | 'time'; edges?: number[]; half_widths?: number[]; filters: { level: number; lo: number; hi: number }[] }[];
  /** [points x members], row-major */
  gains(coordinates: ArrayLike<number>[], members?: ArrayLike<number> | { indices: ArrayLike<number> } | null): NxrArray<Float64Array>;
  /** the spectral form: one complex block a filter wanted, each [points x columns] row-major */
  analysis(coordinates: ArrayLike<number>[], coefficients: ComplexBlock, members?: ArrayLike<number> | { indices: ArrayLike<number> } | null): ComplexBlock[];
  /** the sum of every filter's block times its canonical dual */
  synthesis(coordinates: ArrayLike<number>[], blocks: ComplexBlock[]): ComplexBlock;
  coverage(solved_top: number): number[];
  filters_of(atom: number): number[];
  levels_of(atom: number): number[];
  atom_of(filters: number[]): number;
  atoms_at(levels: number[]): number[];
}

/** the screen's right, up and viewing directions (world coordinates): what a move under the screen preset is given by the host (its camera) */
export interface ScreenDirections { right: ArrayLike<number>; up: ArrayLike<number>; view: ArrayLike<number> }
export type Applied = SessionOperation & { gesture?: string };
export declare class Session {
  constructor(origin?: string, grid_mode?: Partial<GridMode> | null);
  propose(name: SessionOperation['name'], args?: Record<string, unknown>, gesture?: string): Applied;
  apply(operation: Applied): Applied;
  resolve(operation: Applied): Applied[];
  /** propose, resolve and apply (Python's `do`) */
  run(name: SessionOperation['name'], args?: Record<string, unknown>, gesture?: string): Applied;
  /** a MADE object put in this copy: in play for its operations before it is stored */
  put_made<T extends Instance>(made: T): T;
  /** the device memory plan: bytes a device may hold for this copy's made objects (null: no limit); over budget is refused */
  set_device_budget(device: string, bytes: number | null): void;
  readonly device_plan: Record<string, { resident: number; budget: number | null; objects: Record<string, number> }>;
  put_array(id: string, values: ArrayLike<number>): void;
  /** RELEASE a made object: out of the session and every undo step (not undoable); its device arrays' free steps run. Refused while a display layer draws it */
  release(made: Instance | string): SessionOperation;
  /** a compute graph's run admitted on `device` before anything is uploaded; refused over the budget */
  admit_run(device: string, description: ComputeGraph): { device: string; resident: number; budget: number | null; peak: number };
  readonly origin: string;
  readonly grid_mode: GridMode;
  readonly state: SessionState;
  readonly log: Applied[];
  /** the open subject (by id or name) as this session holds it: its objects are this session's instances (null: not open here) */
  subject(key: string): Instance | null;
  object(id: string): Instance | null;
  value(id: string): Int32Array | null;
  grid(manifold: Manifold | string, through?: [Manifold, ArrayLike<number>] | null): ProductGrid;
  cell(): JointCell;
  /** the union [start, stop) (s) of the time lines in play, each with its own origin: the clock's span when none is set; null when no time line is in play */
  extent(): [number, number] | null;
  /** the time chunk of a time-resolved field's array by the array's own chunking: `index`, or the one holding the clock's time (attributes only) */
  chunk(field: Instance | string, name?: string, index?: number | null): { axis: number; chunk_samples: number; chunks: number; index: number | null; start: number[]; stop: number[] };
  cell_record(manifold: Manifold | string): { grid_tree: string | null; grid_mode: GridMode };
  trace_geodesic(length: number): { positions: number[][]; vertices: number[][]; weights: number[][]; length: number; hit_boundary: boolean };
  trace_field(steps?: number, sense?: number): { vertices: number[]; stopped: string };
  shortest_path(to: number): Int32Array;
  subscribe(callback: (op: Applied) => void): () => void;
  be_sequencer(handle?: { _number(): number } | null): void;
  open_subject(dataset: string, subject: string): Applied;
  close_subject(subject: string): Applied;
  /** `gesture`: the gesture it belongs to (with a host's display-layer change, one undo step) */
  make_selection(manifold: Manifold | string, cells: ArrayLike<number>, name?: string | null, gesture?: string, rank?: number, bidegree?: number[] | null): Applied;
  /** a parametric surface made on the CPU: the cells of `domain` with positions given by three formulas of the domain's coordinates, evaluated once. `domain`: a
   *  triangulated lattice (L-M26, coordinates u v; origin [0, 0] and spacing [1, 1] by default) or an icosahedral subdivision of the unit sphere (L-M27, coordinates x y z);
   *  `positions`: the formulas of x, y and z of the coordinate system (a sphere of radius 50: `['50*x', '50*y', '50*z']`). The same domain and formulas make the same
   *  id, `arguments.made.surface` */
  parametric(domain: { lattice: { vertices: [number, number]; origin?: [number, number]; spacing?: [number, number]; periodic?: [boolean, boolean] } } | { icosahedral: { subdivisions: number } },
             positions: [string, string, string], coordinate_system?: string | { name: string; unit?: 'm' | 'mm' } | null, name?: string | null): Applied;
  /** a slice of a volume, made in the session: the cells with `axis` (one of the volume's axes' names) at voxel `index`. `arguments.made`: `first_line` and `second_line`
   *  (the remaining factor lines, the later axis first), `manifold` (their product placed in millimetres: its `slice_of` and `placement`) and `operator` (a `restriction`,
   *  L-M14, from the volume to it; run it with `operations.execute` to gather a field's values, the later remaining axis fastest). The same volume, axis and index
   *  make the same ids */
  slice(volume: Manifold | string, axis: string, index: number): Applied;
  /** an affine registration of volumes (L-M28), made in the session: `moving` and `template` fields on volumes, `brain` a field on the template's lattice (non-zero where its
   *  brain is); `options`: levels, iterations, learning_rate, foreground, start_pitches, start_rises, head_level, max_cut (each stated back with the function's value when not
   *  given). `arguments.made`: `transition` (an operator from the template volume's millimetres to the moving volume's: one affine [3 x 4]), `record` (a manifold of one point)
   *  with the scalar fields `loss`, `start_pitch`, `start_rise` and `cut_fraction`; the ids derive from the inputs and the options. Refused, naming cut_fraction, when more
   *  than max_cut of the template's brain lies outside the moving volume's head */
  register_affine(moving: Field | string, template: Field | string, brain: Field | string,
                  options?: { levels?: number[]; iterations?: number[]; learning_rate?: number; foreground?: number; start_pitches?: number[]; start_rises?: number[]; head_level?: number; max_cut?: number }): Applied;
  /** what lies in a transition's from volume carried into its to volume (L-M23, L-M25), made in the session: `transition` (register_affine's: the template volume's millimetres
   *  to the moving volume's), `surfaces` (surface manifolds in the from volume's millimetres: each vertex through the affine, the faces kept) and/or `field` (a field on the from
   *  lattice, read at every voxel of the to volume with `interpolation`, no default, and `fill` outside; with `level`, a mask: at or above it 1, else 0). `arguments.made`:
   *  `surface_0`, `surface_1`, ... and `field`, in the to volume; the ids derive from the inputs and the options */
  carry_by_transition(transition: Operator | string, surfaces?: (Manifold | string)[] | null, field?: Field | string | null,
                      options?: { interpolation?: "nearest" | "trilinear"; fill?: number; level?: number }): Applied;
  /** a topography as a continuous map (L-M23), made in the session: the spherical spline of the values at `from` (a points manifold: the sensors) onto `to` (a surface or points
   *  manifold in the same coordinate system), as one dense operator [to cells x sensors] (`arguments.made.interpolation`); options: stiffness (4), legendre_terms (50),
   *  regularization (1e-5), centre (three numbers in the points' frame; omitted: the sphere fitted to the sensors) */
  interpolate_sensors(from: Manifold | string, to: Manifold | string, options?: { stiffness?: number; legendre_terms?: number; regularization?: number; centre?: [number, number, number] }): Applied;
  /** the sphere a set of points lies on (L-M23): nothing is made; the applied operation's `note` is the JSON {centre, radius, cost, rms_distance, unit, coordinate_system, points} */
  fit_sphere(points: Manifold | string, options?: { cost?: 'geometric' | 'algebraic' }): Applied;
  /** a white and pial pair repaired (L-M29), made in the session: `white` and `pial` surfaces of one topology (the same faces), `gap` (above 0, in the positions' unit; no default).
   *  A pair with nothing to repair is made as it was; otherwise the white is untangled and the pial regrown from it under the non-crossing barrier. `options`: max_rounds (100) and
   *  the white's smoothing fallback, smoothing_times (above 0, increasing; default 1, 2, 4, 8, 16, 32, 64; the empty list: none) and smoothing_rings (2); the flow's share (0.9), least (0: a thousandth of
   *  the mean edge), step_share (0.5), tolerance (0.001), move_tolerance (0.001: the flow ends after the first step no vertex moved further than this share of the mean edge), max_steps (500), stall_steps (a whole number of 0 or more, default 0: off; the flow also ends when the count of vertices at their inputs has not improved over that many steps) and gap_within_surface (true: the gap kept within each surface too; false: between the white and the pial only). `arguments.made`: `white` and `pial` (the repaired surfaces) and `record` (a manifold of one point) with the scalar fields
   *  `white_crossing`, `pial_crossing`, `white_outside`, `pial_inside` and `white_pial_crossing` (faces crossing the other surface), each `_before` and `_after`, `untangle_rounds`,
   *  `smoothing_time` (0: none), `smoothed_vertices`, `fold_time`, `fold_vertices`, `offset` (0: nothing repaired), `steps`, `held`, `reached`, `mean_moved` and `largest_moved`; the ids derive from the inputs and the options */
  repair_white_pial(white: Manifold | string, pial: Manifold | string, gap: number, options?: { max_rounds?: number; smoothing_times?: number[]; smoothing_rings?: number;
    share?: number; least?: number; step_share?: number; tolerance?: number; move_tolerance?: number; max_steps?: number; stall_steps?: number; gap_within_surface?: boolean }): Applied;
  /** the Fourier transform of a field on a lattice (L-B01 on its three axes), made in the session. forward (`field`: one real channel on a volume): `arguments.made` frequencies (a points
   *  manifold, one a bin of the half spectrum, positions the signed frequencies in cycles per mm), spectrum (a complex field on them) and radius (|k|, a real field). inverse (`spectrum`
   *  and the `volume` it was made from): values, a real field on the volume, or on the finer lattice made as `lattice` when `read_shape` (three counts, each at least the volume's) is
   *  given (zero-padded spectrum, band-limited interpolation); the ids derive from the inputs and the options */
  lattice_fourier(direction: 'forward' | 'inverse', options?: { field?: Field | string; spectrum?: Field | string; volume?: Manifold | string; read_shape?: [number, number, number] }): Applied;
  /** a bank read on a lattice (L-F02 on the frequency radius), made in the session: `spectrum` (made by lattice_fourier), the `volume` it was made from, `members` (a level each: a shape of the
   *  shared gain library with its parameters and a multiplier, no default), `riesz_order` (no default: 0 the band, 1 the band and its three Riesz parts, 2 the Riesz transform twice) and
   *  optionally `read_shape` (a finer lattice). `arguments.made`: band | even, odd_0..2 | h_00, h_11, h_22, h_01, h_02, h_12 (fields of [voxels x levels]), levels, noise_gain */
  lattice_bank(spectrum: Field | string, volume: Manifold | string, members: Array<{ shape: string; parameters?: Record<string, number>; multiplier: number }>, riesz_order: 0 | 1 | 2, read_shape?: [number, number, number] | null): Applied;
  /** one member of the gain library applied to a field through a surface's stored eigenmodes (L-F02 through L-B05): `field` (scalar, on the surface's vertices, [V] or [V x channels]), an eigensolve's
   *  `eigenvalues`, `kinds` and `eigenvectors`, `mass` (exterior_calculus's hodge0 of the same triangulation), `shape` (a real shape of lambda) and its `parameters`; analysis, gain and synthesis are one
   *  composed application on the coefficients. `arguments.made.filtered`: a field on the same surface */
  eigenmode_gain(field: Field | string, eigenvalues: Field | string, kinds: Field | string, eigenvectors: Operator | string, mass: Operator | string, shape: string, parameters?: Record<string, number>): Applied;
  /** a field of random values on a manifold's cells of `rank` (default 0), L-C04; `seed` and `distribution` have no default; the same seed and distribution make the same values in every copy.
   *  normal: mean (0), standard_deviation (1); uniform: low (0), high (1). `arguments.made.noise` */
  noise_field(manifold: Manifold | string, seed: number, distribution: 'normal' | 'uniform', options?: { rank?: number; mean?: number; standard_deviation?: number; low?: number; high?: number; name?: string }): Applied;
  /** a field that is `amplitude` (default 1) at cell `cell` of the manifold's cells of `rank` (default 0) and 0 elsewhere, L-C04. `arguments.made.delta` */
  delta_field(manifold: Manifold | string, cell: number, options?: { rank?: number; amplitude?: number; name?: string }): Applied;
  /** the recording's spectrum as prepare makes it (L-B01): each chunk of `samples_a_chunk` (2^n samples) with `overlap_samples` of its neighbours on each side (reflected at the recording's ends),
   *  one transform of `transform_samples` by the pipeline rfft's chunk transform, every bin kept; `arguments.made`: spectrum (a field on sensors x sensors x frequency held as its draws
   *  [chunks x bins x sensors]: read a band of it with cross_spectrum_band, or analyse it with filterbank_analysis) */
  recording_spectrum(field: Field | string, samples_a_chunk: number, overlap_samples: number, transform_samples: number, options?: { name?: string }): Applied;
  /** THE shared filterbank analysis reading a recording's spectrum (L-B02 giving L-T02): one member a band [lo, hi] Hz of `shape` (morlet | power_partition), each member's row a
   *  short inverse transform at baseband (every `decimation`-th sample), each chunk's own samples kept; `channel` one sensor (else every sensor); `arguments.made`: bands (a points
   *  manifold, a point a band: centre, lo, hi in Hz), coefficients (complex, [samples / decimation x bands] or [samples / decimation x sensors x bands]), envelope (|coefficients|) */
  filterbank_analysis(spectrum: Field | string, bands: [number, number][], shape: 'morlet' | 'power_partition', decimation: number, options?: { channel?: number; name?: string }): Applied;
  /** the eigen-decomposition of a symmetric 3 x 3 field (L-P12) at every voxel and level; `arguments.made`: largest, middle, smallest, direction_0..2 (the largest's unit eigenvector) */
  lattice_symmetric_eigen(h_00: Field | string, h_11: Field | string, h_22: Field | string, h_01: Field | string, h_02: Field | string, h_12: Field | string): Applied;
  /** the best level of a bank (L-P13) at every voxel; `arguments.made`: best, level (refined by a parabola, on the logarithm when `logarithmic`), index */
  lattice_argmax_levels(score: Field | string, level_values: number[], logarithmic: boolean): Applied;
  /** the monogenic signal (L-T02 on a lattice) of a bank's order-1 read; `arguments.made`: amplitude, phase, orientation_0..2 */
  lattice_monogenic(even: Field | string, odd_0: Field | string, odd_1: Field | string, odd_2: Field | string): Applied;
  lattice_clip(field: Field | string, level: number): Applied;
  /** a cross-spectrum as a field on M x M held as its draws (L-M40): `draws` a complex field on M [cells x draws]; Hermitian by construction, or with `right_draws` a general pair; `arguments.made`: spectrum */
  cross_spectrum(draws: Field | string, right_draws?: Field | string | null): Applied;
  /** the swap of the two factors (L-E14); `arguments.made`: swapped */
  product_swap(spectrum: Field | string): Applied;
  /** the pullback to the diagonal (L-M41), the power; `arguments.made`: power */
  diagonal_pullback(spectrum: Field | string): Applied;
  /** the phase current Im C(tip, tail) on the factor's named edges (L-D12); `arguments.made`: current */
  /** with `interpolation` (a dense operator T from the spectrum's factor to a surface) and `triangulation` (that surface, naming its edges): the current carried there, Im (T C T^T)(tip, tail)
   *  on the triangulation's edges (T applied to the draws, only the edges read) */
  phase_current(spectrum: Field | string, interpolation?: Operator | string, triangulation?: Manifold | string): Applied;
  /** THE HODGE SPLIT OF AN EDGE CURRENT (L-E10) on a surface's stored Hodge-Dirac modes: the coefficients on the stored edge rows (L-B05), the part beyond the kept modes by the two
   *  Poisson solves (Neumann for the gradient potential, Dirichlet for the rotational stream function on an open surface). `surface`: the surface the solve was made from (its complex is
   *  rebuilt with `options` mollify, flip_eps, star1_floor, the eigensolve's defaults, and must name the current's edges). `arguments.made`: potential, stream (at the vertices),
   *  gradient_part, rotational_part (on the edges), vertex_current ([V x 3], the sharp), magnitude (|P| at the vertices), coefficients (on the solve's line), energies on the line parts (the star1 energies of the whole current, its gradient part, its rotational part, its part beyond the kept modes) */
  flow_split(current: Field | string, surface: Manifold | string, eigenvalues: Field | string, kinds: Field | string, eigenvectors: Operator | string,
             options?: { mollify?: number; flip_eps?: number; star1_floor?: number }): Applied;
  /** THE STANDING PART OF A CROSS-SPECTRUM, split from the travelling part and analysed apart (L-M04, the eigensolve of a cross-spectrum): `spectrum` a Hermitian cross-spectrum of one
   *  cell of the rest (a bin or a band) or one a member (cross_spectrum_band's `events`), `count` the number of leading patterns (no default). The standing part is Re C, the travelling part Im C. `arguments.made`: patterns ([n x count] on the
   *  spectrum's factor: the leading eigenvectors of Re C, unit norm, largest entry positive), pattern_numbers (a line of count points), eigenvalues and shares (of tr Re C) on it, parts (a line
   *  of two points: standing, travelling), energies (||Re C||_F^2 over the off-diagonal pairs, ||Im C||_F^2) and balance (their shares) on it; the event-resolved split: events (a line
   *  of the members: the events of cross_spectrum_band's `events`, or the whole run), event_energies and event_balance on parts x events (each member's, the parts fastest), sums (a
   *  line of two points: summed, net) and travelling_energies on it (sum_e ||Im C_e||_F^2 and ||Im sum_e C_e||_F^2). Patterns and parts are of the members' sum */
  standing_patterns(spectrum: Field | string, count: number): Applied;
  /** the pairs of cells within `rings` edges of each other and the spectrum there (L-M42); `arguments.made`: pairs, values */
  near_diagonal(spectrum: Field | string, rings: number): Applied;
  /** a separable gain on the cells of a spectrum (L-E15); `arguments.made`: gained */
  product_gain(spectrum: Field | string, left_gain: Field | string, right_gain: Field | string): Applied;
  /** the product Laplacian of a spectrum on a line of eigenmodes (L-E13); `arguments.made`: laplacian */
  product_laplacian(spectrum: Field | string, eigenvalues: Field | string): Applied;
  /** the product complex of points, line and surface manifolds, assembled for small products (L-M40); `arguments.made`: degrees, cells, betti, residual */
  product_complex(factors: Array<Manifold | string>): Applied;
  /** a bin or a band of a cross-spectrum on M x M x F, sum_f g(f)^2 C(f), read from its draws (L-E15, a weighting of the bins): exactly one of `bin`, `gains` (one a bin) or
   *  `shape` with `parameters` (a shape of the gain library at each bin's frequency); `arguments.made`: band. With `events` (a selection of spans on the recording's time line, each
   *  span an event) and `event_chunks` (which chunks an event holds: centre, overlapping or inside; no default), one member an event: C_e = the sum over the event's chunks of the
   *  band, on M x M x members, and `arguments.made` adds members (the line of the events). THE BAND'S OWN TIME CELLS: with `member` (a band of a filterbank analysis's bank) the first
   *  argument is that analysis's coefficients (on sensors x its time grid): C = sum over the time cells of dtau z z^H, and with `events` each event sums the cells whose time lies in
   *  its span, at the grid's resolution whatever the chunks were */
  cross_spectrum_band(spectrum: Field | string, band: ({ bin: number } | { gains: number[] } | { shape: string; parameters?: Record<string, number> }) &
                      { events?: string; event_chunks?: 'centre' | 'overlapping' | 'inside' }): Applied;
  cross_spectrum_band(coefficients: Field | string, band: { member: number; events?: string }): Applied;
  /** THE POWER OF A CROSS-SPECTRUM ON A SURFACE'S MODES (L-ME06, the spatial spectrum): p_k = (A C A^H)_kk, A = R T composed once [K' x n], T `interpolation` (a dense operator from the
   *  spectrum's factor to the surface: interpolate_sensors makes one), R the analysis rows of the constant and the exact modes of the surface's solve at unit mass norm (`mass`: the vertex
   *  mass); with every mode kept, sum_k p_k = tr(T C T^H M). `arguments.made`: modes (a line of the kept modes, mu: the constant at 0, then the exact modes), eigenvalues, power */
  mode_power(spectrum: Field | string, interpolation: Operator | string, eigenvalues: Field | string, kinds: Field | string, eigenvectors: Operator | string, mass: Operator | string): Applied;
  sheet_position(even: Field | string, odd_0: Field | string, odd_1: Field | string, odd_2: Field | string, noise_volume: Manifold | string, members: Array<{ shape: string; parameters?: Record<string, number>; multiplier: number }>,
                 numbers: { noise_sigma: number; noise_multiple: number; regularisation: number; energy_tie_break: number; structure_sigma: number; suppression_step: number; congruency_threshold: number }): Applied;
  sheet_width(position: Field | string, normal_0: Field | string, normal_1: Field | string, normal_2: Field | string, largest: Field | string, lowpass: Field | string,
              numbers: { reference_sigma: number; blur_sigma: number; outside_ratio: number; probe_distance: number; minimum_contrast: number; lookup_points: number }): Applied;
  /** a manifold's Betti numbers (L-ME19) found on request and kept as its rows (`boundary`: the operator of cells 1 to 2 of a surface whose edges an operator names); the applied operation's `note` is the JSON {betti, euler_characteristic} */
  homology(manifold: Manifold | string, options?: { boundary?: Operator | string }): Applied;
  /** the Betti numbers of a mask (L-ME19): `field` one channel on a volume, `threshold` (no default); made as a record (arguments.made.record, fields b0, b1, b2) */
  homology_of_mask(field: Field | string, threshold: number): Applied;
  /** the cortex's thickness (L-ME18), made in the session: `white` and `pial` surfaces of one topology (the same faces) and `cap` (above 0, in the positions' unit; no default).
   *  `arguments.made.thickness`: a scalar field on the pial's vertices, the mean of the distance from each white vertex to the pial and from the pial vertex to the white, capped
   *  at `cap`; its id derives from the inputs and the cap */
  thickness(white: Manifold | string, pial: Manifold | string, cap: number): Applied;
  /** nested closed surfaces repaired (L-M29), made in the session: `shells`, at least two surface manifolds (innermost first, each with its own faces), `gap` (above 0, in the positions' unit; no default:
   *  one number for every neighbouring pair, or a list with one for each), `options`: max_rounds (100), max_passes (8). Every vertex of an inner shell ends at least `gap` inside the next shell and every
   *  vertex of an outer at least `gap` outside the inner (vertex to surface; the gap between two edges is not guaranteed: check_shells measures it exactly); holes and handles are not repaired.
   *  `arguments.made`: `shell_0`, `shell_1`, ... (the repaired surfaces) and `record` (a manifold of one point) with the scalar fields `passes`, `settled` and `self_crossing`, `crossing`,
   *  `nesting_violations`, `within_gap`, `least_gap` before (`_before`) and after (`_after`) */
  repair_shells(shells: (Manifold | string)[], gap: number | number[], options?: { max_rounds?: number; max_passes?: number }): Applied;
  /** nested closed surfaces checked (L-M29), made in the session: the same `shells` and `gap`, nothing moved. `arguments.made.record` (a manifold of one point) has, for each shell i, the scalar fields
   *  `shell_i_closed`, `shell_i_b0`, `shell_i_b1`, `shell_i_b2` (the Betti numbers), `shell_i_self_crossing`, `shell_i_boundary_edges`, `shell_i_nonmanifold_edges`; and for each neighbouring pair k
   *  `pair_k_crossing`, `pair_k_inner_not_inside`, `pair_k_outer_not_outside`, `pair_k_within_gap`, `pair_k_vertex_gap` and `pair_k_least_gap` (exact, edge to edge included) */
  check_shells(shells: (Manifold | string)[], gap: number | number[]): Applied;
  /** the exterior calculus of a surface, made in the session: its operator mesh and d0, d1, the Hodge stars; ids in `arguments.made` */
  exterior_calculus(surface: Manifold | string, options?: { mesh?: "intrinsic" | "embedded"; mollify?: number; flip_eps?: number }): Applied;
  /** a manifold's filterbank design, made in the session: each member's gains a diagonal operator on the spectral points; ids in `arguments.made` */
  filterbank_design(manifold: Manifold | string, lines: Array<Manifold | Field | string>, options?: { members?: number[]; mode?: "dyadic" | "uniform"; ratio?: number; grid_cell_vertices?: number; grid_cell_samples?: number; half_width?: number }): Applied;
  /** the Hodge-Dirac eigensolve of a surface, made in the session: the made objects' ids in `arguments.made` */
  eigensolve(surface: Manifold | string, options?: { intrinsic?: Manifold | string; modes?: number; shift?: "absolute" | "relative"; sigma?: number; slice?: number; normalize?: boolean; star1_floor?: number; dense_limit?: number; precision?: "float32" | "float64"; mollify?: number; flip_eps?: number }): Applied;
  combine(how: 'union' | 'intersection' | 'difference', first: string, second: string, name?: string | null, gesture?: string): Applied;
  select(id?: string | null): Applied;
  store(made: Instance | string, name?: string | null, subject?: string | null): Applied;
  /** the browser module, a granted folder: the operations that read or write it, awaited (a store, an open) */
  apply_io(operation: SessionOperation): Promise<Applied>;
  run_io(name: string, args?: Record<string, unknown>, gesture?: string): Promise<Applied>;
  open_subject_io(dataset: string, subject: string): Promise<Applied>;
  store_io(made: Instance | string, name?: string | null, subject?: string | null): Promise<Applied>;
  set_address(manifold: Manifold | string, at?: { vertex?: number; space_level?: number; time_level?: number; time_cell?: number }): Applied;
  set_grid_mode(kind?: 'dyadic' | 'uniform', ratio?: number, grid_cell_vertices?: number, grid_cell_samples?: number): Applied;
  /** the grid of a surface (a graph manifold) stored before grids were stored with it, added to it (io's add_grid); nothing when it has one */
  store_grid_tree(manifold: Manifold | string): Applied;
  coarser(part: 'space' | 'time'): Applied;
  finer(part: 'space' | 'time'): Applied;
  move(part: 'space' | 'time', cell: number): Applied;
  level(part: 'space' | 'time', level: number): Applied;
  seek(time: number): Applied;
  set_rate(rate: number): Applied;
  play(): Applied;
  pause(time?: number | null): Applied;
  set_loop(on: boolean): Applied;
  set_span(span?: [number, number] | null): Applied;
  set_clip_span(span?: [number, number] | null): Applied;
  /** the address's time cell moved to the cell holding the span's centre (a cell picked on a time ruler); the cursor stays; null: back to the cursor's cell */
  set_cell_span(span?: readonly [number, number] | null): Applied;
  /** `screen`: the directions the screen preset reads (the chart's camera: the session holds none) */
  set_navigation_preset(preset: 'screen' | 'anatomical' | 'geodesic' | 'field', field?: Field | string | null, threshold?: number | null, screen?: ScreenDirections | null): Applied;
  set_heading(angle: number): Applied;
  turn_left(screen?: ScreenDirections | null): Applied;
  turn_right(screen?: ScreenDirections | null): Applied;
  /** under the screen preset `screen` is what the heading is read from (the host's camera); the operations sent to other copies carry none */
  step_forward(part?: string | null, neighbour?: number | null, field?: Field | string | null, screen?: ScreenDirections | null): Applied;
  step_backward(part?: string | null, neighbour?: number | null, field?: Field | string | null, screen?: ScreenDirections | null): Applied;
  add_display_layer(kind: DisplayLayer['shows']['kind'], options?: { object?: Instance | string | null; manifold?: Manifold | string | null; level?: number | null; name?: string;
    looks?: Record<string, unknown>; slots?: Partial<DisplayLayer['slots']>; opacity?: number; mask?: Selection | string | null; index?: number; params?: Record<string, unknown>; gesture?: string }): Applied;
  remove_display_layer(id: string, gesture?: string): Applied;
  update_display_layer(id: string, changes?: Partial<Pick<DisplayLayer, 'name' | 'opacity' | 'shows' | 'params' | 'made_by' | 'derived_from' | 'group'>> & { mask?: Selection | string | null }, gesture?: string): Applied;
  set_visible(id: string, visible: boolean, gesture?: string): Applied;
  move_display_layer(id: string, index: number, gesture?: string): Applied;
  set_look(id: string, look: Record<string, unknown>, form?: string | null, gesture?: string): Applied;
  set_slot(id: string, slot: 'scalar' | 'vector', form: string | null, gesture?: string): Applied;
  set_active_display_layer(id?: string | null): Applied;
  /** `gesture`: the gesture the undo (redo) opens: later operations carrying it change the restored present in place and keep the redo */
  undo(gesture?: string): Applied;
  redo(gesture?: string): Applied;
  /** the undo steps kept (default 200; 0: no limit); a new step past it drops the oldest */
  history_limit: number;
}

/** THE REPLICA PROTOCOL (docs/specs/2026-12-12-replica-protocol.md): a message is its structured part ($defs.replica_message) and its binary buffers */
export type ReplicaMessage = ReplicaMessageType;
/** a transport: the host's send, and what it hands in (receive, closed) */
export interface Transport {
  receive(structured: ReplicaMessage | string, buffers?: (Uint8Array | ArrayBuffer)[]): void;
  /** the browser module with a granted folder: `receive` where answering may read the folder (a sequencer in a worker serving its copies); in order with the other `_io` calls */
  receive_io?(structured: ReplicaMessage | string, buffers?: (Uint8Array | ArrayBuffer)[]): Promise<void>;
  closed(): void;
  readonly open: boolean;
}
export interface ReplicaReply { structured: ReplicaMessage; buffers: Uint8Array[]; array: NxrArray }
export declare class Replica {
  /** `datasets: false`: a follower that reads no dataset (a browser with no folder): the rows of what comes into play reach it from its sequencer */
  constructor(session: Session, role?: 'sequencer' | 'follower', options?: { datasets?: boolean });
  readonly session: Session;
  connect(transport: Transport): void;
  read(object: Instance | string, name: string, region?: { start?: number[]; stop?: number[] }): Promise<ReplicaReply>;
  /** a follower: time chunk `index` of a field's array, read through the sequencer (which keeps the last chunks read resident) */
  read_chunk(field: Instance | string, index: number, name?: string): Promise<ReplicaReply>;
  /** a sequencer: the chunks it keeps resident (default 4; 0: none) */
  resident_chunks: number;
  read_cells(field: Field | string, space_level: number, time_level: number, cells: [number, number][], name?: string): Promise<ReplicaReply>;
  /** a follower: this copy holds a stored object's array in a device buffer (the GPU source); dtype and shape as described; counted in the device plan */
  hold(object: Instance | string, name: string, source: ArrayIn): void;
  readonly role: 'sequencer' | 'follower';
  readonly connected: boolean;
  readonly diverged: string;
  readonly refusals: ReplicaMessage[];
}
/** what a MessagePort-like end needs */
export interface PortLike { postMessage(message: unknown, transfer?: ArrayBuffer[]): void; onmessage: ((e: { data: any }) => void) | null; addEventListener?(type: string, f: () => void): void }

/** a folder mounted at `root` (/granted/<n>); `mode` 'read' when writing was refused (`reason`); `release()` gives up its Web Lock */
export interface Grant { root: string; mode: 'read' | 'write'; reason: string | null; release(): Promise<void> }
/** one row of an object folder's index: no array was read to make it */
export interface ObjectIndexRow { path: string; class: string; id: string; name: string; content_hash: string; labels: Record<string, string>; kind: unknown; value_type: unknown;
  references: Record<string, { id: string; content_hash: string }> }
/** a folder of object files and its index (each file's attributes) */
export declare class ObjectFolder {
  readonly folder: string;
  rows(): ObjectIndexRow[];
  /** rows of a class ('' : any) carrying every one of the grouping labels */
  list(cls?: string, labels?: Record<string, string> | null): ObjectIndexRow[];
  /** by id, else content hash, else name; null when the folder holds none (several of one name: refused) */
  find(key: string): ObjectIndexRow | null;
  /** an object of the folder by id, content hash or name; what it names is found in the folder */
  open_object(key: string): Manifold | Field | Selection | Operator;
  /** the browser module (a granted folder, or an HTTP store): `open_object` as a Promise */
  open_object_io?(key: string): Promise<Manifold | Field | Selection | Operator>;
}
export interface SaveObjectOptions { embed?: boolean; labels?: Record<string, string> | null; replace?: boolean }
export interface DatasetHandle { _number(): number; close(): Promise<void> }
/** why this browser cannot write a folder (null: it can): writing needs File System Access (Chromium) */
export declare function cannotWrite(): string | null;
export interface Core {
  Session: typeof Session;
  Replica: typeof Replica;
  /** a transport from the host's send(structured, buffers) */
  transport(send: (structured: ReplicaMessage, buffers: Uint8Array[]) => void): Transport;
  /** two ends in one realm (tests): pump() delivers what was sent, in order */
  loopback(): { a: Transport; b: Transport; pump(): number; close(): void };
  /** a MessagePort (worker, window through a channel) as a transport; buffers are transferred */
  message_port(port: PortLike): Transport; Dataset: typeof Dataset; Subject: typeof Subject; Manifold: typeof Manifold; Field: typeof Field; Selection: typeof Selection;
  Operator: typeof Operator; Eigenmodes: typeof Eigenmodes; FactorGrid: typeof FactorGrid; ProductGrid: typeof ProductGrid; Filterbank: typeof Filterbank;
  open_dataset(folder: string): Dataset;
  ObjectFolder: typeof ObjectFolder;
  /** save a manifold, field, selection or operator to an object file at `path` (a Zarr group); what it relates to is embedded unless `embed` is false; an existing file
   *  is refused unless `replace`. Rewrites the folder's `index.json`. Returns the file's attributes (`nxr_object`) */
  save_object(object: Manifold | Field | Selection | Operator, path: string, options?: SaveObjectOptions): Record<string, unknown>;
  /** open an object file alone: its arrays are read when first read */
  open_object(path: string): Manifold | Field | Selection | Operator;
  /** open a folder of object files: its index */
  open_object_folder(folder: string): ObjectFolder;
  save_object_io?(object: Manifold | Field | Selection | Operator, path: string, options?: SaveObjectOptions): Promise<Record<string, unknown>>;
  open_object_io?(path: string): Promise<Manifold | Field | Selection | Operator>;
  open_object_folder_io?(folder: string): Promise<ObjectFolder>;
  /** the browser module: a dataset in a granted folder, opened read only */
  open_dataset_io?(folder: string): Promise<Dataset>;
  /** why this browser cannot write a folder (null: it can) */
  cannotWrite(): string | null;
  // the browser module: THE GRANTED FOLDERS (absent from the Node module)
  /** mount a folder the user granted (File System Access) or navigator.storage.getDirectory() */
  grant?(handle: FileSystemDirectoryHandle, options?: { mode?: 'read' | 'write' }): Promise<Grant>;
  create_dataset?(folder: string): Promise<Record<string, unknown>>;
  create_subject?(folder: string, name: string): Promise<Record<string, unknown>>;
  /** a dataset opened once: 'write' holds its writer lock until `close()`; `Session.be_sequencer(handle)` stores through it */
  open_handle?(folder: string, mode?: 'read' | 'write'): Promise<DatasetHandle>;
  product(a: Manifold, b: Manifold): Manifold;
  product(a: Selection, b: Selection): Selection;
  factor(made: Manifold): Manifold[];
  factor(made: Selection): Selection[];
  /** a typed array with its shape and dtype (no copy) */
  array<T extends Typed>(data: T, shape?: number[], dtype?: Dtype): NxrArray<T>;
  /** memory of the module's heap, held by an object without a copy */
  alloc(dtype: Dtype, shape: number[]): HeapArray;
  /** THE GPU SOURCE: values in an executor's buffer on `device`, read by region (`read`), or read back asynchronously (`readback`, then `prepare`) */
  device(device: string, dtype: Dtype, shape: number[], options: { read?: (start: number[], stop: number[]) => Uint8Array;
    readback?: (start: number[], stop: number[]) => Promise<Uint8Array>; owner?: unknown; layout?: 'C' | 'F'; executor?: string; free?: (() => void) | null }): DeviceArray;
  /** THE ONE DESCRIPTION ($defs.description): a composition checked from attributes, or described; two linear Operators as one */
  operations: { check_fits(composition: Composition): Description['fields']; describe(composition: Composition): Description;
    /** the document and the arrays no object handed in holds: those of the Operators `describe` composed, by the id the document names them with
     *  ("<composed operator id>/<role>"), copied; every other array the document names is its object's own (`<object id>/<role>`) */
    described(composition: Composition): { document: Description; arrays: Record<string, NxrArray> };
    /** the composition run by the C++ engine: its held outputs by id, each a made Field (a threshold: the Selection of the cells it keeps) */
    execute(composition: Composition): Record<string, Field | Selection>;
    compose(outer: Operator, inner: Operator, name?: string): Operator;
    /** a convolution's output volume (torch's shape, each output voxel placed where its window is centred): the to manifold a convolution's check_fits accepts */
    convolution_grid(input: Manifold, kernel: number, stride?: number, pad?: number, transpose?: boolean, name?: string, id?: string): Manifold };
}
