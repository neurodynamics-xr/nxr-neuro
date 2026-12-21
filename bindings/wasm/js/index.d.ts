// TypeScript declarations for the nxr-compute WASM binding.
// See docs/nxr-compute/three-js-integration.md and docs/nxr-compute/visualization-recipes.md
// for usage patterns.

/** Sparse matrix in COO triplet form. Always real double. */
/** a declared operation of the library (compute/include/nxr/core/operation.h), read only */
export interface OperationEnd { manifold: string; cells: string; value: string }
export interface OperationDeclaration {
  id: string; name: string; family: string; layer: number; toolbox: string; tags: string[]
  from: OperationEnd; to: OperationEnd; linear: boolean; part_of: string
  forms: { basis: "cells" | "spectral"; exact: string; functions: { function: string; file: string }[] }[]
  realisations: { engine: string; function: string; file: string }[]
}

export interface SparseMatrixCOO {
  row:  Int32Array
  col:  Int32Array
  data: Float64Array
  rows: number
  cols: number
  nnz:  number
}

/** Sparse complex matrix in COO triplet form. Used by the
 *  connection-Laplacian "complex" output format — `realData` and
 *  `imagData` carry the real and imaginary parts of each entry. */
export interface SparseMatrixCOOComplex {
  row:       Int32Array
  col:       Int32Array
  realData:  Float64Array
  imagData:  Float64Array
  rows:      number
  cols:      number
  nnz:       number
}

/** Connection-Laplacian assembly options. All fields are optional;
 *  defaults are { domain: 'vertex', nSym: 1, regularization: 1e-8,
 *  format: 'real2N' }. */
export interface ConnectionLaplacianOptions {
  domain?:         'vertex' | 'face' | 'edge'
  /** Symmetry order. 1 = vector field, 2 = line field, 4 = cross field. Must be > 0. */
  nSym?:           number
  /** Additive ε·I shift. Default 1e-8. */
  regularization?: number
  format?:         'real2N' | 'complex'
}

/** Connection Laplacian on a chosen domain.
 *  - For `format: 'real2N'`, `K` is a 2N×2N symmetric real COO matrix
 *    (each complex entry a + bi lowered to the 2×2 block [[a,-b],[b,a]]).
 *    Drops directly into `geometry.eigensolve` with a
 *    block-diagonal real mass matrix `blkdiag(M, M)`.
 *  - For `format: 'complex'`, `K` is an N×N complex Hermitian COO
 *    matrix with parallel `realData` / `imagData` value arrays. */
export type ConnectionLaplacianResult =
  | {
      K:              SparseMatrixCOO
      baseDim:        number
      outputDim:      number   // 2 * baseDim
      domain:         'vertex' | 'face' | 'edge'
      nSym:           number
      regularization: number
      format:         'real2N'
    }
  | {
      K:              SparseMatrixCOOComplex
      baseDim:        number
      outputDim:      number   // baseDim
      domain:         'vertex' | 'face' | 'edge'
      nSym:           number
      regularization: number
      format:         'complex'
    }

/** FEM mass-matrix variant string passed to assembleManifoldOperators(): "mixedVoronoi" (the default: Meyer et al. 2003, of the
 *  mollified input, recorded before the flips), "galerkin", or "barycentric" (A/3 per vertex; formerly "lumped", now retired). */
export type MassMatrixVariant = "mixedVoronoi" | "galerkin" | "barycentric"

export interface ManifoldOperators {
  /** Cotangent Laplacian (PSD, symmetrized), V×V sparse */
  stiffness:   SparseMatrixCOO
  /** Mass matrix, V×V sparse. SPD; diagonal for "mixedVoronoi" and "barycentric",
   *  has off-diagonal couplings for "galerkin". */
  mass:        SparseMatrixCOO
  /** Which variant produced `mass`. */
  massVariant: MassMatrixVariant
  /** Per-vertex dual area (A/3-per-vertex from GC), V — always sourced
   *  from `vertexDualAreas` regardless of `massVariant`. */
  vertexAreas: Float64Array
  /** Per-vertex normals, V*3 row-major */
  normals:     Float64Array
  totalArea:   number
  nV:          number
  nE:          number
  nF:          number
}

export interface DECOperators {
  /** Vertex → edge gradient, E×V sparse */
  d0:            SparseMatrixCOO
  /** Edge → face curl,     F×E sparse */
  d1:            SparseMatrixCOO
  hodge0:        SparseMatrixCOO
  hodge1:        SparseMatrixCOO
  hodge2:        SparseMatrixCOO
  hodge1Inverse: SparseMatrixCOO
}

export interface EigenResult {
  /** Eigenvectors stored row-major as V*K floats. Column k starts at offset k*nV in this flat buffer. */
  eigenvectors: Float64Array
  /** Eigenvalues, length K, sorted ascending. */
  eigenvalues:  Float64Array
  k:            number
  nConverged:   number
}

/** Options for `geometry.operatorEigensolve` — the named-operator eigensolve. */
export interface EigsOptions {
  /** Which operator to eigensolve. 'laplacian' pairs with `subtype`; 'cotan'/
   *  'graph' are convenience aliases; 'dirac'/'diracFace' are the [4·domain]
   *  quaternionic families (blockSize 4). */
  operator: "laplacian" | "cotan" | "graph" | "dirac" | "diracFace"
  /** Required when operator === 'laplacian'. */
  subtype?: "cotan" | "graph"
  /** Blend for dirac/diracFace ∈ [0,1] (0 = intrinsic, 1 = pure extrinsic). */
  tau?:     number
  /** Vertex-domain mass for cotan/dirac (default 'galerkin'). */
  mass?:    MassMatrixVariant
  /** Number of eigenpairs. */
  k:        number
  /** Shift for shift-invert. Omitted = the scale-aware shift ladder (σ = −1e-7·λmax, then −1e-4·λmax); an explicit σ is a fixed shift. */
  sigma?:   number
  /** M-orthonormalize the basis (default true). */
  normalize?:  boolean
  /** Dirac only: reconstruct exact 4-fold multiplets from the right-ℍ symmetry.
   *  The returned count is rounded up to a multiple of 4. */
  multiplets?: boolean
  /** Exact dense generalized solve — small meshes / verification only. */
  dense?:      boolean
}

/** Result of `geometry.operatorEigensolve` — EigenResult plus the operator's block size
 *  (1 scalar / 4 Dirac), so consumers can reshape the n·k eigenvector buffer
 *  (n = blockSize · domainSize). */
export interface EigsResult extends EigenResult {
  blockSize: number
}

export interface FaceFrames {
  /** First per-face tangent vector, F*3 row-major */
  e1:      Float64Array
  /** Second per-face tangent vector (n × e1), F*3 row-major */
  e2:      Float64Array
  /** Per-face normal, F*3 row-major */
  normals: Float64Array
}

export interface PrecomputeResult {
  operators:  ManifoldOperators
  dec:        DECOperators
  eigenmodes: EigenResult
  frames: FaceFrames
}

/** the intrinsic complex made by `spectral.intrinsicComplex` (data: pass it on, do not edit it); arrays row-major */
export interface IntrinsicComplex {
  nV: number; nE: number; nF: number
  edges: Int32Array            // [nE x 2] (tail, tip)
  length: Float64Array
  d0: SparseMatrixCOO; d1: SparseMatrixCOO
  star0: Float64Array; star1: Float64Array; star2: Float64Array
  angleTail: Float64Array; angleTip: Float64Array; coneAngle: Float64Array
  reference: Int32Array
  positions: Float64Array; normals: Float64Array   // [nV x 3]
  fanStart: Float64Array; fanAngle: Float64Array; fanDirection: Float64Array
}

/** a Hodge–Dirac solve's modes as the forms read them (`spectral.modesOf`): P [nV x K], X2 [nF x K] row-major, mu [K], kind [K] (0 exact, 2 coexact) */
export interface HodgeModes {
  P: Float64Array; X2: Float64Array; mu: Float64Array; kind: Int32Array
}

export interface HodgeResult {
  /** Per-vertex exact (gradient) potential α */
  exactPotential:    Float64Array
  /** Per-vertex co-exact (curl) potential β (averaged from face) */
  coExactPotentialV: Float64Array
  combinedPotential: Float64Array
  /** Per-edge dα 1-form */
  dAlpha:            Float64Array
  /** Per-edge δβ 1-form */
  deltaBeta:         Float64Array
  /** Per-edge harmonic γ 1-form */
  gamma:             Float64Array
  /** Face-centered 3D vector fields, each F*3 row-major */
  omegaVectors:      Float64Array
  dAlphaVectors:     Float64Array
  deltaBetaVectors:  Float64Array
  gammaVectors:      Float64Array
}

export interface CurvatureResult {
  gaussian:     Float64Array
  mean:         Float64Array
  kMin:         Float64Array
  kMax:         Float64Array
  /** Per-vertex max-curvature direction, V*3 row-major */
  principalDir: Float64Array
}

export interface PolylineResult {
  /** N*3 row-major points */
  positions: Float64Array
  nPoints:   number
}

export interface SegmentsResult {
  /** (2*segmentCount)*3 row-major endpoint pairs */
  positions:    Float64Array
  segmentCount: number
}

export interface DirectionFieldResult {
  /** Per-edge connection 1-form */
  connections:          Float64Array
  /** F*3 per-face direction vectors */
  directionVectors:     Float64Array
  /** F*3 per-face 90°-rotated direction vectors */
  orthogonalVectors:    Float64Array
  eulerCharacteristic:  number
  gaussBonnetSatisfied: boolean
}

export interface TimeSeriesField {
  /** T*nV row-major frames; frame ti starts at offset ti*nV */
  data: Float32Array
  T:    number
  nV:   number
}

export interface LogMapResult {
  /** V*2 row-major (logX, logY) coordinates in source's tangent frame.
   *  norm is geodesic distance from source; atan2 is bearing. */
  logCoords: Float64Array
  /** Source vertex's tangent basis e1 in world coords (3 floats). */
  sourceE1:  Float64Array
  /** Source vertex's tangent basis e2 in world coords (3 floats). */
  sourceE2:  Float64Array
}

export interface SmoothVertexFieldResult {
  /** V*3 row-major lifted world-space vectors (principal nSym-RoSy representative). */
  vertexVectors:  Float64Array
  /** V*2 row-major raw nSym-RoSy field in vertex tangent basis.
   *  Pass back into compute as-is. */
  vertexFieldRaw: Float64Array
  nSym: number
}

/** Strategy for VHM log-map. AffineLocal recommended (fast, accurate near source). */
export enum LogMapStrategy {
  VectorHeat     = 0,
  AffineLocal    = 1,
  AffineAdaptive = 2,
}

export enum SignedHeatLevelSet {
  None     = 0,
  ZeroSet  = 1,
  Multiple = 2,
}

/** Vertex-normal estimator selection. */
export enum NormalType {
  AngleWeighted   = 0,
  AreaWeighted    = 1,
  EqualWeighted   = 2,
  SphereInscribed = 3,
  MeanCurvature   = 4,
  GaussCurvature  = 5,
}

/**
 * A SURFACE is data: the object made once by `geometry.surfaceArrays` (positions, faces and the intrinsic Delaunay triangulation, the expensive step).
 * Every surface function takes it as its first argument and rebuilds the library's SurfaceArrays from it; nothing is kept between calls. The triangulation's
 * arrays are opaque: pass the object on, do not edit it.
 */
export interface Surface {
  /** [3 nV] row-major */
  positions: Float64Array
  /** [3 nF], 0-based */
  faces: Int32Array
  triangulation: {
    options: { intrinsic: boolean; mollify: number; flipEps: number; mass: string; surface: string }
    record: {
      mesh: string; mollify: number; epsilon: number; flipEps: number; flips: number; delaunay: boolean; mass: string
      boundaryVertices: number; geometryCentral: string; fingerprint: string; gauge: string; gaugeId: string
    }
    mass: Float64Array
    inputEdgeLength: Float64Array
    edgeLength: Float64Array
    signpost: Float64Array
    vertexAngleSum: Float64Array
    halfedgeVectorInVertex: Float64Array
    /** geometry-central's own 0-based ids (-1 = none), as exact integers in a Float64Array */
    halfedgeNext: Float64Array
    halfedgeVertex: Float64Array
    halfedgeFace: Float64Array
    vertexHalfedge: Float64Array
    faceHalfedge: Float64Array
    boundaryLoops: number
  }
}

export interface SurfaceOptions {
  /** false = the named option "embedded" (the input as it is); default true (the intrinsic mollified Delaunay mesh) */
  intrinsicDelaunay?: boolean
  /** relative mollification margin (default 1e-6) */
  mollify?: number
  /** an edge is flipped while its cotangent weight is below -flipEps (default 1e-6) */
  flipEps?: number
  /** an id, recorded in the gauge identity */
  surface?: string
}

type Ints = Int32Array | number[]
type Floats = Float64Array | number[]

export interface EigenOptions {
  k: number
  /** omitted/NaN = the shift ladder; an explicit sigma is a fixed shift */
  sigma?: number
  /** M-orthonormalize the eigenvectors (default false) */
  normalize?: boolean
  /** strip the null space (default false) */
  removeDC?: boolean
  cancelAddr?: number
  progressAddr?: number
  progressLen?: number
}

/* ---------------------------------------------------------------------- */
/*     The selection system and the levels of one manifold (`select.*`)    */
/* ---------------------------------------------------------------------- */
// The same functions, names and refusals as the Python module (nxr_neuro.compute.select). A selection and a level are plain objects (data, as the surface is): read their
// fields, pass them to the functions, do not edit them. A refusal of the library is thrown as an Error carrying its message (`code` 'REFUSED').

export type SelectionType = 'point' | 'span' | 'distance' | 'indices' | 'set'
export type SelectionFamily = 'irregular' | 'grid'
/** a span's bounds on one axis (on a product manifold an axis is a factor, by ordinal) */
export interface SelectionExtent { axis: number; start: number; stop: number }
/** an irregular member by centre and extent on one axis */
export interface SelectionAbout { axis: number; center: number; extent: number }
/** what a set's label means; a label is a whole number */
export interface LookupEntry { code: number; name: string; color: [number, number, number] | null }
export interface SelectionTiling { origin: number; width: number; hop: number; count: number }
export interface SelectionProfile { family: string; params: Record<string, number>; chart: string; gain: number }
export interface SelectionGrid {
  kind: 'elements' | 'dyadic' | 'time'
  size: number; depth: number; slots: number; finest: number
  matchMedian: number | null; matchMax: number | null
  origin: number; rate: number
}
/** A set of cells of one manifold (picking only). Whole numbers wider than 32 bits are Float64Array (exact to 2^53). */
export interface Selection {
  type: SelectionType
  family: SelectionFamily
  code: number | null
  unit: string
  center: number | null
  radius: number
  extents: SelectionExtent[]
  profile: SelectionProfile | null
  indices: Int32Array
  members: Selection[]
  memberOf: Int32Array
  memberCodes: Float64Array
  tiling: SelectionTiling | null
  factors: Selection[]
  radices: number[]
  grid: SelectionGrid | null
  level: number
  diameter: number | null
  tileArea: number | null
  band: [number, number] | null
  bandUnit: string
  lookup: LookupEntry[]
}
/** a line of `count` points `spacing` apart from `origin`, in `unit` (a time line: spacing = 1 / sampling rate, unit "s") */
export interface SelectionLine { unit: string; count: number; origin: number; spacing: number }
/** member k is [origin + k hop, origin + k hop + width) clipped to the line */
export interface RuleForm { kind: 'rule'; origin: number; width: number; hop: number; count: number; size: number }
/** per member, sorted disjoint [start, stop) index intervals on a line of `size` points; member m's are offsets[m] .. offsets[m + 1] */
export interface IntervalsForm { kind: 'intervals'; size: number; offsets: Float64Array; start: Float64Array; stop: Float64Array }
/** per member, its sorted elements on a manifold of `size` elements; member m's are elements[offsets[m] .. offsets[m + 1]] */
export interface ElementsForm { kind: 'elements'; size: number; offsets: Float64Array; elements: Float64Array }
/** the member number of each element (-1: in none) and the member count */
export interface MemberOfForm { kind: 'memberOf'; memberOf: Int32Array; members: number }
export type SelectionForm = RuleForm | IntervalsForm | ElementsForm | MemberOfForm
/** a product (or a box) resolved: each factor's form, member count, and the radices of the mixed-radix code (first factor fastest) */
export interface ProductForm { factors: SelectionForm[]; counts: number[]; radices: number[] }
/** where a factor lies and the form wanted, on a `line` or (no line) on `size` elements; `form` defaults to 'intervals' */
export interface SelectionSpace { form?: 'rule' | 'intervals' | 'elements' | 'memberOf'; line?: SelectionLine; size?: number }

/** a level of one manifold as data: the cell complex of a grid's level (surface: from the fine complex and the grid's codes; a time line: closed form) */
export interface Level {
  ladder: 'vertices' | 'dyadic' | 'time'
  level: number; depth: number; slots: number
  codes: Int32Array
  samples: number; rate: number
  cells: number
  cellOf: Int32Array
  /** [2 E] row-major (tail, tip) */
  edges: Int32Array
  d0: SparseMatrixCOO
  star0: Float64Array
  star1: Float64Array
  crossing: SparseMatrixCOO
  /** [3 F] row-major */
  faces: Int32Array
  junctions: Float64Array
  d1: SparseMatrixCOO
  valid: boolean
  why: string
  heTwin: Int32Array
  heEdge: Int32Array
  /** each cell's neighbours and the edge to each, CSR: cell c's are adjacencyCells[adjacencyOffsets[c] .. adjacencyOffsets[c + 1]] */
  adjacencyOffsets: Float64Array
  adjacencyCells: Float64Array
  adjacencyEdges: Float64Array
  negativeConductances: number
  fineEuler: number
  euler: number
}
export interface LevelCoupling { kind: 'separable' | 'dispersion'; speed?: number; sense?: number }
export interface ProductLevel { space: Level; time: Level; coupling: LevelCoupling; cells: number }
/** a cell's address on one ladder */
export interface LevelAddress { level: number; code: number }
export type ReductionRule = 'sum' | 'mean' | 'max' | 'min'

/**
 * The module: the library's functions by their toolbox name, `<toolbox>.<function>` (`geometry.heat` calls `nxr::geometry::heat`). They take arrays and return
 * arrays; nothing is kept between calls. An old name (`createContext`, `solve`, `heat`, ...) is refused with an error naming the new one.
 */
export interface NxrCompute {
  version(): string

  'geometry.surfaceArrays'(vertices: Float64Array | number[], faces: Int32Array | number[], options?: SurfaceOptions): Surface

  'geometry.assembleManifoldOperators'(surface: Surface, variant?: MassMatrixVariant | ""): ManifoldOperators
  'geometry.assembleDECOperators'(surface: Surface): DECOperators
  'geometry.assembleConnectionLaplacian'(surface: Surface, options?: ConnectionLaplacianOptions): ConnectionLaplacianResult
  /** K phi = lambda M phi for K, M as COO sparse matrices (from `assembleManifoldOperators` or any other Laplacian). */
  'geometry.eigensolve'(K: SparseMatrixCOO, M: SparseMatrixCOO, options: EigenOptions): EigenResult
  /** a named operator's eigenproblem, assembled C++-side on the surface */
  'geometry.operatorEigensolve'(surface: Surface, opts: EigsOptions): EigsResult
  'geometry.normalize'(U: Float64Array, rows: number, cols: number, M: SparseMatrixCOO): Float64Array
  'geometry.removeDC'(eig: EigenResult): EigenResult
  'geometry.poisson'(K: SparseMatrixCOO, M: SparseMatrixCOO, sourceVerts: Ints, sourceValues: Floats): Float64Array
  'geometry.gradient'(surface: Surface, scalar: Float64Array): Float64Array
  'geometry.trivial'(surface: Surface, singVerts: Ints, singValues: Floats): DirectionFieldResult
  'geometry.operatorById'(id: string): Record<string, unknown>
  'geometry.fieldById'(id: string): Record<string, unknown>

  /** omega: a 1-form on the operator (intrinsic triangulation) mesh's edges */
  'spectral.rfft'(values: ArrayLike<number>, rows: number, cols: number, axis: 0 | 1): { re: Float64Array; im: Float64Array; rows: number; cols: number }
  'spectral.hodge'(surface: Surface, omega: Float64Array): HodgeResult
  'spectral.isoline'(surface: Surface, scalars: Float64Array, numLevels?: number, minVal?: number, maxVal?: number): SegmentsResult
  'spectral.streamline'(surface: Surface, faceField: Float64Array, numSeeds?: number, stepCoef?: number, maxSteps?: number): SegmentsResult
  'spectral.whitney'(surface: Surface, oneForm: Float64Array): Float64Array

  // the forms of the intrinsic complex: the complex and the modes are data made once (pass them on); every matrix is row-major, its columns the length over its rows
  'spectral.intrinsicComplex'(surface: Surface, star1Floor?: number): IntrinsicComplex
  /** a Hodge–Dirac solve's eigenvectors [(nV + nE + nF) x K] (rows vertices | edges | faces), eigenvalues [K] and kinds [K] (0 exact, 2 coexact) */
  'spectral.modesOf'(eigenvectors: Float64Array, eigenvalues: Float64Array, kind: Int32Array, nV: number, nE: number, nF: number): HodgeModes
  /** w [nE x m] -> its coefficients on the modes [K x m] */
  'spectral.projectOneForm'(complex: IntrinsicComplex, modes: HodgeModes, w: Float64Array): Float64Array
  /** coefficients [K x m] -> the 1-form [nE x m] */
  'spectral.synthesizeOneForm'(complex: IntrinsicComplex, modes: HodgeModes, coef: Float64Array): Float64Array
  /** coefficients [K x m] -> the gradient potential [nV x m] */
  'spectral.exactPotential'(modes: HodgeModes, coef: Float64Array): Float64Array
  /** coefficients [K x m] -> the rotational stream function [nV x m] */
  'spectral.coexactStream'(complex: IntrinsicComplex, modes: HodgeModes, coef: Float64Array): Float64Array
  /** w [nE x m] -> its star-1 energy gathered at the vertices [nV x m] */
  'spectral.vertexEnergy'(complex: IntrinsicComplex, w: Float64Array): Float64Array
  /** w [nE x m] -> tangent vectors [3 nV x m], rows (vertex, x | y | z) */
  'spectral.sharp'(complex: IntrinsicComplex, w: Float64Array): Float64Array
  'spectral.currentDipoles'(complex: IntrinsicComplex): { normal: SparseMatrixCOO; tangential: SparseMatrixCOO }

  'geometry.curvatures'(surface: Surface): CurvatureResult
  /** Boundary First Flattening: throws on closed meshes */
  'geometry.bff'(surface: Surface): Float64Array
  'geometry.frames'(surface: Surface): FaceFrames
  'geometry.vertexFrames'(surface: Surface): FaceFrames
  'geometry.normals'(surface: Surface, type?: NormalType): Float64Array
  /** a vertex array gives one distance field; an Array of vertex arrays (the batch form, one factorization) gives an Array of them */
  'geometry.heat'(surface: Surface, sources: Ints, options?: { tCoef?: number; mesh?: 'intrinsic' | 'input' }): Float64Array
  'geometry.heat'(surface: Surface, sources: Ints[], options?: { tCoef?: number; mesh?: 'intrinsic' | 'input' }): Float64Array[]
  'geometry.tracePath'(surface: Surface, vStart: number, vEnd: number): PolylineResult & { vertices: Int32Array; weights: Float64Array; length: number }
  'geometry.exactDistance'(surface: Surface, vStart: number, vEnd: number): number
  /** exact distance [nV] and log map [2 nV, row-major] from a vertex (index) or a face point (barycentrics in the face's vertex order) to every vertex */
  'geometry.exactFromPoint'(surface: Surface, source: number | { face: number; bary: ArrayLike<number> }): { distance: Float64Array; log: Float64Array }
  'geometry.parallel'(surface: Surface, sourceVerts: Ints, sourceVectors: Floats, tCoef?: number): Float64Array
  'geometry.parallel'(surface: Surface, sourceVerts: Ints[], sourceVectors: Floats[], tCoef?: number): Float64Array[]
  'geometry.extendScalar'(surface: Surface, sourceVerts: Ints, sourceValues: Floats, tCoef?: number): Float64Array
  'geometry.logMap'(surface: Surface, sourceVertex: number, strategy?: LogMapStrategy, tCoef?: number): LogMapResult
  'geometry.logMap'(surface: Surface, sourceVertices: Ints, strategy?: LogMapStrategy, tCoef?: number): LogMapResult[]
  'geometry.findCenter'(surface: Surface, sourceVerts: Ints, p?: number, tCoef?: number): Float64Array
  'geometry.signedHeat'(surface: Surface, curve: Ints, isLoop?: boolean, levelSet?: SignedHeatLevelSet, tCoef?: number): Float64Array
  'geometry.signedHeat'(surface: Surface, curves: Ints[], isLoop?: boolean, levelSet?: SignedHeatLevelSet, tCoef?: number): Float64Array[]
  'geometry.smoothFace'(surface: Surface, nSym?: number, alignToCurvature?: boolean): Float64Array
  'geometry.smoothVertex'(surface: Surface, nSym?: number, alignToCurvature?: boolean): SmoothVertexFieldResult
  'geometry.delta'(nV: number, sourceVerts: Ints, sourceValues: Floats): Float64Array
  /** M: the mass (COO); eig: M-orthonormal modes (an eigensolve with normalize); u0: [nV] */
  'geometry.heatDiffusion'(M: SparseMatrixCOO, eig: EigenResult, u0: Float64Array, timesteps: Floats, alpha?: number): TimeSeriesField
  'geometry.dampedWave'(eig: EigenResult, modeIndices: Ints, amplitudes: Floats, dampings: Floats, phases: Floats, timesteps: Floats): TimeSeriesField
  'geometry.randomDecomposed1Form'(surface: Surface, alphaStrength: number, betaStrength: number, gammaStrength: number, seed?: number): Float64Array

  // ── the operations library (read only) ──
  /** every declared operation, in the library's order */
  'operators.operationLibrary'(): OperationDeclaration[]
  /** the declaration with this library id (L-...), or null */
  'operators.findOperation'(id: string): OperationDeclaration | null
  /** the library's table (CSV) written from the declarations */
  'operators.libraryTable'(): string
  /** the operations a query finds, best first; every filter given must hold, an empty end part matches any */
  'operators.searchOperations'(query: { words?: string | string[]; from?: Partial<OperationEnd>; to?: Partial<OperationEnd>; linear?: boolean;
    engine?: string; lacksEngine?: string; layer?: number; toolbox?: string }): OperationDeclaration[]
  /** one row an operation: which engines realise it, and whether an engine runs it from a description */
  'operators.operationCoverage'(): { id: string; name: string; toolbox: string; namedForm: boolean; engines: string[] }[]

  // ── the selection system and the levels of one manifold ──
  // making (a lookup is a list of { code, name, color })
  /** one element */
  'select.point'(center: number, code?: number | null): Selection
  /** bounds [start, stop) per axis: extents are [axis, start, stop] (or { axis, start, stop }); on a product manifold one extent per factor is a box; an instant is start == stop */
  'select.span'(extents: Array<[number, number, number] | SelectionExtent>, unit?: string, code?: number | null): Selection
  /** an irregular member by [axis, centre, extent]: the span [centre - extent / 2, centre + extent / 2) */
  'select.spanAbout'(about: Array<[number, number, number] | SelectionAbout>, unit?: string, code?: number | null): Selection
  /** a span's description by centre and extent (the inverse of spanAbout) */
  'select.aboutOf'(span: Selection): SelectionAbout[]
  /** a centre element and a radius >= 0 under the manifold's metric (resolve it with resolveDistances) */
  'select.distance'(center: number, radius: number, unit: string, code?: number | null): Selection
  /** an explicit list of elements (sorted, each once) */
  'select.indices'(elements: Ints, code?: number | null): Selection
  /** a set whose members are the given selections, labelled through `lookup` */
  'select.setOf'(members: Selection[], lookup?: LookupEntry[] | null): Selection
  /** a set of spans on a line (events, bursts, bad segments), in time order, irregular; `codes` are the members' labels (a negative code: none) */
  'select.setOfSpans'(start: Floats, stop: Floats, unit: string, codes?: Floats | null, lookup?: LookupEntry[] | null): Selection
  /** `count` spans of `width` on a line, a new one every `hop` from `origin`: a grid when hop >= width */
  'select.tiled'(origin: number, width: number, hop: number, count: number, unit: string): Selection
  /** the grid of a manifold of `size` elements: every element its own member */
  'select.elementsGrid'(size: number): Selection
  /** an irregular set per element by member number (-1: none), each member's label in `memberCodes` (none: member i is labelled i) */
  'select.setOfMembers'(memberOf: Ints, memberCodes?: Floats | null, lookup?: LookupEntry[] | null): Selection
  /** an irregular set per element from a label per element (-1: none): one member for each distinct label, numbered in ascending label order */
  'select.fromLabels'(elementLabels: Ints, lookup?: LookupEntry[] | null): Selection
  /** a dyadic grid from the tile code of every element at level `depth` (h 2^depth + t; -1: none) and its levels' descriptions */
  'select.dyadicGrid'(codes: Ints, depth: number, slots: number, levels?: Selection[]): Selection
  /** the product of two or more sets, each on its own manifold, coded mixed radix with the first factor fastest */
  'grid.product'(factors: Selection[]): Selection
  /** the joint partition: a product whose first factor's radix is the next power of two, so a code is (rest << bits) | frame */
  'select.joint'(factors: Selection[]): Selection
  /** a grid with levels: the level labelled `k` as a grid of its own */
  'select.level'(grid: Selection, k: number): Selection

  // reading
  /** how many members a set has (empty ones included); 1 for a selection that is not a set */
  'select.count'(selection: Selection): number
  'select.isGrid'(selection: Selection): boolean
  /** why `selection` cannot be a factor of a product, or null */
  'select.factorRefusal'(selection: Selection): string | null
  /** why a level roll-up is refused (only a grid rolls up), or null; for a product `factor` names the factor rolled (-1: the whole product) */
  'select.rollupRefusal'(selection: Selection, factor?: number): string | null
  /** the code of the member that holds product member `code` once factor `factor` is rolled up by `shift` */
  'select.coarserCode'(product: Selection, code: number, factor: number, shift: number): number
  /** the product's radices with factor `factor` rolled up by `shift` */
  'select.rolledRadices'(product: Selection, factor: number, shift: number): number[]
  'select.hasLevels'(selection: Selection): boolean
  /** the ordinal of the level labelled `k` of a grid with levels */
  'select.levelOrdinal'(grid: Selection, k: number): number
  /** the code of one member per factor, first factor fastest: c0 + n0 (c1 + n1 (..)); -1 when any factor's member is -1 */
  'select.productCode'(radices: ArrayLike<number>, codes: ArrayLike<number>): number
  /** the member of each factor that a product code names (the inverse of productCode) */
  'select.productCodes'(radices: ArrayLike<number>, code: number): number[]
  /** a product's member k: the factors' labels (null for a grid's member) */
  'select.factorLabels'(product: Selection, k: number): Array<number | null>
  /** member k of a set given by members or a rule */
  'select.member'(selection: Selection, k: number): Selection
  /** a set of spans on a line: the members holding `value` */
  'select.membersAt'(selection: Selection, value: number): number[]
  /** a set per element: the member number of `element` (-1: none); a dyadic grid at level ordinal `level` (-1: its own depth) */
  'select.memberAt'(selection: Selection, element: number, level?: number): number
  /** an irregular set per element: the label of the member holding `element`, or null */
  'select.labelAt'(selection: Selection, element: number): number | null
  'select.memberLabel'(selection: Selection, member: number): number | null
  'select.membersWithLabel'(selection: Selection, label: number): number[]
  /** one member of a set per element as an `indices` selection carrying its label */
  'select.memberIndices'(selection: Selection, member: number): Selection
  /** are the members of a set disjoint (no element in two)? */
  'select.disjoint'(selection: Selection): boolean

  // resolving
  /** the closed form of a tiling whose origin, width and hop are whole points of `line` */
  'select.resolveRule'(selection: Selection, line: SelectionLine): RuleForm
  /** per member, its [start, stop) point intervals on `line` */
  'select.resolveIntervals'(selection: Selection, line: SelectionLine): IntervalsForm
  /** per member, its sorted elements on a manifold of `size` elements */
  'select.resolveElements'(selection: Selection, size: number): ElementsForm
  /** the member number of each element (-1: none): `on` is a line (the points of a line) or a number (the elements of a manifold); members that share an element are refused */
  'select.resolveMemberOf'(selection: Selection, on: SelectionLine | number): MemberOfForm
  /** a product of grids resolved, each factor in its space's form (one space per factor, in order) */
  'select.resolveProduct'(product: Selection, spaces: SelectionSpace[]): ProductForm
  /** a box (a span with one extent per axis) on the lines of a product manifold: one interval per axis */
  'select.resolveBox'(span: Selection, axes: SelectionLine[]): ProductForm
  /** distance selections resolved to the vertices they hold (geodesic distance by the heat method) on the surface (vertices [n x 3], faces [m x 3] row-major) */
  'select.resolveDistances'(distances: Selection[], vertices: Floats, faces: Ints): Selection[]

  // combining (the complement is differenceOf the whole manifold and the selection)
  'select.unionOf'(a: Selection, b: Selection): Selection
  'select.intersectionOf'(a: Selection, b: Selection): Selection
  'select.differenceOf'(a: Selection, b: Selection): Selection

  // the independence of an atom
  /** how many independent values an atom's gains give: the sum of (g / max |g|)^2 over every entry */
  'select.independentCount'(gains: Floats): number
  /** the finest level of a grid of `depth` levels whose cells are still independent: round(log2 of the independent count), clipped to [0, depth] */
  'select.independentLevel'(gains: Floats, depth: number): number

  // the levels of one manifold (d0, d1: the sparse matrices of operators.assembleDECOperators; d1 may be left out)
  /** the level of a surface's own vertices */
  'select.kVertexLevel': number
  /** the quotient of a fine complex by a vertex partition (`cellOf` [V], -1: none) into `cells` cells */
  'select.levelComplex'(d0: SparseMatrixCOO, star0: Floats, star1: Floats, cellOf: Ints, cells: number, d1?: SparseMatrixCOO | null): Level
  /** the fine complex as a level; with a dyadic grid's `codes` its vertices' parents are the grid's finest tiles */
  'select.vertexLevel'(d0: SparseMatrixCOO, star0: Floats, star1: Floats, d1?: SparseMatrixCOO | null, codes?: Ints | null, depth?: number, slots?: number): Level
  /** level `level` (0 .. depth) of the dyadic grid whose codes at `depth` are `codes` */
  'select.dyadicLevel'(d0: SparseMatrixCOO, star0: Floats, star1: Floats, codes: Ints, depth: number, slots: number, level: number, d1?: SparseMatrixCOO | null): Level
  /** level k of a time line of `samples` samples at `rate` Hz: tiles of 2^k samples from the first (closed form) */
  'select.lineLevel'(samples: number, rate: number, k: number): Level
  /** the product of a surface level and a time level, separable */
  'select.productLevel'(space: Level, time: Level, coupling?: LevelCoupling | null): ProductLevel
  /** the time level k (tiles of 2^k samples) a band sets */
  'select.timeLevelOfBand'(lowHz: number, highHz: number, sampleRate: number, cycles?: number, maxLevel?: number | null): number
  /** the dyadic grid of a mesh: codes (h 2^depth + t per vertex), depth, finest, slots, diameter per level */
  'select.subjectTree'(vertices: Floats, faces: Ints, depth?: number): { codes: Int32Array; depth: number; finest: number; slots: number; diameter: Float64Array }
  'select.neighbours'(level: Level, cell: number): number[]
  'select.incidentEdges'(level: Level, cell: number): number[]
  'select.outgoing'(level: Level, cell: number): number[]
  'select.twin'(level: Level, halfedge: number): number
  'select.next'(level: Level, halfedge: number): number
  'select.tail'(level: Level, halfedge: number): number
  'select.tip'(level: Level, halfedge: number): number
  /** the cell one level coarser holding `cell`, or null at the coarsest */
  'select.parent'(level: Level, cell: number): LevelAddress | null
  /** the cells one level finer that `cell` holds */
  'select.children'(level: Level, cell: number): { level: number; codes: number[] }
  /** a cell's area (a surface) or duration (a line) */
  'select.area'(level: Level, cell: number): number
  'select.crossingEdge'(level: Level, edge: number): number
  'select.laplacian'(level: Level): SparseMatrixCOO
  /** each cell of `from` its cell in `to` (a coarser level of the same grid or line) */
  'select.cellMap'(from: Level, to: Level): Float64Array
  'select.reductionOperator'(from: Level, to: Level, rule: 'sum' | 'mean'): SparseMatrixCOO
  'select.expansionOperator'(coarse: Level, fine: Level, rule: 'sum' | 'mean'): SparseMatrixCOO
  /** values row-major [rows x from.cells] reduced to `to` by `rule`: row-major [rows x to.cells] */
  'select.reduce'(from: Level, to: Level, rule: ReductionRule, values: Floats): Float64Array
  'select.jointCode'(product: ProductLevel, space: number, time: number): number
  'select.jointAddress'(product: ProductLevel, code: number): { space: LevelAddress | null; time: LevelAddress | null }
  'select.productNeighbours'(product: ProductLevel, code: number): number[]
  'select.productOperators'(product: ProductLevel): { d0: SparseMatrixCOO; star0: Float64Array; star1: Float64Array }

  /** Six-group nested namespace `nxr.manifold.*` over the surface data (made once). */
  createManifoldContext(
    vertices: Float64Array | number[],
    faces:    Int32Array  | number[],
    options?: SurfaceOptions,
  ): ManifoldContext
  /** Functional form of the six-group namespace. Each leaf takes a
   *  ManifoldContext as its first argument. Identical behaviour to the
   *  per-context methods. */
  nxr: {
    manifold: ManifoldFunctional
  }
}

/* ---------------------------------------------------------------------- */
/*           Six-group nested namespace `nxr.manifold.*` types            */
/* ---------------------------------------------------------------------- */

/** Solver entry points — Poisson, heat diffusion, eigenmodes, Hodge. */
export interface SolveGroup {
  poisson(
    sourceVerts:  Int32Array  | number[],
    sourceValues: Float64Array | number[],
  ): Float64Array
  /** Heat diffusion over the given timesteps; consolidates the legacy
   *  `heatDiffusion` entry point. */
  heat(
    sources:      Int32Array  | number[],
    sourceValues: Float64Array | number[],
    timesteps:    Float64Array | number[],
    alpha?: number,
  ): TimeSeriesField
  /** sigma omitted/NaN = the shift ladder (Node: always the ladder); an explicit sigma is a fixed shift (wasm). */
  eigen(k: number, sigma?: number): EigenResult
  /** Provisional placement — Hodge–Helmholtz decomposition may be
   *  reclassified to `operator.hodgeDecomp` in a future round. */
  hodge(omega: Float64Array): HodgeResult
}

/** DEC and mesh operators as individual sparse matrices. The first call
 *  to any DEC piece triggers a single bulk assembly internally; the same
 *  applies to mass / stiffness / laplacian. */
export interface OperatorGroup {
  d0():           SparseMatrixCOO
  d1():           SparseMatrixCOO
  star0():        SparseMatrixCOO
  star1():        SparseMatrixCOO
  star2():        SparseMatrixCOO
  star1Inverse(): SparseMatrixCOO
  mass():         SparseMatrixCOO
  stiffness():    SparseMatrixCOO
  /** Cotangent Laplacian — same matrix as `stiffness()`. */
  laplacian():    SparseMatrixCOO
  /** Connection Laplacian on the chosen domain. Drives smoothest n-RoSy
   *  direction fields, parallel-transport energies, and tangent-bundle
   *  eigendecompositions. Result-level cached by all four options. */
  connectionLaplacian(options?: ConnectionLaplacianOptions): ConnectionLaplacianResult
  /** Drop the cached DEC and mesh operator results so the next access
   *  re-runs `assembleDECOperators` / `assembleManifoldOperators`. */
  invalidateCache(): void
}

/** Geometric selections. Most are round-1 placeholders. */
export interface QueryGroup {
  vertex(v: number): { vertexIndex: number }
  /** TODO (round-1 stub) — flip-out geodesic between two vertices. */
  line(v1: number, v2: number):    { method: 'todo'; name: string }
  /** TODO (round-1 stub) — isoline of geodesic distance at radius r. */
  circle(v: number, r: number):    { method: 'todo'; name: string }
  /** TODO (round-1 stub) — vertex set within geodesic radius r. */
  region(v: number, r: number):    { method: 'todo'; name: string }
  /** Single-level isoline of a per-vertex scalar field. */
  isoline(field: Float64Array | number[], level: number): SegmentsResult
  /** Karcher mean of source vertices (vector-heat findCenter). */
  center(sourceVerts: Int32Array | number[], p?: number): Float64Array
}

/** `measure.distance` is callable (heat-method geodesic) AND carries a
 *  `.signed` sub-leaf for the signed heat distance from a curve. */
export interface DistanceFn {
  (sourceVerts: Int32Array | number[]): Float64Array
  signed(
    curveVerts: Int32Array | number[],
    isLoop?:    boolean,
    levelSet?:  SignedHeatLevelSet,
  ): Float64Array
}

export interface MeasureGroup {
  distance: DistanceFn
  /** TODO (round-1 stub) — area of a region selection. */
  area(region: unknown):                    { method: 'todo'; name: string }
  /** TODO (round-1 stub) — average a scalar field over a region. */
  density(region: unknown, field: unknown): { method: 'todo'; name: string }
  curvature():                              CurvatureResult
  normal(type?: NormalType):                Float64Array
  frame():                                  FaceFrames
}

export interface UvGroup {
  /** Boundary First Flattening — throws on closed meshes. */
  bff(): Float64Array
  logMap(sourceVertex: number, strategy?: LogMapStrategy): LogMapResult
}

export interface InterpolateGroup {
  transport(
    sourceVerts:   Int32Array  | number[],
    sourceVectors: Float64Array | number[],
  ): Float64Array
  extend(
    sourceVerts:  Int32Array  | number[],
    sourceValues: Float64Array | number[],
  ): Float64Array
  trivial(
    singVerts:  Int32Array  | number[],
    singValues: Float64Array | number[],
  ): DirectionFieldResult
  smoothFace(nSym?: number, alignToCurvature?: boolean): Float64Array
  smoothVertex(nSym?: number, alignToCurvature?: boolean): SmoothVertexFieldResult
}

/** The context of the six-group nested namespace: a plain JS value holding the
 *  surface data (`surface`). It owns no WASM memory; nothing is kept between calls. */
export interface ManifoldContext {
  nV(): number
  nE(): number
  nF(): number

  solve:       SolveGroup
  operator:    OperatorGroup
  query:       QueryGroup
  measure:     MeasureGroup
  uv:          UvGroup
  interpolate: InterpolateGroup

  /** The surface data (`geometry.surfaceArrays`): pass it to any flat function. */
  surface: Surface
  /** Nothing to free (the surface is a JS value); kept for API compatibility. */
  dispose(): void
}

/** Functional form of the six-group namespace. Each leaf takes the
 *  ManifoldContext as its first argument and forwards to the matching
 *  per-context method. */
export interface ManifoldFunctional {
  solve: {
    poisson(mctx: ManifoldContext, sourceVerts: Int32Array | number[], sourceValues: Float64Array | number[]): Float64Array
    heat(
      mctx: ManifoldContext,
      sources: Int32Array | number[],
      sourceValues: Float64Array | number[],
      timesteps: Float64Array | number[],
      alpha?: number,
    ): TimeSeriesField
    eigen(mctx: ManifoldContext, k: number, sigma?: number): EigenResult
    hodge(mctx: ManifoldContext, omega: Float64Array): HodgeResult
  }
  operator: {
    d0(mctx: ManifoldContext):           SparseMatrixCOO
    d1(mctx: ManifoldContext):           SparseMatrixCOO
    star0(mctx: ManifoldContext):        SparseMatrixCOO
    star1(mctx: ManifoldContext):        SparseMatrixCOO
    star2(mctx: ManifoldContext):        SparseMatrixCOO
    star1Inverse(mctx: ManifoldContext): SparseMatrixCOO
    mass(mctx: ManifoldContext):         SparseMatrixCOO
    stiffness(mctx: ManifoldContext):    SparseMatrixCOO
    laplacian(mctx: ManifoldContext):    SparseMatrixCOO
    connectionLaplacian(
      mctx:    ManifoldContext,
      options?: ConnectionLaplacianOptions,
    ): ConnectionLaplacianResult
  }
  query: {
    vertex(mctx: ManifoldContext, v: number):                    { vertexIndex: number }
    line(mctx: ManifoldContext, v1: number, v2: number):         { method: 'todo'; name: string }
    circle(mctx: ManifoldContext, v: number, r: number):         { method: 'todo'; name: string }
    region(mctx: ManifoldContext, v: number, r: number):         { method: 'todo'; name: string }
    isoline(mctx: ManifoldContext, field: Float64Array | number[], level: number): SegmentsResult
    center(mctx: ManifoldContext, sourceVerts: Int32Array | number[], p?: number): Float64Array
  }
  measure: {
    distance: {
      (mctx: ManifoldContext, sourceVerts: Int32Array | number[]): Float64Array
      signed(
        mctx: ManifoldContext,
        curveVerts: Int32Array | number[],
        isLoop?: boolean,
        levelSet?: SignedHeatLevelSet,
      ): Float64Array
    }
    area(mctx: ManifoldContext, region: unknown):                    { method: 'todo'; name: string }
    density(mctx: ManifoldContext, region: unknown, field: unknown): { method: 'todo'; name: string }
    curvature(mctx: ManifoldContext):                                CurvatureResult
    normal(mctx: ManifoldContext, type?: NormalType):                Float64Array
    frame(mctx: ManifoldContext):                                    FaceFrames
  }
  uv: {
    bff(mctx: ManifoldContext): Float64Array
    logMap(mctx: ManifoldContext, sourceVertex: number, strategy?: LogMapStrategy): LogMapResult
  }
  interpolate: {
    transport(
      mctx: ManifoldContext,
      sourceVerts: Int32Array | number[],
      sourceVectors: Float64Array | number[],
    ): Float64Array
    extend(
      mctx: ManifoldContext,
      sourceVerts: Int32Array | number[],
      sourceValues: Float64Array | number[],
    ): Float64Array
    trivial(
      mctx: ManifoldContext,
      singVerts: Int32Array | number[],
      singValues: Float64Array | number[],
    ): DirectionFieldResult
    smoothFace(mctx: ManifoldContext, nSym?: number, alignToCurvature?: boolean): Float64Array
    smoothVertex(mctx: ManifoldContext, nSym?: number, alignToCurvature?: boolean): SmoothVertexFieldResult
  }
}

export interface InitOptions {
  /** Custom locator for nxr_compute.wasm. */
  locateFile?: (filename: string) => string
}

/**
 * Load the nxr-compute WASM module. Idempotent. The promise resolves to a
 * NxrCompute object exposing the public API.
 */
export function initNxrCompute(options?: InitOptions): Promise<NxrCompute>

export default initNxrCompute
