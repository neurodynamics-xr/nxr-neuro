/**
 * THE DESCRIPTIONS of the objects a chart draws: a manifold, a field on it, a selection of its cells, an operator between manifolds.
 *
 * A host sends each object's description once, in these attribute names (the names a core of manifolds, fields, selections and operators
 * uses for them), and the chart builds its placements and field sources from it (`placementOf`). Nothing between the store and the drawing learns
 * a count, a shape, a kind or a number type from an array: they are here. This module is types and their check only; it imports no core.
 */
import type { FieldElem } from '../field/source'

export type ManifoldKind = 'points' | 'line' | 'surface' | 'volume' | 'product' | 'graph'

/** cells of one degree (0 vertices, 1 edges, 2 faces, 3 volumes), primal or dual, and how many */
export interface CellCount { degree: number; dual: boolean; n: number }

export interface CoordinateSystem { name: string; unit: string; axes?: string[] }

export interface ManifoldDescription {
  id: string
  name: string
  kind: ManifoldKind
  /** its top degree: 0 points, 1 a line, 2 a surface, 3 a volume */
  rank: number
  cells: CellCount[]
  coordinate_system: CoordinateSystem | null
  unit: string
  /** a line: what it is along (time, frequency …), the coordinate of its first sample and the step between samples */
  dimension?: string
  origin?: number
  spacing?: number
  /** a volume: counts per axis as stored (row-major, the last axis fastest), the axes' names, and voxel (i, j, k) -> millimetres (4 x 4, row-major) */
  shape?: number[]
  axes?: string[]
  voxel_to_mm?: number[][]
  /** a product: its factors, in order (the first fastest in its fields' values) */
  factors?: ManifoldDescription[]
}

export interface FieldDescription {
  id: string
  name: string
  /** the id of the manifold it lies on */
  manifold: string
  /** the degree of the cells it has a value on, and whether they are the dual cells */
  degree: number
  dual: boolean
  value_type: string
  n_components: number
  unit: string
  number_system: 'real' | 'complex'
  /** samples a second along its time line (a product with a time line), else null */
  rate: number | null
  /** each array's dtype and shape, as stored */
  arrays: Record<string, { dtype: string; shape: number[] }>
}

export interface SelectionDescription {
  id: string
  name: string
  manifold: string
  kind: 'cells' | 'labelling' | 'spans'
  rank: number
  n_members: number
  names?: string[]
}

export interface OperatorDescription {
  id: string
  form: string
  library_id: string | null
  in: { manifold: string; degree: number; dual: boolean }
  out: { manifold: string; degree: number; dual: boolean }
  linear: boolean
}

export type Description = ManifoldDescription | FieldDescription | SelectionDescription | OperatorDescription

const KINDS: readonly ManifoldKind[] = ['points', 'line', 'surface', 'volume', 'product', 'graph']

const fail = (what: string, why: string): never => { throw new Error(`description of ${what}: ${why}`) }
const isNumber = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x)

/** Check a manifold's description: what a placement is built from must be there. Throws, naming the object and the missing attribute. */
export function checkManifold(d: ManifoldDescription): ManifoldDescription {
  const what = `manifold ${d?.name ?? d?.id ?? '?'}`
  if (typeof d?.id !== 'string' || !d.id) fail(what, 'no id')
  if (!KINDS.includes(d.kind)) fail(what, `kind ${String(d.kind)} is not one of ${KINDS.join(', ')}`)
  if (!Number.isInteger(d.rank)) fail(what, 'no rank')
  if (!Array.isArray(d.cells)) fail(what, 'no cells')
  for (const c of d.cells) if (!Number.isInteger(c.degree) || typeof c.dual !== 'boolean' || !Number.isInteger(c.n) || c.n < 0) fail(what, `cells ${JSON.stringify(c)} are not {degree, dual, n}`)
  if (d.kind === 'line') {
    if (!isNumber(d.origin) || !isNumber(d.spacing) || !(d.spacing !== 0)) fail(what, 'a line states its origin and a non-zero spacing')
    if (!Number.isInteger(cellCount(d, 0))) fail(what, 'a line states its count of vertices')
  }
  if (d.kind === 'volume') {
    if (!Array.isArray(d.shape) || d.shape.length !== 3 || d.shape.some((n) => !Number.isInteger(n) || n < 1)) fail(what, 'a volume states its shape [ni, nj, nk]')
    // a stored volume may state none: it is placed by a transition into a frame (latticeToWorld with the transition), never by a guess
    if (d.voxel_to_mm != null && (!Array.isArray(d.voxel_to_mm) || d.voxel_to_mm.length !== 4 || d.voxel_to_mm.some((r) => !Array.isArray(r) || r.length !== 4 || !r.every(isNumber))))
      fail(what, 'a volume states voxel_to_mm, 4 x 4 row-major')
  }
  if (d.kind === 'product') {
    if (!Array.isArray(d.factors) || d.factors.length < 2) fail(what, 'a product states its factors')
    d.factors!.forEach(checkManifold)
  }
  return d
}

export function checkField(d: FieldDescription): FieldDescription {
  const what = `field ${d?.name ?? d?.id ?? '?'}`
  if (typeof d?.id !== 'string' || !d.id) fail(what, 'no id')
  if (typeof d.manifold !== 'string' || !d.manifold) fail(what, 'no manifold')
  if (!Number.isInteger(d.degree) || typeof d.dual !== 'boolean') fail(what, 'no degree and dual')
  if (!Number.isInteger(d.n_components) || d.n_components < 1) fail(what, 'no n_components')
  if (d.number_system !== 'real' && d.number_system !== 'complex') fail(what, `number_system ${String(d.number_system)} is not real or complex`)
  return d
}

/** How many cells of `degree` (primal unless `dual`) a manifold has, from its description; undefined when it does not state them. A volume's voxels are
 *  the product of its shape; a product's vertices the product of its factors'. */
export function cellCount(d: ManifoldDescription, degree: number, dual = false): number | undefined {
  if (d.kind === 'volume' && degree === 0 && !dual && d.shape) return d.shape.reduce((a, b) => a * b, 1)
  if (d.kind === 'product' && degree === 0 && !dual && d.factors) {
    const each = d.factors.map((f) => cellCount(f, 0))
    return each.every((n) => n !== undefined) ? each.reduce((a, b) => a! * b!, 1) : undefined
  }
  return d.cells.find((c) => c.degree === degree && c.dual === dual)?.n
}

/** A field's element on the device, from its attributes: one number a cell, or 2, 3, 4 (a complex scalar is 2). Never learned from its array. */
export function fieldElem(d: Pick<FieldDescription, 'n_components' | 'number_system'>): FieldElem {
  const n = d.n_components * (d.number_system === 'complex' ? 2 : 1)
  const elem = ({ 1: 'float', 2: 'vec2', 3: 'vec3', 4: 'vec4' } as const)[n as 1 | 2 | 3 | 4]
  if (!elem) throw new Error(`a field of ${d.n_components} ${d.number_system} components has no element on the device (1 to 4 numbers a cell)`)
  return elem
}
