/**
 * WHAT A DRAWABLE NEEDS ON THE GPU, built from a core Manifold, from its attributes and arrays only.
 *
 * A Manifold says what it is (`kind`, `n_vertices`, `cells(rank)`, a line's `origin` and `spacing`, a volume's `shape` and `voxel_to_mm`) and holds its
 * arrays by name (`positions` [n x 3] and `faces` [m x 3] of a surface, `positions` of points). Nothing here learns a kind, a count or a shape from an
 * array's length: an array that disagrees with the attributes is refused, naming both. This module is the one place a Manifold becomes a `Placement`
 * (where each address sits, as a TSL node) and the one conversion of a volume's placement (`latticeToWorld`).
 */
import { BufferAttribute, BufferGeometry } from 'three/webgpu'
import type { Field, Manifold, NxrArray, Selection } from './core'
import type { FieldElem } from '../field/source'
import { gridPlacement, type GridPlacement } from '../placement/gridPlacement'
import { linePlacement, type LinePlacement } from '../placement/linePlacement'
import { meshPlacement, vertexNormals, type MeshPlacement } from '../placement/meshPlacement'
import { pointsPlacement, type PointsPlacement } from '../placement/pointsPlacement'
import { planePlacement, type PlanePlacement } from '../placement/planePlacement'

/** A product's factors in order (a series is points x line), each already a placement. */
export interface ProductPlacement { readonly kind: 'product'; readonly factors: readonly AnyPlacement[] }
export type AnyPlacement = PointsPlacement | LinePlacement | MeshPlacement | GridPlacement | PlanePlacement | ProductPlacement

/** What the page may hand beside a manifold: a product's factors as objects (the manifold itself holds only their ids). */
export interface PlacementOptions { factors?: readonly Manifold[] }

type Held = { properties?(): Record<string, unknown>; row?: Record<string, unknown> } & Record<string, unknown>

/** One attribute of a core object: from its properties, else its row, else the object's own generated property. Undefined when none states it. */
export function attribute(object: unknown, name: string): unknown {
  const o = object as Held
  const p = typeof o.properties === 'function' ? o.properties() : undefined
  return p?.[name] ?? o.row?.[name] ?? o[name] ?? undefined
}

type AnyTyped = ArrayLike<number | bigint>

/** An array handed back as float32, for the GPU (float64 narrows; complex is refused by the caller). */
export function toFloat32(a: AnyTyped): Float32Array {
  if (a instanceof Float32Array) return a
  const out = new Float32Array(a.length)
  for (let i = 0; i < a.length; i++) out[i] = Number(a[i])
  return out
}
/** An index array as uint32 (int32, or int64 as BigInt64Array). */
export function toIndex(a: AnyTyped): Uint32Array {
  if (a instanceof Uint32Array) return a
  const out = new Uint32Array(a.length)
  for (let i = 0; i < a.length; i++) out[i] = Number(a[i])
  return out
}

/** the kind of a manifold, as its row states it ('points', 'line', 'surface', 'volume', 'product', ...) */
export function kindOf(m: Manifold): string {
  const k = attribute(m, 'kind') ?? attribute(m, 'type')
  if (typeof k !== 'string') throw new Error(`manifold ${m.name}: states no kind`)
  return k
}

/** how many cells of `rank` a manifold has, from its attributes (null: not recorded) */
export function cellsOf(m: Manifold, rank: number): number | null {
  const n = typeof m.cells === 'function' ? m.cells(rank) : null
  return n ?? (rank === 0 ? (attribute(m, 'n_vertices') as number | undefined) ?? null : null)
}

/**
 * THE ONE CONVERSION of a volume's placement. The lattice is stored row-major, shape [ni, nj, nk], the last axis (k) fastest, and `voxel_to_mm`
 * (row-major 4 x 4) takes a voxel's index (i, j, k) to millimetres. A grid placement is first-axis-fastest, so its (x, y, z) are (k, j, i): the
 * placement has nx = nk, ny = nj, nz = ni, a voxel's centre at its index (each axis from -1/2 to n - 1/2), and its transform is `voxel_to_mm` with the
 * columns of i and k exchanged. Nothing else converts a volume's placement.
 */
export function latticeToWorld(shape: readonly number[], voxelToMm: readonly (readonly number[])[]): GridPlacement {
  if (shape.length !== 3) throw new Error(`latticeToWorld: a volume's shape [ni, nj, nk], got [${shape.join(', ')}]`)
  if (voxelToMm.length !== 4 || voxelToMm.some((r) => r.length !== 4)) throw new Error('latticeToWorld: voxel_to_mm is 4 x 4, row-major')
  const [ni, nj, nk] = shape as [number, number, number]
  const toWorld = voxelToMm.flatMap((r) => [r[2]!, r[1]!, r[0]!, r[3]!])
  return gridPlacement({ nx: nk, ny: nj, nz: ni, x: [-0.5, nk - 0.5], y: [-0.5, nj - 0.5], z: [-0.5, ni - 0.5], toWorld })
}

/** a volume's voxel_to_mm as 4 rows (the core gives rows; 16 numbers row-major are accepted) */
function transformRows(v: unknown, name: string): number[][] {
  if (!Array.isArray(v) && !ArrayBuffer.isView(v)) throw new Error(`volume ${name} states no voxel_to_mm; a volume is placed by its transition, never by a guess`)
  const flat = Array.from(v as ArrayLike<unknown>)
  if (flat.length === 16 && flat.every((x) => typeof x === 'number')) return [0, 1, 2, 3].map((r) => (flat as number[]).slice(4 * r, 4 * r + 4))
  return flat.map((r) => Array.from(r as ArrayLike<number>))
}

const shapeIs = (shape: number[], columns: number) => shape.length === 2 && shape[1] === columns

/** arrays read before a drawing (`readArrays`): a face that reads a folder asynchronously (the browser module over a granted folder) refuses the
 *  synchronous `array`, so drawAsync reads with `array_io` first and every reader here finds the array it read */
const readBefore = new WeakMap<object, Map<string, unknown>>()
/** an object's array: the one read before the drawing, else the object's synchronous `array` */
export function arrayOf(object: { array(name: string): unknown }, name: string): unknown {
  return readBefore.get(object)?.get(name) ?? object.array(name)
}
/** an array read before the drawing, or undefined */
export function arrayReadBefore(object: object, name: string): unknown { return readBefore.get(object)?.get(name) }
/** read the named arrays of an object through its `array_io` when it has one (a no-op otherwise), for arrayOf to find */
export async function readArrays(object: unknown, names: string[]): Promise<void> {
  const o = object as { array_io?: (name: string) => Promise<unknown>; array_names(): string[] } | null
  if (!o || typeof o.array_io !== 'function') return
  const held = readBefore.get(o) ?? new Map<string, unknown>()
  const present = o.array_names()
  for (const name of names) if (present.includes(name) && !held.has(name)) held.set(name, await o.array_io(name))
  readBefore.set(o, held)
}

/** a surface's or points' `positions` [n x 3] as float32, its count checked against the manifold's vertices */
export function positionsOf(m: Manifold): Float32Array {
  const n = cellsOf(m, 0)
  const { shape } = m.array_source('positions')
  if (!shapeIs(shape, 3)) throw new Error(`manifold ${m.name}: its positions are [n x 3], the array states [${shape.join(', ')}]`)
  if (n != null && shape[0] !== n) throw new Error(`manifold ${m.name}: it has ${n} vertices, its positions hold ${shape[0]}`)
  return toFloat32(arrayOf(m, 'positions') as AnyTyped)
}
/** a surface's `faces` [m x 3] as uint32, its count checked against the manifold's faces */
export function facesOf(m: Manifold): Uint32Array {
  const n = cellsOf(m, 2)
  const { shape } = m.array_source('faces')
  if (!shapeIs(shape, 3)) throw new Error(`manifold ${m.name}: its faces are [m x 3], the array states [${shape.join(', ')}]`)
  if (n != null && shape[0] !== n) throw new Error(`manifold ${m.name}: it has ${n} faces, its faces array holds ${shape[0]}`)
  return toIndex(arrayOf(m, 'faces') as AnyTyped)
}
/** a surface's `edges` [e x 2] when it holds them (an edge field needs them), else null */
export function edgesOf(m: Manifold): Uint32Array | null {
  if (!m.array_names().includes('edges')) return null
  const n = cellsOf(m, 1)
  const { shape } = m.array_source('edges')
  if (!shapeIs(shape, 2) || (n != null && shape[0] !== n)) throw new Error(`manifold ${m.name}: its edges array [${shape.join(', ')}] does not match its ${n} edges`)
  return toIndex(arrayOf(m, 'edges') as AnyTyped)
}

/**
 * A volume's slice as a plane in millimetres: the slice manifold states where it is (`placement`: the first cell's centre and the step of a column and of a
 * row, from the volume's voxel_to_mm) and its two factor lines (the first, the columns, is the fastest) give the counts. Nothing is read from an array.
 */
function slicePlacement(m: Manifold, factors: readonly Manifold[] | undefined, ids: string[] | undefined): PlanePlacement {
  const placement = attribute(m, 'placement') as { origin: [number, number, number]; first: [number, number, number]; second: [number, number, number] } | null | undefined
  if (!placement) throw new Error(`slice ${m.name}: states no placement`)
  if (!factors || factors.length !== 2 || (ids && factors.length !== ids.length)) throw new Error(`slice ${m.name}: its factors are ids (${ids?.length ?? 0}); pass its two lines beside it (the page holds them)`)
  const [columns, rows] = factors.map((f) => cellsOf(f, 0)) as [number | null, number | null]
  if (columns == null || rows == null) throw new Error(`slice ${m.name}: its lines state no counts`)
  if (ids && (factors[0]!.id !== ids[0] || factors[1]!.id !== ids[1])) throw new Error(`slice ${m.name}: its lines are ${ids.join(', ')}, the page passed ${factors.map((f) => f.id).join(', ')}`)
  const total = cellsOf(m, 0)
  if (total != null && total !== columns * rows) throw new Error(`slice ${m.name}: it has ${total} cells, its lines make ${columns} x ${rows}`)
  return planePlacement({ columns, rows, origin: placement.origin, columnStep: placement.first, rowStep: placement.second })
}

/** THE ONE PLACE a Manifold becomes a placement. */
export function placementOf(m: Manifold, options: PlacementOptions = {}): AnyPlacement {
  const kind = kindOf(m)
  switch (kind) {
    case 'points':
      return pointsPlacement(positionsOf(m))
    case 'line': {
      const count = cellsOf(m, 0), origin = attribute(m, 'origin') as number | undefined, spacing = attribute(m, 'spacing') as number | undefined
      if (count == null || origin == null || spacing == null) throw new Error(`line ${m.name}: a line states its count, origin and spacing (got ${count}, ${origin}, ${spacing})`)
      const unit = (attribute(m, 'unit') as string | undefined) ?? '', dimension = (attribute(m, 'dimension') as string | undefined) ?? ''
      return linePlacement({ count, origin, spacing, unit, dimension })
    }
    case 'volume': {
      const shape = attribute(m, 'shape') as number[] | undefined
      if (!shape) throw new Error(`volume ${m.name}: states no shape`)
      return latticeToWorld(shape, transformRows(attribute(m, 'voxel_to_mm'), m.name))
    }
    case 'surface': {
      const positions = positionsOf(m), faces = facesOf(m)
      const geometry = new BufferGeometry()
      geometry.setAttribute('position', new BufferAttribute(positions, 3))
      geometry.setIndex(new BufferAttribute(faces, 1))
      geometry.setAttribute('normal', new BufferAttribute(vertexNormals(positions, faces), 3))   // lit vertex by vertex
      geometry.computeBoundingSphere()
      return meshPlacement(geometry)
    }
    case 'product': {
      const ids = attribute(m, 'factors') as string[] | undefined
      const factors = options.factors
      if (attribute(m, 'slice_of')) return slicePlacement(m, factors, ids)
      if (!factors || (ids && factors.length !== ids.length)) throw new Error(`product ${m.name}: its factors are ids (${ids?.length ?? 0}); pass the factor manifolds beside it (the page holds them)`)
      return { kind: 'product', factors: factors.map((f) => placementOf(f)) }
    }
    default:
      throw new Error(`no placement for a ${kind} (${m.name})`)
  }
}

/** a field's element on the device from its attributes: one number a cell, or 2, 3, 4 (a complex scalar is 2). Never learned from its array. */
export function elementOf(field: Field): FieldElem {
  const components = (attribute(field, 'n_components') as number | undefined) ?? 1
  const complex = attribute(field, 'value_type') === 'complex'
  const n = components * (complex ? 2 : 1)
  const elem = ({ 1: 'float', 2: 'vec2', 3: 'vec3', 4: 'vec4' } as const)[n as 1 | 2 | 3 | 4]
  if (!elem) throw new Error(`a field of ${components} ${complex ? 'complex' : 'real'} components has no element on the device (1 to 4 numbers a cell)`)
  return elem
}

/** the id of the manifold a field or selection lies on, when its row states it */
export function manifoldIdOf(object: Field | Selection): string | undefined {
  return attribute(object, 'manifold_id') as string | undefined
}

export type { NxrArray }
