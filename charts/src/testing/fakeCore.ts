/**
 * Plain objects with the SHAPE of the core's classes (`bindings/wasm-io/js/core.d.ts`): `id`, `name`, `class_name`, `row`, `properties()`, a node's
 * `array_names()`, `array(name)`, `array_source(name)`, a manifold's `cells(rank)`, a field's `values`. They let the charts be tested without the
 * WebAssembly module: what a drawing needs is read from attributes and arrays only, so an object that states them is enough.
 */
import type { Field, Manifold, Selection } from '../objects/core'

type Typed = Float32Array | Float64Array | Int32Array | Uint32Array | BigInt64Array
const dtypeOf = (a: Typed): string => (a instanceof Float32Array ? 'float32' : a instanceof Float64Array ? 'float64' : a instanceof Int32Array ? 'int32' : a instanceof Uint32Array ? 'uint32' : 'int64')

interface NodeSpec { id: string; name: string; class_name: string; row: Record<string, unknown>; arrays?: Record<string, { data: Typed; shape: number[] }>; extra?: Record<string, unknown> }
function node(spec: NodeSpec) {
  const arrays = spec.arrays ?? {}
  const object = {
    id: spec.id, name: spec.name, class_name: spec.class_name, stored: false, row: spec.row,
    properties: () => spec.row,
    relations: () => ({}),
    array_names: () => Object.keys(arrays),
    array: (name: string) => Object.assign(arrays[name]!.data, { shape: arrays[name]!.shape, dtype: dtypeOf(arrays[name]!.data) }),
    array_source: (name: string) => ({ shape: arrays[name]!.shape, dtype: dtypeOf(arrays[name]!.data), in_memory: true }),
    ...spec.extra,
  }
  return object
}

/** a surface: positions [n x 3], faces [m x 3] (the counts of edges are stated when `edges` is given) */
export function fakeSurface(positions: Float64Array | Float32Array, faces: Int32Array, name = 'surface', edges?: Int32Array): Manifold {
  const n = positions.length / 3, f = faces.length / 3, e = edges ? edges.length / 2 : null
  const arrays: NodeSpec['arrays'] = { positions: { data: positions, shape: [n, 3] }, faces: { data: faces, shape: [f, 3] } }
  if (edges) arrays.edges = { data: edges, shape: [edges.length / 2, 2] }
  const row = { kind: 'surface', n_vertices: n, n_edges: e, n_faces: f }
  return node({ id: `m-${name}`, name, class_name: 'Manifold', row, arrays, extra: { kind: 'surface', cells: (r: number) => [n, e, f][r] ?? null } }) as unknown as Manifold
}
/** points at `positions` [n x 3] */
export function fakePoints(positions: Float32Array, name = 'points'): Manifold {
  const n = positions.length / 3
  return node({ id: `m-${name}`, name, class_name: 'Manifold', row: { kind: 'points', n_vertices: n }, arrays: { positions: { data: positions, shape: [n, 3] } }, extra: { kind: 'points', cells: (r: number) => (r === 0 ? n : null) } }) as unknown as Manifold
}
/** a line of `count` vertices at origin + i * spacing */
export function fakeLine(count: number, spacing: number, unit = 's', origin = 0, name = 'line', dimension = 'time'): Manifold {
  return node({ id: `m-${name}`, name, class_name: 'Manifold', row: { kind: 'line', n_vertices: count, origin, spacing, unit, dimension }, extra: { kind: 'line', cells: (r: number) => (r === 0 ? count : r === 1 ? count - 1 : null) } }) as unknown as Manifold
}
/** a volume of voxels [ni, nj, nk] with its voxel-to-mm rows */
export function fakeVolume(shape: [number, number, number], voxelToMm: number[][], name = 'volume'): Manifold {
  const n = shape[0] * shape[1] * shape[2]
  return node({ id: `m-${name}`, name, class_name: 'Manifold', row: { kind: 'volume', n_vertices: n, shape, voxel_to_mm: voxelToMm, axes: ['i', 'j', 'k'] }, extra: { kind: 'volume', shape, voxel_to_mm: voxelToMm, cells: (r: number) => (r === 0 ? n : null) } }) as unknown as Manifold
}
/** a product of two factors (the product states only their ids) */
export function fakeProduct(a: Manifold, b: Manifold, name = 'product'): Manifold {
  const n = (a.cells(0) ?? 0) * (b.cells(0) ?? 0)
  return node({ id: `m-${name}`, name, class_name: 'Manifold', row: { kind: 'product', n_vertices: n, factors: [a.id, b.id] }, extra: { kind: 'product', factors: [a.id, b.id], cells: (r: number) => (r === 0 ? n : null) } }) as unknown as Manifold
}
/** a volume's slice: the product of two lines (the first, the columns, fastest) that states its `slice_of` and its `placement` in mm */
export function fakeSlice(columns: Manifold, rows: Manifold, volumeId: string, placement: { origin: number[]; first: number[]; second: number[] }, name = 'slice'): Manifold {
  const n = (columns.cells(0) ?? 0) * (rows.cells(0) ?? 0)
  const slice_of = { volume: volumeId, axis: 'k', axis_position: 2, index: 0 }
  return node({ id: `m-${name}`, name, class_name: 'Manifold', row: { kind: 'product', n_vertices: n, factors: [columns.id, rows.id], slice_of, placement }, extra: { kind: 'product', factors: [columns.id, rows.id], cells: (r: number) => (r === 0 ? n : null) } }) as unknown as Manifold
}
/** a field on `manifold`: `cell` its rank key, `components` per cell, `value_type` */
export function fakeField(manifold: Manifold, values: Float32Array | Float64Array, options: { cell?: string; components?: number; value_type?: string; name?: string; withManifoldId?: boolean } = {}): Field {
  const { cell = '0', components = 1, value_type = 'scalar', name = 'field', withManifoldId = true } = options
  const row = { cell, n_components: components, value_type, unit: '', data_type: dtypeOf(values), ...(withManifoldId ? { manifold_id: manifold.id } : {}) }
  const data = values as Typed
  const o = node({ id: `f-${name}`, name, class_name: 'Field', row, arrays: { values: { data, shape: [values.length / components, ...(components > 1 ? [components] : [])] } } })
  return Object.assign(o, { get values() { return o.array('values') } }) as unknown as Field
}
/** a selection of vertex indices on `manifold` */
export function fakeSelection(manifold: Manifold, cells: number[], name = 'selection'): Selection {
  const data = Int32Array.from(cells)
  return node({ id: `s-${name}`, name, class_name: 'Selection', row: { manifold_id: manifold.id, rank: 0, n_members: cells.length }, arrays: { cells: { data, shape: [cells.length] } } }) as unknown as Selection
}
/** an octahedron: 6 vertices, 8 faces, 12 edges (Euler characteristic 2) */
export function octahedron(): { positions: Float32Array; faces: Int32Array; edges: Int32Array } {
  const positions = Float32Array.from([1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1])
  const faces = Int32Array.from([0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5])
  const edges = Int32Array.from([0, 2, 2, 4, 4, 0, 2, 1, 1, 4, 1, 3, 3, 4, 3, 0, 2, 5, 0, 5, 1, 5, 3, 5])
  return { positions, faces, edges }
}
