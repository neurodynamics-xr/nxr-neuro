// @vitest-environment node
/**
 * A MANIFOLD BECOMES A PLACEMENT in one place (`placementOf`), from the manifold's attributes and arrays: a line by its origin and spacing, a volume placed
 * by its voxel_to_mm (THE one conversion of a lattice's axis order, `latticeToWorld`), points and surfaces by their positions. `axes.draw` chooses its
 * drawable from the attributes of a Field, Selection or Manifold (objects here are plain objects with the core's shape: `testing/fakeCore.ts`).
 */
import { describe, it, expect, vi } from 'vitest'
import { fakeField, fakeLine, fakePoints, fakeProduct, fakeSelection, fakeSlice, fakeSurface, fakeVolume, octahedron } from '../testing/fakeCore'

vi.mock('../colormap-node', () => ({ colormapRowOrNull: () => null, createColormapSampler: () => ({ sample: () => ({ xyz: {} }) }), rampSample: () => [0, 0, 0] }))
const { placementOf, latticeToWorld, elementOf, cellsOf } = await import('./fromManifold')
const { draw } = await import('./draw')
const { Volume } = await import('../Volume')
const { Traces } = await import('../Traces')
const axes = { colormap: 'gray', figure: { clock: { cellUniform: { value: 0 } } } } as never

const apply = (m: readonly number[], p: number[]) => [0, 1, 2].map((r) => m[4 * r]! * p[0]! + m[4 * r + 1]! * p[1]! + m[4 * r + 2]! * p[2]! + m[4 * r + 3]!)
const A = [[0, 2, 0, -4], [0, 0, 3, 5], [1, 0, 0, 7], [0, 0, 0, 1]]   // oblique, scaled, moved: voxel (i, j, k) -> mm
const mesh = () => { const o = octahedron(); return { ...o, manifold: fakeSurface(o.positions, o.faces, 'octahedron', o.edges) } }

describe('placementOf', () => {
  it('a voxel (i, j, k) lands where voxel_to_mm puts it', () => {
    const d = latticeToWorld([4, 3, 2], A)
    expect(d.shape).toEqual([2, 3, 4])                                   // first axis fastest: (x, y, z) = (k, j, i)
    for (const [i, j, k] of [[0, 0, 0], [3, 2, 1], [1, 2, 0]] as const) expect(apply(d.toWorld!, [k, j, i])).toEqual(apply(A.flat(), [i, j, k]))
  })

  it('a volume: the box is the lattice carried by voxel_to_mm, and the Volume draws it there', () => {
    const d = placementOf(fakeVolume([4, 3, 2], A))
    const v = new Volume(axes, new Float32Array(24), d as never)
    expect(v.dataBounds()).toEqual({ xlim: [-5, 1], ylim: [3.5, 9.5], zlim: [6.5, 10.5] })
  })

  it('a surface: its counts and extent are the manifold\'s, its normals are made once', () => {
    const { manifold } = mesh()
    const p = placementOf(manifold) as ReturnType<typeof import('../placement/meshPlacement').meshPlacement>
    expect(p.count).toBe(6)
    expect(p.bounds()).toEqual({ xlim: [-1, 1], ylim: [-1, 1], zlim: [-1, 1] })
    expect(p.geometry.index!.count).toBe(24)
    expect(p.geometry.attributes.normal!.count).toBe(6)
  })

  it('an array that disagrees with the attributes is refused, naming both', () => {
    const { positions, faces } = octahedron()
    const bad = fakeSurface(positions, faces, 'bad')
    ;(bad as unknown as { cells: (r: number) => number | null }).cells = (r) => (r === 0 ? 7 : r === 2 ? 8 : null)
    expect(() => placementOf(bad)).toThrow(/it has 7 vertices, its positions hold 6/)
    const badFaces = fakeSurface(positions, faces, 'badfaces')
    ;(badFaces as unknown as { cells: (r: number) => number | null }).cells = (r) => (r === 0 ? 6 : r === 2 ? 9 : null)
    expect(() => placementOf(badFaces)).toThrow(/it has 9 faces, its faces array holds 8/)
  })

  it('points frame themselves from their positions', () => {
    const p = placementOf(fakePoints(Float32Array.from([0, 0, 0, 2, -1, 3, 1, 4, -2])))
    expect((p as { count: number }).count).toBe(3)
    expect((p as { bounds(): unknown }).bounds()).toEqual({ xlim: [0, 2], ylim: [-1, 4], zlim: [-2, 3] })
  })

  it('a line from its origin and spacing: no axis of its own, and Traces draws along it', () => {
    const d = placementOf(fakeLine(2000, 0.001)) as ReturnType<typeof import('../placement/linePlacement').linePlacement>
    expect([d.count, d.origin, d.end, d.dimension, d.unit]).toEqual([2000, 0, 1.999, 'time', 's'])
    expect(new Traces(axes, new Float32Array(2000), 1, 2000, { placement: d, yExtent: [-1, 1] }).dataBounds()?.xlim).toEqual([0, 1.999])
  })

  it('a product needs its factors beside it', () => {
    const a = fakePoints(Float32Array.from([0, 0, 0, 1, 1, 1, 2, 2, 2])), b = fakeLine(5, 0.5, 's', 1)
    const product = fakeProduct(a, b)
    expect(() => placementOf(product)).toThrow(/pass the factor manifolds beside it/)
    const p = placementOf(product, { factors: [a, b] }) as unknown as { kind: string; factors: { end?: number }[] }
    expect([p.kind, p.factors[1]!.end]).toEqual(['product', 3])
  })

  it('what its kind needs is refused, naming it', () => {
    expect(() => placementOf(fakeVolume([2, 2, 2], undefined as never))).toThrow(/no voxel_to_mm/)
    const line = fakeLine(3, 0)
    expect(() => placementOf(line)).toThrow(/non-zero spacing/)
  })

  it("a field's element on the device comes from its attributes", () => {
    const m = fakePoints(new Float32Array(9))
    expect(elementOf(fakeField(m, new Float32Array(3)))).toBe('float')
    expect(elementOf(fakeField(m, new Float32Array(3), { value_type: 'complex' }))).toBe('vec2')
    expect(elementOf(fakeField(m, new Float32Array(9), { components: 3, value_type: 'vector3' }))).toBe('vec3')
    expect(() => elementOf(fakeField(m, new Float32Array(9), { components: 3, value_type: 'complex' }))).toThrow(/no element/)
    expect(cellsOf(m, 0)).toBe(3)
  })
})

/** an axes that records which factory the drawable came from */
function recorder() {
  const calls: { method: string; args: unknown[] }[] = []
  const surface = { setSelection: vi.fn(), colormap: null as string | null, visible: true }
  const make = (method: string) => (...args: unknown[]) => { calls.push({ method, args }); return method === 'surface' ? surface : { colormap: null, visible: true } }
  const ax = { surface: make('surface'), cellField: make('cellField'), volume: make('volume'), image: make('image'), quiver: make('quiver'), traces: make('traces'), addDrawable: (d: unknown) => d, colormap: 'gray' }
  return { ax: ax as never, calls, surface }
}

describe('axes.draw chooses the drawable from attributes', () => {
  it('a field on a surface: rank 0 a Surface coloured by the values, rank 2 the faces\' cells, rank 1 the edges\' cells', () => {
    const { manifold } = mesh()
    const r = recorder()
    draw(r.ax, fakeField(manifold, Float32Array.from([1, 2, 3, 4, 5, 6])), { on: manifold })
    draw(r.ax, fakeField(manifold, new Float32Array(8), { cell: '2' }), { on: manifold })
    draw(r.ax, fakeField(manifold, new Float32Array(12), { cell: '1' }), { on: manifold })
    expect(r.calls.map((c) => c.method)).toEqual(['surface', 'cellField', 'cellField'])
    expect((r.calls[0]!.args[1] as { clim: number[] }).clim).toEqual([1, 6])      // the values' own range, until the chart is given one
    expect(r.calls[1]!.args[2]).toBe('2')
  })

  it('three components on a surface are arrows; the chart\'s options are applied', () => {
    const { manifold } = mesh()
    const r = recorder()
    const d = draw(r.ax, fakeField(manifold, new Float32Array(18), { components: 3, value_type: 'vector3' }), { on: manifold, colormap: 'viridis', visible: false }) as unknown as { colormap: string; visible: boolean }
    expect(r.calls.map((c) => c.method)).toEqual(['quiver'])
    expect([d.colormap, d.visible]).toEqual(['viridis', false])
  })

  it('a field on a volume is a Volume; on a product of points and a line, Traces', () => {
    const r = recorder()
    const volume = fakeVolume([2, 2, 2], A)
    draw(r.ax, fakeField(volume, new Float32Array(8)), { on: volume })
    const points = fakePoints(new Float32Array(9)), line = fakeLine(4, 1)
    const product = fakeProduct(points, line)
    draw(r.ax, fakeField(product, new Float32Array(12), { cell: '0,0' }), { on: product, factors: [points, line] })
    expect(r.calls.map((c) => c.method)).toEqual(['volume', 'traces'])
    expect(r.calls[1]!.args.slice(1, 3)).toEqual([3, 4])
  })

  it('a selection is a mask on the surface already drawn from its manifold', () => {
    const { manifold } = mesh()
    const r = recorder()
    draw(r.ax, fakeField(manifold, new Float32Array(6)), { on: manifold })
    draw(r.ax, fakeSelection(manifold, [1, 4]), { on: manifold })
    expect(r.surface.setSelection).toHaveBeenCalledWith(Float32Array.from([0, 1, 0, 0, 1, 0]))
  })

  it('a combination with no drawing is refused, naming it', () => {
    const { manifold } = mesh()
    const ax = recorder().ax
    expect(() => draw(ax, fakeField(manifold, new Float32Array(12), { components: 2, value_type: 'vector2' }), { on: manifold })).toThrow(/a field on a surface of rank 0 \(vector2, 2 component\(s\)\) has no drawing/)
    expect(() => draw(ax, fakeField(manifold, new Float32Array(6), { value_type: 'complex' }), { on: manifold })).toThrow(/a field on a surface of rank 0 \(complex.*has no drawing/)
    const line = fakeLine(4, 1)
    expect(() => draw(ax, fakeField(line, new Float32Array(4)), { on: line })).toThrow(/a field on a line of rank 0 .* has no drawing/)
    expect(() => draw(ax, fakeLine(4, 1))).toThrow(/a manifold of kind line alone has no drawing/)
  })

  it('the manifold beside a field is the field\'s own, or the draw is refused', () => {
    const { manifold } = mesh()
    const other = fakePoints(new Float32Array(18), 'other')
    const field = fakeField(manifold, new Float32Array(6))
    expect(() => draw(recorder().ax, field)).toThrow(/does not carry its manifold/)
    expect(() => draw(recorder().ax, field, { on: other })).toThrow(/lies on manifold m-octahedron, not on other/)
  })

  it('values that disagree with the manifold\'s cells are refused, naming both', () => {
    const { manifold } = mesh()
    expect(() => draw(recorder().ax, fakeField(manifold, new Float32Array(5)), { on: manifold })).toThrow(/6 cells of 1 component\(s\), its values hold 5/)
  })
})

describe('a field on a volume\'s slice is an image plane in millimetres', () => {
  // the slice of k = 2 of a 4 x 3 x 5 volume stepping 2, 3, 4 mm: columns are j (3 cells, 3 mm), rows are i (4 cells, 2 mm); voxel (0, 0, 2) is at (-10, -20, 13)
  const columns = fakeLine(3, 3, 'mm', 0, 'j', 'space'), rows = fakeLine(4, 2, 'mm', 0, 'i', 'space')
  const slice = () => fakeSlice(columns, rows, 'm-volume', { origin: [-10, -20, 13], first: [0, 3, 0], second: [2, 0, 0] })

  it('its placement: each cell centred where its voxel is, the plane covering whole voxels', () => {
    const p = placementOf(slice(), { factors: [columns, rows] }) as unknown as { shape: number[]; corner: number[]; count: number; bounds(): unknown }
    expect(p.shape).toEqual([3, 4])
    expect(p.count).toBe(12)
    expect(p.corner).toEqual([-11, -21.5, 13])   // half a voxel before the first centre along each step
    expect(p.bounds()).toEqual({ xlim: [-11, -3], ylim: [-21.5, -12.5], zlim: [13, 13] })
  })

  it('draw makes one Image: nearest voxel, depth tested, the values\' own range', () => {
    const r = recorder()
    const s = slice()
    draw(r.ax, fakeField(s, Float32Array.from({ length: 12 }, (_, k) => k)), { on: s, factors: [columns, rows] })
    expect(r.calls.map((c) => c.method)).toEqual(['image'])
    expect((r.calls[0]!.args[1] as { shape: number[] }).shape).toEqual([3, 4])
    expect(r.calls[0]!.args[2]).toMatchObject({ clim: [0, 11], depthTest: true })
  })

  it('refused, naming it: no lines beside it, lines that are not its own, a field of the wrong size', () => {
    const r = recorder(), s = slice()
    expect(() => draw(r.ax, fakeField(s, new Float32Array(12)), { on: s })).toThrow(/its factors are ids \(2\); pass its two lines/)
    expect(() => draw(r.ax, fakeField(s, new Float32Array(12)), { on: s, factors: [rows, columns] })).toThrow(/its lines are m-j, m-i, the page passed m-i, m-j/)
    expect(() => draw(r.ax, fakeField(s, new Float32Array(10)), { on: s, factors: [columns, rows] })).toThrow(/12 cells of 1 component\(s\), its values hold 10/)
  })
})
