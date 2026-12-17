// @vitest-environment node
/**
 * A DESCRIPTION BECOMES A PLACEMENT in one place (`placementOf`), from the description's attributes: a line by its origin and spacing, a volume placed
 * by its voxel_to_mm (THE one conversion of a lattice's axis order, `latticeToWorld`), points by their positions, which then frame themselves.
 */
import { describe, it, expect, vi } from 'vitest'
import type { ManifoldDescription } from '../objects/describe'

vi.mock('../colormap-node', () => ({ colormapRowOrNull: () => null, createColormapSampler: () => ({ sample: () => ({ xyz: {} }) }) }))
const { placementOf, latticeToWorld } = await import('./placementOf')
const { Volume } = await import('../Volume')
const { PointSprites } = await import('../PointSprites')
const { Traces } = await import('../Traces')
const { checkManifold, fieldElem } = await import('../objects/describe')
const axes = { colormap: 'gray', figure: { clock: { cellUniform: { value: 0 } } } } as never

const base = { coordinate_system: null, unit: '' }
const line = (n: number, origin: number, spacing: number): ManifoldDescription =>
  ({ ...base, id: 'l', name: 'clock', kind: 'line', rank: 1, cells: [{ degree: 0, dual: false, n }, { degree: 1, dual: false, n: n - 1 }], origin, spacing, unit: 's', dimension: 'time' })
const volume = (shape: number[], voxel_to_mm: number[][]): ManifoldDescription =>
  ({ ...base, id: 'v', name: 'lattice', kind: 'volume', rank: 3, cells: [], unit: 'mm', shape, axes: ['i', 'j', 'k'], voxel_to_mm })
const points = (n: number): ManifoldDescription => ({ ...base, id: 'p', name: 'sensors', kind: 'points', rank: 0, cells: [{ degree: 0, dual: false, n }] })
const apply = (m: readonly number[], p: number[]) => [0, 1, 2].map((r) => m[4 * r]! * p[0]! + m[4 * r + 1]! * p[1]! + m[4 * r + 2]! * p[2]! + m[4 * r + 3]!)

describe('placementOf', () => {
  // oblique, scaled, moved: voxel (i, j, k) -> mm
  const A = [[0, 2, 0, -4], [0, 0, 3, 5], [1, 0, 0, 7], [0, 0, 0, 1]]
  const shape = [4, 3, 2]

  it('a voxel (i, j, k) lands where voxel_to_mm puts it', () => {
    const d = latticeToWorld(shape, A)
    expect(d.shape).toEqual([2, 3, 4])                                   // first axis fastest: (x, y, z) = (k, j, i)
    for (const [i, j, k] of [[0, 0, 0], [3, 2, 1], [1, 2, 0]] as const) {
      const centre = [k, j, i]                                            // a voxel's centre in the placement sits at its index
      expect(apply(d.toWorld!, centre)).toEqual(apply(A.flat(), [i, j, k]))
    }
  })

  it('a volume from its description: the box is the lattice carried by voxel_to_mm, and the Volume draws it there', () => {
    const d = placementOf(volume(shape, A))
    const v = new Volume(axes, new Float32Array(24), d as never)
    // i spans [-0.5, 3.5] -> z = i + 7; j [-0.5, 2.5] -> x = 2 j - 4; k [-0.5, 1.5] -> y = 3 k + 5
    expect(v.dataBounds()).toEqual({ xlim: [-5, 1], ylim: [3.5, 9.5], zlim: [6.5, 10.5] })
  })

  it('a line from its origin and spacing: no axis of its own, and Line draws along it', () => {
    const d = placementOf(line(2000, 0, 0.001)) as ReturnType<typeof import('./linePlacement').linePlacement>
    expect([d.count, d.origin, d.end, d.dimension, d.unit]).toEqual([2000, 0, 1.999, 'time', 's'])
    const drawn = new Traces(axes, new Float32Array(2000), 1, 2000, { placement: d, yExtent: [-1, 1] })
    expect(drawn.dataBounds()?.xlim).toEqual([0, 1.999])
    expect(() => new Traces(axes, new Float32Array(10), 1, 10, { placement: d })).toThrow(/2000 samples, the series 10/)
  })

  it('points frame themselves: their placement gives PointSprites its bounds', () => {
    const P = Float32Array.from([0, 0, 0, 2, -1, 3, 1, 4, -2])
    const d = placementOf(points(3), { positions: P })
    const sprites = new PointSprites(axes, { capacity: 3, placement: d as never })
    expect(sprites.dataBounds()).toEqual({ xlim: [0, 2], ylim: [-1, 4], zlim: [-2, 3] })
    expect(new PointSprites(axes, { capacity: 3 }).dataBounds()).toBeNull()                   // chrome, without a placement
    expect(() => placementOf(points(4), { positions: P })).toThrow(/are 4, positions hold 3/)
    expect(() => placementOf(points(3))).toThrow(/positions, which have not arrived/)
  })

  it('a product gives its factors, each made on request', () => {
    const d = placementOf({ ...base, id: 'x', name: 'sensors x clock', kind: 'product', rank: 1, cells: [], factors: [points(3), line(5, 1, 0.5)] }) as any
    expect(d.kind).toBe('product')
    expect(d.factor(1).end).toBe(3)
  })

  it('a description that lacks what its kind needs is refused, naming it', () => {
    expect(() => checkManifold({ ...line(3, 0, 1), spacing: undefined })).toThrow(/manifold clock: a line states its origin and a non-zero spacing/)
    expect(() => checkManifold({ ...volume([2, 2], A) })).toThrow(/a volume states its shape/)
    expect(() => checkManifold({ ...volume([2, 2, 2], [[1, 0, 0]]) })).toThrow(/voxel_to_mm, 4 x 4/)
    expect(() => placementOf({ ...volume([2, 2, 2], A), voxel_to_mm: undefined })).toThrow(/no voxel_to_mm; place it by its transition/)
    expect(() => checkManifold({ ...points(2), kind: 'lattice' as never })).toThrow(/kind lattice is not one of/)
  })

  it("a field's element on the device comes from its attributes", () => {
    expect(fieldElem({ n_components: 1, number_system: 'real' })).toBe('float')
    expect(fieldElem({ n_components: 1, number_system: 'complex' })).toBe('vec2')
    expect(fieldElem({ n_components: 3, number_system: 'real' })).toBe('vec3')
    expect(() => fieldElem({ n_components: 3, number_system: 'complex' })).toThrow(/no element/)
  })
})
