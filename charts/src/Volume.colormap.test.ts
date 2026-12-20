// @vitest-environment node
/**
 * THE VOLUME'S COLOURS ARE UNIFORMS. A colormapped field changes its range (a percentile of what is in view) and its map (a
 * picker) far more often than its structure, and a node rebuild recompiles the raymarch — so the range and the map's atlas row
 * are uniform writes, and the graph is rebuilt only when the atlas arrives or leaves.
 *
 * The range used to be baked into the node while `setClim` only invalidated: the rebuild guard watched the colormap alone, so
 * a new range changed nothing on screen.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'

const rows: Record<string, number> = {}
let atlas = true
vi.mock('./colormap-node', () => ({
  colormapRowOrNull: (name: string) => (atlas ? rows[name] ?? null : null),
  createColormapSampler: () => ({ sample: () => ({ xyz: {} }) }),
}))

const { Volume } = await import('./Volume')

const axesWith = (colormap: string) => ({ colormap, figure: { clock: { cellUniform: { value: 0 } } } }) as never

describe('Volume — colormap and range are live', () => {
  beforeEach(() => { Object.assign(rows, { viridis: 0, magma: 3, balance: 13 }); atlas = true })

  it('builds with the atlas, the map\'s row and the range in uniforms', () => {
    const v = new Volume(axesWith('magma'), new Float32Array(8), { shape: [2, 2, 2], clim: [-1, 4] })
    ;(v as unknown as { update(): void }).update?.() ?? (v as unknown as { onUpdate(): void }).onUpdate()
    expect(v.colormapRow).toBe(3)
    expect(v.clim()).toEqual([-1, 4])
  })

  it('a new MAP is a row write — the node graph is not rebuilt', () => {
    const v = new Volume(axesWith('viridis'), new Float32Array(8), { shape: [2, 2, 2] })
    const upd = () => (v as unknown as { onUpdate(): void }).onUpdate()
    upd()
    const mat = (v as unknown as { _material: { colorNode: unknown } })._material
    const node = mat.colorNode
    v.colormap = 'balance'; upd()
    expect(v.colormapRow).toBe(13)
    expect(mat.colorNode).toBe(node)
  })

  it('a new RANGE is a uniform write — and it reaches the uniform (it used to reach nothing)', () => {
    const v = new Volume(axesWith('viridis'), new Float32Array(8), { shape: [2, 2, 2] })
    const upd = () => (v as unknown as { onUpdate(): void }).onUpdate()
    upd()
    const mat = (v as unknown as { _material: { colorNode: unknown } })._material
    const node = mat.colorNode
    v.setClim([2, 9]); upd()
    const u = (v as unknown as { _climU: { value: { x: number; y: number } } })._climU.value
    expect([u.x, u.y]).toEqual([2, 9])
    expect(mat.colorNode).toBe(node)
  })

  it('the atlas ARRIVING is structural — grey until then, rebuilt once when it loads', () => {
    atlas = false
    const v = new Volume(axesWith('magma'), new Float32Array(8), { shape: [2, 2, 2] })
    const upd = () => (v as unknown as { onUpdate(): void }).onUpdate()
    upd()
    const mat = (v as unknown as { _material: { colorNode: unknown } })._material
    const grey = mat.colorNode
    upd()
    expect(mat.colorNode).toBe(grey)
    atlas = true; upd()
    expect(mat.colorNode).not.toBe(grey)
    expect(v.colormapRow).toBe(3)
  })
})

describe('Volume — the render style is structural, the iso shells are uniforms', () => {
  beforeEach(() => { Object.assign(rows, { viridis: 0, magma: 3 }); atlas = true })
  const node = (v: unknown) => (v as { _material: { colorNode: unknown } })._material.colorNode
  const upd = (v: unknown) => (v as { onUpdate(): void }).onUpdate()

  it('a new STYLE rebuilds the raymarch; the same style does not', () => {
    const v = new Volume(axesWith('viridis'), new Float32Array(8), { shape: [2, 2, 2] })
    upd(v); const a = node(v)
    v.setStyle('density'); upd(v); expect(node(v)).toBe(a)
    v.setStyle('iso'); upd(v); expect(node(v)).not.toBe(a)
    const b = node(v)
    v.setStyle('mip'); upd(v); expect(node(v)).not.toBe(b)
  })
  it('a threshold or an opacity is a uniform write — the iso raymarch is not rebuilt', () => {
    const v = new Volume(axesWith('magma'), new Float32Array(8), { shape: [2, 2, 2], style: 'iso', iso: { thresholds: [0.5] } })
    upd(v); const a = node(v)
    expect(v.iso).toEqual({ thresholds: [0.5], opacity: 1 })
    v.setIso({ thresholds: [0.2, 0.4, 0.6, 0.8, 0.9], opacity: 0.4 }); upd(v)
    expect(node(v)).toBe(a)
    expect(v.iso.thresholds.map((t) => +t.toFixed(3))).toEqual([0.2, 0.4, 0.6, 0.8])
    expect(v.iso.opacity).toBeCloseTo(0.4)
  })
  it('takes a number for its timepoint, as every drawable does (a fixed volume, off the clock)', () => {
    const v = new Volume(axesWith('magma'), new Float32Array(8), { shape: [2, 2, 2], timepoint: 0 })
    expect(typeof (v as unknown as { _tp: { value?: number } })._tp.value).toBe('number')
  })
})

describe('Volume — a void voxel (not a number) is see-through', () => {
  it('reads below every range by default, so a plane of `slices` (drawn at or above the floor) shows what is behind it there', async () => {
    const { VOID_VALUE } = await import('./Volume')
    const given = new Float32Array([1, NaN, 3, Infinity, 5, 6, 7, 8])
    const v = new Volume(axesWith('viridis'), given, { shape: [2, 2, 2], clim: [1, 8], style: 'slices' })
    const read = (v as unknown as { _field: { values: Float32Array } })._field.values
    expect([read[1], read[3]]).toEqual([VOID_VALUE, VOID_VALUE])
    expect(read[1]! < v.clim()[0]).toBe(true)          // below the floor: the plane is see-through there, not the floor's colour
    expect(Number.isFinite(read[1]!)).toBe(true)        // finite: the GPU compares it
    expect([read[0], read[2]]).toEqual([1, 3])
    const chosen = new Volume(axesWith('viridis'), given, { shape: [2, 2, 2], clim: [1, 8], voidValue: 0 })
    expect((chosen as unknown as { _field: { values: Float32Array } })._field.values[1]).toBe(0)
  })
})
