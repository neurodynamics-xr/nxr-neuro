// @vitest-environment node
/**
 * A LATTICE PLACED BY ITS TRANSITION. A volume's lattice is axis-aligned in its own index space, not in the world: a T1's voxels are
 * oblique in the head frame. The placement's `toWorld` (a row-major 4 x 4 affine: the placement's coordinates -> the world) places the box where
 * the data is, and the raymarch reads in the placement's own coordinates; nothing is resampled. A volume's description makes it (`latticeToWorld`).
 */
import { describe, it, expect, vi } from 'vitest'

vi.mock('./colormap-node', () => ({ colormapRowOrNull: () => null, createColormapSampler: () => ({ sample: () => ({ xyz: {} }) }) }))
const { Volume } = await import('./Volume')
const { gridPlacement } = await import('./placement/gridPlacement')
const axes = { colormap: 'gray', figure: { clock: { cellUniform: { value: 0 } } } } as never

describe('Volume — toWorld', () => {
  // a turn of 90 degrees about z (x -> y, y -> -x), scaled by 2, then moved by (10, 20, 30)
  const toWorld = [0, -2, 0, 10, 2, 0, 0, 20, 0, 0, 2, 30, 0, 0, 0, 1]
  const placed = gridPlacement({ nx: 4, ny: 2, nz: 2, x: [0, 4], y: [0, 2], z: [0, 2], toWorld })
  const placement = gridPlacement({ nx: 4, ny: 2, nz: 2, x: [0, 4], y: [0, 2], z: [0, 2] })

  it('its bounds are the lattice box carried into the world', () => {
    const v = new Volume(axes, new Float32Array(16), placed)
    const b = v.dataBounds()
    expect(b.xlim).toEqual([6, 10])     // x = 10 - 2 y, y in [0, 2]
    expect(b.ylim).toEqual([20, 28])    // y = 20 + 2 x, x in [0, 4]
    expect(b.zlim).toEqual([30, 34])
  })

  it('its box mesh is placed by the same affine', () => {
    const v = new Volume(axes, new Float32Array(16), placed)
    const mesh = (v as unknown as { _mesh: { matrix: { elements: number[] } } })._mesh
    const e = mesh.matrix.elements                       // column-major: the box's centre (2, 1, 1) lands at (10 - 2, 20 + 4, 32)
    expect([e[12], e[13], e[14]]).toEqual([8, 24, 32])
  })

  it('without it the lattice is the world, as before', () => {
    const v = new Volume(axes, new Float32Array(16), placement)
    expect(v.dataBounds()).toEqual({ xlim: [0, 4], ylim: [0, 2], zlim: [0, 2] })
  })
})
