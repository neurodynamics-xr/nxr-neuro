import { describe, it, expect, beforeAll, afterAll } from 'vitest'
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { attributeArray } from 'three/tsl'
import { assertWebGPU, hasWebGPU } from '../testing/gpu'
import { ChartSession } from '../ChartSession'
import { createFigure } from '../Figure'
import { gridPlacement } from './gridPlacement'

/* eslint-disable @typescript-eslint/no-explicit-any */

describe('Image on a grid placement', () => {
  let session: ChartSession
  let container: HTMLElement

  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    session = new ChartSession()
    await session.init()
    assertWebGPU(session.renderer)
    container = document.createElement('div')
    Object.assign(container.style, { width: '400px', height: '300px' })
    document.body.appendChild(container)
  })
  afterAll(() => { session?.dispose(); container?.remove() })

  const fig = async () => {
    const f = await createFigure({ container, session })
    return { f, ax: f.axes() }
  }

  it('takes shape in DATA order and builds the lattice from it', async () => {
    const { f, ax } = await fig()
    const buf = attributeArray(new Float32Array(4 * 3), 'float')
    // 4 rows of 3 — the array's own order.
    const img = ax.image(buf, { shape: [4, 3], xExtent: [0, 6], yExtent: [-1, 1] })

    /* The LATTICE is fastest-axis-first, so it reads [cols, rows]. Both orders are
       correct for different things, and keeping them in separate, named forms is
       what stops a caller having to know which one a bare pair means. */
    expect((img.placement as any).shape).toEqual([3, 4])
    // The placement answers, so a 2-D lattice's degenerate z comes with it.
    expect(img.dataBounds()).toEqual({ xlim: [0, 6], ylim: [-1, 1], zlim: [0, 0] })
    f.dispose()
  })

  it('defaults the extent to the cell count, as it always did', async () => {
    const { f, ax } = await fig()
    const buf = attributeArray(new Float32Array(4 * 3), 'float')
    expect(ax.image(buf, { shape: [4, 3] }).dataBounds())
      .toEqual({ xlim: [0, 3], ylim: [0, 4], zlim: [0, 0] })
    f.dispose()
  })

  /**
   * The reason the placement form exists. An image and the glyphs drawn over it used
   * to declare their extents SEPARATELY — two lattices that agreed only because
   * someone typed the same four numbers twice, and drifted the moment one changed.
   */
  it('shares one lattice with a quiver drawn over it', async () => {
    const { f, ax } = await fig()
    const grid = gridPlacement({ nx: 3, ny: 4, x: [0, 6], y: [-1, 1] })
    const values = attributeArray(new Float32Array(4 * 3), 'float')
    const vectors = attributeArray(new Float32Array(grid.count * 3), 'vec3')

    const img = ax.image(values, grid)
    const q = ax.quiver(vectors, grid.count, 1, { dims: 3, placement: grid })

    expect(img.placement).toBe(grid)
    expect(q.placement).toBe(grid)
    expect(q.dataBounds()!.xlim).toEqual(img.dataBounds().xlim)
    f.dispose()
  })
})
