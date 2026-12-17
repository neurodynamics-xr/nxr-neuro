/* eslint-disable @typescript-eslint/no-explicit-any */
import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { assertWebGPU, hasWebGPU } from './testing/gpu'
import { fakeField, fakePoints, fakeSurface, fakeVolume, octahedron } from './testing/fakeCore'
import { ChartSession } from './ChartSession'
import { createFigure } from './Figure'
import { Surface } from './Surface'
import { Volume } from './Volume'
import { PointSprites } from './PointSprites'

/**
 * `axes.draw` on a real device: a Field on a surface, on a volume and on points, each a plain object with the core's shape (`testing/fakeCore.ts`), makes
 * the drawable its attributes name, frames the axes by its manifold, and renders a frame without an error.
 */
describe('axes.draw', () => {
  let session: ChartSession
  let container: HTMLElement
  const gpuErrors: string[] = []

  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    session = new ChartSession()
    await session.init()
    assertWebGPU(session.renderer)
    ;(session.renderer as any).backend.device.addEventListener('uncapturederror', (e: any) => gpuErrors.push(String(e.error?.message ?? e)))
    container = document.createElement('div')
    Object.assign(container.style, { width: '320px', height: '240px' })
    document.body.appendChild(container)
  })
  afterAll(() => { session?.dispose(); container?.remove() })

  const build = async () => {
    const fig = await createFigure({ container, session })
    return { fig, ax: fig.axes({ projection: '3d' }) }
  }
  /** a frame, then the device's queue drained: a validation error of the frame arrives as an uncaptured error, not a throw */
  const frame = async (fig: { renderFrame(): void }, ax: { syncFrame(): void }) => {
    ax.syncFrame(); fig.renderFrame()
    await (session.renderer as any).backend.device.queue.onSubmittedWorkDone()
    expect(gpuErrors).toEqual([])
  }

  it('a field on a surface is a Surface framed by its manifold', async () => {
    const { fig, ax } = await build()
    const o = octahedron(), surface = fakeSurface(o.positions, o.faces, 'octahedron', o.edges)
    const d = ax.draw(fakeField(surface, Float32Array.from([0, 1, 2, 3, 4, 5])), { on: surface, colormap: 'viridis' })
    expect(d).toBeInstanceOf(Surface)
    expect(d.dataBounds()).toEqual({ xlim: [-1, 1], ylim: [-1, 1], zlim: [-1, 1] })
    await frame(fig, ax)
    fig.dispose()
  })

  it('a field on the cells of faces is drawn on its own cells', async () => {
    const { fig, ax } = await build()
    const o = octahedron(), surface = fakeSurface(o.positions, o.faces, 'octahedron', o.edges)
    const d = ax.draw(fakeField(surface, Float32Array.from([0, 1, 2, 3, 4, 5, 6, 7]), { cell: '2' }), { on: surface })
    expect(d).toBeInstanceOf(Surface)
    await frame(fig, ax)
    fig.dispose()
  })

  it('a field on a volume is a Volume placed by its transition', async () => {
    const { fig, ax } = await build()
    const volume = fakeVolume([4, 3, 2], [[0, 2, 0, -4], [0, 0, 3, 5], [1, 0, 0, 7], [0, 0, 0, 1]])
    const d = ax.draw(fakeField(volume, Float32Array.from({ length: 24 }, (_, i) => i)), { on: volume })
    expect(d).toBeInstanceOf(Volume)
    expect(d.dataBounds()).toEqual({ xlim: [-5, 1], ylim: [3.5, 9.5], zlim: [6.5, 10.5] })
    await frame(fig, ax)
    fig.dispose()
  })

  it('a field on points is point sprites framed by the points', async () => {
    const { fig, ax } = await build()
    const points = fakePoints(Float32Array.from([0, 0, 0, 2, -1, 3, 1, 4, -2]))
    const d = ax.draw(fakeField(points, Float32Array.from([1, 2, 3])), { on: points })
    expect(d).toBeInstanceOf(PointSprites)
    expect(d.dataBounds()).toEqual({ xlim: [0, 2], ylim: [-1, 4], zlim: [-2, 3] })
    await frame(fig, ax)
    fig.dispose()
  })

  it('a refused combination throws before anything is drawn', async () => {
    const { fig, ax } = await build()
    const points = fakePoints(new Float32Array(9))
    expect(() => ax.draw(fakeField(points, new Float32Array(3), { cell: '1' }), { on: points })).toThrow(/has no drawing|rank 1 cells/)
    fig.dispose()
  })
})
