import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { RenderTarget } from 'three/webgpu'
import { assertWebGPU, hasWebGPU } from './testing/gpu'
import { ChartSession } from './ChartSession'
import { createFigure } from './Figure'

/* eslint-disable @typescript-eslint/no-explicit-any */

/**
 * A stroke is drawn in the colour it states, at full opacity, on a 2-D axes: a black stem of width 3 is black at its centre, and two stems on the same
 * place are as black as one (a translucent stroke shows grey, and darkens where strokes overlap). Rendered into our own target (see render.gpu.test.ts).
 */
const W = 128, H = 128   // a multiple of 64 px: a row of the read-back is then 256-byte aligned

describe('PathLines on a 2-D axes', () => {
  let session: ChartSession
  let container: HTMLElement
  let target: RenderTarget

  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    session = new ChartSession()
    await session.init()
    assertWebGPU(session.renderer)
    container = document.createElement('div')
    Object.assign(container.style, { width: `${W}px`, height: `${H}px` })
    document.body.appendChild(container)
    target = new RenderTarget(W, H, { samples: 4 })
  })
  afterAll(() => { target?.dispose(); session?.dispose(); container?.remove() })

  /** red channel (0..255) of the read-back at (x, y) */
  async function render(ax: any): Promise<(x: number, y: number) => number> {
    const r = session.renderer
    ax.syncFrame(); ax.update()   // as the figure's frame does
    r.setRenderTarget(target)
    r.clear()
    r.render(ax.scene, ax.camera)
    r.setRenderTarget(null)
    const px = await (r as any).readRenderTargetPixelsAsync(target, 0, 0, W, H)
    const scale = px instanceof Float32Array ? 255 : 1
    return (x, y) => px[(y * W + x) * 4] * scale
  }

  /** a stem from y = 0 to y = 3 on an axes limited to [0, 2] is cut at the limit: dark below it, clear above (the plot box is the whole target, so the limit is the top row) */
  async function crossing() {
    const fig = await createFigure({ container, session })
    const ax = fig.axes()
    ax.xlim = [0, 2]; ax.ylim = [0, 2]
    fig.renderer.setClearColor(0xffffff, 1)
    ax.pathLines([[1, 0, 0, 1, 3, 0]], { color: '#000000', width: 3 })
    const at = await render(ax)
    fig.dispose()
    return at
  }

  /** log x and y; stems of the given x values (positions are log10 of the value on a log ruler), black, width 3, on a white clear colour */
  async function stems(xs: number[]) {
    const fig = await createFigure({ container, session })
    const ax = fig.axes()
    ax.setScale('x', 'log'); ax.setScale('y', 'log')
    ax.xlim = [0, 2]; ax.ylim = [0, 2]
    fig.renderer.setClearColor(0xffffff, 1)
    ax.pathLines(xs.map((x) => [Math.log10(x), 0, 0, Math.log10(x), 2, 0]), { color: '#000000', width: 3 })
    const at = await render(ax)
    fig.dispose()
    return Array.from({ length: W }, (_, x) => at(x, H >> 1))
  }

  it('a black stroke is black at its centre, and as wide as it says', async () => {
    const row = await stems([5])
    const dark = row.filter((v) => v < 255)
    expect(Math.min(...dark)).toBeLessThan(10)
    /* the width, in pixels, is the sum of the coverage: 3 (it was 1.5: the axes' clipping group cut the stroke to half) */
    const width = row.reduce((sum, v) => sum + (255 - v) / 255, 0)
    expect(width).toBeGreaterThan(2.5)
    expect(width).toBeLessThan(3.5)
  })

  it('coincident strokes are the colour of a single one', async () => {
    const single = await stems([5])
    const many = await stems([5, 5, 5])
    expect(many).toEqual(single)
  })

  it('a stroke crossing the limit is cut at it, by the GPU', async () => {
    const at = await crossing()
    const col = Array.from({ length: W }, (_, x) => at(x, H >> 1)).findIndex((v) => v < 10)
    expect(col).toBeGreaterThan(0)
    const dark = Array.from({ length: H }, (_, y) => at(col, y) < 10 ? 1 : 0)
    const rows = dark.reduce((a, b) => a + b, 0)
    /* the plot box leaves margins for the rulers, so the dark run is shorter than the target and has a clear row above and below it */
    expect(rows).toBeGreaterThan(20)
    expect(rows).toBeLessThan(H - 2)
    expect(dark[0]).toBe(0); expect(dark[H - 1]).toBe(0)
  })
})
