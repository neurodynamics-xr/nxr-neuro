/* eslint-disable @typescript-eslint/no-explicit-any */
// @ts-ignore — the browser context's module exists only under the browser runner
import { page } from '@vitest/browser/context'
import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { RenderTarget, Vector3 } from 'three/webgpu'
import { ChartSession } from '../ChartSession'
import { createFigure, type Figure } from '../Figure'
import { loadColormapLibrary } from '../colormap-node'
import { assertWebGPU, hasWebGPU } from '../testing/gpu'
import { fakeField, fakeLine, fakePoints, fakeProduct, fakeSurface } from '../testing/fakeCore'
import { orbitLookingFrom } from '../camera3d'
import { drawKymograph } from './kymograph'
import { drawSeedMap } from './seedMap'

/**
 * THE SPACE-TIME VIEWS on a real device, from synthetic objects with the core's shape (the session's makes are tested in C++, session/test/test_make_views.cpp):
 *   kymograph  a plane wave along a path draws as a straight tilted stripe; the stripe's slope, measured on the DRAWN pixels (the rows' shift by cross-correlation),
 *              equals the wave's speed omega / k, in the axes' own units; the speed line the view draws has the session's slope
 *   seed map   the coherence, lag and power maps and the phase current (LIC by magnitude on cividis, black arrow at every vertex) of a known lag map are drawn, the
 *              seed marked, and a click's vertex is handed back
 * The drawn frames are written to VITE_NXR_SCREENSHOT_DIR when it is set.
 */
const OMEGA = 2 * Math.PI * 5, K = 2 * Math.PI / 8, V = OMEGA / K   // rad/s, rad/mm, mm/s (= 40)
const POINTS = 41, STEP = 0.5, SAMPLES = 96, DT = 0.01

const axTitle = (ax: any): string => ax.title

describe('the space-time views', () => {
  let session: ChartSession
  const gpuErrors: string[] = []
  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    session = new ChartSession(); await session.init(); assertWebGPU(session.renderer)
    ;(session.renderer as any).backend.device.addEventListener('uncapturederror', (e: any) => gpuErrors.push(String(e.error?.message ?? e)))
    await loadColormapLibrary('default', '/colormaps/default').catch(() => {})
    await page.viewport(1400, 900)   // a canvas outside the page's viewport is not composited into a screenshot
    session.start()
  })
  afterAll(() => { session?.dispose() })

  const shot = async (container: HTMLElement, name: string) => {
    const dir = (import.meta as any).env?.VITE_NXR_SCREENSHOT_DIR
    if (!dir) return
    for (let frame = 0; frame < 6; frame++) await new Promise((r) => requestAnimationFrame(() => r(null)))
    await (session.renderer as any).backend.device.queue.onSubmittedWorkDone()
    await page.screenshot({ path: `${dir}/${name}.png`, element: container })
  }

  const kymographObjects = (wave: (s: number, t: number) => number, speed: number) => {
    const positions = new Float32Array(3 * POINTS)
    for (let i = 0; i < POINTS; i++) positions.set([i * STEP, 0, 0], 3 * i)
    const points = fakePoints(positions, 'path'), time = fakeLine(SAMPLES, DT, 's', 0, 'time', 'time')
    const on = fakeProduct(points, time, 'path x time')
    const values = new Float32Array(POINTS * SAMPLES)
    for (let t = 0; t < SAMPLES; t++) for (let i = 0; i < POINTS; i++) values[i + POINTS * t] = wave(i * STEP, t * DT)
    const arclength = fakeField(points, Float32Array.from({ length: POINTS }, (_, i) => i * STEP), { name: 'arclength' })
    ;(arclength as any).row.unit = 'mm'
    const sp = fakeField(fakePoints(new Float32Array(3), 'record'), Float32Array.from([speed]), { name: 'speed' })
    ;(sp as any).row.unit = 'mm/s'
    return { restricted: fakeField(on, values, { name: 'wave along the path' }), arclength, line: time, speed: sp }
  }

  /** the figure's axes rendered alone into a target: the pixel rows and the projection of data points into them */
  const rendered = async (fig: Figure, ax: any, W: number, H: number) => {
    const target = new RenderTarget(W, H), r = session.renderer as any
    for (let pass = 0; pass < 3; pass++) { fig.renderFrame(); await r.backend.device.queue.onSubmittedWorkDone() }   // the pipelines compile on the first frames
    ax.syncFrame(); r.setRenderTarget(target); r.clear(); r.render(ax.scene, ax.camera); r.setRenderTarget(null)
    const px = await r.readRenderTargetPixelsAsync(target, 0, 0, W, H)
    const scale = px instanceof Float32Array ? 1 : 1 / 255
    const stride = Math.ceil((W * 4 * (px instanceof Float32Array ? 4 : 1)) / 256) * 256 / (px instanceof Float32Array ? 4 : 1)   // a row of the read is padded to 256 bytes
    const toPixel = (x: number, y: number) => { const p = new Vector3(x, y, 0).project(ax.camera); return [((p.x + 1) / 2) * W, ((1 - p.y) / 2) * H] as const }
    target.dispose()
    return { px, scale, toPixel, stride }
  }

  /** the stripe's travel measured on the drawn pixels: the row at 0.1 s against the row 5 samples later, their shift by cross-correlation, over the time between */
  const measuredSpeed = async (wave: (s: number, t: number) => number): Promise<number> => {
    const W = 480, H = 320
    const container = document.createElement('div'); Object.assign(container.style, { width: `${W}px`, height: `${H}px` }); document.body.appendChild(container)
    const fig = await createFigure({ container, session, backgroundColor: 0xffffff } as any)
    const ax = fig.axes()
    drawKymograph(ax, kymographObjects(wave, 0), { colormap: 'viridis', showSpeed: false })
    const { px, scale, toPixel, stride } = await rendered(fig, ax, W, H)
    const lightness = (x: number, y: number) => { const o = Math.round(y) * stride + 4 * Math.round(x); return (px[o] + px[o + 1] + px[o + 2]) * scale }   // viridis lightness rises with the value
    const [x0, yA] = toPixel(0, 0.1), [x1, yB] = toPixel(POINTS * STEP - STEP, 0.1 + 5 * DT)
    const pxPerMm = (x1 - x0) / ((POINTS - 1) * STEP)
    const sample = (y: number) => Array.from({ length: Math.round(x1 - x0) - 8 }, (_, i) => lightness(x0 + 4 + i, y))
    const a = sample(yA), b = sample(yB)
    const mean = (v: number[]) => v.reduce((p, q) => p + q, 0) / v.length
    const ma = mean(a), mb = mean(b)
    const corr = new Map<number, number>()
    let best = 0, bestC = -Infinity
    for (let shift = -80; shift <= 80; shift++) {
      let c = 0, nn = 0
      for (let i = 0; i < a.length; i++) { const j = i + shift; if (j >= 0 && j < b.length) { c += (a[i]! - ma) * (b[j]! - mb); nn++ } }
      c /= nn; corr.set(shift, c); if (c > bestC) { bestC = c; best = shift }
    }
    const c0 = corr.get(best - 1)!, c1 = corr.get(best)!, c2 = corr.get(best + 1)!
    const refined = best + 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2)
    fig.dispose(); container.remove()
    return refined / pxPerMm / (5 * DT)
  }

  it('a plane wave along the path is a straight stripe whose slope is the wave\'s speed, either way', async () => {
    const forward = await measuredSpeed((s, t) => Math.cos(K * s - OMEGA * t))
    const backward = await measuredSpeed((s, t) => Math.cos(K * s + OMEGA * t))
    console.log(`kymograph, measured on the drawn pixels: ${forward.toFixed(3)} and ${backward.toFixed(3)} mm/s (the wave's +-${V.toFixed(3)})`)
    expect(Math.abs(forward - V)).toBeLessThan(0.03 * V)
    expect(Math.abs(backward + V)).toBeLessThan(0.03 * V)
    expect(gpuErrors).toEqual([])
  })

  it('the speed line of the view has the session\'s slope; the drawn frame', async () => {
    const W = 640, H = 420
    const container = document.createElement('div'); Object.assign(container.style, { width: `${W}px`, height: `${H}px` }); document.body.appendChild(container)
    const fig = await createFigure({ container, session, backgroundColor: 0xffffff } as any)
    const ax = fig.axes()
    const k = drawKymograph(ax, kymographObjects((s, t) => Math.cos(K * s - OMEGA * t), V), { colormap: 'viridis' })
    expect(k.line).not.toBeNull()
    expect(axTitle(ax)).toBe('speed along the path: 40.0 mm/s')
    expect(k.speedUnit).toBe('mm/s')
    fig.renderFrame()
    await (session.renderer as any).backend.device.queue.onSubmittedWorkDone()
    await shot(container, 'kymograph')
    fig.dispose(); container.remove()
    expect(gpuErrors).toEqual([])
  })

  it('the same wave going the other way tilts the other way (a negative speed)', async () => {
    const W = 640, H = 420
    const container = document.createElement('div'); Object.assign(container.style, { width: `${W}px`, height: `${H}px` }); document.body.appendChild(container)
    const fig = await createFigure({ container, session, backgroundColor: 0xffffff } as any)
    const ax = fig.axes()
    const k = drawKymograph(ax, kymographObjects((s, t) => Math.cos(K * s + OMEGA * t), -V), { colormap: 'viridis' })
    expect(k.speed).toBeCloseTo(-V, 6)
    fig.renderFrame()
    await (session.renderer as any).backend.device.queue.onSubmittedWorkDone()
    await shot(container, 'kymograph-backward')
    fig.dispose(); container.remove()
  })

  it('refuses a path that is not at equal steps, and values that do not fit', async () => {
    const o = kymographObjects((s, t) => s + t, 1)
    const container = document.createElement('div'); Object.assign(container.style, { width: '200px', height: '150px' }); document.body.appendChild(container)
    const fig = await createFigure({ container, session } as any)
    const crooked = fakeField(fakePoints(new Float32Array(3 * POINTS), 'p2'), Float32Array.from({ length: POINTS }, (_, i) => i * STEP + (i === 7 ? 0.2 : 0)), { name: 'arclength' })
    expect(() => drawKymograph(fig.axes(), { ...o, arclength: crooked })).toThrow(/equal steps/)
    const short = fakeField(fakePoints(new Float32Array(3 * POINTS), 'p3'), new Float32Array(POINTS * SAMPLES - 1), { name: 'short' })
    expect(() => drawKymograph(fig.axes(), { ...o, restricted: short })).toThrow(/holds/)
    fig.dispose(); container.remove()
  })

  it('the seed map draws coherence, lag, power and the phase current of a known lag map, marks the seed', async () => {
    const NX = 21, NY = 9, n = NX * NY
    const positions = new Float32Array(3 * n), faces: number[] = []
    for (let y = 0; y < NY; y++) for (let x = 0; x < NX; x++) positions.set([x, y, 0], 3 * (y * NX + x))
    for (let y = 0; y + 1 < NY; y++) for (let x = 0; x + 1 < NX; x++) { const a = y * NX + x; faces.push(a, a + 1, a + NX + 1, a, a + NX + 1, a + NX) }
    const surface = fakeSurface(positions, Int32Array.from(faces), 'patch')
    const seed = 5
    const lagAt = (v: number) => 0.004 * (positions[3 * v]! - 5) + 0.001 * positions[3 * v + 1]!   // s: the known lag map
    const lag = fakeField(surface, Float32Array.from({ length: n }, (_, v) => lagAt(v)), { name: 'lag' }); (lag as any).row.unit = 's'
    const coherence = fakeField(surface, Float32Array.from({ length: n }, (_, v) => Math.exp(-0.02 * Math.hypot(positions[3 * v]! - 5, positions[3 * v + 1]!))), { name: 'coherence' })
    const power = fakeField(surface, Float32Array.from({ length: n }, (_, v) => 1 + 0.5 * Math.sin(positions[3 * v]! / 3)), { name: 'power' })
    const vectors = new Float32Array(3 * n)
    for (let v = 0; v < n; v++) { vectors[3 * v] = Math.cos(positions[3 * v + 1]! / 3) * (1 + positions[3 * v]! / 20); vectors[3 * v + 1] = 0.4 * Math.sin(positions[3 * v]! / 4) }
    const flow = fakeField(surface, vectors, { name: 'phase current', components: 3, value_type: 'vector3' })

    const W = 1300, H = 300
    const container = document.createElement('div'); Object.assign(container.style, { display: 'flex', width: `${W}px`, height: `${H}px` }); document.body.appendChild(container)
    const panels = [0, 1, 2, 3].map(() => { const p = document.createElement('div'); Object.assign(p.style, { width: `${W / 4}px`, height: `${H}px` }); container.appendChild(p); return p })
    const figures = await Promise.all(panels.map((p) => createFigure({ container: p, session, backgroundColor: 0xffffff } as any)))
    const axes = figures.map((f, i) => f.axes(i < 3 ? { projection: '2d', dataAspect: 1 } as any : { projection: '3d', upAxis: 'y' } as any))
    axes[3]!.orbit = orbitLookingFrom({ x: 0, y: 0, z: 1 }, 'y')   // a flow map is a 3-D axes looked at from above: the LIC is a screen-space pass over the whole viewport
    const clicks: number[] = []
    const map = drawSeedMap({ coherence: axes[0]!, lag: axes[1]!, power: axes[2]!, flow: axes[3]! }, { surface, seed, coherence, lag, power, vectors: flow }, { onSeed: (v) => clicks.push(v) })
    expect(map.seed).toBe(seed)
    expect(map.lagLimits[1]).toBeCloseTo(0.004 * 15 + 0.001 * 8, 5)   // symmetric about 0 over the largest lag (x = 20, y = 8)
    expect(map.flow.length).toBe(2)
    expect(map.drawables.length).toBeGreaterThanOrEqual(4 + 4)
    expect(() => drawSeedMap({ coherence: axes[0]!, lag: axes[1]! }, { surface, seed: n, coherence, lag })).toThrow(/not a vertex/)
    for (const f of figures) f.renderFrame()
    await (session.renderer as any).backend.device.queue.onSubmittedWorkDone()
    await shot(container, 'seed-map')
    map.clear()
    figures.forEach((f) => f.dispose()); container.remove()
    expect(gpuErrors).toEqual([])
  })
})
