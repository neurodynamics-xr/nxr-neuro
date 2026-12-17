import { describe, it, expect, beforeAll, afterAll } from 'vitest'
// @ts-ignore — the browser context's module exists only under the browser runner
import { page } from '@vitest/browser/context'
import { ChartSession, createFigure } from '../../index'
import { assertWebGPU, hasWebGPU } from '../../testing/gpu'
import { runDescription, type Description } from './describedOperator'

/**
 * THE CHART READS THE RESULT : a mode synthesis (NC-028) run by the TSL engine on the chart session's own renderer; the surface's
 * colour reads the engine's storage attribute itself (the same object, no copy, nothing read back to draw it). One page check: the drawn frame is
 * written to `VITE_NXR_TSL_SCREENSHOT` when it is set.
 */
const W = 320, H = 320, side = 24, V = side * side, K = 3

describe('a surface chart draws the TSL engine result from its buffer', () => {
  let session: ChartSession, container: HTMLElement
  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    session = new ChartSession(); await session.init(); assertWebGPU(session.renderer)
    container = document.createElement('div'); Object.assign(container.style, { width: `${W}px`, height: `${H}px` }); document.body.appendChild(container)
  })
  afterAll(() => { session?.dispose(); container?.remove() })

  it('the surface colour attribute IS the engine result attribute, and redraws after a rerun', async () => {
    // a flat grid of side² vertices; three smooth "modes" (cosines over the grid) as the eigenvectors, column-major [V × K]
    const positions = new Float32Array(3 * V), faces: number[] = [], modes = new Float64Array(V * K)
    for (let r = 0; r < side; r++) for (let c = 0; c < side; c++) {
      const v = r + side * c, x = r / (side - 1), y = c / (side - 1)
      positions.set([x - 0.5, y - 0.5, 0], 3 * v)
      modes[v] = Math.cos(Math.PI * x); modes[v + V] = Math.cos(Math.PI * y); modes[v + 2 * V] = Math.cos(2 * Math.PI * x) * Math.cos(Math.PI * y)
      if (r < side - 1 && c < side - 1) faces.push(v, v + 1, v + side, v + 1, v + side + 1, v + side)
    }
    const coefficients = Float64Array.from([0.6, 0.3, 0.4])
    const space = (manifold: string, size: number) => ({ manifold, size, value: 'real' })
    const d: Description = {
      operator: { form: 'mode_synthesis', domain: space('modes', K), codomain: space('grid', V), words: {}, numbers: {}, arrays: { matrix: 'grid-modes' }, uniforms: {}, children: [] },
      arrays: { 'grid-modes': { dtype: 'float64', shape: [V, K], layout: 'F' } }, uniforms: {},
      input: { field: null, size: K, value: 'real' }, result: { field: 'synthesised', name: 'pattern', size: V, value: 'real' },
      precision: 'float32', tolerance: 1e-5, computed_where: 'webgpu',
    }
    const op = runDescription(session.renderer, d, { arrays: { 'grid-modes': modes }, input: coefficients })

    const fig = await createFigure({ container, session })
    const surface: any = fig.axes().surface(positions, Uint32Array.from(faces), { scalar: op.result.node, clim: [-1.3, 1.3], doubleSided: true, shading: 'unlit' })
    expect(surface._scalar.value).toBe(op.result.attribute)   // the chart's colour buffer is the engine's: one attribute, no copy
    fig.renderFrame()
    expect(op.reads).toBe(0)                                  // drawn without a read back

    const want = (a: Float64Array) => Float64Array.from({ length: V }, (_, v) => a[0]! * modes[v]! + a[1]! * modes[v + V]! + a[2]! * modes[v + 2 * V]!)
    const peak = (got: Float32Array, w: Float64Array) => got.reduce((e, g, i) => Math.max(e, Math.abs(g - w[i]!)), 0) / Math.max(...w.map(Math.abs))
    expect(peak(await op.read(), want(coefficients))).toBeLessThan(1e-5)

    const next = Float64Array.from([-0.2, 0.5, 0.8])           // the chart is the sink: a rerun on new coefficients redraws from the same buffer
    op.setInput(next); op.run(); fig.renderFrame()
    expect(peak(await op.read(), want(next))).toBeLessThan(1e-5)
    expect(surface._scalar.value).toBe(op.result.attribute)
    const path = (import.meta as any).env?.VITE_NXR_TSL_SCREENSHOT
    if (path) { await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))); await page.screenshot({ path, element: container }) }
    fig.dispose()
  })
})
