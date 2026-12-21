import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { gpuHarness, hasWebGPU, readback, type GpuHarness } from '../testing/gpu'
import { polarPlacement } from './polarPlacement'
import type { Placement } from './Placement'

/* eslint-disable @typescript-eslint/no-explicit-any */

/** Run `positionAt` for every address and bring the results back. */
async function evalPositions(h: GpuHarness, d: Placement): Promise<Float32Array> {
  const { attributeArray, Fn, instanceIndex, uint, int, If } = await import('three/tsl') as any
  const out = attributeArray(new Float32Array(d.count * 3), 'float')
  const kernel = Fn(() => {
    If(instanceIndex.lessThan(uint(d.count)), () => {
      const p: any = d.positionAt(instanceIndex)
      const b: any = int(instanceIndex).mul(int(3))
      out.element(b).assign(p.x)
      out.element(b.add(int(1))).assign(p.y)
      out.element(b.add(int(2))).assign(p.z)
    })
  })().compute(d.count)
  await h.renderer.computeAsync(kernel)
  return readback(h, out, d.count * 3)
}

describe('polarPlacement', () => {
  let h: GpuHarness
  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    h = await gpuHarness()
  })
  afterAll(() => h?.dispose())

  it('places cells at (r cos a, r sin a) of their centres, angle fastest, about the pole', async () => {
    // 4 angles over a full turn, 1 radius over [0, 2]: r = 1, angles pi/4, 3pi/4, 5pi/4, 7pi/4
    const d = polarPlacement([4, 1], { radius: [0, 2], center: [10, 0] })
    const p = await evalPositions(h, d)
    const s = Math.SQRT1_2
    const want = [[s, s], [-s, s], [-s, -s], [s, -s]]
    want.forEach(([x, y], i) => {
      expect(p[i * 3]).toBeCloseTo(10 + x, 5)
      expect(p[i * 3 + 1]).toBeCloseTo(y, 5)
      expect(p[i * 3 + 2]).toBe(0)
    })
  })

  it('positionAtUV runs u along the angle and v along the radius', async () => {
    const d = polarPlacement([4, 2], { radius: [1, 3], angle: [0, Math.PI] })
    const { attributeArray, Fn, instanceIndex, float, uint, If } = await import('three/tsl') as any
    const out = attributeArray(new Float32Array(2), 'float')
    const k = Fn(() => { If(instanceIndex.lessThan(uint(1)), () => { const q: any = d.positionAtUV(float(0.5), float(1)); out.element(0).assign(q.x); out.element(1).assign(q.y) }) })().compute(1)
    await h.renderer.computeAsync(k)
    const r = await readback(h, out, 2)
    expect(r[0]).toBeCloseTo(0, 5); expect(r[1]).toBeCloseTo(3, 5)
  })
})
