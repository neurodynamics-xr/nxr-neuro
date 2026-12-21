import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { gpuHarness, hasWebGPU, readback, type GpuHarness } from './testing/gpu'
import { domainColour, domainColourCPU } from './domain-colour'

/* eslint-disable @typescript-eslint/no-explicit-any */
describe('domain colouring — the colour node against its CPU twin', () => {
  let h: GpuHarness
  beforeAll(async () => { expect(await hasWebGPU()).toBe(true); h = await gpuHarness() })
  afterAll(() => h?.dispose())

  it('equals domainColourCPU (decoded to linear) over a grid of (phase, weight), to float32', async () => {
    const { attributeArray, Fn, instanceIndex, uint, If } = await import('three/tsl') as any
    const NP = 48, NW = 11, N = NP * NW, ph = new Float32Array(N), wt = new Float32Array(N)
    for (let i = 0; i < NP; i++) for (let j = 0; j < NW; j++) { ph[i * NW + j] = -7 + (14 * i) / (NP - 1); wt[i * NW + j] = j / (NW - 1) }
    const P = attributeArray(ph, 'float'), Wt = attributeArray(wt, 'float'), out = attributeArray(new Float32Array(3 * N), 'float')
    const kernel = Fn(() => {
      If(instanceIndex.lessThan(uint(N)), () => {
        const c = domainColour(P.element(instanceIndex), Wt.element(instanceIndex))
        for (let q = 0; q < 3; q++) out.element(instanceIndex.mul(uint(3)).add(uint(q))).assign(c.element(q))
      })
    })().compute(N)
    await h.renderer.computeAsync(kernel)
    const got = await readback(h, out, 3 * N)
    let worst = 0
    for (let k = 0; k < N; k++) { const want = domainColourCPU(ph[k]!, wt[k]!).map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)); for (let q = 0; q < 3; q++) worst = Math.max(worst, Math.abs(got[3 * k + q]! - want[q]!)) }
    expect(worst).toBeLessThan(2e-4)
  })
})
