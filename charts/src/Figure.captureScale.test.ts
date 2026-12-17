import { describe, it, expect } from 'vitest'
import type { WebGPURenderer } from 'three/webgpu'
import { Figure, type AxesLike } from './Figure'

/** a k× capture tells every drawable k (what it sizes in pixels follows), and 1 restores — no device needed */
describe('Figure.setCaptureScale', () => {
  it('passes the achieved scale to every drawable of every axes', () => {
    const renderer = { setClearColor() {}, setPixelRatio() {}, setSize() {}, clear() {}, setViewport() {}, setScissor() {}, setScissorTest() {}, render() {}, autoClear: false, domElement: { style: {}, remove() {} } } as unknown as WebGPURenderer
    const container = { style: { position: 'relative' }, appendChild() {}, clientWidth: 100, clientHeight: 50 }
    const fig = new Figure(container as unknown as HTMLElement, { container: container as unknown as HTMLElement, renderer, pixelRatio: 1, renderOnDemand: true })
    const got: number[] = []
    const d = { setPixelScale: (k: number) => got.push(k) }
    const box = () => ({ left: 0, top: 0, w: 100, h: 50 })
    fig.addAxes({ drawables: [d, d], scene: {}, camera: {}, position: { left: 0, bottom: 0, width: 1, height: 1 }, update() {}, syncFrame() {}, viewportPx: box, plotBoxPx: box, overlayRedraw() {}, dispose() {} } as unknown as AxesLike)
    const k = fig.setCaptureScale(2)
    expect(got).toEqual([k, k]); expect(k).toBeGreaterThan(1)
    got.length = 0; fig.setCaptureScale(1)
    expect(got).toEqual([1, 1])
  })
})
