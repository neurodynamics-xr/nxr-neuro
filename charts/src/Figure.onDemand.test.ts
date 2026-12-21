import { describe, it, expect } from 'vitest'
import type { WebGPURenderer } from 'three/webgpu'
import { Figure } from './Figure'

/** A renderer stand-in with what an EMPTY figure's frame touches — no device needed. */
function figure(renderOnDemand: boolean): { fig: Figure; container: { clientWidth: number; clientHeight: number } } {
  const renderer = {
    setClearColor() {}, setPixelRatio() {}, setSize() {}, clear() {},
    domElement: { style: {}, remove() {} },
  } as unknown as WebGPURenderer
  const container = { style: { position: 'relative' }, appendChild() {}, clientWidth: 100, clientHeight: 50 }
  const fig = new Figure(container as unknown as HTMLElement, { container: container as unknown as HTMLElement, renderer, pixelRatio: 1, renderOnDemand })
  return { fig, container }
}

describe('Figure.renderOnDemand', () => {
  it('paints every frame when off (the default)', () => {
    const { fig } = figure(false)
    fig.renderFrame()
    expect(fig.needsFrame()).toBe(true)
  })

  it('paints once, then only on an invalidation, a resize or a request', () => {
    const { fig, container } = figure(true)
    expect(fig.needsFrame()).toBe(true)          // the first frame
    fig.renderFrame()
    expect(fig.needsFrame()).toBe(false)         // nothing changed

    fig.invalidate()                             // any drawable setter does this
    expect(fig.needsFrame()).toBe(true)
    fig.renderFrame()
    expect(fig.needsFrame()).toBe(false)

    container.clientWidth = 200                  // a resize
    expect(fig.needsFrame()).toBe(true)
    fig.renderFrame()

    fig.requestRender()                          // a write the charts cannot see
    expect(fig.needsFrame()).toBe(true)
    fig.renderFrame()
    expect(fig.needsFrame()).toBe(false)
  })
})
