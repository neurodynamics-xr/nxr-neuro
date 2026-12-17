import { describe, it, expect } from 'vitest'
import type { WebGPURenderer } from 'three/webgpu'
import { Figure } from './Figure'

describe('Figure.background', () => {
  it('clears the renderer to the new colour and keeps it', () => {
    const clears: Array<[number, number]> = []
    const renderer = { setClearColor: (c: number, a: number) => clears.push([c, a]), setPixelRatio() {}, setSize() {}, domElement: { style: {}, remove() {} } } as unknown as WebGPURenderer
    const container = { style: { position: 'relative' }, appendChild() {}, clientWidth: 100, clientHeight: 50 }
    const fig = new Figure(container as unknown as HTMLElement, { container: container as unknown as HTMLElement, renderer, pixelRatio: 1, renderOnDemand: true, backgroundColor: 0x112233 })
    expect(fig.background).toBe(0x112233)
    fig.background = 0xffffff
    expect(fig.background).toBe(0xffffff)
    expect(clears.at(-1)).toEqual([0xffffff, 1])
  })
})
