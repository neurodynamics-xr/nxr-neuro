/**
 * A Surface coloured by its scalar through the colormap states its range to the colorbar, like Image, Glyphs and PointSprites; not when it does not paint the scalar, is
 * faded out, hidden, categorical, domain-coloured or carries the host's own colours. And the colorbar takes a label (the field's unit).
 */
import { describe, it, expect } from 'vitest'
import { Surface } from './Surface'
import { AxesColorbar } from './AxesColorbar'

const key = (over: Record<string, unknown> = {}) =>
  (Surface.prototype.colorKey as () => [number, number] | null).call({
    visible: true, opacity: { value: 1 }, paintsScalar: true, _scalar: {}, _categorical: null, _placement: null, _colors: null, clim: () => [-3, 7], ...over,
  })

describe('Surface.colorKey', () => {
  it('is the clim of a surface painted by its scalar', () => {
    expect(key()).toEqual([-3, 7])
  })
  it('is null where the colormap does not colour the surface', () => {
    expect(key({ visible: false })).toBeNull()
    expect(key({ opacity: { value: 0 } })).toBeNull()
    expect(key({ paintsScalar: false })).toBeNull()
    expect(key({ _scalar: null })).toBeNull()
    expect(key({ _categorical: {} })).toBeNull()
    expect(key({ _placement: {} })).toBeNull()
    expect(key({ _colors: {} })).toBeNull()
  })
})

describe('AxesColorbar label', () => {
  it('writes the axes colorbarLabel up the side of the bar', () => {
    const made: Array<{ textContent: string; style: Record<string, string>; children: unknown[]; appendChild(c: unknown): void; replaceChildren(): void; remove(): void }> = []
    const element = () => {
      const e = { textContent: '', style: {} as Record<string, string>, children: [] as unknown[], appendChild(c: unknown) { this.children.push(c) }, replaceChildren() { this.children = [] }, remove() {} }
      made.push(e)
      return e
    }
    ;(globalThis as any).document = { createElement: element }
    const container = element()
    const bar = new AxesColorbar(container as any)
    const axes = {
      colorbar: true, colorbarLabel: 'T', colormap: '', yAxisRightVisible: false, colorbarClim: () => [0, 1] as [number, number],
      viewportPx: () => ({ left: 0, top: 0 }), plotBoxPx: () => ({ left: 0, top: 0, w: 10, h: 10 }),
    }
    try { bar.redraw(axes as any) } catch { /* the gradient needs a loaded colormap: the label is set before */ }
    const label = made.find(e => e.textContent === 'T')!
    expect(label).toBeTruthy()
    // beside the ticks, up the bar's height: never above the bar, where the axes' top margin clipped a long label
    expect(label.style.cssText).toContain('writing-mode:vertical-rl')
    expect(label.style.cssText).not.toContain('bottom:')
    expect((container.children[0] as { children: unknown[] }).children.at(-1)).toBe(label)
    delete (globalThis as any).document
  })
})
