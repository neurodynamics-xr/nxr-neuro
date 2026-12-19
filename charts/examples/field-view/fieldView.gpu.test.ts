import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { page } from '@vitest/browser/context'
import { ChartSession, createFigure, loadColormapLibrary, type Figure, type Axes } from '../../src/index'
import { assertWebGPU, hasWebGPU } from '../../src/testing/gpu'
import { CAPTION, DEFAULT_SHOWN, FieldView, KEY_CSS, LAYERS, TISSUES, VIEWS, keyBand, loadScene, type Layer } from './fieldView'

declare const __FIELD_VIEW_EXPORT__: string
declare const __FIELD_VIEW_SHOTS__: string
declare const __NXR_COLORMAPS__: string

describe('the field of a cortical source, readable without the tissues', () => {
  let chart: ChartSession, figure: Figure, axes: Axes, wrapper: HTMLElement, keys: HTMLElement
  const gpuErrors: string[] = []
  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    await page.viewport(1100, 1000)
    chart = new ChartSession({ backgroundColor: 0xffffff }); await chart.init()
    assertWebGPU(chart.renderer)
    await loadColormapLibrary('default', __NXR_COLORMAPS__)
    ;(chart.renderer as any).backend.device.addEventListener('uncapturederror', (e: any) => gpuErrors.push(String(e.error?.message ?? e)))
    const style = document.createElement('style'); style.textContent = KEY_CSS; document.head.appendChild(style)
    wrapper = document.createElement('div'); Object.assign(wrapper.style, { width: '1000px', background: '#fff' })
    keys = document.createElement('div'); keys.className = 'keys'
    const caption = document.createElement('div'); caption.className = 'caption'; caption.textContent = CAPTION
    const container = document.createElement('div'); Object.assign(container.style, { width: '1000px', height: '800px' })
    wrapper.append(keys, caption, container)
    document.body.style.margin = '0'; document.body.appendChild(wrapper)
    figure = await createFigure({ container, session: chart, backgroundColor: 0xffffff })
    axes = figure.axes({ projection: '3d', upAxis: 'z' })
  })
  afterAll(() => { chart?.dispose(); wrapper?.remove() })

  const frames = async (n = 8) => {
    for (let k = 0; k < n; k++) await new Promise((r) => requestAnimationFrame(() => r(null)))
    await (chart.renderer as any).backend.device.queue.onSubmittedWorkDone()
  }
  const shot = async (name: string) => { if (__FIELD_VIEW_SHOTS__) await page.screenshot({ path: `${__FIELD_VIEW_SHOTS__}/${name}.png`, element: wrapper }) }
  const only = (view: FieldView, layers: Layer[]) => { for (const l of LAYERS) view.setShown(l, layers.includes(l)) }

  it('shows the field with every tissue off, each layer alone, and the tissues as outlines', async () => {
    const { scene, bytes } = await loadScene(__FIELD_VIEW_EXPORT__)
    const view = new FieldView(axes, scene, bytes)
    view.onChange = () => keyBand(view, keys)
    chart.start()
    for (let k = 0; k < scene.presets.length; k++) {
      view.draw(k)
      for (const l of LAYERS) expect(view.isShown(l), `${l} shown by default`).toBe(DEFAULT_SHOWN.includes(l))
      for (const t of TISSUES.filter((t) => t !== 'scalp')) expect(view.isShown(t), `${t} off by default`).toBe(false)
      const counts = view.counts()
      for (const layer of LAYERS) expect(counts[layer], `${layer} drawn`).toBeGreaterThan(0)
      expect(view.lineCounts.current, 'current lines').toBeGreaterThanOrEqual(150)
      expect(view.lineCounts.magnetic, 'closed field lines').toBeGreaterThanOrEqual(5)
      view.lookAtSource(); await frames(); await shot(`preset${k}-default`)
      view.lookAtSource(2.2); await frames(); await shot(`preset${k}-zoom`)
      for (const name of Object.keys(VIEWS).slice(1)) {
        view.showView(name); await frames(); await shot(`preset${k}-${name.split(/[ :]/)[0]}`)
      }
      view.showView('current and potential')
    }
    view.draw(0); view.lookAtSource()
    only(view, [...DEFAULT_SHOWN, ...TISSUES]); await frames(); await shot('preset0-tissues-on')
    expect(view.keys.potential!.high).toBeGreaterThan(0)
    expect(gpuErrors).toEqual([])
  })
})
