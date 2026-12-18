import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { page } from '@vitest/browser/context'
import { ChartSession, createFigure, loadColormapLibrary, type Figure, type Axes } from '../../src/index'
import { assertWebGPU, hasWebGPU } from '../../src/testing/gpu'
import { FieldView, LAYERS, loadScene, type Layer } from './fieldView'

declare const __FIELD_VIEW_EXPORT__: string
declare const __FIELD_VIEW_SHOTS__: string
declare const __NXR_COLORMAPS__: string

describe('the field of a cortical source, from the source to the sensors', () => {
  let chart: ChartSession, figure: Figure, axes: Axes, container: HTMLElement
  const gpuErrors: string[] = []
  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    await page.viewport(1100, 900)
    chart = new ChartSession({ backgroundColor: 0xffffff }); await chart.init()
    assertWebGPU(chart.renderer)
    await loadColormapLibrary('default', __NXR_COLORMAPS__)
    ;(chart.renderer as any).backend.device.addEventListener('uncapturederror', (e: any) => gpuErrors.push(String(e.error?.message ?? e)))
    container = document.createElement('div'); Object.assign(container.style, { width: '1000px', height: '800px' })
    document.body.style.margin = '0'; document.body.appendChild(container)
    figure = await createFigure({ container, session: chart, backgroundColor: 0xffffff })
    axes = figure.axes({ projection: '3d', upAxis: 'z' })
  })
  afterAll(() => { chart?.dispose(); container?.remove() })

  const frames = async (n = 8) => {
    for (let k = 0; k < n; k++) await new Promise((r) => requestAnimationFrame(() => r(null)))
    await (chart.renderer as any).backend.device.queue.onSubmittedWorkDone()
  }
  const shot = async (name: string) => { if (__FIELD_VIEW_SHOTS__) await page.screenshot({ path: `${__FIELD_VIEW_SHOTS__}/${name}.png`, element: container }) }

  it('draws every layer of each source, and each layer switches off and on', async () => {
    const { scene, bytes } = await loadScene(__FIELD_VIEW_EXPORT__)
    const view = new FieldView(axes, scene, bytes)
    chart.start()
    for (let k = 0; k < scene.presets.length; k++) {
      view.draw(k)
      await frames()
      const counts = view.counts()
      for (const layer of LAYERS) expect(counts[layer], `${layer} drawn`).toBeGreaterThan(0)
      await shot(`preset${k}-default`)
      axes.orbit = { az: -1.2, el: 0.35, zoom: 2.2 }; await frames(); await shot(`preset${k}-zoom`)
      view.lookAcrossSlice(); await frames(); await shot(`preset${k}-across`); axes.orbit = { az: -0.9, el: 0.5, zoom: 1 }
    }
    view.draw(0)
    for (const layer of LAYERS) view.setShown(layer as Layer, true)
    await frames(); await shot('preset0-all')
    for (const layer of LAYERS) view.setShown(layer as Layer, false)
    await frames(); await shot('preset0-none')
    for (const layer of ['scalp', 'slice', 'J lines'] as Layer[]) view.setShown(layer, true)
    await frames(); await shot('preset0-scalp-slice-jlines')
    for (const layer of LAYERS) view.setShown(layer as Layer, false)
    for (const layer of ['helmet', 'sensors', 'electrodes', 'B', 'B lines'] as Layer[]) view.setShown(layer, true)
    await frames(); await shot('preset0-sensors')
    for (const layer of LAYERS) view.setShown(layer as Layer, false)
    for (const layer of ['cortex', 'inner skull', 'outer skull', 'scalp'] as Layer[]) view.setShown(layer, true)
    for (const layer of ['cortex', 'inner skull', 'outer skull'] as Layer[]) view.setShown(layer, false)
    view.setShown('cortex', true); axes.orbit = { az: -1.2, el: 0.35, zoom: 1.6 }; await frames(); await shot('preset0-cortex')
    view.setShown('cortex', false); view.setShown('outer skull', true); view.setShown('scalp', false); await frames(); await shot('preset0-outer-skull')
    expect(view.ranges.potential!.high).toBeGreaterThan(0)
    expect(gpuErrors).toEqual([])
  })
})
