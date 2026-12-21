import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { page } from '@vitest/browser/context'
import { ChartSession, loadColormapLibrary } from '../../src/index'
import { assertWebGPU, hasWebGPU } from '../../src/testing/gpu'
import { Surface } from '../../src/Surface'
import { Volume } from '../../src/Volume'
import { Image } from '../../src/Image'
import { drawAnalytic, drawFromDataset, layout } from './milestone'

declare const __NXR_NEURO__: string
declare const __NXR_DATASET__: { root: string; files: string[] }
declare const __NXR_SCREENSHOT__: string
declare const __NXR_COLORMAPS__: string

/** a dataset folder served by the test's server, copied into the origin-private file system, which the core is then granted (a picker cannot be
 *  clicked by a headless check) */
async function seeded(): Promise<FileSystemDirectoryHandle> {
  const root = await navigator.storage.getDirectory()
  await root.removeEntry('dataset', { recursive: true }).catch(() => {})
  const folder = await root.getDirectoryHandle('dataset', { create: true })
  for (const file of __NXR_DATASET__.files) {
    let at = folder
    const parts = file.split('/')
    for (const part of parts.slice(0, -1)) at = await at.getDirectoryHandle(part, { create: true })
    const out = await (await at.getFileHandle(parts.at(-1)!, { create: true })).createWritable()
    await out.write(await (await fetch(`${__NXR_DATASET__.root}/${file}`)).arrayBuffer())
    await out.close()
  }
  return folder
}

describe('the charts draw the core\'s objects', () => {
  let chart: ChartSession, container: HTMLElement, nxr: any
  const gpuErrors: string[] = []
  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    await page.viewport(1580, 480)   // the panels on screen: a canvas outside the page's viewport is not composited into the screenshot
    nxr = await (await import(/* @vite-ignore */ __NXR_NEURO__ + '/web.mjs')).nxrSession()
    chart = new ChartSession({ backgroundColor: 0xffffff }); await chart.init()
    assertWebGPU(chart.renderer)
    await loadColormapLibrary('default', __NXR_COLORMAPS__)
    ;(chart.renderer as any).backend.device.addEventListener('uncapturederror', (e: any) => gpuErrors.push(String(e.error?.message ?? e)))
    container = document.createElement('div')
    Object.assign(container.style, { display: 'flex', width: '1500px', height: '300px' })
    for (let k = 0; k < 5; k++) { const panel = document.createElement('div'); Object.assign(panel.style, { width: '300px', height: '300px' }); container.appendChild(panel) }
    document.body.appendChild(container)
  })
  afterAll(() => { chart?.dispose(); container?.remove() })

  it('A: analytic objects with fields by formula, and B: a dataset\'s surface and volume read from a folder', async () => {
    const { figures, axes } = await layout(chart, [...container.children] as HTMLElement[])
    const [sphereAxes, volumeAxes, datasetAxes, datasetVolumeAxes, datasetSlicesAxes] = axes
    const a = drawAnalytic(nxr, chart.renderer, sphereAxes!, volumeAxes!)
    expect(a.map((d) => d.values)).toEqual([2562, 24 * 24 * 24])
    expect(sphereAxes!.drawables.some((c) => c instanceof Surface)).toBe(true)
    expect(volumeAxes!.drawables.some((c) => c instanceof Volume)).toBe(true)
    const b = await drawFromDataset(nxr, chart.renderer, await seeded(), datasetAxes!, datasetVolumeAxes!, datasetSlicesAxes!)
    expect(b.slice(0, 2).map((d) => d.values)).toEqual([2562, 24 * 24 * 24])
    expect(b[2]!.values).toBe(3)   // the three slices, each made by the session
    expect(datasetAxes!.drawables.some((c) => c instanceof Surface)).toBe(true)
    expect(datasetVolumeAxes!.drawables.some((c) => c instanceof Volume)).toBe(true)
    expect(datasetSlicesAxes!.drawables.filter((c) => c instanceof Image).length).toBe(3)   // across k, j and i
    chart.start()   // the session's loop, as the page runs it: every figure painted each frame
    for (let frame = 0; frame < 10; frame++) await new Promise((r) => requestAnimationFrame(() => r(null)))
    await (chart.renderer as any).backend.device.queue.onSubmittedWorkDone()
    expect(gpuErrors).toEqual([])
    // the formulas and the slices ran on the TSL engine and were drawn from its buffers: the surface's colours ARE the engine's held buffer, and nothing was read back
    const engines = [...a, ...b].flatMap((d) => (d.engine ? [d.engine] : []))
    expect(engines.length).toBe(3)
    expect(engines.map((e) => e.reads)).toEqual([0, 0, 0])
    expect(engines.every((e) => e.dispatches > 0)).toBe(true)
    expect(engines.reduce((n, e) => n + e.programs, 0)).toBe(1 + 1 + 3)   // the sphere's formula, the volume's formula, and the three slices (one structure each: a different axis)
    const surface = sphereAxes!.drawables.find((c) => c instanceof Surface) as any
    expect(surface._scalar.value).toBe(a[0]!.engine!.held.wave!.attribute)   // one attribute: the chart's colour buffer is the engine's, no copy
    if (__NXR_SCREENSHOT__) await page.screenshot({ path: __NXR_SCREENSHOT__, element: container })
    for (const figure of figures) figure.dispose()
  })
})
