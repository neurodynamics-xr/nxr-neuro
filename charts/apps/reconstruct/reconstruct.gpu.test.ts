import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { page } from '@vitest/browser/context'
import { ChartSession, loadColormapLibrary } from '../../src/index'
import { assertWebGPU, hasWebGPU } from '../../src/testing/gpu'
import { ReconstructApp } from './app'

declare const __NXR_NEURO__: string
declare const __NXR_SCREENSHOT__: string
declare const __NXR_COLORMAPS__: string

/** a synthetic subject, made in the page's private file system: a volume of 48 cubed 4 mm voxels holding a bright shell (a stand-in for cortex) */
async function syntheticSubject(nxr: any): Promise<string> {
  const top = await navigator.storage.getDirectory()
  await top.removeEntry('reconstruct-check', { recursive: true }).catch(() => {})
  const g = await nxr.grant(await top.getDirectoryHandle('reconstruct-check', { create: true }), { mode: 'write' })
  await nxr.create_dataset(g.root); await nxr.create_subject(g.root, 'S1')
  const session = new nxr.Session(); await session.open_subject_io(g.root, 'S1')
  const n = 48
  const lattice = nxr.Manifold.volume([n, n, n], { voxel_to_mm: [4, 0, 0, -94, 0, 4, 0, -94, 0, 0, 4, -94, 0, 0, 0, 1], name: 'lattice' })
  const values = new Float32Array(n * n * n)
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) {
    const r = Math.hypot(4 * i - 94, 4 * j - 94, 4 * k - 94)
    values[(i * n + j) * n + k] = Math.exp(-((r - 68) ** 2) / 60) + 0.05 * Math.exp(-(r ** 2) / 2000)
  }
  await session.store_io(nxr.Field.made(lattice, values, 'intensity'), 'intensity')
  return g.root
}

describe('the reconstruction app', () => {
  let chart: ChartSession, nxr: any, grid: HTMLElement
  const gpuErrors: string[] = []
  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    await page.viewport(1000, 1000)
    nxr = await (await import(/* @vite-ignore */ __NXR_NEURO__ + '/web.mjs')).nxrSession()
    chart = new ChartSession({ backgroundColor: 0x000000 }); await chart.init()
    assertWebGPU(chart.renderer)
    await loadColormapLibrary('default', __NXR_COLORMAPS__)
    ;(chart.renderer as any).backend.device.addEventListener('uncapturederror', (e: any) => gpuErrors.push(String(e.error?.message ?? e)))
    grid = document.createElement('div')
    Object.assign(grid.style, { display: 'grid', gridTemplate: '480px 480px / 480px 480px', gap: '2px', width: '962px' })
    for (let k = 0; k < 4; k++) grid.appendChild(document.createElement('div'))
    document.body.appendChild(grid)
  })
  afterAll(() => { chart?.dispose(); grid?.remove() })

  it('opens a volume, reconstructs surfaces, shows their level curves on the slices and saves them back', async () => {
    const root = await syntheticSubject(nxr)
    const els = [...grid.children] as HTMLElement[]
    const app = await ReconstructApp.create(nxr, chart, { slices: [els[0]!, els[1]!, els[2]!], view3d: els[3]! }, __NXR_NEURO__ + '/web.mjs',
      new Worker(new URL('../../src/views/sessionWorker.ts', import.meta.url), { type: 'module' }))
    const inventory = await app.inventory(root)
    expect(inventory).toEqual([{ subject: 'S1', volumes: [{ name: 'lattice', fields: ['intensity'] }] }])
    await app.open(root, { subject: 'S1', volume: 'lattice', field: 'intensity' })
    expect(app.viewer!.shape).toEqual([48, 48, 48])
    app.onProgress((p) => console.log('progress', p.map((x) => `${x.name}:${x.state}`).join(' | ')))
    const progress = await app.run()
    console.log('steps', progress.map((p) => `${p.name} [${p.engine}] ${p.ms?.toFixed(0)} ms`).join('; '))
    expect(progress.map((p) => p.state)).toEqual(['done', 'done', 'done', 'done'])
    for (let frame = 0; frame < 10; frame++) await new Promise((r) => requestAnimationFrame(() => r(null)))
    // the surfaces cross the centre slices: their level curves are drawn in every view
    const curves = app.overlay!.lastSegments
    console.log('level curve segments', JSON.stringify(curves))
    for (const name of ['white', 'pial']) for (const n of curves[name]!) expect(n).toBeGreaterThan(20)
    await (chart.renderer as any).backend.device.queue.onSubmittedWorkDone()
    expect(gpuErrors).toEqual([])
    if (__NXR_SCREENSHOT__) await page.screenshot({ path: `${__NXR_SCREENSHOT__}/reconstruct-centre.png`, element: grid })
    // moving the crosshair moves the curves (the slice and its curve follow)
    app.viewer!.moveTo([24, 24, 34])
    app.overlay!.refresh()
    for (let frame = 0; frame < 5; frame++) await new Promise((r) => requestAnimationFrame(() => r(null)))
    console.log('after move', JSON.stringify(app.overlay!.lastSegments), 'slice move ms', app.viewer!.lastMoveMs.toFixed(1))
    if (__NXR_SCREENSHOT__) await page.screenshot({ path: `${__NXR_SCREENSHOT__}/reconstruct-moved.png`, element: grid })
    // save: first without replace, then a second save asks (conflicts) and replaces
    const saver = app.saver(), items = app.items()
    expect(await saver.conflicts(items)).toEqual([])
    const first = await saver.save(items, { replace: false })
    expect(first.stored).toEqual(['field:thickness', 'manifold:pial', 'manifold:white'])
    const again = app.items()
    const clash = await saver.conflicts(again)
    expect(clash.sort()).toEqual(['field:thickness', 'manifold:pial', 'manifold:white'])
    const second = await saver.save(again, { replace: true })
    expect(second.replaced.sort()).toEqual(clash)
    const dataset = await nxr.open_dataset_io(root)
    const subject = await dataset.subject_io('S1')
    const manifolds = (await subject.manifolds_io()).map((m: any) => m.name).sort()
    expect(manifolds).toEqual(['lattice', 'pial', 'white'])
    expect((await subject.fields_io()).map((f: any) => f.name).sort()).toEqual(['intensity', 'lattice placement', 'thickness'])   // the volume's placement is kept with it
    app.close()
  }, 100000)
})
