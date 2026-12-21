import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { page } from '@vitest/browser/context'
import { ChartSession, loadColormapLibrary } from '../../src/index'
import { assertWebGPU, hasWebGPU } from '../../src/testing/gpu'
import { ReconstructApp } from './app'
import { NativeSession } from './nativeSession'
import { runStoredOnPage } from './nativePipelines'
import { viewsFor, type AppContext } from './viewTable'
import { WindowArea } from './windows'
import { RuntimeSource, MAKERS } from './runtime'

declare const __NXR_NEURO__: string
declare const __NXR_SCREENSHOT__: string
declare const __NXR_COLORMAPS__: string
declare const __NXR_NATIVE__: boolean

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

  // THE PAGE ENGINE: a stored composition of the synthetic subject (synthetic_subject.py) described by the core in the native session, run by the TSL engine on the
  // chart's renderer, against the C++ engine's result stored beside it (a channel map of 3 to 64 channels takes the tiled kernel); the result made a field there
  it.runIf(__NXR_NATIVE__)('runs a stored composition the core describes on the TSL engine, as the C++ engine does, and gives the result back to the native session', async () => {
    const native = new NativeSession()
    await native.open('S1')
    const objects = await native.objects('S1'), named = (n: string) => objects.fields.find((f) => f.name === n)!
    const run = await runStoredOnPage(chart.renderer, native, { subject: 'S1', composition: 'tiny composition', inputs: { image: named('tiny image').id }, bindings: { floor: 0.5 } },
      ['total'], ['total'])
    console.log('page run', JSON.stringify(run.record))
    const want = (await native.array(named('tiny expected').id, 'values')).values as Float32Array, got = run.values.total!
    expect(got.length).toBe(want.length)
    let peak = 0, err = 0
    for (let k = 0; k < want.length; k++) { peak = Math.max(peak, Math.abs(want[k]!)); err = Math.max(err, Math.abs(got[k]! - want[k]!)) }
    expect(err / peak).toBeLessThan(2e-5)
    expect(run.record.reads).toBe(1)
    expect(run.held.total!.channels).toBe(2)
    const back = (await native.fieldFromValues(run.held.total!.manifold, 'tiny total from the page', got, 2, 'vector2')).made[0]!
    expect(Array.from((await native.array(back.id, 'values')).values as Float32Array)).toEqual(Array.from(got))
    await expect(native.describeStored({ subject: 'S1', composition: 'tiny composition', inputs: { image: named('tiny image').id } })).rejects.toThrow(/floor/)   // a binding not given
  }, 100000)

  // THE NATIVE HALF: a synthetic subject served by the app's server (native.setup.ts); the fit runs in the native core, the page shows its surfaces
  it.runIf(__NXR_NATIVE__)('lists the subject by attributes, opens its views and runs the fit in the native core', async () => {
    const native = new NativeSession()
    const state = await native.state()
    expect(state.containers).toEqual(['S1'])
    const objects = await native.objects('S1')
    // the association table: every object's views from its attributes alone
    const area = new WindowArea(grid)
    const context: AppContext = { nxr, chart, native, source: native, runtime: new RuntimeSource(nxr), container: 'S1', objects, area, moduleUrl: __NXR_NEURO__ + '/web.mjs', statedUnit: () => '', say: () => {} }
    const named = (n: string) => [...objects.manifolds, ...objects.fields].find((o) => o.name === n)!
    expect(viewsFor(named('lattice'), context).map((r) => r.view)).toEqual(['slices of a field on it', 'card (its attributes and arrays)'])
    expect(viewsFor(named('intensity'), context).map((r) => r.view)).toEqual(['slices and 3-D, with the reconstruction', 'card (its attributes and arrays)'])
    expect(viewsFor(named('start_lh_white'), context).map((r) => r.tool)).toEqual(['geometry', 'space-time', 'any object'])
    // a surface opens in a window that closes; its attribute card and its layers come with it
    await viewsFor(named('start_lh_white'), context)[0]!.open(named('start_lh_white'), context)
    expect(area.windows.size).toBe(1)
    area.closeAll()
    expect(area.windows.size).toBe(0)

    const els = [...grid.children].slice(0, 4) as HTMLElement[]
    const app = await ReconstructApp.create(nxr, chart, { slices: [els[0]!, els[1]!, els[2]!], view3d: els[3]! }, __NXR_NEURO__ + '/web.mjs',
      new Worker(new URL('../../src/views/sessionWorker.ts', import.meta.url), { type: 'module' }), 'fit')
    app.options = { image: 'intensity', iterationsWhite: 5, iterationsPial: 5 }
    await app.openFromNative(native, 'S1', 'intensity')
    expect(app.viewer!.shape).toEqual([48, 48, 48])
    const progress = await app.run()
    console.log('native steps', progress.map((p) => `${p.name} [${p.engine}] ${p.ms?.toFixed(0)} ms`).join('; '))
    expect(progress.map((p) => p.state).every((s) => s === 'done')).toBe(true)
    expect(new Set(progress.map((p) => p.engine))).toEqual(new Set(['native', 'page']))
    for (let frame = 0; frame < 10; frame++) await new Promise((r) => requestAnimationFrame(() => r(null)))
    const curves = app.overlay!.lastSegments
    console.log('native level curve segments', JSON.stringify(curves))
    for (const name of ['white left', 'pial left', 'white right', 'pial right']) expect(Math.max(...curves[name]!)).toBeGreaterThan(10)
    // the fit stored its outputs in the subject
    const after = await native.objects('S1')
    for (const n of ['start_lh_white_fit', 'start_lh_pial_fit', 'start_rh_white_fit', 'start_rh_pial_fit']) expect(after.manifolds.map((m) => m.name)).toContain(n)
    if (__NXR_SCREENSHOT__) await page.screenshot({ path: `${__NXR_SCREENSHOT__}/reconstruct-native.png`, element: grid })
    app.close()
  }, 100000)

  // OBJECT FILES: folders of them are containers like a package; the tree, icons, association table and views treat them alike (synthetic_objects.py)
  it.runIf(__NXR_NATIVE__)('opens a folder of object files as a container: its tree, its views, and what it names but lacks', async () => {
    const native = new NativeSession(), state = await native.state()
    expect(state.files).toEqual(['files: objects', 'files: orphans'])
    const area = new WindowArea(grid)
    const objects = await native.objects('files: objects')
    const context: AppContext = { nxr, chart, native, source: native, runtime: new RuntimeSource(nxr), container: 'files: objects', objects, area, moduleUrl: __NXR_NEURO__ + '/web.mjs', statedUnit: () => '', say: () => {} }
    // listed from the files' attributes alone: classes, kinds, shapes, and where each object is (a manifold only embedded in a file says so)
    expect(objects.manifolds.map((m) => [m.name, m.properties.kind, m.embedded]).sort()).toEqual([['lattice', 'volume', true], ['sphere', 'surface', false], ['three points', 'points', true], ['time', 'line', true]])
    expect(objects.fields.map((f) => f.name).sort()).toEqual(['height', 'intensity', 'trace'])
    expect(objects.selections.map((s) => s.name)).toEqual(['cap'])
    expect(objects.operators.map((o) => o.name)).toEqual(['shift'])
    const named = (n: string) => [...objects.manifolds, ...objects.fields, ...objects.selections, ...objects.operators].find((o) => o.name === n)!
    expect(named('height').arrays).toEqual([{ name: 'values', shape: [642], dtype: 'float32' }])
    expect(named('height').manifold).toBe(named('sphere').id)   // embedded in its file: the one sphere, found beside it too
    expect(named('cap').manifold).toBe(named('sphere').id)       // only named: found in the folder
    const first = Object.fromEntries(['sphere', 'height', 'cap', 'intensity', 'lattice', 'trace', 'shift'].map((n) => [n, viewsFor(named(n), context)[0]!.view]))
    expect(first).toEqual({
      sphere: 'surface (3-D, its card, its fields as layers)', height: 'surface coloured by it (a layer of its surface)', cap: 'its members on its surface',
      intensity: 'slices and 3-D, with the reconstruction', lattice: 'slices of a field on it', trace: 'trace (a field on a line)', shift: 'card (from, to, kind, family; its spectrum)',
    })
    for (const n of ['sphere', 'height', 'cap', 'intensity', 'trace', 'shift']) await viewsFor(named(n), context)[0]!.open(named(n), context)
    expect(area.windows.size).toBe(6)
    for (let frame = 0; frame < 15; frame++) await new Promise((r) => requestAnimationFrame(() => r(null)))
    if (__NXR_SCREENSHOT__) {
      const opened = [...area.windows]
      for (const [k, name] of ['sphere', 'height', 'cap', 'intensity', 'trace', 'shift'].entries()) {
        const frame = opened[k]!.body.parentElement!; frame.style.cssText = 'width:640px;height:420px;display:flex;flex-direction:column'; opened[k]!.body.style.cssText = 'flex:1;position:relative'
        await new Promise((r) => requestAnimationFrame(() => r(null)))
        await page.screenshot({ path: `${__NXR_SCREENSHOT__}/files-${name}.png`, element: frame })
      }
    }
    area.closeAll()
    // a field whose manifold is neither embedded nor beside it says so, and only its card opens
    const orphans = await native.objects('files: orphans')
    const lone = orphans.fields[0]!
    expect(lone.name).toBe('lone')
    expect(lone.missing).toMatch(/not in this folder: manifold [0-9a-f]+ \(sha256:[0-9a-f]+\)/)
    const orphanContext: AppContext = { ...context, container: 'files: orphans', objects: orphans }
    expect(viewsFor(lone, orphanContext).map((r) => r.view)).toEqual(['card (its attributes and arrays)'])
    await viewsFor(lone, orphanContext)[0]!.open(lone, orphanContext)
    expect([...area.windows][0]!.body.textContent).toContain('cannot open')
    area.closeAll()
    // save a field to an object file by the core, then open that folder: the same field on its embedded sphere
    const saved = await native.saveObject(named('height').id, `${state.data}/../files/saved/height.field.zarr`, { replace: true })
    expect(saved.content_hash).toMatch(/^sha256:/)
    const name = await native.openFolder(`${state.data}/../files/saved`)
    const again = await native.objects(name)
    expect(again.fields.map((f) => f.name)).toEqual(['height'])
    expect(again.manifolds.map((m) => m.name)).toEqual(['sphere'])
    expect((await native.array(again.fields[0]!.id, 'values')).shape).toEqual([642])
  }, 100000)

  // THE RUNTIME CONTAINER: one synthetic case a kind, made in the page's session by its maker; each is listed with its class and opens in its view
  it('makes every kind in the runtime container and opens each in its view', async () => {
    const runtime = new RuntimeSource(nxr), area = new WindowArea(grid)
    const maker = (name: string) => MAKERS.find((m) => m.name.startsWith(name))!
    const make = async (name: string, values: Record<string, string> = {}) => {
      const m = maker(name), stated: Record<string, string> = {}
      for (const p of m.parameters) stated[p.key] = p.value   // every parameter as its form states it, then the case's own
      return m.make({ ...stated, ...values }, runtime, chart)
    }
    const [sphere] = await make('sphere'), [torus] = await make('torus'), [plane] = await make('plane'), [volume] = await make('volume')
    const [time] = await make('line'), [frequency] = await make('line', { count: '64', spacing: '1', unit: 'Hz', dimension: 'frequency', name: 'frequency' })
    const [grid2] = await make('product', { a: time.id, b: frequency.id })
    expect([sphere, torus, plane].map((m: any) => m.properties().n_vertices)).toEqual([2562, 96 * 48, 64 * 64])
    // the torus is periodic along both axes (the lattice domain's glue): closed, no seam; the plane stays a disc
    expect([torus, plane].map((m: any) => [m.properties().euler_characteristic, m.properties().betti])).toEqual([[0, [1, 2, 1]], [1, [1, 0, 0]]])
    const [wave] = await make('by formula', { manifold: sphere.id, expression: 'z', name: 'height' })
    const heights = wave.array('values'), positions = sphere.array('positions')
    const h = (heights.data ?? heights) as ArrayLike<number>, p = (positions.data ?? positions) as ArrayLike<number>
    for (const k of [0, 100, 2000]) expect(h[k]).toBeCloseTo(p[3 * k + 2]!, 3)   // the TSL engine's value is the formula at the vertex
    await make('by formula', { manifold: time.id, expression: 'sin(2*pi*10*time)', name: 'ten hertz' })
    await make('by formula', { manifold: grid2.id, expression: 'sin(2*pi*frequency*time/20)', name: 'chirp grid' })
    const spectral = await make('spectrally', { volume: volume.id, source: 'delta', name: 'atom' })
    expect(spectral.map((o: any) => o.name)).toContain('atom input (delta at the centre) spectrum band')
    // the spectral field on a surface, through its eigenmodes: the delta's heat atom is largest at its vertex and positive near it; the heat on noise lowers its spread
    const [coarse] = await make('sphere', { subdivisions: '3', radius: '50', name: 'coarse sphere' })
    const atom = await make('spectrally on a surface', { surface: coarse.id, modes: '100', source: 'delta', cell: '0', parameters: '{"t": 60}', name: 'heat atom' })
    const smooth = await make('spectrally on a surface', { surface: coarse.id, modes: '100', source: 'noise', seed: '5', parameters: '{"t": 60}', name: 'smooth noise' })
    const read = (o: any) => { const a = o.array('values'); return (a.data ?? a) as ArrayLike<number> }
    const atomValues = read(atom.find((o: any) => o.name === 'heat atom')), noiseIn = read(smooth[0]), noiseOut = read(smooth.find((o: any) => o.name === 'smooth noise'))
    expect(atomValues.length).toBe(642)
    expect(Math.max(...Array.from(atomValues))).toBe(atomValues[0])
    const spread = (x: ArrayLike<number>) => { const m = Array.from(x).reduce((a, b) => a + b, 0) / x.length; return Array.from(x).reduce((a, b) => a + (b - m) ** 2, 0) / x.length }
    expect(spread(noiseOut)).toBeLessThan(0.5 * spread(noiseIn))
    // the lattice's noise and delta come from the session's makes: the centre voxel holds the one
    const centre = ((48 >> 1) * 48 + (48 >> 1)) * 48 + (48 >> 1), deltaIn = read((await make('spectrally on a lattice', { volume: volume.id, source: 'delta', name: 'centre' }))[0])
    expect([deltaIn[centre], Array.from(deltaIn).reduce((a, b) => a + b, 0)]).toEqual([1, 1])
    const [ball] = await make('distance ball', { manifold: sphere.id, centre: '0', radius: '20' })
    await make('span', { line: time.id })
    const calculus = await make('exterior calculus', { surface: sphere.id })
    const d0 = calculus.find((o: any) => /_d0$/.test(o.name)), mesh = calculus.find((o: any) => /_mesh$/.test(o.name))
    const [onMesh] = await make('by formula', { manifold: mesh.id, expression: 'z', name: 'height on the mesh' })
    const [applied] = await make('an operator', { operator: d0.id, field: onMesh.id, name: 'd0 of the height' })
    expect(applied.array_source('values').shape).toEqual([d0.properties().n_rows])
    expect(ball.id).toBeTruthy()

    const objects = await runtime.objects()
    const context: AppContext = { nxr, chart, native: null, source: runtime, runtime, container: 'runtime', objects, area, moduleUrl: __NXR_NEURO__ + '/web.mjs', statedUnit: () => '', say: () => {} }
    const named = (n: string) => [...objects.manifolds, ...objects.fields, ...objects.selections, ...objects.operators].find((o) => o.name === n)!
    const first: Record<string, string> = {}
    for (const n of ['sphere', 'torus', 'plane', 'height', 'ten hertz', 'chirp grid', 'atom input (delta at the centre) spectrum band', 'ball', 'span', 'sphere_d0', 'd0 of the height', 'time'])
      first[n] = viewsFor(named(n), context)[0]!.view
    expect(first).toEqual({
      sphere: 'surface (3-D, its card, its fields as layers)', torus: 'surface (3-D, its card, its fields as layers)', plane: 'surface (3-D, its card, its fields as layers)',
      height: 'surface coloured by it (a layer of its surface)', 'ten hertz': 'trace (a field on a line)',
      'chirp grid': 'image (a field on a product of two lines, the first factor across)',
      'atom input (delta at the centre) spectrum band': 'slices and 3-D, with the reconstruction',
      ball: 'its members on its surface', span: 'its spans on its line', sphere_d0: 'card (from, to, kind, family; its spectrum)',
      'd0 of the height': 'card (its attributes and arrays)', time: 'card (its attributes and arrays)',
    })
    for (const n of ['height', 'ten hertz', 'chirp grid', 'ball', 'span', 'sphere_d0']) await viewsFor(named(n), context)[0]!.open(named(n), context)
    for (const n of ['torus', 'heat atom', 'smooth noise']) await viewsFor(named(n), context)[0]!.open(named(n), context)
    expect(area.windows.size).toBe(9)
    for (let frame = 0; frame < 10; frame++) await new Promise((r) => requestAnimationFrame(() => r(null)))
    if (__NXR_SCREENSHOT__) {   // the three new fields, one picture each
      const opened = [...area.windows].slice(-3)
      for (const [k, name] of ['torus', 'heat-atom', 'smooth-noise'].entries()) {
        const frame = opened[k]!.body.parentElement!; frame.style.cssText = 'width:480px;height:420px;display:flex;flex-direction:column'; opened[k]!.body.style.cssText = 'flex:1;position:relative'
        await new Promise((r) => requestAnimationFrame(() => r(null)))
        await page.screenshot({ path: `${__NXR_SCREENSHOT__}/runtime-${name}.png`, element: frame })
      }
    }
    area.closeAll()
  }, 100000)
})
