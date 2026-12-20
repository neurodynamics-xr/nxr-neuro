/**
 * THE PIPELINES RUN BY THE NATIVE SESSION (serve.py): each step names a session operation or a named pipeline of the core, and says where it ran. The
 * browser has no engine for a network's layers yet, and the network's peak memory is above what a WebAssembly module may hold, so these steps run in the
 * core on the machine; the page draws what they made.
 *
 * `network`: the cortex from a T1-weighted image by a released model package, then fitted to the image.
 *   1. open the package    the released package opened by reference (name, version, content hash), read only            (session: open_subject)
 *   2. open the subject    the subject holding the image                                                                    (session: open_subject)
 *   3. register + network  the named pipeline `reconstruct_cortex`: the affine registration (L-M28) and the package's
 *                          stored composition (L-C05); held: the cortical surfaces' vertices in the image's millimetres     (session: run_pipeline)
 *      with `engine: 'page'`, step 3 is four:
 *      3a. register        the pipeline `register_to_package` (L-M28), which states the registration's values once; `reconstruct_cortex`
 *                          runs it as its transition input                                                                    (session: run_pipeline)
 *      3b. describe        the core reads the package's definition, makes the bindings from the transition, the composition,
 *                          checks and describes it; the page reads its arrays and input fields by id                          (core: describe_stored_composition)
 *      3c. run             the description run by the TSL engine on the charts' renderer (WebGPU); the held vertices read back
 *                          once (counted)                                                                                     (page: DescribedComposition)
 *      3d. vertices back   the vertices made a field in the native session on the manifold the description names, so the
 *                          steps after it are the native path's                                                               (object construction)
 *   4. the four surfaces   the vertices' blocks placed on the package's template meshes, in the order the package's network
 *                          writes them (`meshes`: a stated option; the package does not label its blocks yet)               (object construction)
 *   5. repair              each hemisphere's white and pial pair repaired (L-M29)                                           (session: repair_white_pial)
 *      with `repairEngine: 'page'`, step 5 is three for each hemisphere:
 *      5a. the start       the repair up to its flow (max_steps 0: the white untangled, the pial regrown outside it)        (session: repair_white_pial)
 *      5b. the flow        the flow back toward the network's surfaces described by the page's session (the form
 *                          `barrier_flow`) and run by the TSL engine on the charts' renderer; the positions read back once;
 *                                                                                                                         (page: runBarrierFlow)
 *      5c. rows back       each surface's rows made a field and a surface in the native session                           (object construction)
 *      5d. the check       the surfaces made checked for crossings (each surface's own and between the two) by the native
 *                          session, while the page flows the next hemisphere                                              (session: check_shells)
 *      the right hemisphere's start is asked for when the left's returns: the native session makes it while the page flows the left
 *   6. fit                 the named pipeline `surface_fit` (L-C07): white first, the pial re-grown, kept from crossing;
 *                          the start surfaces are stored in the subject first, since a pipeline finds its inputs by name   (session: store, run_pipeline)
 *   7. thickness           each hemisphere's thickness (L-ME18) on the fitted pair                                          (session: thickness)
 * `fit`: steps 6 and 7 from start surfaces already in the subject (named by the options).
 * After either, the surfaces' arrays are read back by region and made in the page's own session, for the overlay.
 */
import { DescribedComposition } from '../../src/engine/tsl/describedComposition'
import { runBarrierFlow } from '../../src/engine/tsl/barrierFlow'
import type { Step } from '../../src/views/pipelineRunner'
import { madeSurface } from '../../src/views/sessionWorker'
import type { WebGPURenderer } from 'three/webgpu'
import type { Described, NativeSession } from './nativeSession'
import type { ReconstructionContext } from './standinPipeline'

export interface NativeOptions {
  /** where the package's stored composition runs: 'native' (the core's C++ engine in the native session, by the pipeline `reconstruct_cortex`) or 'page' (the core
   *  describes it, the TSL engine runs the description on the charts' renderer) */
  engine: 'native' | 'page'
  /** the roles of the definition's held outputs, in order (the network's final field, the vertices) */
  outputs: [string, string]
  /** the image's stored field, by name (one channel on a volume) */
  image: string
  /** the package's template meshes, in the order of the network's blocks of vertices */
  meshes: [string, string, string, string]
  /** the package's names the definition `reconstruct_cortex` takes */
  composition: string
  registrationTarget: string
  registrationBrain: string
  movingInput: string
  /** the white and pial repair's gap, in the surfaces' unit (mm) */
  gap: number
  /** whether the gap holds between the vertices of one surface too (true) or only between the white and the pial (false; a surface still never crosses itself) */
  gapWithinSurface: boolean
  /** where the repair's flow runs: 'native' (the core's flowToward in the native session) or 'page' (the form `barrier_flow` described by the page's session and
   *  run by the TSL engine on the charts' renderer, from the repair's start made by the native session) */
  repairEngine: 'native' | 'page'
  /** the thickness' cap, in the surfaces' unit (mm) */
  thicknessCap: number
  /** the fit's iterations: first fit and second fit (the definition states 80 and 40) */
  iterationsWhite: number
  iterationsPial: number
  /** names of the start surfaces stored in the subject (white left, pial left, white right, pial right) */
  startNames: [string, string, string, string]
  /** the start surfaces' unit when their coordinate system states none */
  surfaceUnit: string
  /** the frame the network's vertices are in (the image's world frame), stated on the surfaces made from them */
  surfaceFrame: { name: string; unit: string }
}

export const NATIVE_DEFAULTS: NativeOptions = {
  engine: 'native',
  outputs: ['network', 'vertices'],
  image: 'T1 in right-anterior-superior mm',
  meshes: ['v2c_template_lh_white', 'v2c_template_rh_white', 'v2c_template_lh_pial', 'v2c_template_rh_pial'],
  composition: 'v2c composition',
  registrationTarget: 'v2c MNI152',
  registrationBrain: 'v2c MNI152 brain',
  movingInput: 't1',
  gap: 0.5,
  repairEngine: 'page',   // on a real hemisphere the page engine matches the native repair (vertices back on their inputs within 0.1%, no crossings) in about a tenth of the time
  gapWithinSurface: false,   // the 0.5 mm gap is near the meshes' edge length: held within a surface it pins every vertex to its neighbours (about 6x slower, far fewer vertices back on their inputs)
  thicknessCap: 8,
  iterationsWhite: 80,
  iterationsPial: 40,
  startNames: ['start_lh_white', 'start_lh_pial', 'start_rh_white', 'start_rh_pial'],   // stored names: the store keeps letters, digits and underscores
  surfaceUnit: 'mm',
  surfaceFrame: { name: 'right-anterior-superior mm', unit: 'mm' },
}

const need = <T>(value: T | undefined, what: string): T => {
  if (value === undefined || value === null) throw new Error(`${what} is missing: run the steps before it`)
  return value
}

/** a native surface's arrays, read back and made in the page's session (for the overlay) */
async function toPage(c: ReconstructionContext, native: NativeSession, surface: Described): Promise<any> {
  const [positions, faces] = await Promise.all([native.array(surface.id, 'positions'), native.array(surface.id, 'faces')])
  return c.session.put_made(madeSurface(c.nxr, { positions: Float32Array.from(positions.values as Float32Array), faces: Int32Array.from(faces.values as Int32Array) }, surface.name))
}

/** THE REPAIR'S FLOW ON THE PAGE (step 5b, 5c): the white and pial pair's start (`begun`, the native session's repair with max_steps 0) flowed back toward the
 *  network's surfaces (`inputs`) under the barrier: the page's session describes the form `barrier_flow` on the pair as one mesh, the TSL engine runs it, the
 *  surfaces' rows are made in the native session and checked there for crossings (`checked`, awaited by the caller after the next hemisphere's flow has begun).
 *  Read back: the four surfaces' positions and the faces (in), the flowed positions once (out). */
async function flowOnPage(c: ReconstructionContext, native: NativeSession, inputs: readonly [Described, Described], begun: readonly [Described, Described], o: NativeOptions):
    Promise<{ made: Described[]; record: Record<string, unknown>; checked: Promise<void> }> {
  const nxr = c.nxr, s = c.session
  const read = async (d: Described, name: string) => (await native.array(d.id, name)).values
  const [startWhite, startPial, inputWhite, inputPial, facesRead] = await Promise.all([read(begun[0], 'positions'), read(begun[1], 'positions'), read(inputs[0], 'positions'),
    read(inputs[1], 'positions'), read(begun[0], 'faces')])
  const faces = Int32Array.from(facesRead as Int32Array), n = startWhite.length / 3, nf = faces.length / 3
  if (startPial.length !== 3 * n || inputWhite.length !== 3 * n || inputPial.length !== 3 * n) throw new Error('the repair: the white and the pial hold different vertices')
  const start = new Float64Array(6 * n), target = new Float64Array(6 * n), both = new Int32Array(6 * nf), labels = new Int32Array(2 * n).fill(1, n)
  start.set(startWhite as Float64Array); start.set(startPial as Float64Array, 3 * n)
  target.set(inputWhite as Float64Array); target.set(inputPial as Float64Array, 3 * n)
  both.set(faces); for (let i = 0; i < 3 * nf; i++) both[3 * nf + i] = faces[i]! + n
  // the flow described by the page's session (the white and the pial as one mesh, told apart unless the gap holds within a surface too)
  const pair = s.put_made(nxr.Manifold.surface(nxr.array(start, [2 * n, 3]), nxr.array(both, [2 * nf, 3]), 'white and pial (repair start)'))
  const x = nxr.Field.made(pair, nxr.array(start, [2 * n, 3]), 'repair start', 'vector3', o.surfaceUnit)
  const t = nxr.Field.made(pair, nxr.array(target, [2 * n, 3]), 'network surfaces', 'vector3', o.surfaceUnit)
  const flow = nxr.Operator.function('barrier_flow', pair, pair, { separation: o.gap }, o.gapWithinSurface ? {} : { surface: nxr.array(labels, [2 * n]) }, 'flow back to the network surfaces')
  const composition = { fields: [x, t], steps: [{ operator: flow, inputs: { x: x.id, target: t.id }, output: 'flowed', name: 'flowed' }], held: ['flowed'] }
  nxr.operations.check_fits(composition)
  const described = nxr.operations.describe(composition), document = typeof described === 'string' ? JSON.parse(described) : described
  const op = document.operators[0]
  const given = { arrays: { [op.inputs.faces]: both, ...(o.gapWithinSurface ? {} : { [op.inputs.surface]: labels }) },
    inputs: { [op.inputs.x]: Float32Array.from(start), [op.inputs.target]: Float32Array.from(target) } }
  const run = await runBarrierFlow(c.renderer, document, given)
  // each surface's rows back to the native session
  const made: Described[] = []
  for (const [k, d] of begun.entries()) {
    const field = (await native.fieldFromValues(d.id, `${d.name} (flowed on the page)`, run.positions.subarray(3 * n * k, 3 * n * (k + 1)), 3, 'vector3')).made[0]!
    made.push((await native.surface(`${inputs[k]!.name} repaired`, field.id, 0, n, d.id, o.surfaceFrame)).made[0]!)
  }
  // the crossings of the result (the native session's check_shells, on the rows made): the flow keeps them at zero, so any is a failure of the engine
  const record: Record<string, unknown> = { ...run.record }
  const checked = (async () => {
    const clock = performance.now()
    const r = await native.do('check_shells', { shells: made.map((d) => d.id), gap: o.gap })
    const value = async (role: string) => Number((await native.array(need(r.made.find((m) => m.role === role), `the check's ${role}`).id, 'values')).values[0])
    const crossings = { white: await value('shell_0_self_crossing'), pial: await value('shell_1_self_crossing'), between: await value('pair_0_crossing') }
    Object.assign(record, { crossings, check_ms: Math.round(performance.now() - clock) })
    if (crossings.white || crossings.pial || crossings.between) throw new Error(`the repair's flow on the page left crossings: ${JSON.stringify(crossings)}`)
  })()
  return { made, record, checked }
}

function fitSteps(o: NativeOptions): Step<ReconstructionContext>[] {
  return [
    { name: 'surface fit (pipeline surface_fit)', engine: 'native', async run(c) {
      const native = need(c.native, 'the native session'), subject = need(c.subject, 'the subject')
      const [wl, pl, wr, pr] = o.startNames
      const run = await native.pipeline(subject, 'surface_fit', {
        image: o.image, white_left: wl, pial_left: pl, white_right: wr, pial_right: pr, surface_unit: o.surfaceUnit,
        iterations_white: o.iterationsWhite, iterations_pial: o.iterationsPial,
      })
      // the pipeline stores its outputs: under its id the session now holds the STORED surface, which keeps its positions in its placement field and
      // not as an array of its own (an open issue of the core), so the surface is made from that field's rows on its faces (object construction) and
      // the operations that read `positions` take it
      const fitted = await Promise.all(['white_left_fit', 'pial_left_fit', 'white_right_fit', 'pial_right_fit'].map((k) => native.object(need(run.outputs[k], `the fit's output ${k}`).id)))
      const listed = fitted.some((f) => !f.arrays.some((a) => a.name === 'positions')) ? await native.objects(subject) : null
      c.nativeSurfaces = await Promise.all(fitted.map(async (f) => {
        if (f.arrays.some((a) => a.name === 'positions')) return f
        const placement = need(listed!.fields.find((x) => x.manifold === f.id && x.name === `${f.name} placement`), `the placement of ${f.name}`)
        return (await native.surface(`${f.name} (positions from its placement)`, placement.id, 0, need(placement.arrays.find((a) => a.name === "values"), `the values of ${placement.name}`).shape[0]!, f.id, o.surfaceFrame)).made[0]!
      }))
      c.record = { ...(c.record ?? {}), surface_fit: { computed: run.computed, found: run.found, seconds: run.seconds } }
    } },
    { name: 'thickness of each hemisphere', engine: 'native', async run(c) {
      const native = need(c.native, 'the native session'), [wl, pl, wr, pr] = need(c.nativeSurfaces, 'the fitted surfaces')
      c.nativeThickness = []
      for (const [white, pial] of [[wl!, pl!], [wr!, pr!]]) {
        const made = await native.do('thickness', { white: white.id, pial: pial.id, cap: o.thicknessCap })
        c.nativeThickness.push(made.made[0]!)
      }
    } },
    { name: 'surfaces to the page', engine: 'page', async run(c) {
      const native = need(c.native, 'the native session'), surfaces = need(c.nativeSurfaces, 'the fitted surfaces')
      const made = await Promise.all(surfaces.map((s) => toPage(c, native, s)))
      c.surfaces = [
        { name: 'white left', manifold: made[0], colour: '#ff5a36' }, { name: 'pial left', manifold: made[1], colour: '#3fa7ff' },
        { name: 'white right', manifold: made[2], colour: '#ff5a36' }, { name: 'pial right', manifold: made[3], colour: '#3fa7ff' },
      ]
      c.white = made[0]; c.pial = made[1]
    } },
  ]
}

export function networkSteps(options: Partial<NativeOptions> = {}): Step<ReconstructionContext>[] {
  const o = { ...NATIVE_DEFAULTS, ...options }
  return [
    { name: 'open the model package by reference', engine: 'native', async run(c) {
      const native = need(c.native, 'the native session'), state = await native.state()
      const pkg = need(state.package ?? undefined, 'the model package (launch with --package name@version#hash)')
      try { await native.do('open_subject', { release: { ...pkg, edition: 'full', templates: state.templates } }) }
      catch (e) { if (!/open already/.test(String(e))) throw e }   // opened by an earlier run of this session
      c.packageName = pkg.name
    } },
    { name: 'open the package', engine: 'native', async run(c) {
      await need(c.native, 'the native session').open(need(c.subject, 'the subject'))
    } },
    ...(o.engine === 'page' ? pageNetworkSteps(o) : [{ name: 'register and run the network (pipeline reconstruct_cortex)', engine: 'native', async run(c: ReconstructionContext) {
      const native = need(c.native, 'the native session')
      const run = await native.pipeline(need(c.subject, 'the subject'), 'reconstruct_cortex', {
        t1: o.image, composition: o.composition, registration_target: o.registrationTarget, registration_brain: o.registrationBrain, moving_input: o.movingInput,
      }, [need(c.packageName, 'the package')])
      c.vertices = need(run.outputs.vertices, "the pipeline's vertices")
      c.record = { ...(c.record ?? {}), reconstruct_cortex: { computed: run.computed, found: run.found, seconds: run.seconds } }
    } } as Step<ReconstructionContext>]),
    { name: 'the four surfaces on the template meshes', engine: 'native', async run(c) {
      const native = need(c.native, 'the native session'), vertices = need(c.vertices, 'the vertices')
      const pkg = await native.objects(need(c.packageName, 'the package'))
      const meshes = o.meshes.map((name) => need(pkg.manifolds.find((m) => m.name === name), `the package's mesh ${name}`))
      const total = vertices.arrays.find((a) => a.name === 'values')?.shape[0] ?? 0
      let start = 0
      const made: Described[] = []
      for (const mesh of meshes) {
        const n = Number(mesh.properties.n_vertices)
        made.push((await native.surface(mesh.name.replace(/^.*template_/, 'network '), vertices.id, start, start + n, mesh.id, o.surfaceFrame)).made[0]!)
        start += n
      }
      if (start !== total) throw new Error(`the meshes hold ${start} vertices, the network's output ${total}: the stated mesh order does not fit this package`)
      c.nativeSurfaces = [made[0]!, made[2]!, made[1]!, made[3]!]   // white left, pial left, white right, pial right
    } },
    { name: 'repair white and pial (each hemisphere)', engine: o.repairEngine === 'page' ? 'page' : 'native', async run(c) {
      const native = need(c.native, 'the native session'), [wl, pl, wr, pr] = need(c.nativeSurfaces, 'the surfaces')
      const out: Described[] = []
      c.repairRecords = []
      const page = o.repairEngine === 'page', pairs = [[wl!, pl!], [wr!, pr!]] as const
      // the second start asked for when the first returns (the server's lock does not keep the order of requests sent together), so the native session
      // makes the left first and the right while the page flows the left
      const asked = performance.now()
      const ask = ([white, pial]: (typeof pairs)[number]) => native.do('repair_white_pial', { white: white.id, pial: pial.id, gap: o.gap, gap_within_surface: o.gapWithinSurface, ...(page ? { max_steps: 0 } : {}) })
      const first = ask(pairs[0]), starts = [first, first.then(() => ask(pairs[1]), () => ask(pairs[1]))]
      for (const p of starts) p.catch(() => undefined)   // a refusal is thrown where its start is awaited
      const checks: Promise<void>[] = []
      for (const [k, [white, pial]] of pairs.entries()) {
        const waited = performance.now()
        const r = await starts[k]!
        const begun = [need(r.made.find((m) => m.role === 'white'), 'the repaired white'), need(r.made.find((m) => m.role === 'pial'), 'the repaired pial')] as const
        if (!page) { out.push(...begun); continue }
        const startWait = Math.round(performance.now() - waited), flowed = performance.now()
        const { made, record, checked } = await flowOnPage(c, native, [white, pial], begun, o)
        Object.assign(record, { start_seconds: r.seconds, start_wait_ms: startWait, flow_and_rows_ms: Math.round(performance.now() - flowed), since_asked_ms: Math.round(performance.now() - asked) })
        out.push(...made)
        c.repairRecords.push(record)
        checked.catch(() => undefined)   // a failed check is thrown where the checks are awaited
        checks.push(checked)
      }
      await Promise.all(checks)
      c.nativeSurfaces = out
    } },
    { name: 'store the start surfaces in the package', engine: 'native', async run(c) {
      const native = need(c.native, 'the native session'), surfaces = need(c.nativeSurfaces, 'the repaired surfaces')
      for (let k = 0; k < 4; k++) await native.store(surfaces[k]!.id, o.startNames[k]!, need(c.subject, 'the subject'))
    } },
    ...fitSteps(o),
  ]
}

/** a stored composition described by the core and run by the TSL engine in the page: held fields by role, read back once each (`read`) */
export interface PageRun {
  /** each role's held field: its id in the description, its manifold's id, its channels and value type */
  held: Record<string, { id: string; manifold: string; channels: number; valueType: string }>
  /** each role's derived id (the native run's for the same composition and inputs), when the description gave them: the values come back under it */
  made: Record<string, string>
  values: Record<string, Float32Array>
  record: Record<string, unknown>
}

/** THE STORED COMPOSITION ON THE PAGE'S ENGINE: the native session's description (`describeStored`), its arrays and input fields read by id, run by the TSL engine on
 *  `renderer`; the held fields of the roles `read` are read back to the host (counted), the engine disposed. `roles` names the held outputs in order. */
export async function runStoredOnPage(renderer: WebGPURenderer, native: NativeSession, args: Parameters<NativeSession['describeStored']>[0], roles: string[], read: string[]): Promise<PageRun> {
  const clock = performance.now()
  const d = await native.describeStored(args.bindings ? args : { ...args, outputs: roles })
  const record: Record<string, unknown> = { describeSeconds: d.seconds }
  try {
    const held: string[] = d.description.held
    if (held.length !== roles.length) throw new Error(`the definition holds ${held.length} outputs, the roles name ${roles.length}`)
    const fetched = performance.now()
    const [arrays, inputs] = await Promise.all([d.arrays, d.inputs].map(async (list) =>
      Object.fromEntries(await Promise.all(list.map(async (a) => [a.id, (await native.described(d.key, a.id)).values] as const)))))
    record.transferMs = +(performance.now() - fetched).toFixed(1)
    record.bytes = [...d.arrays, ...d.inputs].reduce((n, a) => n + 4 * a.shape.reduce((x, y) => x * y, 1), 0)
    const engine = new DescribedComposition(renderer, d.description, { arrays: arrays as any, inputs: inputs as any })
    try {
      const started = performance.now()
      engine.run()
      await (renderer as any).backend.device.queue.onSubmittedWorkDone()
      record.runMs = +(performance.now() - started).toFixed(1)
      const fields = new Map<string, any>(d.description.fields.map((f: any) => [f.id, f]))
      const roleOf = Object.fromEntries(roles.map((r, k) => {
        const f = fields.get(held[k]!), planned = engine.plan.fields.get(held[k]!)!
        return [r, { id: held[k]!, manifold: f.manifold.id as string, channels: planned.channels, valueType: (f.value_type as string | null) ?? 'scalar' }]
      }))
      const values: Record<string, Float32Array> = {}
      for (const r of read) values[r] = await engine.read(need(roleOf[r], `the held output '${r}'`).id)
      Object.assign(record, { steps: engine.plan.steps.length, programs: engine.programs, dispatches: engine.dispatches, reads: engine.reads, buildMs: +engine.buildMs.toFixed(1),
        peakBytes: engine.plan.bytes.peak, totalMs: +(performance.now() - clock).toFixed(1) })
      return { held: roleOf, made: d.made ?? {}, values, record }
    } finally { engine.dispose() }
  } finally { await native.release(d.key) }
}

function pageNetworkSteps(o: NativeOptions): Step<ReconstructionContext>[] {
  return [
    { name: 'register the image (pipeline register_to_package)', engine: 'native', async run(c) {
      const native = need(c.native, 'the native session'), subject = need(c.subject, 'the subject'), pkg = need(c.packageName, 'the package')
      c.image = await native.named(subject, 'field', o.image)
      const run = await native.pipeline(subject, 'register_to_package', { t1: o.image, registration_target: o.registrationTarget, registration_brain: o.registrationBrain }, [pkg])
      c.transition = need(run.outputs.transition, "the pipeline's transition")
      c.record = { ...(c.record ?? {}), register_to_package: { computed: run.computed, found: run.found, seconds: run.seconds } }
    } },
    { name: 'the network on the TSL engine (the core describes it)', engine: 'page', async run(c) {
      const native = need(c.native, 'the native session'), transition = need(c.transition, 'the transition'), image = need(c.image, 'the image')
      const run = await runStoredOnPage(c.renderer, native, { subject: need(c.packageName, 'the package'), composition: o.composition, inputs: { [o.movingInput]: image.id },
        moving: o.movingInput, transition: transition.id }, o.outputs, ['vertices'])
      c.record = { ...(c.record ?? {}), network_on_page: run.record }
      c.pageRun = run
    } },
    { name: 'the vertices to the native session', engine: 'native', async run(c) {
      const native = need(c.native, 'the native session'), run = need(c.pageRun, 'the run on the page'), vertices = need(run.held.vertices, 'the held vertices')
      c.vertices = (await native.fieldFromValues(vertices.manifold, `${o.image} cortex vertices (page engine)`, need(run.values.vertices, 'the vertices'),
        vertices.channels, vertices.valueType, run.made.vertices)).made[0]!
      c.pageRun = undefined   // the host copy of the vertices is let go
    } },
  ]
}

export function fitOnlySteps(options: Partial<NativeOptions> = {}): Step<ReconstructionContext>[] {
  const o = { ...NATIVE_DEFAULTS, ...options }
  return [
    { name: 'open the package', engine: 'native', async run(c) {
      await need(c.native, 'the native session').open(need(c.subject, 'the subject'))
    } },
    ...fitSteps(o),
  ]
}
