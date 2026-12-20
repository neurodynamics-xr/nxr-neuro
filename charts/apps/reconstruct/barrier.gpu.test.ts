/**
 * THE BARRIER FLOW ON THE TSL ENGINE against the C++ engine (L-M29, the form `barrier_flow`). A synthetic white and pial pair with tight folds (an icosphere of
 * radius 10, 24 valleys 4 deep, the pial 0.3 outside the white, Gaussian noise of a tenth of the mean edge) is repaired by the session up to the flow
 * (`repair_white_pial` with max_steps 0: the white untangled, the pial regrown outside it); the flow back toward the inputs is described once by the session
 * and run by both engines: the C++ engine (`operations.execute`, in double) and the TSL engine (`runBarrierFlow`, float32, on the charts' renderer).
 * Parity: the vertices on their inputs agree within 0.5% of the vertices, over 32 steps and over the whole 500 (a pair that does not settle: #462, the band
 * at the separation at least the resolution wide and leaving no room, and the TSL engine's vertices held as displacements from their inputs), and neither
 * result has a crossing (each surface's own, and between the two). The time of each kind of step on the device is printed (a second, profiled run).
 */
import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { ChartSession } from '../../src/index'
import { assertWebGPU, hasWebGPU } from '../../src/testing/gpu'
import { runBarrierFlow, edgesOf } from '../../src/engine/tsl/barrierFlow'

declare const __NXR_NEURO__: string

/** a deterministic Gaussian stream (a linear congruential generator and Box-Muller) */
function gaussians(seed: number): () => number {
  let state = seed >>> 0
  const uniform = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return (state + 0.5) / 4294967296 }
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform())
}

/** the tight-fold pair on the unit sphere's vertices `unit` (compute/test/test_surface_repair.cpp's tightFolds, its noise from this file's stream) */
function tightFolds(unit: ArrayLike<number>, faces: Int32Array, sulci: number, noise: number, seed: number): { white: Float64Array; pial: Float64Array } {
  const n = unit.length / 3, R = 10, depth = 4, half = 0.25, thickness = 0.3, period = (2 * Math.PI) / sulci
  const white = new Float64Array(3 * n), pial = new Float64Array(3 * n)
  for (let v = 0; v < n; v++) {
    const x = unit[3 * v]!, y = unit[3 * v + 1]!, z = unit[3 * v + 2]!
    const colatitude = Math.acos(Math.min(1, Math.max(-1, z))), longitude = Math.atan2(y, x)
    let offset = (longitude + Math.PI / sulci) % period
    if (offset < 0) offset += period
    const d = R * Math.abs(offset - period / 2) * Math.sin(colatitude), fade = Math.sin(colatitude) ** 2
    const rp = R - depth * fade * Math.exp(-((d / half) ** 8)), rw = R - thickness - depth * fade * Math.exp(-((d / (half + thickness)) ** 8))
    for (let a = 0; a < 3; a++) { pial[3 * v + a] = rp * unit[3 * v + a]!; white[3 * v + a] = rw * unit[3 * v + a]! }
  }
  const edge = edgesOf(faces, pial, n).meanEdge, g = gaussians(seed)
  for (let i = 0; i < 3 * n; i++) pial[i] += noise * edge * g()
  for (let i = 0; i < 3 * n; i++) white[i] += noise * edge * g()
  return { white, pial }
}

describe('the barrier flow on the TSL engine', () => {
  let chart: ChartSession, nxr: any
  const gpuErrors: string[] = []
  beforeAll(async () => {
    expect(await hasWebGPU()).toBe(true)
    nxr = await (await import(/* @vite-ignore */ __NXR_NEURO__ + '/web.mjs')).nxrSession()
    chart = new ChartSession({ backgroundColor: 0x000000 }); await chart.init()
    assertWebGPU(chart.renderer)
    ;(chart.renderer as any).backend.device.addEventListener('uncapturederror', (e: any) => gpuErrors.push(String(e.error?.message ?? e)))
  })
  afterAll(() => { chart?.dispose() })

  /** the pair, its repair's start and the flow described; both engines run; the counts on the inputs and the crossings of each result */
  async function bothEngines(gapWithinSurface: boolean, steps: number, profile: boolean) {
    const s = new nxr.Session(), gap = 0.1
    const sphere = s.object(s.parametric({ icosahedral: { subdivisions: 4 } }, ['x', 'y', 'z'], null, 'unit sphere').arguments.made.surface)
    const unit = Float64Array.from(sphere.array('positions')), faces = Int32Array.from(sphere.array('faces')), n = unit.length / 3, nf = faces.length / 3
    const { white, pial } = tightFolds(unit, faces, 24, 0.1, 2)
    const surface = (values: Float64Array, name: string) => s.put_made(nxr.Manifold.surface(nxr.array(values, [n, 3]), nxr.array(faces, [nf, 3]), name))
    // the repair's start (the flow not run)
    const begun = s.repair_white_pial(surface(white, 'white'), surface(pial, 'pial'), gap, { max_steps: 0, gap_within_surface: gapWithinSurface })
    expect(begun.result).toBe('applied')
    const startOf = (id: string) => Float64Array.from(s.object(id).array('positions'))
    const start = new Float64Array(6 * n), target = new Float64Array(6 * n), both = new Int32Array(6 * nf), labels = new Int32Array(2 * n).fill(1, n)
    start.set(startOf(begun.arguments.made.white)); start.set(startOf(begun.arguments.made.pial), 3 * n)
    target.set(white); target.set(pial, 3 * n)
    both.set(faces); for (let i = 0; i < 3 * nf; i++) both[3 * nf + i] = faces[i]! + n
    // the flow described by the session
    const pair = s.put_made(nxr.Manifold.surface(nxr.array(start, [2 * n, 3]), nxr.array(both, [2 * nf, 3]), 'white and pial'))
    const x = nxr.Field.made(pair, nxr.array(start, [2 * n, 3]), 'start', 'vector3', 'mm'), t = nxr.Field.made(pair, nxr.array(target, [2 * n, 3]), 'inputs', 'vector3', 'mm')
    const flow = nxr.Operator.function('barrier_flow', pair, pair, { separation: gap, max_steps: steps }, gapWithinSurface ? {} : { surface: nxr.array(labels, [2 * n]) }, 'flow back to the inputs')
    const composition = { fields: [x, t], steps: [{ operator: flow, inputs: { x: x.id, target: t.id }, output: 'flowed', name: 'flowed' }], held: ['flowed'] }
    nxr.operations.check_fits(composition)
    const described = nxr.operations.describe(composition), document = typeof described === 'string' ? JSON.parse(described) : described
    const op = document.operators[0]
    expect(op.form).toBe('barrier_flow')
    // the C++ engine
    let clock = performance.now()
    const cpu = Float64Array.from(Object.values(nxr.operations.execute(composition))[0]!.array('values') as ArrayLike<number>)
    const cpuMs = performance.now() - clock
    // the TSL engine: the description's arrays and inputs given by their names
    const given = { arrays: { [op.inputs.faces]: both, ...(gapWithinSurface ? {} : { [op.inputs.surface]: labels }) }, inputs: { [op.inputs.x]: Float32Array.from(start), [op.inputs.target]: Float32Array.from(target) } }
    clock = performance.now()
    const gpu = await runBarrierFlow(chart.renderer, document, given)
    const gpuMs = performance.now() - clock
    const profiled = profile ? await runBarrierFlow(chart.renderer, document, given, { profile: true }) : null
    expect(gpuErrors).toEqual([])
    // the vertices on their inputs, both counted the same way (within the tolerance's share of the mean edge at the start)
    const near = op.params.tolerance * edgesOf(both, start, 2 * n).meanEdge
    const onInputs = (positions: ArrayLike<number>) => {
      let k = 0
      for (let v = 0; v < 2 * n; v++) if (Math.hypot(positions[3 * v]! - target[3 * v]!, positions[3 * v + 1]! - target[3 * v + 1]!, positions[3 * v + 2]! - target[3 * v + 2]!) <= near) k++
      return k
    }
    // the crossings of a result: each surface's own and between the two (check_shells, the session's)
    const crossings = (positions: ArrayLike<number>) => {
      const rows = (from: number) => Float64Array.from({ length: 3 * n }, (_, i) => positions[from + i]!)
      const checked = s.check_shells([surface(rows(0), 'white flowed'), surface(rows(3 * n), 'pial flowed')], gap).arguments.made
      const value = (name: string) => Number(s.object(checked[name]).array('values')[0])
      return { white: value('shell_0_self_crossing'), pial: value('shell_1_self_crossing'), between: value('pair_0_crossing') }
    }
    const out = { gapWithinSurface, steps, vertices: 2 * n, reachedCpu: onInputs(cpu), reachedGpu: onInputs(gpu.positions), crossCpu: crossings(cpu), crossGpu: crossings(gpu.positions),
      cpuMs: +cpuMs.toFixed(1), gpuMs: +gpuMs.toFixed(1), record: { ...gpu.record, ms: undefined },
      profiledMs: profiled ? Object.fromEntries(Object.entries(profiled.record.ms).map(([k, v]) => [k, +v.toFixed(2)])) : null }
    console.log(JSON.stringify(out))
    expect(out.crossCpu).toEqual({ white: 0, pial: 0, between: 0 })
    expect(out.crossGpu).toEqual({ white: 0, pial: 0, between: 0 })
    expect(gpu.record.programs).toBe(9)
    return out
  }

  for (const gapWithinSurface of [false, true]) {
    it(`agrees with the C++ engine over 32 steps on the tight-fold pair (the gap kept ${gapWithinSurface ? 'within each surface too' : 'between the surfaces only'})`, async () => {
      const out = await bothEngines(gapWithinSurface, 32, false)
      expect(Math.abs(out.reachedGpu - out.reachedCpu)).toBeLessThanOrEqual(0.005 * out.vertices)
    }, 300_000)
  }
  it('agrees with the C++ engine over 500 steps, with no crossing (the time of each kind of step printed)', async () => {
    const out = await bothEngines(false, 500, true)
    expect(Math.abs(out.reachedGpu - out.reachedCpu)).toBeLessThanOrEqual(0.005 * out.vertices)
  }, 300_000)
})
