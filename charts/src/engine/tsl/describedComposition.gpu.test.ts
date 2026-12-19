import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { gpuHarness, hasWebGPU, type GpuHarness } from '../../testing/gpu'
import { DescribedComposition } from './describedComposition'
import type { CompositionDocument, DocumentField, DocumentOperator } from './compositionPlan'
import { graphLayer } from '../../testing/compositionFixtures'

/**
 * THE TSL ENGINE FOR A DESCRIBED COMPOSITION on this machine's GPU, against known answers computed on the host (synthetic). The charts' device offers
 * WebGPU's default 8 storage buffers a program; the tolerance is 1e-5 of the result's peak.
 */
let seed = 11
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5
const values = (n: number) => Float32Array.from({ length: n }, rnd)
const points = (id: string, count: number) => ({ id, kind: 'points', count, cells: [count, null, null, null] as (number | null)[] })
const field = (id: string, manifold: ReturnType<typeof points>, channels: number): DocumentField => ({ id, name: id, manifold, rank: 0, channels, value_type: 'scalar' })
const op = (id: string, form: string, inputs: Record<string, string>, output: string, params: Record<string, any> = {}): DocumentOperator =>
  ({ id, name: id, form, library: 'L-test', from: 'm', to: 'm', inputs, params, output })
const relative = (got: ArrayLike<number>, want: ArrayLike<number>) => {
  let peak = 0, err = 0
  for (let k = 0; k < want.length; k++) { peak = Math.max(peak, Math.abs(want[k]!)); err = Math.max(err, Math.abs(got[k]! - want[k]!)) }
  return got.length === want.length ? err / peak : Infinity
}

describe('the TSL engine runs a described composition as its plan states', () => {
  let h: GpuHarness
  beforeAll(async () => { expect(await hasWebGPU(), 'no WebGPU adapter').toBe(true); h = await gpuHarness() })
  afterAll(() => h?.dispose())

  it('a channel_map with seven adds after it (more buffers than the device allows) is split at the limit, and the neighbour sum that reads its pooled value is right, run after run', async () => {
    // m = W x + b; s = m + y0 + ... + y6 (a pooled value); r = neighbour sum of s over a ring (held). Fused whole, the first program would bind 11 storage buffers:
    // over the device's 8 it fails validation and never runs, and the neighbour sum reads a pooled buffer nothing wrote.
    const n = 300, Ci = 3, Co = 4, K = 2, m = points('m', n)
    const ys = Array.from({ length: 7 }, (_, k) => `y${k}`), chain = ['c', ...ys.map((_, k) => `s${k}`)]
    const doc: CompositionDocument = {
      kind: 'description', version: 1,
      arrays: [{ id: 'w/weights', dtype: 'float32', shape: [Co, Ci] }, { id: 'w/bias', dtype: 'float32', shape: [Co] }, { id: 't/table', dtype: 'int32', shape: [n, K] }],
      fields: [field('x', m, Ci), ...ys.map((y) => field(y, m, Co)), ...chain.map((c) => field(c, m, Co)), field('r', m, Co)],
      operators: [
        op('w', 'channel_map', { x: 'x', weights: 'w/weights', bias: 'w/bias' }, 'c', { relu: false }),
        ...ys.map((y, k) => op(`a${k}`, 'add', { x: chain[k]!, y }, chain[k + 1]!)),
        op('t', 'neighbour_sum', { x: chain[7]!, table: 't/table' }, 'r'),
      ],
      held: ['r'],
    }
    const x = values(n * Ci), weights = values(Co * Ci), bias = values(Co), table = Int32Array.from({ length: n * K }, (_, i) => ((i >> 1) + (i & 1 ? 1 : n - 1)) % n)
    const inputs: Record<string, Float32Array> = { x }
    for (const y of ys) inputs[y] = values(n * Co)
    const s = new Float64Array(n * Co)
    for (let c = 0; c < n; c++) for (let o = 0; o < Co; o++) {
      let v = bias[o]!
      for (let i = 0; i < Ci; i++) v += weights[o * Ci + i]! * x[c * Ci + i]!
      for (const y of ys) v += inputs[y]![c * Co + o]!
      s[c * Co + o] = v
    }
    const want = new Float64Array(n * Co)
    for (let c = 0; c < n; c++) for (let k = 0; k < K; k++) { const j = table[c * K + k]!; for (let o = 0; o < Co; o++) want[c * Co + o] += s[j * Co + o]! }

    expect(h.device.limits.maxStorageBuffersPerShaderStage).toBe(8)
    const engine = new DescribedComposition(h.renderer, doc, { arrays: { 'w/weights': weights, 'w/bias': bias, 't/table': table }, inputs })
    h.device.pushErrorScope('validation')
    engine.run()
    const refused = await h.device.popErrorScope()
    expect(relative(await engine.read('r'), want)).toBeLessThan(1e-5)
    expect(refused?.message ?? null).toBeNull()
    expect(engine.plan.slotOf.has(chain[7]!)).toBe(true)   // the neighbour sum reads a pooled value
    expect(engine.plan.steps.map((st) => [st.operator.form, st.storageBuffers])).toEqual([['channel_map', 8], ['add', 5], ['neighbour_sum', 3]])
    engine.run(); engine.run()
    expect(relative(await engine.read('r'), want)).toBeLessThan(1e-5)
    engine.dispose()
  })

  it('an expression reads input fields by role (the C++ engine\'s cases, test_expression_reads_fields): min-max rescaling on points and on a lattice, coordinates and a one-cell field together, two components', async () => {
    // on points: values 2 5 3 9 4, reduced to their minimum and maximum, then (value - low) / (high - low)
    const cloud = points('cloud', 5), one = points('one', 1), positions = Float32Array.from({ length: 15 }, (_, i) => (i % 3 === 0 ? i / 3 : 0))
    const coordinates = { kind: 'positions', names: ['x', 'y', 'z'], count: 5, manifold: { kind: 'points', cells: [5, null, null, null] } }
    const intensity = Float32Array.from([2, 5, 3, 9, 4])
    const rescale = (on: any, cells: number, coords: any, extraArrays: CompositionDocument['arrays'], extraInputs: Record<string, string>): CompositionDocument => ({
      kind: 'description', version: 1, arrays: extraArrays,
      fields: [{ ...field('v', on, 1) }, field('low', one, 1), field('high', one, 1), field('scaled', on, 1)],
      operators: [op('least', 'reduce', { x: 'v' }, 'low', { rule: 'minimum' }), op('most', 'reduce', { x: 'v' }, 'high', { rule: 'maximum' }),
        op('unit', 'expression', { value: 'v', low: 'low', high: 'high', ...extraInputs }, 'scaled', { expression: '(value - low) / (high - low)', coordinates: { ...coords, count: cells } })],
      held: ['scaled'],
    })
    const run = async (doc: CompositionDocument, arrays: Record<string, any>, inputs: Record<string, Float32Array>, id: string) => {
      const engine = new DescribedComposition(h.renderer, doc, { arrays, inputs })
      engine.run()
      const got = await engine.read(id)
      engine.dispose()
      return got
    }
    const onPoints = await run(rescale(cloud, 5, coordinates, [{ id: 'cloud/positions', dtype: 'float32', shape: [5, 3] }], { positions: 'cloud/positions' }), { 'cloud/positions': positions }, { v: intensity }, 'scaled')
    expect(relative(onPoints, Array.from(intensity, (v) => (v - 2) / 7))).toBeLessThan(1e-6)

    // on a lattice of 4 x 3 x 2 voxels: (7 k mod 11) - 3
    const grid = { id: 'grid', kind: 'lattice', shape: [4, 3, 2] } as any
    const volume = Float32Array.from({ length: 24 }, (_, k) => ((k * 7) % 11) - 3)
    const low = Math.min(...volume), high = Math.max(...volume)
    const lattice = { kind: 'lattice', names: ['i', 'j', 'k', 'x', 'y', 'z'], shape: [4, 3, 2], voxel_to_mm: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }
    const onLattice = await run(rescale(grid, 24, lattice, [], {}), {}, { v: volume }, 'scaled')
    expect(relative(onLattice, Array.from(volume, (v) => (v - low) / (high - low)))).toBeLessThan(1e-6)

    // x * scale + bump (a one-cell field broadcast), and two formulas reading one field
    const mixed: CompositionDocument = {
      kind: 'description', version: 1, arrays: [{ id: 'cloud/positions', dtype: 'float32', shape: [5, 3] }],
      fields: [field('scale', one, 1), field('bump', cloud, 1), field('m', cloud, 1), field('p', cloud, 2)],
      operators: [op('mixed', 'expression', { positions: 'cloud/positions', scale: 'scale', bump: 'bump' }, 'm', { expression: 'x * scale + bump', coordinates }),
        op('two', 'expression', { bump: 'bump' }, 'p', { expression: ['bump * 2', 'bump * 3'], coordinates })],
      held: ['m', 'p'],
    }
    const engine = new DescribedComposition(h.renderer, mixed, { arrays: { 'cloud/positions': positions }, inputs: { scale: Float32Array.from([10]), bump: intensity } })
    engine.run()
    expect(Array.from(await engine.read('m'))).toEqual(Array.from(intensity, (v, k) => 10 * k + v))
    expect(Array.from(await engine.read('p'))).toEqual(Array.from(intensity).flatMap((v) => [2 * v, 3 * v]))
    engine.dispose()
  })
  it('add, multiply and maximum read a one-cell field broadcast over every cell (the C++ engine\'s cases, test_form_reduce): shift by the negated minimum, scale by one value, the maximum with a one-cell field', async () => {
    const cloud = points('cloud', 4), one = points('one', 1)
    const doc: CompositionDocument = {
      kind: 'description', version: 1, arrays: [],
      fields: [field('x', cloud, 2), field('low', one, 2), field('neg', one, 2), field('shifted', cloud, 2), field('scale', one, 1), field('scaled', cloud, 2), field('floor', cloud, 2)],
      operators: [op('lowest', 'reduce', { x: 'x' }, 'low', { rule: 'minimum' }), op('negate', 'multiply', { x: 'low' }, 'neg', { c: -1 }),
        op('shift', 'add', { x: 'x', y: 'neg' }, 'shifted'), op('times', 'multiply', { x: 'x', y: 'scale' }, 'scaled'), op('least', 'maximum', { x: 'x', y: 'low' }, 'floor')],
      held: ['shifted', 'scaled', 'floor'],
    }
    const x = Float32Array.from([1, 5, 3, 2, 2, 9, 4, 4])
    const engine = new DescribedComposition(h.renderer, doc, { inputs: { x, scale: Float32Array.from([0.5]) } })
    engine.run()
    expect(Array.from(await engine.read('shifted'))).toEqual([0, 3, 2, 0, 1, 7, 3, 2])   // x minus each channel's minimum (1 and 2)
    expect(Array.from(await engine.read('scaled'))).toEqual([0.5, 2.5, 1.5, 1, 1, 4.5, 2, 2])
    expect(Array.from(await engine.read('floor'))).toEqual(Array.from(x))   // nothing is below its channel's minimum
    engine.dispose()
  })

  it('reduce gives NaN in a channel with a NaN among its cells, the other channels unharmed, as the C++ engine does (test_form_reduce); in one workgroup and across many', async () => {
    const one = points('one', 1)
    const reduce = (cells: number, channels: number, rule: string): CompositionDocument => ({
      kind: 'description', version: 1, arrays: [], fields: [field('x', points(`cloud${cells}`, cells), channels), field('r', one, channels)],
      operators: [op('r', 'reduce', { x: 'x' }, 'r', { rule })], held: ['r'],
    })
    const run = async (doc: CompositionDocument, x: Float32Array) => { const e = new DescribedComposition(h.renderer, doc, { inputs: { x } }); e.run(); const got = await e.read('r'); e.dispose(); return Array.from(got) }
    const small = Float32Array.from([1, 5, NaN, 4, 3, 6])   // 3 cells x 2 channels: channel 0 holds the NaN
    expect(await run(reduce(3, 2, 'maximum'), small)).toEqual([NaN, 6])
    expect(await run(reduce(3, 2, 'minimum'), small)).toEqual([NaN, 4])
    // 70,001 cells x 3 channels (256 workgroups, several cells a thread): one NaN in channel 1, at a cell of a late workgroup
    const cells = 70001, big = Float32Array.from({ length: cells * 3 }, (_, k) => Math.sin(0.37 * k) * 10)
    big[3 * 69000 + 1] = NaN
    let low0 = Infinity, high2 = -Infinity
    for (let c = 0; c < cells; c++) { low0 = Math.min(low0, big[3 * c]!); high2 = Math.max(high2, big[3 * c + 2]!) }
    const most = await run(reduce(cells, 3, 'maximum'), big), least = await run(reduce(cells, 3, 'minimum'), big)
    expect(Number.isNaN(most[1]) && Number.isNaN(least[1])).toBe(true)
    expect(least[0]).toBe(low0)
    expect(most[2]).toBe(high2)
  })

  it('steps of one kind at different shapes share one program (sizes and thread counts are set a step), each with its own values: channel maps from 2, 4 and 9 channels on 1,000 and 300 cells, reductions over each', async () => {
    const big = points('big', 1000), small = points('small', 300), one = points('one', 1)
    const maps: [string, string, number, number, ReturnType<typeof points>][] = [['m1', 'x', 2, 4, big], ['m2', 'c1', 4, 4, big], ['m3', 'z', 9, 4, small]]
    const doc: CompositionDocument = {
      kind: 'description', version: 1,
      arrays: maps.map(([id, , ci, co]) => ({ id: `${id}/weights`, dtype: 'float32', shape: [co, ci] })),
      fields: [field('x', big, 2), field('z', small, 9), field('c1', big, 4), field('c2', big, 4), field('c3', small, 4),
        field('r1', one, 4), field('r2', one, 4), field('r3', one, 4)],
      operators: [
        op('m1', 'channel_map', { x: 'x', weights: 'm1/weights' }, 'c1', { relu: false }),
        op('m2', 'channel_map', { x: 'c1', weights: 'm2/weights' }, 'c2', { relu: false }),
        op('m3', 'channel_map', { x: 'z', weights: 'm3/weights' }, 'c3', { relu: false }),
        op('r1', 'reduce', { x: 'c1' }, 'r1', { rule: 'maximum' }), op('r2', 'reduce', { x: 'c2' }, 'r2', { rule: 'maximum' }), op('r3', 'reduce', { x: 'c3' }, 'r3', { rule: 'maximum' }),
      ],
      held: ['c1', 'c2', 'c3', 'r1', 'r2', 'r3'],
    }
    const arrays: Record<string, Float32Array> = {}
    for (const [id, , ci, co] of maps) arrays[`${id}/weights`] = values(co * ci)
    const given: Record<string, Float32Array> = { x: values(1000 * 2), z: values(300 * 9) }
    const engine = new DescribedComposition(h.renderer, doc, { arrays, inputs: given })
    expect(engine.plan.steps).toHaveLength(6)
    expect(engine.programs).toBe(2)   // one channel map program (2, 4 and 9 input channels; 1,000 and 300 cells) and one reduction program
    engine.run()
    const host: Record<string, Float64Array> = {}
    for (const [id, input, ci, co, m] of maps) {
      const x = host[input] ?? Float64Array.from(given[input]!), W = arrays[`${id}/weights`]!, n = m.count, y = new Float64Array(n * co)
      for (let c = 0; c < n; c++) for (let o = 0; o < co; o++) for (let i = 0; i < ci; i++) y[c * co + o] += W[o * ci + i]! * x[c * ci + i]!
      host[`c${id.slice(1)}`] = y
    }
    for (const k of [1, 2, 3]) {
      const y = host[`c${k}`]!, n = y.length / 4, most = [0, 1, 2, 3].map((o) => { let v = -Infinity; for (let c = 0; c < n; c++) v = Math.max(v, y[c * 4 + o]!); return v })
      expect(relative(await engine.read(`c${k}`), y), `c${k}`).toBeLessThan(1e-5)
      expect(relative(await engine.read(`r${k}`), most), `r${k}`).toBeLessThan(1e-5)
    }
    engine.dispose()
  })

  /** a graph convolution layer with `Co` channels out of inputs of `ci` channels, on n cells: fused, unfused and the host's value (in double) agree */
  async function graphLayerAgrees(n: number, K: number, Co: number, ci: [number, number]) {
    const d = graphLayer(n, K, Co, ci)
    const arrays: Record<string, Float32Array | Int32Array> = {}
    for (const a of d.arrays) arrays[a.id] = a.dtype === 'int32' ? Int32Array.from({ length: n * K }, (_, i) => (i % K === K - 1 ? -1 : Math.floor((rnd() + 0.5) * n) % n)) : values(a.shape.reduce((x, y) => x * y, 1))
    const inputs = { x1: values(n * ci[0]), x2: values(n * ci[1]) }
    const map = (w: string, x: Float32Array, c_in: number) => { const W = arrays[w]!, y = new Float64Array(n * Co); for (let c = 0; c < n; c++) for (let o = 0; o < Co; o++) for (let i = 0; i < c_in; i++) y[c * Co + o] += W[o * c_in + i]! * x[c * c_in + i]!; return y }
    const rel2 = map('rel2/weights', inputs.x2, ci[1]), r = map('rel1/weights', inputs.x1, ci[0]).map((v, k) => v + rel2[k]!)
    const table = arrays['ns/table']!, want = new Float64Array(n * Co), root1 = map('root1/weights', inputs.x1, ci[0]), root2 = map('root2/weights', inputs.x2, ci[1])
    for (let c = 0; c < n; c++) for (let o = 0; o < Co; o++) {
      let v = root1[c * Co + o]! + root2[c * Co + o]! + arrays['root1/bias']![o]!
      for (let k = 0; k < K; k++) { const j = table[c * K + k]!; if (j >= 0) v += r[j * Co + o]! }
      want[c * Co + o] = Math.max(0, v * arrays['deg/y']![c]! + arrays['shift/y']![o]!)
    }
    const fused = new DescribedComposition(h.renderer, d, { arrays, inputs })
    expect(fused.plan.steps.map((st) => [st.operator.form, st.gather ? 1 : 0, st.stacked.length, st.epilogue.length])).toEqual([['channel_map', 0, 1, 0], ['channel_map', 1, 1, 0], ['multiply', 0, 0, 2]])
    const unfused = new DescribedComposition(h.renderer, { ...d, held: d.fields.map((f) => f.id).filter((id) => !['x1', 'x2'].includes(id)) }, { arrays, inputs })
    expect(unfused.plan.steps).toHaveLength(d.operators.length)
    fused.run(); unfused.run()
    const got = await fused.read('out'), chain = await unfused.read('out')
    expect(relative(got, want), `${Co} channels from ${ci}`).toBeLessThan(1e-5)
    expect(relative(got, chain), `${Co} channels from ${ci}`).toBeLessThan(1e-6)
    fused.dispose(); unfused.dispose()
  }
  it('a graph convolution layer fused into two steps (stacked maps, the neighbour sum gathered in the root maps\' thread, the epilogue) gives the unfused chain\'s values', async () => {
    await graphLayerAgrees(2000, 6, 4, [3, 2])
  })
  it('the same layer through the TILED channel map (output channels a multiple of 8, at least 16): 64 channels from 64 and 17 (a partial round of 16), 16 from 3 and 8, 128 from 32 and 5 (two tiles of channels); cells not a whole number of tiles', async () => {
    await graphLayerAgrees(2000, 6, 64, [64, 17])
    await graphLayerAgrees(1000, 4, 16, [3, 8])
    await graphLayerAgrees(130, 7, 128, [32, 5])
    await graphLayerAgrees(70, 3, 40, [9, 1])
  })
})
