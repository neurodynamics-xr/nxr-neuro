import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { gpuHarness, hasWebGPU, type GpuHarness } from '../../src/testing/gpu'
import { DescribedComposition } from '../../src/engine/tsl/describedComposition'

declare const __NXR_NEURO__: string

/**
 * PARITY: the same composition through the core's C++ engine (`operations.execute`, in WebAssembly) and through the TSL engine (the description
 * `operations.describe` writes, its arrays and input fields handed in from the objects). Every held field is compared. The C++ engine computes in double and
 * hands back float32; the TSL engine computes in float32: the tolerance is 2e-5 of the held field's peak magnitude.
 */
const TOLERANCE = 2e-5

type Nxr = any
const measured: Record<string, unknown>[] = []

/** the arrays a description names, by id (<operator id>/<role>), taken from the objects that hold them; the input fields' values by id */
function gather(nodes: any[]): Record<string, any> {
  const out: Record<string, any> = {}
  for (const n of nodes) for (const role of n.array_names()) out[`${n.id}/${role}`] = n.array(role)
  return out
}

describe('the TSL engine runs the description the core writes, as the C++ engine does', () => {
  let h: GpuHarness, nxr: Nxr, session: any
  beforeAll(async () => {
    expect(await hasWebGPU(), 'no WebGPU adapter').toBe(true)
    h = await gpuHarness()
    nxr = await (await import(/* @vite-ignore */ __NXR_NEURO__ + '/web.mjs')).nxrSession()
    session = new nxr.Session()
  })
  afterAll(() => { console.log('MEASURED ' + JSON.stringify(measured, null, 1)); h?.dispose() })

  /** run one composition both ways and compare every held field; `nodes` the objects holding the arrays; returns the engine for further checks */
  async function parity(name: string, composition: any, nodes: any[], inputs: any[] = []) {
    const want = nxr.operations.execute(composition)
    const doc = nxr.operations.describe(composition)
    const arrays = gather([...composition.steps.map((s: any) => s.operator), ...nodes])
    const given: Record<string, any> = {}
    for (const f of inputs) given[f.id] = f.array('values')
    const engine = new DescribedComposition(h.renderer, doc, { arrays, inputs: given })
    const t0 = performance.now()
    engine.run()
    await h.device.queue.onSubmittedWorkDone()
    const firstRunMs = performance.now() - t0   // includes compiling the programs
    const runs = 20, t1 = performance.now()
    for (let r = 0; r < runs; r++) engine.run()
    await h.device.queue.onSubmittedWorkDone()
    const runMs = (performance.now() - t1) / runs
    const worst: Record<string, number> = {}
    for (const id of doc.held) {
      const got = await engine.read(id)
      if (!want[id].values) {   // a threshold: the C++ engine holds the Selection of the cells it keeps; the TSL engine holds the 0 / 1 field, the same cells
        const members = new Set(Array.from(want[id].array(want[id].array_names()[0]) as ArrayLike<number | bigint>, Number))
        const channels = got.length / (doc.fields.find((f: any) => f.id === id).manifold.count ?? got.length)
        const kept = new Set<number>()
        for (let k = 0; k < got.length; k++) if (got[k] !== 0) kept.add(Math.floor(k / channels))
        expect([...kept].sort((a, b) => a - b), `${name}: ${id}`).toEqual([...members].sort((a, b) => a - b))
        worst[id] = 0
        continue
      }
      const ref = want[id].values as ArrayLike<number>
      expect(got.length, `${name}: ${id}`).toBe(ref.length)
      let peak = 0, err = 0
      for (let k = 0; k < ref.length; k++) { peak = Math.max(peak, Math.abs(ref[k]!)); err = Math.max(err, Math.abs(got[k]! - ref[k]!)) }
      if (err / (peak || 1) > TOLERANCE) { let w = 0; for (let k = 0; k < ref.length; k++) if (Math.abs(got[k]! - ref[k]!) > Math.abs(got[w]! - ref[w]!)) w = k; console.log('DEBUG', name, id, w, got[w], ref[w], 'positions', Array.from(nodes[0].array('positions').slice(3 * w, 3 * w + 3))) }
      worst[id] = peak > 0 ? err / peak : err
      if (name.includes('zero')) expect(Array.from(ref).filter((v) => v !== 0).length, `${name}: some points are inside and some outside`).toBeGreaterThan(0)
      expect(worst[id], `${name}: ${id} (peak ${peak})`).toBeLessThan(TOLERANCE)
    }
    measured.push({ name, steps: engine.plan.steps.length, programs: engine.programs, buildMs: +engine.buildMs.toFixed(1), firstRunMs: +firstRunMs.toFixed(1), runMs: +runMs.toFixed(3),
      peakBytes: engine.plan.bytes.peak, documentPeakBytes: doc.bytes.peak, pool: engine.plan.bytes.pool, worst: Math.max(...Object.values(worst)) })
    expect(engine.plan.bytes.peak).toBeLessThanOrEqual(doc.bytes.peak as number)
    return { engine, doc, want }
  }

  it('expression on a surface (formula of positions), then threshold; and on a volume (a Gaussian: a negative base to a power)', async () => {
    const made = session.parametric({ icosahedral: { subdivisions: 4 } }, ['50*x', '50*y', '50*z'], null, 'sphere')
    const sphere = session.object(made.arguments.made.surface)
    const wave = nxr.Operator.function('expression', sphere, sphere, { expression: 'z / 50 * cos(3 * atan2(y, x))' }, {}, 'wave')
    const keep = nxr.Operator.function('threshold', sphere, sphere, { low: 0.25 }, {}, 'keep')
    const a = await parity('expression + threshold on a sphere', { steps: [{ operator: wave, output: 'wave' }, { operator: keep, inputs: { x: 'wave' }, output: 'keep' }], held: ['wave', 'keep'] }, [sphere])
    expect(a.engine.plan.steps.map((s) => s.operator.form)).toEqual(['expression', 'threshold'])   // wave is held: the threshold is a step of its own
    const volume = nxr.Manifold.volume([24, 24, 24], { voxel_to_mm: [4, 0, 0, -46, 0, 4, 0, -46, 0, 0, 4, -46, 0, 0, 0, 1], name: 'lattice' })
    const blob = nxr.Operator.function('expression', volume, volume, { expression: 'exp(-((x - 10)^2 + y^2 + (z + 5)^2) / 450)' }, {}, 'blob')
    await parity('expression on a volume', { steps: [{ operator: blob, output: 'blob' }], held: ['blob'] }, [volume])
  })

  it('a formula with every function, a vector of two components, and a product of two lines', async () => {
    const volume = nxr.Manifold.volume([6, 5, 4], { voxel_to_mm: [1, 0, 0, -3, 0, 1, 0, -2, 0, 0, 1, -1, 0, 0, 0, 1], name: 'small' })
    const every = nxr.Operator.function('expression', volume, volume, { expression: [
      'sin(x) + cos(y) * tan(z / 4) + asin(x / 8) - acos(y / 8) + atan(z)', 'sinh(x / 4) + cosh(y / 4) - tanh(z) + exp(-x^2 / 9) + log(2 + x * x) + log10(3 + y * y)',
      'sqrt(x * x + 1) + abs(y) + floor(x) + ceil(y) + sign(z) + pow(x, 3) + pow(2, -1) + min(x, y) - max(y, z) + hypot(x, y) + 2^y + (-x)^2 + -x^2'] }, {}, 'every')
    await parity('every function, three components', { steps: [{ operator: every, output: 'every' }], held: ['every'] }, [volume])
    const time = nxr.Manifold.line(16, 0.5, 's', 1, 'time', 'time'), freq = nxr.Manifold.line(8, 2, 'Hz', 0, 'freq', 'frequency')
    const grid = nxr.product(time, freq)
    const chirp = nxr.Operator.function('expression', grid, grid, { expression: 'sin(frequency * time) / (1 + frequency)' }, {}, 'chirp')
    await parity('expression on a product of lines', { steps: [{ operator: chirp, output: 'chirp' }], held: ['chirp'] }, [grid, time, freq])
  })

  it('a chain with its pointwise steps fused: expression, add over cells, multiply by a constant, maximum', async () => {
    const volume = nxr.Manifold.volume([10, 9, 8], { voxel_to_mm: [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1], name: 'lat' })
    const cells = 10 * 9 * 8
    const base = nxr.Operator.function('expression', volume, volume, { expression: 'x - y + z' }, {}, 'base')
    const offset = nxr.Operator.function('add', volume, volume, { over: 'cells' }, { y: Float32Array.from({ length: cells }, (_, k) => Math.sin(k)) }, 'offset')
    const scale = nxr.Operator.function('multiply', volume, volume, { c: 0.25 }, {}, 'scale')
    const floor = nxr.Operator.function('maximum', volume, volume, { c: -2 }, {}, 'floor')
    const r = await parity('expression, add, multiply, maximum (fused)', { steps: [
      { operator: base, output: 'a' }, { operator: offset, inputs: { x: 'a' }, output: 'b' }, { operator: scale, inputs: { x: 'b' }, output: 'c' }, { operator: floor, inputs: { x: 'c' }, output: 'd' }], held: ['d'] }, [volume])
    expect(r.engine.plan.steps.map((s) => [s.operator.form, s.epilogue.map((e) => e.operator.form)])).toEqual([['expression', ['add', 'multiply', 'maximum']]])
    expect(r.engine.programs).toBe(1)
    expect(r.engine.plan.slots).toEqual([])
  })

  it('a one-cell field broadcast over every cell by add, multiply and maximum: shift a volume by its negated minimum and scale it by its inverse range (a reduction made once), the maximum with a one-cell value of one channel', async () => {
    const volume = nxr.Manifold.volume([9, 8, 7], { voxel_to_mm: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], name: 'broadcast volume' })
    const cells = 9 * 8 * 7, one = nxr.Manifold.points({ data: Float64Array.from([0, 0, 0]), shape: [1, 3] }, 'one point broadcast')
    const x = nxr.Field.made(volume, { data: Float32Array.from({ length: cells * 3 }, (_, k) => Math.sin(0.13 * k) * 4 + (k % 3)), shape: [cells, 3] }, 'v3')
    const level = nxr.Field.made(one, Float32Array.from([0.75]), 'level')
    const lowest = nxr.Operator.function('reduce', volume, one, { rule: 'minimum' }, {}, 'lowest')
    const negate = nxr.Operator.function('multiply', one, one, { c: -1 }, {}, 'negate')
    const shift = nxr.Operator.function('add', volume, volume, {}, {}, 'shift')
    const scale = nxr.Operator.function('multiply', volume, volume, {}, {}, 'scale by one value')
    const floor = nxr.Operator.function('maximum', volume, volume, {}, {}, 'floor at one value')
    const r = await parity('one-cell broadcast: shift by the negated minimum, scale and floor by one value', { fields: [x, level], steps: [
      { operator: lowest, inputs: { x: x.id }, output: 'low' }, { operator: negate, inputs: { x: 'low' }, output: 'neg' },
      { operator: shift, inputs: { x: x.id, y: 'neg' }, output: 'shifted' }, { operator: scale, inputs: { x: 'shifted', y: level.id }, output: 'scaled' },
      { operator: floor, inputs: { x: 'scaled', y: level.id }, output: 'floored' }], held: ['floored'] }, [volume, one], [x, level])
    expect(r.engine.plan.steps.map((s) => [s.operator.form, s.epilogue.map((e) => e.operator.form)])).toEqual([['reduce', ['multiply']], ['add', ['multiply', 'maximum']]])
  })

  it('dense over the channels (a field of 3 channels to 5, bias and ReLU fused) and dense over the cells (a matrix between two point sets)', async () => {
    const m = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * 50 }, (_, k) => Math.cos(k)), shape: [50, 3] }, 'points50')
    const field = nxr.Field.made(m, { data: Float32Array.from({ length: 50 * 3 }, (_, k) => Math.sin(0.37 * k) + 0.1), shape: [50, 3] }, 'three')
    const weights = Float32Array.from({ length: 5 * 3 }, (_, k) => Math.cos(1.3 * k))
    const mix = nxr.Operator.function('dense', m, m, { over: 'channels' }, { values: { data: weights, shape: [5, 3] } }, 'mix')
    const bias = nxr.Operator.function('add', m, m, { over: 'channels' }, { y: Float32Array.from([0.1, -0.2, 0.3, -0.4, 0.5]) }, 'bias')
    const relu = nxr.Operator.function('maximum', m, m, { c: 0 }, {}, 'relu')
    const r = await parity('dense over channels, bias, ReLU', { fields: [field], steps: [
      { operator: mix, inputs: { x: field.id }, output: 'mixed' }, { operator: bias, inputs: { x: 'mixed' }, output: 'biased' }, { operator: relu, inputs: { x: 'biased' }, output: 'activated' }], held: ['activated'] }, [m], [field])
    expect(r.engine.plan.steps).toHaveLength(1)
    const to = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * 7 }, (_, k) => Math.sin(k)), shape: [7, 3] }, 'points7')
    const matrix = Float64Array.from({ length: 7 * 50 }, (_, k) => Math.cos(0.11 * k))
    const down = nxr.Operator.made(m, to, { data: matrix, shape: [7, 50] }, 'down')
    await parity('dense over the cells (7 x 50 over 3 channels)', { fields: [field], steps: [{ operator: down, inputs: { x: field.id }, output: 'down' }], held: ['down'] }, [m], [field])
  })

  it('channel_map: 2 to 3 channels with a bias; 3 to 5 with a bias, a residual and the rectifier; 4 to 1 without a bias; 1 to 8 with the rectifier (the C++ golden\'s cases); the tiled map: 64 to 64 with a bias, a residual and the rectifier, 17 to 16 (a partial round of inputs), 5 to 128 (two tiles of channels), on 37 cells (a partial tile)', async () => {
    const cases: [number, number, boolean, boolean, boolean][] = [[2, 3, true, false, false], [3, 5, true, true, true], [4, 1, false, false, false], [1, 8, false, false, true],
      [64, 64, true, true, true], [17, 16, false, false, true], [5, 128, true, false, false]]
    for (const [cin, cout, withBias, withAdd, relu] of cases) {
      const cells = 37, m = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * cells }, (_, k) => k % 7), shape: [cells, 3] }, `cloud${cin}${cout}`)
      const field = nxr.Field.made(m, { data: Float32Array.from({ length: cells * cin }, (_, k) => Math.sin(0.9 * k) * 2), shape: [cells, cin] }, 'x')
      const weights = Float32Array.from({ length: cout * cin }, (_, k) => Math.cos(1.7 * k + cin))
      const arrays: Record<string, any> = { weights: { data: weights, shape: [cout, cin] } }
      if (withBias) arrays.bias = Float32Array.from({ length: cout }, (_, k) => 0.3 * k - 0.5)
      const op = nxr.Operator.function('channel_map', m, m, relu ? { relu: true } : {}, arrays, `map${cin}${cout}`)
      const fields = [field], reads: Record<string, string> = { x: field.id }
      if (withAdd) { const added = nxr.Field.made(m, { data: Float32Array.from({ length: cells * cout }, (_, k) => Math.cos(0.4 * k)), shape: [cells, cout] }, 'added'); fields.push(added); reads.add = added.id }
      const r = await parity(`channel_map ${cin} to ${cout}${withBias ? ', bias' : ''}${withAdd ? ', add' : ''}${relu ? ', ReLU' : ''}`, { fields, steps: [{ operator: op, inputs: reads, output: 'y' }], held: ['y'] }, [m], fields)
      expect(r.engine.plan.steps).toHaveLength(1)
    }
    // a pointwise step after it is fused: 3 to 40 channels (two groups of 20) then multiply by a constant
    const m = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * 20 }, (_, k) => k % 5), shape: [20, 3] }, 'cloud20')
    const field = nxr.Field.made(m, { data: Float32Array.from({ length: 20 * 3 }, (_, k) => Math.sin(k)), shape: [20, 3] }, 'x3')
    const wide = nxr.Operator.function('channel_map', m, m, { relu: true }, { weights: { data: Float32Array.from({ length: 40 * 3 }, (_, k) => Math.cos(k)), shape: [40, 3] } }, 'wide')
    const scale = nxr.Operator.function('multiply', m, m, { c: 0.5 }, {}, 'scale')
    const r = await parity('channel_map 3 to 40, ReLU, then multiply fused', { fields: [field], steps: [{ operator: wide, inputs: { x: field.id }, output: 'w' }, { operator: scale, inputs: { x: 'w' }, output: 's' }], held: ['s'] }, [m], [field])
    expect(r.engine.plan.steps.map((s) => [s.operator.form, s.epilogue.map((e) => e.operator.form)])).toEqual([['channel_map', ['multiply']]])
  })

  /** the output volume of a convolution, placed where its windows are centred (the core's convolution_grid, which the face does not carry): the input's voxel-to-mm times, on each axis, a o + b */
  function convolutionOutput(input: any, shape: number[], voxelToMm: number[], kernel: number, stride: number, pad: number, transpose: boolean, name: string) {
    const extent = shape.map((n) => (transpose ? (n - 1) * stride - 2 * pad + kernel : Math.floor((n + 2 * pad - kernel) / stride) + 1))
    const centre = (kernel - 1) / 2 - pad, a = transpose ? 1 / stride : stride, b = transpose ? -centre / stride : centre
    const placed = voxelToMm.slice()   // column c of the product: the input's column c times a, and the translation gains b times the three axis columns
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 3; c++) placed[4 * r + c] = voxelToMm[4 * r + c]! * a
      placed[4 * r + 3] = voxelToMm[4 * r + 3]! + b * (voxelToMm[4 * r]! + voxelToMm[4 * r + 1]! + voxelToMm[4 * r + 2]!)
    }
    return nxr.Manifold.volume(extent, { voxel_to_mm: placed, name })
  }

  it('convolution as torch\'s conv3d and conv_transpose3d: strides, padding, a pointwise and an even kernel, transposed, a bias, an added field and the rectifier', async () => {
    const voxelToMm = [2, 0, 0, -5, 0, 2, 0, 3, 0, 0, 2, 1, 0, 0, 0, 1]
    for (const shape of [[6, 5, 4], [3, 4, 8], [4, 3, 5]]) {   // the last axis 4 and 8 (four voxels a thread), 5 (one)
    const cells = shape[0]! * shape[1]! * shape[2]!
    // [Cin, Cout, kernel, stride, pad, transpose, bias, add, relu]
    const cases: [number, number, number, number, number, boolean, boolean, boolean, boolean][] = [
      [2, 3, 3, 1, 1, false, true, true, true], [2, 3, 3, 2, 0, false, false, false, false], [2, 3, 1, 1, 0, false, true, false, false], [2, 3, 2, 1, 0, false, false, true, false],
      [3, 2, 3, 1, 1, true, true, false, false], [3, 2, 3, 2, 1, true, true, true, true], [3, 2, 4, 2, 1, true, false, false, false], [2, 40, 3, 1, 1, false, true, false, true]]
    for (const [cin, cout, kernel, stride, pad, transpose, withBias, withAdd, relu] of cases) {
      const name = `conv ${cin}->${cout} k${kernel} s${stride} p${pad}${transpose ? ' transposed' : ''} on ${shape.join('x')}`
      const input = nxr.Manifold.volume(shape, { voxel_to_mm: voxelToMm, name: `in ${name}` })
      const output = convolutionOutput(input, shape, voxelToMm, kernel, stride, pad, transpose, `out ${name}`)
      const x = nxr.Field.made(input, { data: Float32Array.from({ length: cells * cin }, (_, k) => Math.sin(0.37 * k) + 0.1), shape: [cells, cin] }, 'x')
      const taps = kernel ** 3, wshape = transpose ? [cin, cout, kernel, kernel, kernel] : [cout, cin, kernel, kernel, kernel]
      const arrays: Record<string, any> = { weights: { data: Float32Array.from({ length: cin * cout * taps }, (_, k) => Math.cos(1.3 * k + 0.2) * 0.5), shape: wshape } }
      if (withBias) arrays.bias = Float32Array.from({ length: cout }, (_, k) => 0.05 * k - 0.4)
      const params: Record<string, any> = { kernel }
      if (stride !== 1) params.stride = stride
      if (pad !== 0) params.pad = pad
      if (transpose) params.transpose = true
      if (relu) params.relu = true
      const op = nxr.Operator.function('convolution', input, output, params, arrays, name)
      const fields = [x], reads: Record<string, string> = { x: x.id }
      if (withAdd) {
        const outCells = output.cells(0), added = nxr.Field.made(output, { data: Float32Array.from({ length: outCells * cout }, (_, k) => Math.cos(0.21 * k)), shape: [outCells, cout] }, 'added')
        fields.push(added); reads.add = added.id
      }
      const r = await parity(name, { fields, steps: [{ operator: op, inputs: reads, output: 'y' }], held: ['y'] }, [input, output], fields)
      expect(r.engine.plan.steps).toHaveLength(1)
    }
    }
    const shape = [6, 5, 4], cells = 6 * 5 * 4
    // the rectifier as a step of its own after a convolution is fused into the convolution's thread
    const input = nxr.Manifold.volume(shape, { voxel_to_mm: voxelToMm, name: 'fused in' }), output = convolutionOutput(input, shape, voxelToMm, 3, 1, 1, false, 'fused out')
    const x = nxr.Field.made(input, { data: Float32Array.from({ length: cells * 2 }, (_, k) => Math.sin(0.5 * k)), shape: [cells, 2] }, 'x')
    const conv = nxr.Operator.function('convolution', input, output, { kernel: 3, pad: 1 }, { weights: { data: Float32Array.from({ length: 4 * 2 * 27 }, (_, k) => Math.cos(k)), shape: [4, 2, 3, 3, 3] } }, 'conv')
    const relu = nxr.Operator.function('maximum', output, output, { c: 0 }, {}, 'relu')
    const r = await parity('convolution then maximum fused', { fields: [x], steps: [{ operator: conv, inputs: { x: x.id }, output: 'a' }, { operator: relu, inputs: { x: 'a' }, output: 'b' }], held: ['b'] }, [input, output], [x])
    expect(r.engine.plan.steps.map((s) => [s.operator.form, s.epilogue.map((e) => e.operator.form)])).toEqual([['convolution', ['maximum']]])
  })

  it('sample_at_points: positions in millimetres, voxel indices and [-1, 1], the output manifold\'s own positions, a patch read through an affine map; clamp and zero outside', async () => {
    const shape = [5, 6, 7], voxelToMm = [2, 0, 0, -5, 0, 3, 0, 3, 0, 0, 4, 1, 0, 0, 0, 1], voxels = 5 * 6 * 7, count = 61
    // voxel positions spread evenly (a golden-ratio sequence) from 1.2 voxels below the lattice to 1.2 above it: about a third inside, the rest beyond one axis or another
    const voxel = Float64Array.from({ length: 3 * count }, (_, k) => { const a = k % 3, u = (k * 0.6180339887 + 0.137 * a) % 1; return -1.2 + (shape[a]! + 1.4) * u })
    const millimetres = Float64Array.from(voxel, (_, k) => { const q = Math.floor(k / 3), r = k % 3; return voxelToMm[4 * r]! * voxel[3 * q]! + voxelToMm[4 * r + 1]! * voxel[3 * q + 1]! + voxelToMm[4 * r + 2]! * voxel[3 * q + 2]! + voxelToMm[4 * r + 3]! })
    const normalised = Float64Array.from(voxel, (_, k) => { const q = Math.floor(k / 3), r = k % 3, a = 2 - r; return 2 * voxel[3 * q + a]! / (shape[a]! - 1) - 1 })   // x (the last axis) first
    for (const channels of [8, 3, 20]) {   // 8 (one group), 3 (one group of 3), 20 (two groups of 8... the largest divisor of 20 up to 8 is 5: four groups)
      const volume = nxr.Manifold.volume(shape, { voxel_to_mm: voxelToMm, name: `sampled ${channels}` })
      const x = nxr.Field.made(volume, { data: Float32Array.from({ length: voxels * channels }, (_, k) => Math.sin(0.31 * k) + 0.2 * Math.cos(0.07 * k)), shape: [voxels, channels] }, 'x')
      for (const outside of ['clamp', 'zero']) {
        for (const [coordinates, values] of [['mm', millimetres], ['voxel', voxel], ['normalised', normalised]] as const) {
          const points = nxr.Manifold.points({ data: Float64Array.from({ length: 3 * count }, (_, k) => k), shape: [count, 3] }, `points ${channels} ${outside} ${coordinates}`)
          const where = nxr.Field.made(points, { data: Float32Array.from(values), shape: [count, 3] }, 'where')
          const op = nxr.Operator.function('sample_at_points', volume, points, { outside, coordinates }, {}, `sample ${coordinates}`)
          const r = await parity(`sample ${channels} channels, ${coordinates}, ${outside}`, { fields: [x, where], steps: [{ operator: op, inputs: { x: x.id, points: where.id }, output: 'y' }], held: ['y'] }, [volume], [x, where])
          expect(r.engine.plan.steps).toHaveLength(1)
        }
        // the output manifold's own positions, in millimetres: no field of positions
        const own = nxr.Manifold.points({ data: millimetres, shape: [count, 3] }, `own ${channels} ${outside}`)
        const readOwn = nxr.Operator.function('sample_at_points', volume, own, { outside }, {}, 'read at own')
        await parity(`sample ${channels} channels, the output's own positions, ${outside}`, { fields: [x], steps: [{ operator: readOwn, inputs: { x: x.id }, output: 'y' }], held: ['y'] }, [volume, own], [x])
        // the patch read: every voxel of a 4 x 5 x 3 lattice at the source voxel an affine map (a rotation about the middle axis, a scale and an offset) gives
        const patch = nxr.Manifold.volume([4, 5, 3], { name: `patch ${channels} ${outside}` })
        const affine = [0.9, 0.1, 0.8, 0.35, -0.2, 1.1, 0.15, 0.4, -0.7, 0.2, 1.6, 0.25, 0, 0, 0, 1]
        const readPatch = nxr.Operator.function('sample_at_points', volume, patch, { outside, affine }, {}, 'read patch')
        await parity(`sample ${channels} channels, a patch read through an affine map, ${outside}`, { fields: [x], steps: [{ operator: readPatch, inputs: { x: x.id }, output: 'y' }], held: ['y'] }, [volume, patch], [x])
      }
    }
  })

  it('reduce: the minimum and the maximum over all cells, one value a channel, on odd sizes (one cell, fewer than a workgroup, a whole number of workgroups plus a few, several rounds a thread), points and a lattice', async () => {
    const result = (name: string) => nxr.Manifold.points({ data: Float64Array.from([0, 0, 0]), shape: [1, 3] }, name)
    // [cells, channels]; 70000 cells make 256 workgroups of 64 threads, each thread taking several cells; 20 channels make groups of 5
    for (const [cells, channels] of [[1, 1], [7, 3], [64, 1], [1001, 2], [64 * 7 + 3, 8], [70001, 8], [5000, 20]] as const) {
      const on = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * cells }, (_, k) => k % 11), shape: [cells, 3] }, `cloud ${cells}`)
      // values all below zero in some channels and all above in others, so the identity of the rule is never the answer
      const field = nxr.Field.made(on, { data: Float32Array.from({ length: cells * channels }, (_, k) => (k % channels) % 2 === 0 ? -50 - Math.abs(Math.sin(0.37 * k)) * 7 : 50 + Math.sin(0.91 * k) * 9), shape: [cells, channels] }, 'x')
      for (const rule of ['minimum', 'maximum']) {
        const to = result(`one point ${cells} ${rule}`), op = nxr.Operator.function('reduce', on, to, { rule }, {}, rule)
        const r = await parity(`reduce ${rule} of ${cells} cells x ${channels} channels`, { fields: [field], steps: [{ operator: op, inputs: { x: field.id }, output: 'r' }], held: ['r'] }, [on, to], [field])
        expect(r.engine.plan.steps).toHaveLength(1)
        expect(r.engine.programs).toBe(1)
      }
    }
    // on a lattice, with a pointwise step fused into the second pass
    const volume = nxr.Manifold.volume([9, 8, 7], { voxel_to_mm: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], name: 'reduced volume' })
    const field = nxr.Field.made(volume, { data: Float32Array.from({ length: 9 * 8 * 7 * 3 }, (_, k) => Math.sin(0.13 * k) * 4 + (k % 3)), shape: [9 * 8 * 7, 3] }, 'v')
    const to = result('one point of a volume'), most = nxr.Operator.function('reduce', volume, to, { rule: 'maximum' }, {}, 'most'), scale = nxr.Operator.function('multiply', to, to, { c: -2 }, {}, 'scale')
    const r = await parity('reduce a volume, then multiply fused', { fields: [field], steps: [{ operator: most, inputs: { x: field.id }, output: 'm' }, { operator: scale, inputs: { x: 'm' }, output: 's' }], held: ['s'] }, [volume, to], [field])
    expect(r.engine.plan.steps.map((s) => [s.operator.form, s.epilogue.map((e) => e.operator.form)])).toEqual([['reduce', ['multiply']]])
    expect(r.engine.plan.bytes.scratch).toBe(4 * 3 * 8)   // 8 workgroups of 64 threads (504 cells), 3 channels
  })

  it('reduce with a NaN among a channel\'s cells gives NaN there on both engines, the other channels the same', async () => {
    for (const [cells, at] of [[5, 2], [70001, 69000]] as const) {
      const on = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * cells }, (_, k) => k % 7), shape: [cells, 3] }, `nan cloud ${cells}`)
      const data = Float32Array.from({ length: cells * 2 }, (_, k) => Math.sin(0.37 * k) * 10)
      data[2 * at] = NaN
      const x = nxr.Field.made(on, { data, shape: [cells, 2] }, 'with a NaN')
      for (const rule of ['minimum', 'maximum']) {
        const to = nxr.Manifold.points({ data: Float64Array.from([0, 0, 0]), shape: [1, 3] }, `nan result ${cells} ${rule}`), op = nxr.Operator.function('reduce', on, to, { rule }, {}, rule)
        const composition = { fields: [x], steps: [{ operator: op, inputs: { x: x.id }, output: 'r' }], held: ['r'] }
        const want = Array.from(nxr.operations.execute(composition).r.values as ArrayLike<number>)
        const engine = new DescribedComposition(h.renderer, nxr.operations.describe(composition), { inputs: { [x.id]: x.array('values') } })
        engine.run()
        const got = Array.from(await engine.read('r'))
        engine.dispose()
        expect(Number.isNaN(want[0]) && Number.isNaN(got[0]), `${rule} of ${cells} cells: NaN in channel 0`).toBe(true)
        expect(got[1], `${rule} of ${cells} cells: channel 1`).toBe(want[1])
      }
    }
  })

  it('neighbour sum on a surface, and the three slices of a volume (restriction, a gather)', async () => {
    const made = session.parametric({ icosahedral: { subdivisions: 3 } }, ['50*x', '50*y', '50*z'], null, 'sphere3')
    const sphere = session.object(made.arguments.made.surface)
    const n = sphere.cells(0), K = 6
    const table = Int32Array.from({ length: n * K }, (_, k) => (k % K === 5 ? -1 : (Math.floor(k / K) * 7 + k * 13) % n))
    const field = nxr.Field.made(sphere, { data: Float32Array.from({ length: n * 2 }, (_, k) => Math.sin(k * 0.01)), shape: [n, 2] }, 'two')
    const sum = nxr.Operator.function('neighbour_sum', sphere, sphere, {}, { table: { data: table, shape: [n, K] } }, 'sum')
    await parity('neighbour sum (2 channels, K = 6 with padding)', { fields: [field], steps: [{ operator: sum, inputs: { x: field.id }, output: 'sum' }], held: ['sum'] }, [sphere], [field])

    const shape = [12, 10, 8] as [number, number, number]
    const lattice = nxr.Manifold.volume(shape, { voxel_to_mm: [3, 0, 0, -18, 0, 3, 0, -15, 0, 0, 3, -12, 0, 0, 0, 1], name: 'sliced' })
    const intensity = nxr.Field.made(lattice, Float32Array.from({ length: 12 * 10 * 8 }, (_, k) => Math.sin(k * 0.05)), 'intensity')
    const s2 = new nxr.Session(); s2.put_made(lattice); s2.put_made(intensity)
    const planes = [['k', 4], ['j', 5], ['i', 6]].map(([axis, index]) => s2.object(s2.slice(lattice, axis, index).arguments.made.operator))
    await parity('three slices of a volume', { fields: [intensity], steps: planes.map((p, k) => ({ operator: p, inputs: { x: intensity.id }, output: `slice${k}` })), held: planes.map((_, k) => `slice${k}`) }, [lattice], [intensity])
  })

  /** the time of a step kind on realistic shapes: described by the core, built and run by the TSL engine (no C++ run: the C++ engine is the reference of the checks above) */
  it('measures each kind of step on realistic shapes (first run with compile, then mean of 20 runs)', async () => {
    const time = async (name: string, composition: any, nodes: any[], inputs: any[], bytesMoved: number) => {
      const doc = nxr.operations.describe(composition)
      const arrays = gather([...composition.steps.map((s: any) => s.operator), ...nodes])
      const given: Record<string, any> = {}
      for (const f of inputs) given[f.id] = f.array('values')
      const engine = new DescribedComposition(h.renderer, doc, { arrays, inputs: given })
      const t0 = performance.now(); engine.run(); await h.device.queue.onSubmittedWorkDone(); const first = performance.now() - t0
      const t1 = performance.now(); for (let r = 0; r < 20; r++) engine.run(); await h.device.queue.onSubmittedWorkDone(); const run = (performance.now() - t1) / 20
      const sample = await engine.read(doc.held[0]); expect(sample.every((v) => Number.isFinite(v))).toBe(true)
      measured.push({ name: `REAL ${name}`, steps: engine.plan.steps.length, programs: engine.programs, buildMs: +engine.buildMs.toFixed(1), firstRunMs: +first.toFixed(1), runMs: +run.toFixed(3),
        peakBytes: engine.plan.bytes.peak, megabytesMovedMin: +(bytesMoved / 1e6).toFixed(1), gigabytesPerSecond: +(bytesMoved / 1e9 / (run / 1e3)).toFixed(1) })
      engine.dispose()
    }
    const n = 96, cells = n ** 3, shape = [n, n, n] as [number, number, number]
    const volume = nxr.Manifold.volume(shape, { voxel_to_mm: [2, 0, 0, -96, 0, 2, 0, -96, 0, 0, 2, -96, 0, 0, 0, 1], name: 'big' })
    const blob = nxr.Operator.function('expression', volume, volume, { expression: 'exp(-(x^2 + y^2 + z^2) / 900) * cos(x / 7)' }, {}, 'blob')
    await time('expression, 96^3 voxels', { steps: [{ operator: blob, output: 'blob' }], held: ['blob'] }, [volume], [], 4 * cells)
    const features = nxr.Field.made(volume, { data: Float32Array.from({ length: cells * 8 }, (_, k) => Math.sin(k * 1e-3)), shape: [cells, 8] }, 'features')
    for (const [cin, cout] of [[8, 16], [16, 16]] as const) {
      const input = cin === 8 ? features : nxr.Field.made(volume, { data: Float32Array.from({ length: cells * cin }, (_, k) => Math.sin(k * 1e-3)), shape: [cells, cin] }, 'wide')
      const mix = nxr.Operator.function('dense', volume, volume, { over: 'channels' }, { values: { data: Float32Array.from({ length: cout * cin }, (_, k) => Math.cos(k)), shape: [cout, cin] } }, 'mix')
      const bias = nxr.Operator.function('add', volume, volume, { over: 'channels' }, { y: Float32Array.from({ length: cout }, (_, k) => k * 0.01) }, 'bias')
      const relu = nxr.Operator.function('maximum', volume, volume, { c: 0 }, {}, 'relu')
      await time(`dense over channels ${cin} to ${cout} + bias + ReLU fused, 96^3`, { fields: [input], steps: [
        { operator: mix, inputs: { x: input.id }, output: 'a' }, { operator: bias, inputs: { x: 'a' }, output: 'b' }, { operator: relu, inputs: { x: 'b' }, output: 'c' }], held: ['c'] }, [volume], [input], 4 * cells * (cin + cout))
    }
    for (const [side, channels] of [[96, 8], [48, 16]] as const) {   // the reconstruction network's shapes: 8 to 8 channels on 96^3, 16 to 16 on 48^3, k = 3, padding 1, bias and ReLU in the thread
      const lattice = [side, side, side], mm = [2, 0, 0, -side, 0, 2, 0, -side, 0, 0, 2, -side, 0, 0, 0, 1], voxels = side ** 3
      const from = nxr.Manifold.volume(lattice, { voxel_to_mm: mm, name: `conv in ${side}` }), to = convolutionOutput(from, lattice, mm, 3, 1, 1, false, `conv out ${side}`)
      const input = nxr.Field.made(from, { data: Float32Array.from({ length: voxels * channels }, (_, k) => Math.sin(k * 1e-3)), shape: [voxels, channels] }, 'input')
      const conv = nxr.Operator.function('convolution', from, to, { kernel: 3, pad: 1, relu: true }, {
        weights: { data: Float32Array.from({ length: channels * channels * 27 }, (_, k) => Math.cos(k) * 0.1), shape: [channels, channels, 3, 3, 3] }, bias: Float32Array.from({ length: channels }, (_, k) => 0.01 * k) }, 'conv')
      await time(`convolution ${channels} to ${channels} channels, k = 3, ${side}^3, bias and ReLU fused`, { fields: [input], steps: [{ operator: conv, inputs: { x: input.id }, output: 'c' }], held: ['c'] }, [from, to], [input], 4 * voxels * 2 * channels)
    }
    {   // 8 channels read at 160,000 points of a 96^3 volume (a cortical surface's vertices: scattered positions, in millimetres)
      const lattice = [96, 96, 96], mm = [2, 0, 0, -96, 0, 2, 0, -96, 0, 0, 2, -96, 0, 0, 0, 1], voxels = 96 ** 3, points = 160000
      const volume = nxr.Manifold.volume(lattice, { voxel_to_mm: mm, name: 'sampled big' })
      const x = nxr.Field.made(volume, { data: Float32Array.from({ length: voxels * 8 }, (_, k) => Math.sin(k * 1e-3)), shape: [voxels, 8] }, 'volume values')
      const where = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * points }, (_, k) => -90 + 180 * ((k * 0.6180339887 + 0.37 * (k % 3)) % 1)), shape: [points, 3] }, 'scattered')
      const read = nxr.Operator.function('sample_at_points', volume, where, { outside: 'clamp' }, {}, 'read')
      await time('sample_at_points, 8 channels at 160,000 points of a 96^3 volume (bytes: the cache-less 8 corners an output)', { fields: [x], steps: [{ operator: read, inputs: { x: x.id }, output: 'v' }], held: ['v'] }, [volume, where], [x], points * (12 + 4 * 8 + 8 * 4 * 8))
    }
    {   // the extremes of 96^3 voxels x 8 channels (one pass over the field: its bytes are the least that can be moved)
      const lattice = [96, 96, 96], voxels = 96 ** 3, volume = nxr.Manifold.volume(lattice, { voxel_to_mm: [2, 0, 0, -96, 0, 2, 0, -96, 0, 0, 2, -96, 0, 0, 0, 1], name: 'reduced big' })
      const field = nxr.Field.made(volume, { data: Float32Array.from({ length: voxels * 8 }, (_, k) => Math.sin(k * 1e-3) * 3), shape: [voxels, 8] }, 'features to reduce')
      for (const rule of ['minimum', 'maximum']) {
        const to = nxr.Manifold.points({ data: Float64Array.from([0, 0, 0]), shape: [1, 3] }, `one point ${rule}`), op = nxr.Operator.function('reduce', volume, to, { rule }, {}, rule)
        await time(`reduce ${rule} over 96^3 voxels x 8 channels`, { fields: [field], steps: [{ operator: op, inputs: { x: field.id }, output: 'r' }], held: ['r'] }, [volume, to], [field], 4 * voxels * 8)
      }
    }
    const made = session.parametric({ icosahedral: { subdivisions: 6 } }, ['50*x', '50*y', '50*z'], null, 'sphere6')
    const sphere = session.object(made.arguments.made.surface), v = sphere.cells(0), K = 7
    const sphereField = nxr.Field.made(sphere, { data: Float32Array.from({ length: v * 16 }, (_, k) => Math.sin(k * 1e-3)), shape: [v, 16] }, 'sixteen')
    const table = nxr.Operator.function('neighbour_sum', sphere, sphere, {}, { table: { data: Int32Array.from({ length: v * K }, (_, k) => (k % K === K - 1 ? -1 : (Math.floor(k / K) * 5 + k) % v)), shape: [v, K] } }, 'sum')
    await time(`neighbour sum, ${v} vertices x 16 channels, K = 7`, { fields: [sphereField], steps: [{ operator: table, inputs: { x: sphereField.id }, output: 's' }], held: ['s'] }, [sphere], [sphereField], 4 * v * 16 * (1 + 6) + 4 * v * K)
    const from = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * 4096 }, (_, k) => Math.cos(k)), shape: [4096, 3] }, 'from4096')
    const to = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * 1024 }, (_, k) => Math.sin(k)), shape: [1024, 3] }, 'to1024')
    const rows = nxr.Field.made(from, { data: Float32Array.from({ length: 4096 * 4 }, (_, k) => Math.sin(k)), shape: [4096, 4] }, 'four')
    const matrix = nxr.Operator.made(from, to, { data: Float32Array.from({ length: 1024 * 4096 }, (_, k) => Math.cos(k * 1e-2)), shape: [1024, 4096] }, 'matrix')
    await time('dense over the cells, 1024 x 4096 matrix on 4 channels', { fields: [rows], steps: [{ operator: matrix, inputs: { x: rows.id }, output: 'm' }], held: ['m'] }, [from, to], [rows], 4 * 1024 * 4096)
    const planes = [['k', 48], ['j', 48], ['i', 48]].map(([axis, index]) => { const s2 = new nxr.Session(); s2.put_made(volume); s2.put_made(features); return s2.object(s2.slice(volume, axis, index).arguments.made.operator) })
    await time('three slices of 96^3 x 8 channels (restriction)', { fields: [features], steps: planes.map((p: any, k: number) => ({ operator: p, inputs: { x: features.id }, output: `s${k}` })), held: planes.map((_: any, k: number) => `s${k}`) }, [volume], [features], 4 * 3 * n * n * 8 * 2)
  })

  it('refuses what the engine lacks, by name, before anything is made', async () => {
    const m = nxr.Manifold.points({ data: Float32Array.from({ length: 3 * 10 }, (_, k) => k), shape: [10, 3] }, 'p10')
    const field = nxr.Field.made(m, Float32Array.from({ length: 10 }, (_, k) => k), 'f')
    const csr = nxr.Operator.csr(m, m, Float64Array.from([1, 1]), Int32Array.from([0, 1]), Int32Array.from([0, 1, ...new Array(9).fill(2)]), 'diagonal')
    const doc = nxr.operations.describe({ fields: [field], steps: [{ operator: csr, inputs: { x: field.id }, output: 'y' }], held: ['y'] })
    expect(() => new DescribedComposition(h.renderer, doc, { arrays: {}, inputs: {} })).toThrow(/sparse.*CPU engine only|not realised on the TSL engine/)
  })
})
