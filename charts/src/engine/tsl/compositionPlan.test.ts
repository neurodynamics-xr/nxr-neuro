import { describe, it, expect } from 'vitest'
import { graphLayer } from '../../testing/compositionFixtures'
import { DEFAULT_STORAGE_BUFFERS, convolutionExtent, planComposition, reduceWorkgroups, type CompositionDocument, type DocumentField, type DocumentOperator } from './compositionPlan'

/** documents as the core writes them (synthetic): points of 10 cells, 2 channels, steps chained so that fusion and the pool can be told apart */
const points = (count: number) => ({ id: `m${count}`, kind: 'points', count, cells: [count, null, null, null] })
const field = (id: string, cells: number, channels: number, extra: Partial<DocumentField> = {}): DocumentField => ({ id, name: id, manifold: points(cells), rank: 0, channels, value_type: 'scalar', ...extra })
const op = (id: string, form: string, inputs: Record<string, string>, output: string, params: Record<string, any> = {}, extra: Partial<DocumentOperator> = {}): DocumentOperator =>
  ({ id, name: id, form, library: 'L-test', from: 'a', to: 'a', inputs, params, output, ...extra })
const array = (id: string, shape: number[], dtype = 'float64') => ({ id, dtype, shape })
const doc = (parts: Partial<CompositionDocument>): CompositionDocument => ({ kind: 'description', version: 1, arrays: [], fields: [], operators: [], held: [], ...parts })

describe('the plan of a described composition', () => {
  it('fuses a pointwise step into the step that makes its input, and keeps a held value unfused', () => {
    // x -> dense(2 -> 4 channels) -> add(bias over channels) -> maximum(0) : one step, the dense's, with two fused
    const d = doc({
      arrays: [array('w/values', [4, 2]), array('b/y', [4])],
      fields: [field('x', 10, 2), field('d', 10, 4), field('s', 10, 4), field('r', 10, 4)],
      operators: [op('w', 'dense', { x: 'x', values: 'w/values' }, 'd', { over: 'channels' }), op('b', 'add', { x: 'd', y: 'b/y' }, 's'), op('m', 'maximum', { x: 's' }, 'r', { c: 0 })],
      held: ['r'],
    })
    const plan = planComposition(d)
    expect(plan.steps.map((s) => [s.operator.form, s.epilogue.map((e) => e.operator.form), s.output])).toEqual([['dense', ['add', 'maximum'], 'r']])
    expect(plan.slots).toEqual([])   // nothing intermediate is made: the dense's value goes to the held buffer after its two fused steps
    expect(plan.inputs).toEqual(['x'])
    expect(plan.bytes).toMatchObject({ arrays: 4 * (8 + 4), inputs: 4 * 20, held: 4 * 40, pool: 0, peak: 4 * (12 + 20 + 40) })
    const held = planComposition({ ...d, held: ['s', 'r'] })   // s held: the maximum is a step of its own, reading the held value
    expect(held.steps.map((s) => [s.operator.form, s.epilogue.length])).toEqual([['dense', 1], ['maximum', 0]])
  })

  it('does not fuse a step whose input another step also reads', () => {
    const d = doc({
      fields: [field('x', 10, 1), field('a', 10, 1), field('b', 10, 1), field('c', 10, 1)],
      operators: [op('p', 'add', { x: 'x' }, 'a', { c: 1 }), op('q', 'multiply', { x: 'a' }, 'b', { c: 2 }), op('r', 'multiply', { x: 'a', y: 'b' }, 'c')],
      held: ['c'],
    })
    const plan = planComposition(d)
    // a is read twice (q and r): q is not fused into p. b is read only by r, whose other operand a was made earlier: r is fused into q, as the step on its y
    expect(plan.steps.map((s) => [s.operator.id, s.epilogue.map((e) => `${e.operator.id}:${e.role}`), s.output])).toEqual([['p', [], 'a'], ['q', ['r:y'], 'c']])
  })

  it('reuses a pool buffer after the last read of its field, and states the peak against a budget', () => {
    // a -> b -> c -> d, each a dense of the same size: two buffers serve the three intermediates
    const arrays = ['w1', 'w2', 'w3', 'w4'].map((w) => array(`${w}/values`, [8, 8]))
    const d = doc({
      arrays,
      fields: [field('x', 100, 8), field('a', 100, 8), field('b', 100, 8), field('c', 100, 8), field('d', 100, 8)],
      operators: ['w1', 'w2', 'w3', 'w4'].map((w, k) => op(w, 'dense', { x: ['x', 'a', 'b', 'c'][k]!, values: `${w}/values` }, ['a', 'b', 'c', 'd'][k]!, { over: 'channels' })),
      held: ['d'],
    })
    const plan = planComposition(d)
    expect(plan.slots).toEqual([800, 800])
    expect([...plan.slotOf]).toEqual([['a', 0], ['b', 1], ['c', 0]])
    expect(plan.bytes.pool).toBe(4 * 1600)
    expect(plan.bytes.unpooled).toBeGreaterThan(plan.bytes.pool + plan.bytes.arrays)   // unpooled = arrays + inputs + every made field (a, b, c, d)
    expect(() => planComposition(d, { budgetBytes: plan.bytes.peak - 1 })).toThrow(/holds \d+ bytes at its peak.*the budget is/)
    expect(() => planComposition(d, { budgetBytes: plan.bytes.peak })).not.toThrow()
  })

  it('refuses the forms it lacks by name, and a CPU-only sparse operator', () => {
    const base = { fields: [field('x', 10, 1), field('y', 10, 1)], held: ['y'] }
    for (const form of ['minimum', 'laplacian']) {
      expect(() => planComposition(doc({ ...base, operators: [op('o', form, { x: 'x' }, 'y')] }))).toThrow(new RegExp(`operator 'o' \\(${form}[^)]*\\): the form '${form}' is not realised on the TSL engine yet`))
    }
    expect(() => planComposition(doc({ ...base, operators: [op('o', 'sparse', { x: 'x' }, 'y', {}, { cpu_only: true })] }))).toThrow(/run by the CPU engine only.*sparse/)
  })

  it('checks shapes against the fields: a matrix that is not the channels, an array that fits no way, a table of the wrong cells', () => {
    const one = (o: DocumentOperator, arrays = [] as ReturnType<typeof array>[], more: DocumentField[] = []) =>
      planComposition(doc({ arrays, fields: [field('x', 10, 2), field('y', 10, 3), ...more], operators: [o], held: ['y'] }))
    expect(() => one(op('w', 'dense', { x: 'x', values: 'w/values' }, 'y', { over: 'channels' }), [array('w/values', [3, 5])])).toThrow(/\[3,5\] times the field's 2 channels/)
    expect(() => one(op('b', 'add', { x: 'x', y: 'b/y' }, 'y'), [array('b/y', [7])])).toThrow(/size|shape/)   // the output is not the input's shape (3 channels vs 2)
    expect(() => planComposition(doc({ arrays: [array('b/y', [7])], fields: [field('x', 10, 2), field('z', 10, 2)], operators: [op('b', 'add', { x: 'x', y: 'b/y' }, 'z')], held: ['z'] })))
      .toThrow(/neither one a channel, one a cell nor one an element/)
    expect(() => planComposition(doc({ arrays: [array('t/table', [9, 4], 'int32')], fields: [field('x', 10, 1), field('z', 10, 1)], operators: [op('t', 'neighbour_sum', { x: 'x', table: 't/table' }, 'z')], held: ['z'] })))
      .toThrow(/not int32 \[10, K\]/)
  })

  it('an array broadcasts by channel, cell or element, and says so when it could be two', () => {
    const run = (shape: number[], p = {}) => planComposition(doc({ arrays: [array('b/y', shape)], fields: [field('x', 4, 4), field('z', 4, 4)], operators: [op('b', 'add', { x: 'x', y: 'b/y' }, 'z', p)], held: ['z'] }))
    expect(() => run([4])).toThrow(/more than one way: say params.over/)
    expect(() => run([4], { over: 'cells' })).not.toThrow()
    expect(() => run([16])).not.toThrow()
  })

  it('refuses a tangent frame and a formula that reads a coordinate its manifold does not offer', () => {
    const coordinates = { kind: 'positions', names: ['x', 'y', 'z'], count: 10, manifold: { kind: 'surface', cells: [10, null, null, null] } }
    const expr = (params: Record<string, any>) => planComposition(doc({ arrays: [array('m10/positions', [10, 3])], fields: [field('f', 10, 1)], operators: [op('e', 'expression', { positions: 'm10/positions' }, 'f', { coordinates, ...params })], held: ['f'] }))
    expect(() => expr({ expression: 'x + w' })).toThrow(/reads 'w', which is neither a coordinate its manifold offers \(x, y, z\) nor an input field \(none\)/)
    expect(() => expr({ expression: 'x', frame: 'tangent' })).toThrow(/tangent frame is not realised/)
    expect(expr({ expression: 'x * y' }).steps).toHaveLength(1)
  })

  it('a held input field is read back from its own buffer, and a field named both as a field and an array is refused', () => {
    const plan = planComposition(doc({ fields: [field('x', 5, 1), field('y', 5, 1)], operators: [op('p', 'add', { x: 'x' }, 'y', { c: 1 })], held: ['y', 'x'] }))
    expect(plan.inputs).toEqual(['x'])
    expect(plan.bytes.held).toBe(4 * 10)
    expect(() => planComposition(doc({ arrays: [array('x', [5])], fields: [field('x', 5, 1)] }))).toThrow(/both a field and an array/)
  })

  it('checks a channel_map against its weights, bias and added field', () => {
    const d = (over: Partial<CompositionDocument> = {}, params: Record<string, any> = { relu: false }) => doc({
      arrays: [array('w/weights', [3, 2]), array('w/bias', [3])],
      fields: [field('x', 10, 2), field('y', 10, 3), field('a', 10, 3)],
      operators: [op('w', 'channel_map', { x: 'x', weights: 'w/weights', bias: 'w/bias', add: 'a' }, 'y', params)],
      held: ['y'], ...over,
    })
    const ok = planComposition(d())
    expect(ok.steps.map((s) => s.operator.form)).toEqual(['channel_map'])
    expect(ok.inputs.sort()).toEqual(['a', 'x'])
    expect(() => planComposition(d({}, { relu: 'yes' }))).toThrow(/params\.relu is true or false/)
    expect(() => planComposition(d({ arrays: [array('w/weights', [3, 3]), array('w/bias', [3])] }))).toThrow(/weights \[3,3\] are not \[out, 2\]/)
    expect(() => planComposition(d({ arrays: [array('w/weights', [3, 2]), array('w/bias', [2])] }))).toThrow(/the bias \[2\] is not one a channel \(3\)/)
    expect(() => planComposition(d({ fields: [field('x', 10, 2), field('y', 10, 3), field('a', 10, 2)] }))).toThrow(/the added field is not the output's shape/)
    expect(() => planComposition(d({ fields: [field('x', 10, 2), field('y', 11, 3), field('a', 10, 3)] }))).toThrow(/is not the output \[11 cells, 3 channels\]/)
  })

  it('checks a convolution against its lattices, kernel, weights, bias and added field', () => {
    const lattice = (id: string, shape: number[]) => ({ id, kind: 'lattice', shape })
    const volume = (id: string, shape: number[], channels: number): DocumentField => ({ id, name: id, manifold: lattice(`m${id}`, shape), rank: 0, channels, value_type: 'scalar' })
    const stated = { kernel: 3, stride: 2, pad: 1, transpose: false, relu: true }
    const d = (over: Partial<CompositionDocument> = {}, params: Record<string, any> = stated) => doc({
      arrays: [array('c/weights', [4, 2, 3, 3, 3]), array('c/bias', [4])],
      fields: [volume('x', [6, 5, 4], 2), volume('y', [3, 3, 2], 4), volume('a', [3, 3, 2], 4)],
      operators: [op('c', 'convolution', { x: 'x', weights: 'c/weights', bias: 'c/bias', add: 'a' }, 'y', params)],
      held: ['y'], ...over,
    })
    expect(planComposition(d()).steps.map((s) => s.operator.form)).toEqual(['convolution'])
    expect(convolutionExtent(6, 3, 2, 1, false)).toBe(3)
    expect(convolutionExtent(4, 4, 2, 1, true)).toBe(8)
    expect(convolutionExtent(2, 3, 1, 0, false)).toBe(0)
    expect(() => planComposition(d({}, { ...stated, kernel: 0 }))).toThrow(/params\.kernel is a whole number of at least 1/)
    expect(() => planComposition(d({}, { ...stated, stride: undefined }))).toThrow(/params\.stride is a whole number of at least 1/)
    expect(() => planComposition(d({}, { ...stated, relu: 1 }))).toThrow(/params\.relu is true or false/)
    expect(() => planComposition(d({ arrays: [array('c/weights', [4, 3, 3, 3, 3]), array('c/bias', [4])] }))).toThrow(/weights \[4,3,3,3,3\] are not \[out, 2, 3, 3, 3\]/)
    expect(() => planComposition(d({}, { ...stated, transpose: true }))).toThrow(/weights \[4,2,3,3,3\] are not \[2, out, 3, 3, 3\]/)
    expect(() => planComposition(d({ fields: [volume('x', [6, 5, 4], 2), volume('y', [3, 3, 3], 4), volume('a', [3, 3, 3], 4)] }))).toThrow(/makes the lattice \[3,3,2\], its output lies on \[3,3,3\]/)
    expect(() => planComposition(d({ fields: [volume('x', [6, 5, 1], 2), volume('y', [3, 3, 2], 4), volume('a', [3, 3, 2], 4)] }))).toThrow(/smaller than its kernel|makes the lattice/)
    expect(() => planComposition(d({ arrays: [array('c/weights', [4, 2, 3, 3, 3]), array('c/bias', [3])] }))).toThrow(/the bias \[3\] is not one a channel \(4\)/)
    expect(() => planComposition(d({ fields: [volume('x', [6, 5, 4], 2), volume('y', [3, 3, 2], 4), volume('a', [3, 3, 2], 2)] }))).toThrow(/the added field is not the output's shape/)
    expect(() => planComposition(d({ fields: [{ ...volume('x', [6, 5, 4], 2), manifold: points(120) }, volume('y', [3, 3, 2], 4), volume('a', [3, 3, 2], 4)] }))).toThrow(/reads and writes lattices/)
  })

  it('checks a sample_at_points against its volume, coordinates, positions and affine map', () => {
    const volume = (id: string, shape: number[], channels: number): DocumentField => ({ id, name: id, manifold: { id: `m${id}`, kind: 'lattice', shape }, rank: 0, channels, value_type: 'scalar' })
    const mm = [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]
    const d = (over: Partial<CompositionDocument> = {}, params: Record<string, any> = { outside: 'clamp', coordinates: 'mm', voxel_to_mm: mm }) => doc({
      arrays: [array('p/positions', [7, 3])],
      fields: [volume('x', [4, 4, 4], 2), field('y', 7, 2)],
      operators: [op('s', 'sample_at_points', { x: 'x', positions: 'p/positions' }, 'y', params)],
      held: ['y'], ...over,
    })
    expect(planComposition(d()).steps.map((s) => s.operator.form)).toEqual(['sample_at_points'])
    const given = (over: Partial<CompositionDocument>, params: Record<string, any>) => d({ arrays: [], fields: [volume('x', [4, 4, 4], 2), field('w', 7, 3), field('y', 7, 2)], operators: [op('s', 'sample_at_points', { x: 'x', points: 'w' }, 'y', params)], ...over })
    expect(planComposition(given({}, { outside: 'zero', coordinates: 'normalised' })).inputs.sort()).toEqual(['w', 'x'])
    expect(() => planComposition(d({}, { coordinates: 'voxel' }))).toThrow(/params\.outside is 'clamp' or 'zero'/)
    expect(() => planComposition(d({}, { outside: 'wrap', coordinates: 'voxel' }))).toThrow(/params\.outside is 'clamp' or 'zero'/)
    expect(() => planComposition(d({}, { outside: 'clamp', coordinates: 'pixels' }))).toThrow(/params\.coordinates is 'mm', 'voxel' or 'normalised'/)
    expect(() => planComposition(d({}, { outside: 'clamp', coordinates: 'mm' }))).toThrow(/states no 4 x 4 voxel-to-mm transform/)
    expect(() => planComposition(d({}, { outside: 'clamp', coordinates: 'voxel' }))).toThrow(/positions of its output manifold are in millimetres/)
    expect(() => planComposition(d({ arrays: [array('p/positions', [6, 3])] }))).toThrow(/the positions \[6,3\] are not \[7, 3\]/)
    expect(() => planComposition(given({ fields: [volume('x', [4, 4, 4], 2), field('w', 7, 2), field('y', 7, 2)] }, { outside: 'clamp', coordinates: 'voxel' }))).toThrow(/three coordinates a point/)
    expect(() => planComposition(d({ fields: [volume('x', [4, 4, 4], 2), field('y', 7, 3)] }))).toThrow(/its output has 3 channels, the volume 2/)
    const affine = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    const patch = (params: Record<string, any>, extra: Record<string, string> = {}) => planComposition(doc({ fields: [volume('x', [4, 4, 4], 2), volume('y', [2, 3, 2], 2)], operators: [op('s', 'sample_at_points', { x: 'x', ...extra }, 'y', params)], held: ['y'] }))
    expect(patch({ outside: 'zero', affine }).steps).toHaveLength(1)
    expect(() => patch({ outside: 'zero', affine: affine.slice(0, 12) })).toThrow(/params\.affine is the 16 numbers/)
    expect(() => patch({ outside: 'zero', affine: [...affine.slice(0, 12), 1, 0, 0, 1] })).toThrow(/last row is 0 0 0 1/)
    expect(() => planComposition(doc({ fields: [{ ...volume('x', [4, 4, 4], 2), manifold: points(64) }, field('y', 7, 2)], operators: [op('s', 'sample_at_points', { x: 'x' }, 'y', { outside: 'clamp', coordinates: 'voxel' })], held: ['y'] }))).toThrow(/reads a lattice/)
  })

  it('checks a reduce against its rule, its channels and its one-cell output, and states the partial results it holds', () => {
    const d = (over: Partial<CompositionDocument> = {}, params: Record<string, any> = { rule: 'maximum' }) => doc({
      fields: [field('x', 1000, 3), field('y', 1, 3)], operators: [op('r', 'reduce', { x: 'x' }, 'y', params)], held: ['y'], ...over,
    })
    const plan = planComposition(d())
    expect(plan.steps.map((s) => s.operator.form)).toEqual(['reduce'])
    expect(plan.bytes.scratch).toBe(4 * 16 * 3)   // 1000 cells: 16 workgroups of 64 threads, 3 channels
    expect(reduceWorkgroups(1)).toBe(1)
    expect(reduceWorkgroups(64)).toBe(1)
    expect(reduceWorkgroups(65)).toBe(2)
    expect(reduceWorkgroups(10_000_000)).toBe(256)
    expect(() => planComposition(d({}, { rule: 'median' }))).toThrow(/params\.rule is 'minimum' or 'maximum'/)
    expect(() => planComposition(d({}, {}))).toThrow(/params\.rule is 'minimum' or 'maximum'/)
    expect(() => planComposition(d({ fields: [field('x', 1000, 3), field('y', 2, 3)] }))).toThrow(/its result is one value a channel/)
    expect(() => planComposition(d({ fields: [field('x', 1000, 3), field('y', 1, 2)] }))).toThrow(/its result is one value a channel/)
    expect(() => planComposition(d({ fields: [field('x', 1000, 3, { value_type: 'complex' }), field('y', 1, 3)] }))).toThrow(/a complex field has no order/)
  })
  it('add, multiply and maximum read a one-cell field as y, broadcast over every cell (its channels, or its one value), as the C++ engine does; a two-cell field is no broadcast', () => {
    // shift by the negated minimum: reduce (the multiply by -1 fused into it, one cell), then add over all cells; a one-cell, one-channel scale
    const d = doc({
      fields: [field('x', 4, 2), field('low', 1, 2), field('neg', 1, 2), field('shifted', 4, 2), field('scale', 1, 1), field('scaled', 4, 2)],
      operators: [op('lowest', 'reduce', { x: 'x' }, 'low', { rule: 'minimum' }), op('negate', 'multiply', { x: 'low' }, 'neg', { c: -1 }),
        op('shift', 'add', { x: 'x', y: 'neg' }, 'shifted'), op('times', 'multiply', { x: 'shifted', y: 'scale' }, 'scaled')],
      held: ['scaled'],
    })
    const plan = planComposition(d)
    // the add makes 8 values from the reduce's 2: it is not fused into the reduce (its threads make one value a channel); the multiply by the scale is fused into the add
    expect(plan.steps.map((s) => [s.operator.id, s.epilogue.map((e) => `${e.operator.id}:${e.role}`)])).toEqual([['lowest', ['negate:x']], ['shift', ['times:x']]])
    expect(() => planComposition({ ...d, fields: d.fields.map((f) => (f.id === 'scale' ? field('scale', 2, 1) : f)) })).toThrow(/y is not x's shape \(nor one cell of x's channels, or of one channel, to broadcast\)/)
    expect(() => planComposition({ ...d, fields: d.fields.map((f) => (f.id === 'scale' ? field('scale', 1, 3) : f)) })).toThrow(/y is not x's shape/)
    // the running value as y (a one-cell value, x of all cells): not fused into the step that makes the one cell
    const asY = doc({
      fields: [field('x', 4, 2), field('low', 1, 2), field('out', 4, 2)],
      operators: [op('lowest', 'reduce', { x: 'x' }, 'low', { rule: 'minimum' }), op('m', 'maximum', { x: 'x', y: 'low' }, 'out')],
      held: ['out'],
    })
    expect(planComposition(asY).steps.map((s) => [s.operator.id, s.epilogue.length])).toEqual([['lowest', 0], ['m', 0]])
  })

  it('stops fusing before a step binds more storage buffers than the device allows, and refuses a step over the limit on its own', () => {
    // a channel_map (x, weights, output: 3 buffers) followed by seven adds, each with a field of its own: fused whole it would bind 10
    const ys = Array.from({ length: 7 }, (_, k) => `y${k}`), chain = ['m', ...ys.map((_, k) => `s${k}`)]
    const d = doc({
      arrays: [array('w/weights', [4, 2])],
      fields: [field('x', 10, 2), ...ys.map((y) => field(y, 10, 4)), ...chain.map((c) => field(c, 10, 4))],
      operators: [op('w', 'channel_map', { x: 'x', weights: 'w/weights' }, 'm', { relu: false }), ...ys.map((y, k) => op(`a${k}`, 'add', { x: chain[k]!, y }, chain[k + 1]!))],
      held: [chain[7]!],
    })
    expect(DEFAULT_STORAGE_BUFFERS).toBe(8)
    const capped = planComposition(d)   // the default: WebGPU's default limit, 8
    expect(capped.steps.map((s) => [s.operator.id, s.epilogue.length, s.storageBuffers])).toEqual([['w', 5, 8], ['a5', 1, 4]])
    const wide = planComposition(d, { storageBuffers: 10 })
    expect(wide.steps.map((s) => [s.operator.id, s.epilogue.length, s.storageBuffers])).toEqual([['w', 7, 10]])
    expect(capped.slotOf.has('s4')).toBe(true)   // the value between the two steps is a pooled field
    // a step that binds more than the limit by itself is refused before anything is made, with its count and the limit
    const alone = doc({
      arrays: [array('w/weights', [3, 2]), array('w/bias', [3])],
      fields: [field('x', 10, 2), field('y', 10, 3), field('a', 10, 3)],
      operators: [op('w', 'channel_map', { x: 'x', weights: 'w/weights', bias: 'w/bias', add: 'a' }, 'y', { relu: false })],
      held: ['y'],
    })
    expect(() => planComposition(alone, { storageBuffers: 4 })).toThrow(/operator 'w' \(channel_map, w\): its program binds 5 storage buffers .*the device allows 4 a program/)
    expect(planComposition(alone, { storageBuffers: 5 }).steps[0]!.storageBuffers).toBe(5)
    const reduce = doc({ fields: [field('x', 100, 1), field('r', 1, 1)], operators: [op('r', 'reduce', { x: 'x' }, 'r', { rule: 'minimum' })], held: ['r'] })
    expect(planComposition(reduce).steps[0]!.storageBuffers).toBe(3)   // a reduction's scratch buffer counts
    expect(() => planComposition(reduce, { storageBuffers: 2 })).toThrow(/binds 3 storage buffers .*a scratch buffer/)
  })

  it('an expression reads input fields by role: one on its manifold at each cell, one of one cell at every cell; the C++ engine\'s refusals', () => {
    const cloud = { id: 'cloud', kind: 'points', count: 5, cells: [5, null, null, null] as (number | null)[] }, one = { id: 'one', kind: 'points', count: 1, cells: [1, null, null, null] as (number | null)[] }
    const on = (id: string, m: typeof cloud, channels = 1): DocumentField => ({ id, name: id, manifold: m, rank: 0, channels, value_type: 'scalar' })
    const coordinates = { kind: 'positions', names: ['x', 'y', 'z'], count: 5, manifold: { kind: 'points', cells: [5, null, null, null] } }
    const expr = (expression: string | string[], inputs: Record<string, string>) => planComposition(doc({
      arrays: [array('cloud/positions', [5, 3])],
      fields: [on('v', cloud), on('low', one), on('high', one), on('pairs', cloud, 2), on('stranger', { id: 'two', kind: 'points', count: 2, cells: [2, null, null, null] }), on('r', cloud, Array.isArray(expression) ? expression.length : 1)],
      operators: [op('e', 'expression', { positions: 'cloud/positions', ...inputs }, 'r', { coordinates, expression })],
      held: ['r'],
    }))
    const plan = expr('(value - low) / (high - low)', { value: 'v', low: 'low', high: 'high' })
    expect(plan.inputs.sort()).toEqual(['high', 'low', 'v'])
    expect(plan.steps[0]!.storageBuffers).toBe(5)   // positions, value, low, high, output
    expect(expr('x * scale + value', { value: 'v', scale: 'low' }).steps).toHaveLength(1)
    expect(expr(['value * 2', 'value * 3'], { value: 'v' }).steps).toHaveLength(1)
    expect(() => expr('x + value', { x: 'v', value: 'v' })).toThrow(/'x' is both a coordinate its manifold offers/)
    expect(() => expr('value', { value: 'pairs' })).toThrow(/has 2 channels: a formula reads one number a cell/)
    expect(() => expr('value', { value: 'stranger' })).toThrow(/neither the manifold the expression is on nor one of one cell/)
    expect(() => expr('x', { value: 'v' })).toThrow(/the input field 'value' is read by no formula/)
    expect(() => expr('value + other', { value: 'v' })).toThrow(/reads 'other', which is neither a coordinate .* nor an input field \(value\)/)
  })
  it('a graph convolution layer becomes two steps: the stacked rel maps, then the root maps with the neighbour sum gathered in their thread and the epilogue', () => {
    const d = graphLayer()
    const wide = planComposition(d, { storageBuffers: 10 })
    expect(wide.steps.map((s) => [s.operator.id, s.gather?.id ?? null, s.stacked.map((m) => m.id), s.epilogue.map((e) => e.operator.id), s.output, s.storageBuffers]))
      .toEqual([['rel1', null, ['rel2'], [], 'r2', 5], ['root1', 'ns', ['root2'], ['deg', 'shift', 'relu'], 'out', 10]])
    expect(wide.slotOf.has('r2')).toBe(true)
    expect([...wide.slotOf.keys()]).toEqual(['r2'])   // nothing else is written between the two steps
    const capped = planComposition(d)   // 8 buffers: the epilogue becomes a step of its own
    expect(capped.steps.map((s) => [s.operator.id, s.gather?.id ?? null, s.stacked.length, s.epilogue.length, s.storageBuffers])).toEqual([['rel1', null, 1, 0, 5], ['root1', 'ns', 1, 0, 8], ['deg', null, 0, 2, 4]])
    // a held intermediate is not fused: every operator its own step but the pointwise ones on unheld values
    const unfused = planComposition({ ...d, held: d.fields.map((f) => f.id).filter((id) => !['x1', 'x2'].includes(id)) }, { storageBuffers: 10 })
    expect(unfused.steps).toHaveLength(d.operators.length)
    // a rectifier between two maps stops the stack
    const relu = planComposition({ ...d, operators: d.operators.map((o) => (o.id === 'rel1' ? { ...o, params: { relu: true } } : o)) }, { storageBuffers: 10 })
    expect(relu.steps.map((s) => s.operator.id)).toEqual(['rel1', 'rel2', 'root1'])
  })
})

