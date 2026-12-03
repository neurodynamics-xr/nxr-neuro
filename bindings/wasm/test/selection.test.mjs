// The selection system and the levels of one manifold in the WebAssembly compute binding (`select.*`), on synthetic data. Every rule is the library's; these tests check that
// the binding hands it the arguments and returns what it answered: maker -> resolver round trips, the product code and its inverse, the set operations, the independence of a
// box of n gains, the levels, and the refusals.
//
// Usage (after building the binding, see bindings/wasm/CMakeLists.txt):
//   NXR_COMPUTE_WASM=<build folder>/nxr_compute.js node --test bindings/wasm/test/selection.test.mjs
// NXR_COMPUTE_WASM defaults to build_wasm/nxr_compute.js at the repository root.
import assert from 'node:assert/strict'
import path from 'node:path'
import test from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { wrap } from '../js/wrap.mjs'

const here = path.dirname(fileURLToPath(import.meta.url))
const modulePath = process.env.NXR_COMPUTE_WASM || path.resolve(here, '../../../build_wasm/nxr_compute.js')
const { default: createNxrComputeModule } = await import(pathToFileURL(modulePath).href)
const nxr = wrap(await createNxrComputeModule())

const second = (count) => ({ unit: 's', count, origin: 0, spacing: 1 })   // a line of `count` points one second apart
const numbers = (typed) => Array.from(typed)

test('a tiling resolves to its closed form, its intervals and its member of each point', () => {
  const tiles = nxr['select.tiled'](0, 100, 100, 10, 's')
  assert.equal(tiles.type, 'set')
  assert.equal(tiles.family, 'grid')
  assert.equal(nxr['select.isGrid'](tiles), true)
  assert.equal(nxr['select.count'](tiles), 10)
  assert.deepEqual(tiles.tiling, { origin: 0, width: 100, hop: 100, count: 10 })

  const rule = nxr['select.resolveRule'](tiles, second(1000))
  assert.deepEqual(rule, { kind: 'rule', origin: 0, width: 100, hop: 100, count: 10, size: 1000 })

  const intervals = nxr['select.resolveIntervals'](tiles, second(1000))
  assert.equal(intervals.kind, 'intervals')
  assert.deepEqual(numbers(intervals.offsets), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
  assert.equal(intervals.start[3], 300)
  assert.equal(intervals.stop[3], 400)

  const memberOf = nxr['select.resolveMemberOf'](tiles, second(1000))
  assert.equal(memberOf.kind, 'memberOf')
  assert.equal(memberOf.members, 10)
  assert.equal(memberOf.memberOf[350], 3)
  assert.equal(memberOf.memberOf[999], 9)

  const member = nxr['select.member'](tiles, 3)
  assert.equal(member.type, 'span')
  assert.deepEqual(member.extents, [{ axis: 0, start: 300, stop: 400 }])
})

test('a set of spans: the members holding a time, and the intervals', () => {
  const bursts = nxr['select.setOfSpans']([10, 50], [20, 60], 's', [7, 9])
  assert.equal(nxr['select.count'](bursts), 2)
  assert.equal(nxr['select.isGrid'](bursts), false)
  assert.deepEqual(nxr['select.membersAt'](bursts, 15), [0])
  assert.deepEqual(nxr['select.membersAt'](bursts, 30), [])
  assert.equal(nxr['select.memberLabel'](bursts, 1), 9)
  assert.equal(nxr['select.disjoint'](bursts), true)
  const intervals = nxr['select.resolveIntervals'](bursts, second(100))
  assert.deepEqual(numbers(intervals.start), [10, 50])
  assert.deepEqual(numbers(intervals.stop), [20, 60])
})

test('a span by centre and extent, and back', () => {
  const span = nxr['select.spanAbout']([[0, 50, 20]], 's')
  assert.deepEqual(span.extents, [{ axis: 0, start: 40, stop: 60 }])
  assert.deepEqual(nxr['select.aboutOf'](span), [{ axis: 0, center: 50, extent: 20 }])
})

test('an atlas by labels: members in ascending label order, per element and per member', () => {
  const lookup = [{ code: 10, name: 'ten', color: [1, 2, 3] }, { code: 20, name: 'twenty', color: null }]
  const atlas = nxr['select.fromLabels']([10, 10, 20, -1, 20], lookup)
  assert.equal(nxr['select.count'](atlas), 2)
  assert.deepEqual(atlas.lookup, lookup)
  assert.equal(nxr['select.memberLabel'](atlas, 0), 10)
  assert.equal(nxr['select.memberLabel'](atlas, 1), 20)
  assert.equal(nxr['select.labelAt'](atlas, 2), 20)
  assert.equal(nxr['select.labelAt'](atlas, 3), null)
  assert.equal(nxr['select.memberAt'](atlas, 4), 1)
  assert.deepEqual(nxr['select.membersWithLabel'](atlas, 20), [1])
  assert.deepEqual(numbers(nxr['select.resolveMemberOf'](atlas, 5).memberOf), [0, 0, 1, -1, 1])
  const elements = nxr['select.resolveElements'](atlas, 5)
  assert.deepEqual(numbers(elements.offsets), [0, 2, 4])
  assert.deepEqual(numbers(elements.elements), [0, 1, 2, 4])
  const region = nxr['select.memberIndices'](atlas, 1)
  assert.equal(region.type, 'indices')
  assert.deepEqual(numbers(region.indices), [2, 4])
  assert.equal(region.code, 20)
  assert.equal(nxr['select.rollupRefusal'](atlas) !== null, true)
  assert.equal(nxr['select.rollupRefusal'](nxr['select.tiled'](0, 10, 10, 4, 's')), null)
})

test('the product code and its inverse; a product resolved and the joint layout', () => {
  const frames = nxr['select.tiled'](0, 10, 10, 4, 's')
  const channels = nxr['select.elementsGrid'](3)
  const product = nxr['select.product']([frames, channels])
  assert.equal(nxr['select.count'](product), 12)
  assert.deepEqual(product.radices, [4, 3])
  assert.equal(nxr['select.productCode']([4, 3], [2, 1]), 6)
  assert.deepEqual(nxr['select.productCodes']([4, 3], 6), [2, 1])
  for (let code = 0; code < 12; code += 1) {
    assert.equal(nxr['select.productCode']([4, 3], nxr['select.productCodes']([4, 3], code)), code)
  }
  assert.equal(nxr['select.productCode']([4, 3], [-1, 1]), -1)

  const resolved = nxr['select.resolveProduct'](product, [{ form: 'intervals', line: second(40) }, { form: 'elements', size: 3 }])
  assert.deepEqual(resolved.counts, [4, 3])
  assert.deepEqual(resolved.radices, [4, 3])
  assert.equal(resolved.factors[0].kind, 'intervals')
  assert.equal(resolved.factors[1].kind, 'elements')

  const joint = nxr['select.joint']([nxr['select.tiled'](0, 10, 10, 5, 's'), channels])
  assert.deepEqual(joint.radices, [8, 3])   // the frames' radix is the next power of two
})

test('a box is one interval per axis', () => {
  const box = nxr['select.span']([[0, 10, 20], [1, 5, 8]], 's')
  const form = nxr['select.resolveBox'](box, [second(100), second(10)])
  assert.deepEqual(form.counts, [1, 1])
  assert.deepEqual([numbers(form.factors[0].start), numbers(form.factors[0].stop)], [[10], [20]])
  assert.deepEqual([numbers(form.factors[1].start), numbers(form.factors[1].stop)], [[5], [8]])
})

test('the set operations on elements and on spans', () => {
  const a = nxr['select.indices']([1, 2, 3])
  const b = nxr['select.indices']([3, 4])
  assert.deepEqual(numbers(nxr['select.unionOf'](a, b).indices), [1, 2, 3, 4])
  assert.deepEqual(numbers(nxr['select.intersectionOf'](a, b).indices), [3])
  assert.deepEqual(numbers(nxr['select.differenceOf'](a, b).indices), [1, 2])
  // the complement of b is the difference of the whole manifold and b
  const whole = nxr['select.indices']([0, 1, 2, 3, 4, 5])
  assert.deepEqual(numbers(nxr['select.differenceOf'](whole, b).indices), [0, 1, 2, 5])

  const early = nxr['select.span']([[0, 0, 10]], 's')
  const late = nxr['select.span']([[0, 5, 20]], 's')
  const both = nxr['select.intersectionOf'](early, late)
  const intervals = nxr['select.resolveIntervals'](both, second(30))
  assert.deepEqual([numbers(intervals.start), numbers(intervals.stop)], [[5], [10]])
  const either = nxr['select.resolveIntervals'](nxr['select.unionOf'](early, late), second(30))
  assert.deepEqual([numbers(either.start), numbers(either.stop)], [[0], [20]])
})

test('the independence of a box of n gains', () => {
  for (const n of [1, 4, 8, 64]) {
    const gains = new Float64Array(n).fill(1)
    assert.equal(nxr['select.independentCount'](gains), n)
    assert.equal(nxr['select.independentLevel'](gains, 10), Math.round(Math.log2(n)))
  }
  assert.equal(nxr['select.independentCount']([2, 2, 2, 2]), 4)   // gains are taken relative to the largest
  assert.equal(nxr['select.independentLevel'](new Float64Array(1000).fill(1), 5), 5)   // clipped to the grid's depth
  assert.equal(nxr['select.independentLevel']([1, 0, 0, 0], 5), 0)
})

test('the levels of a time line: navigation between cells and levels', () => {
  assert.equal(nxr['select.kVertexLevel'], -2)
  const level = nxr['select.lineLevel'](1000, 1000, 3)
  assert.equal(level.ladder, 'time')
  assert.equal(level.cells, 125)
  assert.equal(level.valid, false)
  assert.deepEqual(nxr['select.neighbours'](level, 5), [4, 6])
  assert.deepEqual(nxr['select.neighbours'](level, 0), [1])
  assert.ok(Math.abs(nxr['select.area'](level, 5) - 8 / 1000) < 1e-12)   // a tile's duration
  const parent = nxr['select.parent'](level, 5)
  assert.equal(parent.code, 2)
  assert.equal(parent.level, 4)
  const children = nxr['select.children'](level, 2)
  assert.deepEqual(children.codes, [4, 5])
  assert.equal(children.level, 2)

  const coarse = nxr['select.lineLevel'](1000, 1000, 5)
  const map = nxr['select.cellMap'](level, coarse)
  assert.equal(map.length, 125)
  assert.equal(map[0], 0)
  assert.equal(map[124], 31)
  const values = new Float64Array(125).fill(1)
  const summed = nxr['select.reduce'](level, coarse, 'sum', values)
  assert.equal(summed.length, coarse.cells)
  assert.equal(summed[0], 4)
  const averaged = nxr['select.reduce'](level, coarse, 'mean', values)
  assert.ok(Math.abs(averaged[0] - 1) < 1e-12)
})

test('a level of a surface: a vertex partition of an octahedron, its navigation and operators', () => {
  const vertices = [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1]
  const faces = [0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5]
  const surface = nxr['geometry.surfaceArrays'](vertices, faces)
  const dec = nxr['operators.assembleDECOperators'](surface)
  const diagonal = (m) => { const out = new Float64Array(m.rows); m.row.forEach((r, i) => { if (r === m.col[i]) out[r] = m.data[i] }); return out }
  const star0 = diagonal(dec.hodge0)
  const star1 = diagonal(dec.hodge1)
  const cellOf = [0, 1, 0, 1, 0, 1]   // two cells of three vertices
  const level = nxr['select.levelComplex'](dec.d0, star0, star1, cellOf, 2, dec.d1)
  assert.equal(level.cells, 2)
  assert.equal(level.d0.cols, 2)
  assert.deepEqual(numbers(level.cellOf), cellOf)
  assert.deepEqual(nxr['select.neighbours'](level, 0), [1])
  assert.ok(Math.abs(nxr['select.area'](level, 0) + nxr['select.area'](level, 1) - star0.reduce((a, b) => a + b, 0)) < 1e-9)   // the cells' areas add up to the vertices'
  const laplacian = nxr['select.laplacian'](level)
  assert.equal(laplacian.rows, 2)
  assert.equal(laplacian.cols, 2)
  const fine = nxr['select.vertexLevel'](dec.d0, star0, star1, dec.d1)
  assert.equal(fine.cells, 6)
  assert.equal(fine.ladder, 'vertices')
  // a surface level maps only to a dyadic level of its grid
  assert.throws(() => nxr['select.cellMap'](fine, level), /maps only to a dyadic level/)

  // the product of the surface level and a time level: addressed (surface cell, time tile), the space fastest
  const tiles = nxr['select.lineLevel'](1000, 1000, 5)
  const product = nxr['select.productLevel'](level, tiles)
  assert.equal(product.cells, 2 * tiles.cells)
  assert.equal(nxr['select.jointCode'](product, 1, 2), 1 + 2 * 2)
  const address = nxr['select.jointAddress'](product, 1 + 2 * 2)
  assert.deepEqual([address.space.code, address.time.code], [1, 2])
  assert.throws(() => nxr['select.productLevel'](tiles, tiles), /first factor is a surface level/)
})

test('a refusal is an Error with the library\'s message', () => {
  const refuses = (fn, pattern) => assert.throws(fn, (error) => error instanceof Error && pattern.test(error.message))
  refuses(() => nxr['select.span']([[0, 10, 5]], 's'), /span: axis 0 is not \[start, stop\)/)
  refuses(() => nxr['select.product']([nxr['select.elementsGrid'](3)]), /./)
  refuses(() => nxr['select.tiled'](0, 0, 10, 4, 's'), /tiled: width > 0, hop > 0/)
  refuses(() => nxr['select.resolveElements'](nxr['select.tiled'](0, 10, 10, 4, 's'), 40), /./)   // a tiling lies on a line
  refuses(() => nxr['select.member'](nxr['select.tiled'](0, 10, 10, 4, 's'), 9), /member: 9 outside 0\.\.3/)
  refuses(() => nxr['select.productCodes']([4, 3], 12), /./)
  refuses(() => nxr['select.lineLevel'](0, 1000, 3), /./)
  refuses(() => nxr['select.point'](-1), /point: element -1/)
  assert.throws(() => nxr['select.unionOf']({}, {}), /selection/)
})
