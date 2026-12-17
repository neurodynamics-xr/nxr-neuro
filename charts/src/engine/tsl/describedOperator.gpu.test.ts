import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { gpuHarness, hasWebGPU, type GpuHarness } from '../../testing/gpu'
import { TslOperator, runDescription, type DescribedNode, type Description } from './describedOperator'

/**
 * THE TSL ENGINE's FORMS against known answers (synthetic, float64 on the host), each as the core would describe it ($defs.linear_description).
 * The tolerance is the description's: 1e-5 of the result's peak.
 */

type Values = Record<string, Float64Array | BigInt64Array>
let seed = 7
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5
const vec = (n: number) => Float64Array.from({ length: n }, rnd)
const sp = (size: number, value = 'real') => ({ manifold: 'm', size, value })
const node = (form: string, domain: ReturnType<typeof sp>, codomain: ReturnType<typeof sp>, extra: Partial<DescribedNode> = {}): DescribedNode =>
  ({ form, domain, codomain, words: {}, numbers: {}, arrays: {}, uniforms: {}, children: [], ...extra })
const doc = (op: DescribedNode, arrays: Description['arrays'] = {}, uniforms: Description['uniforms'] = {}): Description => ({
  operator: op, arrays, uniforms,
  input: { field: null, size: op.domain.size, value: op.domain.value }, result: { field: 'result-id', name: 'result', size: op.codomain.size, value: op.codomain.value },
  precision: 'float32', tolerance: 1e-5, computed_where: 'webgpu',
})
const meta = (dtype: string, shape: number[], layout = shape.length > 1 ? 'F' : 'C') => ({ dtype, shape, layout })
/** worst |got − want| over the reference's peak, both interleaved when complex */
const rel = (got: ArrayLike<number>, want: ArrayLike<number>) => {
  let peak = 0, err = 0
  for (let i = 0; i < want.length; i++) { peak = Math.max(peak, Math.abs(want[i]!)); err = Math.max(err, Math.abs(got[i]! - want[i]!)) }
  return got.length === want.length ? err / peak : Infinity
}

describe('the TSL engine runs described operators on the charts renderer', () => {
  let h: GpuHarness
  beforeAll(async () => { expect(await hasWebGPU(), 'no WebGPU adapter').toBe(true); h = await gpuHarness() })
  afterAll(() => h?.dispose())
  const run = async (d: Description, arrays: Values, input: Float64Array) => {
    const op = runDescription(h.renderer, d, { arrays, input })
    return { op, got: await op.read() }
  }

  it('diagonal (NC-007): real gains on a complex input', async () => {
    const n = 24, g = vec(n), x = vec(2 * n)
    const { got } = await run(doc(node('diagonal', sp(n, 'complex'), sp(n, 'complex'), { arrays: { gains: 'g1' } }), { g1: meta('float64', [n]) }), { g1: g }, x)
    expect(rel(got, Float64Array.from(x, (v, i) => v * g[i >> 1]!))).toBeLessThan(1e-5)
  })

  it('filter (NC-030): Meyer gains made on the device from the centre and width uniforms; a new centre reruns with nothing uploaded', async () => {
    const n = 64, f = Float64Array.from({ length: n }, (_, i) => i * 0.5), x = vec(n), h2 = 0.5
    const nu = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t ** 4 * (35 - 84 * t + 70 * t * t - 20 * t ** 3))
    const angle = (v: number, e: number) => (Math.PI / 2) * nu((Math.log2(v / e) + h2) / (2 * h2))
    const meyer = (centre: number, width: number) => Float64Array.from(f, (v, i) => {
      const lo = centre * 2 ** (-width / 2), hi = centre * 2 ** (width / 2)
      return v > 0 ? Math.sin(angle(v, lo)) * Math.cos(angle(v, hi)) * x[i]! : 0
    })
    const d = doc(node('filter', sp(n), sp(n), { words: { shape: 'meyer' }, numbers: { centre: 8, width: 1, half_width: h2 }, arrays: { coordinates: 'f1' }, uniforms: { centre: 'freq.centre', width: 'freq.width' } }),
      { f1: meta('float64', [n]) }, { 'freq.centre': { kind: 'parameter', value: 8 }, 'freq.width': { kind: 'parameter', value: 1 } })
    const { op, got } = await run(d, { f1: f }, x)
    expect(rel(got, meyer(8, 1))).toBeLessThan(1e-5)
    const uploads = op.uploads
    op.set('freq.centre', 12); op.run()
    expect(rel(await op.read(), meyer(12, 1))).toBeLessThan(1e-5)
    expect([op.uploads, op.uniformWrites]).toEqual([uploads, 1])
  })

  it('restriction and embedding of a run (NC-008, NC-009): the start a uniform', async () => {
    const n = 20, k = 6, x = vec(n)
    const r = doc(node('restriction', sp(n), sp(k), { uniforms: { start: 'sel.start' } }), {}, { 'sel.start': { kind: 'run', value: 3, count: k, full: n } })
    const { op, got } = await run(r, {}, x)
    expect(rel(got, x.slice(3, 3 + k))).toBeLessThan(1e-6)
    op.set('sel.start', 11); op.run()
    expect(rel(await op.read(), x.slice(11, 11 + k))).toBeLessThan(1e-6)
    const y = vec(k), e = doc(node('embedding', sp(k), sp(n), { uniforms: { start: 'sel.start' } }), {}, { 'sel.start': { kind: 'run', value: 5, count: k, full: n } })
    const want = new Float64Array(n); want.set(y, 5)
    expect(rel((await run(e, {}, y)).got, want)).toBeLessThan(1e-6)
  })

  it('restriction and embedding by members (NC-008, NC-009): an index gather', async () => {
    const n = 16, members = BigInt64Array.from([1n, 4n, 5n, 9n, 15n]), x = vec(n), k = members.length
    const r = doc(node('restriction', sp(n), sp(k), { arrays: { members: 'mem' } }), { mem: meta('int64', [k]) })
    expect(rel((await run(r, { mem: members }, x)).got, Float64Array.from(members, (m) => x[Number(m)]!))).toBeLessThan(1e-6)
    const y = vec(k), want = new Float64Array(n); members.forEach((m, i) => { want[Number(m)] = y[i]! })
    const e = doc(node('embedding', sp(k), sp(n), { arrays: { members: 'mem' } }), { mem: meta('int64', [k]) })
    expect(rel((await run(e, { mem: members }, y)).got, want)).toBeLessThan(1e-6)
  })

  it('dense (NC-005): a complex matrix, column-major, on a complex input', async () => {
    const m = 9, k = 13, A = vec(2 * m * k), x = vec(2 * k), want = new Float64Array(2 * m)
    for (let i = 0; i < m; i++) for (let j = 0; j < k; j++) {
      const ar = A[2 * (i + m * j)]!, ai = A[2 * (i + m * j) + 1]!, xr = x[2 * j]!, xi = x[2 * j + 1]!
      want[2 * i]! += ar * xr - ai * xi; want[2 * i + 1]! += ar * xi + ai * xr
    }
    const d = doc(node('dense', sp(k, 'complex'), sp(m, 'complex'), { arrays: { matrix: 'A1' } }), { A1: meta('complex128', [m, k]) })
    expect(rel((await run(d, { A1: A }, x)).got, want)).toBeLessThan(1e-5)
  })

  it('sparse (NC-006): compressed rows, a row a thread', async () => {
    const m = 7, k = 11, x = vec(k), outer = [0], inner: bigint[] = [], values: number[] = [], want = new Float64Array(m)
    for (let i = 0; i < m; i++) { for (let j = 0; j < k; j++) if ((i * 5 + j * 3) % 4 === 0) { const v = rnd(); inner.push(BigInt(j)); values.push(v); want[i]! += v * x[j]! } outer.push(inner.length) }
    const d = doc(node('sparse', sp(k), sp(m), { words: { layout: 'csr' }, arrays: { values: 'v', inner: 'in', outer: 'out' } }),
      { v: meta('float64', [values.length]), in: meta('int64', [inner.length]), out: meta('int64', [m + 1]) })
    const arrays = { v: Float64Array.from(values), in: BigInt64Array.from(inner), out: BigInt64Array.from(outer.map(BigInt)) }
    expect(rel((await run(d, arrays, x)).got, want)).toBeLessThan(1e-5)
  })

  it('composition (NC-015): a restriction after a dense matrix after gains, outermost first; arrays kept on the renderer across descriptions', async () => {
    const n = 12, k = 5, g = vec(n), A = vec(n * n), x = vec(n)
    const gx = Float64Array.from(x, (v, i) => v * g[i]!), Agx = new Float64Array(n)
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Agx[i]! += A[i + n * j]! * gx[j]!
    const op = node('composition', sp(n), sp(k), { children: [
      node('restriction', sp(n), sp(k), { uniforms: { start: 's.start' } }),
      node('dense', sp(n), sp(n), { arrays: { matrix: 'Ac' } }),
      node('diagonal', sp(n), sp(n), { arrays: { gains: 'gc' } }),
    ] })
    const d = doc(op, { Ac: meta('float64', [n, n]), gc: meta('float64', [n]) }, { 's.start': { kind: 'run', value: 2, count: k, full: n } })
    const first = await run(d, { Ac: A, gc: g }, x)
    expect(rel(first.got, Agx.slice(2, 2 + k))).toBeLessThan(1e-5)
    expect(first.op.uploads).toBe(2)
    expect(new TslOperator(h.renderer, d, { Ac: A, gc: g }, x).uploads).toBe(0)   // the same ids: nothing uploaded again
  })

  const dft = (re: Float64Array, im: Float64Array, sign: number) => {
    const N = re.length, out = new Float64Array(2 * N)
    for (let f = 0; f < N; f++) for (let t = 0; t < N; t++) {
      const a = (sign * 2 * Math.PI * f * t) / N
      out[2 * f]! += re[t]! * Math.cos(a) - im[t]! * Math.sin(a); out[2 * f + 1]! += re[t]! * Math.sin(a) + im[t]! * Math.cos(a)
    }
    return out
  }

  it('fourier (NC-024): real forward (backward norm), its inverse back to the signal, complex forward (ortho)', async () => {
    const N = 64, x = vec(N)
    const fwd = doc(node('fourier', sp(N, 'real'), sp(N / 2 + 1, 'complex'), { words: { kind: 'real', norm: 'backward' }, numbers: { n: N } }))
    const X = (await run(fwd, {}, x)).got
    expect(rel(X, dft(x, new Float64Array(N), -1).slice(0, N + 2))).toBeLessThan(1e-5)
    const inv = doc(node('inverse_fourier', sp(N / 2 + 1, 'complex'), sp(N, 'real'), { words: { kind: 'real', norm: 'backward' }, numbers: { n: N } }))
    expect(rel((await run(inv, {}, Float64Array.from(X))).got, x)).toBeLessThan(1e-5)
    const z = vec(2 * N), re = Float64Array.from({ length: N }, (_, i) => z[2 * i]!), im = Float64Array.from({ length: N }, (_, i) => z[2 * i + 1]!)
    const cf = doc(node('fourier', sp(N, 'complex'), sp(N, 'complex'), { words: { kind: 'complex', norm: 'ortho' }, numbers: { n: N } }))
    expect(rel((await run(cf, {}, z)).got, dft(re, im, -1).map((v) => v / Math.sqrt(N)))).toBeLessThan(1e-5)
  })

  it('kronecker (NC-021): first ⊗ second on a product, the first factor fastest', async () => {
    const p = 3, p2 = 4, q = 5, q2 = 2, A = vec(p2 * p), B = vec(q2 * q), x = vec(p * q), want = new Float64Array(p2 * q2)
    for (let a = 0; a < p2; a++) for (let b = 0; b < q2; b++) for (let i = 0; i < p; i++) for (let j = 0; j < q; j++) want[a + p2 * b]! += A[a + p2 * i]! * B[b + q2 * j]! * x[i + p * j]!
    const d = doc(node('kronecker', sp(p * q), sp(p2 * q2), { children: [
      node('dense', sp(p), sp(p2), { arrays: { matrix: 'KA' } }), node('dense', sp(q), sp(q2), { arrays: { matrix: 'KB' } })] }),
    { KA: meta('float64', [p2, p]), KB: meta('float64', [q2, q]) })
    expect(rel((await run(d, { KA: A, KB: B }, x)).got, want)).toBeLessThan(1e-5)
  })

  it('mode synthesis and analysis (NC-028, NC-027): the real eigenvectors on complex coefficients', async () => {
    const V = 30, K = 6, E = vec(V * K), a = vec(2 * K), want = new Float64Array(2 * V)
    for (let v = 0; v < V; v++) for (let j = 0; j < K; j++) { want[2 * v]! += E[v + V * j]! * a[2 * j]!; want[2 * v + 1]! += E[v + V * j]! * a[2 * j + 1]! }
    const s = doc(node('mode_synthesis', sp(K, 'complex'), sp(V, 'complex'), { arrays: { matrix: 'E' } }), { E: meta('float64', [V, K]) })
    expect(rel((await run(s, { E }, a)).got, want)).toBeLessThan(1e-5)
    const R = vec(K * V), y = vec(V), back = new Float64Array(K)
    for (let j = 0; j < K; j++) for (let v = 0; v < V; v++) back[j]! += R[j + K * v]! * y[v]!
    const an = doc(node('mode_analysis', sp(V), sp(K), { arrays: { matrix: 'R' } }), { R: meta('float64', [K, V]) })
    expect(rel((await run(an, { R }, y)).got, back)).toBeLessThan(1e-5)
  })

  it('refuses an input that does not fit the domain before anything runs', () => {
    const d = doc(node('identity', sp(8), sp(8)))
    expect(() => runDescription(h.renderer, d, { arrays: {}, input: new Float64Array(7) })).toThrow(/domain/)
  })
})
