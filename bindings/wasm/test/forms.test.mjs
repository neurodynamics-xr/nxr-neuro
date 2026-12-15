// The forms of the intrinsic complex in the WebAssembly compute binding (`spectral.*`), on a synthetic closed surface (an icosahedron). The maths is the library's and is
// tested in C++; these tests check that the binding hands it the arguments and returns what it answered: every matrix row-major, the column count read from the length,
// each form against its definition through the others, and the refusals.
//
// Usage (after building the binding, see bindings/wasm/CMakeLists.txt):
//   NXR_COMPUTE_WASM=<build folder>/nxr_compute.js node --test bindings/wasm/test/forms.test.mjs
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

// the icosahedron, faces outward
const t = (1 + Math.sqrt(5)) / 2
const vertices = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].flat()
const faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]].flat()

const surface = nxr['geometry.surfaceArrays'](vertices, faces)
const complex = nxr['spectral.intrinsicComplex'](surface, 0)
const { nV, nE, nF } = complex
// a dense Hodge–Dirac solve, exact and coexact modes; modesOf takes their magnitudes (the tests read the forms' definitions, not the solve's signs)
const solve = nxr['geometry.operatorEigensolve'](surface, { operator: 'hodgeDirac', k: 30, dense: true, bothSigns: true })
const modes = nxr['spectral.modesOf'](solve.eigenvectors, solve.eigenvalues.map(Math.abs), Int32Array.from(solve.kind), nV, nE, nF)
const K = modes.mu.length

// row-major helpers
const random = (n, seed) => { let s = seed; return Float64Array.from({ length: n }, () => ((s = (s * 16807) % 2147483647) / 2147483647) - 0.5) }
const identity = (n) => Float64Array.from({ length: n * n }, (_, i) => (i % (n + 1) === 0 ? 1 : 0))
const product = (A, rows, inner, B, cols) => {   // [rows x inner] @ [inner x cols]
  const C = new Float64Array(rows * cols)
  for (let r = 0; r < rows; r++) for (let i = 0; i < inner; i++) for (let c = 0; c < cols; c++) C[r * cols + c] += A[r * inner + i] * B[i * cols + c]
  return C
}
const sparse = (coo) => { const D = new Float64Array(coo.rows * coo.cols); for (let i = 0; i < coo.nnz; i++) D[coo.row[i] * coo.cols + coo.col[i]] += coo.data[i]; return D }
const close = (a, b, what, tol = 1e-10) => {
  assert.equal(a.length, b.length, `${what}: length`)
  const scale = Math.max(1e-300, ...Array.from(b, Math.abs))
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) <= tol * scale, `${what}[${i}]: ${a[i]} vs ${b[i]}`)
}

test('the complex and the modes cross with their sizes', () => {
  assert.deepEqual([nV, nE, nF], [12, 30, 20])
  assert.equal(complex.edges.length, 2 * nE)
  assert.equal(complex.positions.length, 3 * nV)
  assert.equal(modes.P.length, nV * K)
  assert.equal(modes.X2.length, nF * K)
  assert.equal(modes.kind.length, K)
  assert.ok(modes.kind.includes(0) && modes.kind.includes(2), 'exact and coexact modes')
})

test('synthesis and projection are one matrix, row-major, with any number of columns', () => {
  const phi = nxr['spectral.synthesizeOneForm'](complex, modes, identity(K))          // [nE x K]: the modes' 1-form parts
  const coef = random(K * 3, 7)
  close(nxr['spectral.synthesizeOneForm'](complex, modes, coef), product(phi, nE, K, coef, 3), 'synthesizeOneForm')
  const w = random(nE * 3, 11)
  const starW = w.map((x, i) => 2 * complex.star1[Math.floor(i / 3)] * x)              // 2 star1 w
  const phiT = Float64Array.from({ length: K * nE }, (_, i) => phi[(i % nE) * K + Math.floor(i / nE)])
  close(nxr['spectral.projectOneForm'](complex, modes, w), product(phiT, K, nE, starW, 3), 'projectOneForm')
})

test('the gradient potential is P / mu on the exact modes and nothing on the others', () => {
  const potential = nxr['spectral.exactPotential'](modes, identity(K))                  // [nV x K]
  const expected = Float64Array.from({ length: nV * K }, (_, i) => (modes.kind[i % K] === 0 ? modes.P[i] / modes.mu[i % K] : 0))
  close(potential, expected, 'exactPotential')
  assert.equal(nxr['spectral.coexactStream'](complex, modes, random(K * 2, 3)).length, nV * 2)
})

test('the vertex energy sums to the star-1 energy of each column', () => {
  const w = random(nE * 2, 5)
  const energy = nxr['spectral.vertexEnergy'](complex, w)                                // [nV x 2]
  for (let c = 0; c < 2; c++) {
    let atVertices = 0, onEdges = 0
    for (let v = 0; v < nV; v++) atVertices += energy[v * 2 + c]
    for (let e = 0; e < nE; e++) onEdges += complex.star1[e] * w[e * 2 + c] ** 2
    assert.ok(Math.abs(atVertices - onEdges) <= 1e-12 * onEdges, `column ${c}: ${atVertices} vs ${onEdges}`)
  }
})

test('the sharp is the tangent dipoles over the vertex masses', () => {
  const w = random(nE * 2, 13)
  const T = sparse(nxr['spectral.currentDipoles'](complex).tangential)                  // [3 nV x nE]
  const expected = product(T, 3 * nV, nE, w, 2).map((x, i) => x / complex.star0[Math.floor(i / 6)])
  close(nxr['spectral.sharp'](complex, w), expected, 'sharp')
})

test('a form of the wrong size is refused', () => {
  assert.throws(() => nxr['spectral.vertexEnergy'](complex, random(nE + 1, 1)), /whole number of rows/)
  assert.throws(() => nxr['spectral.synthesizeOneForm'](complex, modes, random(K + 1, 1)), /whole number of rows/)
  assert.throws(() => nxr['spectral.sharp']({}, random(nE, 1)), /intrinsic complex/)
})
