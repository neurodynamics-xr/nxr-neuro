/**
 * LEVEL SURFACES OF A PHASE ON A PRISM COMPLEX (L-DR03, the level set of a field, on the product of a surface patch and a time line, L-M40): the patch's
 * triangles stacked at the time samples, each prism between two samples split into three tetrahedra (the staircase split by vertex order, so the faces
 * shared by neighbouring prisms are split alike), and the set where the phase equals a value drawn through each tetrahedron (marching tetrahedra).
 * A phase wraps: the set phase = level is the zero set of Im(z e^{-i level}) where Re(z e^{-i level}) > 0, so the branch at level + pi is left out.
 *
 * Drawing only: what it reads is the field's values at the vertices of the stacked copies (a complex value a vertex a sample), placed where the page
 * placed the copies; it returns triangles to draw. Cost: one pass over the prisms (faces x samples), three tetrahedra each.
 */

export interface PrismLevelInput {
  /** the patch's vertices in the chart (u, v) [n x 2] and its triangles [f x 3] (indices into the patch's vertices) */
  chart: Float32Array
  triangles: Uint32Array
  /** the heights of the time samples drawn (one a sample, increasing) */
  heights: Float32Array
  /** the complex value at each patch vertex and sample: interleaved (re, im), [samples x n] with the vertex fastest */
  values: Float32Array
}

/** triangles of the level set phase = `level` (radians) through the stacked prisms: positions [3 k] (u, v, height) and faces [3 m] */
export function prismLevelSurface(input: PrismLevelInput, level: number): { positions: Float32Array; faces: Uint32Array } {
  const { chart, triangles, heights, values } = input
  const n = chart.length / 2, samples = heights.length
  const c = Math.cos(level), s = Math.sin(level)
  // the rotated field: f = Im(z e^{-i level}) (zero on the level set), g = Re(z e^{-i level}) (> 0 on the right branch)
  const f = new Float32Array(n * samples), g = new Float32Array(n * samples)
  for (let k = 0; k < n * samples; k++) {
    const re = values[2 * k]!, im = values[2 * k + 1]!
    f[k] = im * c - re * s
    g[k] = re * c + im * s
  }
  const out: number[] = []
  const point = (a: number, b: number) => {   // the crossing on the edge between stacked vertices a and b (index = sample * n + vertex)
    const t = f[a]! / (f[a]! - f[b]!)
    const va = a % n, vb = b % n, ha = heights[Math.floor(a / n)]!, hb = heights[Math.floor(b / n)]!
    out.push(chart[2 * va]! + t * (chart[2 * vb]! - chart[2 * va]!), chart[2 * va + 1]! + t * (chart[2 * vb + 1]! - chart[2 * va + 1]!), ha + t * (hb - ha))
    return g[a]! + t * (g[b]! - g[a]!)
  }
  const kept: number[] = []
  const tetra = (q: number[]) => {
    const inside = q.filter((k) => f[k]! > 0), outside = q.filter((k) => f[k]! <= 0)
    if (inside.length === 0 || outside.length === 0) return
    const first = out.length / 3
    let branch = 0, count = 0
    if (inside.length === 1 || outside.length === 1) {   // one triangle
      const [lone, others] = inside.length === 1 ? [inside[0]!, outside] : [outside[0]!, inside]
      for (const o of others) { branch += point(lone, o); count++ }
      if (branch / count > 0) kept.push(first, first + 1, first + 2); else out.length = first * 3
    } else {   // a quadrilateral: two triangles
      const [a, b] = inside as [number, number], [d, e] = outside as [number, number]
      branch = point(a, d) + point(a, e) + point(b, e) + point(b, d)
      if (branch / 4 > 0) kept.push(first, first + 1, first + 2, first, first + 2, first + 3); else out.length = first * 3
    }
  }
  for (let t = 0; t + 1 < samples; t++) {
    const lo = t * n, hi = (t + 1) * n
    for (let k = 0; k < triangles.length; k += 3) {
      const tri = [triangles[k]!, triangles[k + 1]!, triangles[k + 2]!].sort((x, y) => x - y)
      const [a, b, d] = tri as [number, number, number]
      tetra([lo + a, lo + b, lo + d, hi + d])
      tetra([lo + a, lo + b, hi + b, hi + d])
      tetra([lo + a, hi + a, hi + b, hi + d])
    }
  }
  return { positions: Float32Array.from(out), faces: Uint32Array.from(kept) }
}
