import { ribbon, vertexNormals, type Path, type TraceMesh, type V3 } from './surfaceArrows'

/** One chain's options. `stride` is floats per vertex in `positions` (3, or 4 for a padded storage buffer); `normalStride` the same for `normals` (default `stride`). */
export interface LabelBorderOptions {
  /** per-vertex unit normals: the borders are lifted along them by `lift`. Omitted: no lift. */
  normals?: ArrayLike<number>
  /** how far the border stands off the surface, in the mesh's unit (default 0). */
  lift?: number
  stride?: number
  normalStride?: number
}

/**
 * THE BORDERS OF A LABELLING as chained polylines, on the mesh: in a triangle whose corners carry two labels the border runs between the midpoints of the two edges the label
 * changes across; with three labels it runs from the centroid to the three edge midpoints. The segments are CHAINED: one polyline per connected run of one pair of labels (a closed
 * loop ends where it began), so a border is one strip (dashes run along it, there are no stubs at the joins). Points are lifted along `normals` by `lift`. Pure.
 * Cost: one pass over the faces, then a walk over the border's own segments.
 */
export function labelBorderPaths(positions: ArrayLike<number>, faces: ArrayLike<number>, labels: ArrayLike<number>, opts: LabelBorderOptions = {}): Float32Array[] {
  const { normals, lift = 0 } = opts
  const ps = opts.stride ?? 3, ns = opts.normalStride ?? ps
  const V = labels.length
  const coords: number[] = []                         // node k: coords[3k..3k+2]
  const node = new Map<number, number>()              // edge key (or face key) → node
  const point = (v: number, k: number) => positions[ps * v + k]! + (normals ? lift * normals[ns * v + k]! : 0)
  const mid = (a: number, b: number): number => {
    const key = a < b ? a * V + b : b * V + a
    let id = node.get(key)
    if (id === undefined) { id = coords.length / 3; node.set(key, id); for (let k = 0; k < 3; k++) coords.push((point(a, k) + point(b, k)) / 2) }
    return id
  }
  const centroid = (f: number, v: number[]): number => {
    const id = coords.length / 3; node.set(V * V + f, id)
    for (let k = 0; k < 3; k++) coords.push((point(v[0]!, k) + point(v[1]!, k) + point(v[2]!, k)) / 3)
    return id
  }
  /* graph edges grouped by the pair of labels they separate */
  const groups = new Map<string, number[]>()
  const link = (a: number, b: number, l0: number, l1: number) => {
    const key = l0 < l1 ? `${l0},${l1}` : `${l1},${l0}`
    let g = groups.get(key); if (!g) groups.set(key, g = [])
    g.push(a, b)
  }
  for (let f = 0; f + 2 < faces.length; f += 3) {
    const v = [faces[f]!, faces[f + 1]!, faces[f + 2]!]
    const cut: number[] = []
    for (let e = 0; e < 3; e++) if (labels[v[e]!] !== labels[v[(e + 1) % 3]!]) cut.push(e)
    if (cut.length === 2) {
      const [e0, e1] = cut as [number, number]
      /* both cut edges share the one corner whose label differs from the other two: the pair is that corner's label and the other */
      const lone = e0 === 0 && e1 === 2 ? 0 : e0 === 0 ? 1 : 2
      const other = labels[v[(lone + 1) % 3]!]!
      link(mid(v[e0]!, v[(e0 + 1) % 3]!), mid(v[e1]!, v[(e1 + 1) % 3]!), labels[v[lone]!]!, other)
    } else if (cut.length === 3) {
      const c = centroid(f, v)
      for (const e of cut) link(c, mid(v[e]!, v[(e + 1) % 3]!), labels[v[e]!]!, labels[v[(e + 1) % 3]!]!)
    }
  }
  const paths: Float32Array[] = []
  for (const edges of groups.values()) {
    const adj = new Map<number, number[]>()
    for (let i = 0; i < edges.length; i += 2) {
      const a = edges[i]!, b = edges[i + 1]!
      ;(adj.get(a) ?? adj.set(a, []).get(a)!).push(b)
      ;(adj.get(b) ?? adj.set(b, []).get(b)!).push(a)
    }
    const seen = new Set<number>()
    const walk = (start: number) => {
      const chain = [start]; seen.add(start)
      let prev = -1, cur = start
      for (;;) {
        const next = adj.get(cur)!.find((n) => n !== prev && !seen.has(n))
        if (next === undefined) break
        chain.push(next); seen.add(next); prev = cur; cur = next
      }
      if (chain.length > 2 && adj.get(cur)!.includes(start)) chain.push(start)   // a loop closes
      const out = new Float32Array(chain.length * 3)
      chain.forEach((n, i) => { out[3 * i] = coords[3 * n]!; out[3 * i + 1] = coords[3 * n + 1]!; out[3 * i + 2] = coords[3 * n + 2]! })
      paths.push(out)
    }
    for (const [n, nb] of adj) if (nb.length === 1 && !seen.has(n)) walk(n)    // open runs, from an end
    for (const n of adj.keys()) if (!seen.has(n)) walk(n)                      // what is left are loops
  }
  return paths
}

/**
 * A border polyline (x y z …) SMOOTHED along its length: Taubin's two steps a round, a shrinking `lambda` then an inflating `mu`, so the curve does not
 * contract. Its two ends are HELD (the junctions where three cells meet, so neighbouring borders still meet there); a closed loop (first point = last)
 * is smoothed all round. The staircase is the labels' own (a cell is a set of vertices, its edge runs between them at the mesh's spacing): this draws
 * the curve it stands for. `iterations` 0 returns the points unchanged. Pure.
 */
export function smoothPath(points: ArrayLike<number>, iterations = 12, lambda = 0.5, mu = -0.53): Float32Array {
  const n = points.length / 3
  let p = Float32Array.from(points)
  const closed = n > 3 && p[0] === p[3 * n - 3] && p[1] === p[3 * n - 2] && p[2] === p[3 * n - 1]
  const step = (factor: number) => {
    const q = Float32Array.from(p)
    for (let i = 0; i < n; i++) {
      if (!closed && (i === 0 || i === n - 1)) continue
      const before = closed ? (i - 1 + n - 1) % (n - 1) : i - 1, after = closed ? (i + 1) % (n - 1) : i + 1
      for (let k = 0; k < 3; k++) q[3 * i + k] = p[3 * i + k]! + factor * ((p[3 * before + k]! + p[3 * after + k]!) / 2 - p[3 * i + k]!)
    }
    if (closed) q.copyWithin(3 * n - 3, 0, 3)
    p = q
  }
  for (let round = 0; round < iterations; round++) { step(lambda); step(mu) }
  return p
}

/** A labelling's border ribbons' options: `width` in the mesh's units (a printed stroke prints at its size); `smooth` Taubin rounds (default 12, 0 off);
 *  `dash` [on, off, offset] along each border in the mesh's units (the marching ants' phase is the offset). `normals` omitted: made from the faces. */
export interface LabelRibbonOptions extends LabelBorderOptions {
  width: number
  smooth?: number
  dash?: readonly [number, number, number?]
}

/** a path (points with their normals) cut into DASHES `on` long, `off` apart, starting `offset` into the period; normals interpolated with the points */
function dashed(path: Path, on: number, off: number, offset: number): Path[] {
  const period = on + off, out: Path[] = []
  let into = ((offset % period) + period) % period, cur: Path | null = into < on ? { points: [path.points[0]!], normals: [path.normals[0]!] } : null
  const at = (a: V3, b: V3, t: number): V3 => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])]
  for (let i = 1; i < path.points.length; i++) {
    const a = path.points[i - 1]!, b = path.points[i]!, na = path.normals[i - 1]!, nb = path.normals[i]!
    const length = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])
    let done = 0
    while (done < length) {
      const drawing = into < on, room = (drawing ? on : period) - into
      if (length - done <= room) { into += length - done; if (cur) { cur.points.push(b); cur.normals.push(nb) } break }
      done += room; into = drawing ? on : 0
      const t = done / length, point = at(a, b, t), normal = at(na, nb, t)
      if (drawing) { cur!.points.push(point); cur!.normals.push(normal); out.push(cur!); cur = null } else cur = { points: [point], normals: [normal] }
    }
  }
  if (cur && cur.points.length > 1) out.push(cur)
  return out
}

/**
 * THE BORDERS OF A LABELLING AS FLAT RIBBONS lying in the surface (the one border drawable: grid levels, atlases, a selection's edge; screen and print
 * alike): each chained border (`labelBorderPaths`, lifted by `lift`) smoothed along its length (`smoothPath`), its normal at each point (the same trace
 * run on the normals), then a strip `width` wide in the tangent plane (`ribbon`, the shaft of `surfaceArrows`), all merged into one mesh. Pure.
 */
export function labelBorderRibbons(positions: ArrayLike<number>, faces: ArrayLike<number>, labels: ArrayLike<number>, opts: LabelRibbonOptions): { positions: Float32Array; faces: Uint32Array } {
  const stride = opts.stride ?? 3
  if (!opts.normals && stride !== 3) throw new Error('labelBorderRibbons: give the normals of a padded position buffer')
  const normals = opts.normals ?? vertexNormals({ positions, faces } as TraceMesh)
  const normalStride = opts.normals ? opts.normalStride ?? stride : 3
  const at = labelBorderPaths(positions, faces, labels, { ...opts, normals, normalStride })
  /* the trace depends on the faces and labels only, so run on the normals it gives each border point's normal, in the same order */
  const up = labelBorderPaths(normals, faces, labels, { stride: normalStride })
  const outPositions: number[] = [], outFaces: number[] = []
  at.forEach((flat, k) => {
    const points: V3[] = [], pointNormals: V3[] = []
    for (let i = 0; i < flat.length; i += 3) {
      const last = points[points.length - 1]
      if (last && last[0] === flat[i] && last[1] === flat[i + 1] && last[2] === flat[i + 2]) continue   // a repeated point has no direction: its side would be NaN
      points.push([flat[i]!, flat[i + 1]!, flat[i + 2]!])
      const n = up[k]!, l = Math.hypot(n[i]!, n[i + 1]!, n[i + 2]!) || 1
      pointNormals.push([n[i]! / l, n[i + 1]! / l, n[i + 2]! / l])
    }
    if (points.length < 2) return
    const smooth = smoothPath(points.flat(), opts.smooth ?? 12)
    const path: Path = { points: points.map((_, i) => [smooth[3 * i]!, smooth[3 * i + 1]!, smooth[3 * i + 2]!]), normals: pointNormals }
    for (const piece of opts.dash ? dashed(path, opts.dash[0], opts.dash[1], opts.dash[2] ?? 0) : [path]) {
      const strip = ribbon(piece, opts.width / 2), offset = outPositions.length / 3
      outPositions.push(...strip.positions); for (const f of strip.faces) outFaces.push(f + offset)
    }
  })
  return { positions: Float32Array.from(outPositions), faces: Uint32Array.from(outFaces) }
}
