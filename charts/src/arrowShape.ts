/**
 * arrowShape — ONE definition of the quiver arrow, in normalized glyph units:
 * tail at x = 0, tip at x = 1, centred on y = 0.
 *
 * The dimensions are named rather than inlined because the geometry is built from
 * them and they are the knobs anyone would reach for. It briefly served a second
 * renderer too — an SVG outline for the legend's reference arrow — which is why the
 * shape and its measurements were separated in the first place; that legend is gone,
 * and the separation is still the readable way to write it.
 */
import { BufferGeometry, BufferAttribute } from 'three/webgpu'

/** The silhouette's control dimensions. Everything below is derived from these. */
export const ARROW = {
  /** Half-thickness of the shaft. */
  shaftHalf: 0.05,
  /** Half-height of the head at its base. */
  headHalf: 0.18,
  /** Where the head's base sits along the arrow. */
  headStart: 0.5,
  /** How far the shaft is drawn. It overshoots `headStart` so the two overlap and
   *  no seam shows between them at any scale. */
  shaftEnd: 0.6,
} as const

/**
 * The GPU geometry: three triangles (two for the shaft, one for the head), the form
 * `Quiver`'s vertex shader positions and orients per glyph — each vertex flagged `ink` 1.
 *
 * With `pad > 0` an OUTLINE comes first: the same silhouette offset outward by `pad` (glyph units — every edge moved
 * parallel by `pad`, so the halo is one width all round, tip included), its vertices flagged `ink` 0. Drawn before the
 * ink in the same instance, it is a halo that separates an arrow from the surface under it and from its neighbours.
 */
/**
 * A glyph vertex's place along (x) and across (y) the arrow, in world units, for a drawn length `s` — the CPU twin of `Quiver`'s shader.
 * PROPORTIONAL (no head given): the shape scaled by s. A FIXED HEAD (`head` its length, `headWidth`, `shaftWidth`, world units): only the
 * shaft stretches; the head keeps its size — shrunk with the arrow when the arrow is shorter than twice it (h = min(head, s/2)), so a short
 * vector never draws a head without a shaft. The shaft overlaps the head by a fifth of its length, as the shape's own overlap.
 */
export function glyphPoint(x: number, y: number, part: 0 | 1, s: number, head?: { length: number; headWidth: number; shaftWidth: number }): [number, number] {
  if (!head || !(head.length > 0)) return [x * s, y * s]
  const { shaftHalf, headHalf, headStart, shaftEnd } = ARROW, h = Math.min(head.length, s / 2), k = h / head.length
  if (part === 1) return [s - h + ((x - headStart) / (1 - headStart)) * h, (y / headHalf) * (head.headWidth / 2) * k]
  return [(x / shaftEnd) * (s - h + (shaftEnd - headStart) / (1 - headStart) * h), (y / shaftHalf) * (head.shaftWidth / 2) * k]
}

export function arrowGeometry(pad = 0): BufferGeometry {
  const { shaftHalf: s, headHalf: h, headStart: hs, shaftEnd: se } = ARROW
  const shape = (s: number, h: number, hs: number, se: number, tail: number, tip: number): number[] => [
    // shaft
    tail, -s, 0, se, -s, 0, se, s, 0,
    tail, -s, 0, se, s, 0, tail, s, 0,
    // head
    hs, -h, 0, tip, 0, 0, hs, h, 0,
  ]
  const ink = shape(s, h, hs, se, 0, 1)
  /* the head's half-angle θ at the tip: its sides offset by `pad` meet at 1 + pad/sin θ, and meet the base (moved back by pad)
     at a half-height (1 − hs + pad)·tan θ + pad/cos θ */
  const len = Math.hypot(h, 1 - hs), sin = h / len, cos = (1 - hs) / len
  const halo = pad > 0 ? shape(s + pad, (1 - hs + pad) * (sin / cos) + pad / cos, hs - pad, se, -pad, 1 + pad / sin) : []
  const pos = new Float32Array([...halo, ...ink])
  const flag = new Float32Array(pos.length / 3).fill(1).fill(0, 0, halo.length / 3)
  /* each shape is 9 vertices: the shaft's 6, then the head's 3 — `part` 0 and 1, so a quiver can size the head apart from the shaft */
  const part = new Float32Array(pos.length / 3).map((_, i) => (i % 9 >= 6 ? 1 : 0))
  const g = new BufferGeometry()
  g.setAttribute('position', new BufferAttribute(pos, 3))
  g.setAttribute('ink', new BufferAttribute(flag, 1))
  g.setAttribute('part', new BufferAttribute(part, 1))
  return g
}
