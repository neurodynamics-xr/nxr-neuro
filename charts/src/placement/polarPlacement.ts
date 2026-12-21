// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { cos, float, int, sin, vec3 } from 'three/tsl'
import type { Bounds, Limits } from '../limits'
import type { ParametricPlacement } from './Placement'

/* eslint-disable @typescript-eslint/no-explicit-any */

export interface PolarOptions {
  /** Radial range; default [0, 1]. A non-zero lower end makes an annulus. */
  radius?: Limits
  /** Angular range in radians, counter-clockwise from +x; default one full turn. */
  angle?: Limits
  /** Where the pole sits in the plane; default the origin. */
  center?: readonly [number, number]
}

/** A polar lattice [n_angle x n_radius], ANGLE FIRST (fastest), embedded in the plane. */
export interface PolarPlacement extends ParametricPlacement {
  readonly shape: readonly [nAngle: number, nRadius: number]
  readonly radius: Limits
  readonly angle: Limits
}

const TAU = Math.PI * 2

/** The axis-aligned box of an annular sector: its four corners plus every axis the sweep crosses (where a coordinate reaches the outer radius). */
export function sectorBounds([r0, r1]: Limits, [a0, a1]: Limits, [cx, cy]: readonly [number, number]): Bounds {
  const xs: number[] = []
  const ys: number[] = []
  for (const r of [r0, r1]) for (const a of [a0, a1]) { xs.push(r * Math.cos(a)); ys.push(r * Math.sin(a)) }
  const lo = Math.min(a0, a1), hi = Math.max(a0, a1)
  for (let k = Math.ceil(lo / (Math.PI / 2)); k * (Math.PI / 2) <= hi; k++) {
    const a = k * (Math.PI / 2)
    xs.push(r1 * Math.cos(a)); ys.push(r1 * Math.sin(a))
  }
  return { xlim: [cx + Math.min(...xs), cx + Math.max(...xs)], ylim: [cy + Math.min(...ys), cy + Math.max(...ys)], zlim: [0, 0] }
}

/**
 * The curvilinear case: the addressing is a lattice as a grid's is, the embedding is (r, theta) -> (r cos theta, r sin theta). A full turn does not
 * repeat a column: n_angle cells are 2 pi / n_angle apart and the seam falls between the last and the first. `positionAtUV` takes u along the
 * angle and v along the radius, so a band over it (boundaries are radii) is a rose, and an image over it a radial heatmap. Edges are arcs: not affine.
 */
export function polarPlacement(shape: readonly [number, number], opts: PolarOptions = {}): PolarPlacement {
  const [nt, nr] = shape
  if (!Number.isInteger(nt) || !Number.isInteger(nr) || nt < 1 || nr < 1) {
    throw new Error(`polarPlacement: shape must be positive integers [n_angle, n_radius], got [${nt}, ${nr}]`)
  }
  const radius = opts.radius ?? ([0, 1] as Limits)
  const angle = opts.angle ?? ([0, TAU] as Limits)
  const center = opts.center ?? ([0, 0] as const)
  const bounds = sectorBounds(radius, angle, center)
  const centre = (idx: any, n: number, [lo, hi]: Limits): any => idx.toFloat().add(float(0.5)).div(float(n)).mul(float(hi - lo)).add(float(lo))
  const lerp = (t: any, [lo, hi]: Limits): any => float(t).mul(float(hi - lo)).add(float(lo))
  const embed = (a: any, r: any): any => vec3(r.mul(cos(a)).add(float(center[0])), r.mul(sin(a)).add(float(center[1])), float(0))
  return {
    shape, radius, angle, affine: false, count: nt * nr,
    bounds: () => bounds,
    positionAtUV: (u: unknown, v: unknown) => embed(lerp(u, angle), lerp(v, radius)),
    positionAt(index: unknown): unknown {
      const i = int(index as any)
      return embed(centre(i.mod(int(nt)), nt, angle), centre(i.div(int(nt)), nr, radius))
    },
  }
}
