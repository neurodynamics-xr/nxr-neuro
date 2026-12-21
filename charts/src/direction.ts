/**
 * DIRECTION COLOUR — a vector's direction as a colour, on the CPU (a legend, a test) and as a TSL node (a drawable's fragment).
 * The two are the same arithmetic, written twice only because one runs in the shader.
 *
 * - **wheel** — a TANGENT vector's angle in its frame, `atan2(y, x)`, is the HUE (0 = red along +x, counter-clockwise through
 *   yellow, green, cyan, blue, magenta), its strength 0…1 the brightness: the colour wheel, dark at its centre.
 * - **normal** — a 3-D unit vector's `(v + 1) / 2` as R, G, B: the normal-map convention, signed (v and −v differ).
 */
// @ts-ignore — three/tsl types
import { abs, atan, clamp, float, fract, vec3 } from 'three/tsl'

export type DirectionColour = 'wheel' | 'normal'

const TAU = 2 * Math.PI
const fr = (x: number) => x - Math.floor(x)

/** a hue in turns → `[r, g, b]` 0…1 at full saturation and brightness (the hexcone) */
export function hueRgb(h: number): [number, number, number] {
  return [0, 2 / 3, 1 / 3].map((k) => Math.min(1, Math.max(0, Math.abs(fr(h + k) * 6 - 3) - 1))) as [number, number, number]
}

/** the wheel's colour of a tangent vector `(x, y)` at `strength` 0…1 — `[r, g, b]` 0…1 */
export function wheelRgb(x: number, y: number, strength = 1): [number, number, number] {
  const s = Math.min(1, Math.max(0, strength))
  return hueRgb(Math.atan2(y, x) / TAU).map((c) => c * s) as [number, number, number]
}

/** the normal-map colour of a 3-D vector (normalised here; zero → mid grey) — `[r, g, b]` 0…1 */
export function normalRgb(x: number, y: number, z: number): [number, number, number] {
  const n = Math.hypot(x, y, z) || 1
  return [(x / n + 1) / 2, (y / n + 1) / 2, (z / n + 1) / 2]
}

/** `wheelRgb` in TSL: `xy` a vec2 node (any length), `strength` a float node → vec3 */
export function wheelNode(xy: any, strength: any): any {
  const h: any = atan(xy.y, xy.x).div(float(TAU))
  return clamp(abs(fract(vec3(h, h, h).add(vec3(0, 2 / 3, 1 / 3))).mul(6).sub(3)).sub(1), float(0), float(1)).mul(strength)
}

/** `normalRgb` in TSL: `v` a vec3 node, already unit → vec3 */
export function normalNode(v: any): any {
  return v.mul(0.5).add(0.5)
}
