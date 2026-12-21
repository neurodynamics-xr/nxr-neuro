/**
 * DOMAIN COLOURING — a colour node from TWO fields at once: a CYCLIC one (a phase, an angle, a direction: hue) and a MAGNITUDE one (its weight, 0 … 1: lightness).
 * What a complex or a cyclic quantity needs when one colormap cannot carry both its angle and its size: the angle is the hue on a cyclic hue ring, the size is the
 * lightness, so where the size is small the angle (which is then unreliable) fades to dark instead of shouting.
 *
 *     const rgb = domainColour(phase, weight)          // TSL: phase in radians (any period), weight 0 … 1 → vec3 in LINEAR RGB (the working space; the renderer's output encodes it)
 *     domainColourCPU(phase, weight)                   // the same maths on the CPU: [r, g, b] in 0 … 1 (sRGB-encoded)
 *     domainColourKey(size)                            // the colour wheel that explains it: angle = the phase, radius = the weight (RGBA, transparent outside)
 *
 * The colour space is OKLCH: the hue is `phase + hueOffset`, the lightness goes from `lightness[0]` (weight 0) to `lightness[1]` (weight 1), the chroma is
 * `chroma` tapered toward the dark and light ends so the colours stay in the sRGB gamut (what is left is clipped). Equal steps of phase are equal steps of hue
 * (one full turn of phase is one turn of the ring), so the colour is periodic by construction.
 *
 * General: it knows two numbers and a colour, never what they measure. A host names the key's axes (a lag, a bearing).
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { clamp, cos, float, sin, sqrt, vec3 } from 'three/tsl'

export interface DomainColourOptions {
  /** the chroma of the colours at mid lightness (OKLCH C; default 0.13) */
  chroma?: number
  /** the lightness at weight 0 and at weight 1 (OKLCH L; default [0.15, 0.9]) */
  lightness?: readonly [number, number]
  /** added to the phase, radians, so a host places its zero (default 0) */
  hueOffset?: number
}
const DEFAULTS = { chroma: 0.13, lightness: [0.15, 0.9] as const, hueOffset: 0 }
const resolve = (o?: DomainColourOptions) => ({ chroma: o?.chroma ?? DEFAULTS.chroma, lightness: o?.lightness ?? DEFAULTS.lightness, hueOffset: o?.hueOffset ?? DEFAULTS.hueOffset })

/** the colour of (phase, weight) on the CPU: sRGB-encoded [r, g, b], each 0 … 1 */
export function domainColourCPU(phase: number, weight: number, opts?: DomainColourOptions): [number, number, number] {
  const { chroma, lightness, hueOffset } = resolve(opts)
  const w = Math.min(1, Math.max(0, Number.isFinite(weight) ? weight : 0)), L = lightness[0] + (lightness[1] - lightness[0]) * w
  const C = chroma * Math.sqrt(Math.max(0, Math.min(1, 4 * L * (1 - L)))), h = (Number.isFinite(phase) ? phase : 0) + hueOffset, a = C * Math.cos(h), b = C * Math.sin(h)
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b, m_ = L - 0.1055613458 * a - 0.0638541728 * b, s_ = L - 0.0894841775 * a - 1.291485548 * b
  const l = l_ ** 3, m = m_ ** 3, s = s_ ** 3
  const lin = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s]
  return lin.map((x) => { const c = Math.min(1, Math.max(0, x)); return c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055 }) as [number, number, number]
}

/** the colour node of (phase, weight): TSL, the maths of `domainColourCPU` — but in LINEAR RGB, as every colour a material takes (the colormap
 *  atlas is decoded from sRGB on read; the renderer's output transform encodes once). Encoded here, it was encoded twice and drawn too light. */
export function domainColour(phase: any, weight: any, opts?: DomainColourOptions): any {
  const { chroma, lightness, hueOffset } = resolve(opts)
  const w = clamp(weight, float(0), float(1)), L = w.mul(float(lightness[1] - lightness[0])).add(float(lightness[0]))
  const C = sqrt(clamp(L.mul(float(1).sub(L)).mul(float(4)), float(0), float(1))).mul(float(chroma)), h = phase.add(float(hueOffset)), a = C.mul(cos(h)), b = C.mul(sin(h))
  const l_ = L.add(a.mul(0.3963377774)).add(b.mul(0.2158037573)), m_ = L.sub(a.mul(0.1055613458)).sub(b.mul(0.0638541728)), s_ = L.sub(a.mul(0.0894841775)).sub(b.mul(1.291485548))
  const l = l_.mul(l_).mul(l_), m = m_.mul(m_).mul(m_), s = s_.mul(s_).mul(s_)
  const enc = (x: any) => clamp(x, float(0), float(1))
  return vec3(
    enc(l.mul(4.0767416621).sub(m.mul(3.3077115913)).add(s.mul(0.2309699292))),
    enc(l.mul(-1.2684380046).add(m.mul(2.6097574011)).sub(s.mul(0.3413193965))),
    enc(l.mul(-0.0041960863).sub(m.mul(0.7034186147)).add(s.mul(1.707614701))),
  )
}

/** THE KEY: the colour wheel of the colouring — the angle is the phase (0 at the right, counter-clockwise, the way a phase turns), the radius the weight (the centre 0,
 *  the rim 1), pixels outside the rim transparent. Row-major RGBA8, `size × size`, the rim antialiased over one pixel; draw it with `putImageData` or a texture. */
export function domainColourKey(size = 128, opts?: DomainColourOptions): { width: number; height: number; data: Uint8ClampedArray } {
  const data = new Uint8ClampedArray(size * size * 4), c = (size - 1) / 2
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const dx = (x - c) / c, dy = (c - y) / c, r = Math.hypot(dx, dy), edge = Math.min(1, Math.max(0, (1 - r) * c + 0.5))
    if (edge <= 0) continue
    const [R, G, B] = domainColourCPU(Math.atan2(dy, dx), Math.min(1, r), opts), o = (y * size + x) * 4
    data[o] = Math.round(R * 255); data[o + 1] = Math.round(G * 255); data[o + 2] = Math.round(B * 255); data[o + 3] = Math.round(edge * 255)
  }
  return { width: size, height: size, data }
}
