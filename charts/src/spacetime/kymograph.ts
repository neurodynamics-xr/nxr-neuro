/**
 * THE KYMOGRAPH: a field on the product of a path's points and a line (the field on M x T, restricted to a path of M by the session's `restrict_to_path`)
 * drawn as an image of position along the path (x) by time (y). A pattern travelling along the path is a tilted stripe; the stripe's slope is a speed
 * (distance along the path over time, in the field's own units), which the session measures (`speed`, in the same call) and the view draws as a
 * line of that slope through the middle of the image and prints in the axes' title.
 *
 * The restriction is the session's, never this page's: this module reads what the session made (the restricted field, the path's arclength field, the
 * speed record) and places it. Nothing here restricts, resamples or fits.
 *
 * The values are [position fastest, then time] (the product's first factor fastest). The path's points sit at equal steps of arclength (the session
 * places them so: `spacing`), so the image's columns are exact; a restricted field whose arclength is not equal-stepped is refused.
 */
import type { Axes } from '../Axes'
import type { Drawable } from '../Drawable'
import type { Image } from '../Image'
import type { Limits } from '../limits'
import type { PathLines } from '../PathLines'
import type { Field, Manifold } from '../objects/core'
import { attribute, toFloat32 } from '../objects/fromManifold'
import { planePlacement } from '../placement/planePlacement'

export interface KymographInput {
  /** the field on (path points) x (the time line): values [path points fastest, then time] */
  restricted: Field
  /** the path's arclength at each point (a field on the path's points; equal steps) */
  arclength: Field
  /** the line the field is sampled along (time): its count, origin, spacing and unit */
  line: Manifold
  /** the speed the session measured along the path (a one-value field); drawn as the stripe's slope when given */
  speed?: Field
}

export interface KymographOptions {
  /** a colour map of the atlas, by name (default: the axes') */
  colormap?: string
  /** the range the colour map spans (default: symmetric about 0 over the values' largest magnitude) */
  clim?: Limits
  /** draw the speed line and its label (default true when `speed` is given) */
  showSpeed?: boolean
}

export interface Kymograph {
  image: Image
  /** the speed line, when drawn; the speed itself is the axes' title */
  line: PathLines | null
  /** the values the image shows, the geometry it is placed by: what a test or a caller reads back */
  readonly points: number
  readonly samples: number
  readonly spacing: number
  readonly step: number
  readonly speed: number | null
  readonly speedUnit: string
  drawables: Drawable[]
}

const valuesOf = (f: Field): Float32Array => toFloat32((f as unknown as { values: ArrayLike<number | bigint> }).values)

/** the kymograph of a restricted field on `axes` (2-D): position along the path on x, time on y, in their own units */
export function drawKymograph(axes: Axes, input: KymographInput, options: KymographOptions = {}): Kymograph {
  const { restricted, arclength, line, speed } = input
  const s = valuesOf(arclength)
  const values = valuesOf(restricted)
  const samples = Number(attribute(line, 'n_vertices'))
  const dt = Number(attribute(line, 'spacing')), t0 = Number(attribute(line, 'origin') ?? 0)
  const timeUnit = String(attribute(line, 'unit') ?? '')
  const points = s.length
  if (!(points >= 2) || !(samples >= 2) || !(dt > 0)) throw new Error(`drawKymograph: a path of ${points} point(s) and a line of ${samples} sample(s) at step ${dt} make no image`)
  if (values.length !== points * samples) throw new Error(`drawKymograph: ${restricted.name} holds ${values.length} values; the path has ${points} points and the line ${samples} samples`)
  const step = s[1]! - s[0]!
  for (let i = 1; i < points; i++) if (Math.abs(s[i]! - s[i - 1]! - step) > 1e-4 * Math.abs(step)) throw new Error(`drawKymograph: the path's points are not at equal steps of arclength (${s[i - 1]} to ${s[i]} is not ${step}); restrict with a spacing`)
  if (!(step > 0)) throw new Error('drawKymograph: the arclength does not increase along the path')

  let peak = 0
  for (const v of values) if (Number.isFinite(v)) peak = Math.max(peak, Math.abs(v))
  const clim: Limits = options.clim ?? [-(peak || 1), peak || 1]
  const placement = planePlacement({ columns: points, rows: samples, origin: [s[0]!, t0, 0], columnStep: [step, 0, 0], rowStep: [0, dt, 0] })
  const image = axes.image(values, placement, { clim, timepoint: 0 })   // one frame: a playing clock must not move it
  if (options.colormap) image.colormap = options.colormap
  const drawables: Drawable[] = [image]

  const length = s[points - 1]! - s[0]!, span = dt * (samples - 1)
  axes.xlim = [s[0]! - step / 2, s[points - 1]! + step / 2]
  axes.ylim = [t0 - dt / 2, t0 + span + dt / 2]
  const lengthUnit = (arclength as unknown as { row?: { unit?: string }; properties?: () => { unit?: string } }).properties?.()?.unit ?? ''
  axes.xAxis.label = lengthUnit ? `position along the path (${lengthUnit})` : 'position along the path'
  axes.yAxis.label = timeUnit ? `time (${timeUnit})` : 'time'

  const v = speed ? valuesOf(speed)[0]! : null
  const speedUnit = speed ? String((speed as unknown as { properties?: () => { unit?: string } }).properties?.()?.unit ?? '') : ''
  let drawn: PathLines | null = null
  if (v != null && Number.isFinite(v) && v !== 0 && options.showSpeed !== false) {
    // the stripe's own slope through the middle of the image: t = t_mid + (s - s_mid) / v, kept inside the image
    const sMid = s[0]! + length / 2, tMid = t0 + span / 2
    const sAt = (t: number) => sMid + v * (t - tMid)
    const tLo = t0, tHi = t0 + span
    const ends = [tLo, tHi].map((t) => [Math.min(Math.max(sAt(t), s[0]!), s[points - 1]!), t] as const)
    // clip by position as well: where the line leaves the image on x, the time follows
    const tAt = (x: number) => tMid + (x - sMid) / v
    const a = ends.map(([x]) => [x, Math.min(Math.max(tAt(x), tLo), tHi)] as const)
    drawn = axes.pathLines([[a[0]![0], a[0]![1], 0.01, a[1]![0], a[1]![1], 0.01]], { color: '#000000', width: 2 })   // screen pixels: the axes' two units differ, so a world width would be anisotropic
    drawables.push(drawn)
    axes.title = `speed along the path: ${v.toFixed(Math.abs(v) < 10 ? 2 : 1)}${speedUnit ? ' ' + speedUnit : ''}`   // the title, not a label in the plot: it never covers the stripes
  }
  return { image, line: drawn, points, samples, spacing: dt, step, speed: v, speedUnit, drawables }
}
