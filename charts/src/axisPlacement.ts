import type { Limits } from './limits'

/**
 * A PLACEMENT of an axis: the axis' data coordinate placed in a length on screen with a scale, read from the object's
 * attributes (the core's `placement` operator: `{axes: [{scale, unit, offset}], from_unit, to_unit}`). A time-series
 * axis is a placement of the time line: clinical EEG's paper speed of 30 mm/s is `{scale: 30, unit: 'mm/s'}`, and an
 * amplitude scale in µV per mm is a placement of the value axis the other way round (`{scale: 1/7, unit: 'mm/uV'}`).
 *
 * `Axes.dataAspect` is the unitless special case: it fixes only the RATIO of the two axes' placements
 * (dataAspect = the y axis' pixels per unit over the x axis' pixels per unit), never either one.
 */
export interface AxisPlacement {
  /** target units per data unit, e.g. 30 for 30 mm/s */
  scale: number
  /** '<target>/<data>', e.g. 'mm/s' or 'px/s' */
  unit: string
}

export interface AxesPlacement {
  x?: AxisPlacement | null
  y?: AxisPlacement | null
}

/** CSS pixels per screen length (CSS fixes 96 px to the inch) */
const PIXELS_PER: Record<string, number> = { px: 1, mm: 96 / 25.4, cm: 96 / 2.54, in: 96, m: 96 / 0.0254 }

/** The placement of the first axis of a placement's attributes (null when it has none). */
export function placementFromAttributes(attributes: unknown): AxisPlacement | null {
  const axes = (attributes as { axes?: Array<{ scale?: unknown; unit?: unknown }> } | null)?.axes
  const first = Array.isArray(axes) ? axes[0] : undefined
  if (!first || typeof first.scale !== 'number' || typeof first.unit !== 'string') return null
  return { scale: first.scale, unit: first.unit }
}

/** CSS pixels per data unit of a placement; throws for a target unit that is no screen length. */
export function pixelsPerDataUnit(p: AxisPlacement): number {
  const target = p.unit.split('/')[0]
  const per = PIXELS_PER[target]
  if (per === undefined) throw new Error(`a placement on screen is in px, mm, cm, in or m a data unit, not '${p.unit}'`)
  if (!(p.scale > 0)) throw new Error(`a placement's scale is above 0, not ${p.scale}`)
  return p.scale * per
}

/** The limits of a placed axis in a plot box of `pixels`: its lower limit kept, its span the box over the placement's pixels per unit. */
export function placedLimits(limits: Limits, pixels: number, pixelsPerUnit: number): Limits {
  if (!(pixels > 0) || !(pixelsPerUnit > 0)) return limits
  return [limits[0], limits[0] + pixels / pixelsPerUnit]
}
