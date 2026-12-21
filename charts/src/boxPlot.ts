import { PlaneGeometry } from 'three/webgpu'
import type { Axes } from './Axes'
import type { Glyphs } from './Glyphs'
import { gridPlacement } from './placement/gridPlacement'

/** The five-number summary of one group: quartiles, median and the whisker fences. */
export interface BoxStats { q1: number; median: number; q3: number; low: number; high: number }

export interface BoxPlotOptions {
  /** Box width as a fraction of its slot; default 0.6. */
  width?: number
  /** Whisker width as a fraction of its slot; default 0.06. */
  whiskerWidth?: number
  color?: string | number
  /** Must contrast with `color`: drawn in the box's colour the median is invisible. */
  medianColor?: string | number
}

/** The layers of a box plot, each restylable on its own. */
export interface BoxPlot { whiskers: Glyphs; boxes: Glyphs; medians: Glyphs; lowCaps: Glyphs; highCaps: Glyphs }

/** One layer's per-group arrays, in the placement's normalised vertical parameter: where each rectangle's base sits and how tall it is. */
export interface BoxLayer { baseline: Float32Array; size: Float32Array }

/** The five layers' arrays from the statistics (pure, so it is testable without a device). `lo`/`hi` span the values; `rule` is a hairline's height. */
export function boxPlotLayers(stats: readonly BoxStats[]): { lo: number; hi: number; rule: number; layers: Record<keyof BoxPlot, BoxLayer> } {
  if (stats.length === 0) throw new Error('boxPlot: no groups')
  for (const [i, s] of stats.entries()) {
    if (!(s.low <= s.q1 && s.q1 <= s.median && s.median <= s.q3 && s.q3 <= s.high)) throw new Error(`boxPlot: group ${i} is not ordered low <= q1 <= median <= q3 <= high`)
  }
  const lo = Math.min(...stats.map((s) => s.low)), hi = Math.max(...stats.map((s) => s.high))
  const norm = (v: number) => (v - lo) / (hi - lo || 1)
  const at = (pick: (s: BoxStats) => number) => Float32Array.from(stats, (s) => norm(pick(s)))
  const span = (a: (s: BoxStats) => number, b: (s: BoxStats) => number) => Float32Array.from(stats, (s) => norm(a(s)) - norm(b(s)))
  const rule = 0.008
  const flat = (v: number) => Float32Array.from(stats, () => v)
  return {
    lo, hi, rule,
    layers: {
      whiskers: { baseline: at((s) => s.low), size: span((s) => s.high, (s) => s.low) },
      lowCaps: { baseline: at((s) => s.low), size: flat(rule) },
      highCaps: { baseline: at((s) => s.high), size: flat(rule) },
      boxes: { baseline: at((s) => s.q1), size: span((s) => s.q3, (s) => s.q1) },
      medians: { baseline: at((s) => s.median), size: flat(rule * 1.6) },
    },
  }
}

/** A rectangle whose origin is at its base, so an offset places it and a size grows it. */
function slab(width: number): PlaneGeometry {
  const g = new PlaneGeometry(width, 1)
  g.translate(0, 0.5, 0)
  return g
}

/** A box plot: five `Glyphs` layers over one lattice (one slot a group), drawn back to front so the box covers the whisker and the median lies on the box. */
export function boxPlot(ax: Axes, stats: readonly BoxStats[], opts: BoxPlotOptions = {}): BoxPlot {
  const { lo, hi, layers } = boxPlotLayers(stats)
  const n = stats.length
  const w = opts.width ?? 0.6
  const color = opts.color ?? 0xdddddd
  const placement = gridPlacement({ nx: n, ny: 1, x: [0, n], y: [lo, hi] })
  const layer = (width: number, l: BoxLayer, c = color) => ax.glyphs(slab(width), placement, { baseline: l.baseline, size: l.size, color: c })
  return {
    whiskers: layer(opts.whiskerWidth ?? 0.06, layers.whiskers),
    lowCaps: layer(w * 0.5, layers.lowCaps),
    highCaps: layer(w * 0.5, layers.highCaps),
    boxes: layer(w, layers.boxes),
    medians: layer(w, layers.medians, opts.medianColor ?? 0x101418),
  }
}
