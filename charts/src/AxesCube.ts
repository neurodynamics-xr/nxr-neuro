import { Vector3 } from 'three/webgpu'
import type { Axes } from './Axes'
import { cubeCenterRadius } from './camera3d'
import { ScaleBar } from './ScaleBar'
import { AxesLegend, dedupeRamps } from './AxesLegend'
import { el } from './AxesOverlay'

const EDGE = '#3a4150'       // box wireframe
const TITLE = 'var(--nxr-chart-label-emphasis, #e6e8ec)'   // a token, as the 2-D axes' title: a hex literal of the dark theme was unreadable on a light background
const LETTER = 'var(--nxr-chart-label, #8a93a0)'

/** each frame's axes as anatomical letters (+, -): RAS x right, y anterior; SCS x anterior, y left; z superior in both */
export const FRAME_LETTERS: Record<string, [string, string][]> = {
  ras: [['R', 'L'], ['A', 'P'], ['S', 'I']],
  scs: [['A', 'P'], ['L', 'R'], ['S', 'I']],
}

/** the anatomical letter of a world direction in a frame, or '' where no axis dominates (|cos| under 0.7) */
export function letterOf(d: [number, number, number], frame: string): string {
  const names = FRAME_LETTERS[frame]
  if (!names) return ''
  let k = 0
  for (let i = 1; i < 3; i++) if (Math.abs(d[i]) > Math.abs(d[k])) k = i
  return Math.abs(d[k]) > 0.7 ? names[k][d[k] > 0 ? 0 : 1] : ''
}


/** The 8 cube corners, indexed by (xi,yi,zi) bits → [x,y,z] picking lo/hi. */
const CORNERS: [number, number, number][] = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
]
/** The 12 box edges, as corner-index pairs. */
const EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 0],   // bottom face (z=lo)
  [4, 5], [5, 6], [6, 7], [7, 4],   // top face (z=hi)
  [0, 4], [1, 5], [2, 6], [3, 7],   // verticals
]

/**
 * AxesCube — the 3D chrome (the `projection:'3d'` counterpart of AxesOverlay).
 *
 * Deliberately MINIMAL: numeric ticks and axis labels were removed, because on data whose
 * absolute coordinates are arbitrary (a cortex, a fiber bundle) they answer a question
 * nobody asks while cluttering the view. What remains is what actually informs:
 *   • an adaptive physical SCALE BAR (on by default) — answers "how big is this?"
 *   • an optional bare bounding BOX (`axes.box`, OFF by default in 3D) — a spatial
 *     reference frame for orbit, drawn by projecting the 8 corners each frame.
 *   • the per-axes title.
 */
export class AxesCube {
  private svg: SVGSVGElement
  private readonly bar: ScaleBar
  private readonly legend: AxesLegend
  private readonly _v = new Vector3()

  constructor(container: HTMLElement) {
    // overflow:hidden — clip the projected cube to the canvas so a zoomed-in box can't
    // spill out over the surrounding toolbars/transport (the GPU-rendered primitives are
    // already viewport-clipped; this matches them).
    this.svg = el('svg', { style: 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:hidden;' })
    container.appendChild(this.svg)
    this.bar = new ScaleBar(container)
    this.legend = new AxesLegend(container)
  }

  /** World (x,y,z) → container px (through the axes camera). */
  private project(axes: Axes, x: number, y: number, z: number): [number, number] {
    const v = this._v.set(x, y, z).project(axes.camera)   // → NDC [-1,1]
    const vp = axes.viewportPx()
    return [vp.left + (v.x * 0.5 + 0.5) * vp.w, vp.top + (1 - (v.y * 0.5 + 0.5)) * vp.h]
  }

  /** the scale bar as drawn (`ScaleBar.reading`) */
  scaleBarReading(): { px: number; label: string } | null { return this.bar.reading() }

  redraw(axes: Axes): void {
    while (this.svg.firstChild) this.svg.removeChild(this.svg.firstChild)
    const [x0, x1] = axes.xlim, [y0, y1] = axes.ylim, [z0, z1] = axes.zlim

    // ── bare bounding box (12 edges) — opt-in ──
    if (axes.box) {
      const px = CORNERS.map(([xi, yi, zi]) => this.project(axes, xi ? x1 : x0, yi ? y1 : y0, zi ? z1 : z0))
      for (const [a, b] of EDGES) {
        this.svg.appendChild(el('line', { x1: px[a][0], y1: px[a][1], x2: px[b][0], y2: px[b][1], stroke: EDGE, 'stroke-width': 1 }))
      }
    }

    // ── adaptive physical scale bar ──
    this.bar.setVisible(axes.scaleBar)
    if (axes.scaleBar) {
      const { radius } = cubeCenterRadius(axes.xlim, axes.ylim, axes.zlim)
      this.bar.update(radius, axes.orbit.zoom, axes.viewportPx(), axes.scaleBarUnit,
        undefined, axes.scaleBarUnitMode)
    }

    // ── the LEGEND: every layer's mapping, in one box ──
    // Built from the drawables' LIVE state each frame, so switching the surface's
    // scalar or rescaling the glyphs relabels it rather than leaving a key that lies.
    {
      const entries = dedupeRamps(axes.legendEntries())
      if (entries.length) {
        const { radius } = cubeCenterRadius(axes.xlim, axes.ylim, axes.zlim)
        this.legend.update(radius, axes.orbit.zoom, axes.viewportPx(), entries)
      } else {
        this.legend.setVisible(false)
      }
    }

    // ── the ORIENTATION LETTERS: the anatomical side at each edge of the view, inside the axes (a named view's frame; they follow an orbit) ──
    for (const o of this.letters(axes)) {
      const t = el('text', { x: o.x, y: o.y, fill: LETTER, 'font-size': 12, 'font-family': 'Instrument Sans, sans-serif', 'text-anchor': o.align === 'left' ? 'start' : o.align === 'right' ? 'end' : 'middle',
        'dominant-baseline': o.baseline === 'top' ? 'hanging' : o.baseline === 'bottom' ? 'auto' : 'middle' })
      t.textContent = o.text; this.svg.appendChild(t)
    }

    // ── per-subplot title (top-center of the viewport) ──
    if (axes.titleVisible && axes.title) {
      const vp = axes.viewportPx()
      /* a title may hold several lines (a newline each): one text a line, so a long caption wraps instead of running off the chart */
      axes.title.split('\n').forEach((line, i) => {
        const t = el('text', { x: vp.left + vp.w / 2, y: vp.top + 16 + 17 * i, fill: TITLE, 'font-size': 14, 'font-weight': 700, 'font-family': 'Instrument Sans, sans-serif', 'text-anchor': 'middle' })
        t.textContent = line; this.svg.appendChild(t)
      })
    }
  }

  /** the orientation letters as drawn (left, right and top: the bottom's is the top's opposite, and a lone sans-serif "I" read as a stray tick; CSS px in the figure, canvas-style align and baseline): a named view's frame (`axes.frame`), none without one.
   *  Each sits just outside the drawn data's extent on screen (the data box's corners projected: exact for a named view, which looks along an axis), so two
   *  panels side by side keep each letter by its own surface; kept inside the viewport and under the title (the live title's band, and a print's painted one).
   *  What a print paints from data. */
  letters(axes: Axes): { text: string; x: number; y: number; align: 'left' | 'right' | 'center'; baseline: 'top' | 'bottom' | 'middle' }[] {
    if (!axes.frame) return []
    const vp = axes.viewportPx()
    axes.camera.updateMatrixWorld()
    const m = axes.camera.matrixWorld.elements
    const right: [number, number, number] = [m[0], m[1], m[2]], up: [number, number, number] = [m[4], m[5], m[6]]
    const neg = (d: [number, number, number]): [number, number, number] => [-d[0], -d[1], -d[2]]
    const below = axes.title && axes.titleVisible ? 22 + 17 * (axes.title.split('\n').length - 1) : 8
    const [x0, x1] = axes.xlim, [y0, y1] = axes.ylim, [z0, z1] = axes.zlim
    const px = CORNERS.map(([xi, yi, zi]) => this.project(axes, xi ? x1 : x0, yi ? y1 : y0, zi ? z1 : z0))
    const gap = 10, clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi)
    const left = clamp(Math.min(...px.map((p) => p[0])) - gap, vp.left + 20, vp.left + vp.w - 8)        // right-aligned: room for the letter itself
    const rightEdge = clamp(Math.max(...px.map((p) => p[0])) + gap, vp.left + 8, vp.left + vp.w - 20)
    const top = Math.min(...px.map((p) => p[1])), bottom = Math.max(...px.map((p) => p[1]))
    const middle = clamp((top + bottom) / 2, vp.top + below, vp.top + vp.h - 8)
    const all: { text: string; x: number; y: number; align: 'left' | 'right' | 'center'; baseline: 'top' | 'bottom' | 'middle' }[] = [
      { text: letterOf(neg(right), axes.frame), x: left, y: middle, align: 'right' as const, baseline: 'middle' as const },
      { text: letterOf(right, axes.frame), x: rightEdge, y: middle, align: 'left' as const, baseline: 'middle' as const },
      { text: letterOf(up, axes.frame), x: clamp((Math.min(...px.map((p) => p[0])) + Math.max(...px.map((p) => p[0]))) / 2, vp.left + 8, vp.left + vp.w - 8),
        y: Math.max(vp.top + below + 12, top - gap / 2), align: 'center' as const, baseline: 'bottom' as const },
    ]
    return all.filter((o) => o.text)
  }

  dispose(): void { this.bar.dispose(); this.legend.dispose(); this.svg.remove() }
}
