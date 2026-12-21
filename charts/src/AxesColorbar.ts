import { colormapGradientCss } from './colormap-node'
import { fmt } from './AxesOverlay'
import { RIGHT_RULER_RESERVE, type Axes } from './Axes'

/**
 * AxesColorbar — a DOM *illustration* (Illustrations = Colorbar/Legend):
 * a vertical colormap gradient + value ticks, rendered in the axes' reserved right
 * margin and aligned to the data box. Redrawn each frame from the axes colormap +
 * `colorbarClim()`. Screen-fixed DOM (crisp), like `AxesOverlay`; not in the GPU
 * scene. The Axes reserves the right margin (see `Axes.framed`) when `colorbar` is on.
 */
export class AxesColorbar {
  private root: HTMLDivElement
  private bar: HTMLDivElement
  private axisEl: HTMLDivElement
  private labelEl: HTMLDivElement
  private _lastCmap = ''
  private _lastClim = ''

  constructor(container: HTMLElement) {
    this.root = document.createElement('div')
    // Colours are chart inputs or follow `currentColor`; sizes are literals on the 2 px grid.
    this.root.style.cssText =
      'position:absolute;display:none;pointer-events:none;gap:4px;'
      + 'font-family:"IBM Plex Mono", ui-monospace, monospace;font-size:var(--nxr-chart-legend-text, 10px);line-height:1;'
      + 'color:var(--nxr-chart-label);'
    this.bar = document.createElement('div')
    this.bar.style.cssText =
      'width:12px;flex:0 0 auto;border-radius:2px;'
      + 'border:1px solid color-mix(in srgb, currentColor 30%, transparent);'
    this.axisEl = document.createElement('div')
    // 34 px was off the 2 px ladder; the nearest rung that still fits an
    // exponent-formatted tick is 36.
    this.axisEl.style.cssText = 'position:relative;width:36px;'
    // the label runs up the side of the ticks, centred on the bar (read bottom to top): it takes the bar's height, so a long label ('log10 |J| (A/m²)') is never
    // clipped by the axes' top margin, as one standing above the bar was
    this.labelEl = document.createElement('div')
    this.labelEl.style.cssText = 'flex:0 0 auto;writing-mode:vertical-rl;transform:rotate(180deg);text-align:center;white-space:nowrap;'
    this.root.appendChild(this.bar)
    this.root.appendChild(this.axisEl)
    this.root.appendChild(this.labelEl)
    container.appendChild(this.root)
  }

  redraw(axes: Axes): void {
    if (!axes.colorbar) { this.root.style.display = 'none'; return }
    this.root.style.display = 'flex'

    const vp = axes.viewportPx()
    const box = axes.plotBoxPx()
    /* OUTBOARD of the right ruler when there is one. `Axes.framed` has already reserved
       both bands (`rightMarginPx`); without this offset the gradient is drawn on top of
       that ruler's tick labels. */
    const rulerPx = axes.yAxisRightVisible ? RIGHT_RULER_RESERVE : 0
    this.root.style.left =
      `calc(${vp.left + box.left + box.w + rulerPx}px + var(--nxr-chart-legend-inset, 8px))`
    this.root.style.top = `${vp.top + box.top}px`
    if (this.labelEl.textContent !== axes.colorbarLabel) this.labelEl.textContent = axes.colorbarLabel
    this.bar.style.height = `${box.h}px`
    this.axisEl.style.height = `${box.h}px`
    this.labelEl.style.height = `${box.h}px`
    this.labelEl.style.display = axes.colorbarLabel ? '' : 'none'

    if (axes.colormap !== this._lastCmap) {
      this._lastCmap = axes.colormap
      this.bar.style.background = colormapGradientCss(axes.colormap, 16, 'to top')
    }

    const [lo, hi] = axes.colorbarClim()
    const clim = `${lo},${hi}`
    if (clim === this._lastClim) return   // the ticks are positioned in %, so only the clim moves them
    this._lastClim = clim
    this.axisEl.replaceChildren()
    const ticks = 5
    for (let i = 0; i < ticks; i++) {
      const t = i / (ticks - 1)
      const value = lo + (1 - t) * (hi - lo)   // top of the bar = hi
      const s = document.createElement('span')
      s.textContent = fmt(value)
      s.style.cssText = `position:absolute;left:0;top:${t * 100}%;transform:translateY(-50%);white-space:nowrap;font-variant-numeric:tabular-nums;`
      this.axisEl.appendChild(s)
    }
  }

  dispose(): void { this.root.remove() }
}
