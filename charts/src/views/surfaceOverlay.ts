/**
 * SURFACES OVER A VOLUME VIEWER: each surface drawn in the 3-D view, and its level curve (L-DR03: the level set of the voxel coordinate along the slice's
 * axis, `levelSegments`) in each slice view, at the slice's current index. The curves follow the crosshair (`VolumeSlices.onMove`); a surface set again
 * (a pipeline's new result) is redrawn. Visibility and opacity are the chart's own (a drawable's `visible`, the surface's live opacity).
 *   Cost of a move: one pass over the faces of each shown surface for each moved slice (`levelSegments`); the voxel coordinates of the vertices are made once a surface.
 */
import type { Axes } from '../Axes'
import { PathLines } from '../PathLines'
import type { Drawable } from '../Drawable'
import type { Manifold } from '../objects/core'
import { positionsOf, facesOf } from '../objects/fromManifold'
import { levelSegments, voxelCoordinates } from './levelCurves'
import type { VolumeSlices } from './volumeSlices'

interface Entry {
  name: string
  color: string
  positions: Float32Array
  faces: Uint32Array
  coordinates: Float32Array
  visible: boolean
  opacity: number
  drawable: Drawable | null
  curves: PathLines[]
}

export class SurfaceOverlay {
  #entries = new Map<string, Entry>()
  #off: () => void
  /** the number of level-curve segments drawn in the last refresh, by surface name and slice axis (a check reads it) */
  lastSegments: Record<string, number[]> = {}

  constructor(private readonly viewer: VolumeSlices) {
    this.#off = viewer.onMove(() => this.refresh())
  }

  get names(): string[] { return [...this.#entries.keys()] }

  /** show a surface (replacing one of the same name): `color` a CSS colour */
  set(name: string, surface: Manifold, color: string): void {
    this.remove(name)
    const positions = positionsOf(surface), faces = facesOf(surface)
    const entry: Entry = {
      name, color, positions, faces, coordinates: voxelCoordinates(positions, this.viewer.mmToVoxel),
      visible: true, opacity: 0.6,
      drawable: this.viewer.view3d ? this.viewer.view3d.draw(surface, { color, opacity: 0.6 }) : null,
      curves: this.viewer.views.map((axes: Axes) => axes.addDrawable(new PathLines(axes, { color, width: 1.5 }))),
    }
    this.#entries.set(name, entry)
    this.refresh()
  }

  remove(name: string): void {
    const e = this.#entries.get(name)
    if (!e) return
    if (e.drawable) this.viewer.view3d?.removeDrawable(e.drawable)
    e.curves.forEach((c, a) => this.viewer.views[a]!.removeDrawable(c))
    this.#entries.delete(name)
  }

  setVisible(name: string, visible: boolean): void {
    const e = this.#entries.get(name)
    if (!e) return
    e.visible = visible
    if (e.drawable) e.drawable.visible = visible
    this.refresh()
  }

  setOpacity(name: string, opacity: number): void {
    const e = this.#entries.get(name)
    if (!e) return
    e.opacity = opacity
    const s = e.drawable as unknown as { setOpacity?: (v: number) => void } | null
    s?.setOpacity?.(opacity)
  }

  /** the curves of every shown surface at the viewer's current voxel */
  refresh(): void {
    const voxel = this.viewer.voxel
    this.lastSegments = {}
    for (const e of this.#entries.values()) {
      this.lastSegments[e.name] = e.curves.map((curve, axis) => {
        if (!e.visible) { curve.clear(); return 0 }
        const seg = levelSegments(e.positions, e.faces, e.coordinates, axis as 0 | 1 | 2, voxel[axis]!)
        const n = seg.length / 6
        const paths: Float32Array[] = new Array(n)
        for (let k = 0; k < n; k++) paths[k] = seg.subarray(6 * k, 6 * k + 6)
        curve.set(paths)
        return n
      })
    }
  }

  dispose(): void {
    this.#off()
    for (const name of this.names) this.remove(name)
  }
}
