import { DataTexture, RGBAFormat, UnsignedByteType, NearestFilter, SRGBColorSpace } from 'three/webgpu'

/**
 * A categorical lookup table: one texel per label, sampled NEAREST.
 *
 * Ported from `nxr-design-system`'s `manifold-viewport/src/atlas/categoricalColormap.ts`,
 * which had solved this and was retired with that package.
 *
 * WHY A BESPOKE TEXTURE rather than a row of the shared colormap atlas. The shared
 * atlas is a fixed 256 texels wide, so a parcellation with 149 labels gets 1.7 texels
 * each — bands do not align, and ~7% of labels sample their neighbour's colour. Sizing
 * the texture to the label count makes it exact by construction, at a cost of a few
 * hundred bytes.
 *
 * `NearestFilter` + no mipmaps because a parcellation must NOT interpolate between
 * region colours. That is half the story — the label varying must also be flat, or the
 * LABEL interpolates before the colour ever does. `Surface`'s `categorical` option
 * does both together, deliberately: either alone still bleeds.
 *
 * Slot 0 and any gap between non-contiguous ids default to FULLY TRANSPARENT, so
 * unassigned cortex shows the anatomy underneath rather than a flat patch.
 *
 * `SRGBColorSpace`, so the colour DRAWN is the source colour — these are Brainstorm scout colours, the FreeSurfer LUT values
 * for the aparc-derived atlases, a dictionary's entries. The bytes are sRGB; tagged so, the GPU decodes them to linear on
 * read and the renderer's output transform encodes them back — an identity. It was `NoColorSpace` "so the bytes are the
 * source colours unmodified", and the bytes were — but read as LINEAR and then sRGB-encoded on output, every region and every
 * channel group was drawn LIGHTER than its colour (measured 2026-09-27: L's (76,120,168) drawn (132,167,203)).
 */
export interface CategoricalLut {
  texture: DataTexture
  /** Texel count. A label `id` samples at `(id + 0.5) / width` — the texel centre. */
  width: number
  dispose(): void
}

/** Nearest-sampling U for the texel centre of label `id`. */
export function categoricalLutU(id: number, width: number): number {
  return (id + 0.5) / width
}

const to8 = (c: number): number => Math.max(0, Math.min(255, Math.round(c * 255)))

/**
 * Build a LUT from RGBA colours in 0..1, indexed BY LABEL — `colors[i]` is label `i`.
 *
 * A short list is padded with transparent rather than rejected: a store that carries
 * fewer colours than labels is a store to render honestly, not to refuse.
 */
export function buildCategoricalLut(
  colors: ReadonlyArray<readonly [number, number, number, number]>,
  width = colors.length,
): CategoricalLut {
  const w = Math.max(1, width)
  const data = new Uint8Array(w * 4)   // zero-filled = transparent, which is the default
  for (let i = 0; i < Math.min(w, colors.length); i++) {
    const c = colors[i]
    const o = i * 4
    data[o] = to8(c[0]); data[o + 1] = to8(c[1]); data[o + 2] = to8(c[2]); data[o + 3] = to8(c[3])
  }
  const tex = new DataTexture(data, w, 1, RGBAFormat, UnsignedByteType)
  tex.magFilter = NearestFilter
  tex.minFilter = NearestFilter
  tex.generateMipmaps = false
  tex.colorSpace = SRGBColorSpace
  tex.needsUpdate = true
  return { texture: tex, width: w, dispose: () => tex.dispose() }
}
