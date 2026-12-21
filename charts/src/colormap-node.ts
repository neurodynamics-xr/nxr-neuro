/**
 * Colormap library loader, registry, and TSL/CPU samplers.
 *
 * A **library** is a `(colormaps.png, colormaps.json)` pair under a
 * stable URL prefix. Several libraries can be loaded into the same app
 * (e.g. `'default'` + `'matplotlib'` + `'cmocean'` + `'crameri'` +
 * `'colorcet'`); each chart binds to one library at construction and
 * addresses rows by their **library + index**.
 *
 * The set of libraries available is enumerated by `libs.json` at the
 * library-set base URL. The host pattern at boot:
 *
 *   await loadAllColormapLibraries('/colormaps')
 *
 * loads `<base>/libs.json`, then loads every library it lists in
 * parallel. Granular alternatives:
 *
 *   await loadColormapIndex('/colormaps')                     // libs.json only
 *   await loadColormapLibrary('cmocean', '/colormaps/cmocean')  // one library
 *
 * Chart pattern (chart core):
 *
 *   const sampler = createColormapSampler(opts.colormapLibrary ?? 'default')
 *   const base = sampler.sample(t, uColormapRow)
 *
 * The PNG is `N × W` RGBA8 sRGB, top-row-first (PNG row 0 = `v = 0` in
 * the sampler thanks to `flipY = false`). The JSON sidecar follows
 * `nxr-colormaps`'s `schema.json` (version 2): `{ version, library,
 * width, rows, colormaps[{ name, source, source_id, type,
 * perceptually_uniform, description, citation, index, license }] }`.
 *
 * Backward-compat: `loadAtlas` / `getAtlasTexture` / global
 * `colormapSample` / `setAtlasImageData` /
 * `COLORMAP_NAMES` / `TOTAL_ROWS` / `ColormapName3D` all stay as
 * deprecated stubs pinned to the `'default'` library. `COLORMAP_NAMES`
 * is now an empty array (the static tuple is stale — `default` has 20
 * rows, not the 16 of the legacy MATLAB atlas); read names from
 * `getColormapLibrary('default')?.manifest.colormaps` at runtime.
 */

// @ts-ignore — three/tsl types
import { texture, vec2, float } from 'three/tsl'
import {
  DataTexture, LinearFilter, ClampToEdgeWrapping, SRGBColorSpace, type Texture,
} from 'three/webgpu'

/* ─── Types — match nxr-colormaps `schema.json` v2 ───────────────────── */

export type ColormapLibraryId = string

export type ColormapType =
  | 'sequential'
  | 'diverging'
  | 'cyclic'
  | 'categorical'

export type ColormapSourceKind =
  | 'matplotlib'
  | 'cmocean'
  | 'crameri'
  | 'colorcet'
  | 'raw'

/** Per-row entry from `colormaps.json`. The `index` is the row in the PNG. */
export interface ColormapEntry {
  name: string
  source: ColormapSourceKind
  source_id: string
  type: ColormapType
  perceptually_uniform: boolean
  description: string
  citation: string
  index: number
  /** CSS linear-gradient preview of this colormap (stored in colormaps.json). */
  preview?: string
  license: string
  /**
   * What this colormap is FOR, when it is not a general-purpose ramp.
   *
   * `'atlas'` marks a parcellation lookup table: baked into the `default` texture so
   * a chart can resolve it by name — every drawable hardcodes
   * `createColormapSampler('default')` — and excluded from `colormapCatalog()`,
   * because offering a parcellation LUT as a choice for a scalar field offers a
   * colour ramp that is not one. Its only consumers are the atlas tools, which name
   * it directly.
   *
   * `type` cannot carry this: `tab10`, `Set2` and `glasbey` are categorical too and
   * belong in the picker. Empty (absent) on every general-purpose entry.
   *
   * `'user'` marks a ramp the HOST registered (`registerColormap`) — drawable by its name like any row, and likewise kept out of
   * `colormapCatalog()`, which is the atlas's own vocabulary.
   */
  usage?: string
}

/** Top-level shape of `colormaps.json` (v2). */
export interface ColormapManifest {
  version: 2
  library: string
  width: number
  rows: number
  colormaps: ColormapEntry[]
}

/** Top-level shape of `libs.json`. */
export interface ColormapIndex {
  version: 1
  libraries: ColormapLibraryId[]
}

/** A loaded library: GPU texture, the decoded bytes that back it, and the JSON manifest. */
export interface ColormapLibrary {
  id: ColormapLibraryId
  /** Base URL the library was loaded from. */
  baseUrl: string
  /** GPU side (used by TSL `texture(...)`). */
  texture: Texture
  /** The texture's backing bytes (user ramps are written here and re-uploaded; CSS swatch stops and `colormapLevels` read them). */
  imageData: ImageData
  manifest: ColormapManifest
}

/** A library-bound TSL sampler — capture once per chart, reuse per fragment. */
export interface ColormapSampler {
  /** The library this sampler is bound to. */
  library: ColormapLibrary
  /** Build a TSL `texture(...)` lookup at `(t, row)`.
   *  `colormapIndex` may be a JS number (static) or a TSL uniform node
   *  (so the row can be switched at runtime by updating `.value`). */
  sample: (tNode: unknown, colormapIndex: number | unknown) => unknown
}

/* ─── Registry ───────────────────────────────────────────────────────── */

const _libraries = new Map<ColormapLibraryId, ColormapLibrary>()
const _loadingPromises = new Map<ColormapLibraryId, Promise<ColormapLibrary>>()

/**
 * Load a colormap library — fetches `<baseUrl>/colormaps.png` and
 * `<baseUrl>/colormaps.json` in parallel, registers under `id`, and
 * resolves with the loaded library. Idempotent.
 */
export function loadColormapLibrary(
  id: ColormapLibraryId,
  baseUrl: string,
  /** Where the atlas image and manifest are when they are not under `baseUrl` — data or blob URLs, for a host with no server to fetch from (a notebook widget). */
  sources?: { png: string; json: string },
): Promise<ColormapLibrary> {
  const existing = _libraries.get(id)
  if (existing) return Promise.resolve(existing)
  const inflight = _loadingPromises.get(id)
  if (inflight) return inflight

  const trimmed = baseUrl.replace(/\/$/, '')
  const pngUrl = sources?.png ?? `${trimmed}/colormaps.png`
  const jsonUrl = sources?.json ?? `${trimmed}/colormaps.json`

  // CPU side — Image → canvas → ImageData. Same URL; HTTP cache makes
  // this typically a single network request.
  const imgPromise = new Promise<ImageData>((resolve, reject) => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      const c = document.createElement('canvas')
      c.width = img.width
      c.height = img.height
      const ctx = c.getContext('2d')
      if (!ctx) return reject(new Error('2D canvas context unavailable'))
      ctx.drawImage(img, 0, 0)
      /* USER_COLORMAP_ROWS blank rows below the baked ones — the slots `registerColormap` writes */
      const out = new ImageData(img.width, img.height + USER_COLORMAP_ROWS)
      out.data.set(ctx.getImageData(0, 0, img.width, img.height).data)
      resolve(out)
    }
    img.onerror = () => reject(new Error(`Failed to load image ${pngUrl}`))
    img.src = pngUrl
  })

  // Manifest — fetch + parse.
  const manifestPromise = fetch(jsonUrl).then(async (r) => {
    if (!r.ok) throw new Error(`Failed to load ${jsonUrl}: HTTP ${r.status}`)
    const data = (await r.json()) as ColormapManifest
    if (typeof data?.rows !== 'number' || !Array.isArray(data?.colormaps)) {
      throw new Error(`${jsonUrl}: not a valid ColormapManifest`)
    }
    return data
  })

  const promise = Promise.all([imgPromise, manifestPromise])
    .then(([imageData, manifest]) => {
      /* GPU side — the SAME bytes as the CPU side (one decode, so the two cannot disagree), and writable: a registered ramp is a
         row written into `imageData` and re-uploaded */
      const tex = new DataTexture(new Uint8Array(imageData.data.buffer), imageData.width, imageData.height)
      tex.minFilter = LinearFilter
      tex.magFilter = LinearFilter
      tex.wrapS = ClampToEdgeWrapping
      tex.wrapT = ClampToEdgeWrapping
      tex.generateMipmaps = false
      tex.flipY = false   // row 0 = top = v=0 in sampler space
      /* the atlas bytes are sRGB (its PNG): tagged so, the GPU decodes them to linear on read and the renderer's output transform encodes
         them back, so the colour DRAWN is the colormap's colour. Untagged (NoColorSpace) they were read as linear and encoded AGAIN on output:
         every map drawn lighter and washed out — coolwarm's (180, 4, 38) drawn as (219, 34, 108), measured 2026-11-18. As categoricalLut. */
      tex.colorSpace = SRGBColorSpace
      tex.needsUpdate = true
      const lib: ColormapLibrary = {
        id, baseUrl: trimmed, texture: tex, imageData, manifest,
      }
      _libraries.set(id, lib)
      _loadingPromises.delete(id)
      if (id === 'default') for (const [name, ramp] of _userRamps) _writeUserRamp(lib, name, ramp)
      return lib
    })
    .catch((err) => {
      _loadingPromises.delete(id)
      throw err
    })

  _loadingPromises.set(id, promise)
  return promise
}

/**
 * Fetch `<baseUrl>/libs.json` — the top-level index of available
 * libraries. Doesn't load any library PNG/JSON — call
 * `loadColormapLibrary` separately, or use `loadAllColormapLibraries`
 * to load every library the index lists.
 */
export function loadColormapIndex(baseUrl: string): Promise<ColormapIndex> {
  const trimmed = baseUrl.replace(/\/$/, '')
  const url = `${trimmed}/libs.json`
  return fetch(url).then(async (r) => {
    if (!r.ok) throw new Error(`Failed to load ${url}: HTTP ${r.status}`)
    const data = (await r.json()) as ColormapIndex
    if (typeof data?.version !== 'number' || !Array.isArray(data?.libraries)) {
      throw new Error(`${url}: not a valid ColormapIndex`)
    }
    return data
  })
}

/**
 * One-shot boot helper — load `libs.json` then every library it lists
 * in parallel. Resolves with all loaded libraries.
 */
export function loadAllColormapLibraries(baseUrl: string): Promise<ColormapLibrary[]> {
  const trimmed = baseUrl.replace(/\/$/, '')
  return loadColormapIndex(trimmed).then((index) =>
    Promise.all(
      index.libraries.map((id) => loadColormapLibrary(id, `${trimmed}/${id}`)),
    ),
  )
}

/** Lookup a registered library. Returns `null` if not loaded. */
export function getColormapLibrary(id: ColormapLibraryId): ColormapLibrary | null {
  return _libraries.get(id) ?? null
}

/** All currently-registered libraries. */
export function listColormapLibraries(): ColormapLibrary[] {
  return Array.from(_libraries.values())
}

/** UI-facing per-row view of a loaded library: name, atlas index, type, and the
 *  stored gradient preview. Returns [] when the library is not (yet) loaded. */
export function getColormapLibraryEntries(
  id: ColormapLibraryId,
): Array<{ name: string; index: number; type: string; preview?: string }> {
  const lib = _libraries.get(id)
  if (!lib) return []
  return lib.manifest.colormaps.map((e) => ({
    name: e.name, index: e.index, type: e.type, preview: e.preview,
  }))
}

/**
 * Build a TSL sampler bound to `id`. Throws if the library isn't
 * loaded — call `loadColormapLibrary` first. Re-binding to a different
 * library means rebuilding the sampler (and the chart's color node).
 */
export function createColormapSampler(id: ColormapLibraryId): ColormapSampler {
  const lib = _libraries.get(id)
  if (!lib) {
    throw new Error(
      `createColormapSampler: library '${id}' not loaded. ` +
      `Call loadColormapLibrary('${id}', '<baseUrl>') (or loadAllColormapLibraries) first.`,
    )
  }
  const rows = lib.imageData.height   // the baked rows and the user slots below them
  return {
    library: lib,
    sample(tNode, colormapIndex) {
      const idxNode: any =
        typeof colormapIndex === 'number'
          ? float(colormapIndex)
          : (colormapIndex as any)
      const row = idxNode.add(0.5).div(float(rows))
      return texture(lib.texture as any, vec2(tNode as any, row as any))
    },
  }
}

/* ─── Backward-compat shims (deprecated; pinned to 'default') ────────── */

/** @deprecated Use `loadColormapLibrary('default', '/colormaps/default')`
 *  or `loadAllColormapLibraries('/colormaps')`. */
export function loadAtlas(url?: string): Promise<Texture> {
  if (url && url !== '/colormaps.png' && url !== '/colormaps/default/colormaps.png') {
    // eslint-disable-next-line no-console
    console.warn(
      `loadAtlas: legacy shim ignores custom URL '${url}'. ` +
      `Use loadColormapLibrary('<id>', '<baseUrl>') for non-default libraries.`,
    )
  }
  return loadColormapLibrary('default', '/colormaps/default').then((lib) => lib.texture)
}

/** @deprecated Use `getColormapLibrary('default')?.texture`. */
export function getAtlasTexture(): Texture | null {
  return _libraries.get('default')?.texture ?? null
}

/** @deprecated Use `createColormapSampler('default').sample(t, idx)`. */
export function colormapSample(
  tNode: unknown,
  colormapIndex: number | unknown,
): unknown {
  const lib = _libraries.get('default')
  if (!lib) {
    // Pre-load fallback. Charts gate rendering on getAtlasTexture() /
    // getColormapLibrary() before mounting, so this branch shouldn't fire
    // in practice. Returns a dummy lookup against a null texture.
    const idxNode: any =
      typeof colormapIndex === 'number' ? float(colormapIndex) : (colormapIndex as any)
    const row = idxNode.add(0.5).div(float(20))
    return texture(null as any, vec2(tNode as any, row as any))
  }
  const rows = lib.imageData.height
  const idxNode: any =
    typeof colormapIndex === 'number'
      ? float(colormapIndex)
      : (colormapIndex as any)
  const row = idxNode.add(0.5).div(float(rows))
  return texture(lib.texture as any, vec2(tNode as any, row as any))
}

/** @deprecated `loadColormapLibrary` populates ImageData automatically; no-op. */
export function setAtlasImageData(_imageData: ImageData): void {
  // No-op — kept so legacy callers don't break.
}

/**
 * @deprecated Stale: the previous static tuple matched the legacy
 * MATLAB-baked atlas (16 entries). The current `'default'` library has
 * 20 rows. Read names from `getColormapLibrary('default')?.manifest.colormaps`
 * at runtime instead.
 */
export const COLORMAP_NAMES: readonly string[] = []

/** @deprecated Read `getColormapLibrary('default')?.manifest.rows` at runtime. */
export const TOTAL_ROWS = 20

/** @deprecated A free-form `string` now — names are dynamic per library.
 *  Use `string` directly or read the manifest. */
export type ColormapName3D = string

/**
 * A colormap as a CSS `linear-gradient`, sampled from the ATLAS.
 *
 * Prefer `colormapCatalog()`, whose `gradient` is the preview the BAKER wrote into
 * the manifest — this samples the loaded texture instead, which is the same data by a
 * longer route and is here for callers that want a different stop count or direction.
 */
export function colormapGradientCss(name: string, stops = 16, dir = 'to right'): string {
  const lib = getColormapLibrary('default')
  if (!lib) return 'transparent'
  const hit = lib.manifest.colormaps.find((c) => c.name === name)
  if (!hit) return 'transparent'
  const out: string[] = []
  for (let i = 0; i < stops; i++) {
    const t = i / (stops - 1)
    /* a CSS swatch cannot sample the GPU atlas: its stops are read from the atlas's decoded bytes (`imageData`, the texture's own backing) */
    const o = (hit.index * lib.imageData.width + Math.round(t * (lib.imageData.width - 1))) * 4
    const [r, g, b] = [lib.imageData.data[o]!, lib.imageData.data[o + 1]!, lib.imageData.data[o + 2]!]
    out.push(`rgb(${r}, ${g}, ${b}) ${(t * 100).toFixed(1)}%`)
  }
  return `linear-gradient(${dir}, ${out.join(', ')})`
}

/** The colour a colormap gives at `t` in [0, 1], 0-255 each, read from the loaded atlas's bytes (for drawables that colour on the CPU); null before the atlas
 *  has loaded or for a name it does not hold. */
export function colormapRgb(name: string, t: number): [number, number, number] | null {
  const lib = getColormapLibrary('default')
  const hit = lib?.manifest.colormaps.find((c) => c.name === name)
  if (!lib || !hit) return null
  const o = (hit.index * lib.imageData.width + Math.round(Math.min(1, Math.max(0, t)) * (lib.imageData.width - 1))) * 4
  return [lib.imageData.data[o]!, lib.imageData.data[o + 1]!, lib.imageData.data[o + 2]!]
}

/** Every colormap the loaded atlas offers, in wire order. Empty before the atlas
 *  has loaded — a caller should fall back to its own list rather than render none. */
export function listColormapNames(): string[] {
  const lib = getColormapLibrary('default')
  return lib ? lib.manifest.colormaps.map((c) => c.name) : []
}

/** One colormap, as a picker needs to show it. Everything here is the BAKER's —
 *  read from the manifest, not re-derived. */
export interface ColormapChoice {
  name: string
  /** `sequential` · `diverging` · `cyclic` · `categorical`. Filters a picker. */
  type: ColormapType
  /** Where the colormap COMES FROM — `matplotlib`, `cmocean`, `colorcet`, `crameri`.
   *  Attribution, and the natural grouping: a library is a design point of view, so
   *  its maps belong together in a chooser. */
  source: ColormapSourceKind
  /** CSS `linear-gradient(...)`, baked beside the texture rows. */
  gradient: string
  description: string
  perceptuallyUniform: boolean
}

/**
 * THE colormap vocabulary — every map the renderer can actually draw, with the
 * preview that IS that map.
 *
 * One list, one source. A UI that offers something else can offer a name the shader
 * cannot draw, or draw a gradient the shader does not produce; both happened while
 * the design system kept a hand-authored set of twelve gradients beside this atlas of
 * fifty (six of the twelve had no row at all and rendered as viridis).
 *
 * Empty until the atlas has loaded — a picker should render nothing rather than
 * inventing a list.
 */
export function colormapCatalog(): ColormapChoice[] {
  const lib = getColormapLibrary('default')
  if (!lib) return []
  return lib.manifest.colormaps
    /* ATLAS LUTs ARE IN THE TEXTURE BUT NOT IN THE PICKER. They must be baked into
       `default` to be drawable at all — every drawable hardcodes
       `createColormapSampler('default')` — but offering a parcellation lookup table
       as a choice for a scalar field is offering a colour ramp that is not one.
       Their only consumers are the atlas tools, which name them directly.

       Filtered on `usage`, not on `type`: `tab10`, `Set2` and `glasbey` are
       categorical too and belong in the picker. */
    .filter((c) => c.usage !== 'atlas' && c.usage !== 'user')
    .map((c) => ({
    name: c.name,
    type: c.type,
    source: c.source,
    gradient: c.preview ?? colormapGradientCss(c.name),
    description: c.description,
    perceptuallyUniform: c.perceptually_uniform,
  }))
}

/** Names already warned about, so a per-frame resolve does not spam the console. */
const warned = new Set<string>()

/**
 * A colormap NAME → its atlas row, or null when the atlas has no such map.
 *
 * THE resolver — every drawable, colorbar and legend goes through it, and it is the
 * one place a bad name is noticed. Matching is exact first, then case-insensitive,
 * because the atlas ships `RdBu_r` while half the codebase wrote `rdbu_r` and a
 * silent miss there is indistinguishable from a design decision.
 *
 * Returns NULL rather than a fallback row: a caller that draws greyscale on a miss
 * and a caller that draws the first colormap are making different choices, and this
 * function should not make either of them silently. `colormapRow` is the one that
 * decides, and it says so out loud.
 */
export function resolveColormapRow(name: string): number | null {
  const lib = getColormapLibrary('default')
  return lib ? matchColormapRow(lib.manifest.colormaps, name) : null
}

/** The matching RULE, over a given entry list — exported so it can be tested without
 *  a loaded atlas (which needs a fetch and an ImageBitmap). */
export function matchColormapRow(
  entries: ReadonlyArray<{ name: string; index: number }>,
  name: string,
): number | null {
  const exact = entries.find((c) => c.name === name)
  if (exact) return exact.index
  const lower = name.toLowerCase()
  const ci = entries.find((c) => c.name.toLowerCase() === lower)
  return ci ? ci.index : null
}

/**
 * The row to DRAW with: the resolved one, or the first row with a warning.
 *
 * The warning is the point. Falling back silently is what let six UI colormaps render
 * as viridis for as long as they existed — the picture was wrong in a way that looked
 * deliberate, so nothing ever surfaced it. Warned once per name: this runs on every
 * shader rebuild.
 */
export function colormapRow(name: string): number {
  const row = resolveColormapRow(name)
  if (row !== null) return row
  const lib = getColormapLibrary('default')
  if (!lib) return 0   // atlas not loaded yet — the caller redraws when it is
  if (!warned.has(name)) {
    warned.add(name)
    console.warn(
      `[nxr/charts] colormap "${name}" is not in the atlas — drawing `
      + `"${lib.manifest.colormaps[0]?.name ?? 'row 0'}" instead. `
      + `Offer only names from colormapCatalog().`,
    )
  }
  return lib.manifest.colormaps[0]?.index ?? 0
}

/** Cache: counting runs walks 256 texels, and callers ask per render. */
const levelsCache = new Map<string, number>()

/**
 * How many DISCRETE colours a colormap has — 10 for `tab10`, 8 for `Set2` — or 0 when
 * it is continuous.
 *
 * MEASURED off the atlas row, not declared. A categorical map is baked as flat blocks
 * across the same 256 texels a continuous one ramps over, so the block count is
 * recoverable by counting constant runs, and a consumer that needs to land a group on
 * a block CENTRE (`t = (i + 0.5) / levels`) can ask the colormap instead of keeping
 * its own table. That table existed — `PALETTE_BINS` in the app — and was the last
 * piece of colormap knowledge living outside the atlas.
 *
 * Returns 0 for a continuous map (every texel its own colour), which is what a caller
 * means by "do not quantize".
 */
export function colormapLevels(name: string): number {
  const cached = levelsCache.get(name)
  if (cached !== undefined) return cached
  const lib = getColormapLibrary('default')
  const row = resolveColormapRow(name)
  if (!lib || row === null) return 0
  const { width, data } = { width: lib.imageData.width, data: lib.imageData.data }
  let runs = 1
  const at = (x: number) => {
    const i = (row * width + x) * 4
    return (data[i] << 16) | (data[i + 1] << 8) | data[i + 2]
  }
  let prev = at(0)
  for (let x = 1; x < width; x++) {
    const c = at(x)
    if (c !== prev) { runs++; prev = c }
  }
  // Every texel distinct → a ramp, not blocks.
  const levels = runs >= width ? 0 : runs
  levelsCache.set(name, levels)
  return levels
}

/**
 * The row a DRAWABLE should sample, or null when the atlas has not loaded yet.
 *
 * Null is not a failure — it means "no atlas", and every drawable answers it by
 * rendering the normalized value as greyscale until the load completes and the shader
 * is rebuilt. A name the atlas does not have is a different thing entirely and goes
 * through `colormapRow`, which warns.
 */
export function colormapRowOrNull(name: string): number | null {
  return getColormapLibrary('default') ? colormapRow(name) : null
}

/* ─── User ramps — a host's own colormaps, drawable by NAME ──────────── */

/** How many rows below the baked ones each library keeps for registered ramps. */
export const USER_COLORMAP_ROWS = 32

/**
 * A ramp by its STOPS: `at` in 0…1 ascending, `hex` a `#rgb`/`#rrggbb` sRGB colour; piecewise linear between them, banded into
 * `steps` flat colours when given (0 = continuous), read backwards when `reverse`.
 */
export interface RampSpec {
  stops: ReadonlyArray<{ at: number; hex: string }>
  steps?: number
  reverse?: boolean
}

const _userRamps = new Map<string, RampSpec>()

const _rgbOfHex = (hex: string): [number, number, number] => {
  const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(hex.trim())
  if (!m) return [0, 0, 0]
  const h = m[1].length === 3 ? m[1].replace(/./g, (c) => c + c) : m[1]
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]
}

/** A ramp's colour at `t` in 0…1, `[r, g, b]` 0–255 — THE rule a registered row is written by (pure, so it is tested directly). */
export function rampSample(r: RampSpec, t: number): [number, number, number] {
  const steps = r.steps ?? 0
  const u = Math.min(1, Math.max(0, r.reverse ? 1 - t : t))
  const q = steps > 0 ? Math.min(steps - 1, Math.floor(u * steps)) / Math.max(1, steps - 1) : u
  const s = r.stops
  if (!s.length) return [0, 0, 0]
  if (q <= s[0].at) return _rgbOfHex(s[0].hex)
  for (let i = 1; i < s.length; i++) {
    if (q <= s[i].at) {
      const a = _rgbOfHex(s[i - 1].hex), b = _rgbOfHex(s[i].hex), k = (q - s[i - 1].at) / (s[i].at - s[i - 1].at || 1)
      return [0, 1, 2].map((c) => Math.round(a[c] + (b[c] - a[c]) * k)) as [number, number, number]
    }
  }
  return _rgbOfHex(s[s.length - 1].hex)
}

/** Write a ramp into row `row` of an RGBA atlas `width` texels wide. */
export function writeRampRow(data: Uint8Array | Uint8ClampedArray, width: number, row: number, r: RampSpec): void {
  for (let x = 0; x < width; x++) {
    const [R, G, B] = rampSample(r, width > 1 ? x / (width - 1) : 0), o = (row * width + x) * 4
    data[o] = R; data[o + 1] = G; data[o + 2] = B; data[o + 3] = 255
  }
}

function _writeUserRamp(lib: ColormapLibrary, name: string, ramp: RampSpec): void {
  const list = lib.manifest.colormaps
  let e = list.find((c) => c.name === name)
  if (e && e.usage !== 'user') {
    console.warn(`[nxr/charts] registerColormap: "${name}" is a built-in colormap — the atlas's row is kept`)
    return
  }
  if (!e) {
    const used = list.filter((c) => c.usage === 'user').length
    if (used >= USER_COLORMAP_ROWS) {
      console.warn(`[nxr/charts] registerColormap: all ${USER_COLORMAP_ROWS} user rows are taken — "${name}" not registered`)
      return
    }
    e = {
      name, source: 'raw', source_id: name, type: ramp.steps ? 'categorical' : 'sequential', perceptually_uniform: false,
      description: 'A registered ramp', citation: '', license: '', usage: 'user',
      index: lib.imageData.height - USER_COLORMAP_ROWS + used,
    }
    list.push(e)
  }
  writeRampRow(lib.imageData.data, lib.imageData.width, e.index, ramp)
  lib.texture.needsUpdate = true
  levelsCache.delete(name)
  warned.delete(name)
}

/**
 * Make a ramp drawable by NAME — every consumer that takes a colormap name (a drawable's `colormap`, `colormapGradientCss`, the
 * colorbar, `colormapLevels`) draws it from then on. Written into a reserved row of the `default` atlas, so no shader changes and
 * nothing is rebuilt: a drawable already on that name redraws on its next paint (`requestRender` under `renderOnDemand`).
 * Registering an existing user name rewrites its row; a BUILT-IN name is refused with a warning. Before the atlas has loaded the
 * ramp is kept and written when it arrives. Unregistered names resolve exactly as before.
 */
export function registerColormap(name: string, ramp: RampSpec): void {
  _userRamps.set(name, ramp)
  const lib = _libraries.get('default')
  if (lib) _writeUserRamp(lib, name, ramp)
}
