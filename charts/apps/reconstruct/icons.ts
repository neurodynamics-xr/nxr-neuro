/**
 * ICONS BY ATTRIBUTE: every object's icon chosen from its attributes alone (class; a manifold's kind, form and factors; a field's value type), as a file's
 * format picks its icon. The drawings are simple placeholders in inline SVG; the lab's pictograms replace them by changing the table `GLYPHS` only.
 */
import type { Described } from './nativeSession'

/** what an icon shows: one entry a visual identity */
export type Glyph = 'points' | 'line' | 'surface' | 'lattice' | 'volume mesh' | 'image grid' | 'prism' | 'product' | 'operator' | 'selection' | 'unknown'

const stroke = 'stroke="#335" stroke-width="1.2" fill="none"'
/** THE TABLE: glyph to drawing (16 x 16 user units). Replace an entry to change an icon everywhere. */
export const GLYPHS: Record<Glyph, string> = {
  points: '<circle cx="4" cy="5" r="1.6" fill="#335"/><circle cx="11" cy="4" r="1.6" fill="#335"/><circle cx="7" cy="11" r="1.6" fill="#335"/><circle cx="13" cy="12" r="1.6" fill="#335"/>',
  line: `<path d="M2 12 C6 2, 10 14, 14 4" ${stroke}/><circle cx="2" cy="12" r="1.2" fill="#335"/><circle cx="14" cy="4" r="1.2" fill="#335"/>`,
  surface: `<path d="M2 12 L6 4 L11 5 L14 12 Z M6 4 L8 12 L11 5 M2 12 L8 12 L14 12" ${stroke}/>`,
  lattice: `<path d="M3 5 L9 2 L14 5 L14 12 L8 15 L3 12 Z M3 5 L8 8 L14 5 M8 8 L8 15" ${stroke}/><path d="M5.5 6.5 L5.5 13.4 M11 3.5 L11 10.5" stroke="#335" stroke-width="0.6"/>`,
  'volume mesh': `<path d="M3 13 L8 2 L14 12 Z M8 2 L9 9 L3 13 M9 9 L14 12" ${stroke}/>`,
  'image grid': `<rect x="2" y="2" width="12" height="12" ${stroke}/><path d="M6 2 V14 M10 2 V14 M2 6 H14 M2 10 H14" stroke="#335" stroke-width="0.6"/><rect x="6" y="6" width="4" height="4" fill="#99a"/>`,
  prism: `<path d="M2 12 L7 14 L13 12 L8 10 Z" fill="#ccd" stroke="#335" stroke-width="1"/><path d="M2 6 L7 8 L13 6 L8 4 Z" ${stroke}/><path d="M2 6 V12 M7 8 V14 M13 6 V12" stroke="#335" stroke-width="0.8"/>`,
  product: `<path d="M4 4 L12 12 M12 4 L4 12" ${stroke}/>`,
  operator: '<text x="8" y="12" text-anchor="middle" font-size="10" font-style="italic" font-family="serif" fill="#335">f</text><path d="M1 3 Q0 8 1 13 M15 3 Q16 8 15 13" stroke="#335" fill="none"/>',
  selection: `<path d="M3 3 H13 V13 H3 Z" stroke="#335" stroke-width="1" stroke-dasharray="2 1.5" fill="none"/><path d="M5 9 L8 6 L11 9 L8 12 Z" fill="#99a"/>`,
  unknown: '<text x="8" y="12" text-anchor="middle" font-size="10" fill="#888">?</text>',
}

/** the value badge of a field: scalar, vector, complex, a form's degree */
export function badgeOf(field: Described): string {
  const v = String(field.properties.value_type ?? '')
  const degree = field.properties.rank ?? field.properties.degree
  if (degree != null && degree !== '' && Number(degree) > 0) return `${degree}`
  if (v === 'complex') return 'ℂ'
  if (/^vector|^matrix|^covector/.test(v)) return '→'
  if (v === 'integer') return '#'
  return v ? '•' : ''
}

const byId = (all: Described[], id: unknown) => all.find((m) => m.id === id)

/** a manifold's glyph from its attributes (kind, form, factors' kinds) */
export function glyphOf(manifold: Described | undefined, manifolds: Described[]): Glyph {
  if (!manifold) return 'unknown'
  const p = manifold.properties
  if (p.form === 'product' || p.kind === 'product') {
    const factors = (Array.isArray(p.factors) ? p.factors : []).map((id: string) => glyphOf(byId(manifolds, id), manifolds))
    if (factors.length === 2 && factors.every((g) => g === 'line')) return 'image grid'
    if (factors.length === 2 && factors[0] === 'surface' && factors[1] === 'line') return 'prism'
    return 'product'
  }
  switch (String(p.kind ?? '')) {
    case 'points': return 'points'
    case 'line': case 'curve': return 'line'
    case 'surface': return 'surface'
    case 'volume': return Array.isArray(p.shape) || p.topology_kind === 'lattice' ? 'lattice' : 'volume mesh'
    default: return 'unknown'
  }
}

export function svg(glyph: Glyph, badge = ''): string {
  const mark = badge ? `<circle cx="13" cy="13" r="3.4" fill="#fff" stroke="#335" stroke-width="0.8"/><text x="13" y="15.2" text-anchor="middle" font-size="5.5" font-family="sans-serif" fill="#335">${badge}</text>` : ''
  return `<svg class="icon" viewBox="0 0 16 16" width="16" height="16" aria-label="${glyph}${badge ? ' ' + badge : ''}">${GLYPHS[glyph]}${mark}</svg>`
}

/** an object's icon: a manifold by its glyph; a field by its manifold's glyph with its value badge; operators and selections by class */
export function iconOf(object: Described, manifolds: Described[]): string {
  switch (object.class) {
    case 'manifold': return svg(glyphOf(object, manifolds))
    case 'field': return svg(glyphOf(byId(manifolds, object.manifold ?? object.properties.manifold_id), manifolds), badgeOf(object))
    case 'operator': return svg('operator')
    default: return svg(object.class.includes('selection') ? 'selection' : 'unknown')
  }
}
