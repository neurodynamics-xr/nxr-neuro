import { describe, it, expect } from 'vitest'
import * as api from './index'

/**
 * A snapshot of the public surface.
 *
 * The `exports` map already stops a consumer reaching `src/` — Node refuses a deep
 * import with `ERR_PACKAGE_PATH_NOT_EXPORTED`, so folder layout is invisible from
 * outside. What it does NOT stop is the surface DRIFTING: a re-export added while
 * solving something else, a rename that silently breaks consumers, an internal
 * helper promoted by accident. Each of those is a one-way door once published.
 *
 * So the boundary is pinned here instead of trusted to convention. Changing it is
 * fine — updating this list is one line — but it becomes a visible diff in review
 * rather than something noticed a version later.
 */
const PUBLIC_API = [
  // object tree
  'Axes', 'Axis', 'ChartSession', 'Clock', 'Drawable', 'Figure', 'GraphicsObject',
  'createFigure', 'logTicks', 'niceTicks', 'REQUIRED_STORAGE_BUFFERS',
  // placements
  'gridPlacement', 'isMovable', 'isParametric', 'meshPlacement', 'pointsPlacement', 'linePlacement', 'polarPlacement', 'boxPlot', 'placementOf', 'latticeToWorld',
  // a field on cells of a rank (vertices, edges, faces)
  'primalRankOf', 'faceCellMesh', 'edgeCellMesh',
  // field data + what a third-party drawable needs to accept it
  'resolveField', 'resolveFieldOrNull', 'asReadOnly',
  // drawables
  'Fill', 'Fibers', 'Glyphs', 'Image', 'Label', 'Lic', 'Traces', 'Particles', 'Quiver', 'SignMarkers', 'Surface',
  'VertexMarkers', 'Volume', 'PointSprites', 'packSprites', 'PathLines', 'segmentPairs', 'ARROW', 'arrowGeometry', 'colorIndexBuffer', 'drawPlanFor',
  // illustrations
  'AxesLegend', 'ScaleBar', 'formatScale', 'pickScaleValue',
  // interaction
  'attachOrbit', 'orbitLookingFrom',
  // selection
  'createVertexMask', 'createVertexPicker', 'markerBaseHex', 'markerGlowHex',
  // colour
  'COLORMAP_NAMES', 'binaryScheme', 'buildCategoricalLut', 'categoricalColor',
  'colormapCatalog', 'colormapGradientCss', 'colormapLevels',
  'createCategoricalScheme', 'getColormapLibrary',
  'listColormapNames', 'loadAllColormapLibraries', 'loadColormapIndex',
  'loadColormapLibrary', 'normalRgb', 'rampSample', 'registerColormap', 'resolveColormapRow', 'resolveContourInterval',
  'wheelRgb', 'domainColourCPU', 'domainColourKey',
  // geometry utilities
  'movePlaneTo', 'planeThrough', 'withClipping',
  // surface geometry: flat arrows lying in a surface, and a labelling's borders as flat ribbons (the one border drawable)
  'arrowMeshes', 'buildSurfaceArrows', 'buildTraceMesh', 'flatHead', 'ribbon', 'segmentColors', 'surfaceArrowPath', 'traceFromVertex', 'traceGeodesic',
  'trimPath', 'vertexNormals', 'labelBorderPaths', 'labelBorderRibbons', 'smoothPath',
  // the space-time views: a field on M x T along a path, a field on M x M at a seed
  'drawKymograph', 'drawSeedMap',
  // layout, coordinates, capture
  'captureFrames', 'dataToScreen', 'downloadBlob', 'nextFrames', 'padLimits',
  'screenToData', 'subplotRect', 'unionBounds',
].sort()

describe('public API', () => {
  it('exports exactly what it means to', () => {
    expect(Object.keys(api).sort()).toEqual(PUBLIC_API)
  })

  /** Types are erased at runtime, so the list above cannot cover them. This at
   *  least pins that the entry has not become a re-export of everything. */
  it('stays small enough to be a boundary rather than a dump', () => {
    expect(Object.keys(api).length).toBeLessThan(107)   // 106 with the objects' descriptions and placementOf (linePlacement, latticeToWorld) and the cell-field helpers listed (2026-12-17); 98 with the surface geometry (arrows lying in a surface, border ribbons) and Label (2026-12-15); 81 with Volume restored (its CPU sampler is Volume.sample, not an export); 83 with domain colouring's key and CPU twin (2026-11-15)
  })
})
