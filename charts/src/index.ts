/**
 * The public API.
 *
 * **Everything exported here is a promise.** Once a version is published, each
 * name becomes something someone can depend on and something we cannot change
 * without breaking them — so the question for any addition is not "is this
 * useful?" but "are we willing to support this shape indefinitely?".
 *
 * The sections below are the intended boundary. Helpers that exist to implement
 * ONE module — atlas packing, envelope bucketing, uniform wrappers, camera framing
 * arithmetic — are deliberately absent even where they are exported from their own
 * file, because a caller who needs them is telling us about a gap in the API rather
 * than about a missing export. Say so in an issue; pre-1.0 is exactly when that is
 * cheap to fix.
 *
 * Test helpers live at `@nxr/charts/testing` — a separate entry so a contributed
 * geometry can be verified on a real device without the harness becoming part of
 * the runtime surface.
 */

/* ── The object tree: session → figure → axes → drawables ────────────────────── */
export { GraphicsObject } from './GraphicsObject'
export { ChartSession, REQUIRED_STORAGE_BUFFERS } from './ChartSession'
export type { FigureSession, ChartSessionOptions } from './ChartSession'
export { Figure, createFigure } from './Figure'
export type { FigureOptions, AxesLike } from './Figure'
export { Axes } from './Axes'
export type { AxesOptions, Projection, LightRig } from './Axes'
export { Axis, niceTicks, logTicks } from './Axis'
export type { AxisScale } from './Axis'
export { Drawable } from './Drawable'
export { Clock } from './Clock'
export type { ClockListener } from './Clock'

/* ── Field data: a typed array, or a GPU node — never a required GPU node ──────
   `resolveField` is exported for the same reason `Drawable` is: authoring a new
   visual mark is a supported extension point, and a mark that cannot accept a
   `FieldSource` is not one. Exporting the TYPE while keeping the function private
   is the same defect as declaring an option `FieldSource` and never resolving it. */
export { resolveField, resolveFieldOrNull } from './field/source'
export type {
  FieldSource, StorageNode, ShaderNode, FieldElem, Timepoint, ResolvedField,
} from './field/source'
/** A read-only view of an externally-owned storage node — what a drawable binds
 *  when it must not retract the producer's write access. See its own doc. */
export { asReadOnly } from './storage-access'

/* ── Placements: where each address of a drawable sits (internal to the drawables; a drawable is handed a core Manifold, which `placementOf` turns into one) ──
   Rectilinear, curvilinear and unstructured geometries differ ONLY in `positionAt`, which is why a new coordinate system needs no new drawable. */
export type { Placement, MovablePlacement, ParametricPlacement } from './placement/Placement'
export { isMovable, isParametric } from './placement/Placement'
export { gridPlacement } from './placement/gridPlacement'
export type { GridPlacement } from './placement/gridPlacement'
export { meshPlacement } from './placement/meshPlacement'
export type { MeshPlacement } from './placement/meshPlacement'
export { pointsPlacement } from './placement/pointsPlacement'
export type { PointsPlacement } from './placement/pointsPlacement'
export { linePlacement } from './placement/linePlacement'
export type { LinePlacement, LineSpec } from './placement/linePlacement'

/* ── The core's objects: `axes.draw(manifold | field | selection, options)`, from attributes ─────────────────────────────────────────────────────────
   Typed against the core's classes (`objects/core.ts`, types only: the page loads the WebAssembly module and hands its objects in). */
export { placementOf, latticeToWorld } from './objects/fromManifold'
export type { AnyPlacement, ProductPlacement, PlacementOptions } from './objects/fromManifold'
export type { DrawOptions } from './objects/draw'
export type { Manifold, Field, Selection, Operator, DeviceArray } from './objects/core'

/* ── Drawables ───────────────────────────────────────────────────────────────── */
export { Fill } from './Fill'
export type { FillOptions } from './Fill'
export { Glyphs } from './Glyphs'
export type { GlyphsOptions, GlyphSizeMode, GlyphLayout } from './Glyphs'
export { Image } from './Image'
export type { ImageOptions, ImageMask } from './Image'
export { Surface } from './Surface'
export type {
  SurfaceOptions, SurfaceShading, SurfaceWireframe, SurfaceCategorical,
  SurfaceContours, SurfaceMinorContours, SurfaceZeroCrossing, SurfaceThreshold, SurfaceShade,
  SurfaceSelection, SelectionBlend, SurfaceOutline,
} from './Surface'
/* `colorIndexBuffer` is here because a consumer reaches for it, not because it
   reads like API: building a Line's per-channel colour index is something the
   caller currently has to do itself. That is a gap worth closing rather than a
   helper worth documenting — when Line can derive it, this goes. */
export { Traces, colorIndexBuffer } from './Traces'
export type { TracesOptions, TracesSource } from './Traces'
export { drawPlanFor } from './envelope'
export type { TracesDrawPlan } from './envelope'
export { Fibers } from './Fibers'
/* the chevrons are made by `axes.fiberChevrons`: only their TYPE is public (chevronSegments stays internal) */
export type { FiberChevrons } from './Fibers'
export { Volume } from './Volume'
export type { VolumeOptions, VolumeStyle, VolumeSeams, VolumeGrid } from './Volume'   // Volume.sample: the raymarch's read rule on the CPU
export type { FibersOptions, FiberColorMode, ChevronOptions } from './Fibers'
export { Quiver } from './Quiver'
export { Lic } from './Lic'
export type { LicOptions } from './Lic'
export type { QuiverOptions, QuiverColorBy } from './Quiver'
export {
  buildTraceMesh, traceGeodesic, traceFromVertex, buildSurfaceArrows, surfaceArrowPath, arrowMeshes, ribbon, flatHead, trimPath, vertexNormals,
} from './surfaceArrows'
export type { TraceMesh, Geodesic, SurfaceArrow, SurfaceArrowGeometry, Path, ArrowMesh } from './surfaceArrows'
export { Particles } from './Particles'
export type { ParticlesOptions } from './Particles'
export { ARROW, arrowGeometry } from './arrowShape'
export { VertexMarkers } from './VertexMarkers'
export type { VertexMarkerSpec, VertexMarkersOptions } from './VertexMarkers'
export { PointSprites, packSprites } from './PointSprites'
export { PathLines, segmentPairs, segmentColors } from './PathLines'
export type { PathLinesOptions } from './PathLines'
export { labelBorderPaths, labelBorderRibbons, smoothPath } from './labelBorders'
export { primalRankOf, faceCellMesh, edgeCellMesh } from './cellField'
export type { CellFieldMesh, EdgeCellOptions } from './cellField'
export { Label } from './Label'
export type { LabelOptions } from './Label'
export type { LabelBorderOptions, LabelRibbonOptions } from './labelBorders'
export type { PointSpriteSpec, SpriteShape } from './PointSprites'
export { SignMarkers } from './SignMarkers'
export type { SignMarker, SignMarkersOptions } from './SignMarkers'

/* ── Illustrations ───────────────────────────────────────────────────────────── */
export { AxesLegend } from './AxesLegend'
export type { LegendEntry } from './AxesLegend'
export { ScaleBar, pickScaleValue, formatScale } from './ScaleBar'

/* ── Interaction ─────────────────────────────────────────────────────────────── */
export { attachOrbit } from './orbit'
export { orbitLookingFrom } from './camera3d'
export type { Orbit, UpAxis } from './camera3d'

/* ── Selection: pick vertices on a Surface ───────────────────────────────────── */
export { createVertexPicker } from './selection/vertexPicker'

/* the space-time views: a field on M x T along a path (kymograph), a field on M x M read at a seed (seed map); the session's makes restrict_to_path, seed_row and edge_vectors make what they draw */
export { drawKymograph } from './spacetime/kymograph'
export type { Kymograph, KymographInput, KymographOptions } from './spacetime/kymograph'
export { drawSeedMap } from './spacetime/seedMap'
export type { SeedMap, SeedMapInput, SeedMapAxes, SeedMapOptions } from './spacetime/seedMap'
export type { VertexPicker, VertexPickResult } from './selection/vertexPicker'
export { markerBaseHex, markerGlowHex } from './selection/markerStates'
export type { MarkerRole, MarkerState } from './selection/markerStates'
export { createVertexMask } from './vertex-mask'
export type { VertexMask, MaskSource } from './vertex-mask'

/* ── Colour: the vocabulary, the loaders, and THE resolver ───────────────────── */
export {
  loadAllColormapLibraries, loadColormapLibrary, loadColormapIndex,
  colormapCatalog, colormapLevels, listColormapNames, getColormapLibrary,
  colormapGradientCss, resolveColormapRow,
  COLORMAP_NAMES, registerColormap, rampSample,
} from './colormap-node'
export type { ColormapChoice, RampSpec } from './colormap-node'
export { wheelRgb, normalRgb } from './direction'
export type { DirectionColour } from './direction'
export { resolveContourInterval } from './contour-node'
export { domainColourCPU, domainColourKey } from './domain-colour'
export type { DomainColourOptions } from './domain-colour'
export {
  createCategoricalScheme, binaryScheme, categoricalColor,
} from './categorical'
export type { CategoricalScheme } from './categorical'
export { buildCategoricalLut } from './categoricalLut'
export type { CategoricalLut } from './categoricalLut'

/* ── Geometry utilities ──────────────────────────────────────────────────────── */
export { withClipping, planeThrough, movePlaneTo } from './clip'

/* ── Layout, coordinates, capture ────────────────────────────────────────────── */
export { subplotRect } from './grid'
export type { PositionRect } from './grid'
export { unionBounds, padLimits } from './limits'
export type { Limits, Bounds } from './limits'
export { dataToScreen, screenToData } from './transform'
export { captureFrames, downloadBlob, nextFrames } from './capture'
export type { CaptureOptions } from './capture'
export { polarPlacement } from './placement/polarPlacement'
export type { PolarPlacement, PolarOptions } from './placement/polarPlacement'
export { boxPlot } from './boxPlot'
export type { BoxStats, BoxPlot, BoxPlotOptions, BoxLayer } from './boxPlot'
