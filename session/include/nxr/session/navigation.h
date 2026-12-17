// nxr::session — NAVIGATION ON A MANIFOLD: a heading at the address's anchor vertex, moved by turning and stepping, and carried from vertex to vertex
// by a PRESET. Every move stays on the manifold: a step goes to a neighbouring vertex (or grid cell), never through space.
//
// THE HEADING is a tangent direction at the anchor vertex, held as one angle in the vertex's tangent basis (the gauge's 3D realisation,
// nxr::geometry::IntrinsicSurface::tangentBasis: e1 at angle 0, e2 = n x e1, so angles grow counter-clockwise about the outward normal; read as
// nxr::geometry::gaugeAngle reads a direction: atan2 against e1 and e2).
//
// A PRESET is a frame (what the heading is measured against at each vertex) and a connection (how it is carried from vertex to vertex), with the
// set of vertices where it is undefined:
//   screen      the screen's up projected on each tangent plane; the heading keeps its angle to it        undefined where the surface is edge-on
//               (the STARTING preset)                                                                      (the projection shorter than a threshold)
//   anatomical  the anterior axis projected on each tangent plane (nxr::geometry::anatomicalProjection,   undefined where not `reliable` (the
//               the surface's own coordinates, SCS: anterior +x); the heading keeps its angle to it        frontal and occipital poles)
//   geodesic    no frame: the surface's own parallel transport, the minimal rotation taking one vertex's   nowhere (carried round a loop, the heading
//               normal to the next (nxr::geometry::leviCivita)                                             turns by the curvature it encloses)
//   field       a vector field's direction (a flow); the heading keeps its angle to it                    undefined where the field is shorter than a
//                                                                                                          threshold (sources, sinks, centres)
// Where a preset is undefined at the vertex a step reaches, the heading is carried by the geodesic rule and the move SAYS so (its note).
// Lines and graph manifolds have no tangent plane: on a line a step is forward or backward; on a graph manifold a step goes to a chosen neighbour or
// along a field's steepest edge, and "straight" is the shortest path. The presets apply to surfaces.
#pragma once
#include <Eigen/Dense>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nxr/geometry/frames.h"
#include "nxr/grids/grid.h"

namespace nxr::session {

/** the presets by name: screen, anatomical, geodesic, field (std::invalid_argument naming them otherwise) */
enum class Preset { screen, anatomical, geodesic, field };
const char* name_of(Preset p);
Preset preset_named(const std::string& name);

/** the screen's right, up and viewing directions (world coordinates; the view looks along `view`): what a move under the screen preset is given
 *  by the host that sends it (a session holds no camera) */
struct ScreenDirections {
  Eigen::Vector3d right{1, 0, 0}, up{0, 0, 1}, view{0, 1, 0};
};

/** the screen preset's default threshold: undefined where the screen's up, projected on the tangent plane, is shorter than this (the surface
 *  within about 11.5 degrees of edge-on) */
inline constexpr double kScreenEdgeOn = 0.2;
/** the field preset's default threshold, a fraction of the field's largest magnitude */
inline constexpr double kFieldVanishes = 0.01;
/** a step's neighbour lies less than this angle (radians) from the heading, else there is no neighbour ahead (a boundary) */
inline constexpr double kAhead = 1.5707963267948966;

/** an angle wrapped into (-pi, pi] */
double wrapped(double angle);
/** the next direction counter-clockwise (sense +1: a left turn) or clockwise (sense -1) from `heading` among `angles`; `heading` itself when empty */
double next_direction(const std::vector<double>& angles, double heading, int sense);

/** A SURFACE'S NAVIGATION ARRAYS, made once from its positions and faces: each vertex's ring of neighbours in counter-clockwise order (geometry-central's
 *  half-edge mesh, nxr::geometry::meshTopology; open at a boundary) and its tangent basis (nxr::geometry::IntrinsicSurface::tangentBasis of the input
 *  mesh). The geometry-central objects are made in the constructor and dropped. */
class SurfaceNavigation {
 public:
  SurfaceNavigation(const std::vector<double>& positions, const std::vector<std::int32_t>& faces);
  std::int64_t vertices() const { return static_cast<std::int64_t>(ring_.size()); }
  /** v's neighbours, counter-clockwise about its outward normal (at a boundary vertex from one boundary neighbour to the other) */
  const std::vector<std::int64_t>& ring(std::int64_t v) const;
  bool boundary(std::int64_t v) const { return boundary_.at(static_cast<std::size_t>(v)) != 0; }
  Eigen::Vector3d position(std::int64_t v) const;
  Eigen::Vector3d normal(std::int64_t v) const;
  Eigen::Vector3d e1(std::int64_t v) const;
  Eigen::Vector3d e2(std::int64_t v) const;
  /** the angle of a direction in v's tangent basis; NaN where its tangent part is below 1e-12 of its length (normal to the surface, or zero) */
  double angle(std::int64_t v, const Eigen::Vector3d& direction) const;
  /** the unit tangent direction at v of an angle */
  Eigen::Vector3d direction(std::int64_t v, double angle) const;
  /** the angles at v of the edges to its ring, in ring order */
  std::vector<double> ring_angles(std::int64_t v) const;
  /** the ring neighbour whose edge is closest to `heading`; -1 when none lies within kAhead */
  std::int64_t along(std::int64_t v, double heading) const;
  /** GEODESIC CARRY: the heading at `to` of `heading` at `from`, carried by the minimal rotation taking from's normal to to's (nxr::geometry::leviCivita) */
  double carried(std::int64_t from, std::int64_t to, double heading) const;
  /** the anatomical projection of the surface's own axes (SCS: anterior +x), made when first asked */
  const geometry::Anatomical& anatomical() const;
  const std::vector<double>& positions() const { return positions_; }
  const std::vector<std::int32_t>& faces() const { return faces_; }

 private:
  std::vector<double> positions_;
  std::vector<std::int32_t> faces_;
  std::vector<std::vector<std::int64_t>> ring_;
  std::vector<char> boundary_;
  std::vector<double> e1_, e2_, n_;   // [3 V] row-major
  mutable std::shared_ptr<geometry::Anatomical> anatomical_;
};

/** the direction a preset reads at a vertex (3D, tangent), or nothing where the preset is undefined there; an empty function is the geodesic preset */
using Forward = std::function<std::optional<Eigen::Vector3d>(std::int64_t vertex)>;
/** screen: the screen's up projected on v's tangent plane, undefined where it is shorter than `threshold` (the screen's up is a unit vector) */
Forward screen_forward(const SurfaceNavigation& nav, const ScreenDirections& screen, double threshold = kScreenEdgeOn);
/** anatomical: the anterior axis projected, undefined where not reliable */
Forward anatomical_forward(const SurfaceNavigation& nav);
/** field: the field [V x 3] (row-major, world coordinates) projected on v's tangent plane, undefined where shorter than `threshold` */
Forward field_forward(const SurfaceNavigation& nav, std::shared_ptr<const std::vector<double>> field, double threshold);

/** a heading carried (or read) and, when the preset was undefined there, what the move fell back to and why (empty: the preset held) */
struct Carried {
  double heading = 0;
  std::string note;
};
/** the heading at `to` of `heading` at `from` under a preset: its angle to the preset's direction kept (geodesic: carried); where the preset is
 *  undefined at either end, carried by the geodesic rule and noted. `preset` names it in the note. */
Carried carry(const SurfaceNavigation& nav, std::int64_t from, std::int64_t to, double heading, const Forward& forward, const std::string& preset);
/** the heading at v read from a preset alone (its direction: up on the screen, anterior, along the field); geodesic or undefined: `fallback`, noted */
Carried heading_at(const SurfaceNavigation& nav, std::int64_t v, const Forward& forward, const std::string& preset, double fallback = 0);

/** a step at a grid level: the grid cell, its centre (the new anchor) and the heading carried there */
struct GridStep {
  std::int64_t cell = -1, vertex = -1;
  double heading = 0;
  std::string note;
};
/** the neighbouring grid cell (across crossing edges) whose centre lies closest to the heading (sense -1: its opposite), seen from the current grid
 *  cell's centre in its tangent basis (the heading carried from the anchor to that centre first); nothing when none lies within kAhead */
std::optional<GridStep> step_at_level(const SurfaceNavigation& nav, const grid::TreeGrid& grid, int level, std::int64_t cell, std::int64_t anchor, double heading,
                                      int sense, const Forward& forward, const std::string& preset);
/** the angles at `anchor` of the directions to the centres of the neighbouring grid cells of `cell` at `level` (a turn's candidates) */
std::vector<double> neighbour_angles(const SurfaceNavigation& nav, const grid::TreeGrid& grid, int level, std::int64_t cell, std::int64_t anchor);

/** FOLLOWING A FIELD: from v, steps to the ring neighbour along the field's direction (sense -1: against it), the heading re-read at every vertex; stops
 *  where the field is shorter than `threshold` (it vanishes: a source, a sink, a centre), at a vertex already visited (a closed curve), with no
 *  neighbour ahead (a boundary), or after `steps` steps. `stopped` says which. */
struct FieldTrace {
  std::vector<std::int64_t> vertices;
  std::string stopped;
};
FieldTrace follow_field(const SurfaceNavigation& nav, std::int64_t v, const std::vector<double>& field, double threshold, int steps, int sense = 1);

/** A GRAPH MANIFOLD'S NAVIGATION: each vertex's neighbours (ascending) and its edges' lengths, made once from its positions and edges */
class GraphNavigation {
 public:
  explicit GraphNavigation(const grid::GraphGrid& graph);
  const std::vector<std::int64_t>& neighbours(std::int64_t v) const;
  /** the neighbour along the steepest edge of a field [V] (the largest rise per length; sense -1: the largest fall); -1 when none rises (falls) */
  std::int64_t steepest(std::int64_t v, const std::vector<double>& field, int sense = 1) const;
  /** "straight" on a graph manifold: the shortest path by edge length (Dijkstra) from a to b, both ends included; empty when b is not reachable */
  std::vector<std::int64_t> shortest_path(std::int64_t a, std::int64_t b) const;

 private:
  std::vector<double> positions_;
  std::vector<std::vector<std::int64_t>> neighbours_;
  std::vector<std::vector<double>> lengths_;
};

}  // namespace nxr::session
