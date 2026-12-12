// nxr::session — THE GRID OF A MANIFOLD, MADE OR STORED (nxr/grid/grid.h; a made surface from its mesh in memory) from the classes' instance: computed from its metadata (a line's count, spacing and origin;
// a product's factors) and, for a surface, from its positions and faces (the cheap lambda_max pass and the ladder), cached while the instance is held,
// the tree of a surface stored once (store_tree) and checked on every load. A field's grid is its manifold's.
//
//   auto g = nxr::session::grid_of(subject->manifold("sensors x time"), Through{subject->manifold("sensor surface"), vertex_channel});
//   g.product->time().cells(15);                         // a chunk of 2^15 samples is a cell of the time line's level 15
//
// What each kind gives: a closed-form line a LineGrid; a surface a SurfaceGrid; points a PointGrid when there is one, else a ChannelGrid THROUGH the
// surface `through` names (vertex i is channel vertex_channel[i]); a manifold made by a product the ProductGrid of its two factors' grids (space first).
// Refused (std::invalid_argument, with the reason): points with no surface to go through, an unevenly spaced line, a kind with no grid yet (volume,
// curve, graph), a product of other than one spatial and one time factor.
#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nxr/grid/grid.h"
#include "nxr/io/classes/classes.h"
#include "nxr/spectral/joint/jointfilterbank.h"
#include "nxr/spectral/line/timefilterbank.h"
#include "nxr/spectral/surface/graphfilterbank.h"

namespace nxr::session {

/** how points are gridded: through a stored surface, `vertex_channel[i]` the point at surface vertex i */
struct Through {
  std::shared_ptr<io::classes::Manifold> surface;
  std::vector<std::int64_t> vertex_channel;
};

/** THE STORED TREE of a surface (the rule: stored order is canonical; the tree is stored ONCE a manifold, when something stored per grid cell first needs
 *  it, or when asked): two selections of the surface, made through `add selection`, element order "stored":
 *    `<surface> grid tree`   a partition: each vertex's finest tree code (h 2^depth + t); its producer `grid_tree` {method, version, depth, slots,
 *                            pieces [[first position, positions] ...], order}: the cells of level l are code >> (depth - l), their positions the runs of
 *                            the order (the cells' starts are that closed form, not stored)
 *    `<surface> grid order`  an indices selection: the vertices in grid order (`order`)
 *  A grid is made from the stored tree when there is one: under the same method version the tree is also recomputed and must equal it (codes and order),
 *  else refused with the reason, so a change of the method never reinterprets a stored cell number silently; under another version the stored tree is used.
 *  store_tree finds it or stores it and returns its id; results stored per grid cell record that id and the grid's mode (Session::cell_record). */
std::string store_tree(const std::shared_ptr<io::classes::Manifold>& surface);

/** THE GRID'S STRUCTURE FROM THE ROWS ALONE (no array read): {kind, levels: [{level, grid_cells, size, scale}], measure, lambda_max, source} in a mode;
 *  a product: {factors: [...]}. A line's from its count, spacing and origin; a surface's from its row (n_vertices, the extent's measure) and its stored
 *  tree's row (depth, the occupied grid cells of each level), then the vertex level (one vertex a grid cell). Scales: a line's level its frequency (Hz),
 *  a surface's the top of its Weyl band, min(4 pi grid_cells / measure, lambda_max), lambda_max = 4 pi n / measure. When the rows lack the measure or the
 *  tree (a manifold added before them, a tree not stored yet), it is computed from the arrays and `source` says what was computed. */
io::Json structure_of(const std::shared_ptr<io::classes::Manifold>& manifold, const grid::GridMode& mode = {});
std::string tree_name(const std::string& surface);
std::string order_name(const std::string& surface);

/** A MANIFOLD'S FILTERBANK: one of the three filterbanks (graph, time, joint), its arguments read from the manifold's grid. Nothing is designed here.
 *  A factor's DOMAIN: a line's frequency [0, Nyquist]; a surface's eigenvalue of the pencil (L, star0), [0, 4 pi n / measure] (Weyl); a graph
 *  manifold's, [0, Gershgorin's bound]; its grid's levels in a mode with each level's scale (the top of the band it stands for), ascending.
 *  ONE FILTER PER GRID LEVEL: the Meyer frame's edges are the levels' scales but the finest's (the finest level's filter is the open-ended top member);
 *  a uniform mode's level j: edges {s_j}, its filter and the top filter (level -1) above it. An eigenvalue factor: graphfilterbank::dyadic(edges, each edge's half-width the stated one or half the narrower neighbouring span, so
 *  the frame stays tight when levels are closer than an octave); a line: the time filterbank's Meyer frame on its own grid (nfft its count, fs twice
 *  its Nyquist); a product of an eigenvalue factor and a line: jointfilterbank::make of the two. Applied by the existing transforms (gwt, wt, jwt);
 *  coverage by truncated modes is graphfilterbank::coverage. ONE GRID LEVEL (or a uniform mode's level at the domain's top) gives a ONE-MEMBER bank, the
 *  all-pass filter [0, top]: a filterbank with one member is a filter. */
struct FilterDomain {
  std::string kind;                 // line | surface | graph
  std::string coordinate;           // frequency (Hz) | eigenvalue
  double top = 0;                   // the domain is [0, top]
  std::int64_t count = 0;           // a line's samples (its time bank's grid)
  std::string mode = "dyadic";      // dyadic | uniform
  std::vector<int> levels;          // the grid's levels in the mode, by ascending scale
  std::vector<double> scales;       // each level's scale, ascending (> 0)
  std::string source = "rows";      // where the structure came from: "rows", or what was computed
};
struct Filterbank {
  std::vector<FilterDomain> domains;
  std::vector<std::vector<int>> levels;   // each factor's filters' grid levels, in its bank's member order (-1: above the uniform mode's level)
  std::optional<spectral::graphfilterbank::GraphFilterbank> graph;
  std::optional<spectral::timefilterbank::TimeFilterbank> time;
  std::optional<spectral::jointfilterbank::JointFilterbank> joint;   // a product's: an atom a (graph, time) pair, the graph member fastest
  int graphFactor = -1, timeFactor = -1;  // which factor each bank is (-1: none)
  std::int64_t size() const;
  std::vector<int> filtersOf(std::int64_t atom) const;               // an atom's filter in each factor
  std::vector<int> levelsOf(std::int64_t atom) const;                // an atom's grid level in each factor
  std::int64_t atomOf(const std::vector<int>& filters) const;        // the atom of one filter in each factor
  std::vector<std::int64_t> atomsAt(const std::vector<int>& levels) const;   // the atoms of one grid level in each factor, ascending
};
/** the banks on given domains (one factor, or an eigenvalue factor and a line); std::invalid_argument with the reason */
Filterbank filterbank_on(const std::vector<FilterDomain>& domains, double halfWidth = 1.0 / 3.0);
/** the gains of the filters (atoms) wanted, `members` in the order given (default: every one), on the product of the factors' points: [prod points x members],
 *  the first factor fastest on the points; only those filters are evaluated */
Eigen::MatrixXd filterbank_gains(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates,
                                 const std::optional<std::vector<std::int64_t>>& members = std::nullopt);
/** THE FILTERBANK OF A MANIFOLD, made or stored: filterbank_on its grid's structure (structure_of: the rows alone, no array read when they hold the measure and the
 *  stored tree); each factor's domain carries the structure's `source`. */
Filterbank filterbank_of(const std::shared_ptr<io::classes::Manifold>& manifold, const grid::GridMode& mode = {}, double halfWidth = 1.0 / 3.0);

/** the grid of a manifold (made or stored), every mode's levels and its order (cached by id while the instance is held: asking again gives the same grid objects) */
grid::Grid grid_of(const std::shared_ptr<io::classes::Manifold>& manifold, const std::optional<Through>& through = std::nullopt);

}  // namespace nxr::session
