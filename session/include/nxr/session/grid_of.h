// nxr::session — THE GRID OF A MANIFOLD, MADE OR STORED (nxr/grids/grid.h; a made surface from its mesh in memory) from the classes' instance: computed from its metadata (a line's count, spacing and origin;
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

#include "nxr/grids/grid.h"
#include "nxr/io/classes/classes.h"
#include "nxr/signal/jointfilterbank.h"
#include "nxr/signal/timefilterbank.h"
#include "nxr/signal/graphfilterbank.h"

namespace nxr::session {

/** how points are gridded: through a stored surface, `vertex_channel[i]` the point at surface vertex i */
struct Through {
  std::shared_ptr<io::classes::Manifold> surface;
  std::vector<std::int64_t> vertex_channel;
};

/** THE GRID BELONGS TO THE MANIFOLD: a surface's (a graph manifold's) tree is stored on the manifold itself (nxr/io/manifold_grid.h: its codes and order in
 *  the manifold's node, its record {method, version, depth, slots, pieces, occupied, measure[, lambda_max]} in its row), made by the writer when the
 *  manifold is stored. A grid is read from it when there is one (its codes only; the geometry when a step first needs it); under the same method version a
 *  test checks that the method remakes it. store_tree adds the grid to a manifold stored before grids were stored with it (io's add_grid) and returns
 *  the manifold's id (the grid's holder; nothing is added when it has one): what results stored per grid cell record (Session::cell_record). */
std::string store_tree(const std::shared_ptr<io::classes::Manifold>& surface);

/** THE GRID'S STRUCTURE FROM THE ROWS ALONE (no array read): {kind, levels: [{level, grid_cells, size, scale}], measure, lambda_max, source} in a mode;
 *  a product: {factors: [...]}. A line's from its count, spacing and origin; a surface's from its row (n_vertices, the extent's measure) and its grid's
 *  record (depth, the occupied grid cells of each level), then the vertex level (one vertex a grid cell). Scales: a line's level its frequency (Hz),
 *  a surface's the top of its Weyl band, min(4 pi grid_cells / measure, lambda_max), lambda_max = 4 pi n / measure. When the rows lack the measure or the
 *  tree (a manifold added before them, a tree not stored yet), it is computed from the arrays and `source` says what was computed. */
io::Json structure_of(const std::shared_ptr<io::classes::Manifold>& manifold, const grid::GridMode& mode = {});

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
/** the banks on given domains (one factor, or an eigenvalue factor and a line); std::invalid_argument with the reason. The Meyer transition half-width (octaves) has no default:
 *  a (Meyer) bank refuses to be made without one. */
Filterbank filterbank_on(const std::vector<FilterDomain>& domains, std::optional<double> halfWidth = std::nullopt);
/** the gains of the filters (atoms) wanted, `members` in the order given (default: every one), on the product of the factors' points: [prod points x members],
 *  the first factor fastest on the points; only those filters are evaluated */
Eigen::MatrixXd filterbank_gains(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates,
                                 const std::optional<std::vector<std::int64_t>>& members = std::nullopt);
/** FILTER, ANALYSIS AND SYNTHESIS IN THE SPECTRAL FORM (the default): a field's coefficients on the factors' spectral points (a surface's stored modes at their
 *  eigenvalues, a line's stored FFT bins at their frequencies; a product's points the first factor fastest), [points x columns], real or complex.
 *  filterbank_analysis: one block a filter wanted (default: every one), W_m = g_m ⊙ C, the bank's members an axis; one filter is a FILTER.
 *  filterbank_synthesis: C = Σ_m d_m ⊙ W_m over EVERY filter, d_m = g_m / Σ_m' g_m'² the canonical dual (0 where no filter covers the point): exact where the
 *  bank covers, so filterbank_synthesis(filterbank_analysis(C)) = C there. The cell forms (the Chebyshev series in the operator, taps in time) are the
 *  banks' own transforms (gwt, igwt; wt, iwt) on the bank's members. std::invalid_argument on sizes that disagree. */
std::vector<Eigen::MatrixXcd> filterbank_analysis(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates, const Eigen::MatrixXcd& coefficients,
                                                  const std::optional<std::vector<std::int64_t>>& members = std::nullopt);
Eigen::MatrixXcd filterbank_synthesis(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates, const std::vector<Eigen::MatrixXcd>& blocks);
/** THE FILTERBANK OF A MANIFOLD, made or stored: filterbank_on its grid's structure (structure_of: the rows alone, no array read when they hold the measure and the
 *  stored tree); each factor's domain carries the structure's `source`. */
Filterbank filterbank_of(const std::shared_ptr<io::classes::Manifold>& manifold, const grid::GridMode& mode = {}, std::optional<double> halfWidth = std::nullopt);

/** the grid of a manifold (made or stored), every mode's levels and its order (cached by id while the instance is held: asking again gives the same grid objects) */
grid::Grid grid_of(const std::shared_ptr<io::classes::Manifold>& manifold, const std::optional<Through>& through = std::nullopt);

}  // namespace nxr::session
