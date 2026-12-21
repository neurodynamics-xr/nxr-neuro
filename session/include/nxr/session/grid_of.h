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
#include "nxr/signal/domain_filterbank.h"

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

/** THE FILTERBANK OF A MANIFOLD, made or stored: compute's filterbank_on (nxr/signal/domain_filterbank.h, the three filterbanks on the factors' domains) its grid's
 *  structure (structure_of: the rows alone, no array read when they hold the measure and the stored tree); each factor's domain carries the structure's `source`.
 *  Only the reading of the grid's attributes is here; the filters, their gains, analysis and synthesis are compute's. */
spectral::domainfilterbank::Filterbank filterbank_of(const std::shared_ptr<io::classes::Manifold>& manifold, const grid::GridMode& mode = {}, std::optional<double> halfWidth = std::nullopt);

/** the grid of a manifold (made or stored), every mode's levels and its order (cached by id while the instance is held: asking again gives the same grid objects) */
grid::Grid grid_of(const std::shared_ptr<io::classes::Manifold>& manifold, const std::optional<Through>& through = std::nullopt);

}  // namespace nxr::session
