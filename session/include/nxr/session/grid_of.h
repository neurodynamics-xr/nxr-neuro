// nxr::session — THE GRID OF A STORED MANIFOLD (nxr/grid/grid.h) from the classes' instance: computed from its metadata (a line's count, spacing and origin;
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
#include <vector>

#include "nxr/grid/grid.h"
#include "nxr/io/classes/classes.h"
#include "nxr/spectral/manifold_filterbank.h"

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

/** THE FILTERBANK OF A STORED MANIFOLD (nxr/spectral/manifold_filterbank.h), designed from its grid's structure (structure_of: the rows alone, no array
 *  read when the rows hold the measure and the stored tree): a line's frequency domain [0, Nyquist], a surface's eigenvalue domain [0, 4 pi n / measure]
 *  (Weyl), a graph manifold's [0, Gershgorin's bound]; one band per grid level of the mode; a product's, the product of its factors' banks. Each
 *  factor's domain carries the structure's `source` (what was computed when the rows lacked it). */
spectral::manifoldfilterbank::Filterbank filterbank_of(const std::shared_ptr<io::classes::Manifold>& manifold, const grid::GridMode& mode = {},
                                                       const spectral::manifoldfilterbank::Options& options = {});

/** the grid of a stored manifold, every mode's levels and its order (cached by id while the instance is held: asking again gives the same grid objects) */
grid::Grid grid_of(const std::shared_ptr<io::classes::Manifold>& manifold, const std::optional<Through>& through = std::nullopt);

}  // namespace nxr::session
