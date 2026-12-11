// nxr::session — THE GRID OF A STORED MANIFOLD (nxr/grid/grid.h) from the classes' instance: computed from its metadata (a line's count, spacing and origin;
// a product's factors) and, for a surface, from its positions and faces (the cheap lambda_max pass and the ladder), cached while the instance is held,
// never stored. A field's grid is its manifold's.
//
//   auto g = nxr::session::grid_of(subject->manifold("sensors x time"), {}, Through{subject->manifold("sensor surface"), vertex_channel});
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

namespace nxr::session {

/** how points are gridded: through a stored surface, `vertex_channel[i]` the point at surface vertex i */
struct Through {
  std::shared_ptr<io::classes::Manifold> surface;
  std::vector<std::int64_t> vertex_channel;
};

/** the grid of a stored manifold under a grid type (cached by id and type while the instance is held: asking again gives the same grid objects) */
grid::Grid grid_of(const std::shared_ptr<io::classes::Manifold>& manifold, const grid::GridType& type = {}, const std::optional<Through>& through = std::nullopt);

}  // namespace nxr::session
