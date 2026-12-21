// nxr::session — A DISTANCE SELECTION RESOLVED ON ANY MANIFOLD (private to the session's sources): make_selection's `distance` form (L-S05, the distance ball),
// its elements found by the manifold's own metric, chosen from its attributes (kind, cell_type, dimensions, factor_units), never from an array:
//   a line or a lattice volume   closed form: |i - c| h on a line, the Euclidean distance between lattice points (the regular space's own distance)
//   a surface                    the heat method (L-ME13, nxr::geometry::heat_distance) on its operator mesh (the intrinsic Delaunay triangulation)
//   a tetrahedral mesh           the heat method on its volume complex (L-M43) with the metric named
//   points                       no metric: the centre alone (a product's points factor keeps the centre's point)
//   a product                    no solve on the product: d^2 = sum s_i^2 d_i^2 over its factors (nxr::selection::within_product_distance), s_i each factor's
//                                scale into metres, from its own length unit or from a PLACEMENT (io Operator::placement) of a factor that is no length (a time
//                                line placed by a speed). A factor neither in a length nor placed refuses the distance: the box (a span or a distance a factor)
//                                is then the selection to make.
// The options a heat solve needs are stated in the distance (time_coefficient, boundary, mass; metric on a tetrahedral mesh); none is defaulted. `solve` is the one
// option with a default: "factor" (sparse Cholesky factors) or "iterative" (preconditioned conjugate gradients, with `tolerance` and `max_iterations` stated).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"

namespace nxr::session {

/** the elements (ascending) within `distance` = {centre, radius, unit, time_coefficient, boundary, mass, metric, solve, tolerance, max_iterations, placements} of `manifold`: `object` finds the
 *  placements by id. std::invalid_argument with the reason. */
std::vector<std::int64_t> distance_elements(const io::classes::Manifold& manifold, const io::Json& distance,
                                            const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object);

}  // namespace nxr::session
