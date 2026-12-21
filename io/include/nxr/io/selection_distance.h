// nxr-io — A STORED MANIFOLD'S DISTANCE SELECTION RESOLVED: the elements of a manifold (or a product, factor by factor) within a radius of a centre. io reads the
// manifold's attributes (kind, topology, axes, factor units, placements) and its arrays into compute's DistanceSpace and calls compute's resolve_distance
// (nxr/grids/distance_ball.h): the metric, the heat method and the product rule are compute's. The radius's unit is read here (units of length convert by
// core::unit_factor).
//   distance = {centre, radius, unit, time_coefficient, boundary, mass, metric, solve, tolerance, max_iterations, placements}: none of the heat options is defaulted
//   (compute refuses a missing one); `placements` are the ids of Operator::placement objects that give a factor that is no length its scale into one (a time line
//   placed by a speed); `object` finds them by id.
// A product states its radius as a length (`unit`); a single manifold's radius is in its coordinates' unit, or another length converted to it.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"

namespace nxr::io::selection {

/** the elements (ascending) within `distance` of `manifold`; std::invalid_argument with the reason */
std::vector<std::int64_t> distance_elements(const classes::Manifold& manifold, const Json& distance,
                                            const std::function<std::shared_ptr<classes::Instance>(const std::string& id)>& object);

}  // namespace nxr::io::selection
