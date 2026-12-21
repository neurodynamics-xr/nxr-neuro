#pragma once
// nxr::selection — A DISTANCE BALL ON A PRODUCT MANIFOLD from its factors' distances (L-S05, the distance selection, on a product; the factors' distances
// L-ME13 or closed form). No solve on the product: the product of length spaces placed by their scales has the distance
//   d^2 = sum over factors i of s_i^2 d_i^2,
// d_i the factor's own distance from the centre's element of that factor and s_i the factor's scale into one length unit (1 for a factor already in it; a
// placement's scale for a factor that is not a length, such as a time line placed by a speed). The members: every product element (first factor fastest,
// as every product in nxr-neuro) with d <= radius, found factor by factor (each factor's elements within the radius still left), never by visiting the whole
// product.
#include <cstdint>
#include <vector>

#include <Eigen/Core>

namespace nxr::selection {

/** the product elements (codes c_0 + n_0 (c_1 + n_1 (...)), ascending) within `radius` of the centre: `factorDistances[i]` [n_i] the distance on factor i from
 *  the centre's element of that factor (+inf where it does not reach), `scales[i]` > 0. std::invalid_argument for no factor, sizes that disagree, a scale not
 *  above 0, a radius below 0 or not finite. */
std::vector<std::int64_t> within_product_distance(const std::vector<Eigen::VectorXd>& factorDistances, const std::vector<double>& scales, double radius);

}  // namespace nxr::selection
