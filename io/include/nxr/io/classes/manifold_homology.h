// nxr-io — A STORED MANIFOLD'S BETTI NUMBERS (L-ME19, L-M30): its kept homology rows when it has them (no array is read), else found by compute's bettiOfTopology
// (nxr/geometry/homology.h) from the arrays its kind stores, each read whole once (a surface's faces, a tetrahedral mesh's volumes, a graph's edges, a surface of
// NAMED edges its edges and the boundary operator of cells 1 to 2; positions are never read). A product's numbers are its factors' multiplied (Kunneth, compute's).
// io reads the attributes and arrays and calls compute; the choice of method, the check that stored edges are the faces' own and the numbers are compute's.
#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "nxr/io/classes/classes.h"

namespace nxr::io::classes {

/** the manifold's Betti numbers by rank, or std::invalid_argument saying why not. `boundary`: the operator of cells 1 to 2 of a surface that names its edges (null otherwise) */
std::vector<std::int64_t> betti_of(const std::shared_ptr<Manifold>& manifold, const std::shared_ptr<Operator>& boundary = nullptr);
/** the same, nothing for a manifold no homology is claimed for (a surface whose edges an operator names, faces that repeat a vertex, a kind not covered) */
std::optional<std::vector<std::int64_t>> betti_if_found(const std::shared_ptr<Manifold>& manifold);
/** keep them as the manifold's homology rows (Manifold::keep_homology) when it has none and they are found; otherwise it is left as it is */
void keep_homology_if_found(const std::shared_ptr<Manifold>& manifold);

/** THE HOMOLOGY OF A MASK (L-ME19): `field`, one channel on a lattice volume; a voxel is in the mask when its value is above `threshold`. The values are read in slabs of
 *  the first axis (about four million at a time) and kept as one byte a voxel; compute's bettiOfVoxelMask (26-connected set, 6-connected complement) gives the numbers.
 *  std::invalid_argument with the reason. */
std::vector<std::int64_t> betti_of_mask(const std::shared_ptr<Field>& field, double threshold);

}  // namespace nxr::io::classes
