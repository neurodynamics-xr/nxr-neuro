#pragma once
// The heat method's complex (nxr/geometry/heat_distance.h; L-ME13) of a placed VOLUME COMPLEX (nxr/exterior_calculus/volume_complex.h; L-M43, L-M44): its
// d0, its metric and the gradient on its top cells. Here, in the volume complex's toolbox, because the metric is its stars (L-H01) or Whitney masses (L-H04).
#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/geometry/heat_distance.h"

namespace nxr::geometry::heat_distance {

/** a placed complex of rank 2 (triangles) or 3 (tetrahedra and prisms, alone or together), with the metric named. Rank 3: the stars of
 *  volume::diagonalStars (circumcentric) or volume::whitneyMass (whitney); rank 2: the circumcentric stars, or the Whitney (Galerkin) mass with the cotangent
 *  stiffness (equal to Whitney's on triangles). The boundary's 0-cells: those of volume::boundaryFaces (rank 3), or of the edges with one face (rank 2).
 *  std::invalid_argument for another rank, a cell of another shape, or a circumcentric 0-form star that is not positive (a dual outside its cells). */
HeatComplex fromVolume(const volume::VolumeComplex& complex, Metric metric);

}  // namespace nxr::geometry::heat_distance
