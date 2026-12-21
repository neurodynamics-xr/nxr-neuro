#pragma once
// nxr::geometry — the exterior calculus toolbox's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): arrays and stated parameters in, arrays out,
// as the library entry's signature declares.
//   L-M06 assembleDECOperators   the DEC complex of a surface (its intrinsic Delaunay triangulation, or the surface itself): its faces and edges, and d0, d1, the
//                                Hodge stars, the inverse of the star of rank 1, the cotangent Laplacian (the stiffness d0^T star1 d0) and the bending operator
//                                (bendingOperator: the stiffness star0^-1 the stiffness), each a CSR matrix
//   L-E09 conductionOnLattice    the conduction of a current dipole on a lattice, its conductivity mixed from a list of inside fractions (or cut cells of a list of
//                                surfaces): the potential, the source density and every current; the solve as its answer
//   L-H04 calculusOfTetrahedra   the derivatives and metrics of a tetrahedral mesh, each a CSR matrix
//   productFieldOfParts          a field on M x M read from its parts (draws, right draws, weights), for the toolboxes above that read one
#include <string>

#include "nxr/core/operation.h"
#include "nxr/exterior_calculus/product_fields.h"

namespace nxr::geometry {
/** a field on M x M a role holds as its parts ("role/draws", "role/right_draws", "role/weights"): std::invalid_argument when it is not held as its draws */
product::ProductField productFieldOfParts(const operators::OperationArrays& reads, const std::string& role);

/** bind this toolbox's implementations into the operations library (once; again does nothing) */
void bindExteriorCalculusImplementations();

}  // namespace nxr::geometry
