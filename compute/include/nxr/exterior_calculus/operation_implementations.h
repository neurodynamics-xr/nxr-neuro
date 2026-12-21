#pragma once
// nxr::geometry — the exterior calculus toolbox's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): arrays and stated parameters in, arrays out,
// as the library entry's signature declares.
//   L-M06 assembleDECOperators   the DEC complex of a surface (its intrinsic Delaunay triangulation, or the surface itself): its faces and edges, and d0, d1, the
//                                Hodge stars, the inverse of the star of rank 1, the cotangent Laplacian (the stiffness d0^T star1 d0) and the bending operator
//                                (bendingOperator: the stiffness star0^-1 the stiffness), each a CSR matrix
namespace nxr::geometry {

/** bind this toolbox's implementations into the operations library (once; again does nothing) */
void bindExteriorCalculusImplementations();

}  // namespace nxr::geometry
