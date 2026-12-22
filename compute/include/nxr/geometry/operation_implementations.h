#pragma once
// nxr::geometry — the geometry toolbox's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): each takes arrays and the stated parameters and
// gives arrays, as its library entry's signature declares; the session's dispatch turns its objects into arrays and back. No object, no store here.
//   L-M26 triangulated_lattice      a triangulated lattice in coordinates u v, its vertices placed by three formulas of u v
//   L-M27 icosahedral_subdivision   the icosahedral subdivision of the unit sphere, its vertices placed by three formulas of x y z
//   both also give the surface's Betti numbers and, on the sphere, the round sphere it is when it is one (a record of the surface)
//   L-B01 forward, inverse           the Fourier transform of a field on a lattice: its half spectrum on the lattice's frequencies, and back
namespace nxr::geometry {

/** bind this toolbox's implementations into the operations library (once; again does nothing) */
void bindGeometryImplementations();
/** lane route-inputs (surface_operation_implementations.cpp): the white and pial surfaces' steps, in millimetres read from each surface's frame unit:
 *  L-M36 regrowPial, L-M29 keepFromCrossing and crossingFaces, L-ME22 facingGapOfSurface (once; again does nothing) */
void bindSurfaceImplementations();
/** lane route-inputs-2 (homology_operation_implementations.cpp): L-ME19 bettiOfManifold and bettiOfMaskAbove (once; again does nothing) */
void bindHomologyImplementations();
/** lane route-inputs-2 (volume_operation_implementations.cpp): L-M28 registerVolumeAffine (once; again does nothing) */
void bindVolumeImplementations();

}  // namespace nxr::geometry
