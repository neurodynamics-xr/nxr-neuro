#pragma once
// nxr::geometry (the anatomy toolbox) — the structural connectome's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): arrays and the stated
// parameters in, arrays out, as the library entries' signatures declare. Each wraps the function of nxr/anatomy/connectome.h; nothing here is a second implementation.
//   L-ME11 fiberEnds, withinGate, smoothMemberships, partitionCounts, endConnectome, connectionWeights, pruneBelow, largestComponent
//   L-M19  nearestVertices, registrationMatch, carryEnds
// Sparse matrices are operators of three arrays (data, indices, indptr: CSR [to cells x from cells]); the ends of fibers are points; an index of a vertex is a labelling.

namespace nxr::geometry {
/** bind the anatomy toolbox's implementations into the operations library (once; again does nothing) */
void bindAnatomyImplementations();
}  // namespace nxr::geometry
