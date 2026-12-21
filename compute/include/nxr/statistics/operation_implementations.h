#pragma once
// nxr::statistics — the statistics toolbox's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): arrays and stated parameters in, arrays out,
// as the library entry's signature declares.
//   L-C04 noise_field   a field of values from a stated seed and distribution (seeded_values.h) on any manifold's cells of a stated rank, one value a cell
//         delta_field   a field that is one amplitude at one stated cell of a rank and 0 elsewhere
namespace nxr::statistics {

/** bind this toolbox's implementations into the operations library (once; again does nothing) */
void bindStatisticsImplementations();

}  // namespace nxr::statistics
