#pragma once
// nxr::spectral — the signal processing toolbox's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): arrays and stated parameters in, arrays
// out, as the library entry's signature declares.
//   L-M13 gain   a shape of the gain library (shapes.h) at each value of a coordinate field on a line (the eigenvalues): the diagonal operator on that line
namespace nxr::spectral {

/** bind this toolbox's implementations into the operations library (once; again does nothing) */
void bindSignalImplementations();

}  // namespace nxr::spectral
