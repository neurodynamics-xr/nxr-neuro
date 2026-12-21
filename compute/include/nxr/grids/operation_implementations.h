#pragma once
// nxr::grid — the grids and selections toolbox's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): arrays and stated parameters in, arrays out, as the
// library entry's signature declares.
//   L-M15 expandByLabelling   a value for each cell from the code of the part it lies in (levels.h, expandByCode)

namespace nxr::grid {
/** bind this toolbox's implementations into the operations library (once; again does nothing) */
void bindGridImplementations();
}  // namespace nxr::grid
