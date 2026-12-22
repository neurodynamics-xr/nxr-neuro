#pragma once
// nxr::meeg — the sensor space's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): arrays and stated parameters in, arrays out, as the library
// entry's signature declares.
//   L-M23 inionFromLandmarks   the inion from the nasion and the two preauricular points on a scalp (montage.h, inionFromLandmarks)
//   L-M23 tenFivePositions     the 345 positions of the 10-05 system on a closed scalp (montage.h, tenFive)

namespace nxr::meeg {
/** bind this toolbox's implementations into the operations library (once; again does nothing) */
void bindSensorImplementations();
}  // namespace nxr::meeg
