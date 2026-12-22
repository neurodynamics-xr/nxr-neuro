#pragma once
// nxr::meeg — the sensor space's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): arrays and stated parameters in, arrays out, as the library
// entry's signature declares.
//   L-M23 inionFromLandmarks   the inion from the nasion and the two preauricular points on a scalp (montage.h, inionFromLandmarks)
//   L-M23 tenFivePositions     the 345 positions of the 10-05 system on a closed scalp (montage.h, tenFive)

namespace nxr::meeg {
/** bind this toolbox's implementations into the operations library (once; again does nothing) */
void bindSensorImplementations();
/** lane route-inputs: L-S05 goodChannelsOfOneType, goodChannelsOfLabellings (the channels' good channels from their labellings read by their names) and
 *  montageSystems (the narrowest standard system of each montage point), bound once */
void bindSensorSelectionImplementations();
}  // namespace nxr::meeg
