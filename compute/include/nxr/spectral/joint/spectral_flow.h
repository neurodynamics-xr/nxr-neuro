#pragma once
// nxr::spectral — THE FLOW OF A WEIGHTED CROSS-SPECTRUM in a surface's field coordinates (spec docs/specs/2026-11-24-sensor-flow.md). PURE MATHS: arrays in, arrays out;
// nothing here knows a file, a chunk or a subject.
//
//   (a chunk's transform with its overlap: spectral.rfft's options, on nxr::spectral::padReflect and rfft, fourier.h)
//   normaliseBySumOfSquaredGains   gains [members x points] divided at each point by the square root of the set's sum of squared gains there, so the squared gains sum to one
//                           wherever that sum is at least `floor` x its largest value (0 elsewhere: outside the set's support)
//   cosineSquaredPartition  an AMPLITUDE partition on a line given in a log2 chart: member b rises as sin² from centre b−1 to centre b and falls as cos² from centre b to b+1;
//                           the first member is 1 below its centre, the last 1 above its centre (the complement), so the gains sum to one at every point. A point at
//                           −infinity (a constant, mu 0) belongs to the first member
//   (the flow of a weighted cross-spectrum through these coordinates and its time cells: flow_readout.h, pairFlow and timeCellPairFlow)
#include <Eigen/Dense>
#include <cstdint>
#include <vector>

namespace nxr::spectral {

Eigen::MatrixXd normaliseBySumOfSquaredGains(const Eigen::MatrixXd& gains, double floor);
/** `log2Coordinate` [points] (−infinity allowed), `log2Centres` ascending [members] (at least 2). [members x points] */
Eigen::MatrixXd cosineSquaredPartition(const Eigen::VectorXd& log2Coordinate, const std::vector<double>& log2Centres);

}  // namespace nxr::spectral
