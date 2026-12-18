#pragma once
// nxr::geometry::lattice_pointwise: the pointwise steps of the readings of a lattice's banks (lattice_spectrum.h), each independent at every voxel (one dispatch over all voxels and levels
// on a device; here one parallel-friendly pass, no loop over anything but voxels): the eigen-decomposition of a symmetric 3 x 3 field, the argmax over a bank's levels (a reduction
// over the level axis, refined between levels), and the monogenic signal of a bank's even and odd parts (nxr::spectral::amplitude, phase and orientation of riesz.h: the same functions
// the cortex uses, here on a lattice's voxels).
//
// Layout: values are [voxels x levels] row-major, the level fastest (a BankReading's component).
//
//   symmetricEigen(h, voxels)                    h: six components (xx, yy, zz, xy, xz, yz) each [voxels]; the eigenvalues largest, middle, smallest (descending) and the unit
//                                                eigenvector of the largest (row-major [voxels x 3], sign made so that its first non-zero component is positive: an axis, not an arrow)
//   argmaxLevels(score, voxels, level_values, logarithmic)   the best score over the levels, the level index and the level value refined by a parabola through the best score and its
//                                                neighbours (on the logarithm of the values when `logarithmic`; the shift is limited to half a step; the ends are not refined)
//   monogenic(even, odd, voxels, levels)         amplitude sqrt(f^2 + |R|^2), phase atan2(|R|, f) in [0, pi] (pi where a dark sheet's even part is most negative), and the
//                                                orientation R / |R| (three components, NaN where |R| = 0), every one [voxels x levels]
#include <array>
#include <cstdint>
#include <vector>

namespace nxr::geometry::lattice_pointwise {

struct SymmetricEigen {
  std::vector<double> largest, middle, smallest;
  std::vector<double> direction;   // [voxels x 3]
};
SymmetricEigen symmetricEigen(const std::array<std::vector<double>, 6>& components, std::int64_t voxels);

struct LevelArgmax {
  std::vector<double> best, level;
  std::vector<std::int32_t> index;
};
LevelArgmax argmaxLevels(const std::vector<double>& score, std::int64_t voxels, const std::vector<double>& level_values, bool logarithmic);

struct Monogenic {
  std::vector<double> amplitude, phase;
  std::array<std::vector<double>, 3> orientation;
};
Monogenic monogenic(const std::vector<double>& even, const std::array<std::vector<double>, 3>& odd, std::int64_t voxels, std::int64_t levels);

}  // namespace nxr::geometry::lattice_pointwise
