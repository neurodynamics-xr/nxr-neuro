// nxr::geometry::lattice: a field on a regular lattice (an image, a volume) read at points and resampled onto another lattice, and the head of a volume.
//
// A lattice's values are row-major, the last axis fastest (the store's C order, `import nifti`'s). Points are voxel indices of the lattice (index i is the
// centre of voxel i); a point in another coordinate system is brought to them by the transitions first (composed into one affine, then applied once).
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace nxr::geometry::lattice {

enum class Interpolation { trilinear, nearest };
// a point outside [0, n - 1] on an axis: `border` reads the nearest voxel of the lattice, `fill` gives the fill value
enum class Outside { border, fill };

/** the lattice's values read at points [m x 3] (voxel indices); m values */
std::vector<double> sample(const std::vector<double>& values, std::array<std::int64_t, 3> counts, const std::vector<double>& points,
                           Interpolation interpolation, Outside outside, double fill);

/** a lattice of `channels` values a voxel ([voxels x channels], the channels fastest) read at `count` points (voxel indices, [count x 3]) into out [count x
 *  channels]: the read `sample` makes, each point's corners and weights found once and applied to all its channels (each corner's channels are contiguous, so a
 *  point reads 8 runs of `channels` values). T is float or double: the values are read and written in their own precision, the weights in double. With T double
 *  and one channel the values equal `sample`'s exactly. */
template <typename T>
void sampleChannels(const T* values, std::array<std::int64_t, 3> counts, std::int64_t channels, const double* points, std::int64_t count,
                    Interpolation interpolation, Outside outside, double fill, T* out);

/** the lattice's values read at points in MILLIMETRES [m x 3]: each point is brought to voxel indices by the inverse of `voxel_to_mm`, a row-major [4 x 4] affine from a
 *  voxel index to millimetres (its last row 0 0 0 1, its linear part invertible), then read as `sample` does. Throws std::invalid_argument for a singular map. */
std::vector<double> sampleMillimetres(const std::vector<double>& values, std::array<std::int64_t, 3> counts, const std::array<double, 16>& voxel_to_mm,
                                      const std::vector<double>& points, Interpolation interpolation, Outside outside, double fill);

/** the values read at points in millimetres together with their GRADIENT in millimetres, [m x 3] (per unit of the values, along the millimetre axes x y z). Trilinear only:
 *  the gradient of the interpolant, the derivative on each axis taken in the cell the point lies in (at a voxel centre, the cell above it; on the last voxel, the cell below),
 *  carried to millimetres by the inverse transpose of the map's linear part. A point outside [0, n - 1] on an axis: `fill` gives the fill value and a zero gradient;
 *  `border` clamps that axis (the gradient along it is 0, the other axes' are the interpolant's). A lattice of one voxel on an axis has no change along it. */
struct ValuesAndGradient {
  std::vector<double> values;
  std::vector<double> gradient;   // [m x 3]
};
ValuesAndGradient sampleWithGradient(const std::vector<double>& values, std::array<std::int64_t, 3> counts, const std::array<double, 16>& voxel_to_mm,
                                     const std::vector<double>& points, Outside outside, double fill);

/** the lattice's values read at every voxel of a target lattice: target voxel -> source voxel by `target_to_source`, a row-major [4 x 4] affine
 *  (the composed transitions); the target's values, row-major */
std::vector<double> resample(const std::vector<double>& values, std::array<std::int64_t, 3> counts, std::array<std::int64_t, 3> target_counts,
                             const std::array<double, 16>& target_to_source, Interpolation interpolation, Outside outside, double fill);

/** the head of a volume: every voxel that the dark voxels (values <= level x the volume's 99.9th percentile, a robust maximum) connected to the lattice's border cannot reach
 *  (6-connected); dark fluid enclosed by the head is part of it */
std::vector<bool> head(const std::vector<double>& values, std::array<std::int64_t, 3> counts, double level);

}  // namespace nxr::geometry::lattice
