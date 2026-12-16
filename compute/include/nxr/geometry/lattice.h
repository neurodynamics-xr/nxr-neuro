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

/** the lattice's values read at every voxel of a target lattice: target voxel -> source voxel by `target_to_source`, a row-major [4 x 4] affine
 *  (the composed transitions); the target's values, row-major */
std::vector<double> resample(const std::vector<double>& values, std::array<std::int64_t, 3> counts, std::array<std::int64_t, 3> target_counts,
                             const std::array<double, 16>& target_to_source, Interpolation interpolation, Outside outside, double fill);

/** the head of a volume: every voxel that the dark voxels (values <= level x the volume's 99.9th percentile, a robust maximum) connected to the lattice's border cannot reach
 *  (6-connected); dark fluid enclosed by the head is part of it */
std::vector<bool> head(const std::vector<double>& values, std::array<std::int64_t, 3> counts, double level);

}  // namespace nxr::geometry::lattice
