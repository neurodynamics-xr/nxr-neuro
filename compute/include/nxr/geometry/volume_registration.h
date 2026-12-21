// nxr::geometry::registerAffine: a volume registered affinely (12 parameters) to a template volume.
//
// The moving volume is read at the template's foreground points through the affine; the loss is 1 - the normalised cross-correlation; Adam on its
// analytic gradient over a coarse-to-fine series of levels (block means of `level` voxels). At the coarsest level every start of a search (a pitch
// about left-right and a rise above the centroids' offset) is solved and the best kept: a T1 that takes in the neck starts far off, and one start
// settles in a pitched optimum. The result maps template millimetres to the moving volume's millimetres (the template's point p is the moving
// volume's point A p), with the share of the template's brain that falls outside the moving volume's head (refused above `max_cut`).
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace nxr::geometry {

/** a volume: its values on a lattice (row-major, the last axis fastest) and its voxel -> millimetres affine (row-major [4 x 4]) */
struct Volume {
  std::vector<double> values;
  std::array<std::int64_t, 3> counts{};
  std::array<double, 16> voxel_to_mm{};
};

struct AffineOptions {
  std::vector<int> levels{4, 2, 1};              // block sizes, coarse to fine (voxels)
  std::vector<int> iterations{200, 100, 50};     // Adam steps at each level
  double learning_rate = 1e-2;                   // Adam's
  double foreground = 0.05;                      // the template's points read: values above this share of its maximum
  std::vector<double> start_pitches{-30, -15, 0, 15, 30};   // degrees about the left-right axis
  std::vector<double> start_rises{0, 20, 40};               // mm along the third axis above the centroids' offset
  double head_level = 0.05;                      // the moving volume's dark voxels for its head: at most this share of its 99.9th percentile
  double max_cut = 0.01;                         // refused above this share of the template's brain outside the moving volume's head
};

struct AffineResult {
  std::array<double, 16> template_to_moving{};   // mm -> mm, row-major [4 x 4]
  double loss = 0;                               // 1 - NCC at the finest level
  double start_pitch = 0, start_rise = 0;        // the start kept
  double cut_fraction = 0;
};

/** the registration; `template_brain` marks the template's brain voxels (on its lattice) for the cut share.
 *  Refused (std::invalid_argument naming cut_fraction) when more than `max_cut` of the brain falls outside the moving volume's head. */
AffineResult registerAffine(const Volume& moving, const Volume& templ, const std::vector<bool>& template_brain, const AffineOptions& options);

/** the loss and its gradient at 12 parameters (translation in units of 10 mm, rotations about x y z in radians, log-scales, shears xy xz yz),
 *  at one block size; the affine is taken about the template's centroid at the coarsest level of `options` */
struct LossGradient {
  double loss = 0;
  std::array<double, 12> gradient{};
};
LossGradient affineLossGradient(const Volume& moving, const Volume& templ, const std::array<double, 12>& parameters, int level, const AffineOptions& options);

}  // namespace nxr::geometry
