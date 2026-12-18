#pragma once
// nxr::geometry::lattice_sheets: THE SHEET DETECTOR's two stages on a lattice, written on the reads of a bank (lattice_spectrum.h) and its pointwise steps (lattice_pointwise.h):
// where a thin dark sheet (CSF between two folds of grey matter, a sulcus' gap) lies, and how wide it is. Nothing here filters: every filter is a bank of the shared gain library read at the
// lattice's frequency radius; this file holds the cell-wise formulas and the two spectral smoothings that are themselves banks (a Gaussian gain, the heat shape).
//
//   clip(values, level)                         min(values, level), L-P02: a bright tissue's contrast above the grey-matter level is removed before the bank reads
//   sheetPosition(even, odd, noise_gain, ...)   PHASE CONGRUENCY of the monogenic reads over the bank's levels and the ridge of it across the sheet:
//        o_s = |R_s|, A_s = sqrt(f_s^2 + o_s^2) (the monogenic amplitude), D_s = max(-f_s - o_s - T_s, 0) the DARK-EVEN ENERGY beyond the noise (a dark sheet has f_s < 0 and a small o_s there),
//        T_s = noise_multiple x noise_sigma x noise_gain_s (the factor white noise of unit variance is scaled by at level s: bandGain over the SOURCE lattice's frequencies),
//        congruency = sum_s D_s / (sum_s A_s + regularisation)  (0 to 1);
//        the sheet's NORMAL is the largest eigenvector of the structure tensor sum_s R_s R_s^T smoothed by a Gaussian of `structure_sigma` (a bank: the heat shape at t = sigma^2 / 2 on the
//        lattice's frequency radius); the score is congruency + energy_tie_break x (sum_s D_s) / max(sum_s D_s); the POSITION is the ridge: a voxel whose congruency exceeds
//        `congruency_threshold` and whose score is not below its score at +- `suppression_step` along the normal (read by trilinear interpolation, the border read at its nearest voxel)
//   sheetWidth(position, normal, largest, lowpass, ...)   the width at each position from the MASS of the sheet at one fixed scale: the Hessian's largest eigenvalue l (of a Gaussian of
//        the reference width, dark sheet: positive) over the contrast dI, which is the low-passed volume read `probe_distance` either side along the normal, half their sum, times
//        (1 - outside_ratio) (the sheet's own tissue over the tissue around it), at least `minimum_contrast`; the width is where
//        w / s^2 exp(-w^2 / (8 s^2)) / (s sqrt(2 pi)) = l / dI with s^2 = reference_sigma^2 + blur_sigma^2 (the profile of the mass of a box of width w seen through blurs, increasing on [0, 2 s]),
//        found on `lookup_points` points of [0, 2 s] by linear interpolation and clamped at its ends. NaN off the position.
//
// Layout: values are voxel arrays, row-major, the last axis fastest. Cost: sheetPosition O(N L) cell-wise, plus seven transforms for the structure tensor's smoothing; sheetWidth O(N).
#include <array>
#include <cstdint>
#include <vector>

#include "nxr/geometry/lattice_spectrum.h"

namespace nxr::geometry::lattice_sheets {

using Counts = lattice_spectrum::Counts;
using Spacing = lattice_spectrum::Spacing;

std::vector<double> clip(const std::vector<double>& values, double level);

struct SheetPositionOptions {
  double noise_sigma = 0, noise_multiple = 0, regularisation = 0, energy_tie_break = 0, structure_sigma = 0, suppression_step = 0, congruency_threshold = 0;
};
struct SheetPosition {
  std::vector<double> congruency, score;
  std::vector<std::int32_t> position;                 // 1 on the ridge, 0 elsewhere
  std::array<std::vector<double>, 3> normal;          // the unit normal at every voxel, the first non-zero component positive
};
/** even and odd[a] are [voxels x levels] (a bank's order-1 read at `counts` points with `spacing`); `noise_gain` one number a level */
SheetPosition sheetPosition(const std::vector<double>& even, const std::array<std::vector<double>, 3>& odd, const std::vector<double>& noise_gain, std::int64_t levels, const Counts& counts,
                            const Spacing& spacing, const SheetPositionOptions& options);

struct SheetWidthOptions {
  double reference_sigma = 0, blur_sigma = 0, outside_ratio = 0, probe_distance = 0, minimum_contrast = 0;
  std::int64_t lookup_points = 0;
};
std::vector<double> sheetWidth(const std::vector<std::int32_t>& position, const std::array<std::vector<double>, 3>& normal, const std::vector<double>& largest, const std::vector<double>& lowpass,
                               const Counts& counts, const Spacing& spacing, const SheetWidthOptions& options);

}  // namespace nxr::geometry::lattice_sheets
