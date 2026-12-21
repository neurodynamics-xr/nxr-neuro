#include "nxr/geometry/lattice_sheets.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "nxr/geometry/lattice.h"
#include "nxr/geometry/lattice_pointwise.h"

namespace nxr::geometry::lattice_sheets {

namespace ls = lattice_spectrum;
namespace lp = lattice_pointwise;

namespace {
[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument("lattice sheets: " + why); }

// where a step of `distance` along the normal from voxel v lands, in voxel indices: the normal is a direction in the lattice's axes, in length units
std::vector<double> displaced(const std::array<std::vector<double>, 3>& normal, const Counts& counts, const Spacing& spacing, double distance) {
  const std::size_t n = static_cast<std::size_t>(ls::voxels(counts));
  std::vector<double> points(3 * n);
  std::size_t at = 0;
  for (std::int64_t i = 0; i < counts[0]; ++i)
    for (std::int64_t j = 0; j < counts[1]; ++j)
      for (std::int64_t k = 0; k < counts[2]; ++k, ++at) {
        points[3 * at] = static_cast<double>(i) + distance * normal[0][at] / spacing[0];
        points[3 * at + 1] = static_cast<double>(j) + distance * normal[1][at] / spacing[1];
        points[3 * at + 2] = static_cast<double>(k) + distance * normal[2][at] / spacing[2];
      }
  return points;
}
}  // namespace

std::vector<double> clip(const std::vector<double>& values, double level) {
  std::vector<double> out(values);
  for (double& v : out) v = std::min(v, level);
  return out;
}

SheetPosition sheetPosition(const std::vector<double>& even, const std::array<std::vector<double>, 3>& odd, const std::vector<double>& noise_gain, std::int64_t levels, const Counts& counts,
                            const Spacing& spacing, const SheetPositionOptions& o) {
  const std::int64_t n = ls::voxels(counts);
  const std::size_t N = static_cast<std::size_t>(n), L = static_cast<std::size_t>(levels);
  if (levels < 1 || even.size() != N * L || noise_gain.size() != L) refuse("an even part of " + std::to_string(n) + " voxels and " + std::to_string(levels) + " levels and a noise gain a level");
  for (const auto& a : odd)
    if (a.size() != N * L) refuse("three odd parts the size of the even part");
  if (!(o.noise_sigma >= 0) || !(o.noise_multiple >= 0) || !(o.regularisation > 0) || !(o.structure_sigma > 0) || !(o.suppression_step > 0) || !(o.energy_tie_break >= 0))
    refuse("noise_sigma and noise_multiple at least 0, regularisation, structure_sigma and suppression_step above 0");
  SheetPosition out;
  out.congruency.assign(N, 0.0);
  out.score.assign(N, 0.0);
  out.position.assign(N, 0);
  std::array<std::vector<double>, 6> tensor;
  for (auto& t : tensor) t.assign(N, 0.0);
  std::vector<double> dark(N, 0.0), amplitude(N, 0.0);
  for (std::size_t v = 0; v < N; ++v)
    for (std::size_t l = 0; l < L; ++l) {
      const std::size_t at = v * L + l;
      const double r0 = odd[0][at], r1 = odd[1][at], r2 = odd[2][at], f = even[at];
      const double mag = std::sqrt(r0 * r0 + r1 * r1 + r2 * r2);
      amplitude[v] += std::sqrt(f * f + mag * mag);
      dark[v] += std::max(-f - mag - o.noise_multiple * o.noise_sigma * noise_gain[l], 0.0);
      tensor[0][v] += r0 * r0;
      tensor[1][v] += r1 * r1;
      tensor[2][v] += r2 * r2;
      tensor[3][v] += r0 * r1;
      tensor[4][v] += r0 * r2;
      tensor[5][v] += r1 * r2;
    }
  double most = 0;
  for (std::size_t v = 0; v < N; ++v) {
    out.congruency[v] = dark[v] / (amplitude[v] + o.regularisation);
    most = std::max(most, dark[v]);
  }
  for (std::size_t v = 0; v < N; ++v) out.score[v] = out.congruency[v] + o.energy_tie_break * dark[v] / std::max(most, 1e-12);
  // the structure tensor smoothed by a Gaussian: the heat shape at t = sigma^2 / 2 read at the lattice's own frequency radius, a bank of the shared library
  const ls::BankMember smoothing{"heat", {{"t", 0.5 * o.structure_sigma * o.structure_sigma}}, 1.0};
  for (auto& t : tensor) t = ls::readBank(ls::forward(t, counts), counts, spacing, counts, {smoothing}, 0).values[0];
  const lp::SymmetricEigen eigen = lp::symmetricEigen(tensor, n);
  for (std::size_t a = 0; a < 3; ++a) {
    out.normal[a].resize(N);
    for (std::size_t v = 0; v < N; ++v) out.normal[a][v] = eigen.direction[3 * v + a];
  }
  const std::vector<double> ahead = lattice::sample(out.score, counts, displaced(out.normal, counts, spacing, o.suppression_step), lattice::Interpolation::trilinear, lattice::Outside::border, 0.0),
                            behind = lattice::sample(out.score, counts, displaced(out.normal, counts, spacing, -o.suppression_step), lattice::Interpolation::trilinear, lattice::Outside::border, 0.0);
  for (std::size_t v = 0; v < N; ++v)
    out.position[v] = (out.congruency[v] > o.congruency_threshold && out.score[v] > 0 && out.score[v] >= ahead[v] && out.score[v] >= behind[v]) ? 1 : 0;
  return out;
}

std::vector<double> sheetWidth(const std::vector<std::int32_t>& position, const std::array<std::vector<double>, 3>& normal, const std::vector<double>& largest, const std::vector<double>& lowpass,
                               const Counts& counts, const Spacing& spacing, const SheetWidthOptions& o) {
  const std::size_t N = static_cast<std::size_t>(ls::voxels(counts));
  if (position.size() != N || largest.size() != N || lowpass.size() != N) refuse("a position, a largest eigenvalue and a low-passed volume of " + std::to_string(N) + " voxels");
  for (const auto& a : normal)
    if (a.size() != N) refuse("three normal components of " + std::to_string(N) + " voxels");
  if (!(o.reference_sigma > 0) || !(o.blur_sigma >= 0) || !(o.probe_distance > 0) || !(o.minimum_contrast > 0) || o.lookup_points < 2) refuse("reference_sigma, probe_distance and minimum_contrast above 0, blur_sigma at least 0, at least two lookup points");
  const double s = std::sqrt(o.reference_sigma * o.reference_sigma + o.blur_sigma * o.blur_sigma);
  std::vector<double> widths(static_cast<std::size_t>(o.lookup_points)), mass(static_cast<std::size_t>(o.lookup_points));
  for (std::int64_t i = 0; i < o.lookup_points; ++i) {
    const double w = 2 * s * static_cast<double>(i) / static_cast<double>(o.lookup_points - 1);
    widths[static_cast<std::size_t>(i)] = w;
    mass[static_cast<std::size_t>(i)] = w / (s * s) * std::exp(-w * w / (8 * s * s)) / (s * std::sqrt(2 * 3.14159265358979323846));
  }
  const std::vector<double> ahead = lattice::sample(lowpass, counts, displaced(normal, counts, spacing, o.probe_distance), lattice::Interpolation::trilinear, lattice::Outside::border, 0.0),
                            behind = lattice::sample(lowpass, counts, displaced(normal, counts, spacing, -o.probe_distance), lattice::Interpolation::trilinear, lattice::Outside::border, 0.0);
  std::vector<double> out(N, std::numeric_limits<double>::quiet_NaN());
  for (std::size_t v = 0; v < N; ++v) {
    if (!position[v]) continue;
    const double contrast = std::max(0.5 * (ahead[v] + behind[v]) * (1 - o.outside_ratio), o.minimum_contrast);
    const double x = std::max(largest[v], 0.0) / contrast;
    if (x <= mass.front()) out[v] = widths.front();
    else if (x >= mass.back()) out[v] = widths.back();
    else {
      const std::size_t hi = static_cast<std::size_t>(std::upper_bound(mass.begin(), mass.end(), x) - mass.begin());
      const double t = (x - mass[hi - 1]) / (mass[hi] - mass[hi - 1]);
      out[v] = widths[hi - 1] + t * (widths[hi] - widths[hi - 1]);
    }
  }
  return out;
}

}  // namespace nxr::geometry::lattice_sheets
