#include "nxr/geometry/lattice_spectrum.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "nxr/signal/fourier.h"

namespace nxr::geometry::lattice_spectrum {

namespace sp = nxr::spectral;

namespace {
void check(const Counts& counts, const char* who) {
  for (const auto n : counts)
    if (n < 1) throw std::invalid_argument(std::string(who) + ": a lattice of " + std::to_string(counts[0]) + " x " + std::to_string(counts[1]) + " x " + std::to_string(counts[2]) + " has an axis with no points");
}
}  // namespace

std::int64_t bins(const Counts& c) { return c[0] * c[1] * (c[2] / 2 + 1); }
std::int64_t voxels(const Counts& c) { return c[0] * c[1] * c[2]; }

std::vector<cd> forward(const std::vector<double>& values, const Counts& counts) {
  check(counts, "lattice spectrum");
  if (static_cast<std::int64_t>(values.size()) != voxels(counts))
    throw std::invalid_argument("lattice spectrum: " + std::to_string(values.size()) + " values on a lattice of " + std::to_string(voxels(counts)) + " voxels");
  const sp::Shape real{static_cast<std::size_t>(counts[0]), static_cast<std::size_t>(counts[1]), static_cast<std::size_t>(counts[2])};
  const sp::Shape half{real[0], real[1], real[2] / 2 + 1};
  std::vector<cd> out(static_cast<std::size_t>(bins(counts)));
  sp::r2c(values.data(), out.data(), real, 2);
  sp::c2c(out.data(), out.data(), half, 1, true);
  sp::c2c(out.data(), out.data(), half, 0, true);
  return out;
}

std::vector<double> inverse(const std::vector<cd>& spectrum, const Counts& counts) {
  check(counts, "lattice spectrum");
  if (static_cast<std::int64_t>(spectrum.size()) != bins(counts))
    throw std::invalid_argument("lattice spectrum: " + std::to_string(spectrum.size()) + " bins for a lattice whose half spectrum has " + std::to_string(bins(counts)));
  const sp::Shape real{static_cast<std::size_t>(counts[0]), static_cast<std::size_t>(counts[1]), static_cast<std::size_t>(counts[2])};
  const sp::Shape half{real[0], real[1], real[2] / 2 + 1};
  std::vector<cd> work(spectrum);
  sp::c2c(work.data(), work.data(), half, 0, false);
  sp::c2c(work.data(), work.data(), half, 1, false);
  std::vector<double> out(static_cast<std::size_t>(voxels(counts)));
  sp::c2r(work.data(), out.data(), real, 2);
  return out;
}

namespace {
// where a source frequency index of an axis of n points lands on an axis of m >= n points, and with what weight: an index in the positive half keeps its frequency, one in
// the negative half its (negative) frequency; an even axis' Nyquist index stands for +n/2 and -n/2 at once (half a bin each) when the axis grows
struct Place { std::int64_t at; double weight; std::int64_t second; double second_weight; };
Place place(std::int64_t index, std::int64_t n, std::int64_t m) {
  if (m == n) return {index, 1.0, -1, 0.0};
  if (n % 2 == 0 && index == n / 2) return {n / 2, 0.5, m - n / 2, 0.5};
  const std::int64_t signed_index = index < (n + 1) / 2 ? index : index - n;
  return {signed_index >= 0 ? signed_index : signed_index + m, 1.0, -1, 0.0};
}
}  // namespace

std::vector<cd> embed(const std::vector<cd>& spectrum, const Counts& counts, const Counts& read) {
  check(counts, "lattice spectrum");
  for (int a = 0; a < 3; ++a)
    if (read[static_cast<std::size_t>(a)] < counts[static_cast<std::size_t>(a)])
      throw std::invalid_argument("lattice spectrum: a finer lattice has at least the source's points on every axis (axis " + std::to_string(a) + ": " + std::to_string(read[static_cast<std::size_t>(a)]) +
                                  " against " + std::to_string(counts[static_cast<std::size_t>(a)]) + ")");
  if (static_cast<std::int64_t>(spectrum.size()) != bins(counts))
    throw std::invalid_argument("lattice spectrum: " + std::to_string(spectrum.size()) + " bins for a lattice whose half spectrum has " + std::to_string(bins(counts)));
  std::vector<cd> out(static_cast<std::size_t>(bins(read)), cd(0, 0));
  const double scale = static_cast<double>(voxels(read)) / static_cast<double>(voxels(counts));
  const std::int64_t h = counts[2] / 2 + 1, hr = read[2] / 2 + 1;
  for (std::int64_t i = 0; i < counts[0]; ++i) {
    const Place pi = place(i, counts[0], read[0]);
    for (std::int64_t j = 0; j < counts[1]; ++j) {
      const Place pj = place(j, counts[1], read[1]);
      for (std::int64_t k = 0; k < h; ++k) {
        const cd value = spectrum[static_cast<std::size_t>((i * counts[1] + j) * h + k)] * scale;
        double wk = 1.0;
        std::int64_t at_k = k;
        if (read[2] != counts[2] && counts[2] % 2 == 0 && k == counts[2] / 2) wk = 0.5;   // the last axis' Nyquist: its partner is the conjugate in the half layout
        for (const auto& [ii, wi] : {std::pair{pi.at, pi.weight}, std::pair{pi.second, pi.second_weight}}) {
          if (ii < 0) continue;
          for (const auto& [jj, wj] : {std::pair{pj.at, pj.weight}, std::pair{pj.second, pj.second_weight}}) {
            if (jj < 0) continue;
            out[static_cast<std::size_t>((ii * read[1] + jj) * hr + at_k)] += value * (wi * wj * wk);
          }
        }
      }
    }
  }
  return out;
}

std::vector<double> frequencyAxes(const Counts& counts, const Spacing& spacing, int axis) {
  check(counts, "lattice spectrum");
  if (axis < 0 || axis > 2) throw std::invalid_argument("lattice spectrum: an axis is 0, 1 or 2");
  const auto a = static_cast<std::size_t>(axis);
  if (!(spacing[a] > 0)) throw std::invalid_argument("lattice spectrum: the spacing of axis " + std::to_string(axis) + " is above 0");
  const std::int64_t n = counts[a];
  std::vector<double> out(static_cast<std::size_t>(axis == 2 ? n / 2 + 1 : n));
  for (std::size_t i = 0; i < out.size(); ++i) {
    const std::int64_t s = axis == 2 || static_cast<std::int64_t>(i) < (n + 1) / 2 ? static_cast<std::int64_t>(i) : static_cast<std::int64_t>(i) - n;
    out[i] = static_cast<double>(s) / (static_cast<double>(n) * spacing[a]);
  }
  return out;
}

std::vector<double> frequencyRadius(const Counts& counts, const Spacing& spacing) {
  const auto kx = frequencyAxes(counts, spacing, 0), ky = frequencyAxes(counts, spacing, 1), kz = frequencyAxes(counts, spacing, 2);
  std::vector<double> out(static_cast<std::size_t>(bins(counts)));
  std::size_t at = 0;
  for (const double x : kx)
    for (const double y : ky)
      for (const double z : kz) out[at++] = std::sqrt(x * x + y * y + z * z);
  return out;
}

}  // namespace nxr::geometry::lattice_spectrum
