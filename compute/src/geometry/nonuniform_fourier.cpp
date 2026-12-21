#include "nxr/geometry/nonuniform_fourier.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "nxr/core/parallel.h"
#include "nxr/geometry/lattice_spectrum.h"

namespace nxr::geometry::nonuniform_fourier {

namespace ls = nxr::geometry::lattice_spectrum;

namespace {
constexpr double kPi = 3.14159265358979323846;

void check(const Plan& p) {
  for (int a = 0; a < 3; ++a) {
    if (p.counts[static_cast<std::size_t>(a)] < 1) throw std::invalid_argument("nonuniform Fourier: the lattice has no points along axis " + std::to_string(a));
    if (!(p.spacing[static_cast<std::size_t>(a)] > 0)) throw std::invalid_argument("nonuniform Fourier: the spacing of axis " + std::to_string(a) + " is above 0");
  }
  if (!(p.oversampling >= 1)) throw std::invalid_argument("nonuniform Fourier: the oversampling is at least 1");
  if (!(p.width > 0)) throw std::invalid_argument("nonuniform Fourier: the Gaussian's width is above 0");
  if (p.support < 1 || p.support % 2 == 0 || p.support > 31) throw std::invalid_argument("nonuniform Fourier: the Gaussian's support is an odd count of points, at most 31");
}

int threads_of(const Plan& p) { return p.threads > 0 ? core::resolveThreads(p.threads) : core::processThreads(); }

struct Fine {
  Counts m{};
  Triple step{}, sigma{};
};
Fine fine_of(const Plan& p) {
  Fine f;
  f.m = fineCounts(p);
  for (std::size_t a = 0; a < 3; ++a) {
    f.step[a] = static_cast<double>(p.counts[a]) * p.spacing[a] / static_cast<double>(f.m[a]);
    f.sigma[a] = p.width * f.step[a];
  }
  return f;
}

// the finer lattice's index of each of the lattice's bins along an axis (the same signed frequency)
std::vector<std::int64_t> bin_index(std::int64_t n, std::int64_t m, bool half) {
  std::vector<std::int64_t> out(static_cast<std::size_t>(half ? n / 2 + 1 : n));
  for (std::size_t i = 0; i < out.size(); ++i) {
    const std::int64_t s = half || static_cast<std::int64_t>(i) < (n + 1) / 2 ? static_cast<std::int64_t>(i) : static_cast<std::int64_t>(i) - n;
    out[i] = ((s % m) + m) % m;
  }
  return out;
}

std::vector<double> gaussian_transform(std::int64_t n, double spacing, double sigma, bool half) {
  std::vector<double> out(static_cast<std::size_t>(half ? n / 2 + 1 : n));
  for (std::size_t i = 0; i < out.size(); ++i) {
    const std::int64_t s = half || static_cast<std::int64_t>(i) < (n + 1) / 2 ? static_cast<std::int64_t>(i) : static_cast<std::int64_t>(i) - n;
    const double k = static_cast<double>(s) / (static_cast<double>(n) * spacing);
    out[i] = std::sqrt(2 * kPi) * sigma * std::exp(-2 * kPi * kPi * sigma * sigma * k * k);
  }
  return out;
}

struct Axis {
  std::int64_t index[32];
  double weight[32];
};
inline void axis_of(double position, double origin, const Fine& f, std::size_t a, int support, double width, Axis& out) {
  const double u = (position - origin) / f.step[a];
  const double c = std::nearbyint(u);
  const std::int64_t m = f.m[a];
  const int half = support / 2;
  for (int t = 0; t < support; ++t) {
    const double at = c + static_cast<double>(t - half);
    const double d = (at - u) / width;
    out.weight[t] = std::exp(-0.5 * d * d);
    std::int64_t i = static_cast<std::int64_t>(at) % m;
    if (i < 0) i += m;
    out.index[t] = i;
  }
}
}  // namespace

std::int64_t smoothCount(double n) {
  auto m = static_cast<std::int64_t>(std::ceil(n - 1e-9));
  if (m < 1) m = 1;
  for (;; ++m) {
    std::int64_t r = m;
    for (const std::int64_t q : {2, 3, 5})
      while (r % q == 0) r /= q;
    if (r == 1) return m;
  }
}

Counts fineCounts(const Plan& p) {
  check(p);
  Counts m{};
  for (std::size_t a = 0; a < 3; ++a) m[a] = smoothCount(p.oversampling * static_cast<double>(p.counts[a]));
  return m;
}

std::int64_t workingBytes(const Plan& p, int components) {
  const Counts m = fineCounts(p);
  return static_cast<std::int64_t>(components) * m[0] * m[1] * m[2] * 8 + m[0] * m[1] * (m[2] / 2 + 1) * 16;
}

std::vector<std::vector<cd>> spectrum(const Plan& p, const std::vector<double>& points, const std::vector<double>& weights, int components) {
  check(p);
  if (components < 1) throw std::invalid_argument("nonuniform Fourier: a measure has at least one component");
  if (points.size() % 3 != 0) throw std::invalid_argument("nonuniform Fourier: the points are [P x 3]");
  const std::size_t P = points.size() / 3, C = static_cast<std::size_t>(components);
  if (weights.size() != P * C) throw std::invalid_argument("nonuniform Fourier: " + std::to_string(weights.size()) + " weights for " + std::to_string(P) + " points of " + std::to_string(C) + " components");
  const Fine f = fine_of(p);
  const std::size_t M1 = static_cast<std::size_t>(f.m[1]), M2 = static_cast<std::size_t>(f.m[2]);
  const std::size_t plane = M1 * M2;
  std::vector<std::vector<double>> grid(C, std::vector<double>(static_cast<std::size_t>(f.m[0]) * plane, 0.0));
  const int W = p.support;
  // spreading, a slab of the first axis a worker: each worker visits every point and adds only into its own planes, in the points' order
  core::forRanges(f.m[0], threads_of(p), [&](std::int64_t begin, std::int64_t end) {
    Axis ax, ay, az;
    double row[32];
    for (std::size_t q = 0; q < P; ++q) {
      axis_of(points[3 * q], p.origin[0], f, 0, W, p.width, ax);
      bool touches = false;
      for (int t = 0; t < W && !touches; ++t) touches = ax.index[t] >= begin && ax.index[t] < end;
      if (!touches) continue;
      axis_of(points[3 * q + 1], p.origin[1], f, 1, W, p.width, ay);
      axis_of(points[3 * q + 2], p.origin[2], f, 2, W, p.width, az);
      for (int t = 0; t < W; ++t) {
        if (ax.index[t] < begin || ax.index[t] >= end) continue;
        const std::size_t base0 = static_cast<std::size_t>(ax.index[t]) * plane;
        for (int u = 0; u < W; ++u) {
          const double wxy = ax.weight[t] * ay.weight[u];
          for (int v = 0; v < W; ++v) row[v] = wxy * az.weight[v];
          const std::size_t base1 = base0 + static_cast<std::size_t>(ay.index[u]) * M2;
          for (std::size_t c = 0; c < C; ++c) {
            const double q_c = weights[q * C + c];
            double* g = grid[c].data() + base1;
            for (int v = 0; v < W; ++v) g[az.index[v]] += q_c * row[v];
          }
        }
      }
    }
  });
  const auto ix = bin_index(p.counts[0], f.m[0], false), iy = bin_index(p.counts[1], f.m[1], false), iz = bin_index(p.counts[2], f.m[2], true);
  const auto gx = gaussian_transform(p.counts[0], p.spacing[0], f.sigma[0], false), gy = gaussian_transform(p.counts[1], p.spacing[1], f.sigma[1], false),
             gz = gaussian_transform(p.counts[2], p.spacing[2], f.sigma[2], true);
  const double cell = f.step[0] * f.step[1] * f.step[2];
  const std::size_t hz = M2 / 2 + 1, nz = iz.size();
  std::vector<std::vector<cd>> out(C, std::vector<cd>(static_cast<std::size_t>(ls::bins(p.counts))));
  for (std::size_t c = 0; c < C; ++c) {
    const std::vector<cd> big = ls::forward(grid[c], f.m);
    std::vector<double>().swap(grid[c]);
    std::size_t at = 0;
    for (std::size_t i = 0; i < ix.size(); ++i)
      for (std::size_t j = 0; j < iy.size(); ++j) {
        const std::size_t row0 = (static_cast<std::size_t>(ix[i]) * M1 + static_cast<std::size_t>(iy[j])) * hz;
        const double gxy = gx[i] * gy[j];
        for (std::size_t k = 0; k < nz; ++k) out[c][at++] = big[row0 + static_cast<std::size_t>(iz[k])] * (cell / (gxy * gz[k]));
      }
  }
  return out;
}

std::vector<double> read(const Plan& p, const std::vector<cd>& spectrum_values, const std::vector<double>& points) {
  check(p);
  if (static_cast<std::int64_t>(spectrum_values.size()) != ls::bins(p.counts))
    throw std::invalid_argument("nonuniform Fourier: " + std::to_string(spectrum_values.size()) + " bins for a lattice whose half spectrum has " + std::to_string(ls::bins(p.counts)));
  if (points.size() % 3 != 0) throw std::invalid_argument("nonuniform Fourier: the points are [P x 3]");
  const Fine f = fine_of(p);
  const std::size_t M1 = static_cast<std::size_t>(f.m[1]), M2 = static_cast<std::size_t>(f.m[2]), hz = M2 / 2 + 1;
  const auto ix = bin_index(p.counts[0], f.m[0], false), iy = bin_index(p.counts[1], f.m[1], false), iz = bin_index(p.counts[2], f.m[2], true);
  const auto gx = gaussian_transform(p.counts[0], p.spacing[0], f.sigma[0], false), gy = gaussian_transform(p.counts[1], p.spacing[1], f.sigma[1], false),
             gz = gaussian_transform(p.counts[2], p.spacing[2], f.sigma[2], true);
  std::vector<double> grid;
  {
    std::vector<cd> big(static_cast<std::size_t>(f.m[0]) * M1 * hz, cd(0, 0));
    std::size_t at = 0;
    for (std::size_t i = 0; i < ix.size(); ++i)
      for (std::size_t j = 0; j < iy.size(); ++j) {
        const std::size_t row0 = (static_cast<std::size_t>(ix[i]) * M1 + static_cast<std::size_t>(iy[j])) * hz;
        const double gxy = gx[i] * gy[j];
        for (std::size_t k = 0; k < iz.size(); ++k) big[row0 + static_cast<std::size_t>(iz[k])] = spectrum_values[at++] / (gxy * gz[k]);
      }
    grid = ls::inverse(big, f.m);   // (1 / prod M) sum_k; the Gaussian's sum below gives 1 / prod f: together 1 / prod L
  }
  const std::size_t P = points.size() / 3;
  std::vector<double> out(P, 0.0);
  const int W = p.support;
  const std::size_t plane = M1 * M2;
  core::forRanges(static_cast<std::int64_t>(P), threads_of(p), [&](std::int64_t begin, std::int64_t end) {
    Axis ax, ay, az;
    for (auto q = static_cast<std::size_t>(begin); q < static_cast<std::size_t>(end); ++q) {
      axis_of(points[3 * q], p.origin[0], f, 0, W, p.width, ax);
      axis_of(points[3 * q + 1], p.origin[1], f, 1, W, p.width, ay);
      axis_of(points[3 * q + 2], p.origin[2], f, 2, W, p.width, az);
      double sum = 0;
      for (int t = 0; t < W; ++t) {
        const std::size_t base0 = static_cast<std::size_t>(ax.index[t]) * plane;
        double sx = 0;
        for (int u = 0; u < W; ++u) {
          const double* g = grid.data() + base0 + static_cast<std::size_t>(ay.index[u]) * M2;
          double sy = 0;
          for (int v = 0; v < W; ++v) sy += g[az.index[v]] * az.weight[v];
          sx += sy * ay.weight[u];
        }
        sum += sx * ax.weight[t];
      }
      out[q] = sum;
    }
  });
  return out;
}

}  // namespace nxr::geometry::nonuniform_fourier
