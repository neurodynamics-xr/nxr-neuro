#include "nxr/geometry/lattice_spectrum.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "nxr/signal/fourier.h"
#include "nxr/signal/shapes.h"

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

std::vector<double> frequencyPositions(const Counts& counts, const Spacing& spacing) {
  const auto kx = frequencyAxes(counts, spacing, 0), ky = frequencyAxes(counts, spacing, 1), kz = frequencyAxes(counts, spacing, 2);
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(3 * bins(counts)));
  for (const double x : kx)
    for (const double y : ky)
      for (const double z : kz) out.insert(out.end(), {x, y, z});
  return out;
}

namespace {
namespace sh = nxr::spectral::shapes;

// the member's gain at the radii (cycles per length): the shape's own coordinate decides whether it is read at |k| or at lambda = (2 pi |k|)^2
std::vector<double> gainAt(const BankMember& m, const std::vector<double>& radius) {
  const sh::Shape& shape = sh::shape(m.shape);
  if (shape.complex || shape.joint) throw std::invalid_argument("lattice bank: the shape '" + m.shape + "' is " + (shape.joint ? "a function of two coordinates" : "complex") + ": a real shape of one coordinate is read on a lattice");
  const bool lambda = shape.coordinate == "lambda";
  if (!lambda && shape.coordinate != "wavenumber" && shape.coordinate != "any")
    throw std::invalid_argument("lattice bank: the shape '" + m.shape + "' is a function of " + shape.coordinate + ", not of a wavenumber or an eigenvalue of the Laplacian");
  if (!(m.multiplier == m.multiplier) || std::isinf(m.multiplier)) throw std::invalid_argument("lattice bank: the multiplier is finite");
  Eigen::VectorXd x(static_cast<Eigen::Index>(radius.size()));
  for (std::size_t i = 0; i < radius.size(); ++i) x(static_cast<Eigen::Index>(i)) = lambda ? (2 * M_PI * radius[i]) * (2 * M_PI * radius[i]) : radius[i];
  const Eigen::VectorXcd g = sh::gain(m.shape, x, m.parameters);
  std::vector<double> out(radius.size());
  for (std::size_t i = 0; i < radius.size(); ++i) out[i] = m.multiplier * g(static_cast<Eigen::Index>(i)).real();
  return out;
}
}  // namespace

double bandGain(const BankMember& member, const Counts& counts, const Spacing& spacing) {
  check(counts, "lattice bank");
  const auto kx = frequencyAxes(counts, spacing, 0), ky = frequencyAxes(counts, spacing, 1);
  std::vector<double> kz(static_cast<std::size_t>(counts[2]));   // every frequency of the third axis, not the half: the mean is over the whole lattice
  for (std::int64_t i = 0; i < counts[2]; ++i) {
    const std::int64_t s = i < (counts[2] + 1) / 2 ? i : i - counts[2];
    kz[static_cast<std::size_t>(i)] = static_cast<double>(s) / (static_cast<double>(counts[2]) * spacing[2]);
  }
  std::vector<double> radius;
  radius.reserve(static_cast<std::size_t>(voxels(counts)));
  for (const double x : kx)
    for (const double y : ky)
      for (const double z : kz) radius.push_back(std::sqrt(x * x + y * y + z * z));
  const std::vector<double> g = gainAt(member, radius);
  double sum = 0;
  for (const double v : g) sum += v * v;
  return std::sqrt(sum / static_cast<double>(g.size()));
}

BankReading readBank(const std::vector<cd>& spectrum, const Counts& counts, const Spacing& spacing, const Counts& read, const std::vector<BankMember>& members, int riesz_order) {
  check(counts, "lattice bank");
  if (members.empty()) throw std::invalid_argument("lattice bank: a bank has at least one member");
  if (riesz_order < 0 || riesz_order > 2) throw std::invalid_argument("lattice bank: the Riesz order is 0, 1 or 2, not " + std::to_string(riesz_order));
  for (int a = 0; a < 3; ++a)
    if (!(spacing[static_cast<std::size_t>(a)] > 0)) throw std::invalid_argument("lattice bank: the spacing of axis " + std::to_string(a) + " is above 0");
  const std::vector<cd> embedded = embed(spectrum, counts, read);
  Spacing fine{};
  for (std::size_t a = 0; a < 3; ++a) fine[a] = spacing[a] * static_cast<double>(counts[a]) / static_cast<double>(read[a]);   // the finer lattice's step
  const auto kx = frequencyAxes(read, fine, 0), ky = frequencyAxes(read, fine, 1), kz = frequencyAxes(read, fine, 2);
  const std::size_t n = embedded.size(), nv = static_cast<std::size_t>(voxels(read)), L = members.size();
  std::vector<double> radius(n);
  std::vector<std::array<double, 3>> axes(n);
  {
    std::size_t at = 0;
    for (const double x : kx)
      for (const double y : ky)
        for (const double z : kz) { axes[at] = {x, y, z}; radius[at++] = std::sqrt(x * x + y * y + z * z); }
  }
  BankReading out;
  out.read = read;
  out.levels = static_cast<int>(L);
  out.components = riesz_order == 0 ? 1 : riesz_order == 1 ? 4 : 6;
  out.values.assign(static_cast<std::size_t>(out.components), std::vector<double>(nv * L, 0.0));
  const std::array<std::array<int, 2>, 6> pairs{{{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}}};
  std::vector<cd> work(n);
  for (std::size_t l = 0; l < L; ++l) {
    const std::vector<double> g = gainAt(members[l], radius);
    out.band_gain.push_back(bandGain(members[l], counts, spacing));
    for (int c = 0; c < out.components; ++c) {
      for (std::size_t i = 0; i < n; ++i) {
        cd gain(g[i], 0);
        if (riesz_order == 1 && c > 0) gain = radius[i] > 0 ? cd(0, axes[i][static_cast<std::size_t>(c - 1)] / radius[i]) * g[i] : cd(0, 0);
        if (riesz_order == 2) gain = radius[i] > 0 ? cd(-axes[i][static_cast<std::size_t>(pairs[static_cast<std::size_t>(c)][0])] * axes[i][static_cast<std::size_t>(pairs[static_cast<std::size_t>(c)][1])] / (radius[i] * radius[i]) * g[i], 0) : cd(0, 0);
        work[i] = embedded[i] * gain;
      }
      const std::vector<double> y = inverse(work, read);
      auto& dest = out.values[static_cast<std::size_t>(c)];
      for (std::size_t v = 0; v < nv; ++v) dest[v * L + l] = y[v];
    }
  }
  return out;
}

std::vector<cd> applyGain(const std::vector<cd>& spectrum, const Counts& counts, const Spacing& spacing, const std::vector<GainFactor>& factors) {
  check(counts, "lattice gain");
  const std::size_t n = static_cast<std::size_t>(bins(counts));
  if (spectrum.size() != n) throw std::invalid_argument("lattice gain: the spectrum has " + std::to_string(spectrum.size()) + " bins, the lattice's half spectrum " + std::to_string(n));
  if (factors.empty()) throw std::invalid_argument("lattice gain: a gain has at least one factor");
  for (int a = 0; a < 3; ++a)
    if (!(spacing[static_cast<std::size_t>(a)] > 0)) throw std::invalid_argument("lattice gain: the spacing of axis " + std::to_string(a) + " is above 0");
  const auto kx = frequencyAxes(counts, spacing, 0), ky = frequencyAxes(counts, spacing, 1), kz = frequencyAxes(counts, spacing, 2);
  std::vector<std::array<double, 3>> k(n);
  std::vector<double> radius(n);
  {
    std::size_t at = 0;
    for (const double x : kx)
      for (const double y : ky)
        for (const double z : kz) { k[at] = {x, y, z}; radius[at++] = std::sqrt(x * x + y * y + z * z); }
  }
  std::vector<cd> out(spectrum);
  const auto sinc = [](double x) { return x == 0 ? 1.0 : std::sin(M_PI * x) / (M_PI * x); };
  for (const auto& f : factors) {
    if ((f.kind == "riesz" || f.kind == "derivative") && (f.axis < 0 || f.axis > 2)) throw std::invalid_argument("lattice gain: the axis of a " + f.kind + " factor is 0, 1 or 2");
    if (f.kind == "shape") {
      const std::vector<double> g = gainAt(f.member, radius);
      for (std::size_t i = 0; i < n; ++i) out[i] *= g[i];
    } else if (f.kind == "riesz") {
      for (std::size_t i = 0; i < n; ++i) out[i] *= radius[i] > 0 ? cd(0, k[i][static_cast<std::size_t>(f.axis)] / radius[i]) : cd(0, 0);
    } else if (f.kind == "derivative") {
      for (std::size_t i = 0; i < n; ++i) out[i] *= cd(0, 2 * M_PI * k[i][static_cast<std::size_t>(f.axis)]);
    } else if (f.kind == "inverse_laplacian") {
      for (std::size_t i = 0; i < n; ++i) out[i] *= radius[i] > 0 ? 1 / ((2 * M_PI * radius[i]) * (2 * M_PI * radius[i])) : 0.0;
    } else if (f.kind == "box") {
      for (int a = 0; a < 3; ++a)
        if (!(f.width[static_cast<std::size_t>(a)] >= 0)) throw std::invalid_argument("lattice gain: a box's widths are at least 0");
      for (std::size_t i = 0; i < n; ++i) out[i] *= sinc(k[i][0] * f.width[0]) * sinc(k[i][1] * f.width[1]) * sinc(k[i][2] * f.width[2]);
    } else if (f.kind == "power") {
      if (!std::isfinite(f.exponent)) throw std::invalid_argument("lattice gain: a power's exponent is finite");
      for (std::size_t i = 0; i < n; ++i) out[i] *= radius[i] > 0 ? std::pow(radius[i], f.exponent) : (f.exponent > 0 ? 0.0 : f.exponent == 0 ? 1.0 : 0.0);
    } else if (f.kind == "stored") {
      if (f.gain.size() != n) throw std::invalid_argument("lattice gain: a stored gain has " + std::to_string(f.gain.size()) + " values, the half spectrum " + std::to_string(n) + " bins");
      for (std::size_t i = 0; i < n; ++i) out[i] *= f.gain[i];
    } else {
      throw std::invalid_argument("lattice gain: no factor '" + f.kind + "' (shape, riesz, derivative, inverse_laplacian, box, power, stored)");
    }
  }
  return out;
}

}  // namespace nxr::geometry::lattice_spectrum
