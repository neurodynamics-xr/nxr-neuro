// nxr::geometry::lattice_spectrum: the Fourier transform of a field on a lattice (L-B01 on a lattice's axes), synthetic fields only.
//   forward is the DFT sum (checked at bins against the sum written out); inverse(forward(x)) = x on even and odd axes; the radius is |k| of the bins' signed frequencies;
//   a band-limited field read at a finer lattice through embed + inverse equals the field itself at the finer points (to rounding); refusals.
#include "check.h"
#include "nxr/geometry/lattice_spectrum.h"

#include <cmath>
#include <random>

namespace ls = nxr::geometry::lattice_spectrum;
constexpr double kPi = 3.14159265358979323846;

namespace {
void forward_is_the_dft_sum() {
  const ls::Counts n{4, 5, 6};
  std::mt19937 rng(3);
  std::normal_distribution<double> g;
  std::vector<double> x(static_cast<std::size_t>(ls::voxels(n)));
  for (auto& v : x) v = g(rng);
  const auto X = ls::forward(x, n);
  CHECK_EQ(static_cast<std::int64_t>(X.size()), ls::bins(n));
  const std::int64_t h = n[2] / 2 + 1;
  double worst = 0;
  for (const auto& [a, b, c] : {std::array<int, 3>{0, 0, 0}, {1, 2, 3}, {3, 4, 1}, {2, 0, 3}}) {
    std::complex<double> sum(0, 0);
    for (int i = 0; i < n[0]; ++i)
      for (int j = 0; j < n[1]; ++j)
        for (int k = 0; k < n[2]; ++k) sum += x[static_cast<std::size_t>((i * n[1] + j) * n[2] + k)] * std::polar(1.0, -2 * kPi * (double(a * i) / n[0] + double(b * j) / n[1] + double(c * k) / n[2]));
    worst = std::max(worst, std::abs(sum - X[static_cast<std::size_t>((a * n[1] + b) * h + c)]));
  }
  CHECK(worst < 1e-12);
}

void inverse_returns_the_field_on_even_and_odd_axes() {
  for (const ls::Counts n : {ls::Counts{6, 8, 10}, ls::Counts{5, 7, 9}, ls::Counts{4, 5, 6}}) {
    std::mt19937 rng(5);
    std::normal_distribution<double> g;
    std::vector<double> x(static_cast<std::size_t>(ls::voxels(n)));
    for (auto& v : x) v = g(rng);
    const auto y = ls::inverse(ls::forward(x, n), n);
    double worst = 0;
    for (std::size_t i = 0; i < x.size(); ++i) worst = std::max(worst, std::abs(x[i] - y[i]));
    CHECK(worst < 1e-12);
  }
}

void the_radius_is_the_length_of_the_signed_frequency() {
  const ls::Counts n{4, 6, 5};
  const ls::Spacing d{0.5, 2.0, 1.0};
  const auto r = ls::frequencyRadius(n, d);
  const std::int64_t h = n[2] / 2 + 1;
  CHECK_EQ(static_cast<std::int64_t>(r.size()), ls::bins(n));
  CHECK(r[0] == 0.0);
  // index (1, 5, 2): frequencies 1/(4 * 0.5) = 0.5 along axis 0, -1/(6 * 2) along axis 1, 2/(5 * 1) along axis 2
  const double expected = std::sqrt(0.5 * 0.5 + (1.0 / 12) * (1.0 / 12) + 0.4 * 0.4);
  CHECK(std::abs(r[static_cast<std::size_t>((1 * n[1] + 5) * h + 2)] - expected) < 1e-14);
  const auto kx = ls::frequencyAxes(n, d, 0);
  CHECK(kx[0] == 0.0 && std::abs(kx[2] - (-2.0 / (4 * 0.5))) < 1e-14 && std::abs(kx[3] - (-1.0 / (4 * 0.5))) < 1e-14);   // an even axis: 0, 1, -2, -1
}

// a field of a few plane waves whose frequencies are inside the source lattice's band (and not at its Nyquist) read at a lattice twice as fine
void a_band_limited_field_is_read_at_finer_points() {
  const ls::Counts n{12, 10, 8}, fine{24, 20, 16};
  const auto f = [](double x, double y, double z) { return std::cos(2 * kPi * (2 * x / 12 + 1 * y / 10)) + 0.5 * std::sin(2 * kPi * (-3 * x / 12 + 2 * y / 10 + 1 * z / 8)) + 0.25; };
  std::vector<double> x(static_cast<std::size_t>(ls::voxels(n)));
  for (int i = 0; i < n[0]; ++i)
    for (int j = 0; j < n[1]; ++j)
      for (int k = 0; k < n[2]; ++k) x[static_cast<std::size_t>((i * n[1] + j) * n[2] + k)] = f(i, j, k);
  const auto read = ls::inverse(ls::embed(ls::forward(x, n), n, fine), fine);
  CHECK_EQ(static_cast<std::int64_t>(read.size()), ls::voxels(fine));
  double worst = 0;
  for (int i = 0; i < fine[0]; ++i)
    for (int j = 0; j < fine[1]; ++j)
      for (int k = 0; k < fine[2]; ++k) worst = std::max(worst, std::abs(read[static_cast<std::size_t>((i * fine[1] + j) * fine[2] + k)] - f(0.5 * i, 0.5 * j, 0.5 * k)));
  CHECK(worst < 1e-12);
  // the same count: the identity
  const auto same = ls::inverse(ls::embed(ls::forward(x, n), n, n), n);
  double w2 = 0;
  for (std::size_t i = 0; i < x.size(); ++i) w2 = std::max(w2, std::abs(same[i] - x[i]));
  CHECK(w2 < 1e-12);
}

void refusals() {
  auto refused = [](auto&& fn) { try { fn(); } catch (const std::invalid_argument&) { return true; } return false; };
  CHECK(refused([] { ls::forward({1.0, 2.0}, {2, 2, 2}); }));
  CHECK(refused([] { ls::inverse(std::vector<ls::cd>(3), {2, 2, 2}); }));
  CHECK(refused([] { ls::embed(std::vector<ls::cd>(ls::bins({4, 4, 4})), {4, 4, 4}, {4, 3, 4}); }));
  CHECK(refused([] { ls::forward({}, {0, 2, 2}); }));
  CHECK(refused([] { ls::frequencyAxes({2, 2, 2}, {1, 0, 1}, 1); }));
}
}  // namespace

int main() {
  forward_is_the_dft_sum();
  inverse_returns_the_field_on_even_and_odd_axes();
  the_radius_is_the_length_of_the_signed_frequency();
  a_band_limited_field_is_read_at_finer_points();
  refusals();
  return nxrtest::finish("test_lattice_spectrum");
}
