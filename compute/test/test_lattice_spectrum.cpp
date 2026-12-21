// nxr::geometry::lattice_spectrum: the Fourier transform of a field on a lattice (L-B01 on a lattice's axes), synthetic fields only.
//   forward is the DFT sum (checked at bins against the sum written out); inverse(forward(x)) = x on even and odd axes; the radius is |k| of the bins' signed frequencies;
//   a band-limited field read at a finer lattice through embed + inverse equals the field itself at the finer points (to rounding); refusals.
#include "check.h"
#include "nxr/geometry/lattice_spectrum.h"

#include <algorithm>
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

void the_positions_are_the_signed_frequencies_and_their_length_is_the_radius() {
  const ls::Counts n{4, 6, 5};
  const ls::Spacing d{0.5, 2.0, 1.0};
  const auto positions = ls::frequencyPositions(n, d);
  const auto radius = ls::frequencyRadius(n, d);
  const std::int64_t h = n[2] / 2 + 1;
  CHECK_EQ(static_cast<std::int64_t>(positions.size()), 3 * ls::bins(n));
  const std::size_t at = static_cast<std::size_t>((1 * n[1] + 5) * h + 2);   // index (1, 5, 2): 0.5, -1/12, 0.4
  CHECK(std::abs(positions[3 * at] - 0.5) < 1e-14 && std::abs(positions[3 * at + 1] + 1.0 / 12) < 1e-14 && std::abs(positions[3 * at + 2] - 0.4) < 1e-14);
  for (std::size_t b = 0; b < radius.size(); ++b)
    CHECK(std::abs(std::sqrt(positions[3 * b] * positions[3 * b] + positions[3 * b + 1] * positions[3 * b + 1] + positions[3 * b + 2] * positions[3 * b + 2]) - radius[b]) < 1e-14);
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
// A BANK ON THE LATTICE: a plane wave of known frequency read through members of the shared gain library
void a_bank_reads_a_plane_wave() {
  const ls::Counts n{16, 12, 10};
  const ls::Spacing h{0.5, 0.5, 0.5};
  const int mx = 3, my = 2, mz = 1;   // the wave's bin
  const double kx = mx / (n[0] * h[0]), ky = my / (n[1] * h[1]), kz = mz / (n[2] * h[2]), k = std::sqrt(kx * kx + ky * ky + kz * kz);
  auto phase = [&](double i, double j, double l) { return 2 * kPi * (kx * i * h[0] + ky * j * h[1] + kz * l * h[2]); };
  std::vector<double> x(static_cast<std::size_t>(ls::voxels(n)));
  for (int i = 0; i < n[0]; ++i)
    for (int j = 0; j < n[1]; ++j)
      for (int l = 0; l < n[2]; ++l) x[static_cast<std::size_t>((i * n[1] + j) * n[2] + l)] = std::cos(phase(i, j, l));
  const auto spectrum = ls::forward(x, n);
  // order 1: a log-Gabor centred at the wave's wavenumber has gain 1 there; even part the wave, the odd parts -(k_a / |k|) sin
  const ls::BankMember band{"log_gabor", {{"centre", k}, {"kappa", 0.55}}, 1.0};
  const auto one = ls::readBank(spectrum, n, h, n, {band}, 1);
  CHECK_EQ(one.components, 4);
  CHECK_EQ(one.levels, 1);
  double worst = 0;
  const double dir[3] = {kx / k, ky / k, kz / k};
  for (int i = 0; i < n[0]; ++i)
    for (int j = 0; j < n[1]; ++j)
      for (int l = 0; l < n[2]; ++l) {
        const std::size_t v = static_cast<std::size_t>((i * n[1] + j) * n[2] + l);
        worst = std::max(worst, std::abs(one.values[0][v] - std::cos(phase(i, j, l))));
        for (int a = 0; a < 3; ++a) worst = std::max(worst, std::abs(one.values[static_cast<std::size_t>(1 + a)][v] + dir[a] * std::sin(phase(i, j, l))));
      }
  CHECK(worst < 1e-12);
  // order 2: the Riesz transform twice of a band: -(k_a k_b / k^2) G cos
  const ls::BankMember hat{"mexhat_scale", {{"t", 0.5 / (4 * kPi * kPi * k * k)}}, 2.0};   // G = 2 t lambda e^(-t lambda); t lambda = 1/2 at the wave: G = e^(-1/2)
  const auto two = ls::readBank(spectrum, n, h, n, {hat}, 2);
  CHECK_EQ(two.components, 6);
  const double G = 2.0 * 0.5 * std::exp(-0.5);
  const int pa[6] = {0, 1, 2, 0, 0, 1}, pb[6] = {0, 1, 2, 1, 2, 2};
  worst = 0;
  for (int i = 0; i < n[0]; ++i)
    for (int j = 0; j < n[1]; ++j)
      for (int l = 0; l < n[2]; ++l) {
        const std::size_t v = static_cast<std::size_t>((i * n[1] + j) * n[2] + l);
        for (int c = 0; c < 6; ++c) worst = std::max(worst, std::abs(two.values[static_cast<std::size_t>(c)][v] + dir[pa[c]] * dir[pb[c]] * G * std::cos(phase(i, j, l))));
      }
  CHECK(worst < 1e-12);
  // two levels at once, read at a lattice twice as fine: the level is the fastest index
  const ls::Counts fine{32, 24, 20};
  const ls::BankMember off{"log_gabor", {{"centre", 2 * k}, {"kappa", 0.55}}, 1.0};
  const auto both = ls::readBank(spectrum, n, h, fine, {band, off}, 0);
  CHECK_EQ(static_cast<std::int64_t>(both.values[0].size()), 2 * ls::voxels(fine));
  worst = 0;
  const double g_off = std::exp(-std::pow(std::log(0.5), 2) / (2 * std::pow(std::log(0.55), 2)));
  for (int i = 0; i < fine[0]; ++i)
    for (int j = 0; j < fine[1]; ++j)
      for (int l = 0; l < fine[2]; ++l) {
        const std::size_t v = static_cast<std::size_t>((i * fine[1] + j) * fine[2] + l);
        const double w = std::cos(phase(0.5 * i, 0.5 * j, 0.5 * l));
        worst = std::max({worst, std::abs(both.values[0][v * 2] - w), std::abs(both.values[0][v * 2 + 1] - g_off * w)});
      }
  CHECK(worst < 1e-12);
  // the noise factor of a constant gain is that gain; a band's is below its peak
  CHECK(std::abs(ls::bandGain({"gaussian", {{"centre", 0.0}, {"sd", 1e9}}, 3.0}, n, h) - 3.0) < 1e-9);
  CHECK(both.band_gain[0] > 0 && both.band_gain[0] < 1);
}

void bank_refusals() {
  auto refused = [](auto&& fn) { try { fn(); } catch (const std::invalid_argument&) { return true; } return false; };
  const ls::Counts n{4, 4, 4};
  const std::vector<ls::cd> spectrum(static_cast<std::size_t>(ls::bins(n)));
  const ls::Spacing h{1, 1, 1};
  CHECK(refused([&] { ls::readBank(spectrum, n, h, n, {}, 0); }));
  CHECK(refused([&] { ls::readBank(spectrum, n, h, n, {{"log_gabor", {{"centre", 0.2}, {"kappa", 0.55}}, 1.0}}, 3); }));
  CHECK(refused([&] { ls::readBank(spectrum, n, h, n, {{"quadrature", {}, 1.0}}, 0); }));
  CHECK(refused([&] { ls::readBank(spectrum, n, h, n, {{"gabor_packet", {}, 1.0}}, 0); }));
  CHECK(refused([&] { ls::readBank(spectrum, n, h, n, {{"log_gabor", {{"centre", 0.2}, {"kappa", 1.5}}, 1.0}}, 0); }));
  CHECK(refused([&] { ls::readBank(spectrum, n, h, n, {{"log_gabor", {{"centre", 0.2}}, 1.0}}, 0); }));
}

// the gain on the spectrum: on a plane wave f = cos(2 pi k.x) each named factor has its closed form
void a_gain_acts_on_a_plane_wave() {
  const ls::Counts n{16, 12, 10};
  const ls::Spacing h{0.5, 1.0, 2.0};
  const std::array<double, 3> k{3.0 / (16 * 0.5), -2.0 / (12 * 1.0), 1.0 / (10 * 2.0)};   // a bin's frequency, cycles per length
  const double kk = std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);
  std::vector<double> f(static_cast<std::size_t>(ls::voxels(n))), s(f.size());
  for (std::int64_t i = 0; i < n[0]; ++i)
    for (std::int64_t j = 0; j < n[1]; ++j)
      for (std::int64_t l = 0; l < n[2]; ++l) {
        const double phase = 2 * M_PI * (k[0] * i * h[0] + k[1] * j * h[1] + k[2] * l * h[2]);
        f[static_cast<std::size_t>((i * n[1] + j) * n[2] + l)] = std::cos(phase);
        s[static_cast<std::size_t>((i * n[1] + j) * n[2] + l)] = std::sin(phase);
      }
  const auto spectrum = ls::forward(f, n);
  auto through = [&](const std::vector<ls::GainFactor>& factors) { return ls::inverse(ls::applyGain(spectrum, n, h, factors), n); };
  auto worst = [&](const std::vector<double>& got, const std::vector<double>& want, double scale) {
    double w = 0;
    for (std::size_t v = 0; v < got.size(); ++v) w = std::max(w, std::abs(got[v] - scale * want[v]));
    return w;
  };
  ls::GainFactor derivative{"derivative"}, riesz{"riesz"}, laplacian{"inverse_laplacian"}, box{"box"}, power{"power"}, stored{"stored"}, shape{"shape"};
  derivative.axis = 0;
  riesz.axis = 1;
  box.width = h;
  power.exponent = -2;
  stored.gain.assign(spectrum.size(), ls::cd(2, 0));
  shape.member = {"gaussian", {{"centre", 0.0}, {"sd", 1e9}}, 3.0};
  CHECK(worst(through({derivative}), s, -2 * M_PI * k[0]) < 1e-10);   // d/dx cos = -2 pi k_x sin
  CHECK(worst(through({riesz}), s, -k[1] / kk) < 1e-10);              // i k_y / |k| on cos: -(k_y / |k|) sin
  CHECK(worst(through({laplacian}), f, 1 / ((2 * M_PI * kk) * (2 * M_PI * kk))) < 1e-12);
  CHECK(worst(through({power}), f, 1 / (kk * kk)) < 1e-10);
  const auto sinc = [](double x) { return std::sin(M_PI * x) / (M_PI * x); };
  CHECK(worst(through({box}), f, sinc(k[0] * h[0]) * sinc(k[1] * h[1]) * sinc(k[2] * h[2])) < 1e-12);
  CHECK(worst(through({stored, shape}), f, 6) < 1e-9);                // factors multiply
  auto refused = [](auto&& fn) { try { fn(); } catch (const std::invalid_argument&) { return true; } return false; };
  CHECK(refused([&] { ls::applyGain(spectrum, n, h, {}); }));
  CHECK(refused([&] { ls::applyGain(spectrum, n, h, {ls::GainFactor{"twist"}}); }));
  ls::GainFactor short_gain{"stored"};
  short_gain.gain.assign(3, ls::cd(1, 0));
  CHECK(refused([&] { ls::applyGain(spectrum, n, h, {short_gain}); }));
}
}  // namespace

int main() {
  forward_is_the_dft_sum();
  inverse_returns_the_field_on_even_and_odd_axes();
  the_radius_is_the_length_of_the_signed_frequency();
  the_positions_are_the_signed_frequencies_and_their_length_is_the_radius();
  a_band_limited_field_is_read_at_finer_points();
  refusals();
  a_bank_reads_a_plane_wave();
  bank_refusals();
  a_gain_acts_on_a_plane_wave();
  return nxrtest::finish("test_lattice_spectrum");
}
