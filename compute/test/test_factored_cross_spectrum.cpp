// a cross-spectrum held as its draws, read by region (signal/factored_cross_spectrum.h): a hand-computed value, Hermitian equal to its explicit right = left,
// weights, a region equal to that part of the whole read, refusals.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "nxr/signal/factored_cross_spectrum.h"

namespace {
int failures = 0;
#define EXPECT(c) do { if (!(c)) { std::printf("FAIL %s (%s:%d)\n", #c, __FILE__, __LINE__); ++failures; } } while (0)
template <class F> bool refused(F f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }
bool near(double a, double b) { return std::fabs(a - b) < 1e-12; }
}  // namespace

int main() {
  // two draws, one bin, two left cells, three right cells; interleaved (re, im)
  const std::vector<double> left = {1, 2, 3, -1,        // draw 0: cells 0, 1
                                    0, 1, 2, 0};        // draw 1
  const std::vector<double> right = {1, 0, 0, 1, 2, 2,  // draw 0: cells 0, 1, 2
                                     1, 1, 0, 0, 1, -1};  // draw 1
  const std::vector<double> weights = {2, 0.5};
  const std::vector<double> whole = nxr::signal::factored_cross_spectrum_cells(left, right, weights, 2, 1, 2, 3, 0, 6);
  // C(x=1, y=2) = 2 (3 - i) conj(2 + 2i) + 0.5 (2) conj(1 - i) = 2 (3 - i)(2 - 2i) + (1 + i) = 2 (6 - 6i - 2i + 2 i^2) + 1 + i = 2 (4 - 8i) + 1 + i = 9 - 15i
  EXPECT(near(whole[2 * (1 + 2 * 2)], 9) && near(whole[2 * (1 + 2 * 2) + 1], -15));
  // C(0, 0) = 2 (1 + 2i) conj(1) + 0.5 (i) conj(1 + i) = 2 + 4i + 0.5 i (1 - i) = 2 + 4i + 0.5 i + 0.5 = 2.5 + 4.5i
  EXPECT(near(whole[0], 2.5) && near(whole[1], 4.5));

  // a region is that part of the whole
  const std::vector<double> part = nxr::signal::factored_cross_spectrum_cells(left, right, weights, 2, 1, 2, 3, 2, 5);
  bool same = part.size() == 6;
  for (std::size_t i = 0; i < part.size(); ++i) same = same && part[i] == whole[4 + i];
  EXPECT(same);

  // Hermitian (no right draws) equals the explicit right = left; its diagonal is real and not negative; no weights equals weights of 1
  const std::vector<double> h = nxr::signal::factored_cross_spectrum_cells(left, {}, {}, 2, 1, 2, 2, 0, 4);
  const std::vector<double> e = nxr::signal::factored_cross_spectrum_cells(left, left, {1, 1}, 2, 1, 2, 2, 0, 4);
  EXPECT(h == e);
  EXPECT(near(h[2 * 0 + 1], 0) && h[0] >= 0 && near(h[2 * 3 + 1], 0) && h[2 * 3] >= 0);
  EXPECT(near(h[0], 1 + 4 + 0 + 1));   // |1 + 2i|^2 + |i|^2

  EXPECT(refused([&] { nxr::signal::factored_cross_spectrum_cells(left, right, weights, 2, 1, 2, 3, 0, 7); }));
  EXPECT(refused([&] { nxr::signal::factored_cross_spectrum_cells(left, right, {1}, 2, 1, 2, 3, 0, 6); }));
  EXPECT(refused([&] { nxr::signal::factored_cross_spectrum_cells(left, {}, {}, 2, 1, 2, 3, 0, 6); }));
  EXPECT(refused([&] { nxr::signal::factored_cross_spectrum_cells(left, right, weights, 3, 1, 2, 3, 0, 6); }));

  if (failures == 0) std::printf("OK test_factored_cross_spectrum\n");
  return failures == 0 ? 0 : 1;
}
