// resampling_ratio, resampled_length, polyphase_filter and resample_polyphase (signal/filters_resample.h) on synthetic rows with known answers: the ratio and the
// length, the filter's unit gain at DC and its symmetry, a constant row kept constant, a slow sinusoid resampled onto the new sample times, a copy at ratio 1,
// and the refusals.
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "nxr/signal/filters_resample.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)
namespace filters = nxr::spectral::filters;

int main() {
  const double pi = std::acos(-1.0);
  EXPECT((filters::resampling_ratio(1000, 250) == std::pair<std::int64_t, std::int64_t>(1, 4)), "1000 Hz to 250 Hz: 1 / 4");
  EXPECT((filters::resampling_ratio(600, 40) == std::pair<std::int64_t, std::int64_t>(1, 15)), "600 Hz to 40 Hz: 1 / 15");
  EXPECT((filters::resampling_ratio(250, 1000) == std::pair<std::int64_t, std::int64_t>(4, 1)), "250 Hz to 1000 Hz: 4 / 1");
  EXPECT(filters::resampled_length(1000, 2, 5) == 400 && filters::resampled_length(1000, 1, 4) == 250, "lengths: 1000 x 2 / 5 = 400, 1000 / 4 = 250");

  const Eigen::VectorXd h = filters::polyphase_filter(2, 5);
  EXPECT(h.size() == 101, "2 / 5: 2 x 10 x 5 + 1 = 101 taps");
  EXPECT(std::abs(h.sum() - 1.0) < 1e-14, "unit gain at DC (the taps sum to 1)");
  double asymmetry = 0;
  for (Eigen::Index i = 0; i < h.size(); ++i) asymmetry = std::max(asymmetry, std::abs(h(i) - h(h.size() - 1 - i)));
  EXPECT(asymmetry < 1e-15, "linear phase: symmetric taps");

  // a constant and a slow sinusoid, 1000 Hz to 400 Hz: away from the ends (the filter's half length in output samples) the result is the signal at the new times
  const std::int64_t n = 4000, up = 2, down = 5, n_out = filters::resampled_length(n, up, down), edge = 30;
  std::vector<double> constant(n, 3.0), sine(n), out(n_out);
  for (std::int64_t t = 0; t < n; ++t) sine[t] = std::sin(2 * pi * 7.0 * t / 1000.0);
  filters::resample_polyphase(constant.data(), n, up, down, h, out.data(), n_out);
  double constant_error = 0;
  for (std::int64_t k = edge; k < n_out - edge; ++k) constant_error = std::max(constant_error, std::abs(out[k] - 3.0));
  std::cout << "    constant: largest error away from the ends " << constant_error << "\n";
  EXPECT(constant_error < 5e-3, "a constant stays constant away from the ends (to the filter's stopband)");
  filters::resample_polyphase(sine.data(), n, up, down, h, out.data(), n_out);
  double sine_error = 0;
  for (std::int64_t k = edge; k < n_out - edge; ++k) sine_error = std::max(sine_error, std::abs(out[k] - std::sin(2 * pi * 7.0 * k / 400.0)));
  std::cout << "    7 Hz sinusoid, 1000 Hz to 400 Hz: largest error away from the ends " << sine_error << "\n";
  EXPECT(sine_error < 5e-3, "a 7 Hz sinusoid lands on the new sample times (passband)");

  std::vector<double> copy(5), row = {1, 2, 3, 4, 5};
  filters::resample_polyphase(row.data(), 5, 3, 3, Eigen::VectorXd(), copy.data(), 5);
  EXPECT(copy == row, "a ratio of 1 copies the row");
  auto refused = [](auto f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; };
  EXPECT(refused([] { filters::polyphase_filter(0, 2); }) && refused([&] { filters::resample_polyphase(row.data(), 5, 1, 2, Eigen::VectorXd(), copy.data(), 3); }),
         "refused: a factor below 1, an empty filter");

  if (failures) { std::cout << failures << " FAILED\n"; return 1; }
  std::cout << "test_filters_resample: ok\n";
  return 0;
}
