// synthetic oscillations (signal/synthetic_oscillations.h): exact sines without noise, a block equal to the same samples of a longer read, noise of the stated size, refusals.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "nxr/signal/synthetic_oscillations.h"

namespace {
int failures = 0;
#define EXPECT(c) do { if (!(c)) { std::printf("FAIL %s (%s:%d)\n", #c, __FILE__, __LINE__); ++failures; } } while (0)
template <class F> bool refused(F f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }
}  // namespace

int main() {
  nxr::signal::SyntheticOscillations o;
  o.seed = 7;
  o.sampling_rate = 100;
  o.frequencies = {5, 12};
  o.amplitude = 2;
  const std::vector<double> phases = nxr::signal::synthetic_phases(o, 3);
  EXPECT(phases.size() == 6);
  for (double p : phases) EXPECT(p > 0 && p < 6.283185307179587);

  // without noise a channel is exactly the sum of its two waves, the second at half the amplitude
  std::vector<float> block(3 * 50);
  nxr::signal::synthetic_block(o, phases, 0, 50, 0, 3, block.data());
  double worst = 0;
  for (std::size_t c = 0; c < 3; ++c)
    for (int i = 0; i < 50; ++i) {
      const double x = 2.0 * std::sin(6.283185307179586 * 5 * i / 100 + phases[c * 2]) + 1.0 * std::sin(6.283185307179586 * 12 * i / 100 + phases[c * 2 + 1]);
      worst = std::fmax(worst, std::fabs(x - block[c * 50 + i]));
    }
  EXPECT(worst < 5e-6);   // float32

  // the same samples whenever they are read: samples 20..35 of channels 1..3 equal that part of the long read, with noise too
  o.noise = 0.5;
  std::vector<float> whole(3 * 50), part(2 * 15);
  nxr::signal::synthetic_block(o, phases, 0, 50, 0, 3, whole.data());
  nxr::signal::synthetic_block(o, phases, 20, 15, 1, 3, part.data());
  bool same = true;
  for (std::size_t c = 1; c < 3; ++c)
    for (int j = 0; j < 15; ++j) same = same && whole[c * 50 + 20 + j] == part[(c - 1) * 15 + j];
  EXPECT(same);

  // the noise alone over many samples has the stated standard deviation (within 5 per cent of 0.5 over 40000 samples) and a mean near 0
  nxr::signal::SyntheticOscillations bare = o;
  bare.frequencies.clear();
  const std::vector<double> none = nxr::signal::synthetic_phases(bare, 1);
  std::vector<float> n(40000);
  nxr::signal::synthetic_block(bare, none, 0, 40000, 0, 1, n.data());
  double mean = 0, var = 0;
  for (float v : n) mean += v;
  mean /= static_cast<double>(n.size());
  for (float v : n) var += (v - mean) * (v - mean);
  var /= static_cast<double>(n.size());
  EXPECT(std::fabs(mean) < 0.02 && std::fabs(std::sqrt(var) - 0.5) < 0.025);

  nxr::signal::SyntheticOscillations bad = o;
  bad.sampling_rate = 0;
  EXPECT(refused([&] { nxr::signal::synthetic_phases(bad, 1); }));
  bad = o;
  bad.noise = -1;
  EXPECT(refused([&] { nxr::signal::synthetic_phases(bad, 1); }));
  EXPECT(refused([&] { nxr::signal::synthetic_block(o, phases, 0, 1, 2, 1, block.data()); }));
  EXPECT(refused([&] { nxr::signal::synthetic_block(o, phases, 0, 1, 0, 4, block.data()); }));   // phases for 3 channels only

  if (failures == 0) std::printf("OK test_synthetic_oscillations\n");
  return failures == 0 ? 0 : 1;
}
