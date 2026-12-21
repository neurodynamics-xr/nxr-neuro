// nxr::statistics — values from a stated seed (nxr/statistics/seeded_values.h).
#include "nxr/statistics/seeded_values.h"

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

namespace nxr::statistics {

namespace {

double uniformOf(std::mt19937_64& generator) { return static_cast<double>(generator() >> 11) * (1.0 / 9007199254740992.0); }

void checkCount(std::int64_t count) {
  if (count < 0) throw std::invalid_argument("a count of values is at least 0, not " + std::to_string(count));
}

}  // namespace

std::vector<double> seededNormal(std::int64_t count, std::uint64_t seed, double mean, double standardDeviation) {
  checkCount(count);
  if (!(standardDeviation >= 0)) throw std::invalid_argument("the standard deviation is a number of at least 0");
  std::mt19937_64 generator(seed);
  std::vector<double> values(static_cast<std::size_t>(count));
  const double turn = 6.283185307179586;
  for (std::size_t k = 0; k < values.size(); k += 2) {
    const double radius = std::sqrt(-2.0 * std::log(1.0 - uniformOf(generator))), angle = turn * uniformOf(generator);
    values[k] = mean + standardDeviation * radius * std::cos(angle);
    if (k + 1 < values.size()) values[k + 1] = mean + standardDeviation * radius * std::sin(angle);
  }
  return values;
}

std::vector<double> seededUniform(std::int64_t count, std::uint64_t seed, double low, double high) {
  checkCount(count);
  if (!(low < high)) throw std::invalid_argument("`low` is below `high`");
  std::mt19937_64 generator(seed);
  std::vector<double> values(static_cast<std::size_t>(count));
  for (auto& v : values) v = low + (high - low) * uniformOf(generator);
  return values;
}

std::vector<double> delta(std::int64_t count, std::int64_t index, double amplitude) {
  checkCount(count);
  if (index < 0 || index >= count) throw std::invalid_argument("the cell " + std::to_string(index) + " is outside the " + std::to_string(count) + " cells");
  std::vector<double> values(static_cast<std::size_t>(count), 0.0);
  values[static_cast<std::size_t>(index)] = amplitude;
  return values;
}

}  // namespace nxr::statistics
