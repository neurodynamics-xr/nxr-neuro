// nxr::statistics — the statistics toolbox's implementations run as steps (nxr/statistics/operation_implementations.h): values from a stated seed
// (seeded_values.h) on the cells of a manifold, whose count the session states from the manifold's attributes (`manifold_cells`).
#include "nxr/statistics/operation_implementations.h"

#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/statistics/seeded_values.h"

namespace nxr::statistics {

namespace {

namespace ops = nxr::operators;

// the manifold's count of cells of the stated rank, from its attributes; refused when it records none
std::int64_t cellsOfRank(const ops::OperationParameters& parameters, const std::string& operation) {
  const double rank = ops::numberOf(parameters, "rank");
  const auto& counts = ops::numbersOf(parameters, "manifold_cells");
  const auto at = static_cast<std::size_t>(rank);
  if (rank < 0 || at >= counts.size() || !std::isfinite(counts[at]) || counts[at] < 1)
    throw std::invalid_argument(operation + ": the manifold has no cells of rank " + std::to_string(static_cast<int>(rank)) + " (its attributes state none)");
  return static_cast<std::int64_t>(counts[at]);
}

// L-C04 noise_field: one draw a cell, in the cells' order
ops::OperationArrays noiseField(const ops::OperationArrays&, const ops::OperationParameters& parameters) {
  const std::int64_t cells = cellsOfRank(parameters, "noise_field");
  const double seed = ops::numberOf(parameters, "seed");
  if (seed < 0) throw std::invalid_argument("noise_field: `seed` is a whole number of at least 0");
  const std::string& distribution = ops::textOf(parameters, "distribution");
  std::vector<double> values;
  if (distribution == "normal") {
    values = seededNormal(cells, static_cast<std::uint64_t>(seed), ops::numberOf(parameters, "mean"), ops::numberOf(parameters, "standard_deviation"));
  } else if (distribution == "uniform") {
    values = seededUniform(cells, static_cast<std::uint64_t>(seed), ops::numberOf(parameters, "low"), ops::numberOf(parameters, "high"));
  } else {
    throw std::invalid_argument("noise_field: `distribution` is normal or uniform, not '" + distribution + "'");
  }
  ops::OperationArrays out;
  out["noise/values"] = ops::OperationArray::of(std::move(values), {cells});
  return out;
}

// L-C04 delta_field: the amplitude at the stated cell
ops::OperationArrays deltaField(const ops::OperationArrays&, const ops::OperationParameters& parameters) {
  const std::int64_t cells = cellsOfRank(parameters, "delta_field");
  std::vector<double> values;
  try {
    values = delta(cells, static_cast<std::int64_t>(ops::numberOf(parameters, "cell")), ops::numberOf(parameters, "amplitude"));
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("delta_field: ") + e.what());
  }
  ops::OperationArrays out;
  out["delta/values"] = ops::OperationArray::of(std::move(values), {cells});
  return out;
}

}  // namespace

void bindStatisticsImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    for (const auto& [function, call] : {std::pair<const char*, decltype(&noiseField)>{"noise_field", &noiseField}, {"delta_field", &deltaField}}) {
      auto callable = std::make_shared<ops::ArrayCallable>();
      callable->call = call;
      ops::bindOperationCallable("L-C04", "C++", function, std::move(callable));
    }
  });
}

}  // namespace nxr::statistics
