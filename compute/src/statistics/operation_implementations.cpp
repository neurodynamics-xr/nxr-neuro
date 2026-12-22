// nxr::statistics — the statistics toolbox's implementations run as steps (nxr/statistics/operation_implementations.h): values from a stated seed
// (seeded_values.h) on the cells of a manifold, whose count the session states from the manifold's attributes (`manifold_cells`).
#include "nxr/statistics/operation_implementations.h"

#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "nxr/core/operation.h"
#include "nxr/statistics/covariance.h"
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

// the side of a square matrix held as `size` values in C order (a field on a product of a manifold with itself: one value a pair of cells); refused when not square
std::int64_t sideOfSquare(std::int64_t size, const std::string& what) {
  const auto side = static_cast<std::int64_t>(std::llround(std::sqrt(static_cast<double>(size))));
  if (side < 1 || side * side != size) throw std::invalid_argument(what + " holds " + std::to_string(size) + " values: not a square matrix (one value a pair of cells)");
  return side;
}

// L-ME10 correlation_of_covariance: Pearson's correlation of every pair of rows from their covariance (a ratio of its entries, derived after the reduction);
// the covariance is a field on the product of the rows' manifold with itself, its values the matrix in C order, and so is the correlation
ops::OperationArrays correlationOfCovariance(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  const auto found = reads.find("covariance/values");
  if (found == reads.end()) throw std::invalid_argument("correlation_of_covariance: the covariance's values are not given");
  const std::vector<double> values = ops::realsOf(found->second, "the covariance");
  const std::int64_t side = sideOfSquare(static_cast<std::int64_t>(values.size()), "the covariance");
  Eigen::MatrixXd covariance(side, side);
  for (std::int64_t row = 0; row < side; ++row)
    for (std::int64_t column = 0; column < side; ++column) covariance(row, column) = values[static_cast<std::size_t>(row * side + column)];
  Eigen::MatrixXd correlation;
  try {
    correlation = nxr::statistics::correlation(covariance);
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string("correlation_of_covariance: ") + e.what());
  }
  std::vector<double> out(values.size());
  for (std::int64_t row = 0; row < side; ++row)
    for (std::int64_t column = 0; column < side; ++column) out[static_cast<std::size_t>(row * side + column)] = correlation(row, column);
  ops::OperationArrays result;
  result["correlation/values"] = ops::OperationArray::of(std::move(out), {static_cast<std::int64_t>(values.size())});
  return result;
}

void bindCallable(const char* id, const char* function, decltype(&correlationOfCovariance) call) {
  auto callable = std::make_shared<ops::ArrayCallable>();
  callable->call = call;
  ops::bindOperationCallable(id, "C++", function, std::move(callable));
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
    bindCallable("L-ME10", "correlation_of_covariance", &correlationOfCovariance);
  });
}

}  // namespace nxr::statistics
