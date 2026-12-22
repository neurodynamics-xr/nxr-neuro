// nxr::statistics — the statistics toolbox's implementations run as steps (nxr/statistics/operation_implementations.h): values from a stated seed
// (seeded_values.h) on the cells of a manifold, whose count the session states from the manifold's attributes (`manifold_cells`).
#include "nxr/statistics/operation_implementations.h"

#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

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

// L-ME10 secondMoment over the pieces of a partition (lane grid-loop, #491): one batch, x/values [pieces x (overlap + width + overlap) x values a cell] and
// pieces/left, own; the batch's S = sum over each piece's OWN cells of x x^T (cov without the mean, divided by the samples, times them: the raw sum), one
// [values a cell x values a cell] matrix (sums of squares on the diagonal, cross-sums off it), the session adding the batches' S
ops::OperationArrays secondMoment(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto& x = reads.at("x/values");
  const std::vector<double> values = ops::realsOf(x, "the field `x`");
  const std::vector<std::int64_t> left = ops::integersOf(reads.at("pieces/left"), "pieces/left"), own = ops::integersOf(reads.at("pieces/own"), "pieces/own");
  const std::int64_t width = static_cast<std::int64_t>(ops::numberOf(parameters, "pieces_width")), overlap = static_cast<std::int64_t>(ops::numberOf(parameters, "pieces_overlap"));
  const std::int64_t pieces = static_cast<std::int64_t>(own.size()), span = overlap + width + overlap;
  const std::int64_t per_cell = pieces ? static_cast<std::int64_t>(values.size()) / (pieces * span) : 0;
  Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(per_cell, per_cell);
  for (std::int64_t j = 0; j < pieces; ++j) {
    if (own[j] < 1) continue;
    // the piece's own cells as [values a cell x own] (column-major: a cell's values contiguous, as they are laid)
    const Eigen::Map<const Eigen::MatrixXd> cells(values.data() + (j * span + overlap) * per_cell, per_cell, own[j]);
    sum += cov(cells, CovarianceOptions{false, CovarianceDivisor::Samples}) * static_cast<double>(own[j]);
  }
  (void)left;
  ops::OperationArrays out;
  out["moment/values"] = ops::OperationArray::of(std::vector<double>(sum.data(), sum.data() + sum.size()), {per_cell * per_cell});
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
    auto moment = std::make_shared<ops::ArrayCallable>();   // lane grid-loop
    moment->call = &secondMoment;
    ops::bindOperationCallable("L-ME10", "C++", "secondMoment", std::move(moment));
  });
}

}  // namespace nxr::statistics
