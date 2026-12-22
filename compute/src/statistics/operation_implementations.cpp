// nxr::statistics — the statistics toolbox's implementations run as steps (nxr/statistics/operation_implementations.h): values from a stated seed
// (seeded_values.h) on the cells of a manifold, whose count the session states from the manifold's attributes (`manifold_cells`).
#include "nxr/statistics/operation_implementations.h"

#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "nxr/core/operation.h"
#include "nxr/linear_algebra/pca.h"
#include "nxr/statistics/covariance.h"
#include "nxr/statistics/identification.h"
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


// ── tables of members x features: a field on the product of two manifolds holds the table in the product's order, the FIRST factor fastest, so the values
//    are the table's columns one after another: Eigen's own column-major layout ──
using Table = Eigen::MatrixXd;

Table tableOf(const ops::OperationArrays& reads, const std::string& array, std::int64_t rows, const std::string& what) {
  const auto found = reads.find(array);
  if (found == reads.end()) throw std::invalid_argument(what + " is not given");
  const std::vector<double> values = ops::realsOf(found->second, what);
  if (rows < 1 || static_cast<std::int64_t>(values.size()) % rows != 0) throw std::invalid_argument(what + " holds " + std::to_string(values.size()) + " values, not a whole number of columns of " + std::to_string(rows));
  return Eigen::Map<const Table>(values.data(), rows, static_cast<std::int64_t>(values.size()) / rows);
}

ops::OperationArray valuesOf(const Table& table) {
  std::vector<double> values(table.data(), table.data() + table.size());
  return ops::OperationArray::of(std::move(values), {static_cast<std::int64_t>(table.size())});
}
ops::OperationArray valuesOf(const Eigen::VectorXd& vector) {
  std::vector<double> values(vector.data(), vector.data() + vector.size());
  return ops::OperationArray::of(std::move(values), {static_cast<std::int64_t>(vector.size())});
}
// the positions of a made line of `count` points: their numbers from `first`
ops::OperationArray numberedPoints(std::int64_t count, std::int64_t first = 0) {
  std::vector<double> positions(static_cast<std::size_t>(count));
  for (std::int64_t k = 0; k < count; ++k) positions[static_cast<std::size_t>(k)] = static_cast<double>(first + k);
  return ops::OperationArray::of(std::move(positions), {count});
}
std::int64_t cellsOfManifold(const ops::OperationParameters& parameters, const std::string& role) {
  const auto& counts = ops::numbersOf(parameters, role + "_cells");
  if (counts.empty() || !std::isfinite(counts[0]) || counts[0] < 1) throw std::invalid_argument("the manifold '" + role + "' states no points");
  return static_cast<std::int64_t>(counts[0]);
}
template <class Call>
auto refusingAs(const std::string& operation, Call&& call) -> decltype(call()) {
  try {
    return call();
  } catch (const std::exception& e) {
    const std::string what = e.what();
    throw std::invalid_argument(what.rfind(operation, 0) == 0 ? what : operation + ": " + what);
  }
}
nxr::statistics::SelfReference selfReferenceOf(const ops::OperationParameters& parameters) {
  const std::string& text = ops::textOf(parameters, "self_identifiability");
  if (text == "all") return nxr::statistics::SelfReference::All;
  if (text == "others") return nxr::statistics::SelfReference::Others;
  throw std::invalid_argument("`self_identifiability` is all (each correlation row z-scored over all its entries) or others (the paper's formula), not '" + text + "'");
}

// L-M04 principal_components: the principal components across the members of a table (the thin SVD of the centred table, scikit-learn's PCA with the full solver);
// the table is a field on members x features, the components on components x features, the scores on members x components
ops::OperationArrays principalComponents(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("principal_components", [&] {
    const std::int64_t members = cellsOfManifold(parameters, "members");
    const Table table = tableOf(reads, "table/values", members, "the table");
    const std::string& scale = ops::textOf(parameters, "scale");
    if (scale != "none" && scale != "unit-variance") throw std::invalid_argument("`scale` is none or unit-variance, not '" + scale + "'");
    nxr::statistics::PcaOptions options;
    options.scale = scale == "unit-variance" ? nxr::statistics::Scale::UnitVariance : nxr::statistics::Scale::None;
    const nxr::statistics::PcaResult result = nxr::statistics::pca(table, options);
    ops::OperationArrays out;
    out["component_axis/positions"] = numberedPoints(result.rank, 1);
    out["components/values"] = valuesOf(result.components);   // [k x p] column-major: the components (the product's first factor) fastest
    out["scores/values"] = valuesOf(result.scores);
    out["singular_values/values"] = valuesOf(result.singularValues);
    out["explained_variance/values"] = valuesOf(result.explainedVariance);
    out["explained_variance_ratio/values"] = valuesOf(result.explainedVarianceRatio);
    out["mean/values"] = valuesOf(result.mean);
    out["divisor/values"] = valuesOf(result.scale);
    return out;
  });
}

// L-ME23 feature_table: each member's feature vector from its stored values, the targets' then the database's rows (`flatten`: as stored; `upper-triangle`: per
// trailing slice the upper triangle with the diagonal of the leading square, the slices concatenated); the stored values of a member are the product's second
// factor, laid out as `member_shape` in C order
ops::OperationArrays featureTable(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("feature_table", [&] {
    const std::int64_t members = cellsOfManifold(parameters, "members");
    const std::string& vector = ops::textOf(parameters, "vector");
    if (vector != "flatten" && vector != "upper-triangle") throw std::invalid_argument("`vector` is flatten or upper-triangle, not '" + vector + "'");
    std::vector<std::int64_t> shape;
    for (const double extent : ops::numbersOf(parameters, "member_shape")) shape.push_back(static_cast<std::int64_t>(extent));
    const auto layout = vector == "upper-triangle" ? nxr::statistics::FeatureLayout::UpperTriangle : nxr::statistics::FeatureLayout::Flatten;
    Table stacked;
    for (const char* role : {"target", "database"}) {
      const Table held = tableOf(reads, std::string(role) + "/values", members, std::string("the ") + role);   // [members x values], column-major
      // each member's values in C order over member_shape: the stored array's second factor is one flat axis of the values' cells
      const Table features = nxr::statistics::featureTable(held, shape, layout);
      if (stacked.size() == 0) stacked.resize(2 * members, features.cols());
      if (features.cols() != stacked.cols()) throw std::invalid_argument("the target and the database give feature vectors of different lengths");
      stacked.block(std::string(role) == "target" ? 0 : members, 0, members, features.cols()) = features;
    }
    ops::OperationArrays out;
    out["measurements/positions"] = numberedPoints(2 * members);
    out["table_features/positions"] = numberedPoints(stacked.cols());
    out["table/values"] = valuesOf(stacked);
    return out;
  });
}

void putIdentification(const nxr::statistics::Identification& id, ops::OperationArrays& out, const std::string& prefix) {
  out[prefix + "self_correlation/values"] = valuesOf(id.selfCorrelation);
  out[prefix + "self_identifiability/values"] = valuesOf(id.selfIdentifiability);
  out[prefix + "icc/values"] = valuesOf(id.icc);
  out[prefix + "differential_power/values"] = valuesOf(id.differentialPower);
  out[prefix + "group_consistency/values"] = valuesOf(id.groupConsistency);
}

// L-ME24 identification: the identification of a cohort's members from the table [targets; database]: Pearson's r of every target with every database vector,
// the two accuracies and chance, each member's self-correlation and self-identifiability, and per feature ICC(1,1), differential power, group consistency
ops::OperationArrays identificationOfTable(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("identification", [&] {
    const std::int64_t rows = cellsOfManifold(parameters, "measurements");
    if (rows < 4 || rows % 2) throw std::invalid_argument("the table is the targets' rows then the database's, at least two members each (it has " + std::to_string(rows) + " rows)");
    const std::int64_t n = rows / 2;
    const Table table = tableOf(reads, "table/values", rows, "the table");
    const nxr::statistics::Identification id = nxr::statistics::identification(table.topRows(n), table.bottomRows(n), selfReferenceOf(parameters));
    ops::OperationArrays out;
    out["members/positions"] = numberedPoints(n);
    out["accuracy_kinds/positions"] = numberedPoints(3);
    out["correlation/values"] = valuesOf(id.correlation);   // target fastest: the matrix's columns
    out["accuracy/values"] = ops::OperationArray::of(std::vector<double>{id.accuracy.accuracyByRow, id.accuracy.accuracyByColumn, id.accuracy.chance}, {3});
    putIdentification(id, out, "");
    return out;
  });
}

// L-ME25 identification_curve: the identification of a PCA's reconstructions of the stacked table at increasing numbers of components, and the best one's
// self-identifiability and edgewise reliability
ops::OperationArrays identificationCurve(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("identification_curve", [&] {
    const std::int64_t rows = cellsOfManifold(parameters, "measurements"), rank = cellsOfManifold(parameters, "component_axis");
    const Table scores = tableOf(reads, "scores/values", rows, "the scores");
    const Table components = tableOf(reads, "components/values", rank, "the components");   // [k x p], column-major
    const std::vector<double> mean = ops::realsOf(reads.at("mean/values"), "the centring mean"), divisor = ops::realsOf(reads.at("divisor/values"), "the centring divisor");
    Eigen::VectorXd meanVector = Eigen::Map<const Eigen::VectorXd>(mean.data(), static_cast<Eigen::Index>(mean.size()));
    Eigen::VectorXd divisorVector = Eigen::Map<const Eigen::VectorXd>(divisor.data(), static_cast<Eigen::Index>(divisor.size()));
    std::vector<std::int64_t> steps;
    if (ops::hasParameter(parameters, "steps")) {
      for (const double k : ops::numbersOf(parameters, "steps")) steps.push_back(static_cast<std::int64_t>(k));
    } else {
      steps = nxr::statistics::identificationSteps(rows);
    }
    if (steps.empty()) throw std::invalid_argument("the notebook's steps (2, 5, 10, ... below 2n = " + std::to_string(rows) + ") leave none; state `steps`");
    const nxr::statistics::IdentificationCurve curve =
        nxr::statistics::identificationCurve(scores, components, meanVector, divisorVector, steps, selfReferenceOf(parameters));
    const auto count = static_cast<std::int64_t>(steps.size());
    std::vector<double> asked(steps.begin(), steps.end()), used(curve.used.begin(), curve.used.end());
    ops::OperationArrays out;
    out["steps/positions"] = ops::OperationArray::of(std::move(asked), {count});
    out["used/values"] = ops::OperationArray::of(std::move(used), {count});
    out["accuracy_target_from_database/values"] = valuesOf(curve.accuracyByRow);
    out["accuracy_database_from_target/values"] = valuesOf(curve.accuracyByColumn);
    out["mean_self_identifiability/values"] = valuesOf(curve.meanSelfIdentifiability);
    out["members/positions"] = numberedPoints(rows / 2);
    putIdentification(curve.atBest, out, "reconstructed_");
    out["answer/best_components"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(steps[static_cast<std::size_t>(curve.best)])}, {1});
    return out;
  });
}

// L-ME23 spectral_feature: each band's spectrum [regions x bins] cut to its band, the bands side by side. A spectrum is a field on frequencies x regions (the bins the
// fastest: [regions x bins] row-major); the bands are the pairs of `band_edges` (lo, hi in Hz, both ends included). Gives the kept bins as a line (their frequencies) and the
// feature on kept bins x regions
ops::OperationArrays spectralFeature(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("spectral_feature", [&] {
    const std::vector<double> frequencies = ops::realsOf(reads.at("frequencies/positions"), "the frequencies");
    const auto bins = static_cast<std::int64_t>(frequencies.size());
    if (bins < 2) throw std::invalid_argument("the frequencies are a line of at least two bins");
    const double resolution = (frequencies.back() - frequencies.front()) / static_cast<double>(bins - 1);
    for (std::int64_t k = 1; k < bins; ++k)
      if (std::abs(frequencies[static_cast<std::size_t>(k)] - frequencies[static_cast<std::size_t>(k - 1)] - resolution) > 1e-9 * std::abs(resolution))
        throw std::invalid_argument("the frequencies are not evenly spaced (the feature cuts bins by their frequency)");
    const auto count = static_cast<std::int64_t>(ops::numberOf(parameters, "spectra_count"));
    const auto& edges = ops::numbersOf(parameters, "band_edges");
    if (edges.size() != static_cast<std::size_t>(2 * count)) throw std::invalid_argument("`band_edges` states one (lo, hi) a spectrum: " + std::to_string(2 * count) + " numbers, not " + std::to_string(edges.size()));
    std::vector<Eigen::MatrixXd> spectra;
    std::vector<std::array<double, 2>> bands;
    for (std::int64_t b = 0; b < count; ++b) {
      const std::vector<double> values = ops::realsOf(reads.at("spectra_" + std::to_string(b) + "/values"), "spectra_" + std::to_string(b));
      if (values.size() % static_cast<std::size_t>(bins) != 0) throw std::invalid_argument("spectra_" + std::to_string(b) + " holds " + std::to_string(values.size()) + " values, not a whole number of spectra of " + std::to_string(bins) + " bins");
      const auto regions = static_cast<std::int64_t>(values.size()) / bins;
      spectra.push_back(Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(values.data(), regions, bins));
      bands.push_back({edges[static_cast<std::size_t>(2 * b)], edges[static_cast<std::size_t>(2 * b + 1)]});
    }
    const nxr::statistics::SpectralFeature feature = nxr::statistics::spectralFeature(spectra, resolution, frequencies.front(), bands);
    const Eigen::Index regions = feature.values.rows(), kept = feature.values.cols();
    std::vector<double> values(static_cast<std::size_t>(regions * kept));
    for (Eigen::Index region = 0; region < regions; ++region)
      for (Eigen::Index bin = 0; bin < kept; ++bin) values[static_cast<std::size_t>(region * kept + bin)] = feature.values(region, bin);   // the kept bins fastest
    ops::OperationArrays out;
    out["kept/positions"] = ops::OperationArray::of(std::vector<double>(feature.frequencies), {kept});
    out["feature/values"] = ops::OperationArray::of(std::move(values), {regions * kept});
    return out;
  });
}

// L-ME23 connectome_feature: one [r x r] matrix a band (a field on regions x regions) stacked on a trailing band axis: [r x r x bands] in C order, a flat axis
// of r r bands cells, what feature_table reads (member_shape [r, r, bands]) with the upper triangle layout
ops::OperationArrays connectomeFeature(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  return refusingAs("connectome_feature", [&] {
    const std::int64_t regions = cellsOfManifold(parameters, "regions");
    const auto count = static_cast<std::int64_t>(ops::numberOf(parameters, "matrices_count"));
    std::vector<Eigen::MatrixXd> matrices;
    for (std::int64_t b = 0; b < count; ++b) matrices.push_back(tableOf(reads, "matrices_" + std::to_string(b) + "/values", regions, "matrices_" + std::to_string(b)));
    const std::vector<double> stacked = nxr::statistics::connectomeFeature(matrices);
    ops::OperationArrays out;
    out["feature_axis/positions"] = numberedPoints(static_cast<std::int64_t>(stacked.size()));
    out["feature/values"] = ops::OperationArray::of(std::vector<double>(stacked), {static_cast<std::int64_t>(stacked.size())});
    return out;
  });
}

void bindCallable(const char* id, const char* function, decltype(&correlationOfCovariance) call) {
  auto callable = std::make_shared<ops::ArrayCallable>();
  callable->call = call;
  ops::bindOperationCallable(id, "C++", function, std::move(callable));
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


// lane loop-wiring-2: L-ME10 THE COVARIANCE of a recording's rows over the pieces of a partition of its time line, one batch: x/values [pieces x (overlap +
// width + overlap) x rows] and each piece's own samples. Every sample is shifted by the pivot, the line's first sample (the first batch keeps it: kept/pivot),
// so the sums stay exact as statistics::CovarianceEstimate keeps them; gives the batch's sum/shifted_moment = sum (x - p)(x - p)^T, sum/shifted = sum (x - p)
// and sum/samples, the session adding the batches
ops::OperationArrays covarianceOfPieces(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto& x = reads.at("x/values");
  const std::vector<double> values = ops::realsOf(x, "the field `x`");
  const std::vector<std::int64_t> own = ops::integersOf(reads.at("pieces/own"), "pieces/own");
  const std::int64_t width = static_cast<std::int64_t>(ops::numberOf(parameters, "pieces_width")), overlap = static_cast<std::int64_t>(ops::numberOf(parameters, "pieces_overlap"));
  const std::int64_t pieces = static_cast<std::int64_t>(own.size()), span = overlap + width + overlap;
  const std::int64_t rows = pieces ? static_cast<std::int64_t>(values.size()) / (pieces * span) : 0;
  Eigen::VectorXd pivot;
  if (const auto kept = reads.find("kept/pivot"); kept != reads.end()) {
    const std::vector<double> p = ops::realsOf(kept->second, "kept/pivot");
    pivot = Eigen::Map<const Eigen::VectorXd>(p.data(), static_cast<Eigen::Index>(p.size()));
  } else {
    pivot = Eigen::VectorXd::Zero(rows);
    for (std::int64_t j = 0; j < pieces; ++j)
      if (own[j] > 0) { pivot = Eigen::Map<const Eigen::VectorXd>(values.data() + (j * span + overlap) * rows, rows); break; }
  }
  Eigen::MatrixXd moment = Eigen::MatrixXd::Zero(rows, rows);
  Eigen::VectorXd shifted = Eigen::VectorXd::Zero(rows);
  std::int64_t samples = 0;
  if (ops::textOf(parameters, "mean_of") == "piece" && !ops::flagOf(parameters, "remove_mean"))
    throw std::invalid_argument("covariance: mean_of piece removes each piece's mean; the raw second moment is mean_of line with remove_mean false");
  if (ops::textOf(parameters, "mean_of") == "piece") {   // each piece a block with its own mean removed (the reference's DC offset a file): the closed sums
    std::int64_t blocks = 0;
    for (std::int64_t j = 0; j < pieces; ++j) {
      if (own[j] < 1) continue;
      const Eigen::Map<const Eigen::MatrixXd> raw(values.data() + (j * span + overlap) * rows, rows, own[j]);
      const Eigen::MatrixXd cells = raw.colwise() - Eigen::VectorXd(raw.col(0));   // shifted by the block's first sample, as CovarianceEstimate keeps a block
      const Eigen::VectorXd sum = cells.rowwise().sum();
      moment += cov(cells, CovarianceOptions{false, CovarianceDivisor::Samples}) * static_cast<double>(own[j]) - sum * sum.transpose() / static_cast<double>(own[j]);
      samples += own[j];
      ++blocks;
    }
    ops::OperationArrays out;
    out["sum/closed"] = ops::OperationArray::of(std::vector<double>(moment.data(), moment.data() + moment.size()), {rows * rows});
    out["sum/samples"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(samples)}, {1});
    out["sum/blocks"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(blocks)}, {1});
    return out;
  }
  for (std::int64_t j = 0; j < pieces; ++j) {
    if (own[j] < 1) continue;
    const Eigen::MatrixXd cells = Eigen::Map<const Eigen::MatrixXd>(values.data() + (j * span + overlap) * rows, rows, own[j]).colwise() - pivot;
    moment += cov(cells, CovarianceOptions{false, CovarianceDivisor::Samples}) * static_cast<double>(own[j]);
    shifted += cells.rowwise().sum();
    samples += own[j];
  }
  ops::OperationArrays out;
  out["kept/pivot"] = ops::OperationArray::of(std::vector<double>(pivot.data(), pivot.data() + pivot.size()), {rows});
  out["sum/shifted_moment"] = ops::OperationArray::of(std::vector<double>(moment.data(), moment.data() + moment.size()), {rows * rows});
  out["sum/shifted"] = ops::OperationArray::of(std::vector<double>(shifted.data(), shifted.data() + shifted.size()), {rows});
  out["sum/samples"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(samples)}, {1});
  return out;
}

// its finish: C = (S - s s^T / N) / divisor with the mean removed (S / divisor without), the divisor N - 1 or N
ops::OperationArrays covarianceFinish(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const double samples = ops::realsOf(reads.at("sum/samples"), "sum/samples").at(0);
  const std::string divisor = ops::textOf(parameters, "divisor"), mean_of = ops::textOf(parameters, "mean_of");
  if (divisor != "samples_minus_one" && divisor != "samples" && divisor != "samples_minus_blocks")
    throw std::invalid_argument("covariance: `divisor` is samples_minus_one, samples or samples_minus_blocks (got '" + divisor + "')");
  if (mean_of != "line" && mean_of != "piece") throw std::invalid_argument("covariance: `mean_of` is line or piece (got '" + mean_of + "')");
  if (samples < 2) throw std::invalid_argument("covariance: the line holds fewer than 2 samples");
  if (mean_of == "piece") {
    const double blocks = ops::realsOf(reads.at("sum/blocks"), "sum/blocks").at(0);
    const double by = divisor == "samples" ? samples : divisor == "samples_minus_one" ? samples - 1 : samples - blocks;
    if (!(by > 0)) throw std::invalid_argument("covariance: the divisor (" + divisor + ") is not positive: " + std::to_string(static_cast<std::int64_t>(samples)) + " samples in " +
                                               std::to_string(static_cast<std::int64_t>(blocks)) + " pieces");
    std::vector<double> c = ops::realsOf(reads.at("sum/closed"), "sum/closed");
    for (double& v : c) v /= by;
    const std::int64_t count = static_cast<std::int64_t>(c.size());
    ops::OperationArrays out;
    out["covariance/values"] = ops::OperationArray::of(std::move(c), {count});
    return out;
  }
  const std::vector<double> m = ops::realsOf(reads.at("sum/shifted_moment"), "sum/shifted_moment"), s = ops::realsOf(reads.at("sum/shifted"), "sum/shifted");
  const Eigen::Index rows = static_cast<Eigen::Index>(s.size());
  Eigen::MatrixXd c = Eigen::Map<const Eigen::MatrixXd>(m.data(), rows, rows);
  const Eigen::Map<const Eigen::VectorXd> sum(s.data(), rows);
  if (ops::flagOf(parameters, "remove_mean")) c -= sum * sum.transpose() / samples;
  else {   // the raw second moment: the pivot put back, (x - p + p)(x - p + p)^T summed
    const std::vector<double> p = ops::realsOf(reads.at("kept/pivot"), "kept/pivot");
    const Eigen::Map<const Eigen::VectorXd> pivot(p.data(), rows);
    c += sum * pivot.transpose() + pivot * sum.transpose() + samples * pivot * pivot.transpose();
  }
  c /= divisor == "samples" ? samples : samples - 1;   // one block (the line): samples_minus_blocks is N - 1
  ops::OperationArrays out;
  out["covariance/values"] = ops::OperationArray::of(std::vector<double>(c.data(), c.data() + c.size()), {rows * rows});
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
    bindCallable("L-ME10", "correlation_of_covariance", &correlationOfCovariance);
    bindCallable("L-M04", "principal_components", &principalComponents);
    bindCallable("L-ME23", "feature_table", &featureTable);
    bindCallable("L-ME23", "spectral_feature", &spectralFeature);
    bindCallable("L-ME23", "connectome_feature", &connectomeFeature);
    bindCallable("L-ME24", "identification", &identificationOfTable);
    bindCallable("L-ME25", "identification_curve", &identificationCurve);
    auto moment = std::make_shared<ops::ArrayCallable>();   // lane grid-loop
    moment->call = &secondMoment;
    ops::bindOperationCallable("L-ME10", "C++", "secondMoment", std::move(moment));
    bindCallable("L-ME10", "covarianceOfPieces", &covarianceOfPieces);   // lane loop-wiring-2
    bindCallable("L-ME10", "covarianceFinish", &covarianceFinish);
  });
}

}  // namespace nxr::statistics
