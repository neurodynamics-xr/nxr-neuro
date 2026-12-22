// nxr::spectral — the signal processing toolbox's implementations run as steps (nxr/signal/operation_implementations.h): the gain library's own shapes
// (shapes.h) between the arrays their signatures declare.
#include "nxr/signal/operation_implementations.h"

#include <cmath>
#include <complex>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/signal/aperiodic.h"
#include "nxr/signal/cross_spectrum_row.h"
#include "nxr/signal/shapes.h"

namespace nxr::spectral {

namespace {

namespace ops = nxr::operators;

// L-M13 gain: g(x_k) at every point k of the line, as a diagonal CSR operator (a real gain: a shape whose gain has an imaginary part is refused here, a
// complex operator being another layout). Cost: one evaluation a point.
ops::OperationArrays gain(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::vector<double> coordinates = ops::realsOf(reads.at("coordinates/values"), "the coordinates");
  const std::string& shape = ops::textOf(parameters, "shape");
  const auto& named = ops::namedOf(parameters, "parameters");
  const shapes::Parameters stated(named.begin(), named.end());
  const Eigen::VectorXcd gains = shapes::gain(shape, Eigen::Map<const Eigen::VectorXd>(coordinates.data(), static_cast<Eigen::Index>(coordinates.size())), stated);
  const auto n = static_cast<std::int64_t>(coordinates.size());
  std::vector<double> data(static_cast<std::size_t>(n));
  std::vector<std::int64_t> indices(static_cast<std::size_t>(n)), indptr(static_cast<std::size_t>(n + 1));
  for (std::int64_t k = 0; k < n; ++k) {
    if (gains(k).imag() != 0) throw std::invalid_argument("gain: the shape '" + shape + "' has a complex gain; this implementation gives a real operator");
    data[static_cast<std::size_t>(k)] = gains(k).real();
    indices[static_cast<std::size_t>(k)] = k;
    indptr[static_cast<std::size_t>(k)] = k;
  }
  indptr[static_cast<std::size_t>(n)] = n;
  ops::OperationArrays out;
  out["gain/data"] = ops::OperationArray::of(std::move(data), {n});
  out["gain/indices"] = ops::OperationArray::of(std::move(indices), {n});
  out["gain/indptr"] = ops::OperationArray::of(std::move(indptr), {n + 1});
  return out;
}

// the values of a complex array as complex numbers (complex128 or complex64); std::invalid_argument naming `what` otherwise
std::vector<std::complex<double>> complexesOf(const ops::OperationArray& array, const std::string& what) {
  std::vector<std::complex<double>> out(static_cast<std::size_t>(array.size()));
  if (array.dtype == "complex128") {
    const auto* wide = static_cast<const std::complex<double>*>(array.data);
    out.assign(wide, wide + out.size());
  } else if (array.dtype == "complex64") {
    const auto* narrow = static_cast<const std::complex<float>*>(array.data);
    for (std::size_t k = 0; k < out.size(); ++k) out[k] = std::complex<double>(narrow[k]);
  } else {
    throw std::invalid_argument(what + " holds complex values, not " + array.dtype);
  }
  return out;
}

// L-P04 seedRowOf: the row of a cross-spectrum at one seed vertex: coherence, lag (s) and power of every vertex with it (cross_spectrum_row.h). Reads the
// cross-spectrum as `spectrum` (a field on M x M: [n x n], C(x, y) at x + n y, the first factor fastest) or as its `draws` (a field on M, [n x D] or [n]:
// C(x, y) = sum_d z_d(x) conj z_d(y)), one of the two; `surface_cells` states n. Cost: O(n D) for draws, O(n) for a row of a dense spectrum.
ops::OperationArrays seedRow(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const bool spectrum = reads.count("spectrum/values") != 0, draws = reads.count("draws/values") != 0;
  if (spectrum == draws) throw std::invalid_argument("seed_row: give `spectrum` (a field on M x M) or `draws` (a field on M), not both and not neither");
  const auto& cells = ops::numbersOf(parameters, "surface_cells");
  if (cells.empty() || !(cells[0] >= 1)) throw std::invalid_argument("seed_row: the manifold records no count of cells");
  const auto n = static_cast<std::int64_t>(cells[0]);
  const auto seed = static_cast<std::int64_t>(ops::numberOf(parameters, "seed"));
  std::vector<std::complex<double>> row, diagonal;
  if (spectrum) {
    const std::vector<std::complex<double>> values = complexesOf(reads.at("spectrum/values"), "`spectrum`");
    if (static_cast<std::int64_t>(values.size()) != n * n)
      throw std::invalid_argument("seed_row: `spectrum` holds " + std::to_string(values.size()) + " values; [" + std::to_string(n) + " x " + std::to_string(n) + "] are read");
    if (seed < 0 || seed >= n) throw std::invalid_argument("seed_row: `seed` is a vertex (0 to " + std::to_string(n - 1) + ")");
    row.assign(values.begin() + n * seed, values.begin() + n * (seed + 1));
    diagonal.resize(static_cast<std::size_t>(n));
    for (std::int64_t x = 0; x < n; ++x) diagonal[static_cast<std::size_t>(x)] = values[static_cast<std::size_t>(x + n * x)];
  } else {
    const std::vector<std::complex<double>> z = complexesOf(reads.at("draws/values"), "`draws`");
    if (z.size() % static_cast<std::size_t>(n) != 0) throw std::invalid_argument("seed_row: `draws` is [cells x draws] or [cells]");
    rowFromDraws(z, n, static_cast<std::int64_t>(z.size()) / n, seed, row, diagonal);
  }
  SeedRow result = seedRowOf(row, diagonal, seed, ops::numberOf(parameters, "frequency"));
  ops::OperationArrays out;
  out["coherence/values"] = ops::OperationArray::of(std::move(result.coherence), {n});
  out["lag/values"] = ops::OperationArray::of(std::move(result.lag), {n});
  out["power/values"] = ops::OperationArray::of(std::move(result.power), {n});
  return out;
}

// L-ME12 aperiodic_fit: the aperiodic background of each row's spectrum (specparam's model, with or without a knee). The power is a field on the frequencies
// x rows product (the frequencies, its first factor, vary fastest); the frequencies are the line's positions
ops::OperationArrays aperiodicFit(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::vector<double> frequencies = ops::realsOf(reads.at("frequencies/positions"), "the frequencies");
  const std::vector<double> power = ops::realsOf(reads.at("power/values"), "the power");
  const auto bins = static_cast<std::int64_t>(frequencies.size());
  if (bins < 2 || power.size() % static_cast<std::size_t>(bins) != 0) throw std::invalid_argument("aperiodic_fit: the power holds " + std::to_string(power.size()) + " values, not a whole number of spectra of " + std::to_string(bins) + " bins");
  const auto rows = static_cast<std::int64_t>(power.size()) / bins;
  const auto& range = ops::numbersOf(parameters, "fit_range");
  if (range.size() != 2 || !(range[0] < range[1])) throw std::invalid_argument("aperiodic_fit: `fit_range` is [low, high] in Hz, low below high");
  const double iterations = ops::numberOf(parameters, "iterations");
  if (iterations < 1) throw std::invalid_argument("aperiodic_fit: `iterations` is a whole number of at least 1");
  const Eigen::Map<const Eigen::VectorXd> axis(frequencies.data(), bins);
  std::vector<double> offset(static_cast<std::size_t>(rows)), exponent = offset, knee = offset, r2 = offset, used = offset;
  for (std::int64_t row = 0; row < rows; ++row) {
    const Eigen::Map<const Eigen::VectorXd> spectrum(power.data() + row * bins, bins);
    const AperiodicFit fit = fitAperiodic(spectrum, axis, ops::flagOf(parameters, "knee"), static_cast<int>(iterations), ops::numberOf(parameters, "threshold"), range[0], range[1]);
    const auto at = static_cast<std::size_t>(row);
    offset[at] = fit.offset;
    exponent[at] = fit.exponent;
    knee[at] = fit.knee;
    r2[at] = fit.r2;
    used[at] = static_cast<double>(fit.pointsUsed);
  }
  ops::OperationArrays out;
  for (auto& [name, values] : std::vector<std::pair<const char*, std::vector<double>*>>{{"offset", &offset}, {"exponent", &exponent}, {"knee", &knee}, {"r2", &r2}, {"points_used", &used}})
    out[std::string(name) + "/values"] = ops::OperationArray::of(std::move(*values), {rows});
  return out;
}

}  // namespace

void bindSignalImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    auto callable = std::make_shared<ops::ArrayCallable>();
    callable->call = gain;
    ops::bindOperationCallable("L-M13", "C++", "gain", std::move(callable));
    auto row = std::make_shared<ops::ArrayCallable>();
    row->call = seedRow;
    ops::bindOperationCallable("L-P04", "C++", "seedRowOf", std::move(row));
    auto aperiodic = std::make_shared<ops::ArrayCallable>();
    aperiodic->call = aperiodicFit;
    ops::bindOperationCallable("L-ME12", "C++", "aperiodic_fit", std::move(aperiodic));
  });
}

}  // namespace nxr::spectral
