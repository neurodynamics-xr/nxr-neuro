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
#include "nxr/signal/filters.h"
#include "nxr/signal/filters_fir.h"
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

// L-F02 convolveRows over the pieces of a partition (lane grid-loop, #491): one batch, x/values [pieces x (overlap + width + overlap) x values a cell] (the
// session's layout, zeros outside the line) and pieces/left, own, right; each piece's present cells transposed once into the rows convolveRows takes
// ([values a cell x present cells], float32), its own cells kept: filtered/values [pieces x width values a cell] (the field's rows: cells x values a cell), float32, the rows past `own` zero.
// Bytes a piece: its cells read once (8 a value) and the rows and the result in float32 (4 + 4). Refused: taps reaching past the overlap.
ops::OperationArrays convolvedPieces(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto& x = reads.at("x/values");
  const std::vector<double> values = ops::realsOf(x, "the field `x`");
  const std::vector<std::int64_t> left = ops::integersOf(reads.at("pieces/left"), "pieces/left"), own = ops::integersOf(reads.at("pieces/own"), "pieces/own"),
                                  right = ops::integersOf(reads.at("pieces/right"), "pieces/right");
  const std::int64_t width = static_cast<std::int64_t>(ops::numberOf(parameters, "pieces_width")), overlap = static_cast<std::int64_t>(ops::numberOf(parameters, "pieces_overlap"));
  const std::vector<double>& h = ops::numbersOf(parameters, "taps");
  if (h.empty()) throw std::invalid_argument("convolveRows: `taps` holds at least h[0]");
  if (static_cast<std::int64_t>(h.size()) - 1 > overlap)
    throw std::invalid_argument("convolveRows: the taps reach " + std::to_string(h.size() - 1) + " cells on each side; the partition's overlap holds " + std::to_string(overlap));
  const std::vector<float> taps(h.begin(), h.end());
  const bool odd = ops::flagOf(parameters, "odd");
  const std::int64_t pieces = static_cast<std::int64_t>(own.size()), span = overlap + width + overlap;
  const std::int64_t per_cell = pieces ? static_cast<std::int64_t>(values.size()) / (pieces * span) : 0;
  std::vector<float> out(static_cast<std::size_t>(pieces * width * per_cell), 0.0f);
  std::vector<float> rows;
  for (std::int64_t j = 0; j < pieces; ++j) {
    const std::int64_t first = overlap - left[j], present = left[j] + own[j] + right[j];
    rows.assign(static_cast<std::size_t>(per_cell * present), 0.0f);
    for (std::int64_t t = 0; t < present; ++t)
      for (std::int64_t c = 0; c < per_cell; ++c)
        rows[static_cast<std::size_t>(c * present + t)] = static_cast<float>(values[static_cast<std::size_t>((j * span + first + t) * per_cell + c)]);
    const std::vector<float> y = convolveRows(rows.data(), static_cast<std::size_t>(per_cell), static_cast<std::size_t>(present), taps, static_cast<std::size_t>(left[j]),  // time-domain: L-F02's cell form by taps, run by name as a step over pieces
                                              static_cast<std::size_t>(own[j]), odd);   // [values a cell x own]
    for (std::int64_t t = 0; t < own[j]; ++t)
      for (std::int64_t c = 0; c < per_cell; ++c) out[static_cast<std::size_t>((j * width + t) * per_cell + c)] = y[static_cast<std::size_t>(c * own[j] + t)];
  }
  ops::OperationArrays result;
  result["filtered/values"] = ops::OperationArray::of(std::move(out), {pieces, width * per_cell});   // a piece's rows of the field's first axis: its cells x the values a cell
  return result;
}

// lane route-products. L-T01 filterGainOnLine: A ZERO-PHASE FILTER'S GAIN ON A FREQUENCY LINE (the spectral form of the band filter in time): the design
// (filters.h, from the stated options; the sampling rate the line's spacing times the chunk transform's length) evaluated at the line's points (gainOnLine).
// Refused when the design reaches further than the chunk transform's overlap (its circular transform would wrap into the chunk's own samples). Cost: O(bins x taps).
ops::OperationArrays filterGainOnLine(const ops::OperationArrays&, const ops::OperationParameters& parameters) {
  namespace flt = filters;
  const std::string op = "filter_gain: ";
  const double spacing = ops::numberOf(parameters, "line_spacing"), origin = ops::numberOf(parameters, "line_origin");
  const auto bins = static_cast<std::int64_t>(ops::numbersOf(parameters, "line_cells")[0]);
  const auto transform = static_cast<std::int64_t>(ops::numberOf(parameters, "transform_samples")), overlap = static_cast<std::int64_t>(ops::numberOf(parameters, "overlap_samples"));
  if (!(spacing > 0)) throw std::invalid_argument(op + "the line's spacing is above 0 Hz");
  if (transform < 1 || overlap < 0 || transform <= 2 * overlap) throw std::invalid_argument(op + "2 x overlap_samples < transform_samples, both whole numbers");
  const double rate = spacing * static_cast<double>(transform);
  flt::FilterOptions o = flt::brainstormFilterOptions(rate);   // time-domain: the design's options only: its frequency response is read on the line (the spectral form)
  const std::string& kind = ops::textOf(parameters, "kind");
  o.kind = kind == "lowpass" ? flt::Kind::Lowpass : kind == "highpass" ? flt::Kind::Highpass : kind == "bandpass" ? flt::Kind::Bandpass : kind == "bandstop" ? flt::Kind::Bandstop
           : kind == "notch" ? flt::Kind::Notch : throw std::invalid_argument(op + "`kind` is lowpass, highpass, bandpass, bandstop or notch, not '" + kind + "'");
  if (ops::hasParameter(parameters, "lower")) o.lowerEdge = ops::numberOf(parameters, "lower");
  if (ops::hasParameter(parameters, "upper")) o.upperEdge = ops::numberOf(parameters, "upper");
  if (ops::hasParameter(parameters, "frequencies")) o.frequencies = ops::numbersOf(parameters, "frequencies");
  if (ops::hasParameter(parameters, "method")) {
    const std::string& method = ops::textOf(parameters, "method");
    if (method != "fir" && method != "iir") throw std::invalid_argument(op + "`method` is fir or iir, not '" + method + "'");
    o.method = method == "iir" ? flt::Method::Iir : flt::Method::Fir;
  }
  o.ripple = ops::numberOf(parameters, "ripple");
  if (ops::hasParameter(parameters, "transition")) o.transitionBandwidth = ops::numberOf(parameters, "transition");
  const std::string& rule = ops::textOf(parameters, "design");
  if (rule != "brainstorm" && rule != "brainstorm_2018") throw std::invalid_argument(op + "`design` is brainstorm or brainstorm_2018, not '" + rule + "'");
  if (rule == "brainstorm_2018") o.transitionRule = flt::TransitionRule::Brainstorm2018;
  if (ops::hasParameter(parameters, "notch_bandwidth")) o.notchBandwidth = ops::numberOf(parameters, "notch_bandwidth");
  o.bandstopOrder = static_cast<int>(ops::numberOf(parameters, "bandstop_order"));
  o.tolerance = ops::numberOf(parameters, "tolerance");
  const int harmonics = static_cast<int>(ops::numberOf(parameters, "harmonics"));
  flt::Design d;
  try {
    if (harmonics != 0 && o.kind == flt::Kind::Notch && o.frequencies.size() == 1) o.frequencies = flt::notchHarmonics(o.frequencies[0], harmonics, rate, o.notchBandwidth.value_or(1.0));
    d = flt::design(o);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(op + e.what());
  }
  const auto reach = static_cast<std::int64_t>(std::max(d.lookBehind, d.lookAhead));
  if (reach > overlap)
    throw std::invalid_argument(op + "the design reaches " + std::to_string(reach) + " samples on each side, more than the overlap of " + std::to_string(overlap) +
                                " (the chunk's circular transform would wrap into its own samples): a larger overlap, or the filter in time");
  ops::OperationArrays out;
  out["gain/values"] = ops::OperationArray::of(flt::gainOnLine(d, rate, origin, spacing, bins), {bins});
  out["answer/look_behind"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(d.lookBehind)}, {1});
  out["answer/look_ahead"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(d.lookAhead)}, {1});
  out["answer/iir"] = ops::OperationArray::of(std::vector<double>{d.method == flt::Method::Iir ? 1.0 : 0.0}, {1});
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
    auto pieces = std::make_shared<ops::ArrayCallable>();   // lane grid-loop
    pieces->call = &convolvedPieces;
    ops::bindOperationCallable("L-F02", "C++", "convolveRows", std::move(pieces));
    auto filter_gain = std::make_shared<ops::ArrayCallable>();   // lane route-products
    filter_gain->call = filterGainOnLine;
    ops::bindOperationCallable("L-T01", "C++", "filterGainOnLine", std::move(filter_gain));
  });
}

}  // namespace nxr::spectral
