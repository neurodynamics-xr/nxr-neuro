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
#include "nxr/signal/fourier.h"
#include "nxr/signal/graphfilterbank.h"
#include "nxr/signal/shapes.h"
#include "nxr/signal/speedspectrum.h"
#include "nxr/signal/timefilterbank.h"
#include "nxr/signal/wavelet.h"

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

// ── lane loop-wiring: L-B01 and L-B02 over the pieces of a partition of a time line (#491) ──

std::int64_t wholeOf(const ops::OperationParameters& parameters, const std::string& name) { return static_cast<std::int64_t>(std::llround(ops::numberOf(parameters, name))); }

// L-B01 THE RECORDING'S SPECTRUM AS PREPARE MAKES IT, one batch of pieces: field/values [pieces x (overlap + width + overlap) x sensors] (the session's layout,
// zeros outside the line), each piece's own `samples_a_chunk` samples with `overlap_samples` from its left neighbour and what its right neighbour gives up to
// the transform, reflected where the recording ends (numpy pad mode reflect), transformed once (rfft, unscaled, no window, no taper): every row of the
// batch (pieces x sensors) in ONE transform. Gives spectrum/draws complex64 [pieces x bins x sensors] (the sensors fastest), one draw a piece. The partition's
// pieces are the chunks (width = samples_a_chunk) and its overlap the left overlap (pieces_overlap = overlap_samples); the right context the transform takes
// in (transform_samples - overlap_samples - samples_a_chunk) is at most that overlap. Bytes a piece: its samples (8 a value) and its rows' transform (16 a bin).
ops::OperationArrays chunkSpectraOfPieces(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string what = "recording_spectrum: ";
  const std::int64_t chunk = wholeOf(parameters, "samples_a_chunk"), lead = wholeOf(parameters, "overlap_samples"), transform = wholeOf(parameters, "transform_samples");
  const std::int64_t width = wholeOf(parameters, "pieces_width"), overlap = wholeOf(parameters, "pieces_overlap");
  if (chunk < 1 || (chunk & (chunk - 1)) != 0) throw std::invalid_argument(what + "a chunk is 2^n samples of the time line's grid, not " + std::to_string(chunk) + " (`samples_a_chunk`)");
  if (transform < chunk + lead) throw std::invalid_argument(what + "`transform_samples` holds the left overlap and the chunk (overlap_samples + samples_a_chunk at least)");
  if (width != chunk || overlap != lead)
    throw std::invalid_argument(what + "the partition's pieces (" + std::to_string(width) + " cells, overlap " + std::to_string(overlap) + ") are not the chunks (" + std::to_string(chunk) +
                                ", overlap " + std::to_string(lead) + ")");
  if (transform - lead - chunk > overlap)
    throw std::invalid_argument(what + "the transform takes in " + std::to_string(transform - lead - chunk) + " samples on the right, more than the overlap stated once on the partition (" +
                                std::to_string(overlap) + "): state transform_samples at most samples_a_chunk + 2 overlap_samples");
  const auto stated_units = parameters.find("field_factor_unit");   // the read field's factors' units: the time line (the last) in seconds
  const auto* units = stated_units == parameters.end() ? nullptr : std::get_if<std::vector<std::string>>(&stated_units->second);
  if (!units || units->empty() || units->back() != "s")
    throw std::invalid_argument(what + "the time line is not in seconds" + (units && !units->empty() ? " ('" + units->back() + "')" : std::string()) + ": the frequencies are in Hz");
  const auto& x = reads.at("field/values");
  const std::vector<double> values = ops::realsOf(x, "the recording");
  const std::vector<std::int64_t> left = ops::integersOf(reads.at("pieces/left"), "pieces/left"), own = ops::integersOf(reads.at("pieces/own"), "pieces/own"),
                                  right = ops::integersOf(reads.at("pieces/right"), "pieces/right");
  const std::int64_t pieces = static_cast<std::int64_t>(own.size()), span = 2 * overlap + width;
  const std::int64_t sensors = pieces ? static_cast<std::int64_t>(values.size()) / (pieces * span) : 0, bins = transform / 2 + 1;
  // every row of the batch, padded once: [pieces x sensors rows x transform samples], then one transform along the samples
  Eigen::MatrixXd rows(pieces * sensors, transform);
  for (std::int64_t j = 0; j < pieces; ++j) {
    const std::int64_t taken_left = std::min(left[j], lead), taken_right = std::min(right[j], transform - lead - own[j]), present = taken_left + own[j] + taken_right;
    Eigen::MatrixXd chunk_rows(sensors, present);
    for (std::int64_t t = 0; t < present; ++t)
      for (std::int64_t c = 0; c < sensors; ++c)   // single precision, as the stored chunk spectra are made
        chunk_rows(c, t) = static_cast<float>(values[static_cast<std::size_t>((j * span + overlap - taken_left + t) * sensors + c)]);
    if ((lead - taken_left > 0 && present < 2) || (transform - lead - own[j] - taken_right > 0 && present < 2))
      throw std::invalid_argument(what + "a chunk of fewer than two samples cannot be reflected to the transform");
    rows.middleRows(j * sensors, sensors) = padReflect(chunk_rows, lead - taken_left, transform - lead - own[j] - taken_right);
  }
  const Eigen::MatrixXcd spectra = rfft(rows, 1);   // [pieces sensors x bins]
  std::vector<std::complex<float>> draws(static_cast<std::size_t>(pieces * bins * sensors));
  for (std::int64_t j = 0; j < pieces; ++j)
    for (std::int64_t f = 0; f < bins; ++f)
      for (std::int64_t c = 0; c < sensors; ++c) draws[static_cast<std::size_t>((j * bins + f) * sensors + c)] = std::complex<float>(spectra(j * sensors + c, f));
  ops::OperationArrays out;
  out["spectrum/draws"] = ops::OperationArray::of(std::move(draws), {pieces, bins, sensors});
  return out;
}

// L-B02 THE ONE SHARED FILTERBANK ANALYSIS of the recording's spectrum, one batch of its pieces: spectrum/draws [pieces x bins x sensors] (one draw a piece, made
// by L-B01 over the same partition), a bank of the gain library (a member a band [lo, hi] Hz of `shape`, designed ONCE on the transform's grid and kept between
// batches: kept/first, kept/count, kept/gains, kept/decimation), each member's row an inverse transform of transform / decimation points at baseband over the
// member's own bins (wtDecimated: the coefficients at every decimation-th sample), for every piece and sensor of the batch at once. Gives coefficients
// [pieces x chunk / decimation x channels x bands] (complex) and envelope |coefficients| (each piece's own cells, kept by the session), the coefficients' time
// line (grid/count, grid/spacing: the decimation is the implementation's when "fit") and the bands' points (bands/positions [bands x 3]: the centre sqrt(lo hi),
// lo and hi in Hz). The transform's length is the frequency line's: 1 / (its spacing x the time line's).
ops::OperationArrays bandCoefficientsOfPieces(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  namespace tb = timefilterbank;
  const std::string what = "filterbank_analysis: ";
  const std::int64_t chunk = wholeOf(parameters, "pieces_width"), overlap = wholeOf(parameters, "pieces_overlap"), samples = wholeOf(parameters, "pieces_cells");
  const double sample_spacing = ops::numberOf(parameters, "pieces_spacing"), rate = 1.0 / sample_spacing;
  const auto& draws = reads.at("spectrum/draws");
  if (draws.shape.size() != 3) throw std::invalid_argument(what + "`spectrum` is held as its draws [pieces x bins x sensors]");
  const std::int64_t pieces = draws.shape[0], bins = draws.shape[1], sensors = draws.shape[2];
  const std::vector<double>& frequency_spacing = ops::numbersOf(parameters, "spectrum_factor_spacing");
  if (frequency_spacing.empty() || !(frequency_spacing.back() > 0)) throw std::invalid_argument(what + "`spectrum` lies on no frequency line (its last factor states no spacing)");
  const std::int64_t transform = std::llround(1.0 / (frequency_spacing.back() * sample_spacing));
  if (transform / 2 + 1 != bins) throw std::invalid_argument(what + "`spectrum` holds " + std::to_string(bins) + " bins; its frequency line's spacing says a transform of " + std::to_string(transform));
  const std::vector<double>& edges = ops::numbersOf(parameters, "bands");
  const std::int64_t count = static_cast<std::int64_t>(edges.size() / 2);
  for (std::int64_t m = 0; m < count; ++m) {
    const double lo = edges[2 * m], hi = edges[2 * m + 1];
    if (!(lo > 0) || !(hi > lo)) throw std::invalid_argument(what + "a band is [lo, hi] with 0 < lo < hi, not [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    if (!(hi < rate / 2)) throw std::invalid_argument(what + "the band [" + std::to_string(lo) + ", " + std::to_string(hi) + "] reaches the Nyquist frequency (" + std::to_string(rate / 2) + " Hz)");
  }
  const bool one = ops::hasParameter(parameters, "channel");
  const std::int64_t channel = one ? wholeOf(parameters, "channel") : 0, kept_channels = one ? 1 : sensors;
  if (one && (channel < 0 || channel >= sensors)) throw std::invalid_argument(what + "the channel " + std::to_string(channel) + " is outside the " + std::to_string(sensors) + " sensors");
  // THE BANK, designed once (the first batch) and kept between batches
  std::vector<MemberBins> members(static_cast<std::size_t>(count));
  std::int64_t decimation = 0;
  ops::OperationArrays out;
  if (reads.count("kept/first")) {
    const auto first = ops::integersOf(reads.at("kept/first"), "kept/first"), lengths = ops::integersOf(reads.at("kept/count"), "kept/count");
    const auto gains = ops::realsOf(reads.at("kept/gains"), "kept/gains");
    std::size_t at = 0;
    for (std::int64_t m = 0; m < count; ++m) {
      members[static_cast<std::size_t>(m)].first = first[static_cast<std::size_t>(m)];
      members[static_cast<std::size_t>(m)].nfft = static_cast<std::size_t>(transform);
      members[static_cast<std::size_t>(m)].gains = Eigen::Map<const Eigen::VectorXd>(gains.data() + at, lengths[static_cast<std::size_t>(m)]);
      at += static_cast<std::size_t>(lengths[static_cast<std::size_t>(m)]);
    }
    decimation = ops::integersOf(reads.at("kept/decimation"), "kept/decimation").at(0);
  } else {
    const auto& stated = parameters.at("decimation");
    const std::string* word = std::get_if<std::string>(&stated);
    if (word && *word != "fit")
      throw std::invalid_argument(what + "`decimation` is a whole number of at least 1, or \"fit\" (the largest power of two at which every member's bins fit the decimated transform)");
    tb::Design design(tb::bandFamilyOf(ops::textOf(parameters, "shape")), 2.0, tb::Sides::Analytic);   // peak gain 2: |coefficients| is a sinusoid's amplitude at the centre
    for (std::int64_t m = 0; m < count; ++m) design.bands.emplace_back(edges[2 * m], edges[2 * m + 1]);
    const tb::TimeFilterbank bank = tb::timeBank(design, static_cast<std::size_t>(transform), rate);
    if (static_cast<std::int64_t>(bank.size()) != count) throw std::invalid_argument(what + "the bank made " + std::to_string(bank.size()) + " members for " + std::to_string(count) + " bands");
    std::int64_t widest = 0;
    std::vector<std::int64_t> first, lengths;
    std::vector<double> gains;
    for (std::int64_t m = 0; m < count; ++m) {
      members[static_cast<std::size_t>(m)] = memberBins(bank, static_cast<int>(m));
      const auto& member = members[static_cast<std::size_t>(m)];
      widest = std::max(widest, member.bins());
      first.push_back(member.first);
      lengths.push_back(member.bins());
      gains.insert(gains.end(), member.gains.data(), member.gains.data() + member.gains.size());
    }
    if (word) {   // "fit": the largest power of two dividing the chunk, the overlap and the transform that keeps every member's bins in the decimated transform
      decimation = 1;
      while (chunk % (2 * decimation) == 0 && overlap % (2 * decimation) == 0 && transform % (2 * decimation) == 0 && transform / (2 * decimation) >= widest) decimation *= 2;
    } else {
      decimation = static_cast<std::int64_t>(std::llround(std::get<double>(stated)));
      if (decimation < 1) throw std::invalid_argument(what + "`decimation` is a whole number of at least 1, or \"fit\"");
    }
    out["kept/first"] = ops::OperationArray::of(std::move(first), {count});
    out["kept/count"] = ops::OperationArray::of(std::move(lengths), {count});
    const auto gain_count = static_cast<std::int64_t>(gains.size());
    out["kept/gains"] = ops::OperationArray::of(std::move(gains), {gain_count});
    out["kept/decimation"] = ops::OperationArray::of(std::vector<std::int64_t>{decimation}, {1});
  }
  if (chunk % decimation || overlap % decimation || transform % decimation)
    throw std::invalid_argument(what + "the decimation " + std::to_string(decimation) + " does not divide the chunk (" + std::to_string(chunk) + "), the overlap (" + std::to_string(overlap) +
                                ") and the transform (" + std::to_string(transform) + ")");
  // THE BATCH'S SPECTRA as one matrix [bins x pieces channels] (a column a piece's channel), then each member's decimated read over every column at once
  const auto* stored = static_cast<const std::complex<float>*>(draws.data);
  if (draws.dtype != "complex64" && draws.dtype != "complex128") throw std::invalid_argument(what + "the draws of `spectrum` are complex, not " + draws.dtype);
  Eigen::MatrixXcd spectra(bins, pieces * kept_channels);
  for (std::int64_t j = 0; j < pieces; ++j)
    for (std::int64_t f = 0; f < bins; ++f)
      for (std::int64_t k = 0; k < kept_channels; ++k) {
        const std::size_t at = static_cast<std::size_t>((j * bins + f) * sensors + (one ? channel : k));
        spectra(f, j * kept_channels + k) = draws.dtype == "complex64" ? std::complex<double>(stored[at]) : static_cast<const std::complex<double>*>(draws.data)[at];
      }
  const std::int64_t rows = chunk / decimation, first_row = overlap / decimation;
  std::vector<std::complex<double>> coefficients(static_cast<std::size_t>(pieces * rows * kept_channels * count));
  for (std::int64_t m = 0; m < count; ++m) {
    const Eigen::MatrixXcd read = wtDecimated(members[static_cast<std::size_t>(m)], spectra, static_cast<int>(decimation));   // [pieces channels x transform / decimation]
    for (std::int64_t j = 0; j < pieces; ++j)
      for (std::int64_t i = 0; i < rows; ++i)
        for (std::int64_t k = 0; k < kept_channels; ++k)
          coefficients[static_cast<std::size_t>(((j * rows + i) * kept_channels + k) * count + m)] = read(j * kept_channels + k, first_row + i);
  }
  std::vector<double> envelope(coefficients.size());
  for (std::size_t i = 0; i < coefficients.size(); ++i) envelope[i] = std::abs(coefficients[i]);
  std::vector<double> positions;
  for (std::int64_t m = 0; m < count; ++m) positions.insert(positions.end(), {std::sqrt(edges[2 * m] * edges[2 * m + 1]), edges[2 * m], edges[2 * m + 1]});
  out["coefficients/values"] = ops::OperationArray::of(std::move(coefficients), {pieces, rows, kept_channels, count});
  out["envelope/values"] = ops::OperationArray::of(std::move(envelope), {pieces, rows, kept_channels, count});
  out["grid/count"] = ops::OperationArray::of(std::vector<std::int64_t>{(samples + decimation - 1) / decimation}, {1});
  out["grid/spacing"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(decimation) * sample_spacing}, {1});
  out["bands/positions"] = ops::OperationArray::of(std::move(positions), {count, 3});
  return out;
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

// lane route-products-2. L-ME06 speedSpectrumOfModes: THE SPEED SPECTRUM of a cross-spectrum on modes x modes x frequency (speedspectrum::compute): the joint
// bank's graph factor designed over the modes' eigenvalues mu^2, its time factor on the transform of `transform_samples` at the rate the frequency line's spacing
// times it, evaluated at the line's bins above 0 Hz (the one-sided bins; the bin at 0 Hz has no speed). The values are read in place, one [modes x modes] matrix a
// bin (the first factor fastest). Gives the kinds present, the members' centres, the speed bins, and the four statistics [kinds x graph x time (or speed)] in C
// order (the product's first factor, time or speed, fastest). Cost: O(bins x modes^2 + kinds x graph x time x modes^2).
ops::OperationArrays speedSpectrumOfModes(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  namespace tb = timefilterbank;
  namespace gb = graphfilterbank;
  namespace ss = speedspectrum;
  const std::string what = "speed_spectrum: ";
  const std::vector<double> mu_values = ops::realsOf(reads.at("wavenumbers/values"), "the wavenumbers");
  const std::vector<std::int64_t> kind_values = ops::integersOf(reads.at("mode_kinds/values"), "the mode kinds");
  const std::vector<double> frequencies = ops::realsOf(reads.at("frequency/coordinates"), "the frequency line's points");
  const auto modes = static_cast<std::int64_t>(mu_values.size()), bins = static_cast<std::int64_t>(frequencies.size());
  if (static_cast<std::int64_t>(kind_values.size()) != modes) throw std::invalid_argument(what + "the mode kinds and the wavenumbers differ in length");
  const auto& spectra = reads.at("spectra/values");
  if (spectra.dtype != "complex128" || spectra.size() != modes * modes * bins)
    throw std::invalid_argument(what + "`spectra` is complex on modes x modes x frequency (" + std::to_string(modes * modes * bins) + " values), not " + spectra.dtype + " of " +
                                std::to_string(spectra.size()));
  const auto* values = static_cast<const std::complex<double>*>(spectra.data);
  ss::ModeSpectra mode_spectra;
  std::vector<double> kept;
  for (std::int64_t b = 0; b < bins; ++b) {
    if (!(frequencies[static_cast<std::size_t>(b)] > 0)) continue;
    kept.push_back(frequencies[static_cast<std::size_t>(b)]);
    Eigen::MatrixXd real_part(modes, modes), imaginary_part(modes, modes);
    for (std::int64_t j = 0; j < modes; ++j)
      for (std::int64_t i = 0; i < modes; ++i) {
        const std::complex<double> v = values[(b * modes + j) * modes + i];
        real_part(i, j) = v.real();
        imaginary_part(i, j) = v.imag();
      }
    mode_spectra.S.push_back(std::move(real_part));
    mode_spectra.Sq.push_back(std::move(imaginary_part));
  }
  if (kept.empty()) throw std::invalid_argument(what + "the frequency line has no bin above 0 Hz");
  mode_spectra.frequencies = Eigen::Map<const Eigen::VectorXd>(kept.data(), static_cast<Eigen::Index>(kept.size()));
  const std::vector<double>& frequency_spacing = ops::numbersOf(parameters, "spectra_factor_spacing");
  if (frequency_spacing.size() != 3 || !(frequency_spacing[2] > 0)) throw std::invalid_argument(what + "`spectra` lies on no product whose third factor is a frequency line with a spacing");
  const std::int64_t transform = wholeOf(parameters, "transform_samples");
  if (transform < 2) throw std::invalid_argument(what + "transform_samples is at least 2");
  const double rate = frequency_spacing[2] * static_cast<double>(transform);
  tb::Design design(tb::familyOf(ops::textOf(parameters, "family")), ops::numberOf(parameters, "gain"), tb::sidesOf(ops::textOf(parameters, "sides")));
  design.voices = static_cast<int>(wholeOf(parameters, "voices"));
  design.anchor = ops::numberOf(parameters, "anchor");
  design.cycles = ops::numberOf(parameters, "cycles");
  design.gamma = ops::numberOf(parameters, "gamma");
  design.timeBandwidth = ops::numberOf(parameters, "time_bandwidth");
  design.centres = ops::numbersOf(parameters, "centres");
  if (ops::hasParameter(parameters, "half_width")) design.halfWidth = ops::numberOf(parameters, "half_width");
  if (ops::hasParameter(parameters, "limits")) {
    const auto& limits = ops::numbersOf(parameters, "limits");
    design.limits = std::make_pair(limits.at(0), limits.at(1));
  }
  gb::DesignOptions graph_options;
  graph_options.voices = static_cast<int>(wholeOf(parameters, "graph_voices"));
  graph_options.numFilters = static_cast<int>(wholeOf(parameters, "graph_filters"));
  const Eigen::VectorXd mu = Eigen::Map<const Eigen::VectorXd>(mu_values.data(), static_cast<Eigen::Index>(modes));
  ss::Options options;
  options.speedBins = static_cast<int>(wholeOf(parameters, "speed_bins"));
  options.speedMin = ops::numberOf(parameters, "speed_min");
  options.speedMax = ops::numberOf(parameters, "speed_max");
  ss::Result result;
  try {
    const gb::GraphFilterbank graph = gb::design(gb::familyOf(ops::textOf(parameters, "graph_family")), gb::Range::fromSpectrum(mu.array().square().matrix()), graph_options);
    const tb::TimeFilterbank time = tb::timeBank(design, static_cast<std::size_t>(transform), rate);
    result = ss::compute(graph, time, mu, std::vector<int>(kind_values.begin(), kind_values.end()), mode_spectra, options);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(what + e.what());
  }
  const auto kinds = static_cast<std::int64_t>(result.parts.size()), graph_count = static_cast<std::int64_t>(result.graphCentres.size()),
             time_count = static_cast<std::int64_t>(result.timeCentres.size()), speed_count = static_cast<std::int64_t>(result.speedCentres.size());
  const auto vector_of = [](const Eigen::VectorXd& v) { return std::vector<double>(v.data(), v.data() + v.size()); };
  const auto statistic = [&](auto pick, std::int64_t columns) {   // [kinds x graph x columns], C order
    std::vector<double> out(static_cast<std::size_t>(kinds * graph_count * columns));
    for (std::int64_t k = 0; k < kinds; ++k) {
      const Eigen::MatrixXd& m = pick(result.parts[static_cast<std::size_t>(k)]);
      for (std::int64_t g = 0; g < graph_count; ++g)
        for (std::int64_t c = 0; c < columns; ++c) out[static_cast<std::size_t>((k * graph_count + g) * columns + c)] = m(g, c);
    }
    return ops::OperationArray::of(std::move(out), {kinds * graph_count * columns});
  };
  std::vector<double> kind_codes, power, mode_counts;
  for (const auto& part : result.parts) {
    kind_codes.push_back(part.kind);
    power.push_back(part.power);
    mode_counts.push_back(part.modes);
  }
  ops::OperationArrays out;
  out["kinds/positions"] = ops::OperationArray::of(std::move(kind_codes), {kinds});
  out["graph_members/positions"] = ops::OperationArray::of(vector_of(result.graphCentres), {graph_count});
  out["time_members/positions"] = ops::OperationArray::of(vector_of(result.timeCentres), {time_count});
  out["speeds/positions"] = ops::OperationArray::of(vector_of(result.speedCentres), {speed_count});
  out["speeds/edges"] = ops::OperationArray::of(vector_of(result.speedEdges), {speed_count + 1});
  out["energy/values"] = statistic([](const ss::Part& p) -> const Eigen::MatrixXd& { return p.tileEnergy; }, time_count);
  out["energy/power"] = ops::OperationArray::of(std::move(power), {kinds});
  out["energy/modes"] = ops::OperationArray::of(std::move(mode_counts), {kinds});
  out["tile_speed/values"] = statistic([](const ss::Part& p) -> const Eigen::MatrixXd& { return p.tileSpeed; }, time_count);
  out["quadrature/values"] = statistic([](const ss::Part& p) -> const Eigen::MatrixXd& { return p.quadrature; }, time_count);
  out["histogram/values"] = statistic([](const ss::Part& p) -> const Eigen::MatrixXd& { return p.histogram; }, speed_count);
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
    auto spectra = std::make_shared<ops::ArrayCallable>();   // lane loop-wiring
    spectra->call = &chunkSpectraOfPieces;
    ops::bindOperationCallable("L-B01", "C++", "chunkSpectraOfPieces", std::move(spectra));
    auto analysis = std::make_shared<ops::ArrayCallable>();   // lane loop-wiring
    analysis->call = &bandCoefficientsOfPieces;
    ops::bindOperationCallable("L-B02", "C++", "bandCoefficientsOfPieces", std::move(analysis));
    auto filter_gain = std::make_shared<ops::ArrayCallable>();   // lane route-products
    filter_gain->call = filterGainOnLine;
    ops::bindOperationCallable("L-T01", "C++", "filterGainOnLine", std::move(filter_gain));
    auto speed_spectrum = std::make_shared<ops::ArrayCallable>();   // lane route-products-2
    speed_spectrum->call = speedSpectrumOfModes;
    ops::bindOperationCallable("L-ME06", "C++", "speedSpectrumOfModes", std::move(speed_spectrum));
  });
}

}  // namespace nxr::spectral
