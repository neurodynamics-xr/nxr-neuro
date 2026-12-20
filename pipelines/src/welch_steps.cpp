// nxr-pipelines — THE WELCH NODES (docs/specs/2026-11-17-definition-outputs.md, section 5): the spectra as pure nodes of nxr::expression::registry(), grouped names, each a thin
// wrapper of the maths of compute/ (nxr::spectral::welch, nxr::operators::linearMap): the same function a test calls directly.
//
//   welch.psd          accumulate  x [channels x samples] (+ `exclude`: the recording's bad segments)  ->  psd [channels x bins], one-sided, described as a statistic
//   operators.linear_map  chunk       x + a stored [2 x C] operator (its rows a_x, a_y)  ->  z = a_x.X + i a_y.X, one complex series (pointwise, a linear map)
//   fft.spectrum       chunk       x -> the block's one-sided spectrum, complex channels x bins (axis block)
//   welch.complex_psd  accumulate  z  ->  psd [1 x n], TWO-SIDED on the signed frequency line (+f: the pair turning from x towards y)
//
// A node describes what its values ARE (`Array::meta["describe"]`: measure, method, axes with the frequency line, the segment tiling, the scaling record, the unit, the options it
// resolved); the definition says where they are stored (`outputs:`) and io writes them. A node knows no id, name or path: what it needs of the operator it is handed as an array
// (the runner reads it) and as the facts of its port.
#include "nxr/pipelines/welch_steps.h"

#include <cmath>
#include <complex>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>

#include <Eigen/Dense>

#include "nxr/expression/node.h"
#include "nxr/pipelines/spectral_record.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include "nxr/linear_algebra/kernel_application.h"
#include "nxr/linear_algebra/linear_map.h"
#include "nxr/pipelines/meeg.h"
#include "nxr/linear_algebra/congruence.h"
#include "nxr/signal/chunk_transform.h"
#include "nxr/signal/polarisation.h"
#include "nxr/signal/spectral.h"
#include "nxr/signal/fourier.h"
#include "nxr/grids/addresses.h"
#include "nxr/grids/selection.h"

namespace nxr::pipelines::expression {

namespace ng = nxr::expression;
namespace nw = nxr::spectral::welch;
using nxr::expression::Json;

namespace {
constexpr const char* kSq = "\xc2\xb2";   // ²

using RowMajor = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

nw::Window window_of(const std::string& s) {
  if (s == "hann") return nw::Window::Hann;
  if (s == "hamming") return nw::Window::Hamming;
  if (s == "blackman") return nw::Window::Blackman;
  if (s == "rectangular") return nw::Window::Rectangular;
  ng::refuse("window is hann, hamming, blackman or rectangular (got '" + s + "')");
}
nw::Detrend detrend_of(const std::string& s) {
  if (s == "none") return nw::Detrend::None;
  if (s == "constant") return nw::Detrend::Constant;
  if (s == "linear") return nw::Detrend::Linear;
  ng::refuse("detrend is none, constant or linear (got '" + s + "')");
}
nw::Scaling scaling_of(const std::string& s) {
  if (s == "density") return nw::Scaling::Density;
  if (s == "spectrum") return nw::Scaling::Spectrum;
  if (s == "chain") return nw::Scaling::Chain;
  if (s == "brainstorm_2018") return nw::Scaling::Brainstorm2018;
  ng::refuse("scaling is density, spectrum, chain or brainstorm_2018 (got '" + s + "')");
}
std::string window_name(nw::Window w) { return w == nw::Window::Hann ? "hann" : w == nw::Window::Hamming ? "hamming" : w == nw::Window::Blackman ? "blackman" : "rectangular"; }
std::string detrend_name(nw::Detrend d) { return d == nw::Detrend::None ? "none" : d == nw::Detrend::Constant ? "constant" : "linear"; }
std::string scaling_name(nw::Scaling s) { return s == nw::Scaling::Density ? "density" : s == nw::Scaling::Spectrum ? "spectrum" : s == nw::Scaling::Chain ? "chain" : "brainstorm_2018"; }

// the parameters, each with its meaning, default and unit (the definition's `parameters:` repeat them; `run psd --help` lists them)
std::vector<ng::ParamSpec> welch_parameters() {
  return {
      {"segment_seconds", Json(4.0), "the segment's length in seconds (under segment_rule tile it snaps to the nearest 2^k samples)", "s", {}, false},
      {"segment_samples", Json(), "the segment's length in samples (wins over segment_seconds; under tile a power of two)", "samples", {}, true},
      {"segment_rule", Json("tile"), "how the segment's length becomes samples: tile = a tile of the line (2^k samples; the span snaps to its grid) | round = round(seconds x fs) from the span's start (Brainstorm, scipy) | even = as round, made even (nxr's chain)", "-", {"tile", "round", "even"}, false},
      {"overlap", Json(0.5), "the fraction of a segment shared with the next, in [0, 1): the hop is n - floor(n x overlap)", "fraction", {}, false},
      {"window", Json("hamming"), "the taper of each segment", "-", {"hann", "hamming", "blackman", "rectangular"}, false},
      {"periodic", Json(false), "the DFT-even form of the window (scipy, nxr) rather than the symmetric one (MATLAB's hamming(n), Brainstorm)", "-", {}, false},
      {"detrend", Json("constant"), "what is removed from each segment before windowing", "-", {"none", "constant", "linear"}, false},
      {"scaling", Json("density"), "density = power per Hz | spectrum = power | chain = per sample, per bin (nxr's spectral chain) | brainstorm_2018 = |2 X / n|^2 at every bin (Brainstorm's bst_psd of its 2018-10-12 release, measure power; a real recording only)", "-", {"density", "spectrum", "chain", "brainstorm_2018"}, false},
      {"bad_segments", Json("exclude"), "exclude = a segment touching one of the recording's bad segments is left out | ignore = every segment is kept", "-", {"exclude", "ignore"}, false},
  };
}

std::optional<double> opt_double(const Json& p, const char* k) { return p.contains(k) && p[k].is_number() ? std::optional<double>(p[k].get<double>()) : std::nullopt; }
std::optional<std::int64_t> opt_int(const Json& p, const char* k) { return p.contains(k) && p[k].is_number() ? std::optional<std::int64_t>(p[k].get<std::int64_t>()) : std::nullopt; }

// what the parameters resolve to at a sampling rate: the Welch options and the grid the span snaps to
struct Resolved {
  nw::WelchOptions wo;
  int level = 0;
  std::string rule;
  bool exclude = true;
};
Resolved resolve(const Json& p, double sfreq) {
  Resolved r;
  r.wo.sfreq = sfreq;
  r.wo.overlap = p.value("overlap", 0.5);
  r.wo.window = window_of(p.value("window", std::string("hamming")));
  r.wo.periodic = p.value("periodic", false);
  r.wo.detrend = detrend_of(p.value("detrend", std::string("constant")));
  r.wo.scaling = scaling_of(p.value("scaling", std::string("density")));
  r.rule = p.value("segment_rule", std::string("tile"));
  const std::string bs = p.value("bad_segments", std::string("exclude"));
  if (bs != "exclude" && bs != "ignore") ng::refuse("bad_segments is exclude or ignore (got '" + bs + "')");
  r.exclude = bs == "exclude";
  const nw::Segment seg = nw::segmentFor(r.rule, opt_double(p, "segment_seconds"), opt_int(p, "segment_samples"), std::nullopt, sfreq, r.wo.overlap);
  r.wo.segmentSamples = seg.samples;
  r.level = seg.level;
  if (r.wo.segmentSamples < 2) ng::refuse("a segment holds at least 2 samples");
  return r;
}
std::int64_t hop_of(const nw::WelchOptions& wo) {
  const std::int64_t n = static_cast<std::int64_t>(wo.segmentSamples);
  return n - static_cast<std::int64_t>(std::floor(static_cast<double>(n) * wo.overlap));
}

// WHAT AN ACCUMULATING WELCH NODE READS OF A BLOCK: its own columns and, after them, the right overlap (a segment family's n - 1 samples), cut short where the span ends (a segment
// never reaches past it); `good` one flag a column (every one when the run keeps bad segments); `first` the block's position on the segment grid, counted from the span's first sample.
struct Window {
  Eigen::Index width = 0, own = 0;
  std::int64_t first = 0;
  std::vector<std::uint8_t> good;
};
Window overlap_window(const ng::Block& b, const ng::Place& at, bool exclude) {
  Window w;
  const std::int64_t after = std::max<std::int64_t>(0, std::min<std::int64_t>(b.right, at.end - (at.first + at.n)));
  w.own = b.own(); w.width = b.own() + after; w.first = at.first - at.origin;
  w.good.assign(static_cast<std::size_t>(w.width), 1);
  if (exclude) {
    if (at.good && !at.good->empty()) std::copy(at.good->begin(), at.good->end(), w.good.begin());
    if (at.good_after && !at.good_after->empty()) std::copy(at.good_after->begin(), at.good_after->begin() + static_cast<std::ptrdiff_t>(std::min<std::int64_t>(after, static_cast<std::int64_t>(at.good_after->size()))), w.good.begin() + w.own);
  }
  return w;
}
// the window's columns of a block as [rows x width] doubles
Eigen::MatrixXd window_real(const ng::Block& b, const Window& w) {
  const Eigen::Map<const RowMajor> all(b.re.data(), b.rows, b.width);
  return all.middleCols(b.left, w.width).cast<double>();
}
Eigen::MatrixXcd window_complex(const ng::Block& b, const Window& w) {
  const Eigen::Map<const RowMajor> re(b.re.data(), b.rows, b.width), im(b.im.data(), b.rows, b.width);
  Eigen::MatrixXcd z(b.rows, w.width);
  for (Eigen::Index i = 0; i < b.rows; ++i)
    for (Eigen::Index t = 0; t < w.width; ++t) z(i, t) = std::complex<double>(re(i, b.left + t), b.complex() ? im(i, b.left + t) : 0.0f);
  return z;
}
// the own columns of a block as [rows x own] doubles
Eigen::MatrixXd own_real(const ng::Block& b) {
  const Eigen::Map<const RowMajor> all(b.re.data(), b.rows, b.width);
  return all.middleCols(b.left, b.own()).cast<double>();
}

// the segment tiling a Welch run made: in samples of the recording's line, `first` the span's first sample
Json tiling_of(const nw::WelchOptions& wo, std::int64_t first, std::int64_t samples, std::int64_t segments, std::int64_t skipped) {
  return Json{{"unit", "samples"}, {"origin", first}, {"width", static_cast<std::int64_t>(wo.segmentSamples)}, {"hop", hop_of(wo)}, {"count", segments}, {"skipped", skipped}, {"end", first + samples}};
}
// the frequency line a one-sided Welch spectrum lies on: origin 0, spacing fs / n, n / 2 + 1 bins. When it IS the full line of a span of n = the segment's samples, it says so (`fft` {n, fs}), and the output declares it
// on its time line (the line is keyed by (time line, n, fs), made by the FFT operator: io's frequency_line)
Json fft_line(const nw::WelchOptions& wo, double df, std::int64_t bins) {
  Json l = Json{{"spacing", df}, {"origin", 0.0}, {"unit", "Hz"}, {"dimension", "frequency"}};
  const std::int64_t n = static_cast<std::int64_t>(wo.segmentSamples);
  if (n >= 2 && bins == n / 2 + 1) l["fft"] = Json{{"n", n}, {"fs", wo.sfreq}};
  return l;
}

Json options_of(const Resolved& r) {
  return Json{{"segment_rule", r.rule}, {"segment_samples", static_cast<std::int64_t>(r.wo.segmentSamples)}, {"hop_samples", hop_of(r.wo)}, {"overlap", r.wo.overlap},
              {"window", window_name(r.wo.window)}, {"window_form", r.wo.periodic ? "periodic" : "symmetric"}, {"detrend", detrend_name(r.wo.detrend)},
              {"scaling", scaling_name(r.wo.scaling)}, {"exclude_bad_segments", r.exclude}};
}
// what a spectrum's readers ask of its provenance: the resolution, the rate, the segments, and the scaling record a conversion needs
Json producer_of(const Resolved& r, std::int64_t segments, std::int64_t skipped, std::int64_t samples, std::int64_t bad, double df, const Json& scaling) {
  return Json{{"stage", "welch"}, {"segment_samples", static_cast<std::int64_t>(r.wo.segmentSamples)}, {"window_s", static_cast<double>(r.wo.segmentSamples) / r.wo.sfreq}, {"hop_samples", hop_of(r.wo)},
              {"overlap", r.wo.overlap}, {"segments", segments}, {"segments_skipped", skipped}, {"sfreq", r.wo.sfreq}, {"frequency_resolution_hz", df},
              {"excluded", r.exclude ? "bad segments" : "none"}, {"excluded_fraction", samples > 0 ? static_cast<double>(bad) / static_cast<double>(samples) : 0.0}, {"spectral_scaling", scaling}};
}
[[noreturn]] void no_segment(const Resolved& r, std::int64_t samples, std::int64_t skipped) {
  if (samples < static_cast<std::int64_t>(r.wo.segmentSamples))
    ng::refuse("the span holds " + std::to_string(samples) + " samples, fewer than one segment (" + std::to_string(r.wo.segmentSamples) + ")");
  ng::refuse("no whole segment of " + std::to_string(r.wo.segmentSamples) + " samples is free of the recording's bad segments (" + std::to_string(skipped) + " left out)");
}

ng::PortType statistic_port() {
  ng::PortType t;
  t.cls = ng::PortClass::constant;
  t.facts["cls"] = "statistic";
  return t;
}
const ng::PortType& streamed_real(const ng::Types& in, const char* port, const char* who) {
  const auto it = in.find(port);
  if (it == in.end()) ng::refuse(std::string(who) + ": port '" + port + "' is not given");
  const ng::PortType& t = it->second;
  if (!t.streamed() || t.axis != ng::Axis::samples) ng::refuse(std::string(who) + ": '" + port + "' is a recording's samples (a streamed field), not " + (t.streamed() ? "frames" : "an array"));
  if (!t.sfreq || !(*t.sfreq > 0)) ng::refuse(std::string(who) + ": '" + port + "' has no sampling rate");
  return t;
}

// the rows' axis of a statistic: a region map's rows are the members of its partition, named by their number in it (the axis's `values`), never a selection
// axis (values over a selection's members would be a measurement); other rows are channels
Json row_axis(const std::string& name, std::int64_t n, const std::string& partition) {
  Json a = Json{{"name", name}, {"size", n}};
  if (partition.empty()) return a;
  Json v = Json::array();
  for (std::int64_t k = 0; k < n; ++k) v.push_back(Json{{"name", "member " + std::to_string(k)}, {"member", k}});   // the partition's member number (its id differs between packages: compared across a cohort, it is left out)
  a["values"] = std::move(v);
  return a;
}

// ── welch.psd ────────────────────────────────────────────────────────────────────────────────────────────────────

struct PsdPrepared {
  Resolved r;
  std::string unit;   // the recording's unit; empty: "channel unit"
  std::string row_axis = "channel";   // "region" for the rows of a region map (operators.linear_map's)
  std::string regions;                 // the region map's partition (its to_selection_id): each region named as a member of it
};
struct PsdState {
  std::optional<nw::Welch> w;   // made with the first block: its rows are the channels
  std::int64_t first = -1, samples = 0, bad = 0;
};

// THE PSD'S TYPE (#344): a statistic of Welch on the recording's channels x a frequency line made from the recording's time line (its rate; the unit Hz), OF the recording's quantity,
// its unit the recording's squared (per Hz for a density). Typed only when the recording is (its factors are the stored ones the rows describe); else left to the checker as before.
// The two-sided PSD of ONE complex series (#432) is typed the same way: its rows are the one series the node reads (a one-point manifold it makes: the rotary pair, not the
// recording's channels), its line the SIGNED frequency line, ascending from -floor(n / 2) rate / n (the bins of a segment of n samples, shifted as the values are).
static void type_psd(ng::PortType& t, const ng::PortType& x, const Resolved& r, bool two_sided = false) {
  if (!x.typed || x.domain.factors.size() < 2) return;
  t.typed = true;
  t.cls = ng::PortClass::statistic;
  t.quantity = "welch";
  t.value = ng::ValueType::real;
  const double n = static_cast<double>(r.wo.segmentSamples), origin = two_sided ? -std::floor(n / 2.0) * *x.sfreq / n : 0.0;
  const ng::ManifoldRef rows = two_sided ? ng::made("pair", "psd.pair", ng::ManifoldKind::points) : x.domain.factors.front();
  t.domain.factors = {rows, ng::made_line("frequency", "psd.frequency", "Hz", origin, x.sfreq, x.domain.factors.back(), "segment_transform")};   // not a "transform": a statistic is no value a chunk makes once per block
  t.of = ng::OfType{x.quantity, x.res, x.domain};
  t.unit = (x.unit.empty() ? std::string("channel unit") : x.unit) + kSq + (r.wo.scaling == nw::Scaling::Density ? "/Hz" : "");
}

static ng::NodeSpec real_psd() {
  ng::NodeSpec n;
  n.name = "spectral.psd";
  n.kind = ng::Kind::accumulate;
  n.inputs = {{"x", "the recording: channels x samples (streamed, one chunk at a time)", false}, {"exclude", "the recording's bad segments (spans): a segment touching one is left out when bad_segments is exclude", true}};
  n.outputs = {{"psd", "the one-sided Welch power spectral density, channels x bins, a statistic over the segment partition", false}};
  n.parameters = welch_parameters();
  n.traits = ng::node_traits(ng::TimeBehaviour::stateful, ng::Precision::float64, ng::OutputPrecision::float64,
                             "a segment belongs to the block that holds its start and reads the right overlap (nothing is carried but the sums, folded in time order); the sum over the segments is accumulated in double and finished once");
  n.matches = "scipy.signal.welch, Brainstorm's bst_psd and nxr's spectral chain (the named presets of the pipeline psd); compute nxr::spectral::welch::Welch";
  n.description = "the Welch power spectral density of every channel, streaming: segments (a tile of 2^k samples, or Brainstorm's or scipy's rule) are detrended, windowed, transformed and averaged; a segment touching a bad sample is left out";
  n.plan = [](const ng::Types& in, const Json& p) {
    const ng::PortType& x = streamed_real(in, "x", "spectral.psd");
    if (x.value != ng::ValueType::real) ng::refuse("spectral.psd: x is a real recording or one complex series");
    const Resolved r = resolve(p, *x.sfreq);
    ng::Planned out;
    out.out["psd"] = statistic_port();
    out.out["psd"].rows = x.rows;
    type_psd(out.out["psd"], x, r);
    out.align = r.level > 0 ? (std::int64_t(1) << r.level) : 0;   // a tile segment starts on the line's grid: the span snaps to level k
    out.overlap = static_cast<std::int64_t>(r.wo.segmentSamples) - 1;   // a segment family reads n - 1 samples past its block (the right overlap)
    return out;
  };
  n.prepare = [](const ng::Types& in, const ng::Arrays&, const Json& p, ng::Shared&) {
    const ng::PortType& x = in.at("x");
    PsdPrepared pr;
    pr.r = resolve(p, *x.sfreq);
    try { nw::Welch probe(1, pr.r.wo); } catch (const std::invalid_argument& e) { ng::refuse(e.what()); }
    pr.unit = x.unit;
    if (x.facts.contains("operator") && x.facts["operator"].is_object() && x.facts["operator"].value("kind", std::string()) == "region map") {
      pr.row_axis = "region";
      pr.regions = x.facts["operator"].value("to_selection_id", std::string());
    }
    return std::any(std::move(pr));
  };
  n.start = [](const std::any& prepared) {
    (void)prepared;
    return std::any(PsdState{});
  };
  n.step = [](const std::any& prepared, std::any state, const ng::Blocks& in, std::int64_t, const ng::Place& at) {
    const PsdPrepared& pr = std::any_cast<const PsdPrepared&>(prepared);
    PsdState& s = std::any_cast<PsdState&>(state);
    const ng::Block& b = in.at("x");
    const Window win = overlap_window(b, at, pr.r.exclude);
    const Eigen::MatrixXd chunk = window_real(b, win);
    if (s.first < 0) s.first = at.first;
    if (!s.w) s.w.emplace(static_cast<int>(b.rows), pr.r.wo);
    s.w->add(chunk, win.good, win.first, win.own);
    s.samples += b.own();
    if (pr.r.exclude && at.good) for (const auto g : *at.good) if (!g) ++s.bad;
    return std::make_pair(ng::Blocks{}, std::move(state));
  };
  n.finish = [](const std::any& prepared, std::any state) {
    const PsdPrepared& pr = std::any_cast<const PsdPrepared&>(prepared);
    const PsdState& s = std::any_cast<const PsdState&>(state);
    if (!s.w) ng::refuse("spectral.psd: no sample was read");
    const nw::WelchResult res = s.w->result();
    if (res.segments == 0) no_segment(pr.r, s.samples, res.segmentsSkipped);
    const std::int64_t C = res.psd.rows(), bins = res.psd.cols();
    const double df = bins > 1 ? res.frequencies[1] - res.frequencies[0] : 0.0;
    const bool density = pr.r.wo.scaling == nw::Scaling::Density;
    const std::string base = (pr.unit.empty() ? std::string("channel unit") : pr.unit) + kSq;
    ng::Array a;
    a.rows = C; a.cols = bins;
    a.data.resize(static_cast<std::size_t>(C * bins));
    for (std::int64_t c = 0; c < C; ++c) for (std::int64_t k = 0; k < bins; ++k) a.data[static_cast<std::size_t>(c * bins + k)] = res.psd(c, k);
    Json o = options_of(pr.r);
    a.meta["describe"] = Json{
        {"measure", density ? "power_density" : "power"}, {"method", "welch"}, {"label", "welch"}, {"precision", "float32"},
        {"unit", density ? base + "/Hz" : base},
        {"axes", Json::array({row_axis(pr.row_axis, C, pr.regions), Json{{"name", "frequency"}, {"size", bins}, {"line", fft_line(pr.r.wo, df, bins)}}})},
        {"tiling", tiling_of(pr.r.wo, s.first, s.samples, res.segments, res.segmentsSkipped)},
        {"n_members", res.segments}, {"members_skipped", res.segmentsSkipped},
        {"scaling", spectral_scaling_record(pr.r.wo, df, base)},
        {"producer", producer_of(pr.r, res.segments, res.segmentsSkipped, s.samples, s.bad, df, spectral_scaling_record(pr.r.wo, df, base))},
        {"options", o},
        {"description", "the sensor PSD (Welch, " + window_name(pr.r.wo.window) + " windows of " + std::to_string(pr.r.wo.segmentSamples) + " samples, overlap " + std::to_string(pr.r.wo.overlap) +
                        (pr.r.exclude ? "; the recording's bad segments left out" : "") + ")"},
        {"bad_samples", s.bad}};
    return ng::Arrays{{"psd", std::move(a)}};
  };
  return n;
}

// ── operators.linear_map ──────────────────────────────────────────────────────────────────────────────────────────────────
// A LINEAR MAP OF THE CHANNELS, sample by sample (pointwise): a stored operator over the recording's channels applied to every column. Two readings, by the operator's kind:
//   a rotation plane (two rows a_x, a_y)   ->  z = a_x.X + i a_y.X: ONE complex series (the rotary pair)
//   any other operator (a region map, ...)  ->  y = A X: one real series a row (a region map's rows are its regions' signals; the map's per-region offsets are constants it does not add:
//                                              the Welch detrend and a band-pass remove them)

struct PairPrepared {
  bool pair = true;                    // a rotation plane: one complex series; else each row a real series
  Eigen::MatrixXcd weights;            // pair: [1 x M], the row a_x + i a_y
  Eigen::MatrixXd rows;                // else: [R x M]
  std::vector<std::int32_t> channels;  // the recording's channels the operator's columns are over
};
// the operator's kind, as the found row gives it ("" for an operator a node made)
std::string operator_kind(const ng::PortType& op) {
  if (op.facts.contains("value") && op.facts["value"].is_object() && op.facts["value"].contains("row") && op.facts["value"]["row"].is_object())
    return op.facts["value"]["row"].value("kind", std::string());
  return op.quantity;
}
// a rotation plane: a STORED operator of that kind, or a stored one with no kind (the planes rotary_psd stores); an operator made in the graph (spectral.mode_analysis's serving
// operator) carries no stored row and is a plain linear map unless its type says it is a plane
bool is_pair(const ng::PortType& op) {
  const bool stored = op.facts.contains("value") && op.facts["value"].is_object() && op.facts["value"].contains("row") && op.facts["value"]["row"].is_object();
  const std::string k = operator_kind(op);
  return k == "rotation plane" || (stored && k.empty());
}

ng::NodeSpec linear_map() {
  ng::NodeSpec n;
  n.name = "operators.linear_map";
  n.kind = ng::Kind::chunk;
  n.inputs = {{"x", "the recording: channels x samples (streamed)", false}, {"operator", "a stored operator over the channels: a rotation plane (2 rows a_x, a_y: the plane's x and y) or any other (a region map: one row a region)", false}};
  n.outputs = {{"z", "a rotation plane: z = a_x.X + i a_y.X, one complex series (+f the pair turning from x towards y); another operator: y = A X, one real series a row", false}};
  n.traits = ng::node_traits(ng::TimeBehaviour::pointwise, ng::Precision::float64, ng::OutputPrecision::follows_input, "each sample is mapped on its own: a linear map of the channels, so any block split gives the same values; stored as float32 for float32 input");
  n.linear_map = true;
  n.matches = "nxr.timefreq (the complex series of a rotary pair); Brainstorm's scout time series of a region map (bst_scout_value's PCA, before the spectrum); compute nxr::operators::linearMap";
  n.description = "a linear map of the channels: the complex series of a rotary pair (x + i y), or the rows of another operator (a region map's region signals)";
  n.plan = [](const ng::Types& in, const Json&) {
    const ng::PortType& x = streamed_real(in, "x", "operators.linear_map");
    if (x.value != ng::ValueType::real) ng::refuse("operators.linear_map: x is a real series");
    const auto op = in.find("operator");
    if (op == in.end() || op->second.cls != ng::PortClass::operator_) ng::refuse("operators.linear_map: operator is a stored operator");
    ng::Planned out;
    ng::PortType z = x;
    z.unit = "(operator output)";
    z.facts = Json::object();
    if (is_pair(op->second)) {
      z.value = ng::ValueType::complex;
      z.rows = 1;
      z.on = "pair";
      z.facts["pair"] = op->second.facts.contains("value") ? op->second.facts["value"]["row"] : Json();   // the operator's row, for the node after it to describe its spectrum
    } else {
      const Json row = op->second.facts.contains("value") && op->second.facts["value"].is_object() ? op->second.facts["value"].value("row", Json()) : Json();
      z.rows = row.is_object() && row.contains("n_rows") && row["n_rows"].is_number() ? row["n_rows"].get<std::int64_t>() : 0;
      z.on = "rows";
      z.facts["operator"] = row;     // the operator's row: its kind and its target selection (a region map's partition), for the nodes after it
      z.domain = {};                 // rows of the operator's target, not the channels: checked by the nodes' plans
      z.typed = false;
    }
    out.out["z"] = z;
    return out;
  };
  n.prepare = [](const ng::Types& in, const ng::Arrays& constants, const Json&, ng::Shared&) {
    const auto it = constants.find("operator");
    if (it == constants.end() || it->second.meta.value("placeholder", false)) ng::refuse("operators.linear_map: the operator's matrix was not handed over");
    const ng::Array& a = it->second;
    PairPrepared p;
    p.pair = is_pair(in.at("operator"));
    const Eigen::MatrixXd rows = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(a.data.data(), a.rows, a.cols);
    if (p.pair) {
      if (a.rows != 2) ng::refuse("operators.linear_map: the stored operator is two rows (a_x, a_y: the real and imaginary parts of one complex row) (the operator has " + std::to_string(a.rows) + ")");
      p.weights.resize(1, a.cols);
      for (Eigen::Index c = 0; c < a.cols; ++c) p.weights(0, c) = std::complex<double>(rows(0, c), rows(1, c));
    } else {
      if (a.rows < 1) ng::refuse("operators.linear_map: the operator has no row");
      p.rows = rows;
    }
    for (const auto& c : a.meta.value("channels", Json::array())) p.channels.push_back(c.get<std::int32_t>());
    if (static_cast<std::int64_t>(p.channels.size()) != a.cols) ng::refuse("operators.linear_map: the operator's channels (" + std::to_string(p.channels.size()) + ") are not its columns (" + std::to_string(a.cols) + ")");
    return std::any(std::move(p));
  };
  n.chunk = [](const std::any& prepared, const ng::Blocks& in, std::int64_t keep, const ng::Place&) {
    const PairPrepared& p = std::any_cast<const PairPrepared&>(prepared);
    const ng::Block& b = in.at("x");
    const std::int64_t kl = std::min(keep, b.left), kr = std::min(keep, b.right), w = b.own() + kl + kr, c0 = b.left - kl;
    const Eigen::Map<const RowMajor> all(b.re.data(), b.rows, b.width);
    Eigen::MatrixXd X(static_cast<Eigen::Index>(p.channels.size()), w);
    for (std::size_t i = 0; i < p.channels.size(); ++i) {
      if (p.channels[i] < 0 || p.channels[i] >= b.rows) ng::refuse("operators.linear_map: a channel of the operator is outside the recording's channels");
      X.row(static_cast<Eigen::Index>(i)) = all.row(p.channels[i]).segment(c0, w).cast<double>();
    }
    if (!p.pair) {
      const Eigen::MatrixXd y = nxr::operators::linearMap(p.rows, X);   // a real operator: one real series a row
      ng::Block o{y.rows(), w, kl, kr, std::vector<float>(static_cast<std::size_t>(y.rows() * w)), {}};
      for (Eigen::Index r = 0; r < y.rows(); ++r) for (std::int64_t t = 0; t < w; ++t) o.re[static_cast<std::size_t>(r * w + t)] = static_cast<float>(y(r, t));
      return ng::Blocks{{"z", std::move(o)}};
    }
    const Eigen::MatrixXcd z = nxr::operators::linearMap(p.weights, X);
    ng::Block o{1, w, kl, kr, std::vector<float>(static_cast<std::size_t>(w)), std::vector<float>(static_cast<std::size_t>(w))};
    for (std::int64_t t = 0; t < w; ++t) { o.re[static_cast<std::size_t>(t)] = static_cast<float>(z(0, t).real()); o.im[static_cast<std::size_t>(t)] = static_cast<float>(z(0, t).imag()); }
    return ng::Blocks{{"z", std::move(o)}};
  };
  return n;
}

// ── welch.complex_psd ────────────────────────────────────────────────────────────────────────────────────────────

struct CPrepared {
  Resolved r;
  Json pair;   // the operator's row (name, id, params_json), from the port's facts
};
struct CState {
  nw::ComplexWelch w;
  std::int64_t first = -1, samples = 0, bad = 0;
};

static ng::NodeSpec complex_psd() {
  ng::NodeSpec n;
  n.name = "spectral.psd";
  n.kind = ng::Kind::accumulate;
  n.inputs = {{"x", "a complex series (one row): a rotary pair, streamed", false}, {"exclude", "the recording's bad segments (spans)", true}};
  n.outputs = {{"psd", "the two-sided Welch power spectral density of z on the signed frequency line, [1 x n], a statistic over the segment partition", false}};
  n.parameters = welch_parameters();
  n.traits = ng::node_traits(ng::TimeBehaviour::stateful, ng::Precision::float64, ng::OutputPrecision::float64,
                             "a segment belongs to the block that holds its start and reads the right overlap (nothing is carried but the sums, folded in time order); accumulated in double and finished once");
  n.matches = "scipy.signal.welch(z, return_onesided=False), the frequencies ascending (nxr.timefreq.psd of a complex series); compute nxr::spectral::welch::ComplexWelch";
  n.description = "the two-sided Welch power spectral density of a complex series, streaming: no bin is doubled; +f is the pair turning from x towards y";
  n.plan = [](const ng::Types& in, const Json& p) {
    const ng::PortType& z = streamed_real(in, "x", "spectral.psd");
    if (z.value != ng::ValueType::complex || z.rows != 1) ng::refuse("spectral.psd: a complex x is one series (one row)");
    const Resolved r = resolve(p, *z.sfreq);
    ng::Planned out;
    out.out["psd"] = statistic_port();
    out.out["psd"].rows = 1;
    type_psd(out.out["psd"], z, r, true);
    out.align = r.level > 0 ? (std::int64_t(1) << r.level) : 0;
    out.overlap = static_cast<std::int64_t>(r.wo.segmentSamples) - 1;   // a segment family reads n - 1 samples past its block (the right overlap)
    return out;
  };
  n.prepare = [](const ng::Types& in, const ng::Arrays&, const Json& p, ng::Shared&) {
    const ng::PortType& z = in.at("x");
    CPrepared pr;
    pr.r = resolve(p, *z.sfreq);
    pr.pair = z.facts.value("pair", Json());
    try { nw::ComplexWelch probe(1, pr.r.wo); } catch (const std::invalid_argument& e) { ng::refuse(e.what()); }
    return std::any(std::move(pr));
  };
  n.start = [](const std::any& prepared) { return std::any(CState{nw::ComplexWelch(1, std::any_cast<const CPrepared&>(prepared).r.wo)}); };
  n.step = [](const std::any& prepared, std::any state, const ng::Blocks& in, std::int64_t, const ng::Place& at) {
    const CPrepared& pr = std::any_cast<const CPrepared&>(prepared);
    CState& s = std::any_cast<CState&>(state);
    const ng::Block& b = in.at("x");
    const Window win = overlap_window(b, at, pr.r.exclude);
    const Eigen::MatrixXcd z = window_complex(b, win);
    if (s.first < 0) s.first = at.first;
    s.w.add(z, win.good, win.first, win.own);
    s.samples += b.own();
    if (pr.r.exclude && at.good) for (const auto g : *at.good) if (!g) ++s.bad;
    return std::make_pair(ng::Blocks{}, std::move(state));
  };
  n.finish = [](const std::any& prepared, std::any state) {
    const CPrepared& pr = std::any_cast<const CPrepared&>(prepared);
    const CState& s = std::any_cast<const CState&>(state);
    const nw::ComplexWelchResult res = s.w.result();
    if (res.segments == 0) no_segment(pr.r, s.samples, res.segmentsSkipped);
    const std::int64_t bins = res.psd.cols();
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples), f0 = res.frequencies[0];
    const bool density = pr.r.wo.scaling == nw::Scaling::Density;
    const std::string base = std::string("(operator output)") + kSq;
    ng::Array a;
    a.rows = 1; a.cols = bins;
    a.data.resize(static_cast<std::size_t>(bins));
    for (std::int64_t k = 0; k < bins; ++k) a.data[static_cast<std::size_t>(k)] = res.psd(0, k);
    const std::string oname = pr.pair.is_object() ? pr.pair.value("name", std::string()) : std::string();
    Json pair_value = Json{{"name", oname}};
    Json options = options_of(pr.r);
    Json band;
    if (pr.pair.is_object() && pr.pair.contains("params_json") && pr.pair["params_json"].is_string()) {
      const Json pj = Json::parse(pr.pair["params_json"].get<std::string>(), nullptr, false);
      if (pj.is_object() && pj.contains("band")) band = pj["band"];
    }
    if (pr.pair.is_object() && pr.pair.contains("id")) pair_value["operator_id"] = pr.pair["id"];
    options["input"] = Json{{"operator", oname}, {"operator_id", pair_value.value("operator_id", Json())}, {"rows", Json::array({"x", "y"})}, {"band", band}};
    options["sides"] = "two";
    a.meta["describe"] = Json{
        {"measure", density ? "power_density" : "power"}, {"method", "welch"}, {"label", "welch"}, {"precision", "float32"},
        {"unit", density ? base + "/Hz" : base},
        {"axes", Json::array({Json{{"name", "pair"}, {"size", 1}, {"values", Json::array({pair_value})}},
                              Json{{"name", "frequency"}, {"size", bins}, {"line", Json{{"spacing", df}, {"origin", f0}, {"unit", "Hz"}, {"dimension", "frequency"}}}}})},
        {"tiling", tiling_of(pr.r.wo, s.first, s.samples, res.segments, res.segmentsSkipped)},
        {"n_members", res.segments}, {"members_skipped", res.segmentsSkipped},
        {"scaling", spectral_scaling_record(pr.r.wo, df, base)},
        {"producer", producer_of(pr.r, res.segments, res.segmentsSkipped, s.samples, s.bad, df, spectral_scaling_record(pr.r.wo, df, base))},
        {"options", options},
        {"description", "the rotary spectrum through " + oname + ": the two-sided Welch PSD of z = x + i y (the operator's two rows applied to the channels), +f the pair turning from x towards y (" +
                        window_name(pr.r.wo.window) + " windows of " + std::to_string(pr.r.wo.segmentSamples) + " samples, overlap " + std::to_string(pr.r.wo.overlap) + (pr.r.exclude ? "; the recording's bad segments left out" : "") + ")"},
        {"bad_samples", s.bad}};
    return ng::Arrays{{"psd", std::move(a)}};
  };
  return n;
}

// ── spectral.psd: the Welch PSD of a real recording (one-sided, per channel) or of one complex series (two-sided, on the signed line) — ONE node, the C++ function `psd` of either input ──────────────────────────
ng::NodeSpec welch_psd() {
  ng::NodeSpec n = real_psd();
  const ng::NodeSpec c = complex_psd();
  n.inputs = {{"x", "the series, streamed one chunk at a time: a recording (channels x samples, real: the one-sided PSD of every channel) or ONE complex series (a rotary pair: the two-sided PSD on the signed line)", false},
              {"exclude", "the recording's bad segments (spans): a segment touching one is left out when bad_segments is exclude", true}};
  n.outputs = {{"psd", "the Welch power spectral density, a statistic over the segment partition: one-sided channels x bins for a real x, two-sided [1 x n] on the signed frequency line for a complex x", false}};
  n.matches += "; for a complex x: " + c.matches;
  n.description += "; a complex series (one row) gives the two-sided PSD, no bin doubled, +f the pair turning from x towards y";
  const auto plan_r = n.plan, plan_c = c.plan;
  n.plan = [plan_r, plan_c](const ng::Types& in, const Json& p) {
    const auto x = in.find("x");
    return x != in.end() && x->second.value == ng::ValueType::complex ? plan_c(in, p) : plan_r(in, p);
  };
  const auto prep_r = n.prepare, prep_c = c.prepare;
  n.prepare = [prep_r, prep_c](const ng::Types& in, const ng::Arrays& k, const Json& p, ng::Shared& sh) {
    return in.at("x").value == ng::ValueType::complex ? prep_c(in, k, p, sh) : prep_r(in, k, p, sh);
  };
  const auto start_r = n.start, start_c = c.start;
  n.start = [start_r, start_c](const std::any& prepared) { return prepared.type() == typeid(CPrepared) ? start_c(prepared) : start_r(prepared); };
  const auto step_r = n.step, step_c = c.step;
  n.step = [step_r, step_c](const std::any& prepared, std::any state, const ng::Blocks& in, std::int64_t keep, const ng::Place& at) {
    return prepared.type() == typeid(CPrepared) ? step_c(prepared, std::move(state), in, keep, at) : step_r(prepared, std::move(state), in, keep, at);
  };
  const auto fin_r = n.finish, fin_c = c.finish;
  n.finish = [fin_r, fin_c](const std::any& prepared, std::any state) { return prepared.type() == typeid(CPrepared) ? fin_c(prepared, std::move(state)) : fin_r(prepared, std::move(state)); };
  return n;
}

// ── welch.source_band_power ─────────────────────────────────────────────────────────────────────────────────────
// The band power of a recording's SOURCES (the hand-wired `sourcepsd` it replaces): the channels' cross-spectral density accumulated per band (bins lo..hi Hz
// inclusive, mean over the band's bins), then diag(K Re(S) K^T) through the inverse kernel K, the orientations' power summed (nxr::spectral::welch::psd of a linear map). With
// normalisation relative, each band over the total (all bins, summed). Exactly Welch run on K x, at the cost of channels^2 per band.
struct SourceBandPrepared {
  Resolved r;
  Eigen::MatrixXd K;
  std::vector<std::int32_t> channels;
  int orientations = 3;
  std::vector<nw::BinGroup> groups;
  Json bands = Json::array();
  bool relative = false;
  std::string kernel, row_axis = "vertex", unit = std::string("A\xc2\xb2\xc2\xb7m\xc2\xb2");
};
struct SourceBandState {
  std::optional<nw::CrossWelch> w;
  std::int64_t first = -1, samples = 0, bad = 0;
};

ng::NodeSpec welch_source_band_power() {
  ng::NodeSpec n;
  n.name = "spectral.source_band_power";
  n.kind = ng::Kind::accumulate;
  n.inputs = {{"x", "the recording: channels x samples (streamed)", false}, {"kernel", "the inverse kernel: a stored operator, sources x the recording's channels", false},
              {"exclude", "the recording's bad segments (spans): a segment touching one is left out when bad_segments is exclude", true}};
  n.outputs = {{"power", "the band power of every source, sources x bands, a statistic over the segment partition", false}};
  n.parameters = welch_parameters();
  n.parameters.push_back({"bands", Json::array(), "the bands: a list of {name, lo, hi} in Hz (a band holds the bins from lo to hi inclusive)", "Hz", {}, false});
  n.parameters.push_back({"normalisation", Json("none"), "none = the band power | relative = each band over the source's total power (all bins)", "-", {"none", "relative"}, false});
  n.parameters.push_back({"row_axis", Json("vertex"), "the name of the rows' axis (vertex for a kernel's sources; mode_part for the fused Hodge-Dirac weights)", "-", {}, false});
  n.traits = ng::node_traits(ng::TimeBehaviour::stateful, ng::Precision::float64, ng::OutputPrecision::float64,
                             "a segment belongs to the block that holds its start and reads the right overlap (nothing is carried but the sums, folded in time order); the cross-spectra are accumulated in double and the kernel applied once at the end");
  n.matches = "Brainstorm's band power of sources (bst_psd through the kernel); nxr::spectral::welch::psd of a linear map";
  n.description = "the band power of the sources through an inverse kernel, from the channels' cross-spectral density per band (Welch), orientations summed";
  n.plan = [](const ng::Types& in, const Json& p) {
    const ng::PortType& x = streamed_real(in, "x", "spectral.source_band_power");
    const auto k = in.find("kernel");
    if (k == in.end() || k->second.cls != ng::PortClass::operator_) ng::refuse("spectral.source_band_power: kernel is a stored operator (an inverse kernel)");
    if (!p.contains("bands") || !p["bands"].is_array() || p["bands"].empty()) ng::refuse("spectral.source_band_power: at least one band");
    const Resolved r = resolve(p, *x.sfreq);
    ng::Planned out;
    out.out["power"] = statistic_port();
    out.align = r.level > 0 ? (std::int64_t(1) << r.level) : 0;
    out.overlap = static_cast<std::int64_t>(r.wo.segmentSamples) - 1;   // a segment family reads n - 1 samples past its block (the right overlap)
    return out;
  };
  n.prepare = [](const ng::Types& in, const ng::Arrays& constants, const Json& p, ng::Shared&) {
    SourceBandPrepared pr;
    pr.r = resolve(p, *in.at("x").sfreq);
    const auto it = constants.find("kernel");
    if (it == constants.end() || it->second.meta.value("placeholder", false)) ng::refuse("spectral.source_band_power: the kernel's matrix was not handed over");
    const ng::Array& a = it->second;
    pr.K = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(a.data.data(), a.rows, a.cols);
    for (const auto& c : a.meta.value("channels", Json::array())) pr.channels.push_back(c.get<std::int32_t>());
    pr.orientations = a.meta.value("to_value_type", std::string("vector3")) == "scalar" ? 1 : 3;
    pr.kernel = a.meta.value("name", std::string());
    pr.row_axis = p.value("row_axis", std::string("vertex"));
    if (a.meta.contains("unit") && a.meta["unit"].is_string()) pr.unit = a.meta["unit"].get<std::string>() + kSq;
    if (pr.K.rows() % pr.orientations != 0) ng::refuse("spectral.source_band_power: the kernel's rows are not a multiple of " + std::to_string(pr.orientations));
    const std::string norm = p.value("normalisation", std::string("none"));
    if (norm != "none" && norm != "relative") ng::refuse("spectral.source_band_power: normalisation is none or relative");
    pr.relative = norm == "relative";
    const std::size_t nbins = pr.r.wo.segmentSamples / 2 + 1;
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples);
    for (const auto& b : p["bands"]) {
      const std::string name = b.value("name", std::string());
      const double lo = b.value("lo", b.value("lo_hz", 0.0)), hi = b.value("hi", b.value("hi_hz", 0.0));
      if (!(hi >= lo)) ng::refuse("spectral.source_band_power: band " + name + " has hi < lo");
      const double first = std::ceil(lo / df - 1e-9), last = std::floor(hi / df + 1e-9);
      if (first > last || last < 0 || first >= static_cast<double>(nbins)) ng::refuse("spectral.source_band_power: band " + name + " holds no frequency bin at " + std::to_string(df) + " Hz resolution");
      pr.groups.push_back({static_cast<std::size_t>(first), static_cast<std::size_t>(std::min(last, static_cast<double>(nbins - 1))), true});
      pr.bands.push_back(Json{{"name", name}, {"lo_hz", lo}, {"hi_hz", hi}, {"bins", Json::array({pr.groups.back().first, pr.groups.back().last})}, {"function", "mean"}});
    }
    if (pr.relative) pr.groups.push_back({0, nbins - 1, false});
    try { nw::CrossWelch probe(1, pr.r.wo, pr.groups); } catch (const std::invalid_argument& e) { ng::refuse(e.what()); }
    return std::any(std::move(pr));
  };
  n.start = [](const std::any&) { return std::any(SourceBandState{}); };
  n.step = [](const std::any& prepared, std::any state, const ng::Blocks& in, std::int64_t, const ng::Place& at) {
    const SourceBandPrepared& pr = std::any_cast<const SourceBandPrepared&>(prepared);
    SourceBandState& s = std::any_cast<SourceBandState&>(state);
    const ng::Block& b = in.at("x");
    const Window win = overlap_window(b, at, pr.r.exclude);
    const Eigen::MatrixXd all = window_real(b, win);
    Eigen::MatrixXd chunk(static_cast<Eigen::Index>(pr.channels.size()), all.cols());
    for (std::size_t i = 0; i < pr.channels.size(); ++i) chunk.row(static_cast<Eigen::Index>(i)) = all.row(pr.channels[i]);
    if (s.first < 0) s.first = at.first;
    if (!s.w) s.w.emplace(static_cast<int>(pr.channels.size()), pr.r.wo, pr.groups);
    s.w->add(chunk, win.good, win.first, win.own);
    s.samples += b.own();
    if (pr.r.exclude && at.good) for (const auto g : *at.good) if (!g) ++s.bad;
    return std::make_pair(ng::Blocks{}, std::move(state));
  };
  n.finish = [](const std::any& prepared, std::any state) {
    const SourceBandPrepared& pr = std::any_cast<const SourceBandPrepared&>(prepared);
    const SourceBandState& s = std::any_cast<const SourceBandState&>(state);
    if (!s.w) ng::refuse("spectral.source_band_power: no sample was read");
    const nw::CrossWelchResult cw = s.w->result();
    if (cw.segments == 0) no_segment(pr.r, s.samples, cw.segmentsSkipped);
    const std::size_t B = pr.bands.size();
    Eigen::MatrixXd maps = nxr::spectral::welch::psd(pr.K, std::vector<Eigen::MatrixXd>(cw.S.begin(), cw.S.begin() + static_cast<std::ptrdiff_t>(B)), static_cast<std::size_t>(pr.orientations));
    if (pr.relative) maps = nxr::pipelines::relativeToTotal(maps, nxr::spectral::welch::psd(pr.K, {cw.S.back()}, static_cast<std::size_t>(pr.orientations)).col(0));
    const std::int64_t N = maps.rows();
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples);
    const bool density = pr.r.wo.scaling == nw::Scaling::Density;
    const std::string base = pr.unit;
    ng::Array a;
    a.rows = N; a.cols = static_cast<std::int64_t>(B);
    a.data.resize(static_cast<std::size_t>(N) * B);
    for (std::int64_t i = 0; i < N; ++i) for (std::size_t b = 0; b < B; ++b) a.data[static_cast<std::size_t>(i) * B + b] = maps(i, static_cast<Eigen::Index>(b));
    Json entries = pr.bands;
    if (!pr.relative)
      for (std::size_t b = 0; b < B; ++b) entries[b]["spectral_scaling"] = spectral_scaling_record(pr.r.wo, static_cast<double>(pr.groups[b].last - pr.groups[b].first + 1) * df, base);
    Json o = options_of(pr.r);
    o["normalisation"] = pr.relative ? "relative" : "none";
    o["relative_total"] = pr.relative ? Json("sum of the source's PSD over all bins, 0 to Nyquist") : Json();
    o["orientation_combination"] = pr.orientations == 3 ? "sum of the three orientations' power" : "fixed orientation";
    o["kernel"] = pr.kernel;
    Json row_axis = Json{{"name", pr.row_axis}, {"size", N}};
    if (pr.row_axis == "mode_part") {                                    // the fused Hodge-Dirac weights: rows 0..K-1 the modes' normal-current parts, K..2K-1 their flow parts
      Json vals = Json::array();
      const std::int64_t K = N / 2;
      for (std::int64_t i = 0; i < N; ++i) vals.push_back(Json{{"part", i < K ? "current" : "flow"}, {"mode", i % K}});
      row_axis["values"] = vals;
    }
    a.meta["describe"] = Json{
        {"measure", pr.relative ? "relative_power" : density ? "power_density" : "power"}, {"method", "welch"}, {"label", "welch"}, {"precision", "float32"},
        {"unit", pr.relative ? Json() : Json(density ? base + "/Hz" : base)},
        {"axes", Json::array({row_axis, Json{{"name", "band"}, {"size", static_cast<std::int64_t>(B)}, {"values", entries}}})},
        {"tiling", tiling_of(pr.r.wo, s.first, s.samples, cw.segments, cw.segmentsSkipped)},
        {"n_members", cw.segments}, {"members_skipped", cw.segmentsSkipped},
        {"producer", producer_of(pr.r, cw.segments, cw.segmentsSkipped, s.samples, s.bad, df, Json())},
        {"options", o},
        {"description", std::string("the ") + (pr.relative ? "relative " : "") + "band power of the rows of " + pr.kernel + " (" + pr.row_axis + "), per band"},
        {"bad_samples", s.bad}};
    return ng::Arrays{{"power", std::move(a)}};
  };
  return n;
}

// ── a band set read from an EDGE ─────────────────────────────────────────────────────────────────────────────────
// grid.bands makes the named band set (a selection of spans in Hz) from its parameters alone, and its output port carries the set on its TYPE (`facts.set`): the node that follows reads
// the set from that edge, never makes it again from the same parameters. A member is picked by its NAME (a string) or its span ([lo, hi]); one that is not in the set is refused.
std::string range_name(double lo, double hi) { char b[64]; std::snprintf(b, sizeof b, "%g-%g", lo, hi); return b; }
struct BandMember { std::string name; double lo = 0, hi = 0; std::int64_t code = 0; };
BandMember band_member(const ng::Types& in, const Json& pick, const std::string& who) {
  if (!in.count("bands")) ng::refuse(who + ": bands is the band set grid.bands made: wire it to this port");
  const ng::PortType& b = in.at("bands");
  if (b.cls != ng::PortClass::constant || !b.facts.contains("set") || b.facts["set"].value("type", std::string()) != "spans" || b.facts["set"].value("unit", std::string()) != "Hz")
    ng::refuse(who + ": bands is not a set of spans in Hz (grid.bands makes one)");
  const bool by_name = pick.is_string(), by_span = pick.is_array() && pick.size() == 2 && pick[0].is_number() && pick[1].is_number();
  if (!by_name && !by_span) ng::refuse(who + ": say which member of the band set: its name, or its span [lo, hi] in Hz (no default)");
  std::string names;
  for (const auto& m : b.facts["set"]["members"]) {
    names += (names.empty() ? "" : ", ") + m["name"].get<std::string>();
    if (by_name ? m["name"].get<std::string>() == pick.get<std::string>() : (m["lo"].get<double>() == pick[0].get<double>() && m["hi"].get<double>() == pick[1].get<double>()))
      return {m["name"].get<std::string>(), m["lo"].get<double>(), m["hi"].get<double>(), m["code"].get<std::int64_t>()};
  }
  ng::refuse(who + ": " + (by_name ? "'" + pick.get<std::string>() + "'" : "[" + range_name(pick[0].get<double>(), pick[1].get<double>()) + "]") + " is not a member of the band set it reads (" + names + ")");
  return {};
}

// ── welch.source_bins ───────────────────────────────────────────────────────────────────────────────────────────
// THE FREQUENCY PARTITION OF A BAND RESOLVED (spec docs/specs/2026-11-16-meg-fingerprinting.md, 3.1; the `--resolve bins` of the hand-wired sourcepsd): every Welch bin of ONE band
// (lo to hi Hz inclusive) per source, nothing reduced over frequency, a statistic with axes [vertex x frequency]; the band's own statistic (`welch.source_band_power`) is the mean of
// these bins. Accumulated on the SOURCE side (nxr::spectral::welch::LinearWelch: the kernel applied to each segment's Fourier coefficients, |K X|^2 summed per source per bin, the orientations'
// power summed), because the sensor side would hold channels^2 x bins. Memory held: sources x bins x 8 bytes, plus a block of at most 4096 mapped rows x the bins kept. The same numbers
// as the cross-spectrum route, to rounding. A band is one member of the frequency partition and one run names it (a band is a selection that selects, resolving frequency within it is
// this transform): the several bands of sourcepsd are several runs.
struct SourceBinsPrepared {
  Resolved r;
  Eigen::MatrixXd K;
  std::vector<std::int32_t> channels;
  int orientations = 3;
  std::size_t first = 0, last = 0;
  Json band;
  std::string kernel, row_axis = "vertex", unit = std::string("A\xc2\xb2\xc2\xb7m\xc2\xb2");
};
struct SourceBinsState {
  std::optional<nw::LinearWelch> w;
  std::int64_t first = -1, samples = 0, bad = 0;
};

ng::NodeSpec welch_source_bins() {
  ng::NodeSpec n = welch_source_band_power();
  n.name = "spectral.source_bins";
  n.outputs = {{"bins", "the power of every source at every bin of the band, sources x bins, a statistic over the segment partition", false}};
  n.parameters.erase(std::remove_if(n.parameters.begin(), n.parameters.end(), [](const auto& q) { return q.name == "bands" || q.name == "normalisation"; }), n.parameters.end());
  n.inputs.push_back({"bands", "the named band set grid.bands made (spans in Hz): the band is one of its members, read from this edge", false});
  n.parameters.push_back({"band", Json(), "which member of the band set: its name (every Welch bin from its lo to its hi inclusive is kept); no default: a band is the caller's choice", "-", {}, false});
  n.traits = ng::node_traits(ng::TimeBehaviour::stateful, ng::Precision::float64, ng::OutputPrecision::float64,
                             "a segment belongs to the block that holds its start and reads the right overlap (nothing is carried but the sums, folded in time order); the kernel is applied to each segment's Fourier coefficients and |K X|^2 accumulated per source and bin, in double");
  n.matches = "nxr::spectral::welch::LinearWelch: Welch of the kernel applied to the recording, kept for the band's bins";
  n.description = "the power of the sources through an inverse kernel at every Welch bin of a band (nothing reduced over frequency), orientations summed";
  n.plan = [](const ng::Types& in, const Json& p) {
    const ng::PortType& x = streamed_real(in, "x", "spectral.source_bins");
    const auto k = in.find("kernel");
    if (k == in.end() || k->second.cls != ng::PortClass::operator_) ng::refuse("spectral.source_bins: kernel is a stored operator (an inverse kernel)");
    band_member(in, p.value("band", Json()), "spectral.source_bins");              // the member must be in the set the edge carries
    const Resolved r = resolve(p, *x.sfreq);
    ng::Planned out;
    out.out["bins"] = statistic_port();
    out.align = r.level > 0 ? (std::int64_t(1) << r.level) : 0;
    out.overlap = static_cast<std::int64_t>(r.wo.segmentSamples) - 1;   // a segment family reads n - 1 samples past its block (the right overlap)
    return out;
  };
  n.prepare = [](const ng::Types& in, const ng::Arrays& constants, const Json& p, ng::Shared&) {
    SourceBinsPrepared pr;
    pr.r = resolve(p, *in.at("x").sfreq);
    const auto it = constants.find("kernel");
    if (it == constants.end() || it->second.meta.value("placeholder", false)) ng::refuse("spectral.source_bins: the kernel's matrix was not handed over");
    const ng::Array& a = it->second;
    pr.K = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(a.data.data(), a.rows, a.cols);
    for (const auto& c : a.meta.value("channels", Json::array())) pr.channels.push_back(c.get<std::int32_t>());
    pr.orientations = a.meta.value("to_value_type", std::string("vector3")) == "scalar" ? 1 : 3;
    pr.kernel = a.meta.value("name", std::string());
    pr.row_axis = p.value("row_axis", std::string("vertex"));
    if (a.meta.contains("unit") && a.meta["unit"].is_string()) pr.unit = a.meta["unit"].get<std::string>() + kSq;
    if (pr.K.rows() % pr.orientations != 0) ng::refuse("spectral.source_bins: the kernel's rows are not a multiple of " + std::to_string(pr.orientations));
    const BandMember member = band_member(in, p.value("band", Json()), "spectral.source_bins");   // the band, a member of the set grid.bands made
    const std::string name = member.name;
    const double lo = member.lo, hi = member.hi;
    const std::size_t nbins = pr.r.wo.segmentSamples / 2 + 1;
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples);
    const double first = std::ceil(lo / df - 1e-9), last = std::floor(hi / df + 1e-9);
    if (first > last || last < 0 || first >= static_cast<double>(nbins)) ng::refuse("spectral.source_bins: band " + name + " holds no frequency bin at " + std::to_string(df) + " Hz resolution");
    pr.first = static_cast<std::size_t>(first);
    pr.last = static_cast<std::size_t>(std::min(last, static_cast<double>(nbins - 1)));
    pr.band = Json{{"name", name}, {"lo_hz", lo}, {"hi_hz", hi}, {"bins", Json::array({pr.first, pr.last})}, {"function", "none"}};
    try { nw::LinearWelch probe(pr.K, static_cast<std::size_t>(pr.orientations), pr.r.wo, pr.first, pr.last); } catch (const std::invalid_argument& e) { ng::refuse(e.what()); }
    return std::any(std::move(pr));
  };
  n.start = [](const std::any&) { return std::any(SourceBinsState{}); };
  n.step = [](const std::any& prepared, std::any state, const ng::Blocks& in, std::int64_t, const ng::Place& at) {
    const SourceBinsPrepared& pr = std::any_cast<const SourceBinsPrepared&>(prepared);
    SourceBinsState& s = std::any_cast<SourceBinsState&>(state);
    const ng::Block& b = in.at("x");
    const Window win = overlap_window(b, at, pr.r.exclude);
    const Eigen::MatrixXd all = window_real(b, win);
    Eigen::MatrixXd chunk(static_cast<Eigen::Index>(pr.channels.size()), all.cols());
    for (std::size_t i = 0; i < pr.channels.size(); ++i) chunk.row(static_cast<Eigen::Index>(i)) = all.row(pr.channels[i]);
    if (s.first < 0) s.first = at.first;
    if (!s.w) s.w.emplace(pr.K, static_cast<std::size_t>(pr.orientations), pr.r.wo, pr.first, pr.last);
    s.w->add(chunk, win.good, win.first, win.own);
    s.samples += b.own();
    if (pr.r.exclude && at.good) for (const auto g : *at.good) if (!g) ++s.bad;
    return std::make_pair(ng::Blocks{}, std::move(state));
  };
  n.finish = [](const std::any& prepared, std::any state) {
    const SourceBinsPrepared& pr = std::any_cast<const SourceBinsPrepared&>(prepared);
    const SourceBinsState& s = std::any_cast<const SourceBinsState&>(state);
    if (!s.w) ng::refuse("spectral.source_bins: no sample was read");
    const nw::LinearWelchResult lw = s.w->result();
    if (lw.segments == 0) no_segment(pr.r, s.samples, lw.segmentsSkipped);
    const std::int64_t N = lw.psd.rows(), F = lw.psd.cols();
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples), f0 = lw.frequencies[0];
    const bool density = pr.r.wo.scaling == nw::Scaling::Density;
    ng::Array a;
    a.rows = N; a.cols = F;
    a.data.resize(static_cast<std::size_t>(N * F));
    for (std::int64_t i = 0; i < N; ++i) for (std::int64_t k = 0; k < F; ++k) a.data[static_cast<std::size_t>(i * F + k)] = lw.psd(i, k);
    Json o = options_of(pr.r);
    o["resolve"] = "bins";
    o["band"] = pr.band;
    o["orientation_combination"] = pr.orientations == 3 ? "sum of the three orientations' power" : "fixed orientation";
    o["kernel"] = pr.kernel;
    char range[80];
    std::snprintf(range, sizeof range, "(%g-%g Hz)", pr.band["lo_hz"].get<double>(), pr.band["hi_hz"].get<double>());
    a.meta["describe"] = Json{
        {"measure", density ? "power_density" : "power"}, {"method", "welch"}, {"label", "welch"}, {"precision", "float32"},
        {"unit", density ? pr.unit + "/Hz" : pr.unit},
        {"axes", Json::array({Json{{"name", pr.row_axis}, {"size", N}},
                              Json{{"name", "frequency"}, {"size", F}, {"bins", pr.band["bins"]}, {"line", Json{{"spacing", df}, {"origin", f0}, {"unit", "Hz"}, {"dimension", "frequency"}}}}})},
        {"tiling", tiling_of(pr.r.wo, s.first, s.samples, lw.segments, lw.segmentsSkipped)},
        {"n_members", lw.segments}, {"members_skipped", lw.segmentsSkipped},
        {"scaling", spectral_scaling_record(pr.r.wo, df, pr.unit)},
        {"producer", producer_of(pr.r, lw.segments, lw.segmentsSkipped, s.samples, s.bad, df, spectral_scaling_record(pr.r.wo, df, pr.unit))},
        {"options", o},
        {"description", "the power of the rows of " + pr.kernel + " (" + pr.row_axis + "), bin by bin \xe2\x80\x94 " + pr.band["name"].get<std::string>() + " " + range},
        {"bad_samples", s.bad}};
    return ng::Arrays{{"bins", std::move(a)}};
  };
  return n;
}

// ── welch.source_tensor ─────────────────────────────────────────────────────────────────────────────────────────
// The band cross-spectral TENSOR of the current at every source (the hand-wired `sourcetensor` it replaces): the channels' cross-spectrum and quadrature
// accumulated per band, then T = K_v S K_v^H per source (3 x 3 Hermitian, the kernel's x y z), and from it the tangential Stokes parameters in the canonical frames,
// the power along the normal and its share of the trace. Four statistics, sources x bands, over one segment partition.
struct SourceTensorPrepared {
  SourceBandPrepared b;
  Eigen::MatrixXd e1, e2, normal;   // [N x 3]; e1/e2 NaN at a singular vertex; normal: e1 x e2, or the area-weighted mesh normal where the frames are singular
  std::int64_t singular = 0;
  std::string frames;
};

ng::NodeSpec welch_source_tensor() {
  ng::NodeSpec n = welch_source_band_power();
  n.name = "spectral.source_tensor";
  n.inputs = {{"x", "the recording: channels x samples (streamed)", false}, {"kernel", "a free-orientation inverse kernel: 3 rows a source x the recording's channels", false},
              {"frames", "the canonical frames of the kernel's surface: a field, vertices x 9 (e1, e2, n)", false},
              {"surface", "the kernel's surface: its normals where the frames are singular", false},
              {"exclude", "the recording's bad segments (spans): a segment touching one is left out when bad_segments is exclude", true}};
  n.outputs = {{"tensor", "the band cross-spectral tensor of the current (hermitian3), sources x bands", false},
               {"stokes", "the tangential Stokes parameters [S0 S1 S2 S3] in the canonical frames (quaternion), sources x bands", false},
               {"normal_power", "the power along the normal, sources x bands", false},
               {"normal_share", "the normal power over the trace, sources x bands", false}};
  n.parameters.erase(std::remove_if(n.parameters.begin(), n.parameters.end(), [](const auto& q) { return q.name == "normalisation"; }), n.parameters.end());
  n.matches = "meeg nxr::core::sourceTensor, stokes, normalPower";
  n.description = "the band cross-spectral tensor of the current through a free-orientation kernel, its tangential Stokes parameters, its normal power and share";
  n.plan = [](const ng::Types& in, const Json& p) {
    const ng::PortType& x = streamed_real(in, "x", "spectral.source_tensor");
    const auto k = in.find("kernel");
    if (k == in.end() || k->second.cls != ng::PortClass::operator_) ng::refuse("spectral.source_tensor: kernel is a stored operator (an inverse kernel)");
    if (!p.contains("bands") || !p["bands"].is_array() || p["bands"].empty()) ng::refuse("spectral.source_tensor: at least one band");
    const Resolved r = resolve(p, *x.sfreq);
    ng::Planned out;
    for (const char* o : {"tensor", "stokes", "normal_power", "normal_share"}) out.out[o] = statistic_port();
    out.align = r.level > 0 ? (std::int64_t(1) << r.level) : 0;
    out.overlap = static_cast<std::int64_t>(r.wo.segmentSamples) - 1;   // a segment family reads n - 1 samples past its block (the right overlap)
    return out;
  };
  const auto base_prepare = n.prepare;
  n.prepare = [base_prepare](const ng::Types& in, const ng::Arrays& constants, const Json& p, ng::Shared& sh) {
    Json q = p; q["normalisation"] = "none";
    SourceTensorPrepared pr;
    pr.b = std::any_cast<SourceBandPrepared>(base_prepare(in, constants, q, sh));
    if (pr.b.orientations != 3) ng::refuse("spectral.source_tensor: " + pr.b.kernel + " is a fixed-orientation kernel (one orientation a source): it has no tensor");
    const std::int64_t N = pr.b.K.rows() / 3;
    const auto fr = constants.find("frames"), su = constants.find("surface");
    if (fr == constants.end() || su == constants.end()) ng::refuse("spectral.source_tensor: the frames and the surface were not handed over");
    const ng::Array& F = fr->second;
    if (static_cast<std::int64_t>(F.data.size()) != N * 9) ng::refuse("spectral.source_tensor: the frames hold " + std::to_string(F.data.size()) + " values for " + std::to_string(N) + " sources (9 each)");
    const ng::Array& S = su->second;
    if (S.rows != N) ng::refuse("spectral.source_tensor: the surface has " + std::to_string(S.rows) + " vertices, the kernel " + std::to_string(N) + " sources");
    pr.frames = F.meta.value("name", std::string());
    Eigen::MatrixXd mesh = Eigen::MatrixXd::Zero(N, 3);
    const std::vector<std::int32_t> faces = S.meta.value("faces", std::vector<std::int32_t>());
    for (std::size_t f = 0; f + 2 < faces.size(); f += 3) {
      Eigen::Vector3d v[3];
      for (int j = 0; j < 3; ++j) for (int c = 0; c < 3; ++c) v[j][c] = S.data[static_cast<std::size_t>(faces[f + j]) * 3 + c];
      const Eigen::Vector3d fn = (v[1] - v[0]).cross(v[2] - v[0]);
      for (int j = 0; j < 3; ++j) mesh.row(faces[f + j]) += fn.transpose();
    }
    pr.e1.resize(N, 3); pr.e2.resize(N, 3); pr.normal.resize(N, 3);
    for (std::int64_t i = 0; i < N; ++i) {
      for (int c = 0; c < 3; ++c) { pr.e1(i, c) = F.data[static_cast<std::size_t>(i * 9 + c)]; pr.e2(i, c) = F.data[static_cast<std::size_t>(i * 9 + 3 + c)]; }
      if (std::isfinite(pr.e1(i, 0)) && std::isfinite(pr.e2(i, 0))) pr.normal.row(i) = Eigen::Vector3d(pr.e1.row(i)).cross(Eigen::Vector3d(pr.e2.row(i))).transpose();
      else { pr.normal.row(i) = mesh.row(i).normalized(); ++pr.singular; }
    }
    return std::any(std::move(pr));
  };
  n.start = [](const std::any&) { return std::any(SourceBandState{}); };
  n.step = [](const std::any& prepared, std::any state, const ng::Blocks& in, std::int64_t, const ng::Place& at) {
    const SourceBandPrepared& pr = std::any_cast<const SourceTensorPrepared&>(prepared).b;
    SourceBandState& s = std::any_cast<SourceBandState&>(state);
    const ng::Block& b = in.at("x");
    const Window win = overlap_window(b, at, pr.r.exclude);
    const Eigen::MatrixXd all = window_real(b, win);
    Eigen::MatrixXd chunk(static_cast<Eigen::Index>(pr.channels.size()), all.cols());
    for (std::size_t i = 0; i < pr.channels.size(); ++i) chunk.row(static_cast<Eigen::Index>(i)) = all.row(pr.channels[i]);
    if (s.first < 0) s.first = at.first;
    if (!s.w) s.w.emplace(static_cast<int>(pr.channels.size()), pr.r.wo, pr.groups, true);
    s.w->add(chunk, win.good, win.first, win.own);
    s.samples += b.own();
    if (pr.r.exclude && at.good) for (const auto g : *at.good) if (!g) ++s.bad;
    return std::make_pair(ng::Blocks{}, std::move(state));
  };
  n.finish = [](const std::any& prepared, std::any state) {
    const SourceTensorPrepared& tp = std::any_cast<const SourceTensorPrepared&>(prepared);
    const SourceBandPrepared& pr = tp.b;
    const SourceBandState& s = std::any_cast<const SourceBandState&>(state);
    if (!s.w) ng::refuse("spectral.source_tensor: no sample was read");
    const nw::CrossWelchResult cw = s.w->result();
    if (cw.segments == 0) no_segment(pr.r, s.samples, cw.segmentsSkipped);
    const std::size_t B = pr.bands.size();
    const std::int64_t N = pr.K.rows() / 3;
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples);
    const bool density = pr.r.wo.scaling == nw::Scaling::Density;
    const std::string base = std::string("A") + kSq + "\xc2\xb7m" + kSq;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    ng::Array T, Q, P, H;
    T.rows = Q.rows = P.rows = H.rows = N;
    T.cols = static_cast<std::int64_t>(B) * 18; Q.cols = static_cast<std::int64_t>(B) * 4; P.cols = H.cols = static_cast<std::int64_t>(B);
    T.data.resize(static_cast<std::size_t>(N * T.cols)); Q.data.resize(static_cast<std::size_t>(N * Q.cols)); P.data.resize(static_cast<std::size_t>(N) * B); H.data.resize(static_cast<std::size_t>(N) * B);
    Json entries = pr.bands;
    for (std::size_t b = 0; b < B; ++b) {
      const nxr::core::SourceTensors t = nxr::core::sourceTensor(pr.K, cw.S[b], cw.Sq[b]);
      entries[b]["spectral_scaling"] = spectral_scaling_record(pr.r.wo, static_cast<double>(pr.groups[b].last - pr.groups[b].first + 1) * df, base);
      for (std::int64_t v = 0; v < N; ++v) {
        const std::size_t vb = static_cast<std::size_t>(v) * B + b;
        for (int k = 0; k < 9; ++k) { T.data[18 * vb + 2 * k] = t.reOf(v)[k]; T.data[18 * vb + 2 * k + 1] = t.imOf(v)[k]; }
        const bool ok = std::isfinite(tp.e1(v, 0)) && std::isfinite(tp.e2(v, 0));
        std::array<double, 3> e1{}, e2{}, nn{};
        for (int k = 0; k < 3; ++k) { e1[k] = tp.e1(v, k); e2[k] = tp.e2(v, k); nn[k] = tp.normal(v, k); }
        const nxr::spectral::Stokes st = ok ? nxr::spectral::stokes(t.reOf(v), t.imOf(v), e1, e2) : nxr::spectral::Stokes{nan, nan, nan, nan};
        Q.data[4 * vb] = st.s0; Q.data[4 * vb + 1] = st.s1; Q.data[4 * vb + 2] = st.s2; Q.data[4 * vb + 3] = st.s3;
        const double np = nxr::spectral::normalPower(t.reOf(v), nn), tr = nxr::spectral::tracePower(t.reOf(v));
        P.data[vb] = np;
        H.data[vb] = tr > 0 ? np / tr : nan;
      }
    }
    Json o = options_of(pr.r);
    o["kernel"] = pr.kernel; o["frames"] = tp.frames;
    const Json axes = Json::array({Json{{"name", "vertex"}, {"size", N}}, Json{{"name", "band"}, {"size", static_cast<std::int64_t>(B)}, {"values", entries}}});
    Json producer = producer_of(pr.r, cw.segments, cw.segmentsSkipped, s.samples, s.bad, df, Json());
    producer["singular_vertices"] = tp.singular;
    auto describe = [&](ng::Array& a, const char* measure, const char* value_type, std::vector<std::int64_t> shape, const Json& unit, const std::string& what) {
      a.meta["describe"] = Json{{"measure", measure}, {"method", "welch"}, {"label", "welch"}, {"precision", "float32"}, {"value_type", value_type}, {"shape", shape}, {"unit", unit},
                                {"axes", axes}, {"tiling", tiling_of(pr.r.wo, s.first, s.samples, cw.segments, cw.segmentsSkipped)}, {"n_members", cw.segments},
                                {"members_skipped", cw.segmentsSkipped}, {"producer", producer}, {"options", o}, {"bad_samples", s.bad},
                                {"description", what + " of the sources through " + pr.kernel + ", per band"}};
    };
    const Json u = density ? Json(base + "/Hz") : Json(base);
    const std::int64_t Bi = static_cast<std::int64_t>(B);
    describe(T, density ? "cross_spectral_density" : "cross_spectrum", "hermitian3", {N, Bi, 3, 3, 2}, u, "the band cross-spectral tensor of the current");
    describe(Q, "stokes", "quaternion", {N, Bi, 4}, u, "the tangential Stokes parameters (canonical frames: e1 north, e2 west)");
    describe(P, density ? "power_density" : "power", "scalar", {N, Bi}, u, "the power along the normal");
    describe(H, "share", "scalar", {N, Bi}, Json(), "the share of the power along the normal (normal power over the trace)");
    return ng::Arrays{{"tensor", std::move(T)}, {"stokes", std::move(Q)}, {"normal_power", std::move(P)}, {"normal_share", std::move(H)}};
  };
  return n;
}

// ── welch.cross_spectrum ────────────────────────────────────────────────────────────────────────────────────────
// THE SENSOR CROSS-SPECTRUM PER BAND (the hand-wired `crossspectrum` it replaces): C[a, b] = <X_a conj(X_b)> over the segments, the mean over the band's bins, on the channels of
// the channels it is handed (a selection) or an operator's (channels_of: a kernel's). One statistic, band x channel x channel (complex); with resolve bins also every bin of each
// band, frequency x channel x channel, its frequency axis naming each band's bins (the band statistic is the mean of them).
struct CrossPrepared {
  Resolved r;
  std::vector<std::int32_t> channels;
  std::vector<nw::BinGroup> groups;
  std::size_t band_groups = 0;
  Json bands = Json::array();
  bool bins = false;
  std::string unit;
};

// the channels covered: the selection handed over (`channels`: meeg.good_channels makes it) or an operator's (`channels_of`: a kernel's); exactly one is given, never chosen here
std::vector<std::int32_t> picked_channels(const ng::Arrays& constants, const char* who) {
  const auto given = [&](const char* port) { const auto it = constants.find(port); return it != constants.end() && !it->second.meta.value("placeholder", false); };
  if (given("channels") == given("channels_of")) ng::refuse(std::string(who) + ": exactly one of `channels` (an indices selection of the recording's channels) and `channels_of` (an operator's channels) is given");
  if (given("channels_of")) return constants.at("channels_of").meta.value("channels", std::vector<std::int32_t>());
  std::vector<std::int32_t> out;
  for (const double k : constants.at("channels").data) out.push_back(static_cast<std::int32_t>(k));
  if (out.empty()) ng::refuse(std::string(who) + ": no channel to cover");
  return out;
}

ng::NodeSpec welch_cross_spectrum() {
  ng::NodeSpec n;
  n.name = "spectral.xpsd";
  n.kind = ng::Kind::accumulate;
  n.inputs = {{"x", "the recording: channels x samples (streamed)", false},
              {"channels", "the channels covered, in order: an indices selection of the recording's channels (meeg.good_channels makes it); absent when channels_of is given", true},
              {"channels_of", "an operator whose channels (its from_selection) are the ones covered, in order (a kernel's); absent when channels is given", true},
              {"exclude", "the recording's bad segments (spans): a segment touching one is left out when bad_segments is exclude", true}};
  n.outputs = {{"channels", "the channels covered, in order (indices of the recording's channels)", false},
               {"spectrum", "the cross-spectrum per band, band x channel x channel (complex), a statistic over the segment partition", false},
               {"bins", "resolve bins: every bin of each band, frequency x channel x channel (complex)", true}};
  n.parameters = welch_parameters();
  n.parameters.push_back({"bands", Json::array(), "the bands: a list of {name, lo, hi} in Hz (a band holds the bins from lo to hi inclusive)", "Hz", {}, false});
  n.parameters.push_back({"resolve", Json("band"), "band = each band one member (its bins averaged) | bins = also every bin of each band", "-", {"band", "bins"}, false});
  n.traits = ng::node_traits(ng::TimeBehaviour::stateful, ng::Precision::float64, ng::OutputPrecision::float64, "a segment belongs to the block that holds its start and reads the right overlap (nothing is carried but the sums, folded in time order); the cross-spectra are accumulated in double");
  n.matches = "MNE csd_array_fourier / scipy.signal.csd (Welch, averaged over the band's bins); meeg nxr::spectral::welch::CrossWelch";
  n.description = "the sensor cross-spectral density per band (Welch), on the channels it is handed (a selection, or a kernel's)";
  n.plan = [](const ng::Types& in, const Json& p) {
    const ng::PortType& x = streamed_real(in, "x", "spectral.xpsd");
    if (in.count("channels") == in.count("channels_of")) ng::refuse("spectral.xpsd: exactly one of `channels` (an indices selection of the recording's channels) and `channels_of` (an operator's channels) is given");
    if (!p.contains("bands") || !p["bands"].is_array() || p["bands"].empty()) ng::refuse("spectral.xpsd: at least one band");
    const Resolved r = resolve(p, *x.sfreq);
    ng::Planned out;
    out.out["channels"] = ng::PortType{};
    out.out["channels"].cls = ng::PortClass::constant; out.out["channels"].facts["cls"] = "selection";
    out.out["spectrum"] = statistic_port();
    out.out["bins"] = statistic_port();
    out.align = r.level > 0 ? (std::int64_t(1) << r.level) : 0;
    out.overlap = static_cast<std::int64_t>(r.wo.segmentSamples) - 1;   // a segment family reads n - 1 samples past its block (the right overlap)
    return out;
  };
  n.prepare = [](const ng::Types& in, const ng::Arrays& constants, const Json& p, ng::Shared&) {
    CrossPrepared pr;
    const ng::PortType& x = in.at("x");
    pr.r = resolve(p, *x.sfreq);
    pr.channels = picked_channels(constants, "spectral.xpsd");
    pr.unit = x.unit.empty() ? std::string("channel unit") : x.unit;
    const std::size_t nbins = pr.r.wo.segmentSamples / 2 + 1;
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples);
    for (const auto& b : p["bands"]) {
      const std::string name = b.value("name", std::string());
      const double lo = b.value("lo", b.value("lo_hz", 0.0)), hi = b.value("hi", b.value("hi_hz", 0.0));
      if (!(hi >= lo)) ng::refuse("spectral.xpsd: band " + name + " has hi < lo");
      const double first = std::ceil(lo / df - 1e-9), last = std::floor(hi / df + 1e-9);
      if (first > last || last < 0 || first >= static_cast<double>(nbins)) ng::refuse("spectral.xpsd: band " + name + " holds no frequency bin at " + std::to_string(df) + " Hz resolution");
      pr.groups.push_back({static_cast<std::size_t>(first), static_cast<std::size_t>(std::min(last, static_cast<double>(nbins - 1))), true});
      pr.bands.push_back(Json{{"name", name}, {"lo_hz", lo}, {"hi_hz", hi}, {"bins", Json::array({pr.groups.back().first, pr.groups.back().last})}, {"function", "mean"}});
    }
    pr.band_groups = pr.groups.size();
    pr.bins = p.value("resolve", std::string("band")) == "bins";
    if (pr.bins) for (std::size_t b = 0; b < pr.band_groups; ++b) for (std::size_t k = pr.groups[b].first; k <= pr.groups[b].last; ++k) pr.groups.push_back({k, k, true});
    try { nw::CrossWelch probe(1, pr.r.wo, pr.groups, true); } catch (const std::invalid_argument& e) { ng::refuse(e.what()); }
    return std::any(std::move(pr));
  };
  n.start = [](const std::any&) { return std::any(SourceBandState{}); };
  n.step = [](const std::any& prepared, std::any state, const ng::Blocks& in, std::int64_t, const ng::Place& at) {
    const CrossPrepared& pr = std::any_cast<const CrossPrepared&>(prepared);
    SourceBandState& s = std::any_cast<SourceBandState&>(state);
    const ng::Block& b = in.at("x");
    const Window win = overlap_window(b, at, pr.r.exclude);
    const Eigen::MatrixXd all = window_real(b, win);
    Eigen::MatrixXd chunk(static_cast<Eigen::Index>(pr.channels.size()), all.cols());
    for (std::size_t i = 0; i < pr.channels.size(); ++i) chunk.row(static_cast<Eigen::Index>(i)) = all.row(pr.channels[i]);
    if (s.first < 0) s.first = at.first;
    if (!s.w) s.w.emplace(static_cast<int>(pr.channels.size()), pr.r.wo, pr.groups, true);
    s.w->add(chunk, win.good, win.first, win.own);
    s.samples += b.own();
    if (pr.r.exclude && at.good) for (const auto g : *at.good) if (!g) ++s.bad;
    return std::make_pair(ng::Blocks{}, std::move(state));
  };
  n.finish = [](const std::any& prepared, std::any state) {
    const CrossPrepared& pr = std::any_cast<const CrossPrepared&>(prepared);
    const SourceBandState& s = std::any_cast<const SourceBandState&>(state);
    if (!s.w) ng::refuse("spectral.xpsd: no sample was read");
    const nw::CrossWelchResult cw = s.w->result();
    if (cw.segments == 0) no_segment(pr.r, s.samples, cw.segmentsSkipped);
    const std::int64_t M = static_cast<std::int64_t>(pr.channels.size()), B = static_cast<std::int64_t>(pr.band_groups);
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples);
    const bool density = pr.r.wo.scaling == nw::Scaling::Density;
    const std::string sq = pr.unit + kSq;
    const Json unit = density ? Json(sq + "/Hz") : Json(sq);
    Json o = options_of(pr.r);
    o["resolve"] = pr.bins ? "bins" : "band";
    const Json producer = producer_of(pr.r, cw.segments, cw.segmentsSkipped, s.samples, s.bad, df, spectral_scaling_record(pr.r.wo, df, sq));
    const Json tiling = tiling_of(pr.r.wo, s.first, s.samples, cw.segments, cw.segmentsSkipped);
    ng::Array ch;
    ch.rows = M; ch.cols = 1;
    for (const auto c : pr.channels) ch.data.push_back(c);
    ch.meta["describe"] = Json{{"description", "the " + std::to_string(M) + " channels the cross-spectrum covers, in order"}};
    auto fill = [&](ng::Array& a, std::size_t g0, std::int64_t G) {
      a.rows = G; a.cols = M * M * 2;
      a.data.resize(static_cast<std::size_t>(G * M * M * 2));
      for (std::int64_t g = 0; g < G; ++g)
        for (std::int64_t i = 0; i < M; ++i)
          for (std::int64_t j = 0; j < M; ++j) {
            const std::size_t at = static_cast<std::size_t>(((g * M + i) * M + j) * 2);
            a.data[at] = cw.S[g0 + static_cast<std::size_t>(g)](i, j);
            a.data[at + 1] = cw.Sq[g0 + static_cast<std::size_t>(g)](i, j);
          }
    };
    Json entries = pr.bands;
    for (std::int64_t b = 0; b < B; ++b)
      entries[static_cast<std::size_t>(b)]["spectral_scaling"] = spectral_scaling_record(pr.r.wo, static_cast<double>(pr.groups[b].last - pr.groups[b].first + 1) * df, sq);
    ng::Array S;
    fill(S, 0, B);
    S.meta["describe"] = Json{{"measure", density ? "cross_spectral_density" : "cross_spectrum"}, {"method", "welch"}, {"label", "welch"}, {"precision", "float64"}, {"value_type", "complex"},
                              {"shape", Json::array({B, M, M, 2})}, {"unit", unit},
                              {"axes", Json::array({Json{{"name", "band"}, {"size", B}, {"values", entries}}, Json{{"name", "channel"}, {"size", M}}, Json{{"name", "channel"}, {"size", M}}})},
                              {"tiling", tiling}, {"n_members", cw.segments}, {"members_skipped", cw.segmentsSkipped}, {"producer", producer}, {"options", o}, {"bad_samples", s.bad},
                              {"description", "the sensor cross-spectral density per band on " + std::to_string(M) + " channels (the mean over each band's bins)"}};
    ng::Arrays out{{"channels", std::move(ch)}, {"spectrum", std::move(S)}};
    if (pr.bins) {
      const std::int64_t F = static_cast<std::int64_t>(pr.groups.size() - pr.band_groups);
      Json hz = Json::array(), spans = Json::array();
      std::int64_t first = 0;
      for (std::int64_t b = 0; b < B; ++b) {
        const std::int64_t count = static_cast<std::int64_t>(pr.groups[b].last - pr.groups[b].first + 1);
        for (std::size_t k = pr.groups[b].first; k <= pr.groups[b].last; ++k) hz.push_back(static_cast<double>(k) * df);
        spans.push_back(Json{{"name", pr.bands[b]["name"]}, {"lo_hz", pr.bands[b]["lo_hz"]}, {"hi_hz", pr.bands[b]["hi_hz"]}, {"first", first}, {"count", count}});
        first += count;
      }
      ng::Array Bn;
      fill(Bn, pr.band_groups, F);
      Json ob = o; ob["band_function"] = "none";
      Bn.meta["describe"] = Json{{"measure", density ? "cross_spectral_density" : "cross_spectrum"}, {"method", "welch"}, {"label", "welch"}, {"precision", "float64"}, {"value_type", "complex"},
                                 {"shape", Json::array({F, M, M, 2})}, {"unit", unit}, {"scaling", spectral_scaling_record(pr.r.wo, df, sq)},
                                 {"axes", Json::array({Json{{"name", "frequency"}, {"size", F}, {"unit", "Hz"}, {"values", hz}, {"bands", spans}}, Json{{"name", "channel"}, {"size", M}}, Json{{"name", "channel"}, {"size", M}}})},
                                 {"tiling", tiling}, {"n_members", cw.segments}, {"members_skipped", cw.segmentsSkipped}, {"producer", producer}, {"options", ob},
                                 {"description", "the sensor cross-spectral density bin by bin within each band, on " + std::to_string(M) + " channels"}};
      out["bins"] = std::move(Bn);
    } else {
      ng::Array none; none.meta["absent"] = true;                        // an optional output this run does not make (resolve band)
      out["bins"] = std::move(none);
    }
    return out;
  };
  return n;
}

// ── welch.mode_cross_spectra ────────────────────────────────────────────────────────────────────────────────────
// THE CROSS-SPECTRA OF THE ROWS OF A KERNEL, BIN BY BIN (the Hodge spectra of `speedspectrum`): the rows (all, or the flow or current half of the fused Hodge-Dirac weights)
// applied to each chunk, then Welch per bin of [fmin, fmax] with the quadrature part: S[b] (real) and Sq[b] (imaginary), [rows x rows] per bin. Handed on (not stored): a node
// after the loop reads them.
struct ModePrepared { Resolved r; Eigen::MatrixXd B; std::vector<std::int32_t> channels; std::vector<nw::BinGroup> groups; };
ng::NodeSpec welch_mode_cross_spectra() {
  ng::NodeSpec n;
  n.name = "spectral.mode_cross_spectra";
  n.kind = ng::Kind::accumulate;
  n.inputs = {{"x", "the recording: channels x samples (streamed)", false}, {"weights", "an operator from the recording's channels: its rows are the series (the fused Hodge-Dirac weights)", false},
              {"exclude", "the recording's bad segments (spans): a segment touching one is left out when bad_segments is exclude", true}};
  n.outputs = {{"spectra", "per bin of [fmin, fmax]: the rows' cross-spectrum, bins x rows x rows x 2 (real, imaginary), with the bins' frequencies", false}};
  n.parameters = welch_parameters();
  n.parameters.push_back({"fmin", Json(1.0), "the lowest frequency kept (the first bin at or above it, never the DC bin)", "Hz", {}, false});
  n.parameters.push_back({"fmax", Json(40.0), "the highest frequency kept (never the Nyquist bin)", "Hz", {}, false});
  n.parameters.push_back({"rows", Json("flow"), "the weights' rows used: flow (the second half: the modes' flow coefficients) | current (the first half) | all", "-", {"flow", "current", "all"}, false});
  n.traits = ng::node_traits(ng::TimeBehaviour::stateful, ng::Precision::float64, ng::OutputPrecision::float64, "a segment belongs to the block that holds its start and reads the right overlap (nothing is carried but the sums, folded in time order); the cross-spectra accumulated in double");
  n.matches = "nxr.spectral.chain mode cross-spectra (CrossWelch on the fused weights b, one-bin groups, Re and Im)";
  n.description = "the cross-spectra of a kernel's rows applied to a recording, bin by bin, with their quadrature part";
  n.plan = [](const ng::Types& in, const Json& p) {
    const ng::PortType& x = streamed_real(in, "x", "spectral.mode_cross_spectra");
    if (!in.count("weights")) ng::refuse("spectral.mode_cross_spectra: weights is not given");
    const Resolved r = resolve(p, *x.sfreq);
    ng::Planned out;
    out.out["spectra"] = statistic_port();
    out.align = r.level > 0 ? (std::int64_t(1) << r.level) : 0;
    out.overlap = static_cast<std::int64_t>(r.wo.segmentSamples) - 1;   // a segment family reads n - 1 samples past its block (the right overlap)
    return out;
  };
  n.prepare = [](const ng::Types& in, const ng::Arrays& c, const Json& p, ng::Shared&) {
    ModePrepared pr;
    pr.r = resolve(p, *in.at("x").sfreq);
    const auto it = c.find("weights");
    if (it == c.end() || it->second.meta.value("placeholder", false)) ng::refuse("spectral.mode_cross_spectra: the weights were not handed over");
    const ng::Array& W = it->second;
    const Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> all(W.data.data(), W.rows, W.cols);
    const std::string rows = p.value("rows", std::string("flow"));
    pr.B = rows == "all" ? Eigen::MatrixXd(all) : rows == "current" ? Eigen::MatrixXd(all.topRows(W.rows / 2)) : Eigen::MatrixXd(all.bottomRows(W.rows / 2));
    pr.channels = W.meta.value("channels", std::vector<std::int32_t>());
    if (static_cast<std::int64_t>(pr.channels.size()) != W.cols) ng::refuse("spectral.mode_cross_spectra: the weights' channels do not fit their columns");
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples);
    const std::size_t nbins = pr.r.wo.segmentSamples / 2 + 1;
    const double fmin = p.value("fmin", 1.0), fmax = p.value("fmax", 40.0);
    if (!(fmin >= 0) || !(fmax > fmin)) ng::refuse("spectral.mode_cross_spectra: 0 <= fmin < fmax");
    const double first = std::max(1.0, std::ceil(fmin / df - 1e-9)), last = std::min(static_cast<double>(nbins) - 2, std::floor(fmax / df + 1e-9));
    if (first > last) ng::refuse("spectral.mode_cross_spectra: the range holds no frequency bin at " + std::to_string(df) + " Hz resolution");
    for (std::size_t b = static_cast<std::size_t>(first); b <= static_cast<std::size_t>(last); ++b) pr.groups.push_back({b, b, true});
    return std::any(std::move(pr));
  };
  n.start = [](const std::any&) { return std::any(SourceBandState{}); };
  n.step = [](const std::any& prepared, std::any state, const ng::Blocks& in, std::int64_t, const ng::Place& at) {
    const ModePrepared& pr = std::any_cast<const ModePrepared&>(prepared);
    SourceBandState& s = std::any_cast<SourceBandState&>(state);
    const ng::Block& b = in.at("x");
    const Window win = overlap_window(b, at, pr.r.exclude);
    const Eigen::MatrixXd all = window_real(b, win);
    Eigen::MatrixXd chunk(static_cast<Eigen::Index>(pr.channels.size()), all.cols());
    for (std::size_t i = 0; i < pr.channels.size(); ++i) chunk.row(static_cast<Eigen::Index>(i)) = all.row(pr.channels[i]);
    const Eigen::MatrixXd modes = pr.B * chunk;
    if (s.first < 0) s.first = at.first;
    if (!s.w) s.w.emplace(static_cast<int>(pr.B.rows()), pr.r.wo, pr.groups, true);
    s.w->add(modes, win.good, win.first, win.own);
    s.samples += b.own();
    if (pr.r.exclude && at.good) for (const auto g : *at.good) if (!g) ++s.bad;
    return std::make_pair(ng::Blocks{}, std::move(state));
  };
  n.finish = [](const std::any& prepared, std::any state) {
    const ModePrepared& pr = std::any_cast<const ModePrepared&>(prepared);
    const SourceBandState& s = std::any_cast<const SourceBandState&>(state);
    if (!s.w) ng::refuse("spectral.mode_cross_spectra: no sample was read");
    const nw::CrossWelchResult cw = s.w->result();
    if (cw.segments == 0) no_segment(pr.r, s.samples, cw.segmentsSkipped);
    const std::int64_t K = pr.B.rows(), Bn = static_cast<std::int64_t>(pr.groups.size());
    const double df = pr.r.wo.sfreq / static_cast<double>(pr.r.wo.segmentSamples);
    ng::Array a;
    a.rows = Bn; a.cols = K * K * 2;
    a.data.resize(static_cast<std::size_t>(Bn * K * K * 2));
    Json hz = Json::array();
    for (std::int64_t g = 0; g < Bn; ++g) {
      hz.push_back(static_cast<double>(pr.groups[static_cast<std::size_t>(g)].first) * df);
      for (std::int64_t i = 0; i < K; ++i)
        for (std::int64_t j = 0; j < K; ++j) {
          const std::size_t at = static_cast<std::size_t>(((g * K + i) * K + j) * 2);
          a.data[at] = cw.S[static_cast<std::size_t>(g)](i, j);
          a.data[at + 1] = cw.Sq[static_cast<std::size_t>(g)](i, j);
        }
    }
    a.meta["frequencies"] = hz;
    a.meta["rows"] = K;
    a.meta["tiling"] = tiling_of(pr.r.wo, s.first, s.samples, cw.segments, cw.segmentsSkipped);
    a.meta["n_members"] = cw.segments; a.meta["members_skipped"] = cw.segmentsSkipped;
    a.meta["options"] = options_of(pr.r);
    a.meta["producer"] = producer_of(pr.r, cw.segments, cw.segmentsSkipped, s.samples, s.bad, df, Json());
    return ng::Arrays{{"spectra", std::move(a)}};
  };
  return n;
}

// ── fft.spectrum and measure.band_amplitude ──────────────────────────────────────────────────────────────────────

struct RfftPrepared { std::int64_t overlap = 0, transform = 0, first = 0, bins = -1; };   // transform 0: the block's own samples; bins -1: every bin

ng::NodeSpec fft_spectrum() {
  ng::NodeSpec n;
  n.name = "spectral.rfft";
  n.kind = ng::Kind::chunk;
  n.inputs = {{"x", "the recording: channels x samples (streamed, one chunk at a time)", false}};
  n.outputs = {{"spectrum", "the one-sided Fourier transform of every channel of the block, complex channels x bins, made once per block (axis block)", false}};
  n.parameters = {
      {"overlap_samples", Json(0), "the samples of the neighbouring chunks the transform takes in on the chunk's left (and on its right, up to transform_samples); where the "
                                   "recording ends, the samples are reflected about the outermost one (numpy pad reflect). 0: the block's own samples alone", "samples", {}, false},
      {"transform_samples", Json(), "the length of each chunk's one transform: the chunk, its overlaps and, for a part chunk at the recording's end, the reflection; "
                                    "null: the block's own samples (overlap_samples 0)", "samples", {}, true},
      {"frequency_span", Json(), "[lo, hi): the bins of the transform kept; null: every bin", "Hz", {}, true}};
  n.traits = ng::node_traits(ng::TimeBehaviour::pointwise, ng::Precision::float64, ng::OutputPrecision::follows_input,
                             "a change of basis of one block (with its overlap): nothing is carried from block to block; the transform runs in double, the value is handed on in float32");
  n.matches = "numpy.fft.rfft along time (norm backward: unscaled), of the chunk with its overlap np.pad mode reflect at the recording's ends; compute nxr::spectral::rfft, padReflect, rfftBinsIn";
  n.description = "the one-sided FFT of every channel of the block, with no window, no taper, no detrend, no scaling (X[k] = sum_j x[j] exp(-2 pi i j k / n)): of its own samples, "
                  "or (overlap_samples, transform_samples) of the chunk with its overlap, reflected where the recording ends; its frequency line is bin k at k x sfreq / n Hz "
                  "(n the transform's samples), bins n/2 + 1, or those of frequency_span";
  n.plan = [](const ng::Types& in, const Json& p) {
    const ng::PortType& x = streamed_real(in, "x", "spectral.rfft");
    if (x.value != ng::ValueType::real) ng::refuse("spectral.rfft: x is real");
    const std::int64_t overlap = p.contains("overlap_samples") && p["overlap_samples"].is_number_integer() ? p["overlap_samples"].get<std::int64_t>() : 0;
    const bool sized = p.contains("transform_samples") && !p["transform_samples"].is_null();
    const bool spanned = p.contains("frequency_span") && !p["frequency_span"].is_null();
    if (overlap < 0) ng::refuse("spectral.rfft: overlap_samples is 0 or more");
    if (overlap > 0 && !sized) ng::refuse("spectral.rfft: overlap_samples needs transform_samples (the length of the transform of the chunk and its overlaps)");
    if (spanned && !sized) ng::refuse("spectral.rfft: frequency_span needs transform_samples (the bins are those of a transform of a stated length)");
    ng::Planned out;
    ng::PortType s;
    s.cls = ng::PortClass::field; s.value = ng::ValueType::complex; s.axis = ng::Axis::none;
    s.rows = x.rows; s.unit = x.unit; s.sfreq = x.sfreq;
    if (sized) {
      if (!p["transform_samples"].is_number_integer()) ng::refuse("spectral.rfft: transform_samples is an integer");
      const std::int64_t transform = p["transform_samples"].get<std::int64_t>();
      if (transform <= 2 * overlap) ng::refuse("spectral.rfft: 2 x overlap_samples < transform_samples");
      Json span = Json::array({0.0, *x.sfreq});                                   // every bin
      if (spanned) {
        if (!p["frequency_span"].is_array() || p["frequency_span"].size() != 2) ng::refuse("spectral.rfft: frequency_span is [lo, hi)");
        span = p["frequency_span"];
        try { nxr::spectral::rfftBinsIn(span[0].get<double>(), span[1].get<double>(), *x.sfreq, transform); } catch (const std::invalid_argument& e) { ng::refuse(std::string("spectral.rfft: ") + e.what()); }
      }
      // the spectrum carries how it was made: spectral.chunk_spectra reads these, never asked twice
      s.facts["overlap_samples"] = overlap; s.facts["transform_samples"] = transform; s.facts["frequency_span"] = span;
      out.overlap = overlap;
    }
    // a change of basis is an operator the node defines, and the value it makes lies on the product of the channels and the line that operator makes (spec type-system,
    // 3.1 and 5 apply; the Studio's product manifold, D37): the one-sided frequency line of the transform, bin k at k x sfreq / n Hz (origin 0, n = the transform's samples,
    // carried on the block). Its key is "<use>.<output>"; the plan does not know the use, so the node's name and its output stand for it until the checker keys it.
    const ng::ManifoldRef channels = x.domain.factors.size() > 1 ? x.domain.factors.front() : ng::manifold_id("channels", "recording");
    s.domain.factors = {channels, ng::made_line("frequency", "signal.rfft.spectrum", "Hz", 0.0, x.sfreq, x.domain.factors.empty() ? ng::ManifoldRef() : x.domain.factors.back())};
    s.domain.cells = "0,1";
    out.out["spectrum"] = s;
    return out;
  };
  n.prepare = [](const ng::Types& in, const ng::Arrays&, const Json& p, ng::Shared&) {
    RfftPrepared pr;
    const bool sized = p.contains("transform_samples") && !p["transform_samples"].is_null();
    if (!sized && p.contains("overlap_samples") && p["overlap_samples"].is_number_integer() && p["overlap_samples"].get<std::int64_t>() != 0)
      ng::refuse("spectral.rfft: overlap_samples needs transform_samples (the length of the transform of the chunk and its overlaps)");
    if (sized) {
      pr.overlap = p.value("overlap_samples", std::int64_t(0));
      pr.transform = p["transform_samples"].get<std::int64_t>();
      const double fs = *in.at("x").sfreq;
      const Json span = p.contains("frequency_span") && !p["frequency_span"].is_null() ? p["frequency_span"] : Json::array({0.0, fs});
      std::tie(pr.first, pr.bins) = nxr::spectral::rfftBinsIn(span[0].get<double>(), span[1].get<double>(), fs, pr.transform);
    }
    return std::any(pr);
  };
  n.chunk = [](const std::any& prepared, const ng::Blocks& in, std::int64_t, const ng::Place&) {
    const RfftPrepared& pr = std::any_cast<const RfftPrepared&>(prepared);
    const ng::Block& b = in.at("x");
    Eigen::MatrixXcd X;                                                      // channels x bins
    std::int64_t line = 0;                                                   // the transform's samples
    if (pr.transform == 0) {
      const Eigen::MatrixXd x = own_real(b);
      X = nxr::spectral::rfft(x, 1);
      line = x.cols();
    } else {
      // the chunk with its overlap: what the neighbouring chunks give (io hands it over with the block), the rest reflected where the recording ends
      const std::int64_t own = b.own();
      if (pr.transform < pr.overlap + own) ng::refuse("spectral.rfft: the transform (" + std::to_string(pr.transform) + " samples) does not hold the overlap and the chunk (" + std::to_string(own) + ")");
      const std::int64_t takeLeft = std::min(b.left, pr.overlap), takeRight = std::min(b.right, pr.transform - pr.overlap - own);
      const std::int64_t first = b.left - takeLeft, width = takeLeft + own + takeRight;
      Eigen::MatrixXd present(b.rows, width);
      for (std::int64_t r = 0; r < b.rows; ++r)
        for (std::int64_t t = 0; t < width; ++t) present(r, t) = b.re[static_cast<std::size_t>(r * b.width + first + t)];
      try { X = nxr::spectral::chunkTransform(present, takeLeft, own, pr.overlap, pr.transform); }   // the one chunk transform (nxr/signal/chunk_transform.h)
      catch (const std::invalid_argument& e) { ng::refuse(std::string("spectral.rfft: ") + e.what()); }
      line = pr.transform;
    }
    if (pr.bins >= 0) X = X.middleCols(pr.first, pr.bins).eval();
    ng::Block o;
    o.rows = X.rows(); o.width = X.cols(); o.left = 0; o.right = 0;
    o.line_samples = line;                                                    // the transform's samples: the frequency line's spacing is rate / n, whether n is odd or even
    o.re.resize(static_cast<std::size_t>(o.rows * o.width)); o.im.resize(o.re.size());
    for (Eigen::Index i = 0; i < X.rows(); ++i)
      for (Eigen::Index k = 0; k < X.cols(); ++k) { o.re[static_cast<std::size_t>(i * X.cols() + k)] = static_cast<float>(X(i, k).real()); o.im[static_cast<std::size_t>(i * X.cols() + k)] = static_cast<float>(X(i, k).imag()); }
    return ng::Blocks{{"spectrum", std::move(o)}};
  };
  n.record = [](const std::any& prepared) {
    const RfftPrepared& pr = std::any_cast<const RfftPrepared&>(prepared);
    if (pr.transform == 0) return Json{{"transform", "one-sided, unscaled, no window, no taper, no detrend: of the block's own samples"}};
    return Json{{"overlap_samples", pr.overlap}, {"transform_samples", pr.transform}, {"first_bin", pr.first}, {"bins", pr.bins},
                {"transform", "one-sided, unscaled, no window, no taper, no zero padding; reflected (numpy reflect) at the recording's ends"}};
  };
  return n;
}

// (grid.bands is the maker `grid.bands`, select_nodes.cpp; measure.band_amplitude is retired: `reduce` over grid.product, the preset sensor_band_amplitude of the definition measure)
}  // namespace

void register_welch_nodes() {
  ng::Registry& r = ng::registry();
  for (ng::NodeSpec n : {welch_psd(), linear_map(), welch_source_band_power(), welch_source_bins(), welch_source_tensor(), welch_cross_spectrum(), welch_mode_cross_spectra(), fft_spectrum()})
    if (!r.find(n.name)) r.add(std::move(n));
}

}  // namespace nxr::pipelines::expression
