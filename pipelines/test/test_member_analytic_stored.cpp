// The node `spectral.member_analytic_stored` (pipelines/src/flow_steps.cpp): one filter-bank member's analytic signal at the frames of a frame grid, read from the recording's STORED chunk FFT
// (no sample read, no transform computed), through the graph's dispatch point, on a synthetic recording whose chunk FFT is made here as the pipeline rfft stores it (each chunk with its overlap on each
// side, reflected where the recording ends, one unscaled one-sided transform, the bins of [0, 60) Hz, float32):
//   - at the frames away from the recording's ends (where rfft reflects and wt zero-pads) it equals the compute function wt(bank, member, record, instants) on the whole projected record;
//   - blocks smaller than the stored chunks give the same frames; the frames are the grid's (a frame belongs to the block holding its start) and the output is complex, on the kept channels;
//   - the projector and the kernel's channels are applied to the stored bins (a projector is a linear map of the channels);
//   - refused, naming the numbers: an overlap shorter than the member's reach, and bins read that cut the member's gain.
// Synthetic data only (compute/test/frames_wt_inputs.h).
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <string>

#include "check.h"
#include "frames_wt_inputs.h"
#include "nxr/expression/dispatch.h"
#include "nxr/expression/node.h"
#include "nxr/pipelines/flow_steps.h"
#include "nxr/spectral/line/fourier.h"
#include "nxr/spectral/line/timefilterbank.h"
#include "nxr/spectral/line/wavelet.h"

namespace ng = nxr::expression;
namespace tb = nxr::spectral::timefilterbank;
using ng::Json;

namespace {
// the recording's chunk FFT as the pipeline rfft stores it: [chunks x bins x channels x 2] float32, with its producer
ng::Array stored_fft(const Eigen::MatrixXd& rec, double fs, std::int64_t chunk, std::int64_t overlap, double hi_hz) {
  const std::int64_t R = rec.rows(), N = rec.cols(), T = chunk + 2 * overlap;
  const auto [first_bin, bins] = nxr::spectral::rfftBinsIn(0.0, hi_hz, fs, T);
  std::vector<std::int64_t> firsts;
  for (std::int64_t f = 0; f < N; f += chunk) firsts.push_back(f);
  const std::int64_t C = static_cast<std::int64_t>(firsts.size());
  ng::Array S;
  S.single.resize(static_cast<std::size_t>(C * bins * R * 2));
  Json chunks = Json::array();
  for (std::int64_t k = 0; k < C; ++k) {
    const std::int64_t f = firsts[static_cast<std::size_t>(k)], own = std::min(chunk, N - f);
    const std::int64_t takeLeft = std::min(f, overlap), takeRight = std::min(N - f - own, T - overlap - own), width = takeLeft + own + takeRight;
    const Eigen::MatrixXd present = rec.middleCols(f - takeLeft, width);
    const Eigen::MatrixXd x = nxr::spectral::padReflect(present, overlap - takeLeft, T - overlap - own - takeRight);
    const Eigen::MatrixXcd X = nxr::spectral::rfft(x, 1);                                    // [channels x T/2 + 1]
    for (std::int64_t q = 0; q < bins; ++q)
      for (std::int64_t r = 0; r < R; ++r) {
        const std::size_t i = static_cast<std::size_t>(((k * bins + q) * R + r) * 2);
        S.single[i] = static_cast<float>(X(r, first_bin + q).real()); S.single[i + 1] = static_cast<float>(X(r, first_bin + q).imag());
      }
    chunks.push_back(Json{{"first", f}, {"samples", own}});
  }
  S.meta["shape"] = std::vector<std::int64_t>{C, bins, R, 2};
  S.meta["producer"] = Json{{"sfreq", fs}, {"transform_samples", T}, {"overlap_samples", overlap}, {"first_bin", first_bin}, {"bins", bins}, {"chunks", chunks}};
  return S;
}
std::string refusal(const std::function<void()>& f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return std::string();
}
}  // namespace

int main() {
  nxr::pipelines::expression::register_flow_nodes();
  const ng::NodeSpec& node = ng::registry().at("spectral.member_analytic_stored");
  CHECK(node.traits.declared() && node.frame_place);
  const std::int64_t N = fwi::kN, R = fwi::kC, chunk = 1024;
  const std::int64_t count = static_cast<std::int64_t>(std::ceil(static_cast<double>(N) / fwi::kHop - 1e-9));
  const std::vector<std::int32_t> kept = {2, 0};                      // the kernel's channels, in its order
  const std::int64_t M = static_cast<std::int64_t>(kept.size());

  Json p = Json::object();
  for (const auto& ps : node.parameters) p[ps.name] = ps.def;
  p["family"] = "morlet"; p["gain"] = 2.0; p["freq"] = 10.0;
  const Json record = Json{{"grid", Json{{"kind", "time"}, {"origin", 0}, {"hop", 3}, {"hop_exact", fwi::kHop}, {"count", count}, {"rate", fwi::kFs}}}};

  // the bank as the node designs it, and the member's reach to the node's tolerance: the stored FFT's overlap is made to hold it
  tb::Design d(tb::Family::Morlet, 2.0, tb::Sides::Analytic); d.centres = {10.0}; d.cycles = 6.0;
  const tb::TimeFilterbank bank = tb::timeBank(d, nxr::spectral::next_fast_len(static_cast<std::size_t>(std::ceil(fwi::kFs / 0.5)), true), fwi::kFs);
  const std::int64_t reach = static_cast<std::int64_t>(tb::haloOf(bank, 0, 1e-6)), overlap = reach + 16;
  std::printf("  the member's reach %lld samples, the stored FFT's overlap %lld, transform %lld\n", static_cast<long long>(reach), static_cast<long long>(overlap), static_cast<long long>(chunk + 2 * overlap));

  ng::Types in;
  ng::PortType x; x.cls = ng::PortClass::field; x.value = ng::ValueType::real; x.axis = ng::Axis::samples; x.sfreq = fwi::kFs;
  in["x"] = x;
  ng::PortType st; st.cls = ng::PortClass::field;
  in["spectra"] = st;
  ng::PortType k; k.cls = ng::PortClass::operator_;
  in["channels_of"] = k;
  in["projector"] = k;
  ng::PortType t; t.cls = ng::PortClass::selection;
  t.facts["value"] = Json{{"row", Json{{"params_json", record.dump()}}}};
  in["tiling"] = t;
  const ng::Planned planned = node.plan(in, p);
  const ng::PortType& z = planned.out.at("z");
  CHECK(z.axis == ng::Axis::frames && z.value == ng::ValueType::complex);
  CHECK(z.sfreq && std::fabs(*z.sfreq - fwi::kFs / fwi::kHop) < 1e-9);
  CHECK(planned.halo == 0);                                          // no context read from the recording: the stored FFT's overlap is it

  // a projector P = I - u u^T (one unit vector removed), applied by the node to the stored bins
  Eigen::VectorXd u(R); u << 1.0, -2.0, 0.5; u.normalize();
  const Eigen::MatrixXd P = Eigen::MatrixXd::Identity(R, R) - u * u.transpose();
  ng::Array projector; projector.rows = R; projector.cols = R;
  for (std::int64_t i = 0; i < R; ++i) for (std::int64_t j = 0; j < R; ++j) projector.data.push_back(P(i, j));

  const Eigen::MatrixXd rec = fwi::recording();
  auto constants_with = [&](std::int64_t ov, double hi_hz) {
    ng::Arrays c;
    c["spectra"] = stored_fft(rec, fwi::kFs, chunk, ov, hi_hz);
    c["channels_of"].meta["channels"] = kept;
    c["tiling"].meta["params"] = record;
    c["projector"] = projector;
    return c;
  };
  ng::Shared shared;
  const ng::Arrays constants = constants_with(overlap, 60.0);                 // the call holds a reference: kept alive here
  ng::NodeCall prep = ng::NodeCall::prepare(in, constants, p, shared);
  ng::dispatch(node, prep);

  auto run = [&](std::int64_t own) {                       // the frames of every block of `own` samples (inside the stored chunks), gathered
    std::vector<std::complex<double>> all(static_cast<std::size_t>(M * count));
    std::int64_t frames_seen = 0;
    for (std::int64_t first = 0; first < N; first += own) {
      const std::int64_t n = std::min(own, N - first);
      ng::Block b; b.rows = R; b.width = n; b.left = 0; b.right = 0;          // the recording's shape only: no sample is read
      const ng::Blocks bi{{"x", b}};
      const ng::Place place{first, n, nullptr};
      ng::NodeCall call = ng::NodeCall::chunk(prep.made, bi, 0, place);
      ng::dispatch(node, call);
      const ng::Block& y = call.made_blocks.at("z");
      CHECK(y.complex() && y.rows == M);
      ng::NodeCall fp = ng::NodeCall::frame_place(prep.made, place);
      ng::dispatch(node, fp);
      CHECK(fp.made_frames.n == y.width);
      for (std::int64_t r = 0; r < M; ++r) for (std::int64_t j = 0; j < y.width; ++j)
        all[static_cast<std::size_t>(r * count + fp.made_frames.first + j)] = {y.re[static_cast<std::size_t>(r * y.width + j)], y.im[static_cast<std::size_t>(r * y.width + j)]};
      frames_seen += y.width;
    }
    CHECK(frames_seen == count);
    return all;
  };
  const auto stored = run(chunk), halves = run(chunk / 2);

  // wt on the whole projected record, at the frames' instants
  const Eigen::MatrixXd projected = P * rec;
  Eigen::MatrixXd picked(M, N);
  for (std::int64_t r = 0; r < M; ++r) picked.row(r) = projected.row(kept[static_cast<std::size_t>(r)]);
  Eigen::VectorXd at(count); for (std::int64_t j = 0; j < count; ++j) at(j) = static_cast<double>(j) * fwi::kHop;
  const Eigen::MatrixXcd direct = nxr::spectral::wt(bank, 0, picked, at);
  double e0 = 0, e1 = 0, peak = 0;
  for (std::int64_t r = 0; r < M; ++r) for (std::int64_t j = 0; j < count; ++j) {
    const auto w = stored[static_cast<std::size_t>(r * count + j)];
    peak = std::max(peak, std::abs(w));
    e1 = std::max(e1, std::abs(halves[static_cast<std::size_t>(r * count + j)] - w));
    if (at(j) >= static_cast<double>(reach) && at(j) <= static_cast<double>(N - reach)) e0 = std::max(e0, std::abs(w - direct(r, j)));   // away from the ends
  }
  std::printf("  stored FFT vs wt on the whole record (interior frames): %.2e; blocks of %lld vs %lld: %.2e (peak %.3g)\n", e0, static_cast<long long>(chunk / 2), static_cast<long long>(chunk), e1, peak);
  CHECK(e0 < 1e-5 * peak);
  CHECK(e1 == 0.0);                                                   // the same stored chunk, the same instants: the same numbers

  // refused, naming the numbers: an overlap shorter than the member's reach; bins read that cut the member's gain
  {
    ng::Shared s2;
    const ng::Arrays short_constants = constants_with(reach / 2, 60.0), cut_constants = constants_with(overlap, 11.0);
    ng::NodeCall short_overlap = ng::NodeCall::prepare(in, short_constants, p, s2);
    const std::string why = refusal([&] { ng::dispatch(node, short_overlap); });
    std::printf("  refused: %s\n", why.c_str());
    CHECK(why.find("overlap") != std::string::npos && why.find(std::to_string(reach)) != std::string::npos);
    ng::NodeCall cut = ng::NodeCall::prepare(in, cut_constants, p, s2);
    const std::string why2 = refusal([&] { ng::dispatch(node, cut); });
    std::printf("  refused: %s\n", why2.c_str());
    CHECK(why2.find("frequency_span") != std::string::npos);
  }
  return nxrtest::finish("member_analytic_stored");
}
