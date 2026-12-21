// `run rfft` STORES each chunk's FFT with its overlap, on the recording's channels, end to end on a tiny synthetic subject (6 channels, 2048 samples at 256 Hz in chunks of
// 256; never a real dataset):
//   0. the store option: `spectra=run` computes and writes nothing (reported with the option); a consumer with `missing: refuse` is refused, naming rfft; an unknown name refused;
//   1. the cross-spectrum field `rest_rfft` is stored as its draws (layout factored) on channels x channels x the transform's frequency line, one draw a chunk (the chunks
//      in its producer, every channel in order), and each chunk's values equal numpy's: the chunk with its overlap (reflected where the recording ends) through one rfft, the bins of the span;
//   2. a second run with the same parameters is a cache hit: nothing is computed again;
//   3. refused: an overlap with no transform length;
//   4. a FILTER IN THE FREQUENCY DOMAIN (the filter definitions' default, `domain: frequency`): `run lowpass` stores the design's zero-phase gain on the stored FFT's bins
//      (`rest_lowpass_gain`, on the FFT's own frequency line), writes no recording, and the stored bins times the gain, inverted (bandSignal), equal the time-domain filter
//      away from the recording's ends; a design that reaches past the FFT's overlap is refused;
//   5. THE BAND ANALYTIC SIGNAL FROM THE STORED FFT (band_analytic's default, `domain: frequency`): no sample read, no transform computed; equal to the time domain's (each block
//      transformed with its overlap) away from the recording's ends, the run's active projector applied the same way.
#include <unistd.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>

#include <Eigen/Dense>

#include "check.h"
#include "stored_draws.h"
#include "nxr/bst/projectors.h"
#include "nxr/io/statistic.h"
#include "nxr/io/store_option.h"
#include "nxr/io/subject_api.h"
#include "nxr/io/task/task.h"
#include "nxr/io/testing/probe.h"
#include "nxr/signal/filters.h"
#include "nxr/signal/fourier.h"
#include "run_definition.h"

using namespace nxr::io;
namespace fs = std::filesystem;

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_rfft_store_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  std::mt19937 rng(7);
  std::normal_distribution<double> nd;
  const std::int64_t M = 6, T = 2048, chunk = 256, overlap = 128, transform = 512;
  const double sfreq = 256.0;

  DatasetWriter ds = create_dataset(root, "demo");
  SubjectWriter sub = SubjectWriter::create(ds, "S1");
  std::vector<float> xf(static_cast<std::size_t>(M * T));
  sub.compose([&] {
    // the channels, the time line and the recording (a 10 Hz rhythm in noise)
    const std::string cid = uuid7();
    std::vector<float> cpos(static_cast<std::size_t>(M * 3));
    for (auto& p : cpos) p = static_cast<float>(nd(rng) * 0.1);
    ManifoldSpec m;
    m.id = cid; m.name = "sensors"; m.path = "sensor/sensors"; m.type = "points"; m.n_vertices = M;
    m.topology = {"none", 0, 1, std::nullopt, {}};
    GeometrySpec g; g.form = "stored"; g.cs_key = "scs"; g.positions_path = "sensor/sensors"; m.geometry = g;
    m.populate = [&](nxr::io::Store&, const std::string&) { sub.write_array("sensor/sensors", view(cpos, {M, 3}), {}, std::nullopt, "manifold", cid); };
    sub.manifold(std::move(m));
    ManifoldSpec tm;
    tm.name = "rest_time"; tm.path = "time/rest_time"; tm.type = "line"; tm.n_vertices = T;
    tm.topology = {"lattice", 1, 1, std::nullopt, {}};
    const auto lc = lattice_counts({T});
    if (lc.n_edges) tm.cols.set("n_edges", *lc.n_edges);
    GeometrySpec tg; tg.form = "closed_form"; tg.cs_key = "clock";
    DimensionSpec d; d.name = "time"; d.n_vertices = T; d.spacing = 1.0 / sfreq; d.origin = 0.0; d.unit = "s";
    tg.dimensions.push_back(d);
    tm.geometry = tg;
    const std::string tid = sub.manifold(std::move(tm));
    const std::string prod = sub.product({cid, tid});
    for (std::int64_t i = 0; i < M; ++i)
      for (std::int64_t t = 0; t < T; ++t)
        xf[static_cast<std::size_t>(i * T + t)] = static_cast<float>(std::cos(2 * M_PI * 10.0 * static_cast<double>(t) / sfreq - 0.3 * static_cast<double>(i)) + 0.1 * nd(rng));
    FieldSpec rec;
    rec.name = "rest"; rec.path = nxr::io::task::Subject::of(sub).node_path(prod, "rest"); rec.kind = "recording"; rec.manifold_id = prod;
    rec.data = view(xf, {M, T}); rec.array.chunks = Shape{M, chunk}; rec.array.compress = false; rec.cols.set("unit", "T");
    sub.field(std::move(rec));
    // AN ACTIVE SSP PROJECTOR on the channels (status 1): the FFT must not apply it (a projector is its own choice, never hidden in an FFT)
    nxr::bst::ProjectorEntry e;
    e.order = 1; e.comment = "ssp 1"; e.method = "SSP"; e.kind = "ssp"; e.status = 1; e.m = static_cast<std::size_t>(M); e.k = 1; e.mask = {true};
    for (std::int64_t i = 0; i < M; ++i) e.components.push_back(1.0 / std::sqrt(static_cast<double>(M)));   // the common mode across the channels
    nxr::bst::export_projectors(sub, {e}, "sensors", cid, "");
  });
  const nxr::io::testing::Probe probe(sub);
  auto id_of = [&](const char* cls, const std::string& name) { const auto r = probe.rows(cls, {{"name", V(name)}}); return r.empty() ? std::string() : text(r.front(), "id"); };

  const Json run = Json{{"recording", "rest"}, {"overlap_samples", overlap}, {"transform_samples", transform}, {"frequency_span", Json::array({0.0, 60.0})}};
  // ── 0. THE STORE OPTION (the caller's, never the definition's): `--store spectra=run` computes the spectra and writes nothing; a later run that needs them refuses under
  //       `missing: refuse` (nothing computed) and recomputes otherwise (part 1, which then stores them); a name the definition does not make is refused ──
  {
    auto written_anywhere = [&](const std::string& name) {
      if (!probe.rows("statistic", {{"name", V(name)}}).empty() || !probe.rows("field", {{"name", V(name)}}).empty()) return true;
      for (const auto& e : fs::recursive_directory_iterator(root)) if (e.path().filename().string().find(name) != std::string::npos) return true;
      return false;
    };
    nxr::pipelines::expression::RunOptions held;
    held.chunks = "all";
    held.store.assign("spectra=run");
    std::vector<Json> reps;
    std::string refusal;
    try { reps = nxr::pipelines::expression::run(ds, sub, nxr::pipelines::expression::load("rfft"), run, held); } catch (const std::exception& x) { refusal = x.what(); }
    if (!refusal.empty()) std::printf("  rfft --store spectra=run: %s\n", refusal.substr(0, 300).c_str());
    bool reported = false;
    for (const auto& r : reps)
      for (const auto& e : r.value("stored", Json::array()))
        reported = reported || (e.value("output", std::string()) == "spectra" && e.value("stored", true) == false && e.value("why", std::string()).find("store option: run") != std::string::npos);
    CHECK(refusal.empty() && reported);
    CHECK(!written_anywhere("rest_rfft"));
    nxr::pipelines::expression::RunOptions strict;
    strict.chunks = "all";
    strict.missing = nxr::io::Missing::refuse;
    refusal.clear();
    try { nxr::pipelines::expression::run(ds, sub, nxr::pipelines::expression::load("notch"), Json{{"recording", "rest"}, {"overlap_samples", overlap}, {"transform_samples", transform}}, strict); }
    catch (const std::exception& x) { refusal = x.what(); }
    std::printf("  notch, missing refuse: %s\n", refusal.substr(0, 300).c_str());
    CHECK(refusal.find("missing: refuse") != std::string::npos && refusal.find("rfft") != std::string::npos);
    CHECK(!written_anywhere("rest_rfft") && !written_anywhere("rest_notch"));
    nxr::pipelines::expression::RunOptions unknown;
    unknown.chunks = "all";
    unknown.store.assign("nothing=run");
    refusal.clear();
    try { nxr::pipelines::expression::run(ds, sub, nxr::pipelines::expression::load("rfft"), run, unknown); } catch (const std::exception& x) { refusal = x.what(); }
    CHECK(refusal.find("nothing") != std::string::npos && refusal.find("spectra") != std::string::npos);
  }

  // ── 1. stored, and each chunk equal to numpy's transform of the chunk with its overlap (a later run: the spectra held above are computed again, not found) ──
  std::string why;
  std::vector<Json> first;
  try { first = nxrtest::run_definition(ds, sub, "rfft", run); } catch (const std::exception& x) { why = x.what(); }
  std::printf("  rfft, reading the recording: %s\n", why.empty() ? "stored" : why.substr(0, 300).c_str());
  CHECK(why.empty() && !first.empty());
  if (!why.empty()) return nxrtest::finish("test_rfft_store");
  const nxrtest::StoredDraws st = nxrtest::read_draws(sub, "rest_rfft");
  const std::int64_t chunks = T / chunk, bins = 120;                     // [0, 60) Hz at 256 / 512 = 0.5 Hz a bin
  CHECK(st.shape.size() == 4 && st.shape[0] == chunks && st.shape[1] == bins && st.shape[2] == M && st.shape[3] == 2);
  CHECK(st.kind == "cross_spectrum" && st.producer.value("chunks", Json::array()).size() == static_cast<std::size_t>(chunks));
  CHECK(st.factors.size() == 3);                                         // channels x channels x the transform's frequency line
  if (st.factors.size() == 3) {
    CHECK(st.factors[0] == id_of("manifold", "sensors") && st.factors[1] == id_of("manifold", "sensors"));
    {   // the transform's one-sided frequency line (a line in the frequency folder, keyed by the time line, n and the rate)
      const auto line = probe.rows("manifold", {{"id", V(st.factors[2])}});
      CHECK(line.size() == 1 && text(line.front(), "type") == "line" && opt_text(line.front(), "path").value_or("").rfind("frequency/", 0) == 0);
    }
  }
  CHECK(st.producer.value("transform_samples", std::int64_t(0)) == transform && st.producer.value("overlap_samples", std::int64_t(0)) == overlap);
  Eigen::MatrixXd x(M, T);
  for (std::int64_t i = 0; i < M; ++i) for (std::int64_t t = 0; t < T; ++t) x(i, t) = xf[static_cast<std::size_t>(i * T + t)];
  double worst = 0, largest = 0;
  if (st.shape.size() == 4)
    for (std::int64_t k = 0; k < chunks; ++k) {
      const std::int64_t left = std::min(overlap, k * chunk), right = std::min(overlap, T - (k + 1) * chunk);
      const Eigen::MatrixXd present = x.middleCols(k * chunk - left, left + chunk + right);
      const Eigen::MatrixXcd want = nxr::spectral::rfft(nxr::spectral::padReflect(present, overlap - left, transform - overlap - chunk - right), 1).leftCols(bins);
      for (std::int64_t b = 0; b < bins; ++b)
        for (std::int64_t r = 0; r < M; ++r) {
          const std::size_t at = static_cast<std::size_t>(((k * bins + b) * M + r) * 2);
          worst = std::max(worst, std::abs(want(r, b) - std::complex<double>(st.values[at], st.values[at + 1])));
          largest = std::max(largest, std::abs(want(r, b)));
        }
    }
  std::printf("  each chunk against numpy's transform of the samples AS RECORDED: largest difference %.3g of the largest value %.3g\n", worst, largest);
  CHECK(largest > 0 && worst <= 1e-5 * largest);
  {   // the projector was there and would have changed the numbers: the projected samples' transform differs from what is stored
    const Eigen::VectorXd u = Eigen::VectorXd::Constant(M, 1.0 / std::sqrt(static_cast<double>(M)));
    const Eigen::MatrixXd P = Eigen::MatrixXd::Identity(M, M) - u * u.transpose();
    const Eigen::MatrixXd present = P * x.middleCols(chunk - overlap, overlap + chunk + overlap);
    const Eigen::MatrixXcd projected = nxr::spectral::rfft(present, 1).leftCols(bins);
    double apart = 0;
    for (std::int64_t b = 0; b < bins; ++b) for (std::int64_t r = 0; r < M; ++r) {
      const std::size_t at = static_cast<std::size_t>(((1 * bins + b) * M + r) * 2);
      apart = std::max(apart, std::abs(projected(r, b) - std::complex<double>(st.values[at], st.values[at + 1])));
    }
    std::printf("  the projected samples' transform differs from what is stored by %.3g (the projector was not applied)\n", apart);
    CHECK(apart > 1e-2 * largest);
    const Json applied = st.producer.value("run", Json()).value("projectors", Json());
    std::printf("  its run's projectors record: %s\n", applied.dump().substr(0, 200).c_str());
    CHECK(!applied.is_object() || applied.value("applied", Json::array()).empty());
  }

  // ── 2. the same parameters again: a cache hit, nothing computed ──
  const std::vector<Json> again = nxrtest::run_definition(ds, sub, "rfft", run);
  CHECK(!again.empty() && again.front().value("hit", false));
  {   // THE CODE'S VERSION NEVER DECIDES REUSE (the PI, 2026-11-30: "The FFT is valid regardless of commit"): it is recorded beside the key, and a result stored by
      // another commit (its key written with that version, as before the rule) is reused all the same
    const auto row = probe.rows("field", {{"name", V(std::string("rest_rfft"))}});
    CHECK(!row.empty());
    if (!row.empty()) {
      Json pr = Json::parse(text(row.front(), "producer_json"));
      CHECK(pr.contains("cache") && !pr["cache"].contains("compute") && pr.contains("made_with") && pr["made_with"].contains("nxr_compute"));
      pr["cache"]["compute"] = "0.0.1+deadbeef";                            // as another commit would have keyed it
      probe.set_producer("field", text(row.front(), "id"), pr.dump());
      const std::vector<Json> other = nxrtest::run_definition(ds, sub, "rfft", run);
      std::printf("  a result stored by another commit: %s\n", !other.empty() && other.front().value("hit", false) ? "reused" : "made again");
      CHECK(!other.empty() && other.front().value("hit", false));
    }
  }

  // ── 3. refused: an overlap with no transform length ──
  bool refused = false;
  try { nxrtest::run_definition(ds, sub, "rfft", Json{{"recording", "rest"}, {"overlap_samples", overlap}, {"transform_samples", nullptr}, {"name", "other"}}); } catch (const std::exception&) { refused = true; }
  CHECK(refused);

  // ── 4. a filter in the frequency domain: its gain on the stored FFT's bins, applied on read ──
  {
    std::string gwhy;
    try { nxrtest::run_definition(ds, sub, "lowpass", Json{{"recording", "rest"}, {"overlap_samples", overlap}, {"transform_samples", transform}, {"upper", 40.0}, {"transition", 10.0}, {"remove_mean", false}}); } catch (const std::exception& e) { gwhy = e.what(); }
    std::printf("  lowpass in the frequency domain: %s\n", gwhy.empty() ? "its gain stored" : gwhy.substr(0, 300).c_str());
    CHECK(gwhy.empty());
    CHECK(probe.rows("field", {{"name", V(std::string("rest_lowpass"))}}).empty());          // no recording written
    if (gwhy.empty()) {
      // the stored FFT above kept [0, 60) Hz; the filter's made_by stores it at full resolution (the rfft's default: every bin, 0 to Nyquist), and the gain is on all its bins
      const StoredStatistic g = read_statistic(sub, "rest_lowpass_gain");
      const nxrtest::StoredDraws full = nxrtest::read_draws(sub, "rest_rfft");
      const std::int64_t all_bins = transform / 2 + 1;
      CHECK(full.shape.size() == 4 && full.shape[1] == all_bins);
      CHECK(g.shape.size() == 1 && g.shape[0] == all_bins);
      CHECK(g.axes.size() == 1 && full.factors.size() == 3 && g.axes[0].value("manifold_id", std::string()) == full.factors[2]);   // the FFT's own frequency line
      nxr::spectral::filters::FilterOptions o = nxr::spectral::filters::brainstormFilterOptions(sfreq);
      o.kind = nxr::spectral::filters::Kind::Lowpass; o.upperEdge = 40.0; o.transitionBandwidth = 10.0; o.removeMean = false;
      const nxr::spectral::filters::Design d = nxr::spectral::filters::design(o);
      double gw = 0;
      Eigen::VectorXd gain(all_bins);
      for (std::int64_t b = 0; b < all_bins; ++b) { gain(b) = g.values[static_cast<std::size_t>(b)]; gw = std::max(gw, std::abs(gain(b) - d.response(b * sfreq / transform, sfreq).real())); }
      std::printf("  the stored gain against the design's response: largest difference %.3g; at 10 Hz %.4f, at 55 Hz %.2g\n", gw, gain(20), gain(110));
      CHECK(gw <= 1e-12 && std::abs(gain(20) - 1.0) < 1e-2 && std::abs(gain(110)) < 1e-2);
      // applied on read, chunk 3 (away from the ends): the time-domain filter's samples
      const std::int64_t k = 3;
      Eigen::MatrixXcd X(all_bins, M);
      for (std::int64_t b = 0; b < all_bins; ++b) for (std::int64_t r = 0; r < M; ++r) { const std::size_t at = static_cast<std::size_t>(((k * all_bins + b) * M + r) * 2); X(b, r) = {full.values[at], full.values[at + 1]}; }
      const Eigen::MatrixXcd z = nxr::spectral::bandSignal(X, 0, gain, transform, overlap, chunk, false);
      const Eigen::MatrixXd want = nxr::spectral::filters::lowpass(x, 40.0, o).middleCols(k * chunk, chunk);
      const double apart = (z.real() - want).cwiseAbs().maxCoeff(), size = want.cwiseAbs().maxCoeff();
      std::printf("  bins x gain inverted against the time-domain filter (chunk %lld): largest difference %.3g of %.3g\n", static_cast<long long>(k), apart, size);
      CHECK(z.rows() == M && z.cols() == chunk && apart <= 1e-4 * size);
    }
    bool far = false;
    try { nxrtest::run_definition(ds, sub, "highpass", Json{{"recording", "rest"}, {"overlap_samples", overlap}, {"transform_samples", transform}, {"lower", 4.0}, {"remove_mean", false}}); } catch (const std::exception& e) { far = std::string(e.what()).find("overlap") != std::string::npos; std::printf("  (%s)\n", std::string(e.what()).substr(0, 300).c_str()); }
    std::printf("  a design reaching past the overlap: %s\n", far ? "refused" : "NOT refused");
    CHECK(far);
  }

  // ── 5. the band analytic signal from the stored FFT (composed into `measure`: the preset sensor_band_amplitude), against the time domain's ──
  {
    auto amplitudes = [&]() {
      std::vector<float> v;
      const auto rows = probe.rows("selection_measurement", {{"measure", V(std::string("amplitude"))}});
      for (const auto& r : rows)
        if (!is_null(r, "array_path")) {
          const ArrayReader a = ArrayReader::open(sub.store(), text(r, "array_path"));
          const auto raw = a.read();
          if (a.dtype() == DType::Float64) { std::vector<double> d(raw.size() / sizeof(double)); std::memcpy(d.data(), raw.data(), raw.size()); v.assign(d.begin(), d.end()); }
          else { v.resize(raw.size() / sizeof(float)); std::memcpy(v.data(), raw.data(), raw.size()); }
        }
      return v;
    };
    auto run_domain = [&](const char* domain, bool replace) {
      const Json cp = Json{{"recording", "rest"}, {"band", "8-12 Hz"}, {"domain", domain}, {"overlap_samples", overlap}, {"transform_samples", transform}, {"frequency_span", Json::array({0.0, 128.0})}, {"overlap", 2.0}};
      std::string why;
      try { nxrtest::run_preset(ds, sub, "measure", "sensor_band_amplitude", Json{{"recording", "rest"}, {"band", "8-12 Hz"}, {"chain_parameters", cp}}, replace); } catch (const std::exception& e) { why = e.what(); }
      std::printf("  sensor_band_amplitude, domain %s: %s\n", domain, why.empty() ? "measured" : why.substr(0, 400).c_str());
      return why;
    };
    CHECK(run_domain("frequency", false).empty());
    const std::vector<float> fa = amplitudes();
    CHECK(run_domain("time", true).empty());
    const std::vector<float> ta = amplitudes();
    CHECK(!fa.empty() && fa.size() == ta.size());
    if (!fa.empty() && fa.size() == ta.size()) {
      // the tiles a chunk away from each end: the middle half of the values (tile-major or channel-major, the middle half of the tiles is inside it either way when compared per index range)
      double apart = 0, size = 0;
      const std::size_t n = fa.size();
      for (std::size_t i = 0; i < n; ++i) { apart = std::max(apart, static_cast<double>(std::abs(fa[i] - ta[i]))); size = std::max(size, static_cast<double>(std::abs(ta[i]))); }
      std::printf("  amplitudes, stored FFT against time domain: largest difference %.3g of %.3g (every tile, the ends included)\n", apart, size);
      CHECK(size > 0.1 && apart <= 2e-3 * size);   // the recording has an active SSP projector: unprojected bins would differ by far more (part 1)
    }
  }
  return nxrtest::finish("test_rfft_store");
}
