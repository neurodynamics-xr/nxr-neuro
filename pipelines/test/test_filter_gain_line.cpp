// A FILTER'S GAIN FROM THE FREQUENCY LINE ALONE (`gain_from: frequency_line`), on a tiny synthetic subject (6 channels, 1024 samples at 256 Hz; never a real dataset):
//   1. `run lowpass --gain_from frequency_line` stores `rest_lowpass_gain` with NO stored chunk FFT (no `rest_rfft` cross-spectrum is made) and writes no recording;
//   2. the same filter the old way (gain_from stored_fft, the default: the FFT made first and stored) gives the gain bin for bin equal, on the same frequency line, with the same
//      producer fields (sfreq, transform_samples, overlap_samples, first_bin, bins);
//   3. a frequency_span keeps the bins the pipeline rfft would keep: the gain is the first bins of the full one, first_bin and bins recorded;
//   4. a design that reaches past the transform's overlap is refused, as with a stored FFT.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>

#include "check.h"
#include "nxr/io/statistic.h"
#include "nxr/io/subject_api.h"
#include "nxr/io/task/task.h"
#include "nxr/io/testing/probe.h"
#include "run_definition.h"

using namespace nxr::io;
namespace fs = std::filesystem;

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_filter_gain_line_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  std::mt19937 rng(7);
  std::normal_distribution<double> nd;
  const std::int64_t M = 6, T = 1024, chunk = 256, overlap = 128, transform = 512;
  const double sfreq = 256.0;

  DatasetWriter ds = create_dataset(root, "demo");
  SubjectWriter sub = SubjectWriter::create(ds, "S1");
  std::vector<float> xf(static_cast<std::size_t>(M * T));
  sub.compose([&] {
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
      for (std::int64_t t = 0; t < T; ++t) xf[static_cast<std::size_t>(i * T + t)] = static_cast<float>(std::cos(2 * M_PI * 10.0 * static_cast<double>(t) / sfreq) + 0.1 * nd(rng));
    FieldSpec rec;
    rec.name = "rest"; rec.path = nxr::io::task::Subject::of(sub).node_path(prod, "rest"); rec.kind = "recording"; rec.manifold_id = prod;
    rec.data = view(xf, {M, T}); rec.array.chunks = Shape{M, chunk}; rec.array.compress = false; rec.cols.set("unit", "T");
    sub.field(std::move(rec));
  });
  const nxr::io::testing::Probe probe(sub);
  const Json common = Json{{"recording", "rest"}, {"overlap_samples", overlap}, {"transform_samples", transform}, {"upper", 40.0}, {"transition", 10.0}, {"remove_mean", false}};
  auto with = [&](Json extra) { Json j = common; for (auto& [k, v] : extra.items()) j[k] = v; return j; };
  auto stored = [&](const std::string& name) { return !probe.rows("statistic", {{"name", V(name)}}).empty() || !probe.rows("field", {{"name", V(name)}}).empty(); };

  // ── 1. the gain from the frequency line alone: nothing but the gain is stored ──
  std::string why;
  try { nxrtest::run_definition(ds, sub, "lowpass", with(Json{{"gain_from", "frequency_line"}, {"name", "rest_line"}})); } catch (const std::exception& e) { why = e.what(); }
  std::printf("  lowpass, gain_from frequency_line: %s\n", why.empty() ? "its gain stored" : why.substr(0, 400).c_str());
  CHECK(why.empty());
  if (!why.empty()) return nxrtest::finish("test_filter_gain_line");
  CHECK(stored("rest_line_gain"));
  CHECK(!stored("rest_rfft"));                                                          // no chunk FFT was made or stored
  CHECK(probe.rows("field", {{"name", V(std::string("rest_line"))}}).empty());          // no recording written
  const StoredStatistic line = read_statistic(sub, "rest_line_gain");

  // ── 2. the old way (the FFT made first and stored): the gain equal bin for bin ──
  std::string why2;
  try { nxrtest::run_definition(ds, sub, "lowpass", with(Json{{"name", "rest_fft"}})); } catch (const std::exception& e) { why2 = e.what(); }
  CHECK(why2.empty());
  if (!why2.empty()) { std::printf("  lowpass, stored FFT: %s\n", why2.substr(0, 400).c_str()); return nxrtest::finish("test_filter_gain_line"); }
  CHECK(stored("rest_rfft"));
  const StoredStatistic old = read_statistic(sub, "rest_fft_gain");
  const std::int64_t all_bins = transform / 2 + 1;
  CHECK(line.shape.size() == 1 && old.shape.size() == 1 && line.shape[0] == all_bins && old.shape[0] == all_bins && line.values.size() == old.values.size());
  double apart = 0;
  for (std::size_t b = 0; b < std::min(line.values.size(), old.values.size()); ++b) apart = std::max(apart, std::abs(line.values[b] - old.values[b]));
  std::printf("  gain from the line against the gain on the stored FFT: %lld bins, largest difference %.3g\n", static_cast<long long>(all_bins), apart);
  CHECK(apart == 0.0);
  CHECK(line.axes.size() == 1 && old.axes.size() == 1 && line.axes[0].value("manifold_id", std::string()) == old.axes[0].value("manifold_id", std::string("?")));   // the same frequency line
  for (const char* k : {"sfreq", "transform_samples", "overlap_samples", "first_bin", "bins"}) {
    CHECK(line.producer.contains(k) && old.producer.contains(k) && line.producer[k] == old.producer[k]);
  }

  // ── 3. a frequency span keeps the bins the pipeline rfft would: [0, 60) Hz at 0.5 Hz a bin ──
  std::string why3;
  try { nxrtest::run_definition(ds, sub, "lowpass", with(Json{{"gain_from", "frequency_line"}, {"frequency_span", Json::array({0.0, 60.0})}, {"name", "rest_span"}})); } catch (const std::exception& e) { why3 = e.what(); }
  CHECK(why3.empty());
  if (why3.empty()) {
    const StoredStatistic sp = read_statistic(sub, "rest_span_gain");
    CHECK(sp.shape.size() == 1 && sp.shape[0] == 120 && sp.producer.value("first_bin", std::int64_t(-1)) == 0 && sp.producer.value("bins", std::int64_t(0)) == 120);
    double d3 = 0;
    for (std::size_t b = 0; b < sp.values.size() && b < old.values.size(); ++b) d3 = std::max(d3, std::abs(sp.values[b] - old.values[b]));
    CHECK(d3 == 0.0);
  }

  // ── 4. a design reaching past the overlap is refused ──
  bool far = false;
  try { nxrtest::run_definition(ds, sub, "highpass", Json{{"recording", "rest"}, {"gain_from", "frequency_line"}, {"overlap_samples", overlap}, {"transform_samples", transform}, {"lower", 4.0}, {"remove_mean", false}, {"name", "rest_far"}}); }
  catch (const std::exception& e) { far = std::string(e.what()).find("overlap") != std::string::npos; }
  std::printf("  a design reaching past the overlap: %s\n", far ? "refused" : "NOT refused");
  CHECK(far);
  return nxrtest::finish("test_filter_gain_line");
}
