// `run rfft` STORES each chunk's FFT with its overlap, on the recording's channels, end to end on a tiny synthetic subject (6 channels, 2048 samples at 256 Hz in chunks of
// 256; never a real dataset):
//   1. the statistic `rest_rfft` is stored with three axes (the chunks on the time line, the bins on the transform's frequency line, the coordinates on the channels,
//      every channel in order), and each chunk's values equal numpy's: the chunk with its overlap (reflected where the recording ends) through one rfft, the bins of the span;
//   2. a second run with the same parameters is a cache hit: nothing is computed again;
//   3. refused: an overlap with no transform length.
#include <unistd.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <random>

#include <Eigen/Dense>

#include "check.h"
#include "nxr/bst/projectors.h"
#include "nxr/io/statistic.h"
#include "nxr/io/subject_api.h"
#include "nxr/io/task/task.h"
#include "nxr/io/testing/probe.h"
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

  // ── 1. stored, and each chunk equal to numpy's transform of the chunk with its overlap ──
  const Json run = Json{{"recording", "rest"}, {"overlap_samples", overlap}, {"transform_samples", transform}, {"frequency_span", Json::array({0.0, 60.0})}};
  std::string why;
  std::vector<Json> first;
  try { first = nxrtest::run_definition(ds, sub, "rfft", run); } catch (const std::exception& x) { why = x.what(); }
  std::printf("  rfft, reading the recording: %s\n", why.empty() ? "stored" : why.substr(0, 300).c_str());
  CHECK(why.empty() && !first.empty());
  if (!why.empty()) return nxrtest::finish("test_rfft_store");
  const StoredStatistic st = read_statistic(sub, "rest_rfft");
  const std::int64_t chunks = T / chunk, bins = 120;                     // [0, 60) Hz at 256 / 512 = 0.5 Hz a bin
  CHECK(st.shape.size() == 4 && st.shape[0] == chunks && st.shape[1] == bins && st.shape[2] == M && st.shape[3] == 2);
  CHECK(st.axes.size() == 3);
  if (st.axes.size() == 3) {
    CHECK(st.axes[0]["name"] == "chunk" && st.axes[0]["values"].size() == static_cast<std::size_t>(chunks));
    CHECK(st.axes[1]["name"] == "frequency" && st.axes[1].contains("manifold_id"));
    CHECK(st.axes[2]["name"] == "coordinate" && st.axes[2]["manifold_id"] == id_of("manifold", "sensors"));
    CHECK(st.axes[2]["members"].size() == static_cast<std::size_t>(M) && st.axes[2]["members"][M - 1] == M - 1);
  }
  CHECK(st.producer.value("transform_samples", std::int64_t(0)) == transform && st.producer.value("overlap_samples", std::int64_t(0)) == overlap);
  Eigen::MatrixXd x(M, T);
  for (std::int64_t i = 0; i < M; ++i) for (std::int64_t t = 0; t < T; ++t) x(i, t) = xf[static_cast<std::size_t>(i * T + t)];
  double worst = 0, largest = 0;
  if (st.shape.size() == 4)
    for (std::int64_t k = 0; k < chunks; ++k) {
      const std::int64_t left = std::min(overlap, k * chunk), right = std::min(overlap, T - (k + 1) * chunk);
      const Eigen::MatrixXd present = x.middleCols(k * chunk - left, left + chunk + right);
      const Eigen::MatrixXcd want = nxr::signal::rfft(nxr::signal::padReflect(present, overlap - left, transform - overlap - chunk - right), 1).leftCols(bins);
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
    const Eigen::MatrixXcd projected = nxr::signal::rfft(present, 1).leftCols(bins);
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

  // ── 3. refused: an overlap with no transform length ──
  bool refused = false;
  try { nxrtest::run_definition(ds, sub, "rfft", Json{{"recording", "rest"}, {"overlap_samples", overlap}, {"transform_samples", nullptr}, {"name", "other"}}); } catch (const std::exception&) { refused = true; }
  CHECK(refused);
  return nxrtest::finish("test_rfft_store");
}
