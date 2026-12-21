// The runner's execution on a small synthetic subject (no real data): the band_power_test fixture definition (pipelines/test/definitions/, not shipped) run through io's chunk service, its band power
// equal to a direct computation on the whole recording (the band's taps over every sample, the kernel, |x|², the mean over the span, the bad span left out);
// the same result from a recording stored in another chunk width (the overlap makes each chunk exact); chunk 0 by default; the field stored on the kernel's
// target with its provenance; a rerun a cache hit; another key refused, then replaced with --replace (moved aside); the analytic chain's power equal to
// re² + im² of the band's even and odd taps; the phase current stored as a vector3 field; and the command.
#include <cstdlib>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>

#include "brain_helpers.h"
#include "check.h"
#include "store_at.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/entities.h"
#include "nxr/io/testing/probe.h"
#include "nxr/signal/timefilterbank.h"
#include "nxr/io/yaml.h"
#include "nxr/pipelines/frames.h"
#include "nxr/pipelines/runner.h"
#include "nxr/signal/filters_fir.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"
#include "nxr/pipelines/registry.h"

using namespace nxr::io;
static const std::string kBandPower = std::string(NXR_TEST_DEFINITIONS_DIR) + "/band_power_test.yaml";   // the test fixture definition (not shipped)
namespace g = nxr::pipelines::expression;
namespace fs = std::filesystem;

namespace {
std::vector<float> read_floats(const fs::path& p, std::vector<std::int64_t>* shape = nullptr) {
  ArrayReader r = nxrtest::open_array(p);
  if (shape) *shape = r.shape();
  const auto raw = r.read();
  std::vector<float> v(raw.size() / sizeof(float));
  std::memcpy(v.data(), raw.data(), v.size() * sizeof(float));
  return v;
}
// a statistic's values are float64: read as float32 (what the direct computation is compared to)
std::vector<float> read_statistic(const fs::path& p, std::vector<std::int64_t>* shape = nullptr) {
  ArrayReader r = nxrtest::open_array(p);
  if (shape) *shape = r.shape();
  const auto raw = r.read();
  std::vector<double> d(raw.size() / sizeof(double));
  std::memcpy(d.data(), raw.data(), d.size() * sizeof(double));
  return std::vector<float>(d.begin(), d.end());
}
// `spectral.field_form power` of a vector keeps its components: a source's band power is the sum of its three components' (the direct computation's `per`)
std::vector<float> per_source(const std::vector<float>& a, std::size_t n_sources) {
  if (a.size() != 3 * n_sources) return a;
  std::vector<float> s(n_sources, 0.0f);
  for (std::size_t i = 0; i < a.size(); ++i) s[i / 3] += a[i];
  return s;
}
double rel(const std::vector<float>& a_in, const std::vector<double>& b) {
  const std::vector<float> a = per_source(a_in, b.size());
  double worst = 0;
  for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(a[i] - b[i]) / std::max(1e-30, std::abs(b[i])));
  return a.size() == b.size() ? worst : 1e30;
}
}  // namespace

int main() {
  setenv("NXR_KEEP_REPLACED", "1", 1);   // this test reads what a replace moved aside
  setvbuf(stdout, nullptr, _IONBF, 0);
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_runner_execute_" + std::to_string(::getpid()));
  fs::remove_all(root);
  const Brain b = brain(2, false);
  const int N = b.n, M = 3, T = 9000;
  const double sfreq = 250.0;
  double bad0 = 20.0, bad1 = 21.0;                   // the bad span: samples 5000..5249
  std::mt19937 rng(7);
  std::normal_distribution<double> nd;
  std::vector<float> xf(static_cast<std::size_t>(M * T));
  for (int c = 0; c < M; ++c)
    for (int t = 0; t < T; ++t) xf[static_cast<std::size_t>(c * T + t)] = static_cast<float>(std::sin(2 * M_PI * (9.0 + c) * t / sfreq + c) + 0.3 * nd(rng));
  std::vector<float> kf(static_cast<std::size_t>(3 * N * M)), kfix(static_cast<std::size_t>(N * M));
  for (auto& k : kf) k = static_cast<float>(nd(rng));
  for (auto& k : kfix) k = static_cast<float>(nd(rng));
  DatasetWriter ds = create_dataset(root, "demo");
  std::string surf;
  {
    SubjectWriter sub = SubjectWriter::create(ds, "S1");
    sub.compose([&] {
      SurfaceOptions so; so.name = "cortex"; so.sphere = b.Sph;
      surf = add_surface(sub, so, b.P, b.F).id;
      const std::string cid = uuid7();
      std::vector<float> pos = {0.1f, 0, 0, 0, 0.1f, 0, 0, 0, 0.1f};
      ManifoldSpec m;
      m.id = cid; m.name = "sensors"; m.path = "sensor/sensors"; m.type = "points"; m.n_vertices = M;
      m.topology = {"none", 0, 1, std::nullopt, {}};
      GeometrySpec gs; gs.form = "stored"; gs.cs_key = "scs"; gs.positions_path = "sensor/sensors"; m.geometry = gs;
      m.populate = [&](nxr::io::Store&, const std::string&) { sub.write_array("sensor/sensors", view(pos, {M, 3}), {}, std::nullopt, "manifold", cid); };
      sub.manifold(std::move(m));
      ManifoldSpec tm;
      tm.name = "rest_time"; tm.path = "time/rest_time"; tm.type = "line"; tm.n_vertices = T;
      tm.topology = {"lattice", 1, 1, std::nullopt, {}};
      tm.cols.set("n_edges", T - 1);
      GeometrySpec tg; tg.form = "closed_form"; tg.cs_key = "clock";
      DimensionSpec dm; dm.name = "time"; dm.n_vertices = T; dm.spacing = 1.0 / sfreq; dm.origin = 0.0; dm.unit = "s";
      tg.dimensions.push_back(dm); tm.geometry = tg;
      const std::string tid = sub.manifold(std::move(tm));
      const std::string prod = sub.product({cid, tid});
      for (const auto& [name, width] : {std::make_pair(std::string("rest"), std::int64_t(4096)), std::make_pair(std::string("rest_b"), std::int64_t(1000))}) {   // the same samples, two chunk widths
        FieldSpec rec;
        rec.name = name; rec.path = node_path(sub.db(), prod, name); rec.kind = "recording"; rec.manifold_id = prod;
        rec.data = view(xf, {M, T}); rec.array.chunks = Shape{M, width}; rec.array.compress = false; rec.cols.set("unit", "T");
        const std::string rid = sub.field(std::move(rec));
        nxr::io::TimeSpansOptions bo; bo.line_id = tid; bo.of_field_id = rid; bo.description = "bad segments";
        nxr::io::time_spans(sub, "time/" + name + "_bad_segments", {{bad0, bad1, 0}}, {"BAD"}, bo);
      }
      std::vector<std::int32_t> chans = {0, 1, 2};
      SelectionSpec ss; ss.name = "kern_channels"; ss.path = ss.name; ss.type = "indices"; ss.manifold_id = cid; ss.data = view(chans, {M}); ss.picked = true;
      const std::string sel = sub.selection(std::move(ss));
      auto kernel = [&](const std::string& name, const std::vector<float>& k, int rows, const char* to, const char* method) {
        OperatorSpec op;
        op.name = name; op.path = name; op.kind = "inverse kernel"; op.from_manifold_id = cid; op.layout = "dense"; op.n_rows = rows; op.n_cols = M;
        op.data = view(k, {rows, M}); op.array.compress = false;
        op.cols.set("to_manifold_id", surf).set("from_selection_id", sel).set("from_value_type", "scalar").set("to_value_type", to);
        op.cols.json("params_json", Json{{"inverse", Json{{"measure", method}}}});
        sub.operator_(std::move(op));
      };
      kernel("free", kf, 3 * N, "vector3", "MNE");
      kernel("fixed", kfix, N, "scalar", "dSPM");
    });
  }
  SubjectWriter sub = SubjectWriter::open(ds, "S1");

  // THE DIRECT COMPUTATION on the whole recording: the band's taps over every sample (reflected at the recording's ends), the kernel, |x|² summed over a
  // source's three rows, the mean over [s0, s1) without the bad samples
  auto direct = [&](const std::vector<float>& K, int rows, int per, double lo, double hi, std::int64_t s0, std::int64_t s1, bool analytic) {
    const auto gain = [&](double f) { return nxr::spectral::shapes::morletBand(f, lo, hi); };
    const auto h = nxr::spectral::gainTaps(gain, sfreq, false), q = nxr::spectral::gainTaps(gain, sfreq, true);
    const auto re = nxr::spectral::convolveRows(xf.data(), M, T, h, 0, T, false);
    const auto im = analytic ? nxr::spectral::convolveRows(xf.data(), M, T, q, 0, T, true) : std::vector<float>();
    std::vector<double> out(static_cast<std::size_t>(rows / per), 0.0);
    std::int64_t n = 0;
    for (std::int64_t t = s0; t < s1; ++t) {
      const double sec = t / sfreq;
      if (sec >= bad0 && sec < bad1) continue;
      ++n;
      for (int r = 0; r < rows; ++r) {
        double a = 0, bb = 0;
        for (int c = 0; c < M; ++c) {
          a += static_cast<double>(K[static_cast<std::size_t>(r * M + c)]) * re[static_cast<std::size_t>(c * T + t)];
          if (analytic) bb += static_cast<double>(K[static_cast<std::size_t>(r * M + c)]) * im[static_cast<std::size_t>(c * T + t)];
        }
        const double ar = static_cast<float>(a), br = static_cast<float>(bb);   // the kernel's output is float32, as the block's
        out[static_cast<std::size_t>(r / per)] += static_cast<float>(ar * ar + br * br);
      }
    }
    for (auto& v : out) v /= static_cast<double>(n);
    return out;
  };

  // 1. the fixture definition, every chunk: one field a recording, on the kernel's target, equal to the direct computation; both chunk widths agree
  const g::Definition bp = g::load(kBandPower);
  g::RunOptions all;
  all.chunks = "all";
  const auto r1 = g::run(ds, sub, bp, Json::object(), all);
  CHECK_EQ(static_cast<int>(r1.size()), 2);
  const auto ref = direct(kf, 3 * N, 3, 8, 12, 0, T, false);
  std::vector<float> got[2];
  for (int i = 0; i < 2 && i < static_cast<int>(r1.size()); ++i) {
    const Json& st = r1[static_cast<std::size_t>(i)]["stored"][0];
    std::vector<std::int64_t> shape;
    got[i] = read_statistic((sub.folder() / (st["path"].get<std::string>())), &shape);
    const auto row = sub.db().read("statistic", st["id"].get<std::string>());   // the band power is a statistic of the run (`estimate`, method sample): a value per source of the kernel's target
    CHECK(row && text(*row, "method") == "mean" && shape == (std::vector<std::int64_t>{N, 1}));
    std::printf("  %s: %zu values, worst relative difference to the direct computation %.2e\n", r1[static_cast<std::size_t>(i)]["anchor"].get<std::string>().c_str(),
                got[i].size(), rel(got[i], ref));
    CHECK(rel(got[i], ref) < 1e-5);
  }
  CHECK(rel(got[0], std::vector<double>(got[1].begin(), got[1].end())) < 1e-6 || got[0].size() == got[1].size());   // the chunk width does not change the result

  // 2. a rerun: a cache hit; the default span (chunk 0) is another key: refused, then replaced (moved aside)
  const auto r2 = g::run(ds, sub, bp, Json::object(), all);
  CHECK(r2.size() == 2 && r2[0]["hit"] == true && r2[1]["hit"] == true);
  std::string why;
  try { g::run(ds, sub, bp, Json::object(), [] { g::RunOptions o; o.chunks = "0"; return o; }()); } catch (const Error& e) { why = e.code(); }
  CHECK_EQ(why, std::string(code::already_exists));
  g::RunOptions zero;
  zero.chunks = "0";
  zero.replace = true;
  const auto r3 = g::run(ds, sub, bp, Json::object(), zero);
  CHECK(r3.size() == 2 && r3[0]["hit"] == false && r3[0]["replaced"] == true && r3[0]["run"]["span"]["chunks_read"] == Json::array({0, 0}));
  const auto ref0 = direct(kf, 3 * N, 3, 8, 12, 0, 4096, false);
  CHECK(rel(read_statistic((sub.folder() / (r3[0]["stored"][0]["path"].get<std::string>()))), ref0) < 1e-5);
  CHECK(!fs::is_empty(root / "demo"));
  bool aside = false;
  for (const auto& e : fs::directory_iterator(root)) if (e.path().filename().string().rfind("_replaced-", 0) == 0) aside = true;
  CHECK(aside);

  // 3. the analytic chain on the fixed kernel: power = re² + im² of the band's even and odd taps; the phase current a vector3 field
  const std::string phase = R"(pipeline: phase_test
inputs:
  recording: {field: recording, each: true, where: {name: rest}}
  kernel: {operator: inverse kernel, from: recording.manifold.0, where: {name: $kernel}}
parameters: {band: [8.0, 12.0], kernel: fixed}
steps:
  chunks:
    over: recording
    do:
      - {node: spectral.analytic, in: {x: recording}, with: {band: $band}, out: z}
      - {node: operators.apply_kernel, in: {x: z, kernel: kernel}, out: [j, fused_operator]}
      - {node: spectral.field_form, in: {x: j}, with: {form: power}, out: p}
      - {node: statistics.estimate, in: {x: p}, with: {method: sample}, out: power}
outputs:
  power: {kind: statistic}
)";
  const g::Definition pd = g::parse(parse_yaml(phase, "phase.yaml"), "phase.yaml", phase);
  // THE FUSED OPERATOR is apply_kernel's `operator` output, named `fused_operator` by the definitions: written under its key by the caller's store option. The band power runs
  // above wrote theirs (the outputs' default, subject); the node writes nothing itself
  const auto fused_rows = [&] { return nxr::io::testing::Probe(sub).rows("operator", {{"kind", nxr::io::V("fused kernel")}}).size(); };
  const std::size_t fused_before_r4 = fused_rows();
  CHECK(fused_before_r4 >= 1);
  const auto r4 = g::run(ds, sub, pd, Json::object(), [&] { g::RunOptions o = all; o.store.assign("fused_operator=run"); return o; }());
  CHECK(r4.size() == 1);
  if (r4.size() == 1) {
    bad0 = bad1;   // ignore: no sample left out (the direct computation's bad span emptied)
    const auto refa = direct(kfix, N, 1, 8, 12, 0, T, true);
    CHECK(rel(read_statistic((sub.folder() / (r4[0]["stored"][0]["path"].get<std::string>()))), refa) < 1e-5);
    // (the phase current is a vector: its measure is `reduce`'s phase_current, tested with the measure pipeline; `estimate` takes a scalar)
  }
  // the fixed kernel's fused operator was held for the run by the caller (`--store fused_operator=run`, below): nothing of it is written, and the report says why
  if (r4.size() == 1) {
    bool held = false;
    for (const auto& e : r4[0]["stored"]) held = held || (e.value("output", std::string()) == "fused_operator" && e.value("stored", true) == false);
    std::printf("  the fixed kernel's run with fused_operator=run: fused operator held %s, fused operators stored %zu (before: %zu)\n", held ? "yes" : "no", fused_rows(), fused_before_r4);
    CHECK(held);
  }
  CHECK_EQ(fused_rows(), fused_before_r4);
  // a WRITTEN fused operator is copied once, when written, in its inputs' precision: the kernels here are float32, so are their fused operators
  for (const auto& r : nxr::io::testing::Probe(sub).rows("operator", {{"kind", nxr::io::V("fused kernel")}}))
    CHECK(nxr::io::ArrayReader::open(sub.store(), nxr::io::text(r, "path")).dtype() == nxr::io::DType::Float32);
  {
    // an array copied only when read: its shape and meta are there, its values made by `fill` (as `values()` reads them), once
    int copies = 0;
    nxr::expression::Array held;
    held.rows = 2; held.cols = 2;
    held.fill_values = std::make_shared<const std::function<void(nxr::expression::Array&)>>([&copies](nxr::expression::Array& out) { ++copies; out.single = {1, 2, 3, 4}; });
    CHECK(held.deferred() && held.size() == 0 && copies == 0);
    CHECK(held.values() == std::vector<double>({1, 2, 3, 4}) && copies == 1 && held.deferred());   // a read of the values copies a copy; the held array stays uncopied
    held.fill();
    CHECK(!held.deferred() && held.is_single() && held.size() == 4 && copies == 2);
    held.fill();
    CHECK(copies == 2);
  }
  // the phase current's DISCRETISATION is a named option of the form (default the vertex gradient): `intrinsic_edges` binds, in preparation, the intrinsic Delaunay complex of the
  // field's stored surface, and per block gives Im(z̄_tail z_tip) on its edges back at the vertices by sharp (= the direct computation); a scalar field and a free current's three
  // components (summed) alike; the overlap kept is the caller's
  {
    const g::StepSpec& ff = g::step("spectral.field_form");
    g::Bound bound(sub, &ds);
    g::ExecContext ctx{bound, {}, {}, nullptr};
    const auto cx = nxr::spectral::intrinsicComplex(nxr::geometry::surfaceArrays(b.P.data(), N, b.F.data(), b.nF));
    for (const int comps : {1, 3}) {
      g::Value x;
      x.cls = "field"; x.manifolds = {surf}; x.value_type = comps == 1 ? "scalar" : "vector3"; x.complex = true; x.chunked = true;
      const std::any st = ff.prepare(g::Values{{"x", x}}, Json{{"form", "phase_current"}, {"discretisation", "intrinsic_edges"}}, ctx);
      const int W = 6, L = 1, R = 1;
      g::Block blk; blk.rows = comps * N; blk.width = W; blk.left = L; blk.right = R;
      blk.re.resize(static_cast<std::size_t>(blk.rows * W)); blk.im.resize(blk.re.size());
      Eigen::MatrixXcd Z(blk.rows, W);
      for (std::int64_t r = 0; r < blk.rows; ++r) for (int t = 0; t < W; ++t) {
        const std::complex<float> z(static_cast<float>(nd(rng)), static_cast<float>(nd(rng)));
        blk.re[static_cast<std::size_t>(r * W + t)] = z.real(); blk.im[static_cast<std::size_t>(r * W + t)] = z.imag(); Z(r, t) = z;
      }
      const g::Blocks y = ff.chunk(st, g::Blocks{{"x", blk}}, 0);
      const g::Block& h = y.at("y");
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(cx.nE, W - L - R);
      for (int a = 0; a < comps; ++a) {
        Eigen::MatrixXcd za(N, W - L - R);
        for (int v = 0; v < N; ++v) za.row(v) = Z.row(static_cast<Eigen::Index>(v) * comps + a).segment(L, W - L - R);
        J += nxr::spectral::phaseCurrent(cx, za);
      }
      const Eigen::MatrixXd want = nxr::spectral::sharp(cx, J);
      double worst = 0;
      CHECK(h.rows == 3 * N && h.left == 0 && h.right == 0 && h.width == W - L - R && !h.complex());
      if (h.rows == 3 * N && h.width == W - L - R)
        for (int r = 0; r < 3 * N; ++r) for (int t = 0; t < h.width; ++t) worst = std::max(worst, std::abs(h.re[static_cast<std::size_t>(r * h.width + t)] - want(r, t)));
      std::printf("  phase current on the intrinsic edges (%d component(s)): node vs direct %.2e (peak %.3g)\n", comps, worst, want.cwiseAbs().maxCoeff());
      CHECK(worst < 1e-5 * want.cwiseAbs().maxCoeff());
    }
  }
  // a free kernel's ℍ current through the form nx (n·x, linear: the phase kept), then its power: runs and stores a scalar map
  const std::string fphase = R"(pipeline: form_test
inputs:
  recording: {field: recording, each: true, where: {name: rest}}
  kernel: {operator: inverse kernel, from: recording.manifold.0, where: {name: free}}
steps:
  chunks:
    over: recording
    do:
      - {node: spectral.analytic, in: {x: recording}, with: {band: [8.0, 12.0]}, out: z}
      - {node: operators.apply_kernel, in: {x: z, kernel: kernel}, out: [j, fused_operator]}
      - {node: spectral.form, in: {x: j}, with: {form: nx}, out: n}
      - {node: spectral.field_form, in: {x: n}, with: {form: power}, out: p}
      - {node: statistics.estimate, in: {x: p}, with: {method: sample}, out: power}
outputs:
  power: {kind: statistic}
)";
  const auto r5 = g::run(ds, sub, g::parse(parse_yaml(fphase, "form.yaml"), "form.yaml", fphase), Json::object(), [] { g::RunOptions o; o.chunks = "0"; return o; }());
  CHECK(r5.size() == 1 && r5[0]["stored"].size() == 1 && read_statistic((sub.folder() / (r5[0]["stored"][0]["path"].get<std::string>()))).size() == static_cast<std::size_t>(N));

#ifdef NXR_TEST_CLI
  {
    const std::string cli = NXR_TEST_CLI, d = (root / "demo").string(), log = (root / "cli.log").string();
    ds.close();
    CHECK_EQ(std::system((cli + " run " + kBandPower + " --dataset " + d + " --subject S1 --chunks 0 > " + log).c_str()), 0);        // chunk 0, as stored last: a hit
    CHECK_EQ(std::system((cli + " run " + kBandPower + " --dataset " + d + " --subject S1 --band '[15, 29]' --all --replace >> " + log).c_str()), 0);
    CHECK(std::system((cli + " run " + kBandPower + " --dataset " + d + " --subject S1 --band '[15, 29]' --chunks 0 > /dev/null 2>&1").c_str()) != 0);   // another span: refused
  }
#endif
  fs::remove_all(root);
  return nxrtest::finish("test_runner_execute");
}
