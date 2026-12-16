// operators.compose: the composition of two operators, checked from their attributes and formed once; and the forward model in modes (`run forward_modes`), G Phi.
//   1. THE PLAN, from types only: the outer pair's ends, cells and value types; refused when the first's target is not the second's source (manifold, cells), when the value
//      types do not meet, on an eigenvectors operator without first_cells 0, and on first_cells for any other operator
//   2. THE REALISATION on arrays with a known answer: B A for plain operators; the per-component lift (a scalar first under a vector3 second) gives columns 3a+c = B_c A
//   3. `run forward_modes` on a 42-vertex sphere: its Hodge-Dirac solve, and a gain whose x, y, z columns of source v are 1, 2, 3 at sensor v: G Phi's columns 3k+c are
//      (c+1) times the stored eigenvectors' vertex rows of mode k; stored from the mode line (vector3, cells 0) to the sensors (scalar); the dry run plans it with its ends
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>

#include <Eigen/Dense>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/expression/dispatch.h"
#include "nxr/expression/node.h"
#include "nxr/io.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/task/task.h"
#include "nxr/pipelines/definition.h"
#include "nxr/pipelines/operator_steps.h"
#include "nxr/pipelines/runner.h"
#include "run_definition.h"

using namespace nxr::io;
namespace ng = nxr::expression;
namespace g = nxr::pipelines::expression;
namespace fs = std::filesystem;

namespace {
std::string refusal(const std::function<void()>& f) { try { f(); } catch (const std::exception& e) { return e.what(); } return ""; }
bool has(const std::string& s, const std::string& w) { const bool ok = s.find(w) != std::string::npos; if (!ok) std::printf("  expected '%s' in: %s\n", w.c_str(), s.c_str()); return ok; }
ng::PortType op_t(const std::string& from, const std::string& from_cells, const std::string& to, const std::string& to_cells, ng::ValueType reads = ng::ValueType::real,
                  ng::ValueType gives = ng::ValueType::real, const std::string& quantity = "") {
  ng::PortType t;
  t.cls = ng::PortClass::operator_;
  t.typed = true;
  t.domain.factors = {ng::manifold_id(from, from)};
  t.domain.cells = from_cells;
  t.target.factors = {ng::manifold_id(to, to)};
  t.target.cells = to_cells;
  t.from_value = reads;
  t.value = gives;
  t.quantity = quantity;
  return t;
}
ng::Planned plan(const ng::PortType& first, const ng::PortType& second, const Json& p = Json::object()) {
  return ng::registry().at("operators.compose").plan(ng::Types{{"first", first}, {"second", second}}, p);
}
ng::Array dense(const Eigen::MatrixXd& m, Json meta) {
  ng::Array a;
  a.rows = m.rows(); a.cols = m.cols();
  for (Eigen::Index i = 0; i < m.rows(); ++i) for (Eigen::Index j = 0; j < m.cols(); ++j) a.data.push_back(m(i, j));
  a.meta = std::move(meta);
  return a;
}
ng::Array realise(const ng::Types& types, const ng::Arrays& c, const Json& p) {
  const ng::NodeSpec& node = ng::registry().at("operators.compose");
  ng::Shared shared;
  ng::NodeCall prep = ng::NodeCall::prepare(types, c, p, shared);
  ng::dispatch(node, prep);
  ng::NodeCall go = ng::NodeCall::run(prep.made, c);
  ng::dispatch(node, go);
  return go.made_arrays.at("composed");
}
double at(const ng::Array& a, std::int64_t r, std::int64_t c) { return a.at(static_cast<std::size_t>(r * a.cols + c)); }
std::vector<double> read_doubles(SubjectWriter& sub, const std::string& path, std::vector<std::int64_t>* shape) {
  ArrayReader r = ArrayReader::open(sub.store(), path);
  *shape = r.shape();
  const auto raw = r.read();
  std::vector<double> out;
  if (r.dtype() == DType::Float64) { out.resize(raw.size() / 8); std::memcpy(out.data(), raw.data(), raw.size()); }
  else { std::vector<float> f(raw.size() / 4); std::memcpy(f.data(), raw.data(), raw.size()); out.assign(f.begin(), f.end()); }
  return out;
}
}  // namespace

int main() {
  g::register_operator_nodes();
  CHECK(ng::registry().at("operators.compose").traits.declared());

  // ── 1. the plan, from types only ──
  {
    const ng::Planned ok = plan(op_t("a", "0", "b", "0"), op_t("b", "0", "c", "1"));
    const ng::PortType& h = ok.out.at("composed");
    CHECK(ng::print(h.domain) == ng::print(op_t("a", "0", "b", "0").domain) && ng::print(h.target) == ng::print(op_t("b", "0", "c", "1").target) && h.target.cells == "1");
    CHECK(h.facts["attributes"]["from_cells"] == "0" && h.facts["attributes"]["to_cells"] == "1" && h.facts["attributes"]["value_type"] == "scalar");
    CHECK(has(refusal([] { plan(op_t("a", "0", "b", "0"), op_t("other", "0", "c", "0")); }), "not the same manifold"));
    CHECK(has(refusal([] { plan(op_t("a", "0", "b", "1"), op_t("b", "0", "c", "0")); }), "they do not meet"));
    CHECK(has(refusal([] { plan(op_t("a", "0", "b", "0", ng::ValueType::real, ng::ValueType::vector3), op_t("b", "0", "c", "0")); }), "the first gives vector3, the second reads scalar"));
    CHECK(has(refusal([] { plan(op_t("a", "0", "b", "0", ng::ValueType::complex, ng::ValueType::complex), op_t("b", "0", "c", "0")); }), "a complex operator"));
    // a scalar first under a vector3 second: each component; the composed reads vector3
    const ng::Planned lift = plan(op_t("a", "0", "b", "0"), op_t("b", "0", "c", "0", ng::ValueType::vector3));
    CHECK(lift.out.at("composed").from_value == ng::ValueType::vector3 && lift.out.at("composed").value == ng::ValueType::real);
    // an eigenvectors operator: its vertex rows only, named; first_cells on any other operator refused
    const ng::PortType modes = op_t("line", "0", "triangulation", "0+1+2", ng::ValueType::real, ng::ValueType::real, "eigenvectors");
    CHECK(has(refusal([&] { plan(modes, op_t("cortex", "0", "sensors", "0", ng::ValueType::vector3)); }), "name first_cells 0"));
    CHECK(plan(modes, op_t("cortex", "0", "sensors", "0", ng::ValueType::vector3), Json{{"first_cells", "0"}}).out.at("composed").from_value == ng::ValueType::vector3);
    CHECK(has(refusal([] { plan(op_t("a", "0", "b", "0"), op_t("b", "0", "c", "0"), Json{{"first_cells", "0"}}); }), "eigenvectors operator's rows only"));
    CHECK(has(refusal([&] { plan(modes, op_t("cortex", "1", "sensors", "0", ng::ValueType::vector3), Json{{"first_cells", "0"}}); }), "they do not meet"));
  }

  // ── 2. the realisation, known answers ──
  {
    Eigen::MatrixXd A(3, 4), B(2, 3);
    A << 1, 2, 0, -1, 0, 1, 3, 2, 4, 0, 1, 1;
    B << 1, -1, 2, 0.5, 2, 0;
    const ng::Types types{{"first", op_t("a", "0", "b", "0")}, {"second", op_t("b", "0", "c", "0")}};
    const ng::Array h = realise(types, {{"first", dense(A, Json{{"name", "A"}})}, {"second", dense(B, Json{{"name", "B"}})}}, Json::object());
    const Eigen::MatrixXd want = B * A;
    double err = 0;
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) err = std::max(err, std::abs(at(h, i, j) - want(i, j)));
    CHECK(h.rows == 2 && h.cols == 4 && err < 1e-12);
    CHECK(h.meta["describe"]["params"]["sizes"]["multiplications"] == 24.0);
    // the lift: G [2 x 3·3] reads x y z of three sources; (G Phi)[:, 3a+c] = G_c A
    Eigen::MatrixXd G(2, 9);
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 9; ++j) G(i, j) = 1 + i + 0.1 * j * j;
    const ng::Types lt{{"first", op_t("a", "0", "b", "0")}, {"second", op_t("b", "0", "c", "0", ng::ValueType::vector3)}};
    const ng::Array l = realise(lt, {{"first", dense(A, Json{{"name", "A"}, {"from_value_type", "scalar"}, {"to_value_type", "scalar"}})},
                                     {"second", dense(G, Json{{"name", "G"}, {"from_value_type", "vector3"}, {"to_value_type", "scalar"}})}}, Json::object());
    err = 0;
    for (int c = 0; c < 3; ++c) {
      Eigen::MatrixXd Gc(2, 3);
      for (int s = 0; s < 3; ++s) Gc.col(s) = G.col(3 * s + c);
      const Eigen::MatrixXd w = Gc * A;
      for (int i = 0; i < 2; ++i) for (int a = 0; a < 4; ++a) err = std::max(err, std::abs(at(l, i, 3 * a + c) - w(i, a)));
    }
    CHECK(l.rows == 2 && l.cols == 12 && err < 1e-12 && l.meta["describe"]["from_value_type"] == "vector3");
    CHECK(has(refusal([&] { realise(lt, {{"first", dense(A, Json{{"name", "A"}})}, {"second", dense(Eigen::MatrixXd::Ones(2, 8), Json{{"name", "G"}, {"from_value_type", "vector3"}})}}, Json::object()); }),
              "they do not meet"));
  }

  // ── 3. run forward_modes: G Phi on a sphere ──
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_operators_compose_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  std::vector<double> U;
  std::vector<std::int32_t> F;
  icosphere(1, U, F);
  const std::int64_t N = static_cast<std::int64_t>(U.size() / 3), M = N;
  DatasetWriter ds = create_dataset(root, "demo");
  {
    SubjectWriter sub = SubjectWriter::create(ds, "S1");
    sub.compose([&] {
      SurfaceOptions so{.name = "cortex", .primary = false};
      const std::string surf = add_surface(sub, so, U, F).id;
      const std::string cid = uuid7();
      std::vector<float> pos(static_cast<std::size_t>(M * 3), 0.2f);
      ManifoldSpec m;
      m.id = cid; m.name = "sensors"; m.path = "sensor/sensors"; m.type = "points"; m.n_vertices = M;
      m.topology = {"none", 0, 1, std::nullopt, {}};
      GeometrySpec gs; gs.form = "stored"; gs.cs_key = "scs"; gs.positions_path = "sensor/sensors"; m.geometry = gs;
      m.populate = [&](nxr::io::Store&, const std::string&) { sub.write_array("sensor/sensors", view(pos, {M, 3}), {}, std::nullopt, "manifold", cid); };
      sub.manifold(std::move(m));
      std::vector<float> gain(static_cast<std::size_t>(M * 3 * N), 0.0f);
      for (std::int64_t v = 0; v < N; ++v) for (int c = 0; c < 3; ++c) gain[static_cast<std::size_t>(v * 3 * N + 3 * v + c)] = static_cast<float>(c + 1);
      OperatorSpec op;
      op.name = "headmodel"; op.path = "headmodel"; op.kind = "forward"; op.from_manifold_id = surf; op.layout = "dense"; op.n_rows = M; op.n_cols = 3 * N;
      op.data = view(gain, {M, 3 * N}); op.array.compress = false;
      op.cols.set("to_manifold_id", cid).set("from_value_type", "vector3").set("to_value_type", "scalar");
      sub.operator_(std::move(op));
    });
  }
  SubjectWriter sub = SubjectWriter::open(ds, "S1");
  CHECK(!nxrtest::run_definition(ds, sub, "eigensolve", Json{{"surface", "cortex"}, {"modes", 12}}).empty());
  const Json set{{"forward", "headmodel"}, {"package", "hodgeDirac__cortex"}};
  {   // the dry run: what it IS, from attributes
    SubjectWriter again = SubjectWriter::open(ds, "S1");
    g::RunOptions o;
    const auto r = g::run(ds, again, g::load("forward_modes"), set, o, true);
    if (!r.empty() && r[0].contains("refused")) std::printf("  refused: %s\n", r[0]["refused"].dump().c_str());
    CHECK(r.size() == 1 && !r[0].contains("refused") && r[0]["outputs"].size() == 1);
    if (r.size() == 1 && r[0].contains("outputs") && !r[0]["outputs"].empty()) {
      const Json& o0 = r[0]["outputs"][0];
      std::printf("  planned: %s\n", o0.dump().c_str());
      CHECK(o0["class"] == "operator" && o0["from_manifold"] == "hodgeDirac__cortex" && o0["to_manifold"] == "sensors" && o0["found"] == false && o0["name"] == "headmodel_in_hodgeDirac__cortex");
    }
  }
  std::string why;
  try { CHECK(!nxrtest::run_definition(ds, sub, "forward_modes", set).empty()); } catch (const std::exception& e) { why = e.what(); }
  if (!why.empty()) std::printf("  run: %s\n", why.c_str());
  CHECK(why.empty());
  {
    SubjectWriter s2 = SubjectWriter::open(ds, "S1");
    const auto ev = task::Subject::of(s2).find({.cls = task::Cls::operator_, .name = "hodgeDirac__cortex_eigenvectors"});
    const auto gp = task::Subject::of(s2).find({.cls = task::Cls::operator_, .name = "headmodel_in_hodgeDirac__cortex"});
    CHECK(ev && gp);
    if (ev && gp) {
      std::vector<std::int64_t> es, gs;
      const std::vector<double> E = read_doubles(s2, *ev->path, &es), Gphi = read_doubles(s2, *gp->path, &gs);
      const std::int64_t K = es.at(1);
      CHECK(gs.size() == 2 && gs[0] == M && gs[1] == 3 * K);
      double err = 0, top = 0;
      for (std::int64_t m = 0; m < M; ++m)
        for (std::int64_t k = 0; k < K; ++k)
          for (int c = 0; c < 3; ++c) {
            const double want = (c + 1) * E[static_cast<std::size_t>(m * K + k)];
            err = std::max(err, std::abs(Gphi[static_cast<std::size_t>(m * 3 * K + 3 * k + c)] - want));
            top = std::max(top, std::abs(want));
          }
      std::printf("  G Phi [%lld x %lld]: max error %.3g of %.3g\n", static_cast<long long>(M), static_cast<long long>(3 * K), err, top);
      CHECK(top > 0 && err <= 1e-6 * top);
      const auto row = s2.find("operator", "headmodel_in_hodgeDirac__cortex");
      CHECK(row && opt_text(*row, "from_cell") == std::optional<std::string>("0") && opt_text(*row, "to_cell") == std::optional<std::string>("0") &&
            opt_text(*row, "from_value_type") == std::optional<std::string>("vector3") && opt_text(*row, "to_value_type") == std::optional<std::string>("scalar") &&
            opt_text(*row, "kind") == std::optional<std::string>("forward in modes"));
    }
  }
  return nxrtest::finish("test_operators_compose");
}
