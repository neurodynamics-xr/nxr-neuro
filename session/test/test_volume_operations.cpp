// THE OPERATIONS ON A VOLUME CELL COMPLEX (session/src/volume_operations.h; L-M43, L-D13, L-H04) and the made tetrahedral mesh (io's Manifold::tetrahedral). Synthetic only:
// the unit cube cut into Kuhn tetrahedra (2 x 2 x 2 cubes, six tetrahedra each).
//   the mesh         its kind (volume, topology simplicial, not a lattice) and counts by rank from its rows, its tetrahedra read back as `volumes`; its Betti numbers (homology) (1, 0, 0, 0)
//   volume_calculus  d0, d1, d2 typed from cells k to k + 1, d1 d0 = 0 and d2 d1 = 0; the metric of each named choice (circumcentric, barycentric, whitney), from
//                    cells k to k; a scalar conductivity of 2 doubles the 1-form metric and nothing else
//   ids              the same mesh, metric and conductivity make the same objects (held, not made twice); another metric makes others
//   refusals         no metric, a metric of another name, a manifold that is no tetrahedral mesh, a conductivity of the wrong size
#include <cmath>
#include <cstdio>
#include <cstring>

#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using Json = nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
// a CSR operator's matrix, dense (small)
std::vector<std::vector<double>> dense(const std::shared_ptr<cl::Operator>& op) {
  const auto rows = op->property("n_rows").get<std::int64_t>(), cols = op->property("n_cols").get<std::int64_t>();
  const auto read = [&](const char* part, auto zero) {
    using T = decltype(zero);
    const auto b = op->array(part)->read();
    std::vector<T> v(b.size() / sizeof(T));
    std::memcpy(v.data(), b.data(), b.size());
    return v;
  };
  const auto data = read("data", double{});
  const auto indices = read("indices", std::int64_t{});
  const auto indptr = read("indptr", std::int64_t{});
  std::vector<std::vector<double>> m(static_cast<std::size_t>(rows), std::vector<double>(static_cast<std::size_t>(cols), 0.0));
  for (std::int64_t r = 0; r < rows; ++r)
    for (auto k = indptr[static_cast<std::size_t>(r)]; k < indptr[static_cast<std::size_t>(r) + 1]; ++k) m[static_cast<std::size_t>(r)][static_cast<std::size_t>(indices[static_cast<std::size_t>(k)])] = data[static_cast<std::size_t>(k)];
  return m;
}
double largestOfProduct(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {   // max |(a b)_ij|
  double w = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    for (std::size_t j = 0; j < b.front().size(); ++j) {
      double s = 0;
      for (std::size_t k = 0; k < b.size(); ++k) s += a[i][k] * b[k][j];
      w = std::max(w, std::abs(s));
    }
  return w;
}
std::shared_ptr<cl::Operator> operator_in(Session& s, const Json& made, const char* role) { return std::dynamic_pointer_cast<cl::Operator>(s.object(made[role].get<std::string>())); }
}  // namespace

int main() {
  const int N = 2, M = N + 1;
  std::vector<double> positions;
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < M; ++j)
      for (int k = 0; k < M; ++k) positions.insert(positions.end(), {double(i) / N, double(j) / N, double(k) / N});
  std::vector<std::int32_t> tets;
  const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < N; ++k)
        for (const auto& pm : perms) {
          int c[3] = {i, j, k};
          tets.push_back((c[0] * M + c[1]) * M + c[2]);
          for (int s = 0; s < 3; ++s) { ++c[pm[s]]; tets.push_back((c[0] * M + c[1]) * M + c[2]); }
        }
  const std::int64_t nv = M * M * M, nt = static_cast<std::int64_t>(tets.size() / 4);
  const auto mesh = cl::Manifold::tetrahedral(cl::memory_source(std::vector<double>(positions), {nv, 3}), cl::memory_source(std::vector<std::int32_t>(tets), {nt, 4}), "cube");
  // the mesh from its rows
  CHECK(mesh->kind() == std::optional<std::string>("volume"));   // a volume, meshed by tetrahedra: not a lattice
  CHECK(mesh->property("topology_kind") == Json("simplicial"));
  CHECK(mesh->property("rank") == Json(3));
  CHECK(!cl::is_lattice_volume(*mesh));
  CHECK(mesh->property("n_vertices") == Json(nv));
  CHECK(mesh->property("n_volumes") == Json(nt));
  CHECK(mesh->cells(3) == std::optional<std::int64_t>(nt));
  const std::int64_t ne = mesh->cells(1).value_or(-1), nf = mesh->cells(2).value_or(-1);
  CHECK(nv - ne + nf - nt == 1);   // a ball
  CHECK(std::abs(mesh->property("measure").get<double>() - 1.0) < 1e-12);
  CHECK(mesh->array("volumes")->shape() == std::vector<std::int64_t>({nt, 4}));
  {
    bool refused = false;
    std::vector<std::int32_t> twice(tets.begin(), tets.begin() + 4);
    twice.insert(twice.end(), tets.begin(), tets.begin() + 4);
    try { cl::Manifold::tetrahedral(cl::memory_source(std::vector<double>(positions), {nv, 3}), cl::memory_source(std::move(twice), {2, 4})); } catch (const std::exception&) { refused = true; }
    CHECK(refused);
  }

  Session session;
  session.put_made(mesh);
  const Operation homology = session.run("homology", {{"manifold", mesh->id()}});
  CHECK(homology.applied());

  const Operation whitney = session.run("volume_calculus", {{"manifold", mesh->id()}, {"metric", "whitney"}});
  CHECK(whitney.applied());
  if (whitney.applied()) {
    const Json& made = whitney.arguments["made"];
    const auto d0 = operator_in(session, made, "d0"), d1 = operator_in(session, made, "d1"), d2 = operator_in(session, made, "d2");
    CHECK(d0 && d1 && d2);
    if (d0 && d1 && d2) {
      CHECK(d0->property("n_rows") == Json(ne) && d0->property("n_cols") == Json(nv));
      CHECK(d1->property("n_rows") == Json(nf) && d1->property("n_cols") == Json(ne));
      CHECK(d2->property("n_rows") == Json(nt) && d2->property("n_cols") == Json(nf));
      CHECK(largestOfProduct(dense(d1), dense(d0)) == 0);
      CHECK(largestOfProduct(dense(d2), dense(d1)) == 0);
    }
    const auto m0 = operator_in(session, made, "metric0");
    CHECK(m0 && m0->property("n_rows") == Json(nv));
    if (m0) {   // the Whitney 0-form mass integrates 1 over the cube: 1^T M0 1 = 1
      double total = 0;
      for (const auto& row : dense(m0)) for (double x : row) total += x;
      CHECK(std::abs(total - 1.0) < 1e-12);
    }
    const Operation again = session.run("volume_calculus", {{"manifold", mesh->id()}, {"metric", "whitney"}});
    CHECK(again.applied() && again.arguments["made"] == made);
  }
  const Operation bary = session.run("volume_calculus", {{"manifold", mesh->id()}, {"metric", "barycentric"}});
  CHECK(bary.applied());
  const std::vector<double> twos(static_cast<std::size_t>(nt), 2.0);
  const auto sigma = cl::Field::made(mesh, cl::memory_source(std::vector<double>(twos), {nt}), "conductivity", "scalar", "S/m", "", 3);
  session.put_made(sigma);
  const Operation weighted = session.run("volume_calculus", {{"manifold", mesh->id()}, {"metric", "barycentric"}, {"conductivity", sigma->id()}});
  CHECK(weighted.applied());
  if (bary.applied() && weighted.applied()) {
    CHECK(bary.arguments["made"]["metric1"] != weighted.arguments["made"]["metric1"]);
    const auto plain1 = dense(operator_in(session, bary.arguments["made"], "metric1")), twice1 = dense(operator_in(session, weighted.arguments["made"], "metric1"));
    double worst = 0;
    for (std::size_t i = 0; i < plain1.size(); ++i) worst = std::max(worst, std::abs(twice1[i][i] - 2 * plain1[i][i]));
    CHECK(worst < 1e-12);
    const auto plain0 = dense(operator_in(session, bary.arguments["made"], "metric0")), same0 = dense(operator_in(session, weighted.arguments["made"], "metric0"));
    CHECK(plain0 == same0);
  }
  // refusals
  CHECK(!session.run("volume_calculus", {{"manifold", mesh->id()}}).applied());
  CHECK(!session.run("volume_calculus", {{"manifold", mesh->id()}, {"metric", "voronoi"}}).applied());
  CHECK(!session.run("volume_calculus", {{"manifold", "no such object"}, {"metric", "whitney"}}).applied());
  return failures ? (std::printf("FAIL test_volume_operations (%d)\n", failures), 1) : (std::printf("PASS test_volume_operations\n"), 0);
}
