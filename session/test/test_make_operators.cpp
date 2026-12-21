// THE SESSION MAKES OPERATORS (session/src/makes.h): an operation takes objects by id and numbers, calls the existing computation and gives made objects,
// held by the session and sent to its other copies, with the attributes a stored one has. Synthetic: an octahedron subdivided once onto the sphere.
//   eigensolve   the Hodge-Dirac eigensolve (nxr::pipelines::solve_hodge_dirac): the eigenvalue line, the eigenvalues, the kinds, the triangulation and
//                the eigenvectors operator; the same values as the computation called directly; a follower's proposal computed once by its sequencer
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

#include <Eigen/Sparse>

#include "nxr/exterior_calculus/dec.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/io/classes/classes.h"
#include "nxr/pipelines/eigen.h"
#include "nxr/session/describe.h"
#include "nxr/session/grid_of.h"
#include "nxr/session/replica.h"

namespace cl = nxr::io::classes;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
// an octahedron subdivided `levels` times, projected onto the unit sphere
void sphere(int levels, std::vector<double>& p, std::vector<std::int32_t>& f) {
  p = {1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};
  f = {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
  for (int s = 0; s < levels; ++s) {
    std::map<std::pair<int, int>, int> mid;
    auto midpoint = [&](int a, int b) {
      const auto key = std::make_pair(std::min(a, b), std::max(a, b));
      if (auto it = mid.find(key); it != mid.end()) return it->second;
      double x[3], l = 0;
      for (int k = 0; k < 3; ++k) { x[k] = (p[3 * a + k] + p[3 * b + k]) / 2; l += x[k] * x[k]; }
      for (int k = 0; k < 3; ++k) p.push_back(x[k] / std::sqrt(l));
      return mid[key] = static_cast<int>(p.size() / 3 - 1);
    };
    std::vector<std::int32_t> g;
    for (std::size_t t = 0; t < f.size(); t += 3) {
      const int a = f[t], b = f[t + 1], c = f[t + 2], ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      g.insert(g.end(), {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
    }
    f = g;
  }
}
template <class T>
std::vector<T> values_of(const cl::ArraySource& s) {
  const auto b = s.read();
  std::vector<T> v(b.size() / sizeof(T));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
// a field's real values as doubles, float32 or float64
std::vector<double> reals_of(const cl::ArraySource& s) {
  if (s.dtype() == "float64") return values_of<double>(s);
  const auto f = values_of<float>(s);
  return std::vector<double>(f.begin(), f.end());
}
}  // namespace

int main() {
  std::vector<double> P;
  std::vector<std::int32_t> F;
  sphere(1, P, F);
  const std::int64_t V = static_cast<std::int64_t>(P.size() / 3), nF = static_cast<std::int64_t>(F.size() / 3), nE = V + nF - 2;
  const int modes = static_cast<int>(V + nF - 2);   // every mode: the complete (dense) solve of a small mesh
  const auto surface = cl::Manifold::surface(cl::memory_source(P, {V, 3}), cl::memory_source(F, {nF, 3}), "ball");

  // ── one copy: proposed (the ids made), applied, the made objects held ──
  {
    Session s;
    s.put_made(surface);
    const Operation op = s.run("eigensolve", {{"surface", surface->id()}, {"modes", modes}});
    CHECK(op.applied());
    if (!op.applied()) std::printf("  %s\n", op.result.c_str());
    const auto& made = op.arguments["made"];
    CHECK(made.size() == 5);
    const auto line = std::dynamic_pointer_cast<cl::Manifold>(s.object(made["line"]));
    const auto lambda = std::dynamic_pointer_cast<cl::Field>(s.object(made["eigenvalues"]));
    const auto kinds = std::dynamic_pointer_cast<cl::Field>(s.object(made["kinds"]));
    const auto tri = std::dynamic_pointer_cast<cl::Manifold>(s.object(made["triangulation"]));
    const auto vectors = std::dynamic_pointer_cast<cl::Operator>(s.object(made["eigenvectors"]));
    CHECK(line && lambda && kinds && tri && vectors);
    if (line && lambda && kinds && tri && vectors) {
      // the computation called directly: the same modes
      nxr::pipelines::SolveMethod method;
      method.solve.denseLimit = 3000;   // the operation's default, as eigensolve.yaml states it
      nxr::pipelines::HodgeDirac h = nxr::pipelines::solve_hodge_dirac(P, F, modes, method);
      const std::int64_t K = h.n_modes(), N = V + nE + nF;
      CHECK(K == V - 1 + nF - 1);   // a closed sphere, every mode: V - 1 exact, F - 1 coexact
      // the attributes, from rows only: what a stored solve's objects say
      CHECK(line->kind() == std::optional<std::string>("points") && line->property("n_vertices") == K);
      CHECK(lambda->property("value_type") == "scalar" && lambda->row().value("manifold_id", std::string()) == line->id());
      CHECK(kinds->property("names") == nxr::io::Json::array({"exact", "harmonic", "coexact"}));
      CHECK(vectors->row()["from_cell"] == "0" && vectors->row()["to_cell"] == "0+1+2" && vectors->row()["n_rows"] == N && vectors->row()["n_cols"] == K);
      CHECK(vectors->row()["from_manifold_id"] == line->id() && vectors->row()["to_manifold_id"] == tri->id() && vectors->row()["data_type"] == "float32");
      CHECK(tri->property("n_faces") == nF && tri->array("positions") == surface->array("positions"));   // the surface's positions, the same array
      CHECK(tri->cells(1) == std::optional<std::int64_t>(nE));   // the triangulation names its edges, so the 1-form rows are cells it has
      // the values: mu, lambda = mu^2, the kinds, each mode's mixed form (float32 of the solve's)
      const auto mu = values_of<double>(*line->array("positions"));
      const auto lam = values_of<double>(*lambda->array("values"));
      const auto code = values_of<std::int32_t>(*kinds->array("values"));
      const auto x = values_of<float>(*vectors->array("values"));
      CHECK(mu == h.mu && static_cast<std::int64_t>(lam.size()) == K && static_cast<std::int64_t>(x.size()) == N * K);
      double worst = 0;
      for (std::int64_t k = 0; k < K && k < static_cast<std::int64_t>(lam.size()); ++k) {
        const double square = mu[k] * mu[k];   // held apart, so no fused multiply-subtract
        worst = std::max(worst, std::abs(lam[k] - square) / std::max(1.0, square));
        CHECK(code[k] == h.kind[k]);
      }
      CHECK(worst < 1e-15);
      double off = 0;
      for (std::int64_t r = 0; r < V; ++r)
        for (std::int64_t k = 0; k < K; ++k) off = std::max(off, std::abs(static_cast<double>(x[r * K + k]) - static_cast<double>(static_cast<float>(h.eigenvectors[r * K + k]))));
      CHECK(off == 0);
      std::int64_t exact = 0;
      for (const auto c : code) exact += c == 0;
      CHECK(exact == V - 1);
      std::printf("eigensolve: %lld modes (%lld exact), eigenvectors [%lld x %lld]\n", static_cast<long long>(K), static_cast<long long>(exact),
                  static_cast<long long>(N), static_cast<long long>(K));
    }
    CHECK(s.undo_depth() == 0);   // a computation, not an undo step

    // ── exterior_calculus: the DEC of the operator mesh, as sparse operators on the made triangulation ──
    {
      const Operation dec_op = s.run("exterior_calculus", {{"surface", surface->id()}});
      CHECK(dec_op.applied() && dec_op.arguments["made"].size() == 9);
      if (!dec_op.applied()) std::printf("  %s\n", dec_op.result.c_str());
      const auto& ids = dec_op.arguments["made"];
      const auto mesh = std::dynamic_pointer_cast<cl::Manifold>(s.object(ids["triangulation"]));
      CHECK(mesh && mesh->cells(0) == std::optional<std::int64_t>(V) && mesh->cells(1) == std::optional<std::int64_t>(nE) && mesh->cells(2) == std::optional<std::int64_t>(nF));
      auto matrix = [&](const char* role) {   // a made operator back as a sparse matrix [to cells x from cells]
        const auto op = std::dynamic_pointer_cast<cl::Operator>(s.object(ids[role]));
        Eigen::SparseMatrix<double, Eigen::RowMajor> m;
        if (!op || op->row()["from_manifold_id"] != mesh->id() || op->row()["to_manifold_id"] != mesh->id()) return m;
        const auto data = values_of<double>(*op->array("data"));
        const auto idx = values_of<std::int64_t>(*op->array("indices"));
        const auto ptr = values_of<std::int64_t>(*op->array("indptr"));
        const auto rows = static_cast<Eigen::Index>(ptr.size() - 1);
        const auto cols = static_cast<Eigen::Index>(*mesh->cells(std::stoi(op->row()["from_cell"].get<std::string>())));
        std::vector<Eigen::Triplet<double>> t;
        for (Eigen::Index r = 0; r < rows; ++r)
          for (auto k = ptr[static_cast<std::size_t>(r)]; k < ptr[static_cast<std::size_t>(r) + 1]; ++k) t.emplace_back(r, idx[static_cast<std::size_t>(k)], data[static_cast<std::size_t>(k)]);
        m.resize(rows, cols);
        m.setFromTriplets(t.begin(), t.end());
        return m;
      };
      const auto d0 = matrix("d0"), d1 = matrix("d1"), h1 = matrix("hodge1");
      CHECK(d0.rows() == nE && d0.cols() == V && d1.rows() == nF && d1.cols() == nE && h1.rows() == nE);
      const auto ends = values_of<std::int32_t>(*mesh->array("edges"));
      bool oriented = static_cast<std::int64_t>(ends.size()) == 2 * nE;
      for (Eigen::Index e = 0; oriented && e < d0.rows(); ++e)
        for (decltype(d0)::InnerIterator it(d0, e); it; ++it) oriented = oriented && it.col() == ends[static_cast<std::size_t>(2 * e + (it.value() > 0 ? 1 : 0))];
      CHECK(oriented);
      CHECK(Eigen::SparseMatrix<double>(d1 * d0).norm() == 0);   // d d = 0
      CHECK(matrix("hodge0").nonZeros() == V && matrix("hodge2").nonZeros() == nF && h1.nonZeros() == nE);
      const Eigen::SparseMatrix<double> L = nxr::geometry::cotanLaplacian(nxr::geometry::surfaceArrays(P.data(), static_cast<int>(V), F.data(), static_cast<int>(nF)));
      const Eigen::SparseMatrix<double> built = Eigen::SparseMatrix<double>(d0.transpose()) * Eigen::SparseMatrix<double>(h1) * Eigen::SparseMatrix<double>(d0);
      CHECK((built - L).norm() < 1e-12 * L.norm());
      // the made Laplacian is that stiffness, and the bending operator is L hodge0^-1 L (symmetric, positive semidefinite, constants in its null space)
      const Eigen::SparseMatrix<double> made_laplacian = matrix("laplacian"), made_bending = matrix("bending"), h0 = matrix("hodge0");
      CHECK(made_laplacian.rows() == V && made_laplacian.cols() == V && (made_laplacian - L).norm() < 1e-12 * L.norm());
      Eigen::VectorXd inverse_mass(V);
      for (Eigen::Index v = 0; v < V; ++v) inverse_mass[v] = 1.0 / h0.coeff(v, v);
      const Eigen::SparseMatrix<double> expected_bending = L * inverse_mass.asDiagonal() * L;
      CHECK((made_bending - expected_bending).norm() < 1e-12 * expected_bending.norm());
      CHECK((made_bending - Eigen::SparseMatrix<double>(made_bending.transpose())).norm() < 1e-12 * made_bending.norm());
      const Eigen::VectorXd ones = Eigen::VectorXd::Ones(V);
      CHECK((made_bending * ones).norm() < 1e-9 * made_bending.norm());
      Eigen::VectorXd probe(V);
      for (Eigen::Index v = 0; v < V; ++v) probe[v] = std::sin(0.7 * static_cast<double>(v));
      CHECK(probe.dot(made_bending * probe) >= -1e-12 * made_bending.norm());
      std::printf("exterior_calculus: d0 [%lld x %lld], d1 [%lld x %lld], d1 d0 = 0, d0^T hodge1 d0 = the cotan Laplacian\n", static_cast<long long>(d0.rows()),
                  static_cast<long long>(d0.cols()), static_cast<long long>(d1.rows()), static_cast<long long>(d1.cols()));
      // ── the gradient through the one way to compute: d0 applied to a field on the vertices, then d1 (a composition checked, described, run by the C++ engine) ──
      {
        const auto d0_op = std::dynamic_pointer_cast<cl::Operator>(s.object(ids["d0"])), d1_op = std::dynamic_pointer_cast<cl::Operator>(s.object(ids["d1"]));
        const auto positions = values_of<double>(*mesh->array("positions"));
        std::vector<double> x(static_cast<std::size_t>(V));
        for (std::int64_t v = 0; v < V; ++v) x[static_cast<std::size_t>(v)] = positions[static_cast<std::size_t>(3 * v)];
        const auto f = cl::Field::made(mesh, cl::memory_source(x, {V}), "f");
        const Composition c{{f}, {{d0_op, {{"x", f->id()}}, "gradient", ""}, {d1_op, {{"x", "gradient"}}, "curl", ""}}, {"gradient", "curl"}};
        const Json fits = check_fits(c);
        CHECK(fits.size() == 3 && fits[1]["rank"] == 1 && fits[2]["rank"] == 2);   // the field on vertices, its gradient on edges, its curl on faces
        CHECK(describe(c).document["fields"][1]["manifold"]["cells"] == Json::array({V, nE, nF, nullptr}));
        const auto held = execute(c);
        const auto gradient = std::dynamic_pointer_cast<cl::Field>(held.at("gradient")), curl = std::dynamic_pointer_cast<cl::Field>(held.at("curl"));
        CHECK(gradient && gradient->property("cells")["parts"][0]["rank"] == 1 && curl && curl->property("cells")["parts"][0]["rank"] == 2);
        const auto g = reals_of(*gradient->array("values")), k = reals_of(*curl->array("values"));   // in the made fields' precision (that of their input)
        double worst = 0, worst_curl = 0;
        for (std::int64_t e = 0; e < nE; ++e)   // each edge: the field at its tip minus at its tail
          worst = std::max(worst, std::abs(g[static_cast<std::size_t>(e)] - (x[static_cast<std::size_t>(ends[static_cast<std::size_t>(2 * e + 1)])] - x[static_cast<std::size_t>(ends[static_cast<std::size_t>(2 * e)])])));
        for (const double v : k) worst_curl = std::max(worst_curl, std::abs(v));
        CHECK(g.size() == static_cast<std::size_t>(nE) && worst < 1e-6 && k.size() == static_cast<std::size_t>(nF) && worst_curl < 1e-6);
        // a field on the vertices is not what d1 reads (it reads edges): refused on attributes, before anything runs
        bool refused = false;
        try { check_fits(Composition{{f}, {{d1_op, {{"x", f->id()}}, "wrong", ""}}, {"wrong"}}); } catch (const std::invalid_argument& e) { refused = std::string(e.what()).find("rank 1") != std::string::npos; }
        CHECK(refused);
        std::printf("gradient: d0 of a vertex field through check_fits, describe, execute: tip minus tail within %.2g on %lld edges; d1 d0 within %.2g\n", worst,
                    static_cast<long long>(nE), worst_curl);
      }
    }

    // ── filterbank_design: a time line's bank on a frequency line; then the product surface x time on the eigenvalues x the frequency line ──
    const auto time = cl::Manifold::line(512, 1.0 / 250, "s", 0, "recording time", "time");
    const auto frequency = cl::Manifold::line(257, 250.0 / 512, "Hz", 0, "frequency", "frequency");
    s.put_made(time);
    s.put_made(frequency);
    auto diagonal_of = [&](const std::string& id) {   // a made filter: its gains, checked diagonal
      const auto f = std::dynamic_pointer_cast<cl::Operator>(s.object(id));
      if (!f || f->row()["layout"] != "csr" || f->row()["from_manifold_id"] != f->row()["to_manifold_id"]) return std::vector<double>{};
      const auto idx = values_of<std::int64_t>(*f->array("indices"));
      for (std::size_t k = 0; k < idx.size(); ++k) if (idx[k] != static_cast<std::int64_t>(k)) return std::vector<double>{};
      return values_of<double>(*f->array("data"));
    };
    {
      const Operation bank_op = s.run("filterbank_design", {{"manifold", time->id()}, {"lines", {frequency->id()}}, {"half_width", 1.0 / 3.0}});
      CHECK(bank_op.applied());
      if (!bank_op.applied()) std::printf("  %s\n", bank_op.result.c_str());
      const auto bank = nxr::session::filterbank_of(time, {}, 1.0 / 3.0);
      const Eigen::MatrixXd G = nxr::spectral::domainfilterbank::filterbank_gains(bank, {Eigen::VectorXd::LinSpaced(257, 0, 125)});
      CHECK(bank_op.arguments["made"].size() == static_cast<std::size_t>(bank.size()) && bank.size() > 1);
      double worst = 0;
      for (std::int64_t m = 0; m < bank.size(); ++m) {
        const auto g = diagonal_of(bank_op.arguments["made"]["filter_" + std::to_string(m)]);
        CHECK(static_cast<Eigen::Index>(g.size()) == G.rows());
        for (std::size_t k = 0; k < g.size(); ++k) worst = std::max(worst, std::abs(g[k] - G(static_cast<Eigen::Index>(k), m)));
      }
      CHECK(worst < 1e-12);
      std::printf("filterbank_design (time line): %lld filters on %lld frequencies\n", static_cast<long long>(bank.size()), static_cast<long long>(G.rows()));
    }
    if (lambda) {
      const auto joint = cl::product({surface, time});
      s.put_made(joint);
      const Operation bank_op = s.run("filterbank_design", {{"manifold", joint->id()}, {"lines", {lambda->id(), frequency->id()}}, {"members", {0, 3}}, {"half_width", 1.0 / 3.0}});
      CHECK(bank_op.applied() && bank_op.arguments["made"].size() == 3);
      if (!bank_op.applied()) std::printf("  %s\n", bank_op.result.c_str());
      const auto on = std::dynamic_pointer_cast<cl::Manifold>(s.object(bank_op.arguments["made"].value("on", std::string())));
      const auto lam = values_of<double>(*lambda->array("values"));
      CHECK(on && on->id() == bank_op.arguments["made"]["on"] && on->cells(0) == static_cast<std::int64_t>(lam.size()) * 257);
      const auto bank = nxr::session::filterbank_of(joint, {}, 1.0 / 3.0);
      const Eigen::MatrixXd G = nxr::spectral::domainfilterbank::filterbank_gains(bank, {Eigen::Map<const Eigen::VectorXd>(lam.data(), static_cast<Eigen::Index>(lam.size())),
                                                                      Eigen::VectorXd::LinSpaced(257, 0, 125)}, std::vector<std::int64_t>{0, 3});
      double worst = 0;
      for (int j = 0; j < 2; ++j) {
        const auto g = diagonal_of(bank_op.arguments["made"][j == 0 ? "filter_0" : "filter_3"]);
        CHECK(static_cast<Eigen::Index>(g.size()) == G.rows());
        for (std::size_t k = 0; k < g.size() && static_cast<Eigen::Index>(k) < G.rows(); ++k) worst = std::max(worst, std::abs(g[k] - G(static_cast<Eigen::Index>(k), j)));
      }
      CHECK(worst < 1e-12);
      std::printf("filterbank_design (surface x time): 2 of %lld joint filters on %lld points\n", static_cast<long long>(bank.size()), static_cast<long long>(G.rows()));
    }
    // refused with the reason: two pieces
    std::vector<double> P2 = P;
    std::vector<std::int32_t> F2 = F;
    for (double v : P) P2.push_back(v + 5);
    for (auto i : F) F2.push_back(i + static_cast<std::int32_t>(V));
    const auto two = cl::Manifold::surface(cl::memory_source(P2, {2 * V, 3}), cl::memory_source(F2, {2 * nF, 3}), "two balls");
    s.put_made(two);
    const Operation refused = s.run("eigensolve", {{"surface", two->id()}, {"modes", 10}});
    CHECK(!refused.applied() && refused.result.find("2 pieces") != std::string::npos);
  }

  // ── two copies: the follower proposes, its sequencer computes once, the made objects travel under their ids ──
  {
    Session kernel, stage;
    Replica orders(kernel, Replica::Role::sequencer), follows(stage, Replica::Role::follower);
    Loopback link;
    orders.connect(link.a);
    follows.connect(link.b);
    link.pump();
    kernel.put_made(surface);
    Operation op = stage.propose("eigensolve", {{"surface", surface->id()}, {"modes", modes}});
    CHECK(stage.apply(op).result == "proposed");
    link.pump();
    CHECK(kernel.log().back().applied() && stage.log().back().applied());
    for (const auto& [role, id] : op.arguments["made"].items()) {
      const auto here = std::dynamic_pointer_cast<cl::Node>(stage.object(id)), there = std::dynamic_pointer_cast<cl::Node>(kernel.object(id));
      CHECK(here && there && here != there && here->id() == there->id());
      if (here && there)
        for (const auto& name : there->array_names()) CHECK(here->array(name)->read() == there->array(name)->read());
    }
    CHECK(follows.diverged().empty());
    if (!follows.diverged().empty()) std::printf("  diverged: %s\n", follows.diverged().c_str());
  }
  return failures == 0 ? 0 : 1;
}
