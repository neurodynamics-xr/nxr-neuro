// THE RUNTIME FIELDS (session/src/runtime_fields.h), run by the session through the callables bound into their library rows, and mode_power (the product family) which reads the same stored modes: eigenmode_gain (L-F02 through the stored eigenmodes L-B05), noise_field and delta_field (L-C04). Synthetic only: an octahedron subdivided twice
// onto the sphere, solved with every mode (the complete basis), and a 101 x 101 lattice for the statistics of the noise.
//   eigenmode_gain  heat at t = 0 returns the field; the resolvent 1/(1 + t lambda) equals the implicit step (M + t L) y = M f solved on the same triangulation (the cell form: independent of the modes);
//                   the mass-weighted total is kept (the constant's gain is 1); the atom of a delta is mass-symmetric; a shape of mu, a complex shape, an unknown one are refused with the reason
//   noise_field     the same seed the same values; another seed others; normal and uniform have their stated mean, spread and bounds; one value a cell of rank 0, 1 and 2
//   delta_field     the amplitude at the cell, 0 elsewhere; a cell outside is refused
//   recording_spectrum   each chunk's draws equal the rfft of the chunk with its overlap (reflected at the recording's start); the field lies on sensors x sensors x frequency
//   filterbank_analysis  a 10 Hz cosine of amplitude 2: |coefficients| is 2 in the band holding it on both sides of a chunk boundary and near 0 far from it, its phase turns at 10 Hz
//                        a decimated sample; every channel as the channel alone; cross_spectrum_band reads a band of the same spectrum (its diagonal the sensors' power there);
//                        a decimation that does not divide the chunk, a band at the Nyquist frequency and a spectrum not made by recording_spectrum are refused
//   ids             derived from the inputs and the options: a repeat is held, the same in another copy
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <map>

#include <Eigen/Sparse>

#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"
#include "nxr/signal/fourier.h"
#include "nxr/signal/spectral.h"
#include "nxr/statistics/covariance.h"

namespace cl = nxr::io::classes;
using Json = nxr::io::Json;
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
std::vector<double> field_values(Session& s, const Json& id) { return values_of<double>(*std::dynamic_pointer_cast<cl::Field>(s.object(id))->array("values")); }
bool refused(Session& s, const std::string& name, const Json& arguments, const std::string& part) {
  const Operation op = s.run(name, arguments);
  const bool ok = op.result.rfind("refused", 0) == 0 && op.result.find(part) != std::string::npos;
  if (!ok) std::printf("  wanted '%s', result: %s\n", part.c_str(), op.result.c_str());
  return ok;
}
}  // namespace

int main() {
  std::vector<double> P;
  std::vector<std::int32_t> F;
  sphere(2, P, F);
  const std::int64_t V = static_cast<std::int64_t>(P.size() / 3), nF = static_cast<std::int64_t>(F.size() / 3), nE = V + nF - 2;
  const auto surface = cl::Manifold::surface(cl::memory_source(P, {V, 3}), cl::memory_source(F, {nF, 3}), "ball");
  Session s;
  s.put_made(surface);
  const Operation solve = s.run("eigensolve", {{"surface", surface->id()}, {"modes", static_cast<int>(V + nF - 2)}});   // every mode: the complete basis
  const Operation calculus = s.run("exterior_calculus", {{"surface", surface->id()}});
  CHECK(solve.applied() && calculus.applied());
  if (!solve.applied() || !calculus.applied()) { std::printf("  %s %s\n", solve.result.c_str(), calculus.result.c_str()); return 1; }
  const Json sm = solve.arguments["made"], cm = calculus.arguments["made"];
  const auto triangulation = std::dynamic_pointer_cast<cl::Manifold>(s.object(sm["triangulation"]));

  // a smooth field and the vertex mass
  std::vector<double> mass(static_cast<std::size_t>(V));
  {
    const auto op = std::dynamic_pointer_cast<cl::Operator>(s.object(cm["hodge0"]));
    mass = values_of<double>(*op->array("data"));
  }
  std::vector<double> smooth(static_cast<std::size_t>(V));
  for (std::int64_t v = 0; v < V; ++v) smooth[static_cast<std::size_t>(v)] = 1.0 + P[3 * v] + 0.5 * P[3 * v + 1] * P[3 * v + 2];
  const auto field = cl::Field::made(surface, cl::memory_source(std::vector<double>(smooth), {V}), "smooth", "scalar", "a.u.");
  s.put_made(field);
  const auto gain = [&](const std::string& shape, const Json& parameters, const std::string& input) {
    return s.run("eigenmode_gain", {{"field", input}, {"eigenvalues", sm["eigenvalues"]}, {"kinds", sm["kinds"]}, {"eigenvectors", sm["eigenvectors"]}, {"mass", cm["hodge0"]}, {"shape", shape}, {"parameters", parameters}});
  };

  // ── heat at t = 0 is the identity (the basis is complete) ──
  {
    const Operation op = gain("heat", {{"t", 0.0}}, field->id());
    CHECK(op.applied());
    if (!op.applied()) std::printf("  %s\n", op.result.c_str());
    else {
      const auto out = field_values(s, op.arguments["made"]["filtered"]);
      double worst = 0;
      for (std::int64_t v = 0; v < V; ++v) worst = std::max(worst, std::abs(out[static_cast<std::size_t>(v)] - smooth[static_cast<std::size_t>(v)]));
      CHECK(static_cast<std::int64_t>(out.size()) == V && worst < 1e-4);
      std::printf("heat t=0: largest difference %.3g\n", worst);
    }
  }

  // ── the resolvent is the implicit step on the same triangulation: (M + t L) y = M f ──
  {
    const double t = 0.05;
    const Operation op = gain("resolvent", {{"t", t}}, field->id());
    CHECK(op.applied());
    if (op.applied()) {
      const auto out = field_values(s, op.arguments["made"]["filtered"]);
      const auto laplacian = std::dynamic_pointer_cast<cl::Operator>(s.object(cm["laplacian"]));
      const auto data = values_of<double>(*laplacian->array("data"));
      const auto idx = values_of<std::int64_t>(*laplacian->array("indices"));
      const auto ptr = values_of<std::int64_t>(*laplacian->array("indptr"));
      std::vector<Eigen::Triplet<double>> triplets;
      for (std::int64_t r = 0; r < V; ++r) {
        for (auto k = ptr[static_cast<std::size_t>(r)]; k < ptr[static_cast<std::size_t>(r) + 1]; ++k) triplets.emplace_back(r, idx[static_cast<std::size_t>(k)], t * data[static_cast<std::size_t>(k)]);
        triplets.emplace_back(r, r, mass[static_cast<std::size_t>(r)]);
      }
      Eigen::SparseMatrix<double> system(V, V);
      system.setFromTriplets(triplets.begin(), triplets.end());
      Eigen::VectorXd rhs(V);
      for (std::int64_t v = 0; v < V; ++v) rhs[v] = mass[static_cast<std::size_t>(v)] * smooth[static_cast<std::size_t>(v)];
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(system);
      const Eigen::VectorXd y = solver.solve(rhs);
      double worst = 0;
      for (std::int64_t v = 0; v < V; ++v) worst = std::max(worst, std::abs(out[static_cast<std::size_t>(v)] - y[v]));
      CHECK(worst < 1e-4);
      std::printf("resolvent: largest difference from the implicit step %.3g\n", worst);
    }
  }

  // ── heat keeps the mass-weighted total and smooths; the atom of a delta is mass-symmetric ──
  {
    const Operation heat = gain("heat", {{"t", 0.02}}, field->id());
    CHECK(heat.applied());
    if (heat.applied()) {
      const auto out = field_values(s, heat.arguments["made"]["filtered"]);
      double before = 0, after = 0, spread_before = 0, spread_after = 0, mean = 0, total = 0;
      for (std::int64_t v = 0; v < V; ++v) { before += mass[v] * smooth[v]; after += mass[v] * out[v]; total += mass[v]; }
      mean = before / total;
      for (std::int64_t v = 0; v < V; ++v) { spread_before += mass[v] * std::pow(smooth[v] - mean, 2); spread_after += mass[v] * std::pow(out[v] - mean, 2); }
      CHECK(std::abs(after - before) < 1e-4 * std::abs(before) && spread_after < spread_before);
    }
    const std::int64_t i = 3, j = 40;
    const Operation di = s.run("delta_field", {{"manifold", surface->id()}, {"cell", i}}), dj = s.run("delta_field", {{"manifold", surface->id()}, {"cell", j}});
    CHECK(di.applied() && dj.applied());
    if (di.applied() && dj.applied()) {
      const Operation ai = gain("heat", {{"t", 0.02}}, di.arguments["made"]["delta"]), aj = gain("heat", {{"t", 0.02}}, dj.arguments["made"]["delta"]);
      CHECK(ai.applied() && aj.applied());
      if (ai.applied() && aj.applied()) {
        const auto xi = field_values(s, ai.arguments["made"]["filtered"]), xj = field_values(s, aj.arguments["made"]["filtered"]);
        const double lhs = mass[static_cast<std::size_t>(j)] * xi[static_cast<std::size_t>(j)], rhs = mass[static_cast<std::size_t>(i)] * xj[static_cast<std::size_t>(i)];
        CHECK(std::abs(lhs - rhs) < 1e-5 * std::abs(lhs) && xi[static_cast<std::size_t>(i)] > xi[static_cast<std::size_t>(j)] && xi[static_cast<std::size_t>(i)] > 0);
      }
    }
  }

  // ── what makes no field is refused, with the reason ──
  CHECK(refused(s, "eigenmode_gain", {{"field", field->id()}, {"eigenvalues", sm["eigenvalues"]}, {"kinds", sm["kinds"]}, {"eigenvectors", sm["eigenvectors"]}, {"mass", cm["hodge0"]}, {"shape", "dirac"}}, "function of mu"));
  CHECK(refused(s, "eigenmode_gain", {{"field", field->id()}, {"eigenvalues", sm["eigenvalues"]}, {"kinds", sm["kinds"]}, {"eigenvectors", sm["eigenvectors"]}, {"mass", cm["hodge0"]}, {"shape", "schrodinger"}, {"parameters", {{"t", 1.0}, {"hbar", 1.0}}}}, "complex"));
  CHECK(refused(s, "eigenmode_gain", {{"field", field->id()}, {"eigenvalues", sm["eigenvalues"]}, {"kinds", sm["kinds"]}, {"eigenvectors", sm["eigenvectors"]}, {"mass", cm["hodge0"]}, {"shape", "no_such_shape"}}, "no_such_shape"));
  CHECK(refused(s, "eigenmode_gain", {{"field", field->id()}, {"eigenvalues", sm["eigenvalues"]}, {"kinds", sm["kinds"]}, {"eigenvectors", sm["eigenvectors"]}, {"mass", cm["hodge0"]}, {"shape", "heat"}, {"parameters", {{"t", 1.0}, {"x", 2.0}}}}, "no parameter x"));
  CHECK(refused(s, "eigenmode_gain", {{"field", field->id()}, {"eigenvalues", sm["eigenvalues"]}, {"kinds", sm["kinds"]}, {"eigenvectors", sm["eigenvectors"]}, {"shape", "heat"}, {"parameters", {{"t", 1.0}}}}, "`mass`"));

  // ── mode_power (L-ME06): the power of a cross-spectrum on the surface's modes, p_k = (A C A^H)_kk with A = R T ──
  // the "sensors" are the surface's own vertices and T the identity, so A = R: a cross-spectrum of one mode's pattern puts all its power on that mode, and with every mode kept the
  // sum over the modes is tr(C M) (Parseval with the mass)
  {
    std::vector<double> positions(P);
    const auto sensors = cl::Manifold::points(cl::memory_source(std::move(positions), {V, 3}), "sensors at the vertices");
    s.put_made(sensors);
    std::vector<double> identity(static_cast<std::size_t>(V * V), 0.0);
    for (std::int64_t v = 0; v < V; ++v) identity[static_cast<std::size_t>(v * V + v)] = 1.0;
    const auto onto = cl::Operator::made(sensors, surface, cl::memory_source(std::move(identity), {V, V}), "sensors to the surface");
    s.put_made(onto);
    const auto modes_op = std::dynamic_pointer_cast<cl::Operator>(s.object(sm["eigenvectors"]));
    std::vector<double> stacked;   // the stored mixed forms (float32 or float64), row-major [(V + E + F) x K]
    if (modes_op->array("values")->dtype() == "float64") stacked = values_of<double>(*modes_op->array("values"));
    else for (const float x : values_of<float>(*modes_op->array("values"))) stacked.push_back(x);
    const std::int64_t K = modes_op->array("values")->shape()[1];
    const auto kinds_source = std::dynamic_pointer_cast<cl::Field>(s.object(sm["kinds"]))->array("values");
    std::vector<std::int64_t> kinds;
    if (kinds_source->dtype() == "int64") kinds = values_of<std::int64_t>(*kinds_source);
    else for (const auto k : values_of<std::int32_t>(*kinds_source)) kinds.push_back(k);
    std::int64_t chosen = -1, exact_before = 0;   // the fifth exact mode
    for (std::int64_t k = 0; k < K && chosen < 0; ++k) if (kinds[static_cast<std::size_t>(k)] == 0) { if (exact_before == 4) chosen = k; else ++exact_before; }
    CHECK(chosen >= 0);
    const std::complex<double> amplitude(1.5, -0.5);
    std::vector<std::complex<double>> pattern(static_cast<std::size_t>(V));
    double norm2 = 0;
    for (std::int64_t v = 0; v < V; ++v) {
      const double phi = stacked[static_cast<std::size_t>(v * K + chosen)];
      pattern[static_cast<std::size_t>(v)] = amplitude * phi;
      norm2 += mass[static_cast<std::size_t>(v)] * phi * phi;
    }
    const auto complex_field = [&](std::vector<std::complex<double>> values, std::vector<std::int64_t> shape, const std::string& name) {
      auto buffer = std::make_shared<std::vector<std::complex<double>>>(std::move(values));
      const void* data = buffer->data();
      auto f = cl::Field::made(sensors, cl::memory_source(std::shared_ptr<const void>(buffer, data), data, "complex128", std::move(shape)), name, "complex", "fT");
      s.put_made(f);
      return f;
    };
    const auto mode_power = [&](const std::string& spectrum, const std::string& interpolation) {
      return s.run("mode_power", {{"spectrum", spectrum}, {"interpolation", interpolation}, {"eigenvalues", sm["eigenvalues"]}, {"kinds", sm["kinds"]}, {"eigenvectors", sm["eigenvectors"]}, {"mass", cm["hodge0"]}});
    };
    // one mode's pattern: all its power on that mode, |amplitude|^2 times the pattern's mass norm squared
    const auto one = complex_field(pattern, {V}, "one mode's pattern");
    const Operation cross = s.run("cross_spectrum", {{"draws", one->id()}});
    CHECK(cross.applied());
    const Operation op = mode_power(cross.arguments["made"]["spectrum"], onto->id());
    CHECK(op.applied());
    if (!op.applied()) std::printf("  %s\n", op.result.c_str());
    else {
      const auto power = field_values(s, op.arguments["made"]["power"]), lambda = field_values(s, op.arguments["made"]["eigenvalues"]);
      const auto line = std::dynamic_pointer_cast<cl::Manifold>(s.object(op.arguments["made"]["modes"]));
      const auto mu = values_of<double>(*line->array("positions"));
      const double expected = std::norm(amplitude) * norm2;
      std::int64_t at = -1;
      double elsewhere = 0, total = 0;
      for (std::size_t i = 0; i < power.size(); ++i) {
        total += power[i];
        if (power[i] > 0.5 * expected) at = static_cast<std::int64_t>(i); else elsewhere = std::max(elsewhere, std::abs(power[i]));
      }
      const auto solved = field_values(s, sm["eigenvalues"]);
      CHECK(at == 5);   // the constant first, then the exact modes: the fifth exact mode is row 5
      CHECK(at >= 0 && std::abs(power[static_cast<std::size_t>(at)] - expected) < 1e-8 * expected && elsewhere < 1e-8 * expected);
      CHECK(at >= 0 && std::abs(lambda[static_cast<std::size_t>(at)] - solved[static_cast<std::size_t>(chosen)]) < 1e-12 && lambda[0] == 0.0 && mu[0] == 0.0);
      CHECK(at >= 0 && std::abs(mu[static_cast<std::size_t>(at)] * mu[static_cast<std::size_t>(at)] - lambda[static_cast<std::size_t>(at)]) < 1e-9 * (1 + lambda[static_cast<std::size_t>(at)]));
      std::printf("mode_power, one mode's pattern: %.6g on its mode (expected %.6g), at most %.3g elsewhere, %zu kept modes\n", at >= 0 ? power[static_cast<std::size_t>(at)] : 0.0, expected, elsewhere, power.size());
    }
    // Parseval with the mass: three random draws, every mode kept, sum_k p_k = tr(C M) = sum over draws and vertices of m_v |z_v|^2
    std::vector<std::complex<double>> random(static_cast<std::size_t>(V * 3));
    double trace = 0;
    for (std::int64_t v = 0; v < V; ++v)
      for (int d = 0; d < 3; ++d) {
        const std::complex<double> z(std::sin(1.7 * static_cast<double>(v) + d), std::cos(0.3 * static_cast<double>(v * v) - 2.0 * d));
        random[static_cast<std::size_t>(v * 3 + d)] = z;
        trace += mass[static_cast<std::size_t>(v)] * std::norm(z);
      }
    const auto three = complex_field(random, {V, 3}, "three draws");
    const Operation cross3 = s.run("cross_spectrum", {{"draws", three->id()}});
    const Operation all = mode_power(cross3.arguments["made"]["spectrum"], onto->id());
    CHECK(cross3.applied() && all.applied());
    if (all.applied()) {
      double sum = 0;
      for (const double p : field_values(s, all.arguments["made"]["power"])) sum += p;
      CHECK(std::abs(sum - trace) < 1e-8 * trace);
      std::printf("mode_power, Parseval: sum over the modes %.10g, tr(C M) %.10g\n", sum, trace);
    }
    // refused, with the reason: a map from another manifold; no mass
    const auto stray = cl::Operator::made(surface, surface, cl::memory_source(std::vector<double>(static_cast<std::size_t>(V * V), 0.0), {V, V}), "from the surface");
    s.put_made(stray);
    CHECK(refused(s, "mode_power", {{"spectrum", cross.arguments["made"]["spectrum"]}, {"interpolation", stray->id()}, {"eigenvalues", sm["eigenvalues"]}, {"kinds", sm["kinds"]}, {"eigenvectors", sm["eigenvectors"]}, {"mass", cm["hodge0"]}}, "another manifold"));
    CHECK(refused(s, "mode_power", {{"spectrum", cross.arguments["made"]["spectrum"]}, {"interpolation", onto->id()}, {"eigenvalues", sm["eigenvalues"]}, {"kinds", sm["kinds"]}, {"eigenvectors", sm["eigenvectors"]}}, "`mass`"));
  }

  // ── phase_current carried to a surface, and flow_split (L-E10): the Hodge split of an edge current on an OPEN cap's stored modes ──
  // the cap: the faces of a finer octahedral sphere above z = 0.3 (a disc), solved with its lowest 40 modes (so the part beyond them goes through the Poisson solves).
  //   a pure gradient current (d0 of a known potential f) has no rotational part, and its gradient potential is f up to a constant;
  //   a pure rotational current (the codifferential of a face function that is zero beyond the rim) has no gradient part;
  //   on the rim, Neumann for the gradient potential and Dirichlet for the rotational stream function: the rotational part has no net flux out of ANY vertex, the rim's included
  //   (d0^T star1 rotational = 0), and the gradient part is d0 of the potential exactly;
  //   phase_current through the identity onto the cap equals Im(z_tip conj z_tail) summed over the draws.
  // The tolerance, 1e-7 of the current, is the Poisson solves' ridges (1e-10 of the Laplacians' diagonals, which keep a closed surface's solves defined).
  {
    std::vector<double> Ps;
    std::vector<std::int32_t> Fs;
    sphere(3, Ps, Fs);
    std::vector<std::int32_t> index(Ps.size() / 3, -1), capFaces;
    std::vector<double> capPositions;
    for (std::size_t t = 0; t < Fs.size(); t += 3) {
      if (!(Ps[3 * Fs[t] + 2] > 0.3 && Ps[3 * Fs[t + 1] + 2] > 0.3 && Ps[3 * Fs[t + 2] + 2] > 0.3)) continue;
      for (int k = 0; k < 3; ++k) {
        const auto v = Fs[t + static_cast<std::size_t>(k)];
        if (index[static_cast<std::size_t>(v)] < 0) {
          index[static_cast<std::size_t>(v)] = static_cast<std::int32_t>(capPositions.size() / 3);
          for (int a = 0; a < 3; ++a) capPositions.push_back(Ps[3 * static_cast<std::size_t>(v) + static_cast<std::size_t>(a)]);
        }
        capFaces.push_back(index[static_cast<std::size_t>(v)]);
      }
    }
    const std::int64_t Vc = static_cast<std::int64_t>(capPositions.size() / 3), Fc = static_cast<std::int64_t>(capFaces.size() / 3);
    const auto cap = cl::Manifold::surface(cl::memory_source(capPositions, {Vc, 3}), cl::memory_source(capFaces, {Fc, 3}), "cap");
    s.put_made(cap);
    const Operation capSolve = s.run("eigensolve", {{"surface", cap->id()}, {"modes", 40}, {"precision", "float64"}});
    const Operation capCalculus = s.run("exterior_calculus", {{"surface", cap->id()}});
    CHECK(capSolve.applied() && capCalculus.applied());
    if (!capSolve.applied() || !capCalculus.applied()) std::printf("  %s %s\n", capSolve.result.c_str(), capCalculus.result.c_str());
    else {
      const Json cs = capSolve.arguments["made"], cc = capCalculus.arguments["made"];
      const auto tri = std::dynamic_pointer_cast<cl::Manifold>(s.object(cs["triangulation"]));
      const auto calcTri = std::dynamic_pointer_cast<cl::Manifold>(s.object(cc["triangulation"]));
      const auto edges = values_of<std::int32_t>(*tri->array("edges"));
      CHECK(edges == values_of<std::int32_t>(*calcTri->array("edges")));   // the calculus's operators are on the solve's edges (so its d0, d1 and stars serve the checks)
      const std::int64_t Ec = static_cast<std::int64_t>(edges.size() / 2);
      const auto csr = [&](const std::string& role) {
        const auto op = std::dynamic_pointer_cast<cl::Operator>(s.object(cc[role]));
        const auto data = values_of<double>(*op->array("data"));
        const auto indices = values_of<std::int64_t>(*op->array("indices")), pointer = values_of<std::int64_t>(*op->array("indptr"));
        std::vector<Eigen::Triplet<double>> t;
        for (std::size_t r = 0; r + 1 < pointer.size(); ++r)
          for (auto k = pointer[r]; k < pointer[r + 1]; ++k) t.emplace_back(static_cast<int>(r), static_cast<int>(indices[static_cast<std::size_t>(k)]), data[static_cast<std::size_t>(k)]);
        Eigen::SparseMatrix<double> m(static_cast<Eigen::Index>(pointer.size() - 1), static_cast<Eigen::Index>(*std::max_element(indices.begin(), indices.end()) + 1));
        m.setFromTriplets(t.begin(), t.end());
        return m;
      };
      const Eigen::SparseMatrix<double> d0 = csr("d0"), d1 = csr("d1"), h1 = csr("hodge1"), h2 = csr("hodge2");
      CHECK(d0.rows() == Ec && d1.rows() == Fc);
      const auto split = [&](const Eigen::VectorXd& j, const std::string& name) {
        auto f = cl::Field::made(tri, cl::memory_source(std::vector<double>(j.data(), j.data() + j.size()), {Ec}), name, "scalar", "a.u.", "", 1);
        s.put_made(f);
        return s.run("flow_split", {{"current", f->id()}, {"surface", cap->id()}, {"eigenvalues", cs["eigenvalues"]}, {"kinds", cs["kinds"]}, {"eigenvectors", cs["eigenvectors"]}});
      };
      const auto vec = [&](const Operation& op, const char* role) { const auto v = field_values(s, op.arguments["made"][role]); return Eigen::VectorXd(Eigen::Map<const Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size()))); };
      // a pure gradient current
      Eigen::VectorXd f(Vc);
      for (std::int64_t v = 0; v < Vc; ++v) f(v) = capPositions[3 * v] + 2.0 * capPositions[3 * v + 2] * capPositions[3 * v + 2] - capPositions[3 * v + 1] * capPositions[3 * v];
      const Eigen::VectorXd gradientCurrent = d0 * f;
      const Operation g = split(gradientCurrent, "a gradient current");
      CHECK(g.applied());
      if (!g.applied()) std::printf("  %s\n", g.result.c_str());
      else {
        const Eigen::VectorXd alpha = vec(g, "potential"), rot = vec(g, "rotational_part"), grad = vec(g, "gradient_part");
        const double scale = gradientCurrent.cwiseAbs().maxCoeff();
        const Eigen::VectorXd shift = alpha - f;
        const double spread = shift.maxCoeff() - shift.minCoeff();
        std::printf("flow_split, a gradient current: largest rotational part %.2e (current %.3g); gradient potential minus the known one varies by %.2e\n", rot.cwiseAbs().maxCoeff(), scale, spread);
        CHECK(rot.cwiseAbs().maxCoeff() < 1e-7 * scale && (grad - gradientCurrent).cwiseAbs().maxCoeff() < 1e-7 * scale && spread < 1e-7 * f.cwiseAbs().maxCoeff());
      }
      // a pure rotational current: the codifferential of a face function (zero beyond the rim)
      Eigen::VectorXd beta(Fc);
      for (std::int64_t t = 0; t < Fc; ++t) beta(t) = std::sin(0.37 * static_cast<double>(t)) + 0.5;
      const Eigen::VectorXd star1 = h1.diagonal(), star2 = h2.diagonal();
      const Eigen::VectorXd rotationalCurrent = star1.cwiseInverse().asDiagonal() * (d1.transpose() * (star2.asDiagonal() * beta));
      const Operation r = split(rotationalCurrent, "a rotational current");
      CHECK(r.applied());
      if (!r.applied()) std::printf("  %s\n", r.result.c_str());
      else {
        const Eigen::VectorXd grad = vec(r, "gradient_part"), rot = vec(r, "rotational_part");
        const double scale = rotationalCurrent.cwiseAbs().maxCoeff();
        // no flux out of any vertex, the rim's included (Dirichlet for the stream function: the rotational part runs along the rim)
        const Eigen::VectorXd outflow = d0.transpose() * (star1.asDiagonal() * rot);
        const double flux = outflow.cwiseAbs().maxCoeff() / (d0.transpose() * (star1.asDiagonal() * rot.cwiseAbs())).maxCoeff();
        std::printf("flow_split, a rotational current: largest gradient part %.2e (current %.3g); largest net flux out of a vertex %.2e of the flux through it\n", grad.cwiseAbs().maxCoeff(), scale, flux);
        CHECK(grad.cwiseAbs().maxCoeff() < 1e-7 * scale && (rot - rotationalCurrent).cwiseAbs().maxCoeff() < 1e-7 * scale && flux < 1e-7);
      }
      // a mixture: the parts are the two currents, and the rotational part of ANY current has no net flux out of a vertex (the potential is Neumann)
      const Operation m = split(gradientCurrent + rotationalCurrent, "a mixed current");
      CHECK(m.applied());
      if (m.applied()) {
        const Eigen::VectorXd grad = vec(m, "gradient_part"), rot = vec(m, "rotational_part"), mag = vec(m, "magnitude");
        const double scale = (gradientCurrent + rotationalCurrent).cwiseAbs().maxCoeff();
        std::printf("flow_split, the sum: gradient part off by %.2e, rotational part off by %.2e (current %.3g)\n", (grad - gradientCurrent).cwiseAbs().maxCoeff(), (rot - rotationalCurrent).cwiseAbs().maxCoeff(), scale);
        CHECK((grad - gradientCurrent).cwiseAbs().maxCoeff() < 1e-7 * scale && (rot - rotationalCurrent).cwiseAbs().maxCoeff() < 1e-7 * scale);
        CHECK(mag.size() == Vc && mag.minCoeff() >= 0 && mag.maxCoeff() > 0);
        CHECK(field_values(s, m.arguments["made"]["coefficients"]).size() == field_values(s, cs["eigenvalues"]).size());   // one coefficient a stored mode
        // the energies of the parts: the whole is the gradient part's plus the rotational part's (orthogonal in star1); the part beyond the kept modes is at most the whole
        const auto energies = field_values(s, m.arguments["made"]["energies"]);
        CHECK(energies.size() == 4 && std::abs(energies[0] - energies[1] - energies[2]) < 1e-8 * energies[0] && energies[3] <= energies[0] * (1 + 1e-12) && energies[3] >= 0);
        std::printf("flow_split energies: whole %.6g, gradient %.6g, rotational %.6g, beyond the 40 kept modes %.6g\n", energies[0], energies[1], energies[2], energies[3]);
        const auto gradientEnergies = field_values(s, g.arguments["made"]["energies"]);
        CHECK(gradientEnergies[2] < 1e-12 * gradientEnergies[0]);   // a gradient current: no rotational energy
      }
      // another triangulation is refused
      CHECK(refused(s, "flow_split", {{"current", g.arguments["made"]["gradient_part"]}, {"surface", surface->id()}, {"eigenvalues", cs["eigenvalues"]}, {"kinds", cs["kinds"]}, {"eigenvectors", cs["eigenvectors"]}}, "is not the triangulation"));
      // phase_current carried through the identity onto the cap: Im(z_tip conj z_tail) summed over two draws
      std::vector<double> at(capPositions);
      const auto points = cl::Manifold::points(cl::memory_source(std::move(at), {Vc, 3}), "points at the cap's vertices");
      s.put_made(points);
      std::vector<double> identity(static_cast<std::size_t>(Vc * Vc), 0.0);
      for (std::int64_t v = 0; v < Vc; ++v) identity[static_cast<std::size_t>(v * Vc + v)] = 1.0;
      const auto onto = cl::Operator::made(points, tri, cl::memory_source(std::move(identity), {Vc, Vc}), "points to the cap");
      s.put_made(onto);
      auto draws = std::make_shared<std::vector<std::complex<double>>>(static_cast<std::size_t>(Vc * 2));
      for (std::int64_t v = 0; v < Vc; ++v) for (int d = 0; d < 2; ++d) (*draws)[static_cast<std::size_t>(v * 2 + d)] = std::polar(1.0 + 0.1 * d, 3.0 * capPositions[3 * v] + d * capPositions[3 * v + 1]);
      const void* data = draws->data();
      auto z = cl::Field::made(points, cl::memory_source(std::shared_ptr<const void>(draws, data), data, "complex128", {Vc, 2}), "two draws", "complex", "fT");
      s.put_made(z);
      const Operation cross = s.run("cross_spectrum", {{"draws", z->id()}});
      const Operation carried = s.run("phase_current", {{"spectrum", cross.arguments["made"]["spectrum"]}, {"interpolation", onto->id()}, {"triangulation", tri->id()}});
      CHECK(cross.applied() && carried.applied());
      if (carried.applied()) {
        const auto j = field_values(s, carried.arguments["made"]["current"]);
        double worst = 0, top = 0;
        for (std::int64_t e = 0; e < Ec; ++e) {
          std::complex<double> sum = 0;
          for (int d = 0; d < 2; ++d) sum += (*draws)[static_cast<std::size_t>(edges[2 * e + 1] * 2 + d)] * std::conj((*draws)[static_cast<std::size_t>(edges[2 * e] * 2 + d)]);
          worst = std::max(worst, std::abs(j[static_cast<std::size_t>(e)] - sum.imag()));
          top = std::max(top, std::abs(sum.imag()));
        }
        std::printf("phase_current through the identity onto the cap: largest difference %.2e (largest %.3g)\n", worst, top);
        CHECK(static_cast<std::int64_t>(j.size()) == Ec && worst < 1e-12 * top);
      } else std::printf("  %s\n", carried.result.c_str());
      CHECK(refused(s, "phase_current", {{"spectrum", cross.arguments["made"]["spectrum"]}, {"interpolation", onto->id()}}, "count of cells of rank 1"));   // planned: without `triangulation` the current lies on the sensors' edges, which they do not name
    }
  }

  // ── noise_field: stated seed and distribution ──
  {
    const Operation lattice = s.run("parametric", {{"domain", {{"lattice", {{"vertices", {101, 101}}}}}}, {"positions", {"u", "v", "0"}}});
    CHECK(lattice.applied());
    const std::string plane = lattice.arguments["made"]["surface"];
    const Operation a = s.run("noise_field", {{"manifold", plane}, {"seed", 7}, {"distribution", "normal"}, {"mean", 2.0}, {"standard_deviation", 3.0}});
    const Operation again = s.run("noise_field", {{"manifold", plane}, {"seed", 7}, {"distribution", "normal"}, {"mean", 2.0}, {"standard_deviation", 3.0}});
    const Operation other = s.run("noise_field", {{"manifold", plane}, {"seed", 8}, {"distribution", "normal"}, {"mean", 2.0}, {"standard_deviation", 3.0}});
    const Operation flat = s.run("noise_field", {{"manifold", plane}, {"seed", 7}, {"distribution", "uniform"}, {"low", -1.0}, {"high", 3.0}});
    CHECK(a.applied() && again.applied() && other.applied() && flat.applied());
    if (a.applied() && again.applied() && other.applied() && flat.applied()) {
      CHECK(a.arguments["made"]["noise"] == again.arguments["made"]["noise"] && a.arguments["made"]["noise"] != other.arguments["made"]["noise"]);   // held on a repeat; the seed is in the id
      Session elsewhere("another-copy");
      elsewhere.put_made(std::dynamic_pointer_cast<cl::Manifold>(s.object(plane)));
      const Operation there = elsewhere.run("noise_field", {{"manifold", plane}, {"seed", 7}, {"distribution", "normal"}, {"mean", 2.0}, {"standard_deviation", 3.0}});
      CHECK(there.applied() && there.arguments["made"]["noise"] == a.arguments["made"]["noise"] && field_values(elsewhere, there.arguments["made"]["noise"]) == field_values(s, a.arguments["made"]["noise"]));
      const auto x = field_values(s, a.arguments["made"]["noise"]), y = field_values(s, other.arguments["made"]["noise"]), u = field_values(s, flat.arguments["made"]["noise"]);
      CHECK(x.size() == 10201 && x != y && u.size() == 10201);
      double mean = 0, spread = 0, lo = 1e300, hi = -1e300, umean = 0;
      for (const double v : x) mean += v / static_cast<double>(x.size());
      for (const double v : x) spread += (v - mean) * (v - mean) / static_cast<double>(x.size());
      for (const double v : u) { lo = std::min(lo, v); hi = std::max(hi, v); umean += v / static_cast<double>(u.size()); }
      CHECK(std::abs(mean - 2.0) < 0.15 && std::abs(std::sqrt(spread) - 3.0) < 0.1);   // the sample's mean within 5 standard errors, its spread within 3%
      CHECK(lo >= -1.0 && hi < 3.0 && std::abs(umean - 1.0) < 0.1);
      std::printf("noise: mean %.3f spread %.3f (stated 2, 3); uniform [%.3f, %.3f)\n", mean, std::sqrt(spread), lo, hi);
    }
    // a rank: the edges and the faces of the triangulation
    const Operation edges = s.run("noise_field", {{"manifold", triangulation->id()}, {"rank", 1}, {"seed", 1}, {"distribution", "uniform"}});
    const Operation faces = s.run("noise_field", {{"manifold", triangulation->id()}, {"rank", 2}, {"seed", 1}, {"distribution", "uniform"}});
    CHECK(edges.applied() && faces.applied());
    if (edges.applied() && faces.applied()) {
      CHECK(static_cast<std::int64_t>(field_values(s, edges.arguments["made"]["noise"]).size()) == nE && static_cast<std::int64_t>(field_values(s, faces.arguments["made"]["noise"]).size()) == nF);
    }
    CHECK(refused(s, "noise_field", {{"manifold", plane}, {"distribution", "normal"}}, "`seed`"));
    CHECK(refused(s, "noise_field", {{"manifold", plane}, {"seed", 1}}, "`distribution`"));
    CHECK(refused(s, "noise_field", {{"manifold", plane}, {"seed", 1}, {"distribution", "cauchy"}}, "normal or uniform"));
    CHECK(refused(s, "noise_field", {{"manifold", plane}, {"seed", 1}, {"distribution", "uniform"}, {"low", 2.0}, {"high", 1.0}}, "below"));
    CHECK(refused(s, "noise_field", {{"manifold", plane}, {"seed", 1}, {"distribution", "normal"}, {"rank", 3}}, "rank 3"));
  }

  // ── delta_field ──
  {
    const Operation d = s.run("delta_field", {{"manifold", surface->id()}, {"cell", 5}, {"amplitude", 2.5}});
    CHECK(d.applied());
    if (d.applied()) {
      const auto x = field_values(s, d.arguments["made"]["delta"]);
      std::int64_t others = 0;
      for (std::int64_t v = 0; v < V; ++v) others += x[static_cast<std::size_t>(v)] != 0.0 && v != 5;
      CHECK(static_cast<std::int64_t>(x.size()) == V && x[5] == 2.5 && others == 0);
    }
    const Operation unit = s.run("delta_field", {{"manifold", surface->id()}, {"cell", 0}});
    CHECK(unit.applied() && field_values(s, unit.arguments["made"]["delta"])[0] == 1.0);   // the amplitude defaults to one
    const Operation edge = s.run("delta_field", {{"manifold", triangulation->id()}, {"rank", 1}, {"cell", nE - 1}});
    CHECK(edge.applied() && static_cast<std::int64_t>(field_values(s, edge.arguments["made"]["delta"]).size()) == nE);
    const auto volume = cl::Manifold::volume({4, 3, 2}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "box");   // any manifold: a lattice's voxels
    s.put_made(volume);
    const Operation voxel = s.run("delta_field", {{"manifold", volume->id()}, {"cell", 17}}), voxel_noise = s.run("noise_field", {{"manifold", volume->id()}, {"seed", 3}, {"distribution", "normal"}});
    CHECK(voxel.applied() && voxel_noise.applied());
    if (voxel.applied() && voxel_noise.applied()) {
      const auto x = field_values(s, voxel.arguments["made"]["delta"]);
      CHECK(x.size() == 24 && x[17] == 1.0 && field_values(s, voxel_noise.arguments["made"]["noise"]).size() == 24);
    }
    CHECK(refused(s, "delta_field", {{"manifold", surface->id()}, {"cell", V}}, "outside"));
    CHECK(refused(s, "delta_field", {{"manifold", surface->id()}}, "`cell`"));
  }

  // ── recording_spectrum and filterbank_analysis ──
  {
    const std::int64_t T = 1000, C = 2, chunk = 256, overlap = 128, transform = 512, D = 2;   // D: the 30 to 50 Hz Morlet member spans 231 bins, within transform / D
    const double rate = 250, pi = 3.141592653589793;
    const auto line = cl::Manifold::line(T, 1 / rate, "s", 0, "time", "time");
    std::vector<double> pos{0, 0, 0, 1, 0, 0};
    const auto sensors = cl::Manifold::points(cl::memory_source(pos, {C, 3}), "two sensors");
    const auto product = cl::product({sensors, line});
    std::vector<double> both(T * C);
    for (std::int64_t t = 0; t < T; ++t) {
      both[t * C] = 2 * std::cos(2 * pi * 10 * t / rate);
      both[t * C + 1] = std::sin(2 * pi * 40 * t / rate);
    }
    const auto recording = cl::Field::made(product, cl::memory_source(both, {T * C}), "recording", "scalar", "V");
    const auto bare = cl::Field::made(line, cl::memory_source(std::vector<double>(T, 1.0), {T}), "bare", "scalar", "V");
    for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{line, sensors, product, recording, bare}) s.put_made(o);
    const Json chunking{{"field", recording->id()}, {"samples_a_chunk", chunk}, {"overlap_samples", overlap}, {"transform_samples", transform}};
    const Operation sp = s.run("recording_spectrum", chunking);
    CHECK(sp.applied());
    if (sp.applied()) {
      const auto spectrum = std::dynamic_pointer_cast<cl::Field>(s.object(sp.arguments["made"]["spectrum"]));
      const auto parts = spectrum->array("values")->parts();
      CHECK(parts.size() == 1 && parts[0].first == "draws" && parts[0].second->shape() == std::vector<std::int64_t>({4, transform / 2 + 1, C}));
      CHECK(cl::factor(std::dynamic_pointer_cast<cl::Manifold>(std::get<std::shared_ptr<cl::Manifold>>(spectrum->relation("manifold")))).size() == 3);
      // chunk 0 (its left overlap reflected about the first sample) and chunk 1 (its neighbours' samples) against the rfft of the same window
      const auto draws = values_of<std::complex<float>>(*parts[0].second);
      for (std::int64_t k : {0, 1}) {
        Eigen::MatrixXd window(C, transform);
        for (std::int64_t j = 0; j < transform; ++j) {
          std::int64_t t = k * chunk - overlap + j;
          if (t < 0) t = -t;
          for (std::int64_t c = 0; c < C; ++c) window(c, j) = both[t * C + c];
        }
        const Eigen::MatrixXcd reference = nxr::spectral::rfft(window, 1);
        double worst = 0, scale = 0;
        for (std::int64_t f = 0; f <= transform / 2; ++f)
          for (std::int64_t c = 0; c < C; ++c) {
            worst = std::max(worst, std::abs(std::complex<double>(draws[(k * (transform / 2 + 1) + f) * C + c]) - reference(c, f)));
            scale = std::max(scale, std::abs(reference(c, f)));
          }
        CHECK(worst < 1e-5 * scale);
      }
      const Json bands = Json::array({Json::array({8.0, 12.0}), Json::array({30.0, 50.0})});
      const Json bank{{"spectrum", spectrum->id()}, {"bands", bands}, {"shape", "morlet"}, {"decimation", D}};
      Json first_channel = bank;
      first_channel["channel"] = 0;
      const Operation one = s.run("filterbank_analysis", first_channel), all = s.run("filterbank_analysis", bank);
      CHECK(one.applied() && all.applied());
      if (one.applied() && all.applied()) {
        const auto z = values_of<std::complex<double>>(*std::dynamic_pointer_cast<cl::Field>(s.object(one.arguments["made"]["coefficients"]))->array("values"));
        const std::int64_t S = T / D;
        CHECK(static_cast<std::int64_t>(z.size()) == S * 2);
        for (std::int64_t i : {S / 2, chunk / D - 1, chunk / D}) {   // the middle, and the two sides of the first chunk boundary
          CHECK(std::abs(std::abs(z[i * 2]) - 2) < 0.05);
          CHECK(std::abs(z[i * 2 + 1]) < 0.05);
        }
        CHECK(std::abs(std::arg(z[(S / 2 + 1) * 2] / z[(S / 2) * 2]) - 2 * pi * 10 * D / rate) < 1e-3);
        const auto envelope = field_values(s, one.arguments["made"]["envelope"]);
        CHECK(envelope.size() == z.size() && std::abs(envelope[S]-std::abs(z[S])) < 1e-12);
        const auto za = values_of<std::complex<double>>(*std::dynamic_pointer_cast<cl::Field>(s.object(all.arguments["made"]["coefficients"]))->array("values"));
        double largest = 0;
        for (std::int64_t i = 0; i < S; ++i) for (int b = 0; b < 2; ++b) largest = std::max(largest, std::abs(za[(i * C) * 2 + b] - z[i * 2 + b]));
        CHECK(static_cast<std::int64_t>(za.size()) == S * C * 2 && largest < 1e-12);
        CHECK(std::abs(std::abs(za[((S / 2) * C + 1) * 2 + 1]) - 1) < 0.05);   // the second sensor's 40 Hz in the second band
        // "fit": the largest power of two keeping the widest member's 231 bins in the decimated transform (512 / 2 = 256, not 512 / 4 = 128) is D = 2, stated by the grid's spacing;
        // the same coefficients as D = 2 given
        Json fit = bank;
        fit["decimation"] = "fit";
        const Operation fitted = s.run("filterbank_analysis", fit);
        CHECK(fitted.applied());
        if (fitted.applied()) {
          const auto coefficients = std::dynamic_pointer_cast<cl::Field>(s.object(fitted.arguments["made"]["coefficients"]));
          const auto grid = cl::factor(std::dynamic_pointer_cast<cl::Manifold>(std::get<std::shared_ptr<cl::Manifold>>(coefficients->relation("manifold"))))[1];
          const auto zf = values_of<std::complex<double>>(*coefficients->array("values"));
          double worst = 0;
          for (std::size_t i = 0; i < zf.size() && i < za.size(); ++i) worst = std::max(worst, std::abs(zf[i] - za[i]));
          std::printf("filterbank_analysis decimation fit: a cell every %.6g s (D = 2 is %.6g s); largest difference from D = 2 given %.2e\n", grid->property("spacing").get<double>(), D / rate, worst);
          CHECK(std::abs(grid->property("spacing").get<double>() - D / rate) < 1e-12 && zf.size() == za.size() && worst == 0);
        }
        Json word = bank;
        word["decimation"] = "widest";
        CHECK(refused(s, "filterbank_analysis", word, "\"fit\""));
      }
      // THE CROSS-SPECTRUM OF A BAND of the same spectrum: the bins of 8 to 12 Hz; its diagonal is the sensors' power there, the first sensor's far above the second's
      Json gains = Json::array();
      for (std::int64_t f = 0; f <= transform / 2; ++f) { const double hz = f * rate / transform; gains.push_back(hz >= 8 && hz <= 12 ? 1.0 : 0.0); }
      const Operation band = s.run("cross_spectrum_band", {{"spectrum", spectrum->id()}, {"gains", gains}});
      CHECK(band.applied());
      if (band.applied()) {
        const Operation diagonal = s.run("diagonal_pullback", {{"spectrum", band.arguments["made"]["band"]}});
        CHECK(diagonal.applied());
        if (diagonal.applied()) {
          const auto power = field_values(s, diagonal.arguments["made"]["power"]);
          CHECK(power.size() == 2 && power[0] > 1e3 * power[1]);
        }
      }
      Json coarse = bank;
      coarse["decimation"] = 3;   // divides neither the chunk nor the overlap
      CHECK(refused(s, "filterbank_analysis", coarse, "does not divide"));
      Json high = bank;
      high["bands"] = Json::array({Json::array({100.0, 130.0})});
      CHECK(refused(s, "filterbank_analysis", high, "Nyquist"));
      CHECK(refused(s, "filterbank_analysis", {{"spectrum", recording->id()}, {"bands", bands}, {"shape", "morlet"}, {"decimation", D}}, "made over no partition"));
    }
    CHECK(refused(s, "recording_spectrum", {{"field", bare->id()}, {"samples_a_chunk", chunk}, {"overlap_samples", overlap}, {"transform_samples", transform}}, "does not lie on a product"));
    CHECK(refused(s, "recording_spectrum", {{"field", recording->id()}, {"samples_a_chunk", chunk}, {"overlap_samples", overlap}}, "`transform_samples`"));

    // lane loop-wiring-2: welch_psd (L-ME06) and covariance (L-ME10) accumulated over the chunks (sums a batch, the finish dividing once) equal the one-block
    // estimates of compute (welch::psd, statistics::cov) on the whole recording; a span excluded leaves out the segments touching it, as the mask does
    {
      const std::int64_t n = 128;
      Eigen::MatrixXd whole(C, T);
      for (std::int64_t t = 0; t < T; ++t) for (std::int64_t c = 0; c < C; ++c) whole(c, t) = both[t * C + c];
      namespace nw = nxr::spectral::welch;
      nw::WelchOptions o;
      o.sfreq = rate; o.segmentSamples = n; o.overlap = 0.5; o.window = nw::Window::Hamming; o.periodic = false; o.detrend = nw::Detrend::Constant; o.scaling = nw::Scaling::Density;
      const auto compare = [&](const Operation& op, const nw::WelchResult& reference, const char* what) {
        CHECK(op.applied());
        if (!op.applied()) return;
        const auto psd = std::dynamic_pointer_cast<cl::Field>(s.object(op.arguments["made"]["psd"]));
        const auto values = field_values(s, op.arguments["made"]["psd"]);
        double worst = 0, scale = 0;
        for (std::int64_t f = 0; f <= n / 2; ++f)
          for (std::int64_t c = 0; c < C; ++c) {
            worst = std::max(worst, std::abs(values[static_cast<std::size_t>(f * C + c)] - reference.psd(c, f)));
            scale = std::max(scale, std::abs(reference.psd(c, f)));
          }
        std::printf("welch_psd %s: %lld segments, largest difference from welch::psd %.2e of %.3g; unit %s\n", what, static_cast<long long>(reference.segments), worst, scale, psd->property("unit").dump().c_str());
        CHECK(static_cast<std::int64_t>(values.size()) == (n / 2 + 1) * C && worst < 1e-12 * scale && psd->property("unit") == "V^2/Hz");
      };
      compare(s.run("welch_psd", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"segment_samples", n}}), nw::psd(whole, o), "whole");
      const auto time_line = std::get<std::shared_ptr<cl::Manifold>>(recording->relation("manifold"));
      const auto bad = cl::Selection::spans(line, cl::memory_source(std::vector<double>{1.5, 1.6}, {1, 2}), {}, "a bad span");
      s.put_made(bad);
      std::vector<std::uint8_t> good(static_cast<std::size_t>(T), 1);
      for (std::int64_t t = 0; t < T; ++t) if (t / rate >= 1.5 - 1e-12 && t / rate < 1.6 - 1e-12) good[static_cast<std::size_t>(t)] = 0;
      const nw::WelchResult masked = nw::psd(whole, o, &good);
      CHECK(masked.segmentsSkipped > 0);
      compare(s.run("welch_psd", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"segment_samples", n}, {"exclude", bad->id()}}), masked, "a span excluded");
      const Operation spectrum_power = s.run("welch_psd", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"segment_samples", n}, {"scaling", "spectrum"}});
      CHECK(spectrum_power.applied() && std::dynamic_pointer_cast<cl::Field>(s.object(spectrum_power.arguments["made"]["psd"]))->property("unit") == "V^2");
      CHECK(refused(s, "welch_psd", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"segment_samples", 2048}}, "fewer than one segment"));
      CHECK(refused(s, "welch_psd", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"segment_samples", n}, {"window", "kaiser"}}, "`window`"));
      {   // the cross-spectral density per band against CrossWelch on the whole recording (S + i Sq), with a span excluded
        const std::vector<nw::BinGroup> groups{{static_cast<std::size_t>(std::ceil(8.0 / (rate / n) - 1e-9)), static_cast<std::size_t>(std::floor(12.0 / (rate / n) + 1e-9)), true},
                                               {static_cast<std::size_t>(std::ceil(30.0 / (rate / n) - 1e-9)), static_cast<std::size_t>(std::floor(50.0 / (rate / n) + 1e-9)), true}};
        nw::CrossWelch reference(static_cast<int>(C), o, groups, true);
        reference.add(whole, good);
        const nw::CrossWelchResult r = reference.result();
        const Operation cs = s.run("welch_cross_spectrum", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"segment_samples", n}, {"exclude", bad->id()},
                                                            {"bands", Json::array({Json::array({8.0, 12.0}), Json::array({30.0, 50.0})})}});
        CHECK(cs.applied());
        if (cs.applied()) {
          const auto field = std::dynamic_pointer_cast<cl::Field>(s.object(cs.arguments["made"]["spectrum"]));
          const auto values = values_of<std::complex<double>>(*field->array("values"));
          double worst = 0, scale = 0;
          for (std::int64_t b = 0; b < 2; ++b)
            for (std::int64_t y = 0; y < C; ++y)
              for (std::int64_t x = 0; x < C; ++x) {
                const std::complex<double> want(r.S[b](x, y), r.Sq[b](x, y));
                worst = std::max(worst, std::abs(values[static_cast<std::size_t>((b * C + y) * C + x)] - want));
                scale = std::max(scale, std::abs(want));
              }
          std::printf("welch_cross_spectrum: 2 bands, %lld segments, largest difference from CrossWelch %.2e of %.3g\n", static_cast<long long>(r.segments), worst, scale);
          CHECK(values.size() == static_cast<std::size_t>(2 * C * C) && worst < 1e-12 * scale && field->property("unit") == "V^2/Hz");
        }
        CHECK(refused(s, "welch_cross_spectrum", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"segment_samples", n}, {"bands", Json::array({Json::array({200.0, 210.0})})}}, "holds no bin"));
        // through an operator's rows (spectral.mode_cross_spectra: the modes' cross-spectra a bin): three rows of a [3 x 2] operator, two one-bin bands
        std::vector<double> w{1.0, 0.5, -0.3, 2.0, 0.7, 0.7};
        const auto rows = cl::Manifold::points(cl::memory_source(std::vector<double>(9, 0.0), {3, 3}), "three rows");
        const auto weights = cl::Operator::made(sensors, rows, cl::memory_source(w, {3, 2}), "weights");
        s.put_made(rows);
        s.put_made(weights);
        const double df = rate / n;
        const std::vector<nw::BinGroup> one_bin{{5, 5, true}, {20, 20, true}};
        nw::CrossWelch through(3, o, one_bin, true);
        Eigen::MatrixXd W(3, 2);
        W << 1.0, 0.5, -0.3, 2.0, 0.7, 0.7;
        through.add(Eigen::MatrixXd(W * whole));
        const nw::CrossWelchResult t = through.result();
        const Operation ms = s.run("welch_cross_spectrum", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"segment_samples", n}, {"weights", weights->id()},
                                                            {"bands", Json::array({Json::array({5 * df, 5 * df}), Json::array({20 * df, 20 * df})})}});
        CHECK(ms.applied());
        if (ms.applied()) {
          const auto values = values_of<std::complex<double>>(*std::dynamic_pointer_cast<cl::Field>(s.object(ms.arguments["made"]["spectrum"]))->array("values"));
          double worst = 0, scale = 0;
          for (std::int64_t b = 0; b < 2; ++b)
            for (std::int64_t y = 0; y < 3; ++y)
              for (std::int64_t x = 0; x < 3; ++x) {
                const std::complex<double> want(t.S[b](x, y), t.Sq[b](x, y));
                worst = std::max(worst, std::abs(values[static_cast<std::size_t>((b * 3 + y) * 3 + x)] - want));
                scale = std::max(scale, std::abs(want));
              }
          std::printf("welch_cross_spectrum through 3 rows, 2 bins: largest difference from CrossWelch of the rows %.2e of %.3g\n", worst, scale);
          CHECK(values.size() == 18 && worst < 1e-12 * scale);
        }
      }
      for (const bool remove_mean : {true, false}) {
        const Operation cv = s.run("covariance", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"remove_mean", remove_mean}});
        CHECK(cv.applied());
        if (!cv.applied()) continue;
        const auto values = field_values(s, cv.arguments["made"]["covariance"]);
        const Eigen::MatrixXd reference = nxr::statistics::cov(whole, nxr::statistics::CovarianceOptions{remove_mean, nxr::statistics::CovarianceDivisor::SamplesMinusOne});
        double worst = 0;
        for (std::int64_t i = 0; i < C; ++i) for (std::int64_t j = 0; j < C; ++j) worst = std::max(worst, std::abs(values[static_cast<std::size_t>(i * C + j)] - reference(i, j)));
        std::printf("covariance (mean %s) over %lld chunks: largest difference from statistics::cov %.2e of %.3g\n", remove_mean ? "removed" : "kept", static_cast<long long>((T + chunk - 1) / chunk), worst, reference.cwiseAbs().maxCoeff());
        CHECK(values.size() == static_cast<std::size_t>(C * C) && worst < 1e-12 * reference.cwiseAbs().maxCoeff());
      }
      {   // mean_of piece: each chunk a block with its own mean removed (meeg.noise_covariance), against CovarianceEstimate fed the same blocks
        nxr::statistics::CovarianceEstimate blocks(static_cast<int>(C), nxr::statistics::CovarianceOptions{true, nxr::statistics::CovarianceDivisor::SamplesMinusBlocks});
        for (std::int64_t k = 0; k * chunk < T; ++k) {
          if (k > 0) blocks.beginBlock();
          blocks.add(Eigen::MatrixXd(whole.middleCols(k * chunk, std::min(chunk, T - k * chunk))));
        }
        const Eigen::MatrixXd reference = blocks.covariance();
        const Operation cv = s.run("covariance", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"mean_of", "piece"}, {"divisor", "samples_minus_blocks"}});
        CHECK(cv.applied());
        if (cv.applied()) {
          const auto values = field_values(s, cv.arguments["made"]["covariance"]);
          double worst = 0;
          for (std::int64_t i = 0; i < C; ++i) for (std::int64_t j = 0; j < C; ++j) worst = std::max(worst, std::abs(values[static_cast<std::size_t>(i * C + j)] - reference(i, j)));
          std::printf("covariance, each of 4 chunks its own mean: largest difference from CovarianceEstimate %.2e of %.3g\n", worst, reference.cwiseAbs().maxCoeff());
          CHECK(worst < 1e-12 * reference.cwiseAbs().maxCoeff());
        }
        CHECK(refused(s, "covariance", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"mean_of", "piece"}, {"remove_mean", false}}, "mean_of line"));
      }
      {   // reduce_over_pieces (L-ME01): each chunk's own samples one member, a value a channel: the mean, the max and a derived measure (sd) against the chunk's samples
        for (const char* measure : {"mean", "max", "sd"}) {
          const Operation red = s.run("reduce_over_pieces", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"measure", measure}});
          CHECK(red.applied());
          if (!red.applied()) continue;
          const auto values = field_values(s, red.arguments["made"]["measure"]);
          double worst = 0;
          for (std::int64_t k = 0; k * chunk < T; ++k)
            for (std::int64_t c = 0; c < C; ++c) {
              const Eigen::VectorXd part = whole.row(c).segment(k * chunk, std::min(chunk, T - k * chunk)).transpose();
              const double mean = part.mean();
              const double want = std::string(measure) == "mean" ? mean : std::string(measure) == "max" ? part.maxCoeff()
                                                                                                         : std::sqrt((part.array() - mean).square().sum() / static_cast<double>(part.size()));   // the registry's sd: the mean square less the squared mean
              worst = std::max(worst, std::abs(values[static_cast<std::size_t>(k * C + c)] - want));
            }
          std::printf("reduce_over_pieces %s over 4 chunks: %zu values, largest difference from the chunks' samples %.2e\n", measure, values.size(), worst);
          CHECK(values.size() == static_cast<std::size_t>(4 * C) && worst < 1e-12);
        }
        CHECK(refused(s, "reduce_over_pieces", {{"x", recording->id()}, {"samples_a_chunk", chunk}, {"measure", "loudness"}}, "mean"));
      }
      (void)time_line;
    }
  }

  // ── standing_patterns (L-M04): the standing part Re C analysed apart, and the standing and travelling parts' energies ──
  {
    const std::int64_t n = 12, D = 6;
    std::vector<double> at(static_cast<std::size_t>(n * 3));
    for (std::int64_t i = 0; i < n; ++i) { at[3 * i] = std::cos(0.5 * i); at[3 * i + 1] = std::sin(0.5 * i); at[3 * i + 2] = 0.1 * i; }
    const auto sensors = cl::Manifold::points(cl::memory_source(std::move(at), {n, 3}), "twelve sensors");
    s.put_made(sensors);
    std::vector<double> u(static_cast<std::size_t>(n)), w(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) { u[i] = std::sin(0.7 * i + 0.3) + 0.2; w[i] = std::cos(1.3 * i); }
    const auto draws_of = [&](auto value, const char* name) {
      auto draws = std::make_shared<std::vector<std::complex<double>>>(static_cast<std::size_t>(n * D));
      for (std::int64_t i = 0; i < n; ++i) for (std::int64_t d = 0; d < D; ++d) (*draws)[static_cast<std::size_t>(i * D + d)] = value(i, d);
      const void* data = draws->data();
      auto z = cl::Field::made(sensors, cl::memory_source(std::shared_ptr<const void>(draws, data), data, "complex128", {n, D}), name, "complex", "fT");
      s.put_made(z);
      return s.run("cross_spectrum", {{"draws", z->id()}}).arguments["made"]["spectrum"];
    };
    // a pure standing source: one fixed pattern u oscillating in phase, its amplitude and phase free a draw
    const Json standingSpectrum = draws_of([&](std::int64_t i, std::int64_t d) { return std::polar(1.0 + 0.3 * d, 0.9 * d) * u[i]; }, "a standing source");
    const Operation standing = s.run("standing_patterns", {{"spectrum", standingSpectrum}, {"count", 3}});
    CHECK(standing.applied());
    if (standing.applied()) {
      const auto patterns = field_values(s, standing.arguments["made"]["patterns"]);   // [n x 3], row-major
      const auto shares = field_values(s, standing.arguments["made"]["shares"]);
      const auto balance = field_values(s, standing.arguments["made"]["balance"]);
      double dot = 0, norm = 0;
      for (std::int64_t i = 0; i < n; ++i) { dot += patterns[static_cast<std::size_t>(i * 3)] * u[i]; norm += u[i] * u[i]; }
      const double correlation = dot / std::sqrt(norm);
      std::printf("standing_patterns, a standing source: standing share %.12f, pattern 1's share %.12f, its correlation with the planted pattern %.12f\n", balance[0], shares[0], correlation);
      CHECK(patterns.size() == static_cast<std::size_t>(n * 3) && shares.size() == 3 && balance.size() == 2);
      CHECK(std::abs(balance[0] - 1) < 1e-12 && balance[1] < 1e-12 && std::abs(shares[0] - 1) < 1e-12 && std::abs(correlation - 1) < 1e-12);
    } else std::printf("  %s\n", standing.result.c_str());
    // a turning source: u then w a quarter cycle later (z = u - i w); its energies are read against the dense C
    const Json turningSpectrum = draws_of([&](std::int64_t i, std::int64_t d) { return std::polar(1.0 + 0.3 * d, 0.9 * d) * std::complex<double>(u[i], -w[i]); }, "a turning source");
    const Operation turning = s.run("standing_patterns", {{"spectrum", turningSpectrum}, {"count", 2}});
    CHECK(turning.applied());
    if (turning.applied()) {
      const auto energies = field_values(s, turning.arguments["made"]["energies"]);
      const auto balance = field_values(s, turning.arguments["made"]["balance"]);
      double a = 0, re = 0, im = 0;
      for (std::int64_t d = 0; d < D; ++d) a += std::norm(std::polar(1.0 + 0.3 * d, 0.9 * d));
      for (std::int64_t i = 0; i < n; ++i) for (std::int64_t j = 0; j < n; ++j) if (i != j) {
        const std::complex<double> c = a * std::complex<double>(u[i], -w[i]) * std::conj(std::complex<double>(u[j], -w[j]));
        re += c.real() * c.real(); im += c.imag() * c.imag();
      }
      std::printf("standing_patterns, a turning source: energies %.10g %.10g (expected %.10g %.10g), shares %.6f %.6f\n", energies[0], energies[1], re, im, balance[0], balance[1]);
      CHECK(std::abs(energies[0] - re) < 1e-10 * re && std::abs(energies[1] - im) < 1e-10 * im && std::abs(balance[0] + balance[1] - 1) < 1e-12);
    } else std::printf("  %s\n", turning.result.c_str());
    CHECK(refused(s, "standing_patterns", {{"spectrum", standingSpectrum}}, "`count`"));
    CHECK(refused(s, "standing_patterns", {{"spectrum", standingSpectrum}, {"count", 13}}, "at most"));
  }

  // ── the event-resolved standing and travelling split: cross_spectrum_band's `events` (each event's C_e the sum of its chunks' stored draws), read by standing_patterns ──
  // Two bursts of one dipole pattern turning one way (u cos + w sin, at 2 s) and then the other (u cos - w sin, at 6 s), 16 Hz at 128 Hz, chunks of 1 s; the events the spans
  // [1, 3) and [5, 7) s by the chunks' centres (chunks 1, 2 and 5, 6). PREDICTION: C_2 = conj(C_1) (the second burst is the first shifted by a whole number of cycles and chunks,
  // its sine reversed), so each event has the turning source's shares (from u and w alone), the summed travelling energy is twice one event's, and the net (of C_1 + C_2) is 0.
  {
    const std::int64_t n = 12, T = 1024;
    const double rate = 128, f = 16;
    std::vector<double> at(static_cast<std::size_t>(n * 3)), u(static_cast<std::size_t>(n)), w(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
      at[3 * i] = std::cos(0.5 * i); at[3 * i + 1] = std::sin(0.5 * i); at[3 * i + 2] = 0.1 * i;
      u[i] = std::sin(0.7 * i + 0.3) + 0.2; w[i] = std::cos(1.3 * i);
    }
    const auto sensors = cl::Manifold::points(cl::memory_source(std::move(at), {n, 3}), "twelve sensors (events)");
    const auto time = cl::Manifold::line(T, 1.0 / rate, "s", 0.0, "time (events)", "time");
    s.put_made(sensors); s.put_made(time);
    std::vector<double> values(static_cast<std::size_t>(T * n));   // [T x n], the sensors fastest
    for (std::int64_t t = 0; t < T; ++t) {
      const double x = t / rate, c = std::cos(2 * M_PI * f * x), sn = std::sin(2 * M_PI * f * x);
      const double one = std::exp(-(x - 2) * (x - 2) / 0.125), two = std::exp(-(x - 6) * (x - 6) / 0.125);
      for (std::int64_t i = 0; i < n; ++i) values[static_cast<std::size_t>(t * n + i)] = one * (c * u[i] + sn * w[i]) + two * (c * u[i] - sn * w[i]);
    }
    const auto recording = cl::Field::made(cl::product({sensors, time}), cl::memory_source(std::move(values), {T * n}), "a reversing dipole", "scalar", "fT");
    s.put_made(recording);
    const Operation spec = s.run("recording_spectrum", {{"field", recording->id()}, {"samples_a_chunk", 128}, {"overlap_samples", 64}, {"transform_samples", 256}});
    CHECK(spec.applied());
    const auto events = cl::Selection::spans(time, cl::memory_source(std::vector<double>{1, 3, 5, 7}, {2, 2}), {}, "two bursts");
    s.put_made(events);
    const Json band = {{"spectrum", spec.arguments["made"]["spectrum"]}, {"shape", "morlet_band"}, {"parameters", {{"lo", 12}, {"hi", 20}}}};
    const auto with = [](Json j, const Json& extra) { j.update(extra); return j; };
    Json byEvents = band;
    byEvents["events"] = events->id();
    byEvents["event_chunks"] = "centre";
    const Operation banded = s.run("cross_spectrum_band", byEvents);
    CHECK(banded.applied());
    CHECK(refused(s, "cross_spectrum_band", with(band, {{"events", events->id()}}), "no default"));
    if (banded.applied()) {
      const Operation split = s.run("standing_patterns", {{"spectrum", banded.arguments["made"]["band"]}, {"count", 2}});
      CHECK(split.applied());
      if (split.applied()) {
        const auto member = field_values(s, split.arguments["made"]["event_balance"]);         // [2 x 2] (standing, travelling) a member
        const auto energies = field_values(s, split.arguments["made"]["event_energies"]);
        const auto sums = field_values(s, split.arguments["made"]["travelling_energies"]);    // summed, net
        const auto whole = field_values(s, split.arguments["made"]["balance"]);
        double re = 0, im = 0;
        for (std::int64_t i = 0; i < n; ++i) for (std::int64_t j = 0; j < n; ++j) if (i != j) {
          const std::complex<double> c = std::complex<double>(u[i], -w[i]) * std::conj(std::complex<double>(u[j], -w[j]));
          re += c.real() * c.real(); im += c.imag() * c.imag();
        }
        std::printf("event-resolved split: event shares (standing, travelling) %.6f %.6f | %.6f %.6f (predicted from u and w: %.6f %.6f); travelling energy summed %.6g, net %.6g "
                    "(net / summed %.2e, one event's %.6g); the events' sum: standing %.6f, travelling %.2e\n", member[0], member[1], member[2], member[3], re / (re + im), im / (re + im),
                    sums[0], sums[1], sums[1] / sums[0], energies[1], whole[0], whole[1]);
        CHECK(member.size() == 4 && sums.size() == 2);
        CHECK(std::abs(member[1] - im / (re + im)) < 1e-3 && std::abs(member[3] - im / (re + im)) < 1e-3);
        CHECK(std::abs(sums[0] - 2 * energies[1]) < 1e-3 * sums[0] && std::abs(energies[1] - energies[3]) < 1e-4 * energies[1]);
        CHECK(sums[1] < 1e-6 * sums[0] && whole[0] > 1 - 1e-6);
      } else std::printf("  %s\n", split.result.c_str());
    } else std::printf("  %s\n", banded.result.c_str());
    // the whole run (no events) keeps one member: summed = net
    const Operation all = s.run("cross_spectrum_band", band);
    if (all.applied()) {
      const Operation split = s.run("standing_patterns", {{"spectrum", all.arguments["made"]["band"]}, {"count", 2}});
      CHECK(split.applied());
      if (split.applied()) {
        const auto sums = field_values(s, split.arguments["made"]["travelling_energies"]);
        CHECK(std::abs(sums[0] - sums[1]) < 1e-12 * std::max(sums[0], 1e-300));
      }
    }
    const auto empty = cl::Selection::spans(time, cl::memory_source(std::vector<double>{3.2, 3.4}, {1, 2}), {}, "a short span");
    s.put_made(empty);
    CHECK(refused(s, "cross_spectrum_band", with(band, {{"events", empty->id()}, {"event_chunks", "centre"}}), "holds no chunk"));
  }

  // ── events at the band's own time cells (cross_spectrum_band with `coefficients`, #484): two short bursts of one dipole pattern, turning one way at 2.25 s and the other at
  // 2.75 s, inside ONE chunk of 1 s (16 Hz at 128 Hz). By chunks the events [2, 2.5) and [2.5, 3) cannot be separated (the first holds no chunk's centre); on the analysis's grid
  // (decimation 2: a cell every 1/64 s) each event is the sum of its 32 cells. PREDICTION: z(tau) = A(tau) (u - i w) e^{i omega tau} in the first burst and its conjugate pattern in the
  // second, so each event has the turning source's travelling share (from u and w alone), the summed travelling energy is twice one event's and the net is near 0 (the bursts are
  // placed symmetrically about the boundary, a whole number of cycles apart).
  {
    const std::int64_t n = 12, T = 1024;
    const double rate = 128, f = 16;
    std::vector<double> at(static_cast<std::size_t>(n * 3)), u(static_cast<std::size_t>(n)), w(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
      at[3 * i] = std::cos(0.5 * i); at[3 * i + 1] = std::sin(0.5 * i); at[3 * i + 2] = 0.1 * i;
      u[i] = std::sin(0.7 * i + 0.3) + 0.2; w[i] = std::cos(1.3 * i);
    }
    const auto sensors = cl::Manifold::points(cl::memory_source(std::move(at), {n, 3}), "twelve sensors (cell events)");
    const auto time = cl::Manifold::line(T, 1.0 / rate, "s", 0.0, "time (cell events)", "time");
    s.put_made(sensors); s.put_made(time);
    std::vector<double> values(static_cast<std::size_t>(T * n));
    for (std::int64_t t = 0; t < T; ++t) {
      const double x = t / rate, c = std::cos(2 * M_PI * f * x), sn = std::sin(2 * M_PI * f * x);
      const double one = std::exp(-(x - 2.25) * (x - 2.25) / 0.005), two = std::exp(-(x - 2.75) * (x - 2.75) / 0.005);
      for (std::int64_t i = 0; i < n; ++i) values[static_cast<std::size_t>(t * n + i)] = one * (c * u[i] + sn * w[i]) + two * (c * u[i] - sn * w[i]);
    }
    const auto recording = cl::Field::made(cl::product({sensors, time}), cl::memory_source(std::move(values), {T * n}), "two short reversing bursts", "scalar", "fT");
    s.put_made(recording);
    const Operation spec = s.run("recording_spectrum", {{"field", recording->id()}, {"samples_a_chunk", 128}, {"overlap_samples", 64}, {"transform_samples", 256}});
    CHECK(spec.applied());
    const auto events = cl::Selection::spans(time, cl::memory_source(std::vector<double>{2, 2.5, 2.5, 3}, {2, 2}), {}, "two short bursts");
    s.put_made(events);
    // by chunks: the first event holds no chunk
    CHECK(refused(s, "cross_spectrum_band", {{"spectrum", spec.arguments["made"]["spectrum"]}, {"shape", "morlet_band"}, {"parameters", {{"lo", 12}, {"hi", 20}}},
                                             {"events", events->id()}, {"event_chunks", "centre"}}, "holds no chunk"));
    const Operation analysis = s.run("filterbank_analysis", {{"spectrum", spec.arguments["made"]["spectrum"]}, {"bands", Json::array({Json::array({12, 20})})}, {"shape", "morlet"}, {"decimation", 2}});
    CHECK(analysis.applied());
    if (analysis.applied()) {
      const std::string coefficients = analysis.arguments["made"]["coefficients"];
      const Operation banded = s.run("cross_spectrum_band", {{"coefficients", coefficients}, {"member", 0}, {"events", events->id()}});
      CHECK(banded.applied());
      if (banded.applied()) {
        {   // the held cross-spectra read as values: Hermitian per event, and a region across a column and an event's edge equal to the same cells of the whole read
          const auto values = std::dynamic_pointer_cast<cl::Field>(s.object(banded.arguments["made"]["band"]))->array("values");
          const auto all = values_of<std::complex<double>>(*values);
          CHECK(static_cast<std::int64_t>(all.size()) == 2 * n * n);
          double asymmetry = 0, scale = 0;
          for (std::int64_t e = 0; e < 2; ++e) for (std::int64_t x = 0; x < n; ++x) for (std::int64_t y = 0; y < n; ++y) {
            asymmetry = std::max(asymmetry, std::abs(all[e * n * n + x + n * y] - std::conj(all[e * n * n + y + n * x])));
            scale = std::max(scale, std::abs(all[e * n * n + x + n * y]));
          }
          CHECK(scale > 0 && asymmetry <= 1e-12 * scale);
          const std::int64_t from = n * n - n - 3, to = n * n + n + 2;   // the first event's last column but three cells, the second event's first column and two cells
          const auto bytes = values->read({from}, {to});
          std::vector<std::complex<double>> region(static_cast<std::size_t>(to - from));
          std::memcpy(region.data(), bytes.data(), bytes.size());
          bool same = bytes.size() == 16 * region.size();
          for (std::int64_t k = from; k < to && same; ++k) same = std::abs(region[static_cast<std::size_t>(k - from)] - all[static_cast<std::size_t>(k)]) <= 1e-14 * scale;
          CHECK(same);
        }
        const Operation split = s.run("standing_patterns", {{"spectrum", banded.arguments["made"]["band"]}, {"count", 2}});
        CHECK(split.applied());
        if (split.applied()) {
          const auto member = field_values(s, split.arguments["made"]["event_balance"]);
          const auto energies = field_values(s, split.arguments["made"]["event_energies"]);
          const auto sums = field_values(s, split.arguments["made"]["travelling_energies"]);
          double re = 0, im = 0;
          for (std::int64_t i = 0; i < n; ++i) for (std::int64_t j = 0; j < n; ++j) if (i != j) {
            const std::complex<double> c = std::complex<double>(u[i], -w[i]) * std::conj(std::complex<double>(u[j], -w[j]));
            re += c.real() * c.real(); im += c.imag() * c.imag();
          }
          std::printf("events at the band's time cells (one chunk holds both): travelling shares %.6f | %.6f (predicted %.6f); travelling energy summed %.6g, net %.6g (net / summed %.2e)\n",
                      member[1], member[3], im / (re + im), sums[0], sums[1], sums[1] / sums[0]);
          CHECK(member.size() == 4 && sums.size() == 2);
          CHECK(std::abs(member[1] - im / (re + im)) < 1e-2 && std::abs(member[3] - im / (re + im)) < 1e-2);
          CHECK(std::abs(sums[0] - 2 * energies[1]) < 1e-2 * sums[0] && sums[1] < 1e-2 * sums[0]);
        } else std::printf("  %s\n", split.result.c_str());
      } else std::printf("  %s\n", banded.result.c_str());
      CHECK(refused(s, "cross_spectrum_band", {{"coefficients", coefficients}, {"events", events->id()}}, "`member`"));
      CHECK(refused(s, "cross_spectrum_band", {{"coefficients", coefficients}, {"member", 0}, {"events", events->id()}, {"event_chunks", "centre"}}, "not read"));
      CHECK(refused(s, "cross_spectrum_band", {{"coefficients", coefficients}, {"member", 1}}, "outside"));
      const auto between = cl::Selection::spans(time, cl::memory_source(std::vector<double>{2.501, 2.51}, {1, 2}), {}, "between two cells");
      s.put_made(between);
      CHECK(refused(s, "cross_spectrum_band", {{"coefficients", coefficients}, {"member", 0}, {"events", between->id()}}, "holds no time cell"));
    } else std::printf("  %s\n", analysis.result.c_str());
  }

  std::printf(failures ? "FAILED: %d\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
