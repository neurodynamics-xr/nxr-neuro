// THE RUNTIME MAKES (session/src/makes_runtime.h): eigenmode_gain (L-F02 through the stored eigenmodes L-B05), noise_field and delta_field (L-C04). Synthetic only: an octahedron subdivided twice
// onto the sphere, solved with every mode (the complete basis), and a 101 x 101 lattice for the statistics of the noise.
//   eigenmode_gain  heat at t = 0 returns the field; the resolvent 1/(1 + t lambda) equals the implicit step (M + t L) y = M f solved on the same triangulation (the cell form: independent of the modes);
//                   the mass-weighted total is kept (the constant's gain is 1); the atom of a delta is mass-symmetric; a shape of mu, a complex shape, an unknown one are refused with the reason
//   noise_field     the same seed the same values; another seed others; normal and uniform have their stated mean, spread and bounds; one value a cell of rank 0, 1 and 2
//   delta_field     the amplitude at the cell, 0 elsewhere; a cell outside is refused
//   band_analytic   a 10 Hz sinusoid of amplitude 2: |coefficients| is 2 in the band holding it and near 0 in a band far from it, its phase turns at 10 Hz; every channel of a recording
//                   as the channel alone; a band at the Nyquist frequency, a line not in seconds and a channel outside are refused
//   ids             derived from the inputs and the options: a repeat is held, the same in another copy
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <map>

#include <Eigen/Sparse>

#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"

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

  // ── band_analytic ──
  {
    const std::int64_t T = 1000, C = 2;
    const double rate = 250, pi = 3.141592653589793;
    const auto line = cl::Manifold::line(T, 1 / rate, "s", 0, "time", "time");
    std::vector<double> pos{0, 0, 0, 1, 0, 0};
    const auto sensors = cl::Manifold::points(cl::memory_source(pos, {C, 3}), "two sensors");
    const auto product = cl::product({sensors, line});
    std::vector<double> one(T), both(T * C);
    for (std::int64_t t = 0; t < T; ++t) {
      one[t] = 2 * std::cos(2 * pi * 10 * t / rate);
      both[t * C] = one[t];
      both[t * C + 1] = std::sin(2 * pi * 40 * t / rate);
    }
    const auto signal = cl::Field::made(line, cl::memory_source(one, {T}), "ten hertz", "scalar", "V");
    const auto recording = cl::Field::made(product, cl::memory_source(both, {T * C}), "recording", "scalar", "V");
    for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{line, sensors, product, signal, recording}) s.put_made(o);
    const Json bands = Json::array({Json::array({8.0, 12.0}), Json::array({30.0, 50.0})});
    const Operation a = s.run("band_analytic", {{"field", signal->id()}, {"bands", bands}, {"shape", "morlet"}});
    CHECK(a.applied());
    if (a.applied()) {
      const auto z = values_of<std::complex<double>>(*std::dynamic_pointer_cast<cl::Field>(s.object(a.arguments["made"]["coefficients"]))->array("values"));
      CHECK(static_cast<std::int64_t>(z.size()) == T * 2);
      const std::int64_t mid = T / 2;
      CHECK(std::abs(std::abs(z[mid * 2]) - 2) < 0.05 && std::abs(z[mid * 2 + 1]) < 0.05);
      const double turn = std::arg(z[(mid + 1) * 2] / z[mid * 2]);   // the phase a sample: 2 pi 10 / rate
      CHECK(std::abs(turn - 2 * pi * 10 / rate) < 1e-3);
      const auto envelope = field_values(s, a.arguments["made"]["envelope"]);
      CHECK(envelope.size() == z.size() && std::abs(envelope[mid * 2] - std::abs(z[mid * 2])) < 1e-12);
      const auto bands_manifold = std::dynamic_pointer_cast<cl::Manifold>(s.object(a.arguments["made"]["bands"]));
      CHECK(bands_manifold && bands_manifold->property("n_vertices") == Json(2));
    }
    const Operation all = s.run("band_analytic", {{"field", recording->id()}, {"bands", bands}, {"shape", "morlet"}});
    const Operation first = s.run("band_analytic", {{"field", recording->id()}, {"bands", bands}, {"shape", "morlet"}, {"channel", 0}});
    CHECK(all.applied() && first.applied());
    if (all.applied() && first.applied()) {
      const auto za = values_of<std::complex<double>>(*std::dynamic_pointer_cast<cl::Field>(s.object(all.arguments["made"]["coefficients"]))->array("values"));
      const auto z0 = values_of<std::complex<double>>(*std::dynamic_pointer_cast<cl::Field>(s.object(first.arguments["made"]["coefficients"]))->array("values"));
      CHECK(static_cast<std::int64_t>(za.size()) == T * C * 2 && static_cast<std::int64_t>(z0.size()) == T * 2);
      double largest = 0;
      for (std::int64_t t = 0; t < T; ++t) for (int b = 0; b < 2; ++b) largest = std::max(largest, std::abs(za[(t * C) * 2 + b] - z0[t * 2 + b]));
      CHECK(largest < 1e-12);
      CHECK(std::abs(std::abs(za[((T / 2) * C + 1) * 2 + 1]) - 1) < 0.05);   // the second channel's 40 Hz in the second band
    }
    const auto ms = cl::Manifold::line(T, 1, "ms", 0, "time ms", "time");
    s.put_made(ms);
    const auto in_ms = cl::Field::made(ms, cl::memory_source(one, {T}), "in ms", "scalar", "V");
    s.put_made(in_ms);
    CHECK(refused(s, "band_analytic", {{"field", in_ms->id()}, {"bands", bands}, {"shape", "morlet"}}, "not seconds"));
    CHECK(refused(s, "band_analytic", {{"field", signal->id()}, {"bands", Json::array({Json::array({100.0, 130.0})})}, {"shape", "morlet"}}, "Nyquist"));
    CHECK(refused(s, "band_analytic", {{"field", recording->id()}, {"bands", bands}, {"shape", "morlet"}, {"channel", 2}}, "outside"));
    CHECK(refused(s, "band_analytic", {{"field", signal->id()}, {"bands", bands}}, "`shape`"));
  }

  std::printf(failures ? "FAILED: %d\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
