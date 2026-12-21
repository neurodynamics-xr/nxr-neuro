// THE MAKES OF THE SPACE-TIME VIEWS (session/src/makes_views.h; L-DR01, L-M14, L-P04). Synthetic only.
//   restrict_to_path  a plane wave on a flat patch of 21 x 9 vertices: along the row it travels on, the restricted field is the wave sampled along the path, and its measured speed
//                     equals the wave's (omega / k) for the real wave and for the phase of the complex one; along a path at an angle the speed is omega / (k . u); a wave travelling
//                     backwards gives the speed's negative; a standing wave is refused no speed (it has one of 0 by symmetry: not tested), a field that does not vary is refused
//   seed_row          draws whose vertices lead by a known lag: coherence 1 everywhere and the lag the known one, from the draws (the adapter) and from a field on M x M
//   edge_vectors      the sharp of the wave's phase advance along every edge is the wave vector (kx, ky) at every vertex
//   log_map           the local chart about the patch's middle vertex: the make returns geometry::logMap's (r, theta) as (r cos theta, r sin theta), and on a flat patch
//                     its radius is near the Euclidean distance (the vector heat method on this coarse, one-diagonal grid: within 25 percent two steps out)
//   refusals          a part missing on a complex field, a path of one vertex, a field not on a surface x line, `draws` and `spectrum` both
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>

#include "nxr/geometry/charts.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using Json = nxr::io::Json;
using namespace nxr::session;
using cd = std::complex<double>;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
const std::int64_t NX = 21, NY = 9, NT = 64;
const double DT = 0.01;                       // s
const double OMEGA = 2 * M_PI * 5.0;           // rad/s
const double KX = 2 * M_PI / 16.0, KY = 2 * M_PI / 24.0;   // rad per unit: 16 and 24 vertices a wavelength, so the patch's linear read between vertices is within a percent of the wave

std::vector<double> reals(const std::shared_ptr<cl::Field>& f) {
  const auto b = f->array("values")->read();
  std::vector<double> v(b.size() / sizeof(double));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
std::shared_ptr<cl::Field> field_in(Session& s, const Json& made, const char* role) { return std::dynamic_pointer_cast<cl::Field>(s.object(made[role].get<std::string>())); }
std::shared_ptr<const cl::ArraySource> complex_source(std::vector<cd> values, std::vector<std::int64_t> shape) {
  auto buffer = std::make_shared<std::vector<cd>>(std::move(values));
  const void* data = buffer->data();
  return cl::memory_source(std::shared_ptr<const void>(buffer, data), data, "complex128", std::move(shape));
}
}  // namespace

int main() {
  const std::int64_t n = NX * NY;
  std::vector<double> positions;
  for (std::int64_t y = 0; y < NY; ++y)
    for (std::int64_t x = 0; x < NX; ++x) positions.insert(positions.end(), {double(x), double(y), 0.0});
  std::vector<std::int32_t> faces;
  const auto at = [&](std::int64_t x, std::int64_t y) { return static_cast<std::int32_t>(y * NX + x); };
  for (std::int64_t y = 0; y + 1 < NY; ++y)
    for (std::int64_t x = 0; x + 1 < NX; ++x) faces.insert(faces.end(), {at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y), at(x + 1, y + 1), at(x, y + 1)});
  const std::int64_t nF = static_cast<std::int64_t>(faces.size() / 3);
  std::vector<std::int32_t> edges;
  for (std::int64_t y = 0; y < NY; ++y)
    for (std::int64_t x = 0; x < NX; ++x) {
      if (x + 1 < NX) edges.insert(edges.end(), {at(x, y), at(x + 1, y)});
      if (y + 1 < NY) edges.insert(edges.end(), {at(x, y), at(x, y + 1)});
      if (x + 1 < NX && y + 1 < NY) edges.insert(edges.end(), {at(x, y), at(x + 1, y + 1)});
    }
  const std::int64_t nE = static_cast<std::int64_t>(edges.size() / 2);
  const Json frame = {{"name", "patch"}, {"unit", "mm"}};
  const auto patch = cl::Manifold::surface(cl::memory_source(std::vector<double>(positions), {n, 3}), cl::memory_source(std::vector<std::int32_t>(faces), {nF, 3}), "patch", nullptr, Json(), frame, "",
                                           cl::memory_source(std::vector<std::int32_t>(edges), {nE, 2}));
  const auto time = cl::Manifold::line(NT, DT, "s", 0, "time", "time");
  const auto on_time = cl::product({patch, time});

  const auto wave = [&](double sign, bool complex_valued, double ky) {   // cos or exp of (kx x + ky y - sign omega t)
    std::vector<cd> z(static_cast<std::size_t>(n * NT));
    for (std::int64_t t = 0; t < NT; ++t)
      for (std::int64_t v = 0; v < n; ++v) {
        const double phase = KX * positions[3 * v] + ky * positions[3 * v + 1] - sign * OMEGA * t * DT;
        z[static_cast<std::size_t>(v + n * t)] = complex_valued ? std::exp(cd(0, phase)) : cd(std::cos(phase), 0);
      }
    return z;
  };
  const auto real_of = [](const std::vector<cd>& z) { std::vector<double> r(z.size()); for (std::size_t k = 0; k < z.size(); ++k) r[k] = z[k].real(); return r; };

  Session session;
  session.put_made(patch);
  session.put_made(time);
  session.put_made(on_time);
  const auto forward = cl::Field::made(on_time, cl::memory_source(real_of(wave(1, false, 0)), {n * NT}), "forward", "scalar", "a.u.");
  const auto backward = cl::Field::made(on_time, cl::memory_source(real_of(wave(-1, false, 0)), {n * NT}), "backward", "scalar", "a.u.");
  const auto phasor = cl::Field::made(on_time, complex_source(wave(1, true, 0), {n * NT}), "phasor", "complex", "a.u.");
  const auto oblique = cl::Field::made(on_time, cl::memory_source(real_of(wave(1, false, KY)), {n * NT}), "oblique", "scalar", "a.u.");
  const auto flat = cl::Field::made(on_time, cl::memory_source(std::vector<double>(static_cast<std::size_t>(n * NT), 1.0), {n * NT}), "flat", "scalar", "a.u.");
  for (const auto& f : {forward, backward, phasor, oblique, flat}) session.put_made(f);

  const std::int64_t row = 4;
  const double expected = OMEGA / KX;   // mm/s along x (80)
  const auto run = [&](const std::shared_ptr<cl::Field>& f, std::int64_t from, std::int64_t to, const char* part) {
    Json args = {{"field", f->id()}, {"from", from}, {"to", to}, {"spacing", 0.5}};
    if (part) args["part"] = part;
    return session.run("restrict_to_path", args);
  };
  const auto speed_of = [&](const Operation& op) { return reals(field_in(session, op.arguments["made"], "speed"))[0]; };

  // the wave along the row it travels on
  const Operation along = run(forward, at(0, row), at(NX - 1, row), nullptr);
  CHECK(along.applied());
  if (!along.applied()) { std::printf("  %s\n", along.result.c_str()); return 1; }
  {
    const auto restricted = field_in(session, along.arguments["made"], "restricted");
    const auto arclength = reals(field_in(session, along.arguments["made"], "arclength"));
    const std::int64_t N = static_cast<std::int64_t>(arclength.size());
    const auto values = reals(restricted);
    CHECK(N == 2 * (NX - 1) + 1 && values.size() == static_cast<std::size_t>(N * NT));
    CHECK(std::abs(arclength.back() - (NX - 1)) < 1e-9);
    double worst = 0;
    for (std::int64_t t = 0; t < NT; ++t)
      for (std::int64_t i = 0; i < N; ++i) worst = std::max(worst, std::abs(values[static_cast<std::size_t>(i + N * t)] - std::cos(KX * arclength[static_cast<std::size_t>(i)] - OMEGA * t * DT)));
    const double v = speed_of(along);
    std::printf("  forward wave: restriction differs from the wave by %.2e, speed %.4f (wave %.4f mm/s)\n", worst, v, expected);
    CHECK(worst < 0.02);   // the field is linear between vertices: a wavelength of 16 steps is read within 2 percent of the wave
    CHECK(std::abs(v - expected) < 0.02 * expected);
    const auto unit = field_in(session, along.arguments["made"], "speed")->property("unit");
    CHECK(unit == "mm/s");
  }
  // the same wave backwards, the same path reversed, a phasor's phase
  {
    const double v = speed_of(run(backward, at(0, row), at(NX - 1, row), nullptr));
    const double reversed = speed_of(run(forward, at(NX - 1, row), at(0, row), nullptr));
    const Operation phased = run(phasor, at(0, row), at(NX - 1, row), "phase");
    CHECK(phased.applied());
    const double vp = phased.applied() ? speed_of(phased) : 0;
    std::printf("  backward %.4f, reversed path %.4f, phase of the phasor %.4f (expected %.4f, %.4f, %.4f)\n", v, reversed, vp, -expected, -expected, expected);
    CHECK(std::abs(v + expected) < 0.02 * expected && std::abs(reversed + expected) < 0.02 * expected && std::abs(vp - expected) < 0.02 * expected);
  }
  // a path at an angle: from (2, 1) to (14, 7): the unit vector u = (12, 6)/|.|; the speed is omega / (k . u)
  {
    const double ux = 12 / std::hypot(12.0, 6.0), uy = 6 / std::hypot(12.0, 6.0);
    const double want = OMEGA / (KX * ux + KY * uy);
    const double v = speed_of(run(oblique, at(2, 1), at(14, 7), nullptr));
    std::printf("  oblique path: speed %.4f (omega / (k . u) = %.4f)\n", v, want);
    CHECK(std::abs(v - want) < 0.03 * want);
  }
  // refusals
  CHECK(!run(phasor, at(0, row), at(NX - 1, row), nullptr).applied());      // a complex field with no part
  CHECK(!run(forward, at(3, 3), at(3, 3), nullptr).applied());              // one vertex
  CHECK(!run(flat, at(0, row), at(NX - 1, row), nullptr).applied());        // does not vary
  CHECK(!run(forward, at(0, row), at(NX - 1, row), "real").applied());      // a part on a real field
  CHECK(!session.run("restrict_to_path", {{"field", time->id()}, {"from", 0}, {"to", 1}, {"spacing", 0.5}}).applied());
  // the same inputs make the same objects
  CHECK(run(forward, at(0, row), at(NX - 1, row), nullptr).arguments["made"] == along.arguments["made"]);

  // the seed's row: every vertex leads by a lag proportional to x (a known delay map), three draws of unequal amplitude
  const double f = 8.0;                     // Hz
  const auto lag_of = [&](std::int64_t v) { return 0.003 * (positions[3 * v] - 5.0) + 0.001 * positions[3 * v + 1]; };   // s (inside +-1/(2f) = 62.5 ms: the lag is wrapped), relative to the seed at x = 5, y = 0 (vertex 5)
  const std::int64_t D = 3, seed = 5;
  std::vector<cd> draws(static_cast<std::size_t>(n * D));
  for (std::int64_t v = 0; v < n; ++v)
    for (std::int64_t d = 0; d < D; ++d) draws[static_cast<std::size_t>(v * D + d)] = (1.0 + 0.5 * d) * std::exp(cd(0, 2 * M_PI * f * lag_of(v) + 0.7 * d));
  const auto dfield = cl::Field::made(patch, complex_source(draws, {n, D}), "draws", "complex", "a.u.");
  session.put_made(dfield);
  const Operation row_op = session.run("seed_row", {{"draws", dfield->id()}, {"seed", seed}, {"frequency", f}});
  CHECK(row_op.applied());
  if (!row_op.applied()) { std::printf("  %s\n", row_op.result.c_str()); return 1; }
  {
    const auto coherence = reals(field_in(session, row_op.arguments["made"], "coherence"));
    const auto lag = reals(field_in(session, row_op.arguments["made"], "lag"));
    const auto power = reals(field_in(session, row_op.arguments["made"], "power"));
    double worst_lag = 0, worst_coherence = 0;
    for (std::int64_t v = 0; v < n; ++v) {
      worst_lag = std::max(worst_lag, std::abs(lag[static_cast<std::size_t>(v)] - lag_of(v)));
      worst_coherence = std::max(worst_coherence, std::abs(coherence[static_cast<std::size_t>(v)] - 1.0));
    }
    std::printf("  seed row from draws: lag differs from the known by %.2e s, coherence from 1 by %.2e, power at the seed %.4f\n", worst_lag, worst_coherence, power[seed]);
    CHECK(worst_lag < 1e-9 && worst_coherence < 1e-9 && std::abs(power[seed] - (1 + 2.25 + 4)) < 1e-9);
    CHECK(field_in(session, row_op.arguments["made"], "lag")->property("unit") == "s");
  }
  // refusals
  CHECK(!session.run("seed_row", {{"draws", dfield->id()}, {"seed", seed}}).applied());                              // no frequency
  CHECK(!session.run("seed_row", {{"draws", dfield->id()}, {"seed", n}, {"frequency", f}}).applied());               // a seed outside
  CHECK(!session.run("seed_row", {{"draws", dfield->id()}, {"spectrum", dfield->id()}, {"seed", seed}, {"frequency", f}}).applied());   // both
  // a field on M x M read by region gives the same row
  {
    class Dense : public cl::ArraySource {
     public:
      Dense(std::vector<cd> v, std::int64_t n) : v_(std::move(v)), n_(n) {}
      std::vector<std::int64_t> shape() const override { return {n_ * n_}; }
      std::string dtype() const override { return "complex128"; }
      std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
        std::vector<std::uint8_t> out(static_cast<std::size_t>(16 * (stop[0] - start[0])));
        std::memcpy(out.data(), v_.data() + start[0], out.size());
        return out;
      }
      bool in_memory() const override { return false; }
     private:
      std::vector<cd> v_;
      std::int64_t n_;
    };
    std::vector<cd> dense(static_cast<std::size_t>(n * n));
    for (std::int64_t x = 0; x < n; ++x)
      for (std::int64_t y = 0; y < n; ++y)
        for (std::int64_t d = 0; d < D; ++d) dense[static_cast<std::size_t>(x + n * y)] += draws[static_cast<std::size_t>(x * D + d)] * std::conj(draws[static_cast<std::size_t>(y * D + d)]);
    const auto both = cl::product({patch, patch});
    const auto spectrum = cl::Field::made(both, std::make_shared<Dense>(dense, n), "spectrum", "complex", "a.u.");
    session.put_made(both);
    session.put_made(spectrum);
    const Operation from_spectrum = session.run("seed_row", {{"spectrum", spectrum->id()}, {"seed", seed}, {"frequency", f}});
    CHECK(from_spectrum.applied());
    if (from_spectrum.applied()) {
      const auto lag = reals(field_in(session, from_spectrum.arguments["made"], "lag"));
      double worst = 0;
      for (std::int64_t v = 0; v < n; ++v) worst = std::max(worst, std::abs(lag[static_cast<std::size_t>(v)] - lag_of(v)));
      std::printf("  seed row from a field on M x M: lag differs from the known by %.2e s\n", worst);
      CHECK(worst < 1e-9);
    } else std::printf("  %s\n", from_spectrum.result.c_str());
  }
  // the sharp of the phase advance of a wave with wave vector (kx, ky): w_e = k . (tip - tail) on every edge gives k at every vertex (a patch of equilateral-ish right triangles: exact for a linear phase)
  {
    std::vector<double> w(static_cast<std::size_t>(nE));
    for (std::int64_t e = 0; e < nE; ++e) {
      const auto tail = edges[static_cast<std::size_t>(2 * e)], tip = edges[static_cast<std::size_t>(2 * e + 1)];
      w[static_cast<std::size_t>(e)] = KX * (positions[3 * tip] - positions[3 * tail]) + KY * (positions[3 * tip + 1] - positions[3 * tail + 1]);
    }
    const auto current = cl::Field::made(patch, cl::memory_source(std::move(w), {nE}), "current", "scalar", "a.u.", "", 1);
    session.put_made(current);
    const Operation sharp = session.run("edge_vectors", {{"current", current->id()}});
    CHECK(sharp.applied());
    if (sharp.applied()) {
      const auto v = reals(field_in(session, sharp.arguments["made"], "vectors"));
      double worst = 0;
      for (std::int64_t k = 0; k < n; ++k) worst = std::max({worst, std::abs(v[3 * k] - KX), std::abs(v[3 * k + 1] - KY), std::abs(v[3 * k + 2])});
      std::printf("  sharp of a linear phase: the vectors differ from the wave vector by %.2e\n", worst);
      CHECK(worst < 1e-9);
    } else std::printf("  %s\n", sharp.result.c_str());
  }
  {   // log_map (L-M21): flat patch, so the chart is the plane itself up to a rotation about the centre (the vector heat method: a percent near the boundary)
    const std::int64_t centre = at(NX / 2, NY / 2);
    const Operation chart = session.run("log_map", {{"surface", patch->id()}, {"centre", centre}, {"mesh", "embedded"}});
    CHECK(chart.applied());
    if (chart.applied()) {
      const auto uv = reals(field_in(session, chart.arguments["made"], "chart"));
      nxr::geometry::IntrinsicOptions options;
      options.intrinsic = false;
      const nxr::geometry::ChartKit kit(positions.data(), static_cast<int>(n), faces.data(), static_cast<int>(nF), options);
      const nxr::geometry::LogMap polar = nxr::geometry::logMap(kit, static_cast<int>(centre));
      double worst_copy = 0, worst_radius = 0;
      const double cx = positions[3 * centre], cy = positions[3 * centre + 1];
      for (std::int64_t k = 0; k < n; ++k) {
        worst_copy = std::max({worst_copy, std::abs(uv[2 * k] - polar.r[k] * std::cos(polar.theta[k])), std::abs(uv[2 * k + 1] - polar.r[k] * std::sin(polar.theta[k]))});
        const double d = std::hypot(positions[3 * k] - cx, positions[3 * k + 1] - cy);
        if (d < 1.9 || d > 3.5) continue;   // a ring two to three and a half steps out, inside the patch
        worst_radius = std::max(worst_radius, std::abs(std::hypot(uv[2 * k], uv[2 * k + 1]) - d) / d);
      }
      std::printf("  log map: the made chart differs from geometry::logMap by %.2e; on a flat patch two steps out its radius is off by %.3f (relative)\n", worst_copy, worst_radius);
      CHECK(worst_copy < 1e-12);
      CHECK(worst_radius < 0.25);
    } else std::printf("  %s\n", chart.result.c_str());
    CHECK(!session.run("log_map", {{"surface", patch->id()}, {"centre", centre}}).applied());   // `mesh` stated
  }
  std::printf(failures ? "FAILED: %d\n" : "ok\n", failures);
  return failures ? 1 : 0;
}
