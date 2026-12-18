// THE MAKES OF A FIELD ON A PRODUCT M x M (session/src/makes_product.h; L-M40, L-E14, L-M41, L-D12): a cross-spectrum held factored (its draws), the swap of its factors, the
// pullback to the diagonal (the power) and the phase current on the factor's named edges. Synthetic only: a travelling plane wave on a flat patch of 5 x 4 vertices.
//   cross_spectrum   a field on the product of the patch with itself, values [n n], C(x, y) at x + n y; a read of a region equals the dense draws' sum; Hermitian by construction
//   diagonal         the power |z|^2 of each vertex, real
//   phase current    Im C(tip, tail) = sin(k . (tip - tail)) on every named edge: the wave's own phase advance
//   swap             an involution; for the Hermitian spectrum the complex conjugate
//   a general pair   `right_draws` draws make a non-Hermitian field: its diagonal complex, its swap not the conjugate
//   ids              the same inputs make the same objects (held, not made twice)
//   refusals         draws that are not complex, a manifold that names no edges, a spectrum not held factored, `right_draws` on another manifold
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>

#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using Json = nxr::io::Json;
using namespace nxr::session;
using cd = std::complex<double>;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
const std::int64_t NX = 5, NY = 4;
const double kx = 0.7, ky = -0.4;   // the wave's wave vector, radians per unit

std::vector<double> reals(const std::shared_ptr<cl::Field>& f) {
  const auto b = f->array("values")->read();
  std::vector<double> v(b.size() / sizeof(double));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
std::vector<cd> complexes(const std::shared_ptr<cl::Field>& f) {
  const auto b = f->array("values")->read();
  std::vector<cd> v(b.size() / sizeof(cd));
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
  std::vector<std::int32_t> faces, edges;
  const auto at = [&](std::int64_t x, std::int64_t y) { return static_cast<std::int32_t>(y * NX + x); };
  for (std::int64_t y = 0; y + 1 < NY; ++y)
    for (std::int64_t x = 0; x + 1 < NX; ++x) {
      faces.insert(faces.end(), {at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y), at(x + 1, y + 1), at(x, y + 1)});
    }
  for (std::int64_t y = 0; y < NY; ++y)
    for (std::int64_t x = 0; x < NX; ++x) {
      if (x + 1 < NX) edges.insert(edges.end(), {at(x, y), at(x + 1, y)});
      if (y + 1 < NY) edges.insert(edges.end(), {at(x, y), at(x, y + 1)});
      if (x + 1 < NX && y + 1 < NY) edges.insert(edges.end(), {at(x, y), at(x + 1, y + 1)});
    }
  const std::int64_t nE = static_cast<std::int64_t>(edges.size() / 2), nF = static_cast<std::int64_t>(faces.size() / 3);
  const auto patch = cl::Manifold::surface(cl::memory_source(std::vector<double>(positions), {n, 3}), cl::memory_source(std::vector<std::int32_t>(faces), {nF, 3}), "patch", nullptr, Json(), Json(), "",
                                           cl::memory_source(std::vector<std::int32_t>(edges), {nE, 2}));
  const auto bare = cl::Manifold::surface(cl::memory_source(std::vector<double>(positions), {n, 3}), cl::memory_source(std::vector<std::int32_t>(faces), {nF, 3}), "bare patch");
  const std::int64_t D = 3;   // three draws: the wave at three amplitudes and offsets
  std::vector<cd> z(static_cast<std::size_t>(n * D));
  for (std::int64_t v = 0; v < n; ++v)
    for (std::int64_t k = 0; k < D; ++k) {
      const double theta = kx * positions[3 * v] + ky * positions[3 * v + 1];
      z[static_cast<std::size_t>(v * D + k)] = (1.0 + 0.5 * k) * std::exp(cd(0, theta + 0.3 * k));
    }
  const auto draws = cl::Field::made(patch, complex_source(z, {n, D}), "draws", "complex", "a.u.");
  const auto real_draws = cl::Field::made(patch, cl::memory_source(std::vector<double>(static_cast<std::size_t>(n), 1.0), {n}), "real", "scalar", "a.u.");
  Session session;
  session.put_made(patch);
  session.put_made(bare);
  session.put_made(draws);
  session.put_made(real_draws);

  const Operation cross = session.run("cross_spectrum", {{"draws", draws->id()}});
  CHECK(cross.applied());
  if (!cross.applied()) { std::printf("  %s\n", cross.result.c_str()); return 1; }
  const auto spectrum = field_in(session, cross.arguments["made"], "spectrum");
  CHECK(spectrum && spectrum->property("value_type") == "complex");
  const auto product = std::get<std::shared_ptr<cl::Manifold>>(spectrum->relation("manifold"));
  CHECK(product->made_by() && cl::factor(product).size() == 2 && cl::factor(product)[0]->id() == patch->id());
  CHECK(spectrum->array("values")->shape() == std::vector<std::int64_t>({n * n}));
  // a region read equals the sum over the draws; the whole read is Hermitian
  {
    const auto whole = complexes(spectrum);
    double worst = 0, hermitian = 0;
    for (std::int64_t x = 0; x < n; ++x)
      for (std::int64_t y = 0; y < n; ++y) {
        cd expected = 0;
        for (std::int64_t k = 0; k < D; ++k) expected += z[static_cast<std::size_t>(x * D + k)] * std::conj(z[static_cast<std::size_t>(y * D + k)]);
        worst = std::max(worst, std::abs(whole[static_cast<std::size_t>(y * n + x)] - expected));
        hermitian = std::max(hermitian, std::abs(whole[static_cast<std::size_t>(y * n + x)] - std::conj(whole[static_cast<std::size_t>(x * n + y)])));
      }
    const auto bytes = spectrum->array("values")->read({37}, {46});
    cd corner;
    std::memcpy(&corner, bytes.data(), 16);
    std::printf("  cross-spectrum: worst difference from the draws' sum %.2e, Hermitian to %.2e\n", worst, hermitian);
    CHECK(worst < 1e-12 && hermitian < 1e-12);
    CHECK(std::abs(corner - whole[37]) < 1e-12 && bytes.size() == 16 * 9);
  }
  // the same inputs: held, the same ids
  const Operation again = session.run("cross_spectrum", {{"draws", draws->id()}});
  CHECK(again.applied() && again.arguments["made"] == cross.arguments["made"]);

  // the power
  const Operation power = session.run("diagonal_pullback", {{"spectrum", spectrum->id()}});
  CHECK(power.applied());
  if (power.applied()) {
    const auto p = reals(field_in(session, power.arguments["made"], "power"));
    double worst = 0;
    for (std::int64_t v = 0; v < n; ++v) worst = std::max(worst, std::abs(p[static_cast<std::size_t>(v)] - (1.0 + 2.25 + 4.0)));
    CHECK(p.size() == static_cast<std::size_t>(n) && worst < 1e-12);
  }
  // the phase current: Im sum conj(z_tail) z_tip = sum A^2 sin(k . d), the amplitudes' squares summing to 7.25
  const Operation current = session.run("phase_current", {{"spectrum", spectrum->id()}});
  CHECK(current.applied());
  if (current.applied()) {
    const auto j = reals(field_in(session, current.arguments["made"], "current"));
    double worst = 0;
    for (std::int64_t e = 0; e < nE; ++e) {
      const std::int64_t tail = edges[2 * e], tip = edges[2 * e + 1];
      const double expected = 7.25 * std::sin(kx * (positions[3 * tip] - positions[3 * tail]) + ky * (positions[3 * tip + 1] - positions[3 * tail + 1]));
      worst = std::max(worst, std::abs(j[static_cast<std::size_t>(e)] - expected));
    }
    std::printf("  phase current: worst difference from A^2 sin(k . d) on %lld edges %.2e\n", (long long)nE, worst);
    CHECK(j.size() == static_cast<std::size_t>(nE) && worst < 1e-12);
  }
  // the swap: for a Hermitian spectrum, the conjugate; twice, the spectrum
  const Operation swapped = session.run("product_swap", {{"spectrum", spectrum->id()}});
  CHECK(swapped.applied());
  if (swapped.applied()) {
    const auto s = field_in(session, swapped.arguments["made"], "swapped");
    const auto a = complexes(spectrum), b = complexes(s);
    double worst = 0;
    for (std::size_t k = 0; k < a.size(); ++k) worst = std::max(worst, std::abs(b[k] - std::conj(a[k])));
    CHECK(worst < 1e-12);
    session.put_made(s);
    const Operation back = session.run("product_swap", {{"spectrum", s->id()}});
    CHECK(back.applied());
    if (back.applied()) {
      const auto c = complexes(field_in(session, back.arguments["made"], "swapped"));
      double w = 0;
      for (std::size_t k = 0; k < a.size(); ++k) w = std::max(w, std::abs(c[k] - a[k]));
      CHECK(w < 1e-12);
    }
  }
  // a general pair of draws: not Hermitian
  {
    std::vector<cd> r(z);
    for (std::size_t k = 0; k < r.size(); ++k) r[k] *= cd(0.5, (k % 5) * 0.1);
    const auto other = cl::Field::made(patch, complex_source(r, {n, D}), "right draws", "complex", "a.u.");
    session.put_made(other);
    const Operation general = session.run("cross_spectrum", {{"draws", draws->id()}, {"right_draws", other->id()}});
    CHECK(general.applied() && general.arguments["made"] != cross.arguments["made"]);
    if (general.applied()) {
      const auto g = field_in(session, general.arguments["made"], "spectrum");
      const auto values = complexes(g);
      double asymmetry = 0;
      for (std::int64_t x = 0; x < n; ++x)
        for (std::int64_t y = 0; y < n; ++y) asymmetry = std::max(asymmetry, std::abs(values[static_cast<std::size_t>(x * n + y)] - std::conj(values[static_cast<std::size_t>(y * n + x)])));
      CHECK(asymmetry > 1e-3);
      const Operation diagonal = session.run("diagonal_pullback", {{"spectrum", g->id()}});
      CHECK(diagonal.applied() && field_in(session, diagonal.arguments["made"], "power")->property("value_type") == "complex");
    }
  }
  // refusals
  CHECK(!session.run("cross_spectrum", {{"draws", real_draws->id()}}).applied());
  CHECK(!session.run("cross_spectrum", {{"draws", draws->id()}, {"right_draws", real_draws->id()}}).applied());
  {
    const auto on_bare = cl::Field::made(bare, complex_source(z, {n, D}), "bare draws", "complex", "a.u.");
    session.put_made(on_bare);
    const Operation bare_cross = session.run("cross_spectrum", {{"draws", on_bare->id()}});
    CHECK(bare_cross.applied());
    if (bare_cross.applied()) {
      const Operation refused = session.run("phase_current", {{"spectrum", field_in(session, bare_cross.arguments["made"], "spectrum")->id()}});
      CHECK(!refused.applied() && refused.result.find("names no edges") != std::string::npos);
    }
  }
  CHECK(!session.run("diagonal_pullback", {{"spectrum", draws->id()}}).applied());   // a field on M, not on M x M
  std::printf(failures ? "FAIL test_make_product (%d)\n" : "PASS test_make_product\n", failures);
  return failures ? 1 : 0;
}
