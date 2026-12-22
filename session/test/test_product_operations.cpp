// THE OPERATIONS ON A FIELD ON A PRODUCT M x M (run as steps of the generic route; L-M40, L-E14, L-M41, L-D12, L-ME04): a cross-spectrum held factored (its draws), the swap of its factors, the
// pullback to the diagonal (the power) and the phase current on the factor's named edges. Synthetic only: a travelling plane wave on a flat patch of 5 x 4 vertices.
//   cross_spectrum   a field on the product of the patch with itself, values [n n], C(x, y) at x + n y; a read of a region equals the dense draws' sum; Hermitian by construction
//   diagonal         the power |z|^2 of each vertex, real
//   phase current    Im C(tip, tail) = sin(k . (tip - tail)) on every named edge: the wave's own phase advance
//   swap             an involution; for the Hermitian spectrum the complex conjugate
//   a general pair   `right_draws` draws make a non-Hermitian field: its diagonal complex, its swap not the conjugate
//   ids              the same inputs make the same objects (held, not made twice)
//   a band           cross_spectrum_band reads a bin or a band of a field on M x M x F from its draws by region (only the band's bins), checked against the references
//   refusals         draws that are not complex, a manifold that names no edges, a spectrum not held factored, `right_draws` on another manifold
#include <unistd.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "dispatch.h"
#include "nxr/exterior_calculus/product_fields.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/object_file.h"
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

  // near the diagonal: the pairs within one ring of the patch's edges, the dense values there; zero rings: the diagonal alone
  {
    const auto whole = complexes(spectrum);
    const Operation near = session.run("near_diagonal", {{"spectrum", spectrum->id()}, {"rings", 1}});
    CHECK(near.applied());
    if (near.applied()) {
      const auto pairs = std::dynamic_pointer_cast<cl::Manifold>(session.object(near.arguments["made"]["pairs"].get<std::string>()));
      const auto values = complexes(field_in(session, near.arguments["made"], "values"));
      const auto positions = pairs->array("positions")->read();
      double worst = 0;
      std::int64_t expected = n;
      for (std::int64_t e = 0; e < nE; ++e) expected += 2;
      for (std::size_t k = 0; k < values.size(); ++k) {
        double xy[3];
        std::memcpy(xy, positions.data() + 24 * k, 24);
        worst = std::max(worst, std::abs(values[k] - whole[static_cast<std::size_t>(std::int64_t(xy[1]) * n + std::int64_t(xy[0]))]));
      }
      std::printf("  near the diagonal: %zu pairs, worst difference from the dense values %.2e\n", values.size(), worst);
      CHECK(static_cast<std::int64_t>(values.size()) == expected && worst < 1e-12);
    }
    const Operation zero = session.run("near_diagonal", {{"spectrum", spectrum->id()}, {"rings", 0}});
    CHECK(zero.applied() && field_in(session, zero.arguments["made"], "values")->array("values")->shape()[0] == n);
    CHECK(!session.run("near_diagonal", {{"spectrum", spectrum->id()}}).applied());   // rings has no default
  }
  // a spectrum on a line of modes: the separable gain and the product Laplacian equal the dense values times h(x) h(y) and lambda(x) + lambda(y)
  {
    const std::int64_t K = 6;
    const auto modes = cl::Manifold::points(cl::memory_source(std::vector<double>({0, 1, 2, 3, 4, 5}), {K}), "modes");
    std::vector<cd> w(static_cast<std::size_t>(K * 4));
    for (std::size_t k = 0; k < w.size(); ++k) w[k] = cd(std::cos(0.7 * k), std::sin(0.3 * k + 1));
    const auto mode_draws = cl::Field::made(modes, complex_source(w, {K, 4}), "mode draws", "complex", "a.u.");
    std::vector<double> hl{1, 2, 3, 4, 5, 6}, hr{0.5, 1, 0, 2, 1, 3}, lam{0, 1, 4, 9, 16, 25};
    const auto left = cl::Field::made(modes, cl::memory_source(std::vector<double>(hl), {K}), "left gain", "scalar", "");
    const auto right = cl::Field::made(modes, cl::memory_source(std::vector<double>(hr), {K}), "right gain", "scalar", "");
    const auto eigenvalues = cl::Field::made(modes, cl::memory_source(std::vector<double>(lam), {K}), "eigenvalues", "scalar", "");
    for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{modes, mode_draws, left, right, eigenvalues}) session.put_made(o);
    const Operation c = session.run("cross_spectrum", {{"draws", mode_draws->id()}});
    CHECK(c.applied());
    const auto base = complexes(field_in(session, c.arguments["made"], "spectrum"));
    const Operation g = session.run("product_gain", {{"spectrum", field_in(session, c.arguments["made"], "spectrum")->id()}, {"left_gain", left->id()}, {"right_gain", right->id()}});
    CHECK(g.applied());
    if (g.applied()) {
      const auto v = complexes(field_in(session, g.arguments["made"], "gained"));
      double worst = 0;
      for (std::int64_t x = 0; x < K; ++x)
        for (std::int64_t y = 0; y < K; ++y) worst = std::max(worst, std::abs(v[static_cast<std::size_t>(y * K + x)] - hl[x] * hr[y] * base[static_cast<std::size_t>(y * K + x)]));
      CHECK(worst < 1e-12);
    }
    const Operation l = session.run("product_laplacian", {{"spectrum", field_in(session, c.arguments["made"], "spectrum")->id()}, {"eigenvalues", eigenvalues->id()}});
    CHECK(l.applied());
    if (l.applied()) {
      const auto v = complexes(field_in(session, l.arguments["made"], "laplacian"));
      double worst = 0;
      for (std::int64_t x = 0; x < K; ++x)
        for (std::int64_t y = 0; y < K; ++y) worst = std::max(worst, std::abs(v[static_cast<std::size_t>(y * K + x)] - (lam[x] + lam[y]) * base[static_cast<std::size_t>(y * K + x)]));
      std::printf("  product Laplacian: worst difference %.2e\n", worst);
      CHECK(worst < 1e-10);
    }
    CHECK(!session.run("product_gain", {{"spectrum", cross.arguments["made"]["spectrum"]}, {"left_gain", left->id()}, {"right_gain", right->id()}}).applied());   // gains on another manifold
  }
  // the product complex of two paths and of a patch with a path: counts, Betti numbers (contractible), d d = 0
  {
    const auto a3 = cl::Manifold::line(3, 1.0, "", 0, "three"), a4 = cl::Manifold::line(4, 0.5, "", 0, "four");
    session.put_made(a3);
    session.put_made(a4);
    const Operation pc = session.run("product_complex", {{"factors", Json::array({a3->id(), a4->id()})}});
    CHECK(pc.applied());
    if (pc.applied()) {
      const auto ints = [&](const char* role) {
        const auto b = field_in(session, pc.arguments["made"], role)->array("values")->read();
        std::vector<std::int64_t> v(b.size() / 8);
        std::memcpy(v.data(), b.data(), b.size());
        return v;
      };
      CHECK(ints("cells") == std::vector<std::int64_t>({12, 17, 6}));
      CHECK(ints("betti") == std::vector<std::int64_t>({1, 0, 0}));
      for (const double r : reals(field_in(session, pc.arguments["made"], "residual"))) CHECK(r == 0);
    }
    const Operation with_surface = session.run("product_complex", {{"factors", Json::array({patch->id(), a3->id()})}});
    CHECK(with_surface.applied());
    if (with_surface.applied()) {
      const auto b = field_in(session, with_surface.arguments["made"], "betti")->array("values")->read();
      std::vector<std::int64_t> v(b.size() / 8);
      std::memcpy(v.data(), b.data(), b.size());
      CHECK(v.size() == 4 && v[0] == 1 && v[1] == 0 && v[2] == 0 && v[3] == 0);
      for (const double r : reals(field_in(session, with_surface.arguments["made"], "residual"))) CHECK(r < 1e-12);
    }
    CHECK(!session.run("product_complex", {{"factors", Json::array({draws->id()})}}).applied());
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
      // planned before anything runs: the current lies on the factor's edges, and a manifold that names none records no count of them
      CHECK(!refused.applied() && refused.result.find("count of cells of rank 1") != std::string::npos);
    }
  }
  CHECK(!session.run("diagonal_pullback", {{"spectrum", draws->id()}}).applied());   // a field on M, not on M x M

  // THE FACTORED LAYOUT WITH A BINS AXIS: one cross-spectrum a frequency bin, draws [T x F x n] (chunk slowest, cell fastest) with a weight a chunk, carried by an
  // object file as its parts; read back, a bin's read equals the dense reference sum_t w_t z_t z_t^H, and a band (a weighting g of the bins) read as
  // sum_f g_f^2 C_f equals the weighted sum of the dense references; no dense K x K x F is formed
  {
    const std::int64_t T = 3, F = 4;
    std::vector<cd> chunk_draws(static_cast<std::size_t>(T * F * n));
    for (std::int64_t t = 0; t < T; ++t)
      for (std::int64_t f = 0; f < F; ++f)
        for (std::int64_t x = 0; x < n; ++x)
          chunk_draws[static_cast<std::size_t>((t * F + f) * n + x)] = (1.0 + 0.3 * double(t) + 0.1 * double(f)) * std::exp(cd(0, 0.4 * double(x) * double(f + 1) + 0.9 * double(t)));
    const std::vector<double> chunk_weights{0.5, 1.0, 2.0};
    const auto reference = [&](std::int64_t f, std::int64_t x, std::int64_t y) {
      cd v = 0;
      for (std::int64_t t = 0; t < T; ++t)
        v += chunk_weights[static_cast<std::size_t>(t)] * chunk_draws[static_cast<std::size_t>((t * F + f) * n + x)] * std::conj(chunk_draws[static_cast<std::size_t>((t * F + f) * n + y)]);
      return v;
    };
    struct BinnedDraws final : cl::ArraySource {
      std::shared_ptr<const cl::ArraySource> draws, weights;
      std::int64_t cells;
      std::vector<std::int64_t> shape() const override { return {cells}; }
      std::string dtype() const override { return "complex128"; }
      std::vector<std::uint8_t> read(const std::vector<std::int64_t>&, const std::vector<std::int64_t>&) const override { throw std::logic_error("read through its parts"); }
      bool in_memory() const override { return false; }
      std::vector<std::pair<std::string, std::shared_ptr<const cl::ArraySource>>> parts() const override { return {{"draws", draws}, {"weights", weights}}; }
    };
    auto source = std::make_shared<BinnedDraws>();
    source->draws = complex_source(chunk_draws, {T, F, n});
    source->weights = cl::memory_source(std::vector<double>(chunk_weights), {T});
    source->cells = n * n * F;
    const auto bins_line = cl::Manifold::line(F, 0.25, "Hz", 0, "bins", "frequency");
    const auto binned = cl::Field::made(cl::product({patch, patch, bins_line}), source, "binned spectrum", "complex", "a.u.^2");
    const char* tmp = std::getenv("TMPDIR");
    const std::filesystem::path own = std::filesystem::path(tmp ? tmp : std::filesystem::temp_directory_path().string()) / ("nxr_binned_" + std::to_string(::getpid()));
    const std::filesystem::path file = own / "binned.field.zarr";   // in a folder of its own: saving writes the folder's index
    std::filesystem::remove_all(own);
    std::filesystem::create_directories(own);
    cl::save_object(*binned, file);
    CHECK(!std::filesystem::exists(file / "values") && std::filesystem::exists(file / "draws"));
    const auto opened = std::dynamic_pointer_cast<cl::Field>(cl::open_object(file));
    CHECK(opened && opened->array("values")->shape() == std::vector<std::int64_t>({n * n * F}));
    if (opened) {
      // a bin's read (the value reader: the region of bin 2) against the dense reference
      const std::int64_t bin = 2;
      const auto bytes = opened->array("values")->read({n * n * bin}, {n * n * (bin + 1)});
      std::vector<cd> read(static_cast<std::size_t>(n * n));
      std::memcpy(read.data(), bytes.data(), bytes.size());
      double worst_read = 0;
      for (std::int64_t x = 0; x < n; ++x)
        for (std::int64_t y = 0; y < n; ++y) worst_read = std::max(worst_read, std::abs(read[static_cast<std::size_t>(x + n * y)] - reference(bin, x, y)));
      // every bin's read (io's factored layout read back) against the reference, and a band g as sum_f g_f^2 C_f of compute's factored field of the same draws
      double worst_bins = 0, worst_band = 0;
      {
        for (std::int64_t f = 0; f < F; ++f) {
          const auto bin_bytes = opened->array("values")->read({n * n * f}, {n * n * (f + 1)});
          std::vector<cd> bin_values(static_cast<std::size_t>(n * n));
          std::memcpy(bin_values.data(), bin_bytes.data(), bin_bytes.size());
          for (std::int64_t x = 0; x < n; ++x)
            for (std::int64_t y = 0; y < n; ++y) worst_bins = std::max(worst_bins, std::abs(bin_values[static_cast<std::size_t>(x + n * y)] - reference(f, x, y)));
        }
        Eigen::MatrixXcd left(n, T * F);   // a draw's cells a column, draw t of bin f at t F + f
        for (std::int64_t c = 0; c < T * F; ++c)
          for (std::int64_t x = 0; x < n; ++x) left(x, c) = chunk_draws[static_cast<std::size_t>(c * n + x)];
        Eigen::VectorXd weight(T * F);
        std::vector<std::int64_t> bin_of(static_cast<std::size_t>(T * F));
        for (std::int64_t c = 0; c < T * F; ++c) { weight(c) = chunk_weights[static_cast<std::size_t>(c / F)]; bin_of[static_cast<std::size_t>(c)] = c % F; }
        const auto field = nxr::geometry::product::factoredField(left, Eigen::MatrixXcd(), weight, bin_of, F);
        Eigen::MatrixXd band(1, F);
        band << 0.0, 0.5, 1.0, 0.5;
        const auto banded = nxr::geometry::product::denseValues(nxr::geometry::product::reduceRest(field, band));
        for (std::int64_t x = 0; x < n; ++x)
          for (std::int64_t y = 0; y < n; ++y) {
            cd expected = 0;
            for (std::int64_t f = 0; f < F; ++f) expected += band(0, f) * band(0, f) * reference(f, x, y);
            worst_band = std::max(worst_band, std::abs(banded.front()(x, y) - expected));
          }
      }
      std::printf("  bins axis: a bin's read %.2e, every bin %.2e, a band %.2e from the references\n", worst_read, worst_bins, worst_band);
      CHECK(worst_read < 1e-12 && worst_bins < 1e-12 && worst_band < 1e-12);
      // an operation that reads one cross-spectrum refuses several bins, with the reason
      session.put_made(opened);
      const Operation one = session.run("diagonal_pullback", {{"spectrum", opened->id()}});
      std::printf("  refused: %s\n", one.result.c_str());
      CHECK(!one.applied() && one.result.find("frequency bin") != std::string::npos);

      // cross_spectrum_band: a band g (bins 1 to 3) read from the stored draws by region as sum_f g_f^2 C_f, a cross-spectrum on M x M held as draws; it reads only the band's
      // bins' draws (T x 3 x n complex values) and the T weights, never bin 0; a single bin likewise; a band of no bin, gains of the wrong length and no band are refused
      {
        const std::int64_t before = nxr::session::dispatch::bytes_read();
        const Operation banded_op = session.run("cross_spectrum_band", {{"spectrum", opened->id()}, {"gains", Json::array({0.0, 0.5, 1.0, 0.5})}});
        const std::int64_t read_band = nxr::session::dispatch::bytes_read() - before;
        CHECK(banded_op.applied());
        double worst = 1;
        if (banded_op.applied()) {
          const auto c = complexes(field_in(session, banded_op.arguments["made"], "band"));
          worst = c.size() == static_cast<std::size_t>(n * n) ? 0 : 1;
          const double g[4] = {0.0, 0.5, 1.0, 0.5};
          for (std::int64_t x = 0; worst < 1 && x < n; ++x)
            for (std::int64_t y = 0; y < n; ++y) {
              cd expected = 0;
              for (std::int64_t f = 0; f < F; ++f) expected += g[f] * g[f] * reference(f, x, y);
              worst = std::max(worst, std::abs(c[static_cast<std::size_t>(x + n * y)] - expected));
            }
        }
        const std::int64_t before_bin = nxr::session::dispatch::bytes_read();
        const Operation bin_op = session.run("cross_spectrum_band", {{"spectrum", opened->id()}, {"bin", 2}});
        const std::int64_t read_bin = nxr::session::dispatch::bytes_read() - before_bin;
        double worst_bin = 1;
        if (bin_op.applied()) {
          const auto c = complexes(field_in(session, bin_op.arguments["made"], "band"));
          worst_bin = c.size() == static_cast<std::size_t>(n * n) ? 0 : 1;
          for (std::int64_t x = 0; worst_bin < 1 && x < n; ++x)
            for (std::int64_t y = 0; y < n; ++y) worst_bin = std::max(worst_bin, std::abs(c[static_cast<std::size_t>(x + n * y)] - reference(2, x, y)));
        }
        std::printf("  cross_spectrum_band: a band %.2e, a bin %.2e from the references; bytes read %lld (band, of %lld in the draws), %lld (bin)\n", worst, worst_bin,
                    static_cast<long long>(read_band), static_cast<long long>(T * F * n * 16), static_cast<long long>(read_bin));
        CHECK(worst < 1e-12 && worst_bin < 1e-12);
        CHECK(read_band == T * 3 * n * 16 + T * 8 && read_bin == T * 1 * n * 16 + T * 8);
        CHECK(!session.run("cross_spectrum_band", {{"spectrum", opened->id()}, {"gains", Json::array({0.0, 0.0, 0.0, 0.0})}}).applied());
        CHECK(!session.run("cross_spectrum_band", {{"spectrum", opened->id()}, {"gains", Json::array({1.0, 1.0})}}).applied());
        CHECK(!session.run("cross_spectrum_band", {{"spectrum", opened->id()}}).applied());
        CHECK(!session.run("cross_spectrum_band", {{"spectrum", draws->id()}, {"bin", 0}}).applied());   // a field on M, not on M x M x F
      }
    }
    std::filesystem::remove_all(own);
  }
  std::printf(failures ? "FAIL test_product_operations (%d)\n" : "PASS test_product_operations\n", failures);
  return failures ? 1 : 0;
}
