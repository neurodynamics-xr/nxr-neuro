// THE IMPLEMENTATIONS RUN AS STEPS of the statistics and spectral geometry toolboxes, called through the callables bound into the operations library, on
// synthetic arrays with known answers: the exterior calculus toolbox's fields on a product M x M held as their draws (L-M40, L-E14, L-M41, L-D12,
// L-E15, L-E13), L-C04 noise_field and delta_field (seeded_values.h), L-F02 eigenmode_gain (one gain of lambda through stored modes).
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/exterior_calculus/operation_implementations.h"
#include "nxr/signal/operation_implementations.h"
#include "nxr/spectral_geometry/operation_implementations.h"
#include "nxr/statistics/operation_implementations.h"
#include "nxr/statistics/seeded_values.h"

namespace ops = nxr::operators;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {

const ops::ArrayCallable& callableOf(const std::string& id, const std::string& function) {
  const auto* d = ops::findOperation(id);
  if (d)
    for (const auto& r : d->realisations)
      if (r.engine == "C++" && r.function == function && r.callable)
        if (const auto* c = dynamic_cast<const ops::ArrayCallable*>(r.callable.get())) return *c;
  throw std::runtime_error("no callable bound for " + id + " " + function);
}

std::string refusal(const std::function<void()>& run) {
  try { run(); } catch (const std::invalid_argument& e) { return e.what(); }
  return "";
}

}  // namespace

int main() {
  nxr::statistics::bindStatisticsImplementations();
  nxr::spectral::bindSpectralGeometryImplementations();
  nxr::spectral::bindSignalImplementations();
  nxr::geometry::bindExteriorCalculusImplementations();

  // ── seeded values: the same seed the same values; the stated distribution's moments; a delta exactly ──
  {
    const auto a = nxr::statistics::seededNormal(20000, 7, 2.0, 3.0), b = nxr::statistics::seededNormal(20000, 7, 2.0, 3.0), c = nxr::statistics::seededNormal(20000, 8, 2.0, 3.0);
    double mean = 0, spread = 0;
    for (const double v : a) mean += v / 20000.0;
    for (const double v : a) spread += (v - mean) * (v - mean) / 20000.0;
    CHECK(a == b && a != c);
    CHECK(std::abs(mean - 2.0) < 5 * 3.0 / std::sqrt(20000.0) && std::abs(std::sqrt(spread) - 3.0) < 0.06);
    const auto u = nxr::statistics::seededUniform(20000, 1, -1.0, 3.0);
    double low = 1e300, high = -1e300, umean = 0;
    for (const double v : u) { low = std::min(low, v); high = std::max(high, v); umean += v / 20000.0; }
    CHECK(low >= -1.0 && high < 3.0 && std::abs(umean - 1.0) < 5 * 4.0 / std::sqrt(12.0 * 20000.0));
    const auto d = nxr::statistics::delta(6, 4, 2.5);
    CHECK(d == std::vector<double>({0, 0, 0, 0, 2.5, 0}));
    CHECK(refusal([] { nxr::statistics::delta(6, 6, 1.0); }).find("outside") != std::string::npos);
    CHECK(refusal([] { nxr::statistics::seededUniform(3, 1, 2.0, 1.0); }).find("below") != std::string::npos);
    std::printf("seeded values: normal mean %.4f spread %.4f (stated 2, 3)\n", mean, std::sqrt(spread));
  }

  // ── L-C04 through the library: the count from the manifold's attributes (manifold_cells), the rank's ──
  {
    const auto& noise = callableOf("L-C04", "noise_field");
    ops::OperationParameters p{{"rank", 1.0}, {"seed", 7.0}, {"distribution", std::string("uniform")}, {"mean", 0.0}, {"standard_deviation", 1.0}, {"low", 0.0}, {"high", 1.0},
                               {"manifold_cells", std::vector<double>{4, 5, std::nan(""), std::nan("")}}};
    const auto out = noise.call({}, p);
    CHECK(out.at("noise/values").shape == std::vector<std::int64_t>{5});
    CHECK(ops::realsOf(out.at("noise/values"), "noise") == nxr::statistics::seededUniform(5, 7, 0.0, 1.0));
    p["rank"] = 2.0;
    CHECK(refusal([&] { noise.call({}, p); }).find("rank 2") != std::string::npos);
    p["rank"] = 0.0;
    p["distribution"] = std::string("cauchy");
    CHECK(refusal([&] { noise.call({}, p); }).find("normal or uniform") != std::string::npos);
    const auto& delta = callableOf("L-C04", "delta_field");
    const auto spike = delta.call({}, {{"rank", 0.0}, {"cell", 3.0}, {"amplitude", 1.5}, {"manifold_cells", std::vector<double>{4, 5, 2, std::nan("")}}});
    CHECK(ops::realsOf(spike.at("delta/values"), "delta") == std::vector<double>({0, 0, 0, 1.5}));
  }

  // ── L-F02 eigenmode_gain: four vertices of unit mass; the constant and three exact modes orthonormal to it with lambda 1, 2, 3. The field 3 c + phi_1 + 2 phi_2
  //    under heat t = 0.5 is exactly 3 c + e^-0.5 phi_1 + 2 e^-1 phi_2 (the constant's gain at lambda 0 is 1); two channels, the second the field doubled ──
  {
    const double h = 1 / std::sqrt(2.0);
    const std::vector<double> constant{0.5, 0.5, 0.5, 0.5}, phi1{h, -h, 0, 0}, phi2{0, 0, h, -h}, phi3{0.5, 0.5, -0.5, -0.5};
    std::vector<double> modes;   // [V x K] row-major
    for (int v = 0; v < 4; ++v) modes.insert(modes.end(), {phi1[v], phi2[v], phi3[v]});
    std::vector<double> field, expected;
    for (int v = 0; v < 4; ++v) {
      const double f = 3 * constant[v] + phi1[v] + 2 * phi2[v], g = 3 * constant[v] + std::exp(-0.5) * phi1[v] + 2 * std::exp(-1.0) * phi2[v];
      field.insert(field.end(), {f, 2 * f});
      expected.insert(expected.end(), {g, 2 * g});
    }
    ops::OperationArrays reads;
    reads["field/values"] = ops::OperationArray::of(field, {4, 2});
    reads["eigenvalues/values"] = ops::OperationArray::of(std::vector<double>{1, 2, 3}, {3});
    reads["kinds/values"] = ops::OperationArray::of(std::vector<std::int32_t>{0, 0, 0}, {3});
    reads["eigenvectors/values"] = ops::OperationArray::of(modes, {4, 3});
    reads["mass/data"] = ops::OperationArray::of(std::vector<double>{1, 1, 1, 1}, {4});
    reads["mass/indices"] = ops::OperationArray::of(std::vector<std::int64_t>{0, 1, 2, 3}, {4});
    reads["mass/indptr"] = ops::OperationArray::of(std::vector<std::int64_t>{0, 1, 2, 3, 4}, {5});
    const auto& gain = callableOf("L-F02", "eigenmode_gain");
    const auto out = gain.call(reads, {{"shape", std::string("heat")}, {"parameters", std::map<std::string, double>{{"t", 0.5}}}});
    const auto filtered = ops::realsOf(out.at("filtered/values"), "filtered");
    double worst = 0;
    for (std::size_t k = 0; k < expected.size(); ++k) worst = std::max(worst, std::abs(filtered[k] - expected[k]));
    CHECK(out.at("filtered/values").shape == std::vector<std::int64_t>({4, 2}) && worst < 1e-14);
    std::printf("eigenmode_gain: largest error %.2e against the exact heat gain\n", worst);
    CHECK(refusal([&] { gain.call(reads, {{"shape", std::string("dirac")}, {"parameters", std::map<std::string, double>{}}}); }).find("function of mu") != std::string::npos);
    CHECK(refusal([&] { gain.call(reads, {{"shape", std::string("no_such_shape")}, {"parameters", std::map<std::string, double>{}}}); }).find("no_such_shape") != std::string::npos);
  }

  // ── a field on M x M held as its draws: cross_spectrum, swap, diagonal, phase current, gain, Laplacian, each against the sum over the draws written out ──
  {
    using cd = std::complex<double>;
    const int n = 3, D = 2;
    std::vector<cd> z(n * D);   // [cells x draws], the draw fastest
    for (int x = 0; x < n; ++x)
      for (int k = 0; k < D; ++k) z[x * D + k] = cd(1.0 + x + 0.5 * k, 0.3 * x - 0.7 * k);
    const auto entry = [&](const std::vector<cd>& l, const std::vector<cd>& r, int x, int y) {   // sum_k l(x) conj(r(y)), both [D x n]
      cd v = 0;
      for (int k = 0; k < D; ++k) v += l[k * n + x] * std::conj(r[k * n + y]);
      return v;
    };
    const auto complexes = [](const ops::OperationArray& a) {
      const auto* v = static_cast<const cd*>(a.data);
      std::int64_t count = 1;
      for (const auto e : a.shape) count *= e;
      return std::vector<cd>(v, v + count);
    };
    ops::OperationArrays reads;
    reads["draws/values"] = ops::OperationArray::of(z, {n, D});
    const auto spectrum = callableOf("L-M40", "cross_spectrum").call(reads, {});
    CHECK(spectrum.at("spectrum/draws").shape == std::vector<std::int64_t>({D, n}) && !spectrum.count("spectrum/right_draws") && !spectrum.count("spectrum/weights"));
    const std::vector<cd> left = complexes(spectrum.at("spectrum/draws"));
    double worst = 0;
    for (int x = 0; x < n; ++x)
      for (int k = 0; k < D; ++k) worst = std::max(worst, std::abs(left[k * n + x] - z[x * D + k]));
    ops::OperationArrays held;
    held["spectrum/draws"] = spectrum.at("spectrum/draws");
    const auto power = ops::realsOf(callableOf("L-M41", "diagonal_pullback").call(held, {}).at("power/values"), "power");
    for (int x = 0; x < n; ++x) worst = std::max(worst, std::abs(power[x] - entry(left, left, x, x).real()));
    held["factor/edges"] = ops::OperationArray::of(std::vector<std::int64_t>{0, 1, 1, 2}, {2, 2});
    const auto current = ops::realsOf(callableOf("L-D12", "phase_current").call(held, {}).at("current/values"), "current");
    worst = std::max({worst, std::abs(current[0] - entry(left, left, 1, 0).imag()), std::abs(current[1] - entry(left, left, 2, 1).imag())});
    held.erase("factor/edges");
    held["left_gain/values"] = ops::OperationArray::of(std::vector<double>{1, 2, 3}, {n});
    held["right_gain/values"] = ops::OperationArray::of(std::vector<double>{0.5, 1, -1}, {n});
    const auto gained = callableOf("L-E15", "product_gain").call(held, {});
    const std::vector<cd> gl = complexes(gained.at("gained/draws")), gr = complexes(gained.at("gained/right_draws"));
    for (int x = 0; x < n; ++x)
      for (int y = 0; y < n; ++y) {
        const double h[] = {1, 2, 3}, g[] = {0.5, 1, -1};
        worst = std::max(worst, std::abs(entry(gl, gr, x, y) - h[x] * g[y] * entry(left, left, x, y)));
      }
    ops::OperationArrays general = held;
    general["spectrum/right_draws"] = gained.at("gained/right_draws");
    const auto swapped = callableOf("L-E14", "product_swap").call(general, {});
    const std::vector<cd> sl = complexes(swapped.at("swapped/draws")), sr = complexes(swapped.at("swapped/right_draws")), rr = complexes(general.at("spectrum/right_draws"));
    for (int x = 0; x < n; ++x)
      for (int y = 0; y < n; ++y) worst = std::max(worst, std::abs(entry(sl, sr, x, y) - entry(left, rr, y, x)));
    held["eigenvalues/values"] = ops::OperationArray::of(std::vector<double>{0, 1, 4}, {n});
    const auto laplacian = callableOf("L-E13", "product_laplacian").call(held, {});
    const std::vector<cd> ll = complexes(laplacian.at("laplacian/draws")), lr = complexes(laplacian.at("laplacian/right_draws"));
    const double lambda[] = {0, 1, 4};
    for (int x = 0; x < n; ++x)
      for (int y = 0; y < n; ++y) {
        const int twice = static_cast<int>(laplacian.at("laplacian/draws").shape[0]);
        cd v = 0;
        for (int k = 0; k < twice; ++k) v += ll[k * n + x] * std::conj(lr[k * n + y]);
        worst = std::max(worst, std::abs(v - (lambda[x] + lambda[y]) * entry(left, left, x, y)));
      }
    CHECK(worst < 1e-12);
    std::printf("a field on M x M held as its draws: largest error %.2e against the sums written out\n", worst);
    ops::OperationArrays real_draws;
    real_draws["draws/values"] = ops::OperationArray::of(std::vector<double>{1, 2, 3}, {n});
    CHECK(refusal([&] { callableOf("L-M40", "cross_spectrum").call(real_draws, {}); }).find("complex") != std::string::npos);
  }

  // ── L-ME10 correlation_of_covariance: C = [[4, 3], [3, 9]] has correlation 3 / (2 * 3) = 0.5 off the diagonal and 1 on it; a row with no variance is refused ──
  {
    const auto& correlation = callableOf("L-ME10", "correlation_of_covariance");
    ops::OperationArrays held;
    held["covariance/values"] = ops::OperationArray::of(std::vector<double>{4, 3, 3, 9}, {4});
    const auto out = correlation.call(held, {});
    CHECK(ops::realsOf(out.at("correlation/values"), "correlation") == std::vector<double>({1, 0.5, 0.5, 1}));
    held["covariance/values"] = ops::OperationArray::of(std::vector<double>{4, 3, 3, 0}, {4});
    CHECK(!refusal([&] { correlation.call(held, {}); }).empty());
    held["covariance/values"] = ops::OperationArray::of(std::vector<double>{1, 2, 3}, {3});
    CHECK(refusal([&] { correlation.call(held, {}); }).find("square") != std::string::npos);
  }

  // ── the fingerprint family on tables of members x features (a field on the product, the first factor fastest: the table's columns one after another) ──
  {
    // L-M04 principal_components: four members on a line, (-3, 0), (-1, 0), (1, 0), (3, 0): the first component (1, 0), scores the members' x, singular value sqrt(20)
    const auto& pca = callableOf("L-M04", "principal_components");
    ops::OperationArrays held;
    held["table/values"] = ops::OperationArray::of(std::vector<double>{-3, -1, 1, 3, 0, 0, 0, 0}, {8});
    ops::OperationParameters p{{"scale", std::string("none")}, {"members_cells", std::vector<double>{4, 0, 0, 0}}};
    const auto out = pca.call(held, p);
    const auto components = ops::realsOf(out.at("components/values"), "components"), scores = ops::realsOf(out.at("scores/values"), "scores");
    CHECK(std::abs(components[0] - 1) < 1e-12 && std::abs(ops::realsOf(out.at("singular_values/values"), "sv")[0] - std::sqrt(20.0)) < 1e-12);
    CHECK(std::abs(scores[0] + 3) < 1e-12 && std::abs(scores[3] - 3) < 1e-12);
    CHECK(std::abs(ops::realsOf(out.at("explained_variance/values"), "ev")[0] - 20.0 / 3.0) < 1e-12);
    p["scale"] = std::string("cubic");
    CHECK(refusal([&] { pca.call(held, p); }).find("unit-variance") != std::string::npos);

    // L-ME23 feature_table: two members of 2 x 2 values, the upper triangle with the diagonal keeps (a00, a01, a11); the database is ten times the target
    const auto& featureTable = callableOf("L-ME23", "feature_table");
    ops::OperationArrays stored;
    stored["target/values"] = ops::OperationArray::of(std::vector<double>{1, 5, 2, 6, 3, 7, 4, 8}, {8});
    stored["database/values"] = ops::OperationArray::of(std::vector<double>{10, 50, 20, 60, 30, 70, 40, 80}, {8});
    const auto table = featureTable.call(stored, {{"vector", std::string("upper-triangle")}, {"member_shape", std::vector<double>{2, 2}}, {"members_cells", std::vector<double>{2, 0, 0, 0}}});
    CHECK(ops::realsOf(table.at("table/values"), "table") == std::vector<double>({1, 5, 10, 50, 2, 6, 20, 60, 4, 8, 40, 80}));
    CHECK(table.at("measurements/positions").shape == std::vector<std::int64_t>{4} && table.at("table_features/positions").shape == std::vector<std::int64_t>{3});

    // L-ME24 identification: the database equal to the target: Pearson's r of a member with itself is 1, both accuracies 1, chance 1/3
    const auto& identification = callableOf("L-ME24", "identification");
    const std::vector<std::vector<double>> members{{1, 3, 2, 5}, {5, 1, 4, 2}, {2, 5, 1, 3}};
    std::vector<double> stacked(24);
    for (int copy = 0; copy < 2; ++copy)
      for (int m = 0; m < 3; ++m)
        for (int f = 0; f < 4; ++f) stacked[static_cast<std::size_t>((copy * 3 + m) + 6 * f)] = members[m][f];
    ops::OperationArrays cohort;
    cohort["table/values"] = ops::OperationArray::of(stacked, {24});
    const ops::OperationParameters cohortParameters{{"self_identifiability", std::string("all")}, {"measurements_cells", std::vector<double>{6, 0, 0, 0}}};
    const auto identified = identification.call(cohort, cohortParameters);
    const auto correlation = ops::realsOf(identified.at("correlation/values"), "r"), accuracy = ops::realsOf(identified.at("accuracy/values"), "accuracy");
    CHECK(std::abs(correlation[0] - 1) < 1e-12 && std::abs(correlation[4] - 1) < 1e-12 && std::abs(correlation[8] - 1) < 1e-12);
    CHECK(accuracy == std::vector<double>({1, 1, 1.0 / 3.0}));
    CHECK(identified.at("icc/values").shape == std::vector<std::int64_t>{4} && identified.at("members/positions").shape == std::vector<std::int64_t>{3});

    // L-ME25 identification_curve: the PCA of the same stacked table (rank 4), reconstructed at 4 components, identifies every member
    ops::OperationArrays pcaHeld;
    pcaHeld["table/values"] = ops::OperationArray::of(stacked, {24});
    const auto decomposition = pca.call(pcaHeld, {{"scale", std::string("none")}, {"members_cells", std::vector<double>{6, 0, 0, 0}}});
    ops::OperationArrays curveReads;
    for (const char* name : {"components", "scores", "mean", "divisor"}) curveReads[std::string(name) + "/values"] = decomposition.at(std::string(name) + "/values");
    const auto rank = static_cast<double>(decomposition.at("component_axis/positions").shape[0]);
    const auto curve = callableOf("L-ME25", "identification_curve")
                           .call(curveReads, {{"steps", std::vector<double>{1, rank}}, {"self_identifiability", std::string("all")}, {"measurements_cells", std::vector<double>{6, 0, 0, 0}},
                                              {"component_axis_cells", std::vector<double>{rank, 0, 0, 0}}});
    CHECK(ops::realsOf(curve.at("accuracy_target_from_database/values"), "a").back() == 1.0);
    CHECK(ops::realsOf(curve.at("answer/best_components"), "best")[0] == rank);
  }

  // ── L-ME12 aperiodic_fit: two rows of power 10^(offset - exponent log10 f) on 1..40 Hz (frequencies the fastest axis), fitted without a knee ──
  {
    std::vector<double> frequencies, power;
    for (int f = 1; f <= 40; ++f) frequencies.push_back(f);
    for (const auto& [offset, exponent] : std::vector<std::pair<double, double>>{{1.0, 2.0}, {0.5, 1.0}})
      for (const double f : frequencies) power.push_back(std::pow(10.0, offset - exponent * std::log10(f)));
    ops::OperationArrays held;
    held["frequencies/positions"] = ops::OperationArray::of(frequencies, {40});
    held["power/values"] = ops::OperationArray::of(power, {80});
    const auto fit = callableOf("L-ME12", "aperiodic_fit").call(held, {{"knee", false}, {"fit_range", std::vector<double>{1, 40}}, {"iterations", 1.0}, {"threshold", 2.0}});
    const auto offsets = ops::realsOf(fit.at("offset/values"), "offset"), exponents = ops::realsOf(fit.at("exponent/values"), "exponent");
    CHECK(std::abs(offsets[0] - 1.0) < 1e-9 && std::abs(exponents[0] - 2.0) < 1e-9 && std::abs(offsets[1] - 0.5) < 1e-9 && std::abs(exponents[1] - 1.0) < 1e-9);
    CHECK(ops::realsOf(fit.at("points_used/values"), "used")[0] == 40);
    CHECK(refusal([&] { callableOf("L-ME12", "aperiodic_fit").call(held, {{"knee", false}, {"fit_range", std::vector<double>{5, 1}}, {"iterations", 1.0}, {"threshold", 2.0}}); }).find("low below high") != std::string::npos);
  }

  // ── L-M24 zero_lag_mixing: two draws (2, 1) and (0, 2) on two cells give C = [[4, 2], [2, 5]]; the mixing squared is Re C / (trace / 2) ──
  {
    ops::OperationArrays held;   // draws [D x cells]
    held["spectrum/draws"] = ops::OperationArray::of(std::vector<std::complex<double>>{{2, 0}, {1, 0}, {0, 0}, {2, 0}}, {2, 2});
    const auto out = callableOf("L-M24", "zero_lag_mixing").call(held, {});
    const auto b = ops::realsOf(out.at("mixing/values"), "mixing");
    const double square[4] = {b[0] * b[0] + b[1] * b[2], b[0] * b[1] + b[1] * b[3], b[2] * b[0] + b[3] * b[2], b[2] * b[1] + b[3] * b[3]};
    const double expected[4] = {4 / (9.0 / 2), 2 / (9.0 / 2), 2 / (9.0 / 2), 5 / (9.0 / 2)};
    double worst = 0;
    for (int k = 0; k < 4; ++k) worst = std::max(worst, std::abs(square[k] - expected[k]));
    CHECK(worst < 1e-10 && std::abs(b[1] - b[2]) < 1e-12);
  }

  // ── L-ME23 spectral_feature and connectome_feature ──
  {
    // two bands over bins 0, 1, ..., 5 Hz of two regions (the bins the fastest): band 0 [1, 2], band 1 [4, 5]: each band cut from its own spectrum, side by side
    ops::OperationArrays held;
    held["frequencies/positions"] = ops::OperationArray::of(std::vector<double>{0, 1, 2, 3, 4, 5}, {6});
    held["spectra_0/values"] = ops::OperationArray::of(std::vector<double>{0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15}, {12});
    held["spectra_1/values"] = ops::OperationArray::of(std::vector<double>{100, 101, 102, 103, 104, 105, 110, 111, 112, 113, 114, 115}, {12});
    const auto out = callableOf("L-ME23", "spectral_feature").call(held, {{"spectra_count", 2.0}, {"band_edges", std::vector<double>{1, 2, 4, 5}}});
    CHECK(ops::realsOf(out.at("kept/positions"), "kept") == std::vector<double>({1, 2, 4, 5}));
    CHECK(ops::realsOf(out.at("feature/values"), "feature") == std::vector<double>({1, 2, 104, 105, 11, 12, 114, 115}));
    CHECK(refusal([&] { callableOf("L-ME23", "spectral_feature").call(held, {{"spectra_count", 2.0}, {"band_edges", std::vector<double>{1, 2}}}); }).find("band_edges") != std::string::npos);
    // two bands of 2 x 2 matrices stacked on a trailing band axis: value (i r + j) B + b
    ops::OperationArrays matrices;
    matrices["matrices_0/values"] = ops::OperationArray::of(std::vector<double>{1, 3, 2, 4}, {4});   // [[1, 2], [3, 4]] column-major
    matrices["matrices_1/values"] = ops::OperationArray::of(std::vector<double>{5, 7, 6, 8}, {4});   // [[5, 6], [7, 8]]
    const auto stacked = callableOf("L-ME23", "connectome_feature").call(matrices, {{"matrices_count", 2.0}, {"regions_cells", std::vector<double>{2, 0, 0, 0}}});
    CHECK(ops::realsOf(stacked.at("feature/values"), "feature") == std::vector<double>({1, 5, 2, 6, 3, 7, 4, 8}));
  }

  std::printf(failures ? "FAIL test_step_implementations (%d)\n" : "PASS test_step_implementations\n", failures);
  return failures ? 1 : 0;
}
