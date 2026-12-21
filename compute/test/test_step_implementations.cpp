// THE IMPLEMENTATIONS RUN AS STEPS of the statistics and spectral geometry toolboxes, called through the callables bound into the operations library, on
// synthetic arrays with known answers: L-C04 noise_field and delta_field (seeded_values.h), L-F02 eigenmode_gain (one gain of lambda through stored modes).
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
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

  std::printf(failures ? "FAIL test_step_implementations (%d)\n" : "PASS test_step_implementations\n", failures);
  return failures ? 1 : 0;
}
