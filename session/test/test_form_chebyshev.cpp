// THE FORM `chebyshev` (L-F02; nxr/session/describe.h): a gain on mu of the Hodge-Dirac operator applied to a k-form through the session, as a Chebyshev series in
// the D^2 block of its rank (the Hodge Laplacian; nxr/spectral_geometry/dirac.h, gainSeries), against compute's series and the eigenmode route on the icosphere:
//   * the 0-, 1- and 2-forms, a heat gain and a Meyer band on |mu| (the shapes library), orders 10 to 160: the session's result is compute's to rounding, and
//     its error against the modes is the compute test's (test_dirac_gain_series);
//   * the document states every parameter and runs on the CPU only; check_fits refuses a mass of another length, an interval upside down, a missing order.
#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "mesh_helpers.h"
#include "surface_of.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"
#include "nxr/signal/shapes.h"
#include "nxr/spectral_geometry/dirac.h"

namespace cl = nxr::io::classes;
namespace hd = nxr::geometry::hodgedirac;
namespace gt = nxr::spectral::graphtransforms;
using nxr::io::Json;
using namespace nxr::session;

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("  %s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}
template <typename T>
std::shared_ptr<const cl::ArraySource> source(std::vector<T> v, std::vector<std::int64_t> shape) { return cl::memory_source(std::move(v), std::move(shape)); }
std::vector<double> rowMajor(const Eigen::MatrixXd& X) {
  std::vector<double> v(static_cast<std::size_t>(X.size()));
  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(v.data(), X.rows(), X.cols()) = X;
  return v;
}
// the series' operator of a rank as a function operator of the form: its stiffness in compressed rows, its mass, its coefficients for the gain
std::shared_ptr<cl::Operator> seriesOperator(const hd::GainSeries& s, const hd::HodgeDirac& h, const gt::Gain& gain, const std::shared_ptr<cl::Manifold>& surface, Json params = Json()) {
  const auto [stiffness, mass] = hd::gainPencil(h, s.rank);
  Eigen::SparseMatrix<double, Eigen::RowMajor, std::int32_t> rows(stiffness);
  rows.makeCompressed();
  const Eigen::VectorXd c = hd::gainCoefficients(s, gain);
  std::vector<std::int32_t> indptr(rows.outerIndexPtr(), rows.outerIndexPtr() + rows.rows() + 1), indices(rows.innerIndexPtr(), rows.innerIndexPtr() + rows.nonZeros());
  std::vector<double> data(rows.valuePtr(), rows.valuePtr() + rows.nonZeros()), m(static_cast<std::size_t>(mass.rows())), coefficients(c.data(), c.data() + c.size());
  for (Eigen::Index i = 0; i < mass.rows(); ++i) m[static_cast<std::size_t>(i)] = mass.coeff(i, i);
  if (params.is_null()) params = Json{{"lower", s.series.lower()}, {"upper", s.series.lmax()}, {"order", s.series.order()}};
  const std::string cell = std::to_string(s.rank);
  const auto n = static_cast<std::int64_t>(indptr.size()) - 1, nnz = static_cast<std::int64_t>(data.size());
  return cl::Operator::function("chebyshev", surface, surface, params,
                                {{"indptr", source(indptr, {n + 1})}, {"indices", source(indices, {nnz})}, {"data", source(data, {nnz})}, {"mass", source(m, {n})},
                                 {"coefficients", source(coefficients, {static_cast<std::int64_t>(coefficients.size())})}},
                                "gain series", cell, cell);
}
}  // namespace

int main() {
  std::vector<double> V;
  std::vector<int32_t> F;
  icosphere(2, V, F);
  const auto mesh = surfaceOf(V.data(), static_cast<int>(V.size() / 3), F.data(), static_cast<int>(F.size() / 3));
  const hd::HodgeDirac h = hd::assemble(mesh);
  // the surface with its edges named (their count is the 1-forms' cells): the icosphere is Delaunay, so the intrinsic edges are the mesh's
  std::vector<std::int32_t> edges;
  {
    std::set<std::pair<int, int>> seen;
    for (std::size_t f = 0; f < F.size(); f += 3)
      for (int k = 0; k < 3; ++k) {
        const int a = F[f + static_cast<std::size_t>(k)], b = F[f + static_cast<std::size_t>((k + 1) % 3)];
        if (seen.insert({std::min(a, b), std::max(a, b)}).second) { edges.push_back(std::min(a, b)); edges.push_back(std::max(a, b)); }
      }
  }
  const auto edgeCount = static_cast<std::int64_t>(edges.size() / 2);
  const auto surface = cl::Manifold::surface(source(V, {static_cast<std::int64_t>(V.size() / 3), 3}), source(std::vector<std::int32_t>(F.begin(), F.end()), {static_cast<std::int64_t>(F.size() / 3), 3}),
                                             "icosphere", nullptr, Json(), Json(), "", source(edges, {edgeCount, 2}));
  Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> modes{Eigen::MatrixXd(h.K), Eigen::MatrixXd(hd::massMatrix(h))};
  const Eigen::VectorXd mu = modes.eigenvalues();
  const Eigen::MatrixXd Phi = modes.eigenvectors();
  const double muMax = mu.cwiseAbs().maxCoeff();
  const auto heatOfLambda = nxr::spectral::shapes::gainOf("heat", {{"t", 20.0 / (muMax * muMax)}});
  const auto bandOfX = nxr::spectral::shapes::gainOf("meyer_band", {{"lo", muMax / 3}, {"hi", 2 * muMax / 3}, {"half_width", 0.5}});
  const std::vector<std::pair<std::string, gt::Gain>> gains{{"heat", [&](double m) { return heatOfLambda(m * m); }}, {"band", [&](double m) { return bandOfX(std::abs(m)); }}};
  const std::vector<int> orders{10, 20, 40, 80, 160};

  std::printf("relative error (mass norm) through the session against the modes, by order\n%-7s %-5s", "cells", "gain");
  for (const int o : orders) std::printf(" %10d", o);
  std::printf("\n");
  double worstAgainstCompute = 0;
  bool documented = true;
  for (const int rank : {0, 1, 2}) {
    const int start = rank == 0 ? 0 : rank == 1 ? h.nV : h.nV + h.nE, size = rank == 0 ? h.nV : rank == 1 ? h.nE : h.nF;
    Eigen::MatrixXd x(size, 3);
    for (Eigen::Index i = 0; i < x.rows(); ++i)
      for (Eigen::Index j = 0; j < 3; ++j) x(i, j) = std::sin(0.37 * static_cast<double>(i) + 1.3 * static_cast<double>(j)) + std::cos(0.011 * static_cast<double>(i * i));
    Eigen::MatrixXd stacked = Eigen::MatrixXd::Zero(h.K.rows(), 3);
    stacked.middleRows(start, size) = x;
    const Eigen::VectorXd mass = h.M.segment(start, size);
    const auto massNorm = [&](const Eigen::MatrixXd& X) { return std::sqrt((X.array().square().colwise() * mass.array()).sum()); };
    const auto field = cl::Field::made(surface, source(rowMajor(x), {size, 3}), "x", "scalar", "", "", rank);
    for (const auto& [name, gain] : gains) {
      Eigen::VectorXd g(mu.size());
      for (Eigen::Index k = 0; k < mu.size(); ++k) g(k) = gain(mu(k));
      const Eigen::MatrixXd exact = (Phi * (g.asDiagonal() * (Phi.transpose() * (h.M.asDiagonal() * stacked)))).middleRows(start, size);
      std::printf("%d-form  %-5s", rank, name.c_str());
      for (const int order : orders) {
        const hd::GainSeries s = hd::gainSeries(h, rank, order);
        const Composition graph{{field}, {{seriesOperator(s, h, gain, surface), {{"x", field->id()}}, "y", "y"}}, {"y"}};
        if (order == orders.front()) {
          const Json op = describe(graph).document.at("operators").at(0);
          documented = documented && op.at("form") == "chebyshev" && op.at("library") == "L-F02" && op.at("cpu_only") == true && op.at("params").at("order") == order;
        }
        const auto held = execute(graph);
        const auto bytes = std::dynamic_pointer_cast<cl::Field>(held.at("y"))->array("values")->read();
        Eigen::MatrixXd y(size, 3);
        y = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(reinterpret_cast<const double*>(bytes.data()), size, 3);
        const Eigen::MatrixXd compute = hd::applyGain(s, gain, x);
        worstAgainstCompute = std::max(worstAgainstCompute, massNorm(y - compute) / massNorm(compute));
        std::printf(" %10.2e", massNorm(y - exact) / massNorm(exact));
      }
      std::printf("\n");
    }
  }
  expect(worstAgainstCompute < 1e-12, "the session's form is compute's series to rounding (worst " + std::to_string(worstAgainstCompute) + ")");
  expect(documented, "the document states the form, its library row L-F02, its order, and the CPU engine only");

  // refusals, on attributes only
  const hd::GainSeries s = hd::gainSeries(h, 0, 10);
  const auto field = cl::Field::made(surface, source(std::vector<double>(static_cast<std::size_t>(h.nV), 1.0), {h.nV, 1}), "ones", "scalar", "", "", 0);
  const auto refuses = [&](const std::shared_ptr<cl::Operator>& op, const std::shared_ptr<cl::Field>& on) {
    try { check_fits(Composition{{on}, {{op, {{"x", on->id()}}, "", ""}}, {}}); } catch (const std::invalid_argument& e) { std::printf("    refused: %s\n", e.what()); return true; }
    return false;
  };
  const auto onEdges = cl::Field::made(surface, source(std::vector<double>(static_cast<std::size_t>(h.nE), 1.0), {h.nE, 1}), "edges", "scalar", "", "", 1);
  expect(refuses(seriesOperator(s, h, gains[0].second, surface), onEdges), "a 0-form series on a 1-form (its mass of another length) is refused");
  expect(refuses(seriesOperator(s, h, gains[0].second, surface, Json{{"lower", 1.0}, {"upper", 0.0}, {"order", 10}}), field), "an interval upside down is refused");
  expect(refuses(seriesOperator(s, h, gains[0].second, surface, Json{{"lower", 0.0}, {"upper", 1.0}}), field), "a missing order is refused");
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED", failures);
  return failures ? 1 : 0;
}
