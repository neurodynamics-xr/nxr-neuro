// THE CELL FORM OF A GAIN ON mu (nxr/spectral_geometry/dirac.h, gainSeries): g(D) of the Hodge-Dirac operator D = d + delta applied to a cochain by a Chebyshev
// series in the pencil (no modes), against the eigenmode route (the dense eigensolve of the small pencil, g(mu_k) on the coefficients) on the unit icosphere:
//   * the 0-, 1- and 2-forms through the D^2 block of their rank (the Hodge Laplacian), and the stacked cells through D itself;
//   * a heat gain exp(-t mu^2) and a band gain on |mu| (meyer_band), both from the shapes library;
//   * the relative error in the mass norm against the order, falling with it; the bound is estimated and covers the spectrum.
#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "mesh_helpers.h"
#include "surface_of.h"
#include "nxr/signal/shapes.h"
#include "nxr/spectral_geometry/dirac.h"

namespace hd = nxr::geometry::hodgedirac;
namespace gt = nxr::spectral::graphtransforms;

namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("  %s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}
double massNorm(const Eigen::MatrixXd& X, const Eigen::VectorXd& mass) { return std::sqrt((X.array().square().colwise() * mass.array()).sum()); }
}  // namespace

int main() {
  std::vector<double> V;
  std::vector<int32_t> F;
  icosphere(2, V, F);
  const auto mesh = surfaceOf(V.data(), static_cast<int>(V.size() / 3), F.data(), static_cast<int>(F.size() / 3));
  const hd::HodgeDirac h = hd::assemble(mesh);
  // the eigenmode route: the whole pencil (K, M) solved densely (962 cells), mass-orthonormal modes, eigenvalues +-mu
  Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> modes{Eigen::MatrixXd(h.K), Eigen::MatrixXd(hd::massMatrix(h))};
  const Eigen::VectorXd mu = modes.eigenvalues();
  const Eigen::MatrixXd Phi = modes.eigenvectors();
  const double muMax = mu.cwiseAbs().maxCoeff();
  std::printf("icosphere level 2: V %d, E %d, F %d; |mu| max %.4f\n", h.nV, h.nE, h.nF, muMax);

  // the gains, from the shapes library (one-member banks): heat exp(-t lambda) at lambda = mu^2, and a band on |mu| between a third and two thirds of |mu|max
  const double t = 1.0 / (muMax * muMax) * 20.0;
  const auto heatOfLambda = nxr::spectral::shapes::gainOf("heat", {{"t", t}});
  const auto bandOfX = nxr::spectral::shapes::gainOf("meyer_band", {{"lo", muMax / 3}, {"hi", 2 * muMax / 3}, {"half_width", 0.5}});
  const std::vector<std::pair<std::string, gt::Gain>> gains{{"heat", [&](double m) { return heatOfLambda(m * m); }},
                                                            {"band", [&](double m) { return bandOfX(std::abs(m)); }}};

  std::vector<bool> bounds, falls;
  std::mt19937 rng(7);
  std::normal_distribution<double> normal;
  const std::vector<int> orders{10, 20, 40, 80, 160};
  std::printf("\nrelative error (mass norm) of the series against the modes, by order\n%-8s %-6s", "cells", "gain");
  for (const int o : orders) std::printf(" %10d", o);
  std::printf("\n");
  for (const int rank : {0, 1, 2, -1}) {
    const int start = rank <= 0 ? 0 : rank == 1 ? h.nV : h.nV + h.nE;
    const int size = rank < 0 ? static_cast<int>(h.K.rows()) : rank == 0 ? h.nV : rank == 1 ? h.nE : h.nF;
    Eigen::MatrixXd x(size, 3);
    for (Eigen::Index i = 0; i < x.size(); ++i) x(i) = normal(rng);
    Eigen::MatrixXd stacked = Eigen::MatrixXd::Zero(h.K.rows(), 3);
    stacked.middleRows(start, size) = x;
    const Eigen::VectorXd mass = h.M.segment(start, size);
    for (const auto& [name, gain] : gains) {
      // exact: Phi g(mu) Phi^T M x, read back on the rank's cells
      Eigen::VectorXd g(mu.size());
      for (Eigen::Index k = 0; k < mu.size(); ++k) g(k) = gain(mu(k));
      const Eigen::MatrixXd exact = (Phi * (g.asDiagonal() * (Phi.transpose() * (h.M.asDiagonal() * stacked)))).middleRows(start, size);
      std::printf("%-8s %-6s", rank < 0 ? "stacked" : (std::to_string(rank) + "-form").c_str(), name.c_str());
      double first = 0, last = 0;
      for (const int order : orders) {
        const hd::GainSeries s = hd::gainSeries(h, rank, order);
        const double error = massNorm(hd::applyGain(s, gain, x) - exact, mass) / massNorm(exact, mass);
        std::printf(" %10.2e", error);
        if (order == orders.front()) {
          first = error;
          if (rank < 0) bounds.push_back(s.series.lmax() >= muMax && s.series.lower() == -s.series.lmax());
          else {
            const auto [stiffness, blockMass] = hd::gainPencil(h, rank);
            Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> block{Eigen::MatrixXd(stiffness), Eigen::MatrixXd(blockMass), Eigen::EigenvaluesOnly};
            bounds.push_back(s.series.lmax() >= block.eigenvalues().maxCoeff());
          }
        }
        last = error;
      }
      std::printf("\n");
      // heat is entire: the series converges geometrically; the Meyer band's edges are smooth but finite-order, so it converges algebraically
      falls.push_back(last < first && last < (name == "heat" ? 1e-10 : 1e-3));
    }
  }
  for (std::size_t i = 0; i < bounds.size(); ++i) expect(bounds[i], "the estimated bound covers the spectrum of the series' pencil (row " + std::to_string(i) + ")");
  for (std::size_t i = 0; i < falls.size(); ++i) expect(falls[i], "the error falls with the order, under the gain's tolerance at 160 (row " + std::to_string(i) + ")");
  // a bound below the spectrum is refused
  bool refused = false;
  try { hd::gainSeries(h, -1, 20, 0.5 * muMax); } catch (const std::invalid_argument&) { refused = true; }
  expect(refused, "a bound below the spectrum is refused");
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED", failures);
  return failures ? 1 : 0;
}
