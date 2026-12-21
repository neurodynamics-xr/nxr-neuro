// optimisation::pcgMatrixFree: the conjugate gradients on a matrix-free system. The 1-D Dirichlet Laplacian (2, -1) with a right side of ones has the exact solution
// x_i = i (n + 1 - i) / 2 (i from 1); the Jacobi preconditioner is the diagonal 2. Also b = 0 and the iteration cap. Synthetic only.
#include <cmath>
#include <iostream>
#include <vector>

#include "nxr/linear_algebra/pcg.h"

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::cerr << "FAIL line " << __LINE__ << ": " #x "\n"; ++failures; } } while (0)

int main() {
  const int n = 40;
  nxr::optimisation::PcgMatrixFree system;
  system.apply = [&](const std::vector<double>& x, std::vector<double>& y) {
    for (int i = 0; i < n; ++i) y[i] = 2 * x[i] - (i > 0 ? x[i - 1] : 0) - (i + 1 < n ? x[i + 1] : 0);
  };
  system.precondition = [&](const std::vector<double>& r, std::vector<double>& z) { for (int i = 0; i < n; ++i) z[i] = r[i] / 2; };
  system.dot = [&](const std::vector<double>& a, const std::vector<double>& b) { double s = 0; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s; };
  nxr::optimisation::PcgOptions options;
  options.tolerance = 1e-12;
  options.maxIterations = 500;
  nxr::optimisation::PcgInfo info;
  const std::vector<double> x = nxr::optimisation::pcgMatrixFree(system, std::vector<double>(n, 1.0), options, &info);
  double worst = 0;
  for (int i = 1; i <= n; ++i) worst = std::max(worst, std::abs(x[i - 1] - 0.5 * i * (n + 1 - i)));
  CHECK(worst < 1e-8 && info.converged && info.iterations <= n + 1);     // exact in at most n steps in exact arithmetic
  nxr::optimisation::PcgInfo zero;
  const std::vector<double> none = nxr::optimisation::pcgMatrixFree(system, std::vector<double>(n, 0.0), options, &zero);
  CHECK(none == std::vector<double>(n, 0.0) && zero.iterations == 0 && zero.residual == 0);
  options.maxIterations = 3;
  nxr::optimisation::PcgInfo capped;
  nxr::optimisation::pcgMatrixFree(system, std::vector<double>(n, 1.0), options, &capped);
  CHECK(capped.iterations == 3 && !capped.converged);
  if (failures) return 1;
  std::cout << "pcg matrix free: ok\n";
  return 0;
}
