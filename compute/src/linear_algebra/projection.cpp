// nxr::core — projections of channels (linear_algebra/projection.h).
#include "nxr/linear_algebra/projection.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace nxr::core {

namespace {
using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
}  // namespace

std::vector<double> complement_projector(const std::vector<std::vector<double>>& vectors, std::size_t n, bool unit_norm, double relative_floor, double zero_below) {
  const Eigen::Index k = static_cast<Eigen::Index>(vectors.size()), rows = static_cast<Eigen::Index>(n);
  Eigen::MatrixXd stacked(rows, k);                                           // V [n x k]
  bool any = false;
  for (Eigen::Index a = 0; a < k; ++a) {
    std::vector<double> c = vectors[static_cast<std::size_t>(a)];
    if (c.size() != n) throw std::invalid_argument("complement_projector: a vector of " + std::to_string(c.size()) + " values, not " + std::to_string(n));
    if (unit_norm) {
      double s = 0;
      for (double x : c) s += x * x;
      s = std::sqrt(s);
      if (s > 0) for (double& x : c) x /= s;
    }
    for (Eigen::Index r = 0; r < rows; ++r) { stacked(r, a) = c[static_cast<std::size_t>(r)]; any = any || c[static_cast<std::size_t>(r)] != 0.0; }
  }
  if (!any) return {};
  const Eigen::MatrixXd gram = stacked.transpose() * stacked;                 // V^T V [k x k]
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(gram);
  if (eigen.info() != Eigen::Success) throw std::runtime_error("complement_projector: the eigen-decomposition of V^T V did not converge");
  RowMajor projector = RowMajor::Identity(rows, rows);
  // the eigenvalues ascend: the largest singular value is the last one's root
  const double largest = std::sqrt(std::max(eigen.eigenvalues()(k - 1), 0.0));
  for (Eigen::Index j = k - 1; j >= 0; --j) {
    const double singular = std::sqrt(std::max(eigen.eigenvalues()(j), 0.0));
    if (!(singular >= relative_floor * largest) || singular == 0.0) break;    // the linearly dependent vectors: a singular value below the floor
    Eigen::VectorXd direction = stacked * eigen.eigenvectors().col(j) / singular;   // U[:, j] = V e_j / s_j
    if (zero_below > 0) for (Eigen::Index r = 0; r < rows; ++r) if (std::fabs(direction(r)) < zero_below) direction(r) = 0.0;
    projector.noalias() -= direction * direction.transpose();
  }
  return std::vector<double>(projector.data(), projector.data() + projector.size());
}

std::vector<double> composed_projectors(const std::vector<std::vector<double>>& projectors, std::size_t n) {
  if (projectors.empty()) return {};
  const Eigen::Index rows = static_cast<Eigen::Index>(n);
  for (const auto& p : projectors) if (p.size() != n * n) throw std::invalid_argument("composed_projectors: a projector that is not " + std::to_string(n) + " x " + std::to_string(n));
  RowMajor product = Eigen::Map<const RowMajor>(projectors.front().data(), rows, rows);
  for (std::size_t i = 1; i < projectors.size(); ++i) product = Eigen::Map<const RowMajor>(projectors[i].data(), rows, rows) * product;
  return std::vector<double>(product.data(), product.data() + product.size());
}

LowRankComplement low_rank_complement(const std::vector<double>& projector, std::int64_t channels) {
  const std::int64_t C = channels;
  if (C < 0 || projector.size() != static_cast<std::size_t>(C * C)) throw std::invalid_argument("low_rank_complement: the projector is " + std::to_string(C) + " x " + std::to_string(C));
  LowRankComplement out;
  out.channels = C;
  std::vector<double> D(static_cast<std::size_t>(C * C));                    // D = I - P
  for (std::int64_t i = 0; i < C; ++i)
    for (std::int64_t l = 0; l < C; ++l) D[static_cast<std::size_t>(i * C + l)] = (i == l ? 1.0 : 0.0) - projector[static_cast<std::size_t>(i * C + l)];
  out.kept.assign(static_cast<std::size_t>(C), 1);
  double largest = 0;
  for (std::int64_t l = 0; l < C; ++l) {
    double s = 0;
    bool touched = false;
    for (std::int64_t i = 0; i < C; ++i) {
      const double v = D[static_cast<std::size_t>(i * C + l)];
      s += v * v;
      if (v != 0.0) { touched = true; out.kept[static_cast<std::size_t>(i)] = 0; }
    }
    if (touched) out.touched.push_back(static_cast<std::int32_t>(l));
    largest = std::max(largest, std::sqrt(s));
  }
  std::vector<std::vector<double>> basis;                                     // the columns of Q, each [C]
  for (const std::int32_t l : out.touched) {
    std::vector<double> q(static_cast<std::size_t>(C));
    for (std::int64_t i = 0; i < C; ++i) q[static_cast<std::size_t>(i)] = D[static_cast<std::size_t>(i * C + l)];
    for (int pass = 0; pass < 2; ++pass)
      for (const auto& b : basis) {
        double dot = 0;
        for (std::int64_t i = 0; i < C; ++i) dot += b[static_cast<std::size_t>(i)] * q[static_cast<std::size_t>(i)];
        for (std::int64_t i = 0; i < C; ++i) q[static_cast<std::size_t>(i)] -= dot * b[static_cast<std::size_t>(i)];
      }
    double norm = 0;
    for (const double v : q) norm += v * v;
    norm = std::sqrt(norm);
    if (norm <= 1e-10 * largest) continue;
    for (double& v : q) v /= norm;
    basis.push_back(std::move(q));
  }
  const std::int64_t r = static_cast<std::int64_t>(basis.size());
  out.rank = r;
  out.basis.assign(static_cast<std::size_t>(C * r), 0.0);
  out.coefficients.assign(static_cast<std::size_t>(r * C), 0.0);
  for (std::int64_t k = 0; k < r; ++k) {
    for (std::int64_t i = 0; i < C; ++i) out.basis[static_cast<std::size_t>(i * r + k)] = basis[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)];
    for (const std::int32_t l : out.touched) {
      double s = 0;
      for (std::int64_t i = 0; i < C; ++i) s += basis[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] * D[static_cast<std::size_t>(i * C + l)];
      out.coefficients[static_cast<std::size_t>(k * C + l)] = s;
    }
  }
  return out;
}

void apply_low_rank_projection(const LowRankComplement& factor, const std::function<void(std::int64_t, double*)>& read_row, const std::vector<std::int64_t>& rows,
                               std::int64_t samples, double* out) {
  const std::int64_t C = factor.channels, r = factor.rank, n = samples;
  // R x [r x samples]: the touched channels read once and taken into the rank's coefficients
  std::vector<double> coefficients(static_cast<std::size_t>(r * n), 0.0), x(static_cast<std::size_t>(n));
  for (const std::int32_t l : factor.touched) {
    read_row(l, x.data());
    for (std::int64_t k = 0; k < r; ++k) {
      const double c = factor.coefficients[static_cast<std::size_t>(k * C + l)];
      if (c == 0.0) continue;
      double* y = coefficients.data() + static_cast<std::size_t>(k * n);
      for (std::int64_t t = 0; t < n; ++t) y[t] += c * x[static_cast<std::size_t>(t)];
    }
  }
  for (std::size_t i = 0; i < rows.size(); ++i) {
    double* destination = out + static_cast<std::size_t>(i) * static_cast<std::size_t>(n);
    const std::int64_t row = rows[i];
    read_row(row, destination);
    if (factor.kept[static_cast<std::size_t>(row)]) continue;
    for (std::int64_t k = 0; k < r; ++k) {
      const double q = factor.basis[static_cast<std::size_t>(row * r + k)];
      if (q == 0.0) continue;
      const double* y = coefficients.data() + static_cast<std::size_t>(k * n);
      for (std::int64_t t = 0; t < n; ++t) destination[t] -= q * y[t];
    }
  }
}

}  // namespace nxr::core
