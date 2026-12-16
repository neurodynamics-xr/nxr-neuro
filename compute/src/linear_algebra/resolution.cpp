// nxr::operators — the resolution of a linear estimate: point spread (columns of K G) and cross-talk (rows of K G).
#include "nxr/linear_algebra/resolution.h"

#include <stdexcept>
#include <string>

namespace nxr::operators {
namespace {
void check(const Eigen::MatrixXd& K, const Eigen::MatrixXd& G, const std::vector<Eigen::Index>& at, Eigen::Index n, const char* what) {
  if (K.cols() != G.rows()) throw std::invalid_argument("resolution: K reads " + std::to_string(K.cols()) + " measurements, G makes " + std::to_string(G.rows()));
  for (const auto i : at)
    if (i < 0 || i >= n) throw std::invalid_argument(std::string("resolution: ") + what + " " + std::to_string(i) + " is not one of " + std::to_string(n));
}
}  // namespace

Eigen::MatrixXd pointSpread(const Eigen::MatrixXd& K, const Eigen::MatrixXd& G, const std::vector<Eigen::Index>& columns) {
  check(K, G, columns, G.cols(), "source");
  Eigen::MatrixXd Gc(G.rows(), static_cast<Eigen::Index>(columns.size()));
  for (std::size_t j = 0; j < columns.size(); ++j) Gc.col(static_cast<Eigen::Index>(j)) = G.col(columns[j]);
  return K * Gc;
}

Eigen::MatrixXd crossTalk(const Eigen::MatrixXd& K, const Eigen::MatrixXd& G, const std::vector<Eigen::Index>& rows) {
  check(K, G, rows, K.rows(), "estimate");
  Eigen::MatrixXd Kr(static_cast<Eigen::Index>(rows.size()), K.cols());
  for (std::size_t i = 0; i < rows.size(); ++i) Kr.row(static_cast<Eigen::Index>(i)) = K.row(rows[i]);
  return Kr * G;
}

}  // namespace nxr::operators
