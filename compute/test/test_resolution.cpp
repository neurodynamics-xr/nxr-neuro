// THE RESOLUTION OF A LINEAR ESTIMATE (nxr/linear_algebra/resolution.h), on random synthetic maps: the point spreads are R's columns and the cross-talk R's rows (R = K G formed here only to
// check); a minimum-norm read-back of a full-rank G in the noiseless limit resolves every source (R = I); wrong sizes and indices are refused.
#include <random>
#include <stdexcept>

#include "check.h"
#include "nxr/linear_algebra/resolution.h"

int main() {
  std::mt19937 rng(3);
  std::normal_distribution<double> nd(0, 1);
  Eigen::MatrixXd G(7, 5), K(5, 7);
  for (Eigen::Index i = 0; i < G.size(); ++i) G.data()[i] = nd(rng);
  for (Eigen::Index i = 0; i < K.size(); ++i) K.data()[i] = nd(rng);
  const Eigen::MatrixXd R = K * G;
  const Eigen::MatrixXd ps = nxr::operators::pointSpread(K, G, {4, 0});
  CHECK((ps.col(0) - R.col(4)).norm() < 1e-12 && (ps.col(1) - R.col(0)).norm() < 1e-12);
  const Eigen::MatrixXd ct = nxr::operators::crossTalk(K, G, {2});
  CHECK((ct.row(0) - R.row(2)).norm() < 1e-12);
  const Eigen::MatrixXd Kmn = (G.transpose() * G).ldlt().solve(G.transpose());   // the minimum-norm read-back of a full-column-rank G, no regularisation
  CHECK((nxr::operators::pointSpread(Kmn, G, {0, 1, 2, 3, 4}) - Eigen::MatrixXd::Identity(5, 5)).norm() < 1e-9);
  bool threw = false;
  try { nxr::operators::pointSpread(K, G, {5}); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw);
  threw = false;
  try { nxr::operators::crossTalk(G, G, {0}); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw);
  return nxrtest::finish("test_resolution");
}
