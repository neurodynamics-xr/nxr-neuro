// independent_count and independent_level (select/independence.h) on synthetic gains: a box of n unit gains holds n independent values, a taper fewer, the joint
// (mode, bin) table the product of its two axes' counts, the level round(log2 count) clipped to the grid's depth, and every refusal.
#include <cmath>
#include <iostream>
#include <string>

#include "nxr/select/independence.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)
using namespace nxr::select;

namespace {
template <class F> bool throws(F f, const std::string& part) {
  try { f(); } catch (const std::invalid_argument& e) { return std::string(e.what()).find(part) != std::string::npos; }
  return false;
}
}  // namespace

int main() {
  for (int n : {1, 5, 64, 1000}) EXPECT(std::abs(independent_count(Eigen::VectorXd::Ones(n)) - n) < 1e-12, "a box of " + std::to_string(n) + " unit gains holds " + std::to_string(n));
  EXPECT(std::abs(independent_count(Eigen::VectorXd::Constant(40, 7.5)) - 40) < 1e-12, "the gains are normalised to a peak of 1");
  EXPECT(std::abs(independent_count(Eigen::VectorXd::Constant(8, -3.0)) - 8) < 1e-12, "the sign of a gain does not count");
  Eigen::VectorXd ramp(5); ramp << 0, 0.5, 1, 0.5, 0;
  EXPECT(std::abs(independent_count(ramp) - 1.5) < 1e-12, "a triangle of peak 1 holds 1 + 2 x 0.25");
  Eigen::VectorXd zeros_around(10); zeros_around << 0, 0, 1, 1, 1, 1, 0, 0, 0, 0;
  EXPECT(std::abs(independent_count(zeros_around) - 4) < 1e-12, "zeros count nothing");

  // the joint table: gains on 8 modes and 16 bins, separable: the product of the axes' counts, as the joint count over (mode, bin)
  const Eigen::VectorXd modes = Eigen::VectorXd::Ones(8), bins = Eigen::VectorXd::Ones(16);
  Eigen::MatrixXd joint = modes * bins.transpose();
  Eigen::VectorXd flat = Eigen::Map<Eigen::VectorXd>(joint.data(), joint.size());
  EXPECT(std::abs(independent_count(flat) - 128) < 1e-12, "a joint box of 8 modes x 16 bins holds 128");
  EXPECT(independent_level(flat, 20) == 7, "its level is log2(128) = 7");

  EXPECT(independent_level(Eigen::VectorXd::Ones(64), 10) == 6, "64 unit gains: level 6");
  EXPECT(independent_level(Eigen::VectorXd::Ones(1), 10) == 0, "one value: level 0");
  EXPECT(independent_level(Eigen::VectorXd::Ones(100), 10) == 7, "100 values: log2 = 6.64, rounds to 7");
  EXPECT(independent_level(Eigen::VectorXd::Ones(90), 10) == 6, "90 values: log2 = 6.49, rounds to 6");
  EXPECT(independent_level(Eigen::VectorXd::Ones(1 << 12), 9) == 9, "the level is clipped to the grid's depth");
  EXPECT(independent_level(Eigen::VectorXd::Ones(1 << 12), 0) == 0, "a depth of 0 gives level 0");

  EXPECT(throws([] { independent_count(Eigen::VectorXd()); }, "no gains"), "no gains are refused");
  EXPECT(throws([] { independent_count(Eigen::VectorXd::Zero(4)); }, "zero"), "all-zero gains are refused");
  EXPECT(throws([] { Eigen::VectorXd g(2); g << 1, std::nan(""); independent_count(g); }, "finite"), "a non-finite gain is refused");
  EXPECT(throws([] { independent_level(Eigen::VectorXd::Ones(4), -1); }, "depth"), "a negative depth is refused");

  std::cout << (failures ? "FAIL" : "PASS") << " test_independence\n";
  return failures ? 1 : 0;
}
