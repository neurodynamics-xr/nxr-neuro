// nxr::geometry::lattice_sheets: the sheet detector on a synthetic curved dark sheet, against its golden (golden/sheet_detector_golden.txt, golden/gen_sheet_detector.py: the gap-width
// prototype's formulas in numpy and scipy). The chain is the pipeline's: the 24^3 volume's spectrum, read at 48^3 points, clipped at the grey-matter level, its spectrum, a bank of six
// log-Gabor levels (order 1) -> sheetPosition; a Hessian of one scale (order 2) -> the largest eigenvalue, a Gaussian low-pass (order 0) -> sheetWidth.
//   the positions are the golden's exactly; the congruency and the score agree to 1e-8, the width to 1e-6; and the truth: the widths recovered at the ridge are near the sheet's width.
//   clip is a minimum; refusals.
#include "check.h"
#include "nxr/geometry/lattice_pointwise.h"
#include "nxr/geometry/lattice_sheets.h"
#include "nxr/geometry/lattice_spectrum.h"

#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <tuple>

namespace ls = nxr::geometry::lattice_spectrum;
namespace lp = nxr::geometry::lattice_pointwise;
namespace lsh = nxr::geometry::lattice_sheets;

namespace {
const ls::Counts kSource{24, 24, 24}, kRead{48, 48, 48};
const ls::Spacing kSourceStep{1, 1, 1}, kReadStep{0.5, 0.5, 0.5};
constexpr double kPi = 3.14159265358979323846;

std::vector<double> phantom(double width, double centre, double bend, double sigma_b) {
  std::vector<double> v(static_cast<std::size_t>(ls::voxels(kSource)));
  const double s = std::sqrt(2.0) * sigma_b;
  for (int i = 0; i < 24; ++i)
    for (int j = 0; j < 24; ++j)
      for (int k = 0; k < 24; ++k) {
        const double c = centre + bend * std::sin(2 * kPi * j / 24.0), a = c - width / 2, b = c + width / 2;
        v[static_cast<std::size_t>((i * 24 + j) * 24 + k)] = 0.62 + (0.20 - 0.62) * 0.5 * (std::erf((i - a) / s) - std::erf((i - b) / s));
      }
  return v;
}

void the_detector_against_its_golden() {
  std::ifstream in(std::string(NXR_TEST_GOLDEN_DIR) + "/sheet_detector_golden.txt");
  CHECK(in.good());
  std::string line;
  double width = 0, centre = 0, bend = 0, sigma_b = 0, reference_sigma = 0;
  std::map<std::tuple<int, int, int>, std::array<double, 3>> golden;
  while (std::getline(in, line)) {
    std::istringstream words(line);
    std::string head;
    words >> head;
    if (head == "#") {
      std::string a;
      words >> a;
      if (a == "counts") {
        std::string t;
        int n, r;
        words >> n >> t >> r >> t >> width >> t >> centre >> t >> bend >> t >> sigma_b >> t >> reference_sigma;
      }
    } else if (head == "p") {
      int i, j, k;
      double pc, sc, w;
      words >> i >> j >> k >> pc >> sc >> w;
      golden[{i, j, k}] = {pc, sc, w};
    }
  }
  CHECK(golden.size() > 100 && width == 1.0);

  // the chain
  const auto source = ls::forward(phantom(width, centre, bend, sigma_b), kSource);
  std::vector<double> fine = ls::inverse(ls::embed(source, kSource, kRead), kRead);
  for (double& v : fine) v = std::min(v, 0.62);   // clip L-P02
  const auto spectrum = ls::forward(fine, kRead);
  std::vector<ls::BankMember> members;
  for (const double wavelength : {2.0, 2.5, 3.2, 4.0, 5.0, 6.3}) members.push_back({"log_gabor", {{"centre", 1.0 / wavelength}, {"kappa", 0.55}}, 1.0});
  const auto bank = ls::readBank(spectrum, kRead, kReadStep, kRead, members, 1);
  std::vector<double> noise;
  for (const auto& m : members) noise.push_back(ls::bandGain(m, kSource, kSourceStep));
  lsh::SheetPositionOptions options;
  options.noise_sigma = 0.003;
  options.noise_multiple = 3.0;
  options.regularisation = 1e-3;
  options.energy_tie_break = 1e-3;
  options.structure_sigma = 1.0;
  options.suppression_step = 0.5;
  options.congruency_threshold = 0.02;
  const auto where = lsh::sheetPosition(bank.values[0], {bank.values[1], bank.values[2], bank.values[3]}, noise, 6, kRead, kReadStep, options);
  // the Hessian at the reference scale (the Riesz transform twice of lambda e^(-lambda s^2 / 2), un-normalised) and the low-pass: banks of the shared library
  const double t = 0.5 * reference_sigma * reference_sigma;
  const auto hessian = ls::readBank(spectrum, kRead, kReadStep, kRead, {{"mexhat_scale", {{"t", t}}, 1.0 / t}}, 2);
  const auto eigen = lp::symmetricEigen({hessian.values[0], hessian.values[1], hessian.values[2], hessian.values[3], hessian.values[4], hessian.values[5]}, ls::voxels(kRead));
  const auto lowpass = ls::readBank(spectrum, kRead, kReadStep, kRead, {{"heat", {{"t", 0.5 * 0.6 * 0.6}}, 1.0}}, 0).values[0];
  lsh::SheetWidthOptions widths;
  widths.reference_sigma = reference_sigma;
  widths.blur_sigma = sigma_b;
  widths.outside_ratio = 0.20 / 0.62;
  widths.probe_distance = 1.6;
  widths.minimum_contrast = 1e-3;
  widths.lookup_points = 400;
  const auto measured = lsh::sheetWidth(where.position, where.normal, eigen.largest, lowpass, kRead, kReadStep, widths);

  std::int64_t found = 0, missing = 0, extra = 0;
  double worst_congruency = 0, worst_score = 0, worst_width = 0, mean_width = 0;
  for (int i = 0; i < 48; ++i)
    for (int j = 0; j < 48; ++j)
      for (int k = 0; k < 48; ++k) {
        const std::size_t v = static_cast<std::size_t>((i * 48 + j) * 48 + k);
        const auto g = golden.find({i, j, k});
        if (where.position[v]) ++found;
        if (where.position[v] && g == golden.end()) ++extra;
        if (!where.position[v] && g != golden.end()) ++missing;
        if (where.position[v] && g != golden.end()) {
          worst_congruency = std::max(worst_congruency, std::abs(where.congruency[v] - g->second[0]));
          worst_score = std::max(worst_score, std::abs(where.score[v] - g->second[1]));
          worst_width = std::max(worst_width, std::abs(measured[v] - g->second[2]));
          mean_width += measured[v];
        }
      }
  std::printf("  positions: %lld here, %lld missing, %lld extra; worst congruency %.2e, score %.2e, width %.2e; mean width %.3f\n", static_cast<long long>(found), static_cast<long long>(missing),
              static_cast<long long>(extra), worst_congruency, worst_score, worst_width, mean_width / static_cast<double>(found));
  CHECK_EQ(missing, 0);
  CHECK_EQ(extra, 0);
  CHECK(worst_congruency < 1e-8 && worst_score < 1e-8 && worst_width < 1e-6);
  // the truth: the sheet is 1 mm wide, and the widths at the ridge are near it
  CHECK(std::abs(mean_width / static_cast<double>(found) - width) < 0.1);
  // off the position the width is not a number
  CHECK(std::isnan(measured[0]));
}

void clip_is_a_minimum_and_refusals() {
  const auto c = lsh::clip({0.1, 0.5, 0.9}, 0.5);
  CHECK(c[0] == 0.1 && c[1] == 0.5 && c[2] == 0.5);
  auto refused = [](auto&& fn) { try { fn(); } catch (const std::invalid_argument&) { return true; } return false; };
  const ls::Counts n{4, 4, 4};
  const std::vector<double> none;
  CHECK(refused([&] { lsh::sheetPosition(none, {none, none, none}, {}, 1, n, {1, 1, 1}, {}); }));
  lsh::SheetWidthOptions options;
  CHECK(refused([&] { lsh::sheetWidth({}, {none, none, none}, none, none, n, {1, 1, 1}, options); }));
}
}  // namespace

int main() { the_detector_against_its_golden(); clip_is_a_minimum_and_refusals(); return nxrtest::finish("test_lattice_sheets"); }
