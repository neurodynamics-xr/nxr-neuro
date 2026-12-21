// the tile flux and circulation (the weak forms nxr::geometry::weakDivergence / weakCurl summed over each tile by nxr::selection::reduce, the area the barycentric mass) against nxr's measure.integrals (golden: test/golden/integrals_golden.txt, gen_integrals_golden.py; synthetic closed icosphere and folded plane):
// the face field, the lumped vertex areas, and each tile's flux and circulation per frame to rounding; additive over tiles (a merged labelling's integral is the sum);
// a closed surface's tiles together have no net outflow; refusals (NaN, wrong size). And the INTRINSIC form (nxr::intrinsic::vertexOutflow / vertexCirculation summed over a tile's vertices by nxr::selection::reduce, the exact tile integrals of a 1-form on the
// complex): the circulation of a gradient is 0, the flux of d0 f over all the tiles of a closed surface is 0, a parent's flux is the sum of its children's, and for a smooth f it agrees with the extrinsic
// flux of the sharpened field (the weak form) to a few percent.
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/exterior_calculus/weak_forms.h"
#include "nxr/grids/reduce.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"

// a tile's integral is the SUM of the pointwise vertex form over the tile's vertices: the measures `outflow` and `circulation`, `reduce` with measure sum (a negative code is in no tile)
static Eigen::VectorXd tileSum(const Eigen::VectorXd& vertexForm, const std::int32_t* codes, int nCodes) {
  nxr::selection::MemberOfElement m;
  m.member_of.assign(codes, codes + vertexForm.size());
  m.members = nCodes;
  std::vector<double> v(vertexForm.data(), vertexForm.data() + vertexForm.size());
  nxr::selection::Ingredients g(1, nCodes);
  nxr::selection::Request r;
  r.measures = {"sum"};
  nxr::selection::reduce(g, v.data(), 1, static_cast<std::int64_t>(v.size()), m, nullptr, r);
  Eigen::VectorXd out(nCodes);
  for (int k = 0; k < nCodes; ++k) out(k) = g.sum[static_cast<std::size_t>(k)];
  return out;
}

// the tile integrals of a vertex field: the weak form per vertex, summed over each tile (a measurement over the partition)
static Eigen::MatrixXd tileForm(const Eigen::MatrixXd& pointwise, const std::int32_t* codes, int nCodes) {
  Eigen::MatrixXd out(nCodes, pointwise.cols());
  for (Eigen::Index t = 0; t < pointwise.cols(); ++t) out.col(t) = tileSum(pointwise.col(t), codes, nCodes);
  return out;
}

static int fails = 0;
#define EXPECT(c, m) do { if (!(c)) { ++fails; std::cout << "  [FAIL] " << m << "\n"; } } while (0)

namespace {
std::vector<double> nums(std::istringstream& s) { std::vector<double> v; double x; while (s >> x) v.push_back(x); return v; }
double relmax(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return 1e30;
  double e = 0, sc = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { e = std::max(e, std::abs(a[i] - b[i])); sc = std::max(sc, std::abs(b[i])); }
  return sc > 0 ? e / sc : e;
}
struct Case { std::string tag; int nV = 0, nF = 0, T = 0, tiles = 0; std::map<std::string, std::vector<double>> a; };
}  // namespace

int main() {
  std::ifstream in(std::string(NXR_TEST_GOLDEN_DIR) + "/integrals_golden.txt");
  EXPECT(in.good(), "the golden is there");
  std::vector<Case> cases;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    std::string tag;
    s >> tag;
    if (tag == "case") { Case c; s >> c.tag >> c.nV >> c.nF >> c.T >> c.tiles; cases.push_back(c); }
    else if (!cases.empty()) cases.back().a[tag] = nums(s);
  }
  EXPECT(cases.size() == 2, "two cases");
  for (const Case& c : cases) {
    std::vector<std::int32_t> F(c.a.at("F").size()), codes(c.a.at("codes").size());
    for (std::size_t i = 0; i < F.size(); ++i) F[i] = static_cast<std::int32_t>(c.a.at("F")[i]);
    for (std::size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<std::int32_t>(c.a.at("codes")[i]);
    const std::vector<double>& P = c.a.at("P");
    Eigen::MatrixXd J(3 * c.nV, c.T);
    for (int r = 0; r < 3 * c.nV; ++r) for (int t = 0; t < c.T; ++t) J(r, t) = c.a.at("J")[static_cast<std::size_t>(r) * c.T + t];
    nxr::geometry::IntrinsicOptions bio; bio.intrinsic = false; bio.mass = nxr::geometry::MassKind::Barycentric;
    nxr::geometry::IntrinsicSurface bsf(P.data(), c.nV, F.data(), c.nF, bio);
    const std::vector<double> va = bsf.massDiagonal();                                   // the lumped vertex areas: the barycentric mass
    EXPECT(relmax(va, c.a.at("vertex_area")) < 1e-13, c.tag << ": vertex areas");
    const Eigen::MatrixXd ff = nxr::geometry::tangentFaceField(P.data(), c.nV, F.data(), c.nF, J);
    std::vector<double> ffv;
    for (int r = 0; r < ff.rows(); ++r) for (int t = 0; t < c.T; ++t) ffv.push_back(ff(r, t));
    EXPECT(relmax(ffv, c.a.at("face_field")) < 1e-13, c.tag << ": the face field");
    // the golden's tiles are the codes >= 0 ascending: map them to a dense range
    std::map<int, int> dense;
    for (std::size_t i = 0; i < c.a.at("tile_codes").size(); ++i) dense[static_cast<int>(c.a.at("tile_codes")[i])] = static_cast<int>(i);
    std::vector<std::int32_t> dc(codes.size());
    for (std::size_t i = 0; i < codes.size(); ++i) dc[i] = codes[i] >= 0 ? dense.at(codes[i]) : -1;
    const int nT = static_cast<int>(dense.size());
    EXPECT(nT == c.tiles, c.tag << ": the tiles");
    const Eigen::MatrixXd phi = tileForm(nxr::geometry::weakDivergence(P.data(), c.nV, F.data(), c.nF, J), dc.data(), nT);
    const Eigen::MatrixXd gam = tileForm(nxr::geometry::weakCurl(P.data(), c.nV, F.data(), c.nF, J), dc.data(), nT);
    const Eigen::VectorXd areaT = tileSum(Eigen::Map<const Eigen::VectorXd>(va.data(), static_cast<Eigen::Index>(va.size())), dc.data(), nT);
    std::vector<double> pv, gv, av(areaT.data(), areaT.data() + areaT.size());
    for (int k = 0; k < nT; ++k) for (int t = 0; t < c.T; ++t) { pv.push_back(phi(k, t)); gv.push_back(gam(k, t)); }
    const double ep = relmax(pv, c.a.at("flux")), eg = relmax(gv, c.a.at("circulation")), ea = relmax(av, c.a.at("area"));
    std::cout << "  " << c.tag << ": flux " << ep << ", circulation " << eg << ", area " << ea << " (relative to nxr)\n";
    EXPECT(ep < 1e-12 && eg < 1e-12 && ea < 1e-13, c.tag << ": flux, circulation and area are nxr's");
    // ADDITIVE: merging two tiles into one gives the sum of their integrals
    if (nT >= 2) {
      std::vector<std::int32_t> merged = dc;
      for (auto& x : merged) if (x == 1) x = 0;
      const Eigen::MatrixXd m = tileForm(nxr::geometry::weakDivergence(P.data(), c.nV, F.data(), c.nF, J), merged.data(), nT);
      for (int t = 0; t < c.T; ++t) EXPECT(std::abs(m(0, t) - (phi(0, t) + phi(1, t))) < 1e-12 * (1 + std::abs(m(0, t))), c.tag << ": a parent's flux is the sum of its children's");
    }
  }
  // a closed sphere: all its tiles together have no net outflow (and no circulation) of any field
  {
    const Case& c = cases[0];
    std::vector<std::int32_t> F(c.a.at("F").size()), one(static_cast<std::size_t>(c.nV), 0);
    for (std::size_t i = 0; i < F.size(); ++i) F[i] = static_cast<std::int32_t>(c.a.at("F")[i]);
    Eigen::MatrixXd J(3 * c.nV, c.T);
    for (int r = 0; r < 3 * c.nV; ++r) for (int t = 0; t < c.T; ++t) J(r, t) = c.a.at("J")[static_cast<std::size_t>(r) * c.T + t];
    const Eigen::MatrixXd p = tileForm(nxr::geometry::weakDivergence(c.a.at("P").data(), c.nV, F.data(), c.nF, J), one.data(), 1);
    const Eigen::MatrixXd g = tileForm(nxr::geometry::weakCurl(c.a.at("P").data(), c.nV, F.data(), c.nF, J), one.data(), 1);
    EXPECT(std::abs(p(0, 0)) < 1e-12 && std::abs(g(0, 0)) < 1e-12, "a closed surface has no net outflow and no circulation");
    // refusals
    bool threw = false;
    Eigen::MatrixXd bad = J; bad(0, 0) = NAN;
    try { nxr::geometry::weakDivergence(c.a.at("P").data(), c.nV, F.data(), c.nF, bad); } catch (const std::invalid_argument&) { threw = true; }
    EXPECT(threw, "a NaN field is refused");
    threw = false;
    try { nxr::geometry::weakDivergence(c.a.at("P").data(), c.nV, F.data(), c.nF, J.topRows(3)); } catch (const std::invalid_argument&) { threw = true; }
    EXPECT(threw, "a field of the wrong size is refused");
  }
  {   // THE INTRINSIC FORM on the closed sphere
    const Case& c = cases[0];
    std::vector<std::int32_t> F(c.a.at("F").size()), codes(c.a.at("codes").size());
    for (std::size_t i = 0; i < F.size(); ++i) F[i] = static_cast<std::int32_t>(c.a.at("F")[i]);
    for (std::size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<std::int32_t>(c.a.at("codes")[i]);
    const std::vector<double>& P = c.a.at("P");
    nxr::geometry::IntrinsicSurface dm(P.data(), c.nV, F.data(), c.nF);
    const nxr::spectral::IntrinsicComplex cx = nxr::spectral::intrinsicComplex(nxr::geometry::surfaceArrays(P.data(), c.nV, F.data(), c.nF));
    Eigen::VectorXd f(c.nV);
    for (int v = 0; v < c.nV; ++v) f(v) = P[static_cast<std::size_t>(3 * v + 2)] / 0.07 + 0.3 * P[static_cast<std::size_t>(3 * v)] / 0.07;   // a smooth function (degree 1: its Laplacian is -2 f / R^2)
    const Eigen::VectorXd u = cx.d0 * f;                                                      // the 1-form of grad f
    const int nT = 8;
    const Eigen::VectorXd circ = tileSum(nxr::spectral::vertexCirculation(cx, u), codes.data(), nT);
    EXPECT(circ.cwiseAbs().maxCoeff() < 1e-12, "the circulation of a gradient is 0: " << circ.cwiseAbs().maxCoeff());
    const Eigen::VectorXd fl = tileSum(nxr::spectral::vertexOutflow(cx, u), codes.data(), nT);
    EXPECT(std::abs(fl.sum()) < 1e-12 * (1 + fl.cwiseAbs().maxCoeff()), "a closed surface has no net outflow: " << fl.sum());
    std::vector<std::int32_t> merged = codes;
    for (auto& x : merged) if (x == 1) x = 0;
    const Eigen::VectorXd fm = tileSum(nxr::spectral::vertexOutflow(cx, u), merged.data(), nT);
    EXPECT(std::abs(fm(0) - (fl(0) + fl(1))) < 1e-12 * (1 + std::abs(fm(0))), "a parent's flux is the sum of its children's");
    // against the extrinsic flux of the sharpened gradient (a face-constant tangent field): the same tile integrals up to the representation
    const Eigen::MatrixXd sf = nxr::spectral::sharp(cx, u);
    const Eigen::MatrixXd ex = tileForm(nxr::geometry::weakDivergence(P.data(), c.nV, F.data(), c.nF, sf), codes.data(), nT);
    double worst = 0, big = 0;
    for (int k = 0; k < nT; ++k) big = std::max(big, std::abs(fl(k)));
    for (int k = 0; k < nT; ++k) worst = std::max(worst, std::abs(fl(k) - ex(k, 0)));
    std::cout << "  intrinsic tile flux of a gradient vs the extrinsic one of its sharpened field: worst difference " << worst / big << " of the largest\n";
    EXPECT(worst < 0.1 * big, "the two tile fluxes agree: " << worst / big);
  }
  if (fails) { std::cout << fails << " failed\n"; return 1; }
  std::cout << "test_integrals: ok\n";
  return 0;
}
