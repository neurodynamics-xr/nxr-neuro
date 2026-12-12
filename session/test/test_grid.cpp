// nxr::grid on synthetic manifolds, as known answers: a line (levels, cells, seconds, bands, the chunk level, the modes), an icosphere
// (the power-iteration lambda_max against a dense generalized eigensolve, Weyl's top, the tree's levels nesting, occupied codes, bands, centres),
// THE ORDER (every cell of every level a contiguous range of positions; fields, selections, faces and a sparse operator to grid order and back;
// P L P^T applied equals the reordered product), the modes (dyadic 2 and 4, uniform) and the grid operations in grid order (gridCellAt, range,
// parent, children, neighbours, levelFor), channels through a surface, the products, the degenerate cases (no time; one point), refusals.
#include <Eigen/Dense>
#include <cmath>
#include <complex>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>

#include "nxr/geometry/surface_arrays.h"
#include "nxr/grid/grid.h"
#include "nxr/operators/dec.h"

using namespace nxr::grid;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)
template <class F> bool refused(F f, const std::string& part) {
  try { f(); } catch (const std::invalid_argument& e) { return std::string(e.what()).find(part) != std::string::npos; }
  return false;
}

struct Mesh { std::vector<double> p; std::vector<std::int32_t> f; };
Mesh icosphere(int subdivisions) {
  const double t = (1.0 + std::sqrt(5.0)) / 2.0;
  Mesh m;
  const double raw[] = {-1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0, 0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1};
  for (int i = 0; i < 36; i += 3) { const double l = std::sqrt(raw[i] * raw[i] + raw[i + 1] * raw[i + 1] + raw[i + 2] * raw[i + 2]); for (int k = 0; k < 3; ++k) m.p.push_back(raw[i + k] / l); }
  m.f = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
  for (int s = 0; s < subdivisions; ++s) {
    std::map<std::pair<int, int>, int> mid;
    auto midpoint = [&](int a, int b) {
      const auto key = std::make_pair(std::min(a, b), std::max(a, b));
      if (auto it = mid.find(key); it != mid.end()) return it->second;
      double x[3], l = 0;
      for (int k = 0; k < 3; ++k) { x[k] = m.p[3 * a + k] + m.p[3 * b + k]; l += x[k] * x[k]; }
      for (int k = 0; k < 3; ++k) m.p.push_back(x[k] / std::sqrt(l));
      return mid[key] = static_cast<int>(m.p.size() / 3) - 1;
    };
    std::vector<std::int32_t> f;
    for (std::size_t i = 0; i < m.f.size(); i += 3) {
      const int a = m.f[i], b = m.f[i + 1], c = m.f[i + 2], ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      f.insert(f.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
    }
    m.f = f;
  }
  return m;
}

int main() {
  // ---- the modes ----
  const GridMode ratio4{"dyadic", 4, 0, 0};
  CHECK(dyadicStep({}) == 1 && dyadicStep(ratio4) == 2 && dyadicStep({"dyadic", 8, 0, 0}) == 3);
  CHECK(refused([] { check({"dyadic", 3, 0, 0}); }, "power of two"));
  CHECK(refused([] { check({"log", 2, 0, 0}); }, "dyadic or uniform"));
  CHECK(refused([] { check({"uniform", 2, -1, 0}); }, "grid cell size"));
  CHECK(weylLevels(4 * M_PI, 100.0) == 7 && weylLevels(4 * M_PI, 1.0) == 1);

  // ---- a line: 1000 samples at 1 kHz ----
  const LineGrid line(1000, 0.001, 2.0, "s", "clock");
  CHECK(line.levels().size() == 11 && line.levels().front() == 0 && line.levels().back() == 10);   // 2^10 >= 1000: the coarsest is one cell
  CHECK(line.cells(0) == 1000 && line.cells(3) == 125 && line.cells(10) == 1);
  CHECK(std::abs(line.duration() - 1.0) < 1e-12 && std::abs(line.nyquist() - 500) < 1e-9 && std::abs(line.frequency(0) - 500) < 1e-9 && std::abs(line.frequency(3) - 62.5) < 1e-9);
  CHECK(std::abs(line.lambdaMax() - std::pow(M_PI * 1000, 2)) < 1e-3);
  CHECK(line.band(0) == std::make_pair(250.0, 500.0) && line.band(10).first == 0.0);
  CHECK(line.span(3, 124) == std::make_pair(std::int64_t(992), std::int64_t(1000)));   // the last cell as long as the line
  const auto sec = line.seconds(3, 2);
  CHECK(std::abs(sec.first - 2.016) < 1e-12 && std::abs(sec.second - 2.024) < 1e-12);
  CHECK(line.cellOf(3, 999) == 124 && line.cellOf(3, 5000) == 124 && line.cellOf(3, -4) == 0);
  CHECK(line.chunkLevel(64) == 6 && refused([&] { line.chunkLevel(100); }, "power of two"));
  CHECK(line.coarser(3) == std::optional<int>(4) && line.finer(3) == std::optional<int>(2) && !line.finer(0) && !line.coarser(10));
  CHECK(line.level(5).ladder == nxr::select::Level::Ladder::time && line.level(5).cells == 32);
  // the modes on the one line: ratio 4 every second dyadic level; uniform the level nearest the grid cell size
  CHECK((line.levels(ratio4) == std::vector<int>{0, 2, 4, 6, 8, 10}) && line.band(2, ratio4) == std::make_pair(line.frequency(4), line.frequency(2)));
  CHECK(line.coarser(2, ratio4) == std::optional<int>(4) && refused([&] { line.coarser(3, ratio4); }, "no level 3") && refused([&] { line.chunkLevel(8, ratio4); }, "not a level of this mode"));
  CHECK((line.levels({"uniform", 2, 0, 100}) == std::vector<int>{7}) && refused([&] { line.levels({"uniform", 2, 5, 0}); }, "grid_cell_samples"));
  // in grid order: a line is its own order
  CHECK(line.order().identity() && line.gridCellAt(3, 999) == 124 && line.range(3, 2) == std::make_pair(std::int64_t(16), std::int64_t(24)));
  CHECK(line.parent(3, 5) == std::make_optional(std::make_pair(4, std::int64_t(2))) && line.parent(2, 5, ratio4) == std::make_optional(std::make_pair(4, std::int64_t(1))));
  CHECK((line.children(3, 5).codes == std::vector<std::int64_t>{10, 11}) && line.children(3, 5).level == 2 && (line.children(4, 1, ratio4).codes == std::vector<std::int64_t>{4, 5, 6, 7}));
  CHECK(line.children(0, 3).codes.empty() && !line.parent(10, 0) && (line.neighbours(3, 5) == std::vector<std::int64_t>{4, 6}));
  CHECK(line.levelFor(60.0) == 3 && line.levelFor(60.0, ratio4) == 4 && line.levelFor(1e6) == 0);
  CHECK(refused([] { LineGrid(0, 0.1); }, "count >= 1"));

  // ---- an icosphere: 642 vertices on the unit sphere ----
  const Mesh ico = icosphere(3);
  const SurfaceGrid sphere(ico.p, ico.f, "sphere");
  const std::int64_t V = sphere.elements();
  CHECK(V == 642 && std::abs(sphere.area() - 4 * M_PI) < 0.1 && std::abs(sphere.spacing() - std::sqrt(sphere.area() / V)) < 1e-12);
  CHECK(std::abs(sphere.lambdaMax() - 4 * M_PI * V / sphere.area()) < 1e-9);   // the grid's top: Weyl's
  {  // lambda_max against a dense generalized eigensolve of the same pencil (Eigen's), on a smaller sphere
    const Mesh small = icosphere(2);
    const int n = static_cast<int>(small.p.size() / 3);
    const auto dec = nxr::operators::assembleDECOperators(nxr::geometry::surfaceArrays(small.p.data(), n, small.f.data(), static_cast<int>(small.f.size() / 3), nxr::geometry::intrinsicOptions(true)));
    const Eigen::VectorXd M = dec.hodge0.diagonal();
    const Eigen::SparseMatrix<double> L = dec.d0.transpose() * dec.hodge1.diagonal().asDiagonal() * dec.d0;
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(Eigen::MatrixXd(L), Eigen::MatrixXd(M.asDiagonal()));
    const double exact = es.eigenvalues().maxCoeff(), power = lambdaMax(L, M);
    CHECK(power <= exact * (1 + 1e-9) && power > exact * (1 - 1e-2));
    const SurfaceGrid g(small.p, small.f);
    CHECK(std::abs(g.lambdaMaxPowerIteration() - power) < 1e-9 * power);
  }
  CHECK(sphere.weylLevels() == weylLevels(sphere.area(), sphere.lambdaMaxPowerIteration()));
  const int D = sphere.depth();
  const int VL = sphere.vertexLevel();   // below the tree's leaves: one vertex a grid cell
  CHECK(D >= 3 && VL == D + 1 && static_cast<int>(sphere.levels().size()) == D + 2 && sphere.levels().front() == 0 && sphere.levels().back() == VL);
  std::int64_t prev_occupied = 0;
  for (const int j : sphere.levels()) {
    const auto& of = sphere.cellsOf(j);
    CHECK(sphere.cells(j) == (j == VL ? V : std::int64_t(2) << j));        // the codes: two slots a piece, 2^(j+1) at level j; a vertex each at the vertex level
    CHECK(sphere.occupied(j) <= sphere.cells(j) && sphere.occupied(j) >= prev_occupied);
    prev_occupied = sphere.occupied(j);
    if (j == VL)
      for (std::int64_t v = 0; v < V; ++v) CHECK(of[v] == v && sphere.parent(VL, v) == std::make_optional(std::make_pair(D, std::int64_t(sphere.cellsOf(D)[v]))));
    else if (j > 0)
      for (std::int64_t v = 0; v < V; ++v) CHECK(of[v] >> 1 == sphere.cellsOf(j - 1)[v]);   // the cells nest: a tile's parent holds its vertices
    const auto band = sphere.band(j);
    CHECK((j == VL ? band.first <= band.second : band.first < band.second) && band.second <= sphere.lambdaMax() && std::abs(band.second - std::min(4 * M_PI * sphere.occupied(j) / sphere.area(), sphere.lambdaMax())) < 1e-9);
    if (j > 0) CHECK(std::abs(band.first - sphere.band(j - 1).second) < 1e-9 || sphere.band(j - 1).second == sphere.lambdaMax());
    // every occupied tile: its members are its vertices and its centre one of them
    std::set<std::int32_t> tiles(of.begin(), of.end());
    for (const auto c : tiles) {
      const auto m = sphere.members(j, c);
      CHECK(!m.empty() && std::find(m.begin(), m.end(), sphere.centre(j, c)) != m.end());
    }
  }
  CHECK(sphere.band(0).first == 0.0 && sphere.occupied(0) == 1);          // one piece: one of the two coarsest slots
  CHECK(sphere.coarser(0) == std::nullopt && sphere.finer(0) == std::optional<int>(1) && sphere.finer(D) == std::optional<int>(VL) && !sphere.finer(VL));
  {  // a leaf's children are its vertices, in grid order
    const auto leaf = sphere.cellOf(D, 0);
    const auto kids = sphere.children(D, leaf);
    CHECK(kids.level == VL && std::find(kids.codes.begin(), kids.codes.end(), 0) != kids.codes.end() && static_cast<std::int64_t>(kids.codes.size()) == sphere.range(D, leaf).second - sphere.range(D, leaf).first);
    CHECK(std::abs(sphere.measure(VL, 0) - sphere.star0()(0)) < 1e-15);   // a vertex's dual cell
  }
  CHECK(refused([&] { sphere.cellOf(0, V); }, "is not one of"));
  // ratio 4: every second level from the finest (four times the codes a level)
  CHECK(sphere.levels(ratio4).back() == VL && sphere.has(D, ratio4) && sphere.levels(ratio4).size() == static_cast<std::size_t>(D / 2 + 2) && !sphere.has(D - 1, ratio4));
  CHECK(sphere.timings().count("ladder_s") && sphere.timings().count("order_s") && sphere.timings().count("lambda_max_power_iteration_s"));

  // ---- THE ORDER: every cell of every level one contiguous range of positions, and the round trips ----
  {
    const Order& o = sphere.order();
    CHECK(!o.identity() && o.count == V);
    for (std::int64_t v = 0; v < V; ++v) CHECK(o.at(o.rankOf(v)) == v);
    for (const int j : sphere.levels()) {
      std::map<std::int64_t, std::pair<std::int64_t, std::int64_t>> seen;   // cell -> (first position, positions)
      std::int64_t last = -1;
      for (std::int64_t k = 0; k < V; ++k) {
        const auto c = sphere.gridCellAt(j, k);
        if (c != last) CHECK(!seen.count(c));                                // a cell met again after another: not contiguous
        auto& e = seen.emplace(c, std::make_pair(k, 0)).first->second;
        ++e.second;
        last = c;
      }
      for (const auto& [c, e] : seen) CHECK(sphere.range(j, c) == std::make_pair(e.first, e.first + e.second));
      for (std::int64_t c = 0; c < sphere.cells(j); ++c)
        if (!seen.count(c)) CHECK(sphere.range(j, c).first == sphere.range(j, c).second);   // an empty code: an empty range
    }
    // parent and children read from the tree: a child's range lies in its parent's; the children cover it
    const std::int64_t unit = sphere.gridCellAt(2, 0);
    const auto kids = sphere.children(2, unit);
    CHECK(kids.level == 3 && !kids.codes.empty() && sphere.range(3, kids.codes.front()).first == sphere.range(2, unit).first && sphere.range(3, kids.codes.back()).second == sphere.range(2, unit).second);
    for (const auto k : kids.codes) CHECK(sphere.parent(3, k) == std::make_optional(std::make_pair(2, unit)));
    CHECK(sphere.children(2, unit, ratio4).level == (D % 2 ? 3 : 4) || !sphere.has(2, ratio4));
    CHECK(sphere.neighbours(2, unit) == nxr::select::neighbours(sphere.level(2), unit));
    CHECK(sphere.levelFor(sphere.scale(2)) == 2 && sphere.scale(sphere.levelFor(sphere.lambdaMax())) == sphere.lambdaMax());
    const auto uniform = sphere.levels({"uniform", 2, 10, 0});
    CHECK(uniform.size() == 1 && std::abs(std::log(double(V) / sphere.occupied(uniform[0]) / 10)) <= std::log(2.0) + 1e-9);

    // a field (a column of positions, a complex column): to grid order and back
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> x(V, 3);
    for (std::int64_t v = 0; v < V; ++v) for (int d = 0; d < 3; ++d) x(v, d) = ico.p[3 * v + d];
    const auto xg = toGrid(o, x);
    CHECK(xg.values.row(5) == x.row(o.at(5)) && toStored(o, xg) == x);
    Eigen::Matrix<std::complex<float>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> z(V, 1);
    for (std::int64_t v = 0; v < V; ++v) z(v, 0) = {float(v), -float(v)};
    CHECK(toStored(o, toGrid(o, z)) == z);
    CHECK(refused([&] { toGrid(o, Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>(3, 1)); }, "rows"));
    // a selection: its positions ascending, and back
    const std::vector<std::int64_t> members{7, 3, 100};
    const auto sg = toGrid(o, members, true);
    CHECK(std::is_sorted(sg.values.begin(), sg.values.end()) && (toStored(o, sg, true) == std::vector<std::int64_t>{3, 7, 100}));
    // the faces relabelled through rank (corners kept in their order) and back
    const std::vector<std::int64_t> faces(ico.f.begin(), ico.f.end());
    const auto fg = toGrid(o, faces, false);
    CHECK(fg.values[0] == o.rankOf(faces[0]) && toStored(o, fg, false) == faces);
    // a sparse operator: P L P^T; L applied then reordered equals reordered then applied
    const auto dec = nxr::operators::assembleDECOperators(nxr::geometry::surfaceArrays(ico.p.data(), int(V), ico.f.data(), int(ico.f.size() / 3), nxr::geometry::intrinsicOptions(true)));
    const Eigen::SparseMatrix<double> L = dec.d0.transpose() * dec.hodge1.diagonal().asDiagonal() * dec.d0;
    const auto Lg = toGrid(o, L);
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Lx = L * Eigen::MatrixXd(x);
    CHECK((Eigen::MatrixXd(Lg.values * Eigen::MatrixXd(xg.values)) - Eigen::MatrixXd(toGrid(o, Lx).values)).norm() < 1e-12 * (1 + Lx.norm()));
    CHECK((Eigen::MatrixXd(toStored(o, Lg)) - Eigen::MatrixXd(L)).norm() == 0.0);
    const Eigen::SparseMatrix<double> d0 = dec.d0;                              // [E x V]: the columns are on the vertices
    const auto d0g = toGrid(o, d0);
    CHECK((Eigen::MatrixXd(d0g.values * Eigen::MatrixXd(xg.values)) - Eigen::MatrixXd(d0 * Eigen::MatrixXd(x))).norm() < 1e-12 && (Eigen::MatrixXd(toStored(o, d0g)) - Eigen::MatrixXd(d0)).norm() == 0.0);
    CHECK(refused([&] { toGrid(o, Eigen::SparseMatrix<double>(3, 4)); }, "neither side"));
    // grid cells and the cells of the complex: measures partition the area; every edge inside one grid cell or crossing two; the divergence
    // theorem per grid cell (the sum of L x over its vertices is the flux of the edge field star1 d0 x through its crossing edges)
    const int j = 3;
    double total = 0;
    std::map<std::int64_t, int> inside_count, crossing_count;
    const Eigen::VectorXd w = dec.hodge1.diagonal().cwiseProduct(dec.d0 * Eigen::VectorXd(x.col(0)));
    const Eigen::VectorXd Lx0 = L * Eigen::VectorXd(x.col(0));
    for (std::int64_t c = 0; c < sphere.cells(j); ++c) {
      const auto [a, b] = sphere.range(j, c);
      if (a == b) continue;
      double area = 0, div = 0, flux = 0;
      for (std::int64_t k = a; k < b; ++k) { area += sphere.star0()(o.at(k)); div += Lx0(o.at(k)); }
      CHECK(std::abs(sphere.measure(j, c) - area) < 1e-12);
      total += sphere.measure(j, c);
      for (const auto e : sphere.insideEdges(j, c)) ++inside_count[e];
      for (const auto e : sphere.crossingEdges(j, c)) {
        ++crossing_count[e];
        double sign = 0;
        for (std::int64_t k = a; k < b; ++k) sign += dec.d0.coeff(e, o.at(k));
        flux += sign * w(e);
      }
      CHECK(std::abs(div - flux) < 1e-9 * (1 + std::abs(div)));
      const auto in_f = sphere.insideFaces(j, c), cross_f = sphere.crossingFaces(j, c), junction_f = sphere.junctionFaces(j, c);
      for (const auto f : junction_f) CHECK(std::find(cross_f.begin(), cross_f.end(), f) != cross_f.end());
      for (const auto f : in_f) CHECK(std::find(cross_f.begin(), cross_f.end(), f) == cross_f.end());
    }
    CHECK(std::abs(total - sphere.area()) < 1e-9);
    {  // the faces are the intrinsic triangulation's (d1's rows): each inside one grid cell or crossing two or three
      std::map<std::int64_t, int> fin, fcross;
      for (std::int64_t c = 0; c < sphere.cells(j); ++c) {
        for (const auto f : sphere.insideFaces(j, c)) ++fin[f];
        for (const auto f : sphere.crossingFaces(j, c)) ++fcross[f];
      }
      for (Eigen::Index f = 0; f < dec.d1.rows(); ++f) CHECK((fin[f] == 1 && fcross[f] == 0) || (fin[f] == 0 && (fcross[f] == 2 || fcross[f] == 3)));
    }
    for (Eigen::Index e = 0; e < dec.d0.rows(); ++e) CHECK(inside_count[e] + crossing_count[e] / 2 == 1 && crossing_count[e] % 2 == 0);
    {  // the edge order: each grid cell's inside edges one run, crossing edges grouped by their pair
      const Order eo = sphere.edgeOrder(j);
      std::set<std::int64_t> runs;
      std::int64_t last = -1;
      for (std::int64_t k = 0; k < eo.count; ++k) {
        const std::int64_t e = eo.at(k);
        const auto ins = inside_count[e] ? sphere.cellOf(j, [&] { for (std::int64_t v = 0; v < V; ++v) if (dec.d0.coeff(e, v) != 0) return v; return std::int64_t(0); }()) : -1;
        if (ins >= 0 && ins != last) { CHECK(!runs.count(ins)); runs.insert(ins); }
        last = ins;
      }
    }
    CHECK(line.insideEdges(3, 2) == (std::vector<std::int64_t>{16, 17, 18, 19, 20, 21, 22}) && line.crossingEdges(3, 2) == (std::vector<std::int64_t>{15, 23}));
    CHECK(line.crossingEdges(3, 0) == (std::vector<std::int64_t>{7}) && std::abs(line.measure(3, 2) - 0.008) < 1e-15);
  }

  // ---- a GRAPH MANIFOLD: a ring of 40 vertices and a chain of 20 (two connected pieces), no faces ----
  {
    std::vector<double> gp;
    std::vector<std::int32_t> ge;
    for (int i = 0; i < 40; ++i) { gp.insert(gp.end(), {std::cos(2 * M_PI * i / 40), std::sin(2 * M_PI * i / 40), 0.0}); ge.insert(ge.end(), {i, (i + 1) % 40}); }
    for (int i = 0; i < 20; ++i) { gp.insert(gp.end(), {3.0 + 0.1 * i * i, 0.0, 0.0}); if (i) ge.insert(ge.end(), {40 + i - 1, 40 + i}); }
    const GraphGrid net(gp, ge, "net");
    const std::int64_t n = 60;
    CHECK(net.elements() == n && net.depth() == 4 && net.tree().slots == 2 && net.vertexLevel() == 5 && net.pieces().size() == 2);
    double length = 0;
    for (std::size_t e = 0; e < ge.size() / 2; ++e) { double l2 = 0; for (int k = 0; k < 3; ++k) l2 += std::pow(gp[3 * ge[2 * e + 1] + k] - gp[3 * ge[2 * e] + k], 2); length += std::sqrt(l2); }
    CHECK(std::abs(net.length() - length) < 1e-12 && std::abs(net.totalMeasure() - length) < 1e-12);
    for (const int j : net.levels()) {
      if (j <= net.depth()) CHECK(net.occupied(j) == (std::int64_t(2) << j));   // every part keeps vertices down to the depth
      std::int64_t last = -2;
      std::set<std::int64_t> seen;
      for (std::int64_t k = 0; k < n; ++k) {
        const auto c = net.gridCellAt(j, k);
        if (c != last) CHECK(seen.insert(c).second);                       // every grid cell one contiguous range
        last = c;
      }
    }
    // Gershgorin's bound is above the pencil's largest eigenvalue; the scales are Weyl's in one dimension, capped by it
    Eigen::MatrixXd D0 = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(ge.size() / 2), n), S1 = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(ge.size() / 2), static_cast<Eigen::Index>(ge.size() / 2));
    for (std::size_t e = 0; e < ge.size() / 2; ++e) {
      D0(e, ge[2 * e]) = -1; D0(e, ge[2 * e + 1]) = 1;
      double l2 = 0; for (int k = 0; k < 3; ++k) l2 += std::pow(gp[3 * ge[2 * e + 1] + k] - gp[3 * ge[2 * e] + k], 2);
      S1(e, e) = 1 / std::sqrt(l2);
    }
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(D0.transpose() * S1 * D0, Eigen::MatrixXd(net.star0().asDiagonal()));
    CHECK(net.lambdaMax() >= es.eigenvalues().maxCoeff() * (1 - 1e-12) && net.lambdaMax() <= 2 * es.eigenvalues().maxCoeff() + 1e-9);
    CHECK(std::abs(net.band(1).second - std::min(std::pow(M_PI * 4 / length, 2), net.lambdaMax())) < 1e-12);
    // the divergence theorem per grid cell, through its crossing edges; a graph manifold has no faces
    Eigen::VectorXd xs(n);
    for (std::int64_t v = 0; v < n; ++v) xs[v] = std::sin(0.3 * v);
    const Eigen::VectorXd w = S1 * D0 * xs, Lx = D0.transpose() * w;
    for (std::int64_t c = 0; c < net.cells(3); ++c) {
      const auto [a, b] = net.range(3, c);
      double div = 0, flux = 0;
      for (std::int64_t k = a; k < b; ++k) div += Lx[net.order().at(k)];
      for (const auto e : net.crossingEdges(3, c)) { double sign = 0; for (std::int64_t k = a; k < b; ++k) sign += D0(e, net.order().at(k)); flux += sign * w[e]; }
      CHECK(std::abs(div - flux) < 1e-9);
      CHECK(net.insideFaces(3, c).empty() && net.junctionFaces(3, c).empty());
      double mass = 0;
      for (std::int64_t k = a; k < b; ++k) mass += net.star0()[net.order().at(k)];
      CHECK(std::abs(net.measure(3, c) - mass) < 1e-12);
    }
    CHECK(refused([&] { GraphGrid(gp, std::vector<std::int32_t>{0, 0}); }, "does not join"));
  }

  // ---- a REGULAR LATTICE (an image 5 x 6, spacings 1 and 2): blocks, no permutation ----
  {
    const LatticeGrid image({5, 6}, {1.0, 2.0}, {}, "image");
    CHECK(image.top() == 3 && (image.levels() == std::vector<int>{0, 1, 2, 3}) && image.order().identity() && image.elements() == 30);
    CHECK((image.blocks(3) == std::vector<std::int64_t>{5, 6}) && (image.blocks(2) == std::vector<std::int64_t>{3, 3}) && image.cells(0) == 1 && image.cells(2) == 9);
    CHECK(image.cellOf(2, 29) == 8 && image.cellOf(3, 29) == 29);
    CHECK((image.block(2, 8) == std::vector<std::pair<std::int64_t, std::int64_t>>{{4, 5}, {4, 6}}));
    double total = 0;
    for (std::int64_t c = 0; c < image.cells(2); ++c) total += image.measure(2, c);
    CHECK(std::abs(total - 60.0) < 1e-12 && std::abs(image.measure(3, 0) - 2.0) < 1e-12);
    CHECK(image.parent(3, 29) == std::make_optional(std::make_pair(2, std::int64_t(8))) && (image.children(2, 8).codes == std::vector<std::int64_t>{28, 29}));
    CHECK((image.children(2, 4).codes == std::vector<std::int64_t>{14, 15, 20, 21}) && (image.neighbours(2, 4) == std::vector<std::int64_t>{1, 3, 5, 7}));
    CHECK(refused([&] { image.range(2, 0); }, "block") && (image.levels(ratio4) == std::vector<int>{1, 3}) && image.parent(3, 29, ratio4) == std::make_optional(std::make_pair(1, std::int64_t(3))));
    CHECK(std::abs(image.lambdaMax() - (M_PI * M_PI + M_PI * M_PI / 4)) < 1e-12 && std::abs(image.scale(3) - 0.5) < 1e-12);
    const auto image_ptr = std::make_shared<const LatticeGrid>(std::vector<std::int64_t>{5, 6}, std::vector<double>{1.0, 2.0});
    const ProductGrid movie(image_ptr, std::make_shared<const LineGrid>(100, 0.01), "image x time");
    CHECK(movie.cells(2, 3) == 9 * 13 && movie.neighbours(JointCell{2, 4, 3, 5}).size() == 6);
  }

  // ---- channels through the sphere: vertex v is channel V - 1 - v, one channel more than vertices (a reference, in no cell) ----
  std::vector<std::int64_t> map(static_cast<std::size_t>(V));
  for (std::int64_t v = 0; v < V; ++v) map[v] = V - 1 - v;
  const auto sphere_ptr = std::make_shared<const SurfaceGrid>(ico.p, ico.f, "sphere");
  const ChannelGrid channels(sphere_ptr, map, V + 1, "channels");
  {
    const auto tile = channels.cellOf(2, 0);
    const auto ch = channels.channelsOf(2, tile);
    CHECK(std::find(ch.begin(), ch.end(), V - 1) != ch.end() && std::is_sorted(ch.begin(), ch.end()) && ch.size() == sphere_ptr->members(2, tile).size());
    // the channels' order is their vertices': channel V - 1 - v at the position of v; the channel at no vertex last
    const Order& co = channels.channelOrder();
    CHECK(co.count == V + 1 && co.at(V) == V);
    for (std::int64_t k = 0; k < V; ++k) CHECK(co.at(k) == V - 1 - sphere_ptr->order().at(k));
  }
  CHECK(refused([&] { ChannelGrid(sphere_ptr, std::vector<std::int64_t>(3, 0), V); }, "entries"));

  // ---- products ----
  const auto line_ptr = std::make_shared<const LineGrid>(1000, 0.001, 0.0, "s", "clock");
  const ProductGrid st(sphere_ptr, line_ptr, "sphere x clock");
  const JointCell c{2, sphere_ptr->cellOf(2, 0), 3, 10};
  CHECK(st.cells(2, 3) == sphere_ptr->cells(2) * 125 && st.code(c) == c.space_cell + sphere_ptr->cells(2) * 10);
  {
    const auto nb = st.neighbours(c);
    const auto space_nb = nxr::select::neighbours(sphere_ptr->level(2), c.space_cell);
    CHECK(nb.size() == space_nb.size() + 2);                                // the space neighbours in the same time cell, then the previous and next time cell
    std::set<std::int64_t> got, want{st.code(JointCell{2, c.space_cell, 3, 9}), st.code(JointCell{2, c.space_cell, 3, 11})};   // nxr-neuro's: ascending by joint code
    for (const auto s : space_nb) want.insert(st.code(JointCell{2, s, 3, 10}));
    for (const auto& q : nb) got.insert(st.code(q));
    CHECK(got == want);
  }
  // one sensor's recording: one point in space, the time neighbours only (nxr-neuro's product level takes a surface level first: the factors' fallback)
  const ProductGrid one_sensor(std::make_shared<const PointGrid>("one sensor"), line_ptr, "one sensor");
  CHECK(one_sensor.cells(0, 3) == 125 && one_sensor.neighbours(JointCell{0, 0, 3, 0}) == (std::vector<JointCell>{JointCell{0, 0, 3, 1}}));
  // a map with no time: one time cell, the space neighbours only
  const ProductGrid no_time(sphere_ptr, std::make_shared<const PointGrid>("no time"), "map");
  CHECK(no_time.cells(4, 0) == sphere_ptr->cells(4) && no_time.neighbours(JointCell{4, sphere_ptr->cellOf(4, 0), 0, 0}).size() == nxr::select::neighbours(sphere_ptr->level(4), sphere_ptr->cellOf(4, 0)).size());
  // the joint form of a factor's grid
  CHECK((Grid{line_ptr, nullptr}.joint()->space().kind() == FactorGrid::Kind::point) && (Grid{sphere_ptr, nullptr}.joint()->time().kind() == FactorGrid::Kind::point));
  CHECK(refused([&] { ProductGrid(line_ptr, sphere_ptr); }, "space x time"));
  CHECK(refused([&] { st.code(JointCell{2, -1, 3, 0}); }, "outside"));
  const PointGrid point;
  CHECK(point.cells(0) == 1 && point.cellOf(0, 0) == 0 && refused([&] { point.cellOf(0, 1); }, "element 0 only"));
  CHECK(point.order().identity() && point.range(0, 0) == std::make_pair(std::int64_t(0), std::int64_t(1)) && (point.levels(ratio4) == std::vector<int>{0}));

  std::printf(failures ? "FAIL test_grid (%d)\n" : "PASS test_grid\n", failures);
  return failures ? 1 : 0;
}
