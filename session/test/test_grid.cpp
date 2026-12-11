// nxr::grid on synthetic manifolds, as known answers: a line (levels, cells, seconds, bands, the chunk level, the grid type's steps), an icosphere
// (lambda_max against a dense generalized eigensolve, Weyl, the ladder's levels nesting, occupied tiles, bands, centres), channels through a surface,
// the products (codes, neighbours through nxr-neuro's product level and the factors' fallback), the degenerate cases (no time; one point), refusals.
#include <Eigen/Dense>
#include <cmath>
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
  // ---- the grid type ----
  CHECK(spaceStep({}) == 1 && timeStep({}) == 1);
  CHECK(spaceStep({4, "lambda", 2, "frequency"}) == 2 && spaceStep({2, "sqrt_lambda", 2, "frequency"}) == 2 && timeStep({2, "lambda", 8, "frequency"}) == 3);
  CHECK(refused([] { check({3, "lambda", 2, "frequency"}); }, "power of two"));
  CHECK(refused([] { check({2, "area", 2, "frequency"}); }, "lambda or sqrt_lambda"));
  CHECK(refused([] { check({2, "lambda", 2, "lambda"}); }, "frequency"));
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
  const LineGrid line4(1000, 0.001, 0.0, "s", "clock", {2, "lambda", 4, "frequency"});   // ratio 4: every second dyadic level
  CHECK((line4.levels() == std::vector<int>{0, 2, 4, 6, 8, 10}) && line4.band(2) == std::make_pair(line.frequency(4), line.frequency(2)));
  CHECK(refused([&] { line4.level(3); }, "no level 3") && refused([&] { line4.chunkLevel(8); }, "not a level of this grid type"));
  CHECK(refused([] { LineGrid(0, 0.1); }, "count >= 1"));

  // ---- an icosphere: 642 vertices on the unit sphere ----
  const Mesh ico = icosphere(3);
  const SurfaceGrid sphere(ico.p, ico.f, "sphere");
  const std::int64_t V = sphere.elements();
  CHECK(V == 642 && std::abs(sphere.area() - 4 * M_PI) < 0.1 && std::abs(sphere.spacing() - std::sqrt(sphere.area() / V)) < 1e-12);
  CHECK(std::abs(sphere.lambdaMaxWeyl() - 4 * M_PI * V / sphere.area()) < 1e-9);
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
    CHECK(std::abs(g.lambdaMax() - power) < 1e-9 * power);
  }
  CHECK(sphere.weylLevels() == weylLevels(sphere.area(), sphere.lambdaMax()));
  const int D = sphere.depth();
  CHECK(D >= 3 && static_cast<int>(sphere.levels().size()) == D + 1 && sphere.levels().front() == 0 && sphere.levels().back() == D);
  std::int64_t prev_occupied = 0;
  for (const int j : sphere.levels()) {
    const auto& of = sphere.cellsOf(j);
    CHECK(sphere.cells(j) == (std::int64_t(2) << j));                      // the codes: two slots a piece, 2^(j+1) at level j
    CHECK(sphere.occupied(j) <= sphere.cells(j) && sphere.occupied(j) >= prev_occupied);
    prev_occupied = sphere.occupied(j);
    if (j > 0)
      for (std::int64_t v = 0; v < V; ++v) CHECK(of[v] >> 1 == sphere.cellsOf(j - 1)[v]);   // the cells nest: a tile's parent holds its vertices
    const auto band = sphere.band(j);
    CHECK(band.first < band.second && band.second <= sphere.lambdaMax() && std::abs(band.second - std::min(4 * M_PI * sphere.occupied(j) / sphere.area(), sphere.lambdaMax())) < 1e-9);
    if (j > 0) CHECK(std::abs(band.first - sphere.band(j - 1).second) < 1e-9 || sphere.band(j - 1).second == sphere.lambdaMax());
    // every occupied tile: its members are its vertices and its centre one of them
    std::set<std::int32_t> tiles(of.begin(), of.end());
    for (const auto c : tiles) {
      const auto m = sphere.members(j, c);
      CHECK(!m.empty() && std::find(m.begin(), m.end(), sphere.centre(j, c)) != m.end());
    }
  }
  CHECK(sphere.band(0).first == 0.0 && sphere.occupied(0) == 1);          // one piece: one of the two coarsest slots
  CHECK(sphere.coarser(0) == std::nullopt && sphere.finer(0) == std::optional<int>(1) && !sphere.finer(D));
  CHECK(refused([&] { sphere.cellOf(0, V); }, "is not one of"));
  const SurfaceGrid sphere_sqrt(ico.p, ico.f, "sphere", {2, "sqrt_lambda", 2, "frequency"});   // ratio 2 on sqrt(lambda): four times the tiles a level
  CHECK(sphere_sqrt.levels().back() == D && sphere_sqrt.levels().size() == static_cast<std::size_t>(D / 2 + 1) && !sphere_sqrt.has(D - 1));
  CHECK(sphere.timings().count("ladder_s") && sphere.timings().count("lambda_max_s"));

  // ---- channels through the sphere: vertex v is channel V - 1 - v, one channel more than vertices (a reference, in no cell) ----
  std::vector<std::int64_t> map(static_cast<std::size_t>(V));
  for (std::int64_t v = 0; v < V; ++v) map[v] = V - 1 - v;
  const auto sphere_ptr = std::make_shared<const SurfaceGrid>(ico.p, ico.f, "sphere");
  const ChannelGrid channels(sphere_ptr, map, V + 1, "channels");
  {
    const auto tile = channels.cellOf(2, 0);
    const auto ch = channels.channelsOf(2, tile);
    CHECK(std::find(ch.begin(), ch.end(), V - 1) != ch.end() && std::is_sorted(ch.begin(), ch.end()) && ch.size() == sphere_ptr->members(2, tile).size());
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

  std::printf(failures ? "FAIL test_grid (%d)\n" : "PASS test_grid\n", failures);
  return failures ? 1 : 0;
}
