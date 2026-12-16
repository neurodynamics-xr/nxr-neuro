// nxr::grid — the grid of a manifold (nxr/grids/grid.h): arithmetic from count and spacing, nxr-neuro's levels used as they are.
#include "nxr/grids/grid.h"

#include <algorithm>
#include <queue>
#include <functional>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

#include "nxr/geometry/surface_arrays.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/grids/dyadic.h"

namespace nxr::grid {

namespace {

double seconds_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
// the index among `candidates` of the value nearest `target` on a log axis (the first of a tie)
std::size_t nearest_on_log(const std::vector<double>& candidates, double target) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < candidates.size(); ++i)
    if (std::abs(std::log(candidates[i] / target)) < std::abs(std::log(candidates[best] / target))) best = i;
  return best;
}

}  // namespace

void check(const GridMode& m) {
  if (m.kind != "dyadic" && m.kind != "uniform") throw std::invalid_argument("the grid's mode is dyadic or uniform, not '" + m.kind + "'");
  if (m.kind == "dyadic" && (m.ratio < 2 || (m.ratio & (m.ratio - 1)) != 0))
    throw std::invalid_argument("the dyadic mode's ratio is " + std::to_string(m.ratio) + ": a power of two >= 2 (the tree is dyadic, so the cells nest only then)");
  if (m.grid_cell_vertices < 0 || m.grid_cell_samples < 0) throw std::invalid_argument("a uniform mode's grid cell size is a count of vertices or samples, >= 1");
}
int dyadicStep(const GridMode& m) {
  check(m);
  int s = 0;
  while ((1 << s) < m.ratio) ++s;
  return s;
}

// ── the order ─────────────────────────────────────────────────────────────────────────────────

Order Order::identityOf(std::int64_t count) { return Order{count, {}, {}}; }
Order Order::ofCodes(const std::vector<std::int32_t>& codes) {
  Order o;
  o.count = static_cast<std::int64_t>(codes.size());
  o.order.resize(codes.size());
  std::iota(o.order.begin(), o.order.end(), std::int64_t(0));
  const auto key = [&](std::int64_t v) { const auto c = codes[static_cast<std::size_t>(v)]; return c < 0 ? std::numeric_limits<std::int64_t>::max() : std::int64_t(c); };
  std::stable_sort(o.order.begin(), o.order.end(), [&](std::int64_t a, std::int64_t b) { return key(a) < key(b); });
  o.rank.resize(codes.size());
  for (std::size_t k = 0; k < o.order.size(); ++k) o.rank[static_cast<std::size_t>(o.order[k])] = static_cast<std::int64_t>(k);
  return o;
}

namespace {
void need_rows(const Order& o, Eigen::Index rows, const char* what) {
  if (rows != o.count) throw std::invalid_argument(std::string(what) + " has " + std::to_string(rows) + " rows; the grid orders " + std::to_string(o.count) + " elements");
}
template <class Scalar>
using Rows = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
template <class Scalar>
Rows<Scalar> gather(const Rows<Scalar>& x, const Order& o, bool to_grid) {
  need_rows(o, x.rows(), "the field");
  if (o.identity()) return x;
  Rows<Scalar> y(x.rows(), x.cols());
  for (Eigen::Index k = 0; k < x.rows(); ++k) {
    if (to_grid) y.row(k) = x.row(o.order[static_cast<std::size_t>(k)]);
    else y.row(o.order[static_cast<std::size_t>(k)]) = x.row(k);
  }
  return y;
}
Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> permutation(const Order& o) {   // P x = x[order]: P.indices() = rank
  Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> P(static_cast<Eigen::Index>(o.count));
  for (std::int64_t v = 0; v < o.count; ++v) P.indices()[v] = static_cast<int>(o.rankOf(v));
  return P;
}
Eigen::SparseMatrix<double> permuted(const Order& o, const Eigen::SparseMatrix<double>& A, bool to_grid) {
  const bool rows = A.rows() == o.count, cols = A.cols() == o.count;
  if (!rows && !cols) throw std::invalid_argument("the operator is [" + std::to_string(A.rows()) + " x " + std::to_string(A.cols()) + "]: neither side is on the grid's " + std::to_string(o.count) + " elements");
  if (o.identity()) return A;
  const auto P = permutation(o);
  const auto Q = to_grid ? Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>(P) : Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>(P.inverse());
  Eigen::SparseMatrix<double> B = A;
  if (rows) B = Q * B;                 // rows on the elements: P A
  if (cols) B = B * Q.transpose();     // columns on them: A P^T
  return B;
}
std::vector<std::int64_t> relabelled(const Order& o, const std::vector<std::int64_t>& x, bool to_grid, bool sorted) {
  std::vector<std::int64_t> y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (x[i] < 0 || x[i] >= o.count) throw std::invalid_argument("index " + std::to_string(x[i]) + " is not one of the grid's " + std::to_string(o.count) + " elements");
    y[i] = to_grid ? o.rankOf(x[i]) : o.at(x[i]);
  }
  if (sorted) std::sort(y.begin(), y.end());
  return y;
}
}  // namespace

template <class Scalar>
InGridOrder<Rows<Scalar>> toGrid(const Order& o, const Rows<Scalar>& rows) { return {gather(rows, o, true)}; }
template <class Scalar>
Rows<Scalar> toStored(const Order& o, const InGridOrder<Rows<Scalar>>& rows) { return gather(rows.values, o, false); }
template InGridOrder<Rows<double>> toGrid(const Order&, const Rows<double>&);
template InGridOrder<Rows<float>> toGrid(const Order&, const Rows<float>&);
template InGridOrder<Rows<std::complex<double>>> toGrid(const Order&, const Rows<std::complex<double>>&);
template InGridOrder<Rows<std::complex<float>>> toGrid(const Order&, const Rows<std::complex<float>>&);
template Rows<double> toStored(const Order&, const InGridOrder<Rows<double>>&);
template Rows<float> toStored(const Order&, const InGridOrder<Rows<float>>&);
template Rows<std::complex<double>> toStored(const Order&, const InGridOrder<Rows<std::complex<double>>>&);
template Rows<std::complex<float>> toStored(const Order&, const InGridOrder<Rows<std::complex<float>>>&);
InGridOrder<Eigen::SparseMatrix<double>> toGrid(const Order& o, const Eigen::SparseMatrix<double>& A) { return {permuted(o, A, true)}; }
Eigen::SparseMatrix<double> toStored(const Order& o, const InGridOrder<Eigen::SparseMatrix<double>>& A) { return permuted(o, A.values, false); }
InGridOrder<std::vector<std::int64_t>> toGrid(const Order& o, const std::vector<std::int64_t>& x, bool sorted) { return {relabelled(o, x, true, sorted)}; }
std::vector<std::int64_t> toStored(const Order& o, const InGridOrder<std::vector<std::int64_t>>& x, bool sorted) { return relabelled(o, x.values, false, sorted); }

double lambdaMax(const Eigen::SparseMatrix<double>& L, const Eigen::VectorXd& M, int iterations) {
  const Eigen::Index n = L.rows();
  if (n == 0 || L.cols() != n || M.size() != n) throw std::invalid_argument("lambdaMax: L is [n x n] and M [n], n > 0");
  Eigen::VectorXd x(n);
  for (Eigen::Index i = 0; i < n; ++i) x[i] = std::sin(1.0 + 7.0 * static_cast<double>(i)) + 0.1;
  double lam = 0;
  for (int it = 0; it < iterations; ++it) {
    const Eigen::VectorXd y = (L * x).cwiseQuotient(M);
    lam = x.dot(M.cwiseProduct(y)) / x.dot(M.cwiseProduct(x));
    x = y / std::sqrt(y.dot(y.cwiseProduct(M)));
  }
  return lam;
}

int weylLevels(double area, double lambda_max) {
  int levels = 1;
  while ((4 * M_PI * std::pow(2.0, levels)) / area < lambda_max && levels < 24) ++levels;
  return levels;
}

// ── FactorGrid ────────────────────────────────────────────────────────────────────────────────

std::vector<int> FactorGrid::levels(const GridMode& mode) const {
  check(mode);
  if (kind() == Kind::point) return levels_;
  if (mode.kind == "uniform") return {uniformLevel(mode)};
  const int step = dyadicStep(mode);
  std::vector<int> out;
  if (kind() == Kind::time)   // from the finest (0), every step-th, to the first that is one cell
    for (int k = 0;; k += step) {
      out.push_back(k);
      if (k >= levels_.back()) break;
    }
  else {   // from the tree's finest (depth), every step-th; the vertex level below them in every mode
    for (int j = vertex_level_ >= 0 ? vertex_level_ - 1 : levels_.back(); j >= 0; j -= step) out.insert(out.begin(), j);
    if (vertex_level_ >= 0) out.push_back(vertex_level_);
  }
  return out;
}
bool FactorGrid::has(int k, const GridMode& mode) const {
  const auto l = levels(mode);
  return std::find(l.begin(), l.end(), k) != l.end();
}
void FactorGrid::need(int k) const {
  const bool dyadic = kind() == Kind::time ? k >= 0 && k <= 62 : std::find(levels_.begin(), levels_.end(), k) != levels_.end();   // a line's level is any k: cells of 2^k samples
  if (!dyadic) throw std::invalid_argument("'" + name_ + "' has no level " + std::to_string(k) + " (levels " + std::to_string(levels_.front()) + " .. " + std::to_string(levels_.back()) + ")");
}
std::optional<int> FactorGrid::coarser(int k, const GridMode& mode) const {
  const auto l = levels(mode);
  const auto it = std::find(l.begin(), l.end(), k);
  if (it == l.end()) throw std::invalid_argument("'" + name_ + "' has no level " + std::to_string(k) + " in this mode");
  if (kind() == Kind::time) return it + 1 == l.end() ? std::nullopt : std::optional<int>(*(it + 1));   // time: a coarser level has longer cells, a higher number
  if (kind() == Kind::space) return it == l.begin() ? std::nullopt : std::optional<int>(*(it - 1));    // space: level 0 is the coarsest
  return std::nullopt;
}
std::optional<int> FactorGrid::finer(int k, const GridMode& mode) const {
  const auto l = levels(mode);
  const auto it = std::find(l.begin(), l.end(), k);
  if (it == l.end()) throw std::invalid_argument("'" + name_ + "' has no level " + std::to_string(k) + " in this mode");
  if (kind() == Kind::time) return it == l.begin() ? std::nullopt : std::optional<int>(*(it - 1));
  if (kind() == Kind::space) return it + 1 == l.end() ? std::nullopt : std::optional<int>(*(it + 1));
  return std::nullopt;
}
std::optional<std::pair<int, std::int64_t>> FactorGrid::parent(int k, std::int64_t cell, const GridMode& mode) const {
  const auto up = coarser(k, mode);
  if (!up) return std::nullopt;
  if (k == vertex_level_) return std::make_pair(*up, cellOf(*up, cell));   // a vertex: the grid cell holding it
  return std::make_pair(*up, cell >> finerSteps(*up, k));   // dyadic codes: an ancestor drops the steps' bits
}
grid::Children FactorGrid::children(int k, std::int64_t cell, const GridMode& mode) const {
  const auto down = finer(k, mode);
  if (!down) return {};
  grid::Children out{*down, {}};
  if (*down == vertex_level_) {   // the vertices, in grid order
    const auto [a, b] = range(k, cell);
    for (std::int64_t p = a; p < b; ++p) out.codes.push_back(order().at(p));
    return out;
  }
  const int d = finerSteps(k, *down);
  const std::int64_t first = cell << d, cells = this->cells(*down);
  for (std::int64_t c = first; c < first + (std::int64_t(1) << d) && c < cells; ++c) {
    const auto [a, b] = range(*down, c);
    if (b > a) out.codes.push_back(c);
  }
  return out;
}
std::vector<std::int64_t> FactorGrid::neighbours(int k, std::int64_t cell) const { return grid::neighbours(level(k), cell); }
int FactorGrid::levelFor(double s, const GridMode& mode) const {
  if (!(s > 0) || !std::isfinite(s)) throw std::invalid_argument("a scale is a frequency or an eigenvalue > 0");
  const auto l = levels(mode);
  std::vector<double> scales;
  for (const int k : l) scales.push_back(std::max(scale(k), std::numeric_limits<double>::min()));
  return l[nearest_on_log(scales, s)];
}

// a complex with no edges or faces: none inside, none crossing
std::vector<std::int64_t> FactorGrid::insideEdges(int k, std::int64_t) const { need(k); return {}; }
std::vector<std::int64_t> FactorGrid::crossingEdges(int k, std::int64_t) const { need(k); return {}; }
std::vector<std::int64_t> FactorGrid::insideFaces(int k, std::int64_t) const { need(k); return {}; }
std::vector<std::int64_t> FactorGrid::crossingFaces(int k, std::int64_t) const { need(k); return {}; }
std::vector<std::int64_t> FactorGrid::junctionFaces(int k, std::int64_t) const { need(k); return {}; }
Order FactorGrid::edgeOrder(int) const { return Order::identityOf(0); }

// ── LineGrid ──────────────────────────────────────────────────────────────────────────────────

LineGrid::LineGrid(std::int64_t count, double spacing, double origin, std::string unit, std::string name)
    : FactorGrid(std::move(name)), order_(Order::identityOf(count)), count_(count), spacing_(spacing), origin_(origin), unit_(std::move(unit)) {
  if (count < 1 || !(spacing > 0) || !std::isfinite(spacing)) throw std::invalid_argument("a line's grid needs a count >= 1 and a spacing > 0");
  int top = 0;
  while (((count_ + (std::int64_t(1) << top) - 1) >> top) > 1) ++top;   // the coarsest dyadic level: one cell
  for (int k = 0; k <= top; ++k) levels_.push_back(k);
}
std::vector<std::int64_t> LineGrid::insideEdges(int k, std::int64_t c) const {
  const auto [a, b] = span(k, c);
  std::vector<std::int64_t> out;
  for (std::int64_t e = a; e + 1 < b; ++e) out.push_back(e);
  return out;
}
std::vector<std::int64_t> LineGrid::crossingEdges(int k, std::int64_t c) const {
  const auto [a, b] = span(k, c);
  std::vector<std::int64_t> out;
  if (a > 0 && a < b) out.push_back(a - 1);
  if (b < count_ && a < b) out.push_back(b - 1);
  return out;
}
int LineGrid::uniformLevel(const GridMode& mode) const {
  if (mode.grid_cell_samples < 1) throw std::invalid_argument("the uniform mode needs a grid cell size in samples (grid_cell_samples) for '" + name_ + "'");
  std::vector<double> sizes;
  for (const int k : levels_) sizes.push_back(std::ldexp(1.0, k));
  return levels_[nearest_on_log(sizes, static_cast<double>(mode.grid_cell_samples))];
}
const grid::Level& LineGrid::level(int k) const {
  need(k);
  std::lock_guard<std::mutex> lock(mutex_);
  auto& p = cache_[k];
  if (!p) p = std::make_shared<const grid::Level>(grid::lineLevel(count_, rate(), k));
  return *p;
}
std::int64_t LineGrid::cellOf(int k, std::int64_t sample) const {
  need(k);
  return std::clamp<std::int64_t>(sample, 0, count_ - 1) >> k;
}
double LineGrid::lambdaMax() const { return std::pow(M_PI / spacing_, 2); }
double LineGrid::frequency(int k) const { return 1.0 / (2.0 * std::ldexp(1.0, k) * spacing_); }
std::pair<double, double> LineGrid::band(int k, const GridMode& mode) const {
  const auto up = coarser(k, mode);
  return {up ? frequency(*up) : 0.0, frequency(k)};
}
std::pair<std::int64_t, std::int64_t> LineGrid::span(int k, std::int64_t cell) const {
  need(k);
  return {cell << k, std::min((cell + 1) << k, count_)};
}
std::pair<double, double> LineGrid::seconds(int k, std::int64_t cell) const {
  const auto [a, b] = span(k, cell);
  return {origin_ + static_cast<double>(a) * spacing_, origin_ + static_cast<double>(b) * spacing_};
}
int LineGrid::chunkLevel(std::int64_t samples, const GridMode& mode) const {
  if (samples < 1 || (samples & (samples - 1)) != 0) throw std::invalid_argument("a chunk of " + std::to_string(samples) + " samples is not a level (not a power of two)");
  int k = 0;
  while ((std::int64_t(1) << k) < samples) ++k;
  if (!has(k, mode)) throw std::invalid_argument("a chunk of " + std::to_string(samples) + " samples is level " + std::to_string(k) + ", not a level of this mode");
  return k;
}

// ── TreeGrid, SurfaceGrid, GraphGrid ───────────────────────────────────────────────────────────────────────────────

void TreeGrid::setTree(std::vector<std::int32_t> codes, int depth, std::int64_t slots) {
  const auto t = std::chrono::steady_clock::now();
  codes_ = std::move(codes);
  tree_depth_ = depth;
  slots_ = slots;
  order_ = Order::ofCodes(codes_);
  sorted_codes_.resize(codes_.size());
  for (std::size_t k = 0; k < codes_.size(); ++k) sorted_codes_[k] = codes_[static_cast<std::size_t>(order_.order[k])];
  timings_["order_s"] = seconds_since(t);
  levels_.clear();
  for (int j = 0; j <= tree_depth_ + 1; ++j) levels_.push_back(j);
  vertex_level_ = tree_depth_ + 1;
}

SurfaceGrid::SurfaceGrid(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::string name, const std::optional<Tree>& stored)
    : TreeGrid(std::move(name), positions), faces_(faces) {
  if (positions.empty() || positions.size() % 3 || faces.empty() || faces.size() % 3) throw std::invalid_argument("a surface's grid needs positions [V x 3] and faces [F x 3]");
  const int nV = static_cast<int>(positions.size() / 3), nF = static_cast<int>(faces.size() / 3);
  auto t = std::chrono::steady_clock::now();
  if (stored) {   // a stored tree: read, not recomputed (its measured diameters are the method's, not stored: NaN)
    if (static_cast<int>(stored->codes.size()) != nV) throw std::invalid_argument("the stored tree of '" + name_ + "' has " + std::to_string(stored->codes.size()) + " codes; the surface has " + std::to_string(nV) + " vertices");
    setTree(stored->codes, stored->depth, stored->slots);
  } else {
    const bisection::Tree tree = subjectTree(positions.data(), nV, faces.data(), nF);
    timings_["ladder_s"] = seconds_since(t);
    diameter_ = tree.diameter;
    setTree(tree.codes, tree.depth, tree.slots);
  }
  assemble(positions, faces);
  measure_ = fine_.star0.sum();
  lambda_max_ = 4 * M_PI * nV / measure_;   // Weyl: the grid's top
}
void SurfaceGrid::assemble(const std::vector<double>& positions, const std::vector<std::int32_t>& faces) {
  const int nV = static_cast<int>(positions.size() / 3), nF = static_cast<int>(faces.size() / 3);
  const auto t = std::chrono::steady_clock::now();
  const auto dec = geometry::assembleDECOperators(geometry::surfaceArrays(positions.data(), nV, faces.data(), nF, geometry::intrinsicOptions(true)));
  fine_.d0 = dec.d0;
  fine_.d1 = dec.d1;
  fine_.star0 = dec.hodge0.diagonal();
  fine_.star1 = dec.hodge1.diagonal();
  timings_["operators_s"] = seconds_since(t);
}
SurfaceGrid::SurfaceGrid(const Tree& stored, double area, std::function<std::pair<std::vector<double>, std::vector<std::int32_t>>()> read, std::string name)
    : TreeGrid(std::move(name), {}) {
  if (!(area > 0) || !std::isfinite(area)) throw std::invalid_argument("the area of '" + name_ + "' must be positive to grid it from its stored tree");
  setTree(stored.codes, stored.depth, stored.slots);   // the stored tree: read, not recomputed (its measured diameters are the method's: NaN)
  measure_ = area;
  lambda_max_ = 4 * M_PI * static_cast<double>(stored.codes.size()) / area;
  geometry_read_ = false;
  load_ = [this, read = std::move(read)] {
    auto [positions, faces] = read();
    if (positions.size() != 3 * codes_.size() || faces.empty() || faces.size() % 3)
      throw std::invalid_argument("the geometry of '" + name_ + "' does not fit its stored tree of " + std::to_string(codes_.size()) + " vertices");
    assemble(positions, faces);
    positions_ = std::move(positions);
    faces_ = std::move(faces);
  };
}
namespace {
// a graph manifold's tree: per connected piece, each part halved by equal mass across its weighted diameter (Dijkstra from a seed, from the farthest
// vertex a, from the farthest from it b; the part sorted, stably, by d_a - d_b, the unreachable last; the cut at half the mass), each side keeping at
// least the vertices its leaves need, down to the depth every piece reaches (floor(log2 of the smallest piece's vertices)). Codes h 2^depth + t.
bisection::Tree graph_tree(std::int64_t n, const std::vector<std::int32_t>& edges, const std::vector<double>& length, const Eigen::VectorXd& mass) {
  std::vector<std::vector<std::pair<std::int64_t, double>>> adj(static_cast<std::size_t>(n));
  for (std::size_t e = 0; e < length.size(); ++e) {
    adj[static_cast<std::size_t>(edges[2 * e])].emplace_back(edges[2 * e + 1], length[e]);
    adj[static_cast<std::size_t>(edges[2 * e + 1])].emplace_back(edges[2 * e], length[e]);
  }
  std::vector<std::int64_t> piece(static_cast<std::size_t>(n), -1);   // connected pieces, numbered by their lowest vertex
  std::vector<std::vector<std::int64_t>> pieces;
  for (std::int64_t v = 0; v < n; ++v) {
    if (piece[static_cast<std::size_t>(v)] >= 0) continue;
    pieces.push_back({v});
    piece[static_cast<std::size_t>(v)] = static_cast<std::int64_t>(pieces.size() - 1);
    for (std::size_t i = 0; i < pieces.back().size(); ++i)
      for (const auto& [w, l] : adj[static_cast<std::size_t>(pieces.back()[i])])
        if (piece[static_cast<std::size_t>(w)] < 0) { piece[static_cast<std::size_t>(w)] = piece[static_cast<std::size_t>(v)]; pieces.back().push_back(w); }
    std::sort(pieces.back().begin(), pieces.back().end());
  }
  std::size_t smallest = static_cast<std::size_t>(n);
  for (const auto& p : pieces) smallest = std::min(smallest, p.size());
  int depth = 0;
  while ((std::size_t(2) << depth) <= smallest) ++depth;
  std::vector<char> in(static_cast<std::size_t>(n), 0);
  std::vector<double> dist(static_cast<std::size_t>(n));
  auto sweep = [&](std::int64_t from, const std::vector<std::int64_t>& part) {
    for (const auto v : part) dist[static_cast<std::size_t>(v)] = std::numeric_limits<double>::infinity();
    using Q = std::pair<double, std::int64_t>;
    std::priority_queue<Q, std::vector<Q>, std::greater<Q>> q;
    dist[static_cast<std::size_t>(from)] = 0;
    q.emplace(0.0, from);
    while (!q.empty()) {
      const auto [d, v] = q.top();
      q.pop();
      if (d > dist[static_cast<std::size_t>(v)]) continue;
      for (const auto& [w, l] : adj[static_cast<std::size_t>(v)])
        if (in[static_cast<std::size_t>(w)] && d + l < dist[static_cast<std::size_t>(w)]) { dist[static_cast<std::size_t>(w)] = d + l; q.emplace(d + l, w); }
    }
    std::int64_t far = from;
    for (const auto v : part) if (std::isfinite(dist[static_cast<std::size_t>(v)]) && dist[static_cast<std::size_t>(v)] > dist[static_cast<std::size_t>(far)]) far = v;
    return far;
  };
  bisection::Tree t;
  t.depth = depth;
  t.finest = depth;
  t.slots = static_cast<int>(pieces.size());
  t.codes.assign(static_cast<std::size_t>(n), -1);
  std::function<void(std::vector<std::int64_t>, int, std::int64_t, std::int64_t)> halve = [&](std::vector<std::int64_t> part, int level, std::int64_t code, std::int64_t h) {
    if (level == depth) {
      for (const auto v : part) t.codes[static_cast<std::size_t>(v)] = static_cast<std::int32_t>((h << depth) + code);
      return;
    }
    for (const auto v : part) in[static_cast<std::size_t>(v)] = 1;
    const std::int64_t a = sweep(part.front(), part);   // the farthest from a seed
    const std::int64_t b = sweep(a, part);              // the farthest from a; dist now holds the distances from a
    std::vector<double> da(part.size());
    for (std::size_t i = 0; i < part.size(); ++i) da[i] = dist[static_cast<std::size_t>(part[i])];
    sweep(b, part);                                     // dist: the distances from b
    for (const auto v : part) in[static_cast<std::size_t>(v)] = 0;
    std::vector<std::size_t> idx(part.size());
    std::iota(idx.begin(), idx.end(), std::size_t(0));
    auto key = [&](std::size_t i) { const double x = da[i] - dist[static_cast<std::size_t>(part[i])]; return std::isfinite(x) ? x : std::numeric_limits<double>::infinity(); };
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t x, std::size_t y) { return key(x) < key(y); });
    double total = 0, run = 0;
    for (const auto v : part) total += mass[v];
    std::size_t cut = 0;
    while (cut < idx.size() && (run + mass[part[idx[cut]]] <= 0.5 * total || cut == 0)) run += mass[part[idx[cut++]]];
    const std::size_t need = std::size_t(1) << (depth - level - 1);   // each side keeps a vertex for each of its leaves
    cut = std::clamp(cut, need, part.size() - need);
    std::vector<std::int64_t> first, second;
    for (std::size_t k = 0; k < idx.size(); ++k) (k < cut ? first : second).push_back(part[idx[k]]);
    halve(std::move(first), level + 1, 2 * code, h);
    halve(std::move(second), level + 1, 2 * code + 1, h);
  };
  for (std::size_t h = 0; h < pieces.size(); ++h) halve(pieces[h], 0, 0, static_cast<std::int64_t>(h));
  return t;
}
}  // namespace

GraphGrid::GraphGrid(const std::vector<double>& positions, const std::vector<std::int32_t>& edges, std::string name, const std::optional<Tree>& stored)
    : TreeGrid(std::move(name), positions), edges_(edges) {
  if (positions.empty() || positions.size() % 3 || edges.size() % 2) throw std::invalid_argument("a graph manifold's grid needs positions [V x 3] and edges [E x 2]");
  const std::int64_t nV = static_cast<std::int64_t>(positions.size() / 3);
  const std::vector<double> length = assemble(positions, edges);
  const auto t = std::chrono::steady_clock::now();
  if (stored) {
    if (static_cast<std::int64_t>(stored->codes.size()) != nV) throw std::invalid_argument("the stored tree of '" + name_ + "' has " + std::to_string(stored->codes.size()) + " codes; the graph manifold has " + std::to_string(nV) + " vertices");
    setTree(stored->codes, stored->depth, stored->slots);
  } else {
    Eigen::VectorXd mass = fine_.star0;
    if (!(mass.sum() > 0)) mass.setOnes();
    for (std::int64_t v = 0; v < nV; ++v) if (!(mass[v] > 0)) mass[v] = 0;
    const bisection::Tree tree = graph_tree(nV, edges, length, mass);
    timings_["tree_s"] = seconds_since(t);
    setTree(tree.codes, tree.depth, tree.slots);
  }
}
GraphGrid::GraphGrid(const Tree& stored, double total_length, double lambda_max, std::function<std::pair<std::vector<double>, std::vector<std::int32_t>>()> read, std::string name)
    : TreeGrid(std::move(name), {}) {
  if (!(total_length > 0) || !(lambda_max > 0)) throw std::invalid_argument("the length and lambda_max of '" + name_ + "' must be positive to grid it from its stored tree");
  setTree(stored.codes, stored.depth, stored.slots);
  measure_ = total_length;
  lambda_max_ = lambda_max;
  geometry_read_ = false;
  load_ = [this, read = std::move(read)] {
    auto [positions, edges] = read();
    if (positions.size() != 3 * codes_.size() || edges.size() % 2)
      throw std::invalid_argument("the geometry of '" + name_ + "' does not fit its stored tree of " + std::to_string(codes_.size()) + " vertices");
    const double keep_measure = measure_, keep_top = lambda_max_;   // the stored values stay the grid's
    assemble(positions, edges);
    measure_ = keep_measure; lambda_max_ = keep_top;
    positions_ = std::move(positions);
    edges_ = std::move(edges);
  };
}
std::vector<double> GraphGrid::assemble(const std::vector<double>& positions, const std::vector<std::int32_t>& edges) {
  const std::int64_t nV = static_cast<std::int64_t>(positions.size() / 3), nE = static_cast<std::int64_t>(edges.size() / 2);
  std::vector<double> length(static_cast<std::size_t>(nE));
  std::vector<Eigen::Triplet<double>> d0;
  fine_.star0 = Eigen::VectorXd::Zero(nV);
  fine_.star1.resize(nE);
  for (std::int64_t e = 0; e < nE; ++e) {
    const std::int64_t a = edges[2 * e], b = edges[2 * e + 1];
    if (a < 0 || a >= nV || b < 0 || b >= nV || a == b) throw std::invalid_argument("edge " + std::to_string(e) + " of '" + name_ + "' does not join two vertices of its " + std::to_string(nV));
    double l2 = 0;
    for (int k = 0; k < 3; ++k) l2 += std::pow(positions[3 * b + k] - positions[3 * a + k], 2);
    length[e] = std::sqrt(l2);
    if (!(length[e] > 0)) throw std::invalid_argument("edge " + std::to_string(e) + " of '" + name_ + "' has no length (its two vertices coincide)");
    d0.emplace_back(e, a, -1.0);
    d0.emplace_back(e, b, 1.0);
    fine_.star1[e] = 1.0 / length[e];
    fine_.star0[a] += 0.5 * length[e];   // a vertex's dual cell: half of each of its edges
    fine_.star0[b] += 0.5 * length[e];
  }
  fine_.d0.resize(nE, nV);
  fine_.d0.setFromTriplets(d0.begin(), d0.end());
  measure_ = fine_.star0.sum();
  for (std::int64_t v = 0; v < nV; ++v) {   // Gershgorin on star0^-1 (d0' star1 d0): every eigenvalue is at most 2 (the star1 of v's edges) / star0(v)
    double degree = 0;
    for (Eigen::SparseMatrix<double>::InnerIterator it(fine_.d0, static_cast<Eigen::Index>(v)); it; ++it) degree += fine_.star1[it.row()];   // column v: v's edges
    if (fine_.star0[v] > 0) lambda_max_ = std::max(lambda_max_, 2 * degree / fine_.star0[v]);
  }
  return length;
}

void TreeGrid::geometry() const {
  std::call_once(geometry_once_, [this] {
    if (!load_) return;
    const auto t = std::chrono::steady_clock::now();
    load_();
    std::lock_guard<std::mutex> lock(mutex_);
    geometry_read_ = true;
    timings_["geometry_s"] = seconds_since(t);
  });
}
bool TreeGrid::geometryRead() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return geometry_read_;
}
double SurfaceGrid::lambdaMaxPowerIteration() const {
  geometry();
  std::lock_guard<std::mutex> lock(mutex_);
  if (!lambda_max_power_) {
    const auto t = std::chrono::steady_clock::now();
    const Eigen::SparseMatrix<double> L = fine_.d0.transpose() * fine_.star1.asDiagonal() * fine_.d0;   // the cotan Laplacian d0' star1 d0 (intrinsic Delaunay)
    lambda_max_power_ = grid::lambdaMax(L, fine_.star0);
    timings_["lambda_max_power_iteration_s"] = seconds_since(t);
  }
  return *lambda_max_power_;
}
int SurfaceGrid::weylLevels() const { return grid::weylLevels(measure_, lambdaMaxPowerIteration()); }
int TreeGrid::uniformLevel(const GridMode& mode) const {
  if (mode.grid_cell_vertices < 1) throw std::invalid_argument("the uniform mode needs a grid cell size in vertices (grid_cell_vertices) for '" + name_ + "'");
  std::vector<double> sizes;
  for (const int j : levels_) sizes.push_back(static_cast<double>(elements()) / static_cast<double>(occupied(j)));   // the mean occupied code's vertices
  return levels_[nearest_on_log(sizes, static_cast<double>(mode.grid_cell_vertices))];
}
std::pair<std::int64_t, std::int64_t> TreeGrid::range(int j, std::int64_t cell) const {
  need(j);
  if (j == vertex_level_) return {order_.rankOf(cell), order_.rankOf(cell) + 1};
  const int shift = tree_depth_ - j;
  const auto lo = std::lower_bound(sorted_codes_.begin(), sorted_codes_.end(), static_cast<std::int64_t>(cell) << shift, [](std::int32_t c, std::int64_t v) { return c >= 0 && c < v; });
  const auto hi = std::lower_bound(sorted_codes_.begin(), sorted_codes_.end(), static_cast<std::int64_t>(cell + 1) << shift, [](std::int32_t c, std::int64_t v) { return c >= 0 && c < v; });
  return {lo - sorted_codes_.begin(), hi - sorted_codes_.begin()};
}
const grid::Level& TreeGrid::level(int j) const {
  need(j);
  geometry();
  std::lock_guard<std::mutex> lock(mutex_);
  auto& p = cache_[j];
  if (!p) {
    const auto t = std::chrono::steady_clock::now();
    p = std::make_shared<const grid::Level>(j == vertex_level_ ? grid::vertexLevel(fine_, codes_, tree_depth_, slots_)
                                                                 : grid::dyadicLevel(fine_, codes_, tree_depth_, slots_, j));
    timings_["level_" + std::to_string(j) + "_s"] = seconds_since(t);
  }
  return *p;
}
std::int64_t TreeGrid::cellOf(int j, std::int64_t vertex) const {
  if (vertex < 0 || vertex >= elements()) throw std::invalid_argument("vertex " + std::to_string(vertex) + " is not one of the " + std::to_string(elements()) + " of '" + name_ + "'");
  return level(j).cellOf[static_cast<std::size_t>(vertex)];
}
double TreeGrid::diameter(int j) const {
  need(j);
  return j < static_cast<int>(diameter_.size()) ? diameter_[static_cast<std::size_t>(j)] : std::nan("");
}
std::int64_t TreeGrid::occupied(int j) const {   // from the tree's codes alone (no geometry): level j's cell of a vertex is its code >> (depth - j)
  need(j);
  if (j == vertex_level_) return elements();
  std::set<std::int32_t> seen;
  for (const auto c : codes_) if (c >= 0) seen.insert(c >> (tree_depth_ - j));
  return static_cast<std::int64_t>(seen.size());
}
std::pair<double, double> TreeGrid::band(int j, const GridMode& mode) const {
  const double hi = weyl(static_cast<double>(occupied(j)));
  const auto up = coarser(j, mode);
  const double lo = up ? weyl(static_cast<double>(occupied(*up))) : 0.0;
  return {lo, std::min(hi, lambda_max_)};
}
std::vector<std::int64_t> TreeGrid::members(int j, std::int64_t cell) const {
  std::vector<std::int64_t> out;
  const auto& of = level(j).cellOf;
  for (std::size_t v = 0; v < of.size(); ++v) if (of[v] == cell) out.push_back(static_cast<std::int64_t>(v));
  return out;
}
std::int64_t TreeGrid::centre(int j, std::int64_t cell) const {
  const grid::Level& L = level(j);   // (reads the geometry)
  if (cell < 0 || cell >= L.cells) throw std::invalid_argument("tile " + std::to_string(cell) + " is not one of the " + std::to_string(L.cells) + " codes of level " + std::to_string(j));
  std::lock_guard<std::mutex> lock(mutex_);
  auto& c = centres_[j];
  if (c.empty()) {
    const std::vector<double> mass(fine_.star0.data(), fine_.star0.data() + fine_.star0.size());
    c = grid::tileCentres(positions_.data(), L.cellOf, static_cast<int>(L.cells), mass);
  }
  return c[static_cast<std::size_t>(cell)];
}
void TreeGrid::incidence() const {
  geometry();
  std::lock_guard<std::mutex> lock(mutex_);
  if (!edge_ends_.empty() || fine_.d0.rows() == 0) return;
  const auto V = static_cast<std::size_t>(elements());
  edge_ends_.assign(static_cast<std::size_t>(fine_.d0.rows()), {-1, -1});
  for (int col = 0; col < fine_.d0.outerSize(); ++col)
    for (Eigen::SparseMatrix<double>::InnerIterator it(fine_.d0, col); it; ++it) edge_ends_[static_cast<std::size_t>(it.row())][it.value() < 0 ? 0 : 1] = col;   // tail -1, tip +1
  vertex_edges_.assign(V, {});
  for (std::size_t e = 0; e < edge_ends_.size(); ++e) for (const auto v : edge_ends_[e]) vertex_edges_[static_cast<std::size_t>(v)].push_back(static_cast<std::int64_t>(e));
  // the faces of the same complex (the intrinsic triangulation's d1 rows): a face's corners are its edges' ends
  std::vector<std::set<std::int64_t>> corners(static_cast<std::size_t>(fine_.d1.rows()));
  for (int e = 0; e < fine_.d1.outerSize(); ++e)
    for (Eigen::SparseMatrix<double>::InnerIterator it(fine_.d1, e); it; ++it) for (const auto v : edge_ends_[static_cast<std::size_t>(e)]) corners[static_cast<std::size_t>(it.row())].insert(v);
  face_corners_.assign(corners.size(), {-1, -1, -1});
  vertex_faces_.assign(V, {});
  for (std::size_t f = 0; f < corners.size(); ++f) {
    std::size_t i = 0;
    for (const auto v : corners[f]) if (i < 3) { face_corners_[f][i++] = v; vertex_faces_[static_cast<std::size_t>(v)].push_back(static_cast<std::int64_t>(f)); }
  }
}
namespace {
// the edges (faces) touching a grid cell, sorted unique, and for each how many of its ends (corners) lie in distinct grid cells and whether all lie in it
template <class Ends>
std::vector<std::int64_t> touching(const TreeGrid& g, int j, std::int64_t c, const std::vector<std::vector<std::int64_t>>& of_vertex, Ends ends, int want) {
  const auto& cellOf = g.cellsOf(j);
  const auto [a, b] = g.range(j, c);
  std::set<std::int64_t> seen;
  for (std::int64_t k = a; k < b; ++k) for (const auto x : of_vertex[static_cast<std::size_t>(g.order().at(k))]) seen.insert(x);
  std::vector<std::int64_t> out;
  for (const auto x : seen) {
    std::set<std::int32_t> cells;
    for (const auto v : ends(x)) cells.insert(cellOf[static_cast<std::size_t>(v)]);
    const int n = static_cast<int>(cells.size());
    if (want == 1 ? n == 1 : want == 2 ? n >= 2 : n == 3) out.push_back(x);
  }
  return out;
}
}  // namespace
std::vector<std::int64_t> TreeGrid::insideEdges(int j, std::int64_t c) const {
  incidence();
  return touching(*this, j, c, vertex_edges_, [&](std::int64_t e) { const auto& p = edge_ends_[static_cast<std::size_t>(e)]; return std::vector<std::int64_t>{p[0], p[1]}; }, 1);
}
std::vector<std::int64_t> TreeGrid::crossingEdges(int j, std::int64_t c) const {
  incidence();
  return touching(*this, j, c, vertex_edges_, [&](std::int64_t e) { const auto& p = edge_ends_[static_cast<std::size_t>(e)]; return std::vector<std::int64_t>{p[0], p[1]}; }, 2);
}
std::vector<std::int64_t> TreeGrid::insideFaces(int j, std::int64_t c) const {
  incidence();
  return touching(*this, j, c, vertex_faces_, [&](std::int64_t f) { const auto& q = face_corners_[static_cast<std::size_t>(f)]; return std::vector<std::int64_t>{q[0], q[1], q[2]}; }, 1);
}
std::vector<std::int64_t> TreeGrid::crossingFaces(int j, std::int64_t c) const {
  incidence();
  return touching(*this, j, c, vertex_faces_, [&](std::int64_t f) { const auto& q = face_corners_[static_cast<std::size_t>(f)]; return std::vector<std::int64_t>{q[0], q[1], q[2]}; }, 2);
}
std::vector<std::int64_t> TreeGrid::junctionFaces(int j, std::int64_t c) const {
  incidence();
  return touching(*this, j, c, vertex_faces_, [&](std::int64_t f) { const auto& q = face_corners_[static_cast<std::size_t>(f)]; return std::vector<std::int64_t>{q[0], q[1], q[2]}; }, 3);
}
Order TreeGrid::edgeOrder(int j) const {
  incidence();
  const auto& cellOf = cellsOf(j);
  const std::size_t E = edge_ends_.size();
  Order o;
  o.count = static_cast<std::int64_t>(E);
  o.order.resize(E);
  std::iota(o.order.begin(), o.order.end(), std::int64_t(0));
  auto key = [&](std::int64_t e) {   // (the lower grid cell, the higher): an inside edge (c, c), a crossing edge the pair it joins
    const auto& p = edge_ends_[static_cast<std::size_t>(e)];
    const std::int64_t a = cellOf[static_cast<std::size_t>(p[0])], b = cellOf[static_cast<std::size_t>(p[1])];
    return std::make_pair(std::min(a, b), std::max(a, b));
  };
  std::stable_sort(o.order.begin(), o.order.end(), [&](std::int64_t x, std::int64_t y) { return key(x) < key(y); });
  o.rank.resize(E);
  for (std::size_t k = 0; k < E; ++k) o.rank[static_cast<std::size_t>(o.order[k])] = static_cast<std::int64_t>(k);
  return o;
}
std::vector<std::pair<std::int64_t, std::int64_t>> TreeGrid::pieces() const {
  std::vector<std::pair<std::int64_t, std::int64_t>> out;
  for (std::int64_t c = 0; c < cells(0); ++c) {
    const auto [a, b] = range(0, c);
    if (b > a) out.emplace_back(a, b - a);
  }
  return out;
}
std::string TreeGrid::storedTree() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return stored_tree_;
}
void TreeGrid::noteStoredTree(std::string id) const {
  std::lock_guard<std::mutex> lock(mutex_);
  stored_tree_ = std::move(id);
}
std::map<std::string, double> TreeGrid::timings() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return timings_;
}

// ── LatticeGrid ───────────────────────────────────────────────────────────────────────────────

LatticeGrid::LatticeGrid(std::vector<std::int64_t> counts, std::vector<double> spacings, std::vector<double> origins, std::string name)
    : FactorGrid(std::move(name)), counts_(std::move(counts)), spacings_(std::move(spacings)), origins_(std::move(origins)) {
  if (counts_.empty() || counts_.size() != spacings_.size()) throw std::invalid_argument("a lattice's grid needs a count and a spacing along each axis");
  if (origins_.empty()) origins_.assign(counts_.size(), 0.0);
  if (origins_.size() != counts_.size()) throw std::invalid_argument("a lattice's grid needs an origin along each axis");
  for (std::size_t a = 0; a < counts_.size(); ++a) {
    if (counts_[a] < 1 || !(spacings_[a] > 0)) throw std::invalid_argument("a lattice's axis needs a count >= 1 and a spacing > 0");
    elements_ *= counts_[a];
    while ((counts_[a] + (std::int64_t(1) << top_) - 1) >> top_ > 1) ++top_;   // the block size that makes every axis one block
  }
  order_ = Order::identityOf(elements_);
  for (int j = 0; j <= top_; ++j) levels_.push_back(j);
}
std::vector<std::int64_t> LatticeGrid::blocks(int j) const {
  need(j);
  const int e = top_ - j;
  std::vector<std::int64_t> b;
  for (const auto n : counts_) b.push_back((n + (std::int64_t(1) << e) - 1) >> e);
  return b;
}
std::vector<std::int64_t> LatticeGrid::unravel(std::int64_t i, const std::vector<std::int64_t>& shape) const {
  std::vector<std::int64_t> m(shape.size());
  for (std::size_t a = shape.size(); a-- > 0;) { m[a] = i % shape[a]; i /= shape[a]; }
  return m;
}
std::int64_t LatticeGrid::ravel(const std::vector<std::int64_t>& m, const std::vector<std::int64_t>& shape) const {
  std::int64_t i = 0;
  for (std::size_t a = 0; a < shape.size(); ++a) i = i * shape[a] + m[a];
  return i;
}
const grid::Level& LatticeGrid::level(int j) const {   // closed form: the count of grid cells only, nothing per sample
  need(j);
  std::lock_guard<std::mutex> lock(mutex_);
  auto& p = cache_[j];
  if (!p) {
    grid::Level L;
    L.ladder = grid::Level::Ladder::time;
    L.level = j;
    L.cells = 1;
    for (const auto b : blocks(j)) L.cells *= b;
    p = std::make_shared<const grid::Level>(std::move(L));
  }
  return *p;
}
std::int64_t LatticeGrid::cellOf(int j, std::int64_t element) const {
  if (element < 0 || element >= elements_) throw std::invalid_argument("sample " + std::to_string(element) + " is not one of the " + std::to_string(elements_) + " of '" + name_ + "'");
  auto m = unravel(element, counts_);
  for (auto& x : m) x >>= (top_ - j);
  return ravel(m, blocks(j));
}
std::pair<std::int64_t, std::int64_t> LatticeGrid::range(int j, std::int64_t c) const {
  if (counts_.size() == 1) return block(j, c).front();
  throw std::invalid_argument("'" + name_ + "' is a lattice: a grid cell is a block of samples (block), not a range of positions");
}
std::vector<std::pair<std::int64_t, std::int64_t>> LatticeGrid::block(int j, std::int64_t c) const {
  const auto b = blocks(j);
  const auto m = unravel(c, b);
  const int e = top_ - j;
  std::vector<std::pair<std::int64_t, std::int64_t>> out;
  for (std::size_t a = 0; a < b.size(); ++a) out.emplace_back(m[a] << e, std::min((m[a] + 1) << e, counts_[a]));
  return out;
}
double LatticeGrid::measure(int j, std::int64_t c) const {
  double v = 1;
  const auto bl = block(j, c);
  for (std::size_t a = 0; a < bl.size(); ++a) v *= static_cast<double>(bl[a].second - bl[a].first) * spacings_[a];   // the samples' dual cells
  return v;
}
double LatticeGrid::scale(int j) const { return 1.0 / (2.0 * std::ldexp(1.0, top_ - j) * *std::min_element(spacings_.begin(), spacings_.end())); }
double LatticeGrid::lambdaMax() const {
  double l = 0;
  for (const double h : spacings_) l += std::pow(M_PI / h, 2);
  return l;
}
std::optional<std::pair<int, std::int64_t>> LatticeGrid::parent(int j, std::int64_t c, const GridMode& mode) const {
  const auto up = coarser(j, mode);
  if (!up) return std::nullopt;
  auto m = unravel(c, blocks(j));
  for (auto& x : m) x >>= (j - *up);
  return std::make_pair(*up, ravel(m, blocks(*up)));
}
grid::Children LatticeGrid::children(int j, std::int64_t c, const GridMode& mode) const {
  const auto down = finer(j, mode);
  if (!down) return {};
  grid::Children out{*down, {}};
  const auto fine = blocks(*down);
  const auto m = unravel(c, blocks(j));
  const int d = *down - j;
  std::vector<std::int64_t> lo(m.size()), hi(m.size()), at(m.size());
  for (std::size_t a = 0; a < m.size(); ++a) { lo[a] = m[a] << d; hi[a] = std::min((m[a] + 1) << d, fine[a]); at[a] = lo[a]; }
  while (true) {   // every block of the finer level inside it, row-major
    out.codes.push_back(ravel(at, fine));
    std::size_t a = m.size();
    while (a-- > 0) { if (++at[a] < hi[a]) break; at[a] = lo[a]; }
    if (a == static_cast<std::size_t>(-1)) break;
  }
  return out;
}
std::vector<std::int64_t> LatticeGrid::neighbours(int j, std::int64_t c) const {
  const auto b = blocks(j);
  const auto m = unravel(c, b);
  std::vector<std::int64_t> out;
  for (std::size_t a = 0; a < m.size(); ++a)
    for (const int s : {-1, 1}) {
      auto n = m;
      n[a] += s;
      if (n[a] >= 0 && n[a] < b[a]) out.push_back(ravel(n, b));
    }
  std::sort(out.begin(), out.end());
  return out;
}
int LatticeGrid::uniformLevel(const GridMode& mode) const {
  if (mode.grid_cell_vertices < 1) throw std::invalid_argument("the uniform mode needs a grid cell size in samples of the lattice (grid_cell_vertices) for '" + name_ + "'");
  std::vector<double> sizes;
  for (const int j : levels_) sizes.push_back(std::pow(2.0, static_cast<double>((top_ - j) * static_cast<int>(counts_.size()))));
  return levels_[nearest_on_log(sizes, static_cast<double>(mode.grid_cell_vertices))];
}

// ── ChannelGrid, PointGrid ────────────────────────────────────────────────────────────────────

ChannelGrid::ChannelGrid(std::shared_ptr<const SurfaceGrid> surface, std::vector<std::int64_t> vertex_channel, std::int64_t channels, std::string name)
    : FactorGrid(std::move(name)), surface_(std::move(surface)), vertex_channel_(std::move(vertex_channel)), channels_(channels) {
  if (!surface_) throw std::invalid_argument("a channel grid needs its surface");
  if (static_cast<std::int64_t>(vertex_channel_.size()) != surface_->elements())
    throw std::invalid_argument("the vertex-to-channel map has " + std::to_string(vertex_channel_.size()) + " entries; the surface has " + std::to_string(surface_->elements()) + " vertices");
  for (const auto c : vertex_channel_)
    if (c < 0 || c >= channels_) throw std::invalid_argument("the vertex-to-channel map names channel " + std::to_string(c) + " of " + std::to_string(channels_));
  levels_ = surface_->levels();
  vertex_level_ = surface_->vertexLevel();
  std::vector<std::int32_t> first(static_cast<std::size_t>(channels_), -1);   // each channel's first vertex's position: its key in the order
  for (std::int64_t k = 0; k < surface_->elements(); ++k) {
    auto& f = first[static_cast<std::size_t>(vertex_channel_[static_cast<std::size_t>(surface_->order().at(k))])];
    if (f < 0) f = static_cast<std::int32_t>(k);
  }
  channel_order_ = Order::ofCodes(first);
}
int ChannelGrid::uniformLevel(const GridMode& mode) const { return surface_->levels(mode).front(); }
std::vector<std::int64_t> ChannelGrid::channelsOf(int j, std::int64_t cell) const {
  std::vector<std::int64_t> out;
  for (const auto v : surface_->members(j, cell)) out.push_back(vertex_channel_[static_cast<std::size_t>(v)]);
  std::sort(out.begin(), out.end());
  return out;
}

PointGrid::PointGrid(std::string name) : FactorGrid(std::move(name)), one_(grid::lineLevel(1, 1.0, 0)) { levels_ = {0}; }
const grid::Level& PointGrid::level(int k) const {
  need(k);
  return one_;
}
std::pair<std::int64_t, std::int64_t> PointGrid::range(int k, std::int64_t cell) const {
  need(k);
  return cell == 0 ? std::make_pair(std::int64_t(0), std::int64_t(1)) : std::make_pair(std::int64_t(0), std::int64_t(0));
}
std::int64_t PointGrid::cellOf(int k, std::int64_t element) const {
  need(k);
  if (element != 0) throw std::invalid_argument("'" + name_ + "' is one point: element 0 only");
  return 0;
}

// ── ProductGrid ───────────────────────────────────────────────────────────────────────────────

ProductGrid::ProductGrid(std::shared_ptr<const FactorGrid> space, std::shared_ptr<const FactorGrid> time, std::string name)
    : space_(std::move(space)), time_(std::move(time)), name_(std::move(name)) {
  if (!space_ || !time_) throw std::invalid_argument("a product grid needs its two factors");
  if (space_->kind() == FactorGrid::Kind::time) throw std::invalid_argument("the space factor of '" + name_ + "' is a line: the product is space x time");
  if (time_->kind() == FactorGrid::Kind::space) throw std::invalid_argument("the time factor of '" + name_ + "' is a surface: the product is space x time");
}
std::int64_t ProductGrid::code(const JointCell& c) const {
  const std::int64_t ns = space_->cells(c.space_level), nt = time_->cells(c.time_level);
  if (c.space_cell < 0 || c.space_cell >= ns || c.time_cell < 0 || c.time_cell >= nt) throw std::invalid_argument("the joint cell is outside its levels' cells");
  return c.space_cell + ns * c.time_cell;
}
std::vector<JointCell> ProductGrid::neighbours(const JointCell& c) const {
  const int j = c.space_level, k = c.time_level;
  std::shared_ptr<const grid::ProductLevel> p;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto key = std::make_pair(j, k);
    auto it = products_.find(key);
    if (it == products_.end()) {
      std::shared_ptr<const grid::ProductLevel> made;
      const bool complex = dynamic_cast<const TreeGrid*>(space_.get()) || dynamic_cast<const ChannelGrid*>(space_.get());   // a level with its complex (a lattice's is closed form)
      if (cells(j, k) <= kProductLevelLimit && complex) made = std::make_shared<const grid::ProductLevel>(grid::productLevel(space_->level(j), time_->level(k)));
      it = products_.emplace(key, made).first;   // none: a point in space (nxr-neuro's product takes a surface level first), or above the limit
    }
    p = it->second;
  }
  std::vector<JointCell> out;
  const std::int64_t ns = space_->cells(j);
  if (p) {
    for (const auto q : grid::productNeighbours(*p, code(c))) out.push_back(JointCell{j, q % ns, k, q / ns});
    return out;
  }
  if (space_->kind() != FactorGrid::Kind::point)
    for (const auto s : space_->neighbours(j, c.space_cell)) out.push_back(JointCell{j, s, k, c.time_cell});
  for (const auto t : time_->neighbours(k, c.time_cell)) out.push_back(JointCell{j, c.space_cell, k, t});
  return out;
}

std::shared_ptr<const ProductGrid> Grid::joint() const {
  if (product) return product;
  if (!factor) throw std::invalid_argument("an empty grid");
  if (factor->kind() == FactorGrid::Kind::time) return std::make_shared<const ProductGrid>(std::make_shared<const PointGrid>("no space"), factor, factor->name());
  return std::make_shared<const ProductGrid>(factor, std::make_shared<const PointGrid>("no time"), factor->name());
}

}  // namespace nxr::grid
