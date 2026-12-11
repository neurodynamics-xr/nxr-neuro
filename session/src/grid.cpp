// nxr::grid — the grid of a manifold (nxr/grid/grid.h): arithmetic from count and spacing, nxr-neuro's levels used as they are.
#include "nxr/grid/grid.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <stdexcept>

#include "nxr/geometry/surface_arrays.h"
#include "nxr/operators/dec.h"
#include "nxr/select/dyadic.h"

namespace nxr::grid {

namespace {

int log2_of_ratio(int r, const char* what) {
  if (r < 2 || (r & (r - 1)) != 0)
    throw std::invalid_argument(std::string("the grid type's ") + what + " ratio is " + std::to_string(r) +
                                ": a power of two >= 2 (the stored ladders are dyadic, so the cells nest only then)");
  int s = 0;
  while ((1 << s) < r) ++s;
  return s;
}
double seconds_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

}  // namespace

void check(const GridType& t) {
  log2_of_ratio(t.space_ratio, "space");
  log2_of_ratio(t.time_ratio, "time");
  if (t.space_on != "lambda" && t.space_on != "sqrt_lambda") throw std::invalid_argument("the grid type's space is measured on lambda or sqrt_lambda, not '" + t.space_on + "'");
  if (t.time_on != "frequency") throw std::invalid_argument("the grid type's time is measured on frequency, not '" + t.time_on + "'");
}
int spaceStep(const GridType& t) {
  check(t);
  return log2_of_ratio(t.space_ratio, "space") * (t.space_on == "sqrt_lambda" ? 2 : 1);
}
int timeStep(const GridType& t) {
  check(t);
  return log2_of_ratio(t.time_ratio, "time");
}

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

bool FactorGrid::has(int k) const { return std::find(levels_.begin(), levels_.end(), k) != levels_.end(); }
void FactorGrid::need(int k) const {
  if (!has(k)) throw std::invalid_argument("'" + name_ + "' has no level " + std::to_string(k) + " (levels " + std::to_string(levels_.front()) + " .. " + std::to_string(levels_.back()) + ")");
}
std::optional<int> FactorGrid::coarser(int k) const {
  need(k);
  const auto it = std::find(levels_.begin(), levels_.end(), k);
  if (kind() == Kind::time) return it + 1 == levels_.end() ? std::nullopt : std::optional<int>(*(it + 1));   // time: a coarser level has longer cells, a higher number
  if (kind() == Kind::space) return it == levels_.begin() ? std::nullopt : std::optional<int>(*(it - 1));  // space: level 0 is the coarsest
  return std::nullopt;
}
std::optional<int> FactorGrid::finer(int k) const {
  need(k);
  const auto it = std::find(levels_.begin(), levels_.end(), k);
  if (kind() == Kind::time) return it == levels_.begin() ? std::nullopt : std::optional<int>(*(it - 1));
  if (kind() == Kind::space) return it + 1 == levels_.end() ? std::nullopt : std::optional<int>(*(it + 1));
  return std::nullopt;
}

// ── LineGrid ──────────────────────────────────────────────────────────────────────────────────

LineGrid::LineGrid(std::int64_t count, double spacing, double origin, std::string unit, std::string name, const GridType& type)
    : FactorGrid(std::move(name)), count_(count), spacing_(spacing), origin_(origin), unit_(std::move(unit)) {
  if (count < 1 || !(spacing > 0) || !std::isfinite(spacing)) throw std::invalid_argument("a line's grid needs a count >= 1 and a spacing > 0");
  const int step = timeStep(type);
  int top = 0;
  while (((count_ + (std::int64_t(1) << top) - 1) >> top) > 1) ++top;   // the coarsest dyadic level: one cell
  for (int k = 0;; k += step) {
    levels_.push_back(k);
    if (k >= top) break;
  }
}
const select::Level& LineGrid::level(int k) const {
  need(k);
  std::lock_guard<std::mutex> lock(mutex_);
  auto& p = cache_[k];
  if (!p) p = std::make_shared<const select::Level>(select::lineLevel(count_, rate(), k));
  return *p;
}
std::int64_t LineGrid::cellOf(int k, std::int64_t sample) const {
  need(k);
  return std::clamp<std::int64_t>(sample, 0, count_ - 1) >> k;
}
double LineGrid::lambdaMax() const { return std::pow(M_PI / spacing_, 2); }
double LineGrid::frequency(int k) const { return 1.0 / (2.0 * std::ldexp(1.0, k) * spacing_); }
std::pair<double, double> LineGrid::band(int k) const {
  const auto up = coarser(k);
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
int LineGrid::chunkLevel(std::int64_t samples) const {
  if (samples < 1 || (samples & (samples - 1)) != 0) throw std::invalid_argument("a chunk of " + std::to_string(samples) + " samples is not a level (not a power of two)");
  int k = 0;
  while ((std::int64_t(1) << k) < samples) ++k;
  if (!has(k)) throw std::invalid_argument("a chunk of " + std::to_string(samples) + " samples is level " + std::to_string(k) + ", not a level of this grid type");
  return k;
}

// ── SurfaceGrid ───────────────────────────────────────────────────────────────────────────────

SurfaceGrid::SurfaceGrid(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::string name, const GridType& type)
    : FactorGrid(std::move(name)), positions_(positions) {
  const int step = spaceStep(type);
  if (positions.empty() || positions.size() % 3 || faces.empty() || faces.size() % 3) throw std::invalid_argument("a surface's grid needs positions [V x 3] and faces [F x 3]");
  const int nV = static_cast<int>(positions.size() / 3), nF = static_cast<int>(faces.size() / 3);
  auto t = std::chrono::steady_clock::now();
  const select::Tree tree = select::subjectTree(positions.data(), nV, faces.data(), nF);
  timings_["ladder_s"] = seconds_since(t);
  codes_ = tree.codes;
  tree_depth_ = tree.depth;
  slots_ = tree.slots;
  diameter_ = tree.diameter;
  t = std::chrono::steady_clock::now();
  const auto dec = operators::assembleDECOperators(geometry::surfaceArrays(positions.data(), nV, faces.data(), nF, geometry::intrinsicOptions(true)));
  fine_.d0 = dec.d0;
  fine_.d1 = dec.d1;
  fine_.star0 = dec.hodge0.diagonal();
  fine_.star1 = dec.hodge1.diagonal();
  timings_["operators_s"] = seconds_since(t);
  area_ = fine_.star0.sum();
  spacing_ = std::sqrt(area_ / nV);
  t = std::chrono::steady_clock::now();
  const Eigen::SparseMatrix<double> L = fine_.d0.transpose() * fine_.star1.asDiagonal() * fine_.d0;   // the cotan Laplacian d0' star1 d0 (intrinsic Delaunay)
  lambda_max_ = grid::lambdaMax(L, fine_.star0);
  timings_["lambda_max_s"] = seconds_since(t);
  lambda_max_weyl_ = 4 * M_PI * nV / area_;
  weyl_levels_ = grid::weylLevels(area_, lambda_max_);
  for (int j = tree_depth_; j >= 0; j -= step) levels_.insert(levels_.begin(), j);   // from the finest, every step-th ladder level
}
const select::Level& SurfaceGrid::level(int j) const {
  need(j);
  std::lock_guard<std::mutex> lock(mutex_);
  auto& p = cache_[j];
  if (!p) {
    const auto t = std::chrono::steady_clock::now();
    p = std::make_shared<const select::Level>(select::dyadicLevel(fine_, codes_, tree_depth_, slots_, j));
    timings_["level_" + std::to_string(j) + "_s"] = seconds_since(t);
  }
  return *p;
}
std::int64_t SurfaceGrid::cellOf(int j, std::int64_t vertex) const {
  if (vertex < 0 || vertex >= elements()) throw std::invalid_argument("vertex " + std::to_string(vertex) + " is not one of the " + std::to_string(elements()) + " of '" + name_ + "'");
  return level(j).cellOf[static_cast<std::size_t>(vertex)];
}
double SurfaceGrid::diameter(int j) const {
  need(j);
  return j < static_cast<int>(diameter_.size()) ? diameter_[static_cast<std::size_t>(j)] : std::nan("");
}
std::int64_t SurfaceGrid::occupied(int j) const {
  std::set<std::int32_t> seen;
  for (const auto c : level(j).cellOf) if (c >= 0) seen.insert(c);
  return static_cast<std::int64_t>(seen.size());
}
std::pair<double, double> SurfaceGrid::band(int j) const {
  const double hi = 4 * M_PI * static_cast<double>(occupied(j)) / area_;
  const auto up = coarser(j);
  const double lo = up ? 4 * M_PI * static_cast<double>(occupied(*up)) / area_ : 0.0;
  return {lo, std::min(hi, lambda_max_)};
}
std::vector<std::int64_t> SurfaceGrid::members(int j, std::int64_t cell) const {
  std::vector<std::int64_t> out;
  const auto& of = level(j).cellOf;
  for (std::size_t v = 0; v < of.size(); ++v) if (of[v] == cell) out.push_back(static_cast<std::int64_t>(v));
  return out;
}
std::int64_t SurfaceGrid::centre(int j, std::int64_t cell) const {
  const select::Level& L = level(j);
  if (cell < 0 || cell >= L.cells) throw std::invalid_argument("tile " + std::to_string(cell) + " is not one of the " + std::to_string(L.cells) + " codes of level " + std::to_string(j));
  std::lock_guard<std::mutex> lock(mutex_);
  auto& c = centres_[j];
  if (c.empty()) {
    const std::vector<double> mass(fine_.star0.data(), fine_.star0.data() + fine_.star0.size());
    c = select::tileCentres(positions_.data(), L.cellOf, static_cast<int>(L.cells), mass);
  }
  return c[static_cast<std::size_t>(cell)];
}
std::map<std::string, double> SurfaceGrid::timings() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return timings_;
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
}
std::vector<std::int64_t> ChannelGrid::channelsOf(int j, std::int64_t cell) const {
  std::vector<std::int64_t> out;
  for (const auto v : surface_->members(j, cell)) out.push_back(vertex_channel_[static_cast<std::size_t>(v)]);
  std::sort(out.begin(), out.end());
  return out;
}

PointGrid::PointGrid(std::string name) : FactorGrid(std::move(name)), one_(select::lineLevel(1, 1.0, 0)) { levels_ = {0}; }
const select::Level& PointGrid::level(int k) const {
  need(k);
  return one_;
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
  std::shared_ptr<const select::ProductLevel> p;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto key = std::make_pair(j, k);
    auto it = products_.find(key);
    if (it == products_.end()) {
      std::shared_ptr<const select::ProductLevel> made;
      if (cells(j, k) <= kProductLevelLimit && space_->kind() == FactorGrid::Kind::space) made = std::make_shared<const select::ProductLevel>(select::productLevel(space_->level(j), time_->level(k)));
      it = products_.emplace(key, made).first;   // none: a point in space (nxr-neuro's product takes a surface level first), or above the limit
    }
    p = it->second;
  }
  std::vector<JointCell> out;
  const std::int64_t ns = space_->cells(j);
  if (p) {
    for (const auto q : select::productNeighbours(*p, code(c))) out.push_back(JointCell{j, q % ns, k, q / ns});
    return out;
  }
  if (space_->kind() != FactorGrid::Kind::point)
    for (const auto s : select::neighbours(space_->level(j), c.space_cell)) out.push_back(JointCell{j, s, k, c.time_cell});
  for (const auto t : select::neighbours(time_->level(k), c.time_cell)) out.push_back(JointCell{j, c.space_cell, k, t});
  return out;
}

std::shared_ptr<const ProductGrid> Grid::joint() const {
  if (product) return product;
  if (!factor) throw std::invalid_argument("an empty grid");
  if (factor->kind() == FactorGrid::Kind::time) return std::make_shared<const ProductGrid>(std::make_shared<const PointGrid>("no space"), factor, factor->name());
  return std::make_shared<const ProductGrid>(factor, std::make_shared<const PointGrid>("no time"), factor->name());
}

}  // namespace nxr::grid
