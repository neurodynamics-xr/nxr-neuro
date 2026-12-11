// nxr::grid — THE GRID OF A MANIFOLD: every manifold's spatiotemporal grid, computed at run time from each factor's COUNT and SPACING (never stored).
//
// A grid is the hierarchy of cells over a manifold used to navigate, to keep results per cell and to loop (a chunk is a cell of the time line at one
// level). Space x time is the highest rank; every other manifold is a degenerate case (a map with no time: one time cell; one sensor: one tile):
//   LineGrid      a regular line (count N, spacing dt): level k holds cells of 2^k samples (nxr::select::lineLevel), level 0 the samples, the
//                 coarsest one cell; a level stands for the frequency 1 / (2 2^k dt) (level 0: the Nyquist frequency); lambda_max = (pi / dt)^2
//   SurfaceGrid   a surface (N vertices, area A, spacing h = sqrt(A / N)): the tiles of its ladder (nxr::select::subjectTree, dyadicLevel), level 0 the
//                 coarsest; a level stands for the eigenvalues Weyl's law gives its tile count (lambda_n = 4 pi n / A, counted over the OCCUPIED tiles:
//                 the codes reserve two slots a piece, so on one piece half are empty); lambda_max by power iteration on the cotan pencil (L, M) beside
//                 Weyl's 4 pi N / A. The levels are the ladder's 0 .. depth (a Weyl frame depth from the power-iteration lambda_max is reported, not
//                 used: lambda_max follows the smallest vertex areas, far above 4 pi N / A on a real cortex).
//   ChannelGrid   points gridded THROUGH a surface (channels through their sensor surface): a channel's cell is its surface vertex's
//   PointGrid     one point: one level, one cell
//   ProductGrid   a product's grid is the product of its factors' (space first: space varies fastest, nxr::select::jointCode)
//
// THE GRID TYPE is a global option (GridType): the integer ratio between neighbouring levels, measured on lambda or sqrt(lambda) for space and on
// frequency for time. The stored ladders are dyadic, so a ratio is a power of two r = 2^s and a grid's levels are every s-th dyadic level (space on
// sqrt(lambda): every 2s-th), from the finest: the cells still nest. The default (2, lambda; 2, frequency) is every dyadic level.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nxr/select/levels.h"

namespace nxr::grid {

/** the grid type: the ratio between levels and what it is measured on, for space and for time */
struct GridType {
  int space_ratio = 2;
  std::string space_on = "lambda";      // lambda | sqrt_lambda
  int time_ratio = 2;
  std::string time_on = "frequency";    // frequency
  bool operator==(const GridType& o) const { return space_ratio == o.space_ratio && space_on == o.space_on && time_ratio == o.time_ratio && time_on == o.time_on; }
};
/** std::invalid_argument naming what is wrong: a ratio that is not a power of two >= 2, a measure that is not one of the above */
void check(const GridType& type);
/** how many dyadic levels one step of the grid spans: space log2(r) on lambda, 2 log2(r) on sqrt(lambda); time log2(r) */
int spaceStep(const GridType& type);
int timeStep(const GridType& type);

/** the largest eigenvalue of the pencil (L, diag(M)) by power iteration in the M inner product (x <- M^-1 L x, M-normalised; start sin(1 + 7 i) + 0.1) */
double lambdaMax(const Eigen::SparseMatrix<double>& L, const Eigen::VectorXd& M, int iterations = 300);
/** a Weyl frame's depth: the first L >= 1 with 4 pi 2^L / area >= lambda_max, at most 24 */
int weylLevels(double area, double lambda_max);

/** one factor's grid */
class FactorGrid {
 public:
  enum class Kind { time, space, point };
  virtual ~FactorGrid() = default;
  virtual Kind kind() const = 0;
  const std::string& name() const { return name_; }
  /** the grid's levels, ascending by number (time: 0 the finest; space: 0 the coarsest) */
  const std::vector<int>& levels() const { return levels_; }
  bool has(int level) const;
  /** the level as nxr-neuro's cell complex (cached while the grid is held); std::invalid_argument for a level the grid does not have */
  virtual const select::Level& level(int k) const = 0;
  /** the level's codes (the radix of a joint code; a surface level counts its empty slots too) */
  std::int64_t cells(int k) const { return level(k).cells; }
  /** the elements the finest level partitions: samples, vertices, 1 */
  virtual std::int64_t elements() const = 0;
  /** an element's cell at level k (-1: none; a sample outside the line is clamped to it) */
  virtual std::int64_t cellOf(int k, std::int64_t element) const = 0;
  /** the next coarser / finer level of the grid (none at the end) */
  std::optional<int> coarser(int k) const;
  std::optional<int> finer(int k) const;

 protected:
  FactorGrid(std::string name) : name_(std::move(name)) {}
  void need(int k) const;
  std::string name_;
  std::vector<int> levels_;
  mutable std::mutex mutex_;
  mutable std::map<int, std::shared_ptr<const select::Level>> cache_;
};

class LineGrid : public FactorGrid {
 public:
  LineGrid(std::int64_t count, double spacing, double origin = 0.0, std::string unit = "s", std::string name = "time", const GridType& type = {});
  Kind kind() const override { return Kind::time; }
  const select::Level& level(int k) const override;
  std::int64_t elements() const override { return count_; }
  std::int64_t cellOf(int k, std::int64_t sample) const override;
  std::int64_t count() const { return count_; }
  double spacing() const { return spacing_; }
  double origin() const { return origin_; }
  const std::string& unit() const { return unit_; }
  double rate() const { return 1.0 / spacing_; }
  double duration() const { return static_cast<double>(count_) * spacing_; }
  double nyquist() const { return 0.5 / spacing_; }
  double lambdaMax() const;
  /** the frequency level k stands for: 1 / (2 2^k dt) */
  double frequency(int k) const;
  /** the band level k stands for: [the next coarser level's frequency (0 at the coarsest), its own] */
  std::pair<double, double> band(int k) const;
  /** a cell's [start, stop) samples, and seconds */
  std::pair<std::int64_t, std::int64_t> span(int k, std::int64_t cell) const;
  std::pair<double, double> seconds(int k, std::int64_t cell) const;
  /** the level a chunk of `samples` is (std::invalid_argument: not a power of two, or not a level of this grid) */
  int chunkLevel(std::int64_t samples) const;

 private:
  std::int64_t count_;
  double spacing_, origin_;
  std::string unit_;
};

class SurfaceGrid : public FactorGrid {
 public:
  /** positions [V x 3] row-major, faces [F x 3] 0-based */
  SurfaceGrid(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::string name = "surface", const GridType& type = {});
  Kind kind() const override { return Kind::space; }
  const select::Level& level(int j) const override;
  std::int64_t elements() const override { return static_cast<std::int64_t>(positions_.size() / 3); }
  std::int64_t cellOf(int j, std::int64_t vertex) const override;
  /** every vertex's cell at level j (-1: none) */
  const std::vector<std::int32_t>& cellsOf(int j) const { return level(j).cellOf; }
  double area() const { return area_; }
  double spacing() const { return spacing_; }
  double lambdaMax() const { return lambda_max_; }
  double lambdaMaxWeyl() const { return lambda_max_weyl_; }
  int weylLevels() const { return weyl_levels_; }
  int depth() const { return tree_depth_; }
  /** the ladder's measured mean tile diameter at level j (the positions' unit) */
  double diameter(int j) const;
  /** the tiles holding a vertex (a level's codes count two slots a piece) */
  std::int64_t occupied(int j) const;
  /** the eigenvalues level j stands for by Weyl: [4 pi occupied(coarser) / A (0 at the coarsest), min(4 pi occupied(j) / A, lambda_max)] */
  std::pair<double, double> band(int j) const;
  /** a tile's vertices, ascending */
  std::vector<std::int64_t> members(int j, std::int64_t cell) const;
  /** a tile's centre vertex: the member nearest its area-weighted centroid (nxr::select::tileCentres); -1 for an empty tile */
  std::int64_t centre(int j, std::int64_t cell) const;
  const std::vector<double>& positions() const { return positions_; }
  const Eigen::VectorXd& star0() const { return fine_.star0; }
  /** what each step took (s): ladder, operators, lambda_max, level_<j> */
  std::map<std::string, double> timings() const;

 private:
  std::vector<double> positions_;
  select::FineComplex fine_;
  std::vector<std::int32_t> codes_;
  int tree_depth_ = 0;
  std::int64_t slots_ = 2;
  std::vector<double> diameter_;
  double area_ = 0, spacing_ = 0, lambda_max_ = 0, lambda_max_weyl_ = 0;
  int weyl_levels_ = 0;
  mutable std::map<std::string, double> timings_;
  mutable std::map<int, std::vector<int>> centres_;
};

class ChannelGrid : public FactorGrid {
 public:
  /** `vertex_channel[i]`: the channel at surface vertex i; `channels` the points manifold's count (a channel at no vertex is in no cell) */
  ChannelGrid(std::shared_ptr<const SurfaceGrid> surface, std::vector<std::int64_t> vertex_channel, std::int64_t channels, std::string name = "channels");
  Kind kind() const override { return Kind::space; }
  const select::Level& level(int j) const override { return surface_->level(j); }
  /** the anchor is a surface vertex */
  std::int64_t elements() const override { return surface_->elements(); }
  std::int64_t cellOf(int j, std::int64_t vertex) const override { return surface_->cellOf(j, vertex); }
  const SurfaceGrid& surface() const { return *surface_; }
  std::shared_ptr<const SurfaceGrid> surfacePtr() const { return surface_; }
  std::int64_t channels() const { return channels_; }
  const std::vector<std::int64_t>& vertexChannel() const { return vertex_channel_; }
  /** a tile's channels, ascending */
  std::vector<std::int64_t> channelsOf(int j, std::int64_t cell) const;

 private:
  std::shared_ptr<const SurfaceGrid> surface_;
  std::vector<std::int64_t> vertex_channel_;
  std::int64_t channels_;
};

class PointGrid : public FactorGrid {
 public:
  explicit PointGrid(std::string name = "point");
  Kind kind() const override { return Kind::point; }
  const select::Level& level(int k) const override;
  std::int64_t elements() const override { return 1; }
  std::int64_t cellOf(int k, std::int64_t element) const override;

 private:
  select::Level one_;
};

/** a joint cell: (space level, tile; time level, cell) */
struct JointCell {
  int space_level = 0;
  std::int64_t space_cell = 0;
  int time_level = 0;
  std::int64_t time_cell = 0;
  bool operator==(const JointCell& o) const { return space_level == o.space_level && space_cell == o.space_cell && time_level == o.time_level && time_cell == o.time_cell; }
};

/** the largest product level built for its neighbours (cells) */
constexpr std::int64_t kProductLevelLimit = std::int64_t(1) << 20;

class ProductGrid {
 public:
  ProductGrid(std::shared_ptr<const FactorGrid> space, std::shared_ptr<const FactorGrid> time, std::string name = "product");
  const FactorGrid& space() const { return *space_; }
  const FactorGrid& time() const { return *time_; }
  std::shared_ptr<const FactorGrid> spacePtr() const { return space_; }
  std::shared_ptr<const FactorGrid> timePtr() const { return time_; }
  const std::string& name() const { return name_; }
  std::int64_t cells(int space_level, int time_level) const { return space_->cells(space_level) * time_->cells(time_level); }
  /** the joint code: space + space cells x time (nxr::select::jointCode) */
  std::int64_t code(const JointCell& c) const;
  /** the joint neighbours: nxr-neuro's product level's (ascending by joint code) when it is built (at most
   *  kProductLevelLimit cells, a surface level in space), else the factors' (space, then time; a single point in space: the time neighbours only) */
  std::vector<JointCell> neighbours(const JointCell& c) const;

 private:
  std::shared_ptr<const FactorGrid> space_, time_;
  std::string name_;
  mutable std::mutex mutex_;
  mutable std::map<std::pair<int, int>, std::shared_ptr<const select::ProductLevel>> products_;
};

/** a manifold's grid: one factor's, or a product's (exactly one is set) */
struct Grid {
  std::shared_ptr<const FactorGrid> factor;
  std::shared_ptr<const ProductGrid> product;
  /** the grid as space x time, the degenerate cases filled with a point (a surface: surface x point; a line: point x line; a product: itself) */
  std::shared_ptr<const ProductGrid> joint() const;
};

}  // namespace nxr::grid
