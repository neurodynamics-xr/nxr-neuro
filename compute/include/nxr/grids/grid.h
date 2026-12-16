// nxr::grid — THE GRID OF A MANIFOLD: every manifold's spatiotemporal grid, computed at run time from each factor's COUNT and SPACING (never stored).
//
// A grid is the hierarchy of cells over a manifold used to navigate, to keep results per cell and to loop (a chunk is a cell of the time line at one
// level). Space x time is the highest rank; every other manifold is a degenerate case (a map with no time: one time cell; one sensor: one tile):
//   LineGrid      a regular line (count N, spacing dt): level k holds cells of 2^k samples (nxr::grid::lineLevel), level 0 the samples, the
//                 coarsest one cell; a level stands for the frequency 1 / (2 2^k dt) (level 0: the Nyquist frequency); lambda_max = (pi / dt)^2
//   SurfaceGrid   a surface (N vertices, area A, spacing h = sqrt(A / N)): the tiles of its ladder (nxr::grid::subjectTree, dyadicLevel), level 0 the
//                 coarsest; a level stands for the eigenvalues Weyl's law gives its tile count (lambda_n = 4 pi n / A, counted over the OCCUPIED tiles:
//                 the codes reserve two slots a piece, so on one piece half are empty). The grid's top, lambda_max, is Weyl's 4 pi N / A (the typical
//                 resolution); the pencil's largest eigenvalue by power iteration is kept apart, lambdaMaxPowerIteration, for numerical methods (it
//                 follows the smallest vertex areas, far above 4 pi N / A on a real cortex). The levels are the tree's 0 .. depth.
//   ChannelGrid   points gridded THROUGH a surface (channels through their sensor surface): a channel's cell is its surface vertex's
//   PointGrid     one point: one level, one cell
//   ProductGrid   a product's grid is the product of its factors' (space first: space varies fastest, nxr::grid::jointCode)
//
// ONE TREE, MANY MODES. Each factor's grid holds every dyadic level of its tree; a MODE (GridMode, switchable at any time: a session's
// `set_grid_mode`) chooses which of them are the grid's levels: dyadic with a ratio r = 2^s between neighbouring levels' cell counts (every s-th
// dyadic level from the finest; r = 2 every level, the starting mode; r = 4 every second), or uniform with a grid cell size (one level: the dyadic
// level whose grid cells are nearest that size). The grid cells of every mode nest, cover, are disjoint and are made by a rule from the manifold.
//
// THE ORDER (Order). The tree numbers a manifold's elements: walking it depth first puts every grid cell of every level on a contiguous range
// of POSITIONS (a vertex's grid cell at level l is its code >> (depth - l), so sorting the vertices by code makes each grid cell one run). `order[k]` is the
// stored element at position k, `rank` its inverse. Computed from the tree when the grid is made (milliseconds), held while the grid is, never
// stored here (the session layer stores the tree); one order for every mode. A line is its own order (the identity); points take their surface's; a product, each factor's.
// STORED ORDER IS CANONICAL: everything written, and every construction that makes stored data (the intrinsic triangulation, the Laplacian, the stars,
// the eigensolve, kernels), works in the stored order; vertices, edges and faces are never renumbered for storage, and readers give the stored order.
// GRID ORDER IS OPT-IN, in memory, for what uses the grid (navigation, reductions per grid cell, views), asked for explicitly; a write refuses an
// array in another order (io's `element_order`: "stored", the default of every row). A solver that wants a fill-reducing order keeps it private and
// returns its results in its input order. The TREE the order comes from is stored once a surface (nxr/session/grid_of.h, store_tree) when something
// stored per grid cell first needs it, so a stored grid cell number always means what it meant when it was written.
// Stored data stay in their order; arrays cross between the two through toGrid / toStored, and an array in grid order is an InGridOrder<T>, a
// type of its own, so the two index spaces cannot be mixed silently. `cellOf(k, element)` takes a stored element; `gridCellAt(k, position)`
// and `range` take and give positions.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nxr/grids/levels.h"

namespace nxr::grid {

/** the grid's mode: which of the tree's dyadic levels are the grid's levels */
struct GridMode {
  std::string kind = "dyadic";   // dyadic | uniform
  int ratio = 2;                 // dyadic: the ratio of cell counts between neighbouring levels, a power of two (2: every dyadic level; 4: every second)
  std::int64_t grid_cell_vertices = 0;    // uniform: the grid cells' size in vertices (the tree level whose mean occupied grid cell holds nearest that many)
  std::int64_t grid_cell_samples = 0;     // uniform: the grid cells' size in samples (the dyadic level nearest it)
  bool operator==(const GridMode& o) const { return kind == o.kind && ratio == o.ratio && grid_cell_vertices == o.grid_cell_vertices && grid_cell_samples == o.grid_cell_samples; }
};
/** std::invalid_argument naming what is wrong: a kind not dyadic or uniform, a ratio not a power of two >= 2, a negative grid cell size */
void check(const GridMode& mode);
/** how many dyadic levels one step of a dyadic mode spans: log2(ratio) */
int dyadicStep(const GridMode& mode);

/** a permutation of a manifold's elements into the grid's order: position k holds the stored element order[k]; rank[v] is element v's position.
 *  Empty vectors: the identity (a line). */
struct Order {
  std::int64_t count = 0;
  std::vector<std::int64_t> order, rank;
  bool identity() const { return order.empty(); }
  std::int64_t at(std::int64_t position) const { return identity() ? position : order[static_cast<std::size_t>(position)]; }
  std::int64_t rankOf(std::int64_t element) const { return identity() ? element : rank[static_cast<std::size_t>(element)]; }
  /** the identity on `count` elements */
  static Order identityOf(std::int64_t count);
  /** the tree's order: the elements by code (ties by element number), the uncoded (-1) last */
  static Order ofCodes(const std::vector<std::int32_t>& codes);
};

/** values whose element index is in a grid's order (made by toGrid, read back by toStored): a type of its own, never a bare array */
template <class T>
struct InGridOrder {
  T values;
};

/** a field's rows (one row an element) into grid order: x[order] */
template <class Scalar>
InGridOrder<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> toGrid(const Order& o, const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& rows);
template <class Scalar>
Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> toStored(const Order& o, const InGridOrder<Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>& rows);
/** an operator on the elements into grid order: P A P^T (square, [n x n]); A P^T ([m x n], columns on the elements); P A ([n x m], rows on them) */
InGridOrder<Eigen::SparseMatrix<double>> toGrid(const Order& o, const Eigen::SparseMatrix<double>& A);
Eigen::SparseMatrix<double> toStored(const Order& o, const InGridOrder<Eigen::SparseMatrix<double>>& A);
/** element numbers (a selection's members, faces' corners) into positions: rank[x], in their given order; `sorted`: ascending (a selection) */
InGridOrder<std::vector<std::int64_t>> toGrid(const Order& o, const std::vector<std::int64_t>& elements, bool sorted);
std::vector<std::int64_t> toStored(const Order& o, const InGridOrder<std::vector<std::int64_t>>& positions, bool sorted);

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
  /** the grid's levels in a mode, ascending by number (time: 0 the finest; space: 0 the coarsest, then the tree's levels, then the VERTEX LEVEL,
   *  depth + 1, where a grid cell is one vertex's dual cell, numbered by the vertex; every dyadic mode ends at it); the default: every level */
  std::vector<int> levels(const GridMode& mode = {}) const;
  bool has(int level, const GridMode& mode = {}) const;
  /** the level as nxr-neuro's cell complex (cached while the grid is held); std::invalid_argument for a level the grid does not have */
  virtual const grid::Level& level(int k) const = 0;
  /** the level's codes (the radix of a joint code; a surface level counts its empty slots too) */
  std::int64_t cells(int k) const { return level(k).cells; }
  /** the elements the finest level partitions: samples, vertices, 1 */
  virtual std::int64_t elements() const = 0;
  /** an element's cell at level k (-1: none; a sample outside the line is clamped to it) */
  virtual std::int64_t cellOf(int k, std::int64_t element) const = 0;
  /** the next coarser / finer level of the grid in a mode (none at the end) */
  std::optional<int> coarser(int k, const GridMode& mode = {}) const;
  std::optional<int> finer(int k, const GridMode& mode = {}) const;

  // ── in grid order ──
  /** the order of the elements (positions); a line's is the identity */
  virtual const Order& order() const = 0;
  /** the grid cell at level k of the element at a position (-1: none) */
  std::int64_t gridCellAt(int k, std::int64_t position) const { return cellOf(k, order().at(position)); }
  /** a grid cell's positions [begin, end) at level k: one contiguous range (empty for an empty grid cell) */
  virtual std::pair<std::int64_t, std::int64_t> range(int k, std::int64_t cell) const = 0;
  /** the grid cell holding it at the next coarser level of the mode (none at the coarsest) */
  virtual std::optional<std::pair<int, std::int64_t>> parent(int k, std::int64_t cell, const GridMode& mode = {}) const;
  /** the grid cells it holds at the next finer level of the mode, ascending (the empty ones left out; none at the finest) */
  virtual grid::Children children(int k, std::int64_t cell, const GridMode& mode = {}) const;
  /** the grid cells sharing an edge with it, ascending */
  virtual std::vector<std::int64_t> neighbours(int k, std::int64_t cell) const;
  // ── grid cells and the cells of the complex: a grid cell is the union of its vertices' DUAL cells (a surface: dual 2-cells; a line: the half-way
  //    intervals), so a level's grid cells partition the manifold. A primal edge is INSIDE a grid cell (both ends in it) or CROSSING (its ends in two):
  //    the boundary between two grid cells is the dual edges of their crossing edges, and the flow across it is the crossing edges' edge field
  //    through ⋆1 (the divergence theorem, exact per grid cell). A face is inside (three corners in one grid cell), crossing (two), or a junction (three).
  //    Edge and face numbers are the INTRINSIC TRIANGULATION's (a manifold derived from the surface, with its own topology; its vertices are the
  //    surface's): its d0 rows and d1 rows, in their stored order, the complex ⋆0, ⋆1 and stored edge and face fields (the phase current) are on.
  //    The stored mesh's own faces are only for drawing (Manifold.in_grid_order). ──
  /** a grid cell's measure: the sum of ⋆0 over its vertices (a surface: area; a line: duration; a point: 1); means over it are ⋆0-weighted */
  virtual double measure(int k, std::int64_t grid_cell) const { need(k); return level(k).star0.size() ? level(k).star0(grid_cell) : 1.0; }
  /** the edges with both ends in the grid cell, and the edges with one end in it (ascending edge numbers) */
  virtual std::vector<std::int64_t> insideEdges(int k, std::int64_t grid_cell) const;
  virtual std::vector<std::int64_t> crossingEdges(int k, std::int64_t grid_cell) const;
  /** the faces with all corners in the grid cell; with corners in it and in one or two others; with corners in three grid cells, one of them it */
  virtual std::vector<std::int64_t> insideFaces(int k, std::int64_t grid_cell) const;
  virtual std::vector<std::int64_t> crossingFaces(int k, std::int64_t grid_cell) const;
  virtual std::vector<std::int64_t> junctionFaces(int k, std::int64_t grid_cell) const;
  /** the edges in the level's grid order: each grid cell's inside edges one run, the crossing edges grouped by the pair of grid cells they join */
  virtual Order edgeOrder(int k) const;
  /** the scale level k stands for (time: its frequency, Hz; space: the top eigenvalue of its band by Weyl); a point: 0 */
  virtual double scale(int k) const = 0;
  /** the mode's level whose scale is nearest `scale` on a log axis */
  int levelFor(double scale, const GridMode& mode = {}) const;

 protected:
  FactorGrid(std::string name) : name_(std::move(name)) {}
  void need(int k) const;
  /** the dyadic levels a uniform mode picks from: the one whose grid cells are nearest the mode's size (grid_cell_vertices or grid_cell_samples) */
  virtual int uniformLevel(const GridMode& mode) const = 0;
  /** dyadic steps from level `from` to the finer level `to` (cells divide by 2 a step) */
  int finerSteps(int from, int to) const { return kind() == Kind::time ? from - to : to - from; }
  std::string name_;
  std::vector<int> levels_;   // every level of the tree, then the vertex level
  int vertex_level_ = -1;     // a surface's finest level, one vertex a grid cell (its dual cell), below the tree's leaves: depth + 1; -1: none
  mutable std::mutex mutex_;
  mutable std::map<int, std::shared_ptr<const grid::Level>> cache_;
};

class LineGrid : public FactorGrid {
 public:
  LineGrid(std::int64_t count, double spacing, double origin = 0.0, std::string unit = "s", std::string name = "time");
  Kind kind() const override { return Kind::time; }
  const grid::Level& level(int k) const override;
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
  /** the band level k stands for in a mode: [the next coarser level's frequency (0 at the coarsest), its own] */
  std::pair<double, double> band(int k, const GridMode& mode = {}) const;
  const Order& order() const override { return order_; }
  std::pair<std::int64_t, std::int64_t> range(int k, std::int64_t cell) const override { return span(k, cell); }
  double scale(int k) const override { return frequency(k); }
  /** a line's edge i joins samples i and i + 1 */
  std::vector<std::int64_t> insideEdges(int k, std::int64_t grid_cell) const override;
  std::vector<std::int64_t> crossingEdges(int k, std::int64_t grid_cell) const override;
  Order edgeOrder(int) const override { return Order::identityOf(count_ - 1); }
  /** a cell's [start, stop) samples, and seconds */
  std::pair<std::int64_t, std::int64_t> span(int k, std::int64_t cell) const;
  std::pair<double, double> seconds(int k, std::int64_t cell) const;
  /** the level a chunk of `samples` is (std::invalid_argument: not a power of two, or not a level of the mode) */
  int chunkLevel(std::int64_t samples, const GridMode& mode = {}) const;

 private:
  int uniformLevel(const GridMode& mode) const override;
  Order order_;
  std::int64_t count_;
  double spacing_, origin_;
  std::string unit_;
};

/** the tree a surface's grid is read from, as the method made it: the finest codes (h 2^depth + t), the depth and the piece slots */
struct Tree {
  std::vector<std::int32_t> codes;
  int depth = 0;
  std::int64_t slots = 2;
};
/** the method that makes a surface's tree and order, and its version: a stored tree records them, and a tree recomputed under the same version must equal it */
inline constexpr const char* kTreeMethod = "nxr::select::subjectTree: equal-area geodesic bisection per connected piece, two piece slots; order: by finest code, ties by vertex number";
inline constexpr int kTreeVersion = 1;
inline constexpr const char* kGraphTreeMethod = "recursive bisection on connectivity: each part halved by equal star0 across its edge-length diameter (two Dijkstra sweeps), "
                                                "one piece slot a connected component; order: by finest code, ties by vertex number";

/** a grid read from a TREE over a manifold's vertices (a surface's, a graph manifold's): the tree's levels 0 .. depth (codes h 2^depth + t, h the
 *  connected piece), then the vertex level; the order the tree's walk gives; the fine complex (d0, d1, star0, star1) the levels coarsen. */
class TreeGrid : public FactorGrid {
 public:
  Kind kind() const override { return Kind::space; }
  const grid::Level& level(int j) const override;
  std::int64_t elements() const override { return static_cast<std::int64_t>(codes_.size()); }
  std::int64_t cellOf(int j, std::int64_t vertex) const override;
  /** every vertex's grid cell at level j (-1: none) */
  const std::vector<std::int32_t>& cellsOf(int j) const { return level(j).cellOf; }
  /** the total measure: the sum of star0 (a surface's area, a graph manifold's length) */
  double totalMeasure() const { return measure_; }
  /** the grid's top */
  double lambdaMax() const { return lambda_max_; }
  int depth() const { return tree_depth_; }
  const Order& order() const override { return order_; }
  std::pair<std::int64_t, std::int64_t> range(int j, std::int64_t cell) const override;
  double scale(int j) const override { return band(j).second; }
  std::vector<std::int64_t> insideEdges(int j, std::int64_t grid_cell) const override;
  std::vector<std::int64_t> crossingEdges(int j, std::int64_t grid_cell) const override;
  std::vector<std::int64_t> insideFaces(int j, std::int64_t grid_cell) const override;
  std::vector<std::int64_t> crossingFaces(int j, std::int64_t grid_cell) const override;
  std::vector<std::int64_t> junctionFaces(int j, std::int64_t grid_cell) const override;
  Order edgeOrder(int j) const override;
  /** the tree's measured mean diameter of a grid cell at level j (the positions' unit; NaN when not measured) */
  double diameter(int j) const;
  /** the grid cells holding a vertex (a level's codes count the piece slots' empty ones too) */
  std::int64_t occupied(int j) const;
  /** the eigenvalues level j stands for by Weyl in a mode: [weyl(occupied(coarser)) (0 at the coarsest), min(weyl(occupied(j)), lambda_max)] */
  std::pair<double, double> band(int j, const GridMode& mode = {}) const;
  /** a grid cell's vertices, ascending */
  std::vector<std::int64_t> members(int j, std::int64_t cell) const;
  /** a grid cell's centre vertex: the member nearest its star0-weighted centroid (nxr::grid::tileCentres); -1 for an empty one */
  std::int64_t centre(int j, std::int64_t cell) const;
  const std::vector<double>& positions() const { geometry(); return positions_; }
  const Eigen::VectorXd& star0() const { geometry(); return fine_.star0; }
  /** whether its geometry (positions, cells, operators) has been read: a grid made from a stored tree reads it only when a step needs it */
  bool geometryRead() const;
  /** what each step took (s) */
  std::map<std::string, double> timings() const;
  /** the vertex level (depth + 1): one vertex a grid cell, numbered by the vertex */
  int vertexLevel() const { return vertex_level_; }
  /** the tree: the finest codes, depth, slots */
  Tree tree() const { return Tree{codes_, tree_depth_, slots_}; }
  /** the connected pieces as (first position, positions): each piece one run of the order */
  std::vector<std::pair<std::int64_t, std::int64_t>> pieces() const;
  /** the id of the stored tree this grid matches (empty: not stored); set by the session layer, which stores and checks it */
  std::string storedTree() const;
  void noteStoredTree(std::string id) const;

 protected:
  TreeGrid(std::string name, std::vector<double> positions) : FactorGrid(std::move(name)), positions_(std::move(positions)) {}
  /** the geometry, read and assembled once when first needed (a grid made from a stored tree; none: made with its geometry) */
  void geometry() const;
  std::function<void()> load_;
  mutable std::once_flag geometry_once_;
  mutable bool geometry_read_ = true;
  /** the tree's codes, depth and slots: the order, the levels */
  void setTree(std::vector<std::int32_t> codes, int depth, std::int64_t slots);
  /** the eigenvalue `grid_cells` grid cells stand for by Weyl's law */
  virtual double weyl(double grid_cells) const = 0;
  int uniformLevel(const GridMode& mode) const override;
  void incidence() const;   // the edges' ends, each vertex's edges and faces (made when first asked)
  std::vector<double> positions_;
  mutable std::vector<std::array<std::int64_t, 2>> edge_ends_;
  mutable std::vector<std::array<std::int64_t, 3>> face_corners_;
  mutable std::vector<std::vector<std::int64_t>> vertex_edges_, vertex_faces_;
  grid::FineComplex fine_;
  std::vector<std::int32_t> codes_;
  Order order_;
  std::vector<std::int32_t> sorted_codes_;   // codes_[order]: ascending, so a grid cell's positions are found by bisection
  int tree_depth_ = 0;
  std::int64_t slots_ = 2;
  std::vector<double> diameter_;
  double measure_ = 0, lambda_max_ = 0;
  mutable std::map<std::string, double> timings_;
  mutable std::map<int, std::vector<int>> centres_;
  mutable std::string stored_tree_;
};

/** a surface's grid: its tree is nxr::grid::subjectTree's; Weyl's law in two dimensions, lambda_n = 4 pi n / A; the top lambda_max = 4 pi N / A */
class SurfaceGrid : public TreeGrid {
 public:
  /** positions [V x 3] row-major, faces [F x 3] 0-based; `tree`: a stored tree to read the grid from (none: the method computes it) */
  SurfaceGrid(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::string name = "surface", const std::optional<Tree>& tree = std::nullopt);
  /** from a STORED tree and the surface's area alone: no geometry read; `read` gives the positions and faces when a step first needs them */
  SurfaceGrid(const Tree& tree, double area, std::function<std::pair<std::vector<double>, std::vector<std::int32_t>>()> read, std::string name = "surface");
  double area() const { return measure_; }
  /** the faces [F x 3] it was made from (navigation's half-edge mesh is made from them) */
  const std::vector<std::int32_t>& faces() const { geometry(); return faces_; }
  double spacing() const { return std::sqrt(measure_ / static_cast<double>(elements())); }
  /** the cotan pencil's largest eigenvalue by power iteration (for numerical methods: step sizes, Chebyshev intervals), computed when first asked */
  double lambdaMaxPowerIteration() const;
  /** a Weyl frame's depth from the power-iteration value (reported, not used) */
  int weylLevels() const;

 private:
  void assemble(const std::vector<double>& positions, const std::vector<std::int32_t>& faces);
  double weyl(double n) const override { return 4 * M_PI * n / measure_; }
  mutable std::optional<double> lambda_max_power_;
  std::vector<std::int32_t> faces_;
};

/** a GRAPH MANIFOLD's grid (vertices and edges, no faces: fibres between points): its tree by recursive bisection on connectivity (each part halved by
 *  equal star0 across its weighted diameter: two Dijkstra sweeps on the edge lengths, the cut at half the measure, every part keeping vertices down to
 *  the depth), one piece slot a connected component. star0 of a vertex is half its edges' lengths (its dual cell), star1 = 1 / length. Weyl in one
 *  dimension, lambda_n = (pi n / L)^2 with L the total length; the top lambda_max is Gershgorin's bound on the pencil (d0' star1 d0, star0):
 *  max over vertices of 2 (sum of star1 over its edges) / star0 (Weyl's law needs an area). */
class GraphGrid : public TreeGrid {
 public:
  /** positions [V x 3] row-major, edges [E x 2] 0-based (edge e goes from its first vertex to its second); `tree`: a stored tree */
  GraphGrid(const std::vector<double>& positions, const std::vector<std::int32_t>& edges, std::string name = "graph", const std::optional<Tree>& tree = std::nullopt);
  /** from a STORED tree, the total length and the stored lambda_max alone: no geometry read; `read` gives the positions and edges when first needed */
  GraphGrid(const Tree& tree, double length, double lambda_max, std::function<std::pair<std::vector<double>, std::vector<std::int32_t>>()> read, std::string name = "graph");
  double length() const { return measure_; }
  /** the edges [E x 2] it was made from */
  const std::vector<std::int32_t>& edges() const { geometry(); return edges_; }

 private:
  std::vector<double> assemble(const std::vector<double>& positions, const std::vector<std::int32_t>& edges);   // the edges' lengths
  double weyl(double n) const override { return std::pow(M_PI * n / measure_, 2); }
  std::vector<std::int32_t> edges_;
};

/** a REGULAR LATTICE's grid (an image, a volume: the product of its lines, counts n_a and spacings h_a, row-major, the last axis fastest): its own
 *  order is the array's (the identity; no permutation); level j's grid cells are blocks of 2^(top - j) samples along every axis (level 0 the coarsest,
 *  one block; level top the samples), numbered row-major over the blocks. A grid cell is a BLOCK, not a range of positions (`block`; `range` refuses).
 *  Its scale is the frequency (cycles per unit) its block size stands for along the finest axis, 1 / (2 2^(top - j) min h); lambda_max = sum (pi / h_a)^2. */
class LatticeGrid : public FactorGrid {
 public:
  LatticeGrid(std::vector<std::int64_t> counts, std::vector<double> spacings, std::vector<double> origins = {}, std::string name = "lattice");
  Kind kind() const override { return Kind::space; }
  const grid::Level& level(int j) const override;
  std::int64_t elements() const override { return elements_; }
  std::int64_t cellOf(int j, std::int64_t element) const override;
  const Order& order() const override { return order_; }
  std::pair<std::int64_t, std::int64_t> range(int j, std::int64_t grid_cell) const override;
  double scale(int j) const override;
  double measure(int j, std::int64_t grid_cell) const override;
  std::optional<std::pair<int, std::int64_t>> parent(int j, std::int64_t grid_cell, const GridMode& mode = {}) const override;
  grid::Children children(int j, std::int64_t grid_cell, const GridMode& mode = {}) const override;
  std::vector<std::int64_t> neighbours(int j, std::int64_t grid_cell) const override;
  /** a grid cell's block: [start, stop) of samples along each axis */
  std::vector<std::pair<std::int64_t, std::int64_t>> block(int j, std::int64_t grid_cell) const;
  /** the blocks along each axis at level j */
  std::vector<std::int64_t> blocks(int j) const;
  const std::vector<std::int64_t>& counts() const { return counts_; }
  const std::vector<double>& spacings() const { return spacings_; }
  const std::vector<double>& origins() const { return origins_; }
  double lambdaMax() const;
  int top() const { return top_; }

 private:
  int uniformLevel(const GridMode& mode) const override;
  std::vector<std::int64_t> unravel(std::int64_t index, const std::vector<std::int64_t>& shape) const;
  std::int64_t ravel(const std::vector<std::int64_t>& multi, const std::vector<std::int64_t>& shape) const;
  std::vector<std::int64_t> counts_;
  std::vector<double> spacings_, origins_;
  std::int64_t elements_ = 1;
  int top_ = 0;
  Order order_;
};

class ChannelGrid : public FactorGrid {
 public:
  /** `vertex_channel[i]`: the channel at surface vertex i; `channels` the points manifold's count (a channel at no vertex is in no cell) */
  ChannelGrid(std::shared_ptr<const SurfaceGrid> surface, std::vector<std::int64_t> vertex_channel, std::int64_t channels, std::string name = "channels");
  Kind kind() const override { return Kind::space; }
  const grid::Level& level(int j) const override { return surface_->level(j); }
  /** the anchor is a surface vertex */
  std::int64_t elements() const override { return surface_->elements(); }
  std::int64_t cellOf(int j, std::int64_t vertex) const override { return surface_->cellOf(j, vertex); }
  const SurfaceGrid& surface() const { return *surface_; }
  std::shared_ptr<const SurfaceGrid> surfacePtr() const { return surface_; }
  std::int64_t channels() const { return channels_; }
  const std::vector<std::int64_t>& vertexChannel() const { return vertex_channel_; }
  /** a tile's channels, ascending */
  std::vector<std::int64_t> channelsOf(int j, std::int64_t cell) const;
  /** the anchor's order is the surface's (the elements are its vertices); the CHANNELS' order, through it: channels by their vertex's position
   *  (a channel at several vertices: its first), the channels at no vertex last */
  const Order& order() const override { return surface_->order(); }
  const Order& channelOrder() const { return channel_order_; }
  std::pair<std::int64_t, std::int64_t> range(int j, std::int64_t cell) const override { return surface_->range(j, cell); }
  double scale(int j) const override { return surface_->scale(j); }
  std::vector<std::int64_t> insideEdges(int j, std::int64_t c) const override { return surface_->insideEdges(j, c); }
  std::vector<std::int64_t> crossingEdges(int j, std::int64_t c) const override { return surface_->crossingEdges(j, c); }
  std::vector<std::int64_t> insideFaces(int j, std::int64_t c) const override { return surface_->insideFaces(j, c); }
  std::vector<std::int64_t> crossingFaces(int j, std::int64_t c) const override { return surface_->crossingFaces(j, c); }
  std::vector<std::int64_t> junctionFaces(int j, std::int64_t c) const override { return surface_->junctionFaces(j, c); }
  Order edgeOrder(int j) const override { return surface_->edgeOrder(j); }

 private:
  int uniformLevel(const GridMode& mode) const override;
  std::shared_ptr<const SurfaceGrid> surface_;
  Order channel_order_;
  std::vector<std::int64_t> vertex_channel_;
  std::int64_t channels_;
};

class PointGrid : public FactorGrid {
 public:
  explicit PointGrid(std::string name = "point");
  Kind kind() const override { return Kind::point; }
  const grid::Level& level(int k) const override;
  std::int64_t elements() const override { return 1; }
  std::int64_t cellOf(int k, std::int64_t element) const override;
  const Order& order() const override { return order_; }
  std::pair<std::int64_t, std::int64_t> range(int k, std::int64_t cell) const override;
  double scale(int) const override { return 0.0; }

 private:
  int uniformLevel(const GridMode&) const override { return 0; }
  grid::Level one_;
  Order order_ = Order::identityOf(1);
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
  /** the joint code: space + space cells x time (nxr::grid::jointCode) */
  std::int64_t code(const JointCell& c) const;
  /** the joint neighbours: nxr-neuro's product level's (ascending by joint code) when it is built (at most
   *  kProductLevelLimit cells, a surface level in space), else the factors' (space, then time; a single point in space: the time neighbours only) */
  std::vector<JointCell> neighbours(const JointCell& c) const;

 private:
  std::shared_ptr<const FactorGrid> space_, time_;
  std::string name_;
  mutable std::mutex mutex_;
  mutable std::map<std::pair<int, int>, std::shared_ptr<const grid::ProductLevel>> products_;
};

/** a manifold's grid: one factor's, or a product's (exactly one is set) */
struct Grid {
  std::shared_ptr<const FactorGrid> factor;
  std::shared_ptr<const ProductGrid> product;
  /** the grid as space x time, the degenerate cases filled with a point (a surface: surface x point; a line: point x line; a product: itself) */
  std::shared_ptr<const ProductGrid> joint() const;
};

}  // namespace nxr::grid
