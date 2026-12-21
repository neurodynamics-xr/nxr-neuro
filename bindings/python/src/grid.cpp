// nxr_neuro._core, THE GRID OF A MANIFOLD (session/include/nxr/grids/grid.h, nxr/session/grid_of.h): the grid's mode, its order, each factor's grid, the
// product's, and `Manifold.grid()`. A face: arguments and results converted, the library called, no maths (the package's nxr_neuro/grid.py makes the
// boundary, Manifold.to_grid / from_grid, from these).
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/stl/complex.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <optional>

#include "nxr/grids/grid.h"
#include "nxr/io/array_reader.h"
#include "nxr/session/grid_of.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace nxrpy {

namespace {

namespace g = nxr::grid;
namespace cl = nxr::io::classes;
using Ints = Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1>;
template <class Scalar> using Rows = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// a field's rows to grid order and back, for each number type a field holds (the precision follows the input)
template <class Scalar>
void bind_rows(nb::class_<g::Order>& c) {
  c.def("rows_to_grid", [](const g::Order& o, const Rows<Scalar>& x) { return g::toGrid(o, x).values; }, "rows"_a);
  c.def("rows_to_stored", [](const g::Order& o, const Rows<Scalar>& x) { return g::toStored(o, g::InGridOrder<Rows<Scalar>>{x}); }, "rows"_a);
}

template <class T> std::shared_ptr<T> mut(const std::shared_ptr<const T>& p) { return std::const_pointer_cast<T>(p); }
Ints ints(const std::vector<std::int64_t>& v) { return Eigen::Map<const Ints>(v.data(), static_cast<Eigen::Index>(v.size())); }
const char* kind_name(g::FactorGrid::Kind k) { return k == g::FactorGrid::Kind::time ? "time" : k == g::FactorGrid::Kind::space ? "space" : "point"; }

// a factor's grid as its own Python class (LineGrid, SurfaceGrid, GraphGrid, ChannelGrid, PointGrid)
nb::object factor_out(const std::shared_ptr<const g::FactorGrid>& f) {
  if (!f) return nb::none();
  if (auto p = std::dynamic_pointer_cast<const g::LineGrid>(f)) return nb::cast(mut(p));
  if (auto p = std::dynamic_pointer_cast<const g::SurfaceGrid>(f)) return nb::cast(mut(p));
  if (auto p = std::dynamic_pointer_cast<const g::GraphGrid>(f)) return nb::cast(mut(p));
  if (auto p = std::dynamic_pointer_cast<const g::LatticeGrid>(f)) return nb::cast(mut(p));
  if (auto p = std::dynamic_pointer_cast<const g::ChannelGrid>(f)) return nb::cast(mut(p));
  return nb::cast(mut(std::dynamic_pointer_cast<const g::PointGrid>(f)));
}
nb::object grid_out(const g::Grid& grid) { return grid.product ? nb::cast(mut(grid.product)) : factor_out(grid.factor); }

// every vertex's (element's) cell at a level, or one element's
nb::object cell_of(const g::FactorGrid& f, int k, std::optional<std::int64_t> element) {
  if (element) return nb::int_(f.cellOf(k, *element));
  if (f.kind() == g::FactorGrid::Kind::time) throw std::invalid_argument("a line's cell_of takes a sample");
  Ints out(f.elements());
  for (std::int64_t e = 0; e < f.elements(); ++e) out[e] = f.cellOf(k, e);
  return nb::cast(out);
}

}  // namespace

void bind_grid(nb::module_& m) {
  nb::class_<g::GridMode>(m, "GridMode", "The grid's mode: which levels of the manifold's one tree are its grid's levels (dyadic with a ratio, 2 the starting mode and 4; "
                                          "uniform with a grid cell size in vertices or samples). Switched at any time (Session.set_grid_mode); one order serves every mode.")
      .def("__init__", [](g::GridMode* t, const std::string& kind, int ratio, std::int64_t grid_cell_vertices, std::int64_t grid_cell_samples) {
             new (t) g::GridMode{kind, ratio, grid_cell_vertices, grid_cell_samples};
             g::check(*t);
           }, "kind"_a = "dyadic", "ratio"_a = 2, "grid_cell_vertices"_a = 0, "grid_cell_samples"_a = 0)
      .def_ro("kind", &g::GridMode::kind)
      .def_ro("ratio", &g::GridMode::ratio)
      .def_ro("grid_cell_vertices", &g::GridMode::grid_cell_vertices)
      .def_ro("grid_cell_samples", &g::GridMode::grid_cell_samples)
      .def("__eq__", [](const g::GridMode& a, const g::GridMode& b) { return a == b; })
      .def("__repr__", [](const g::GridMode& t) {
        return "GridMode(kind='" + t.kind + "', ratio=" + std::to_string(t.ratio) + ", grid_cell_vertices=" + std::to_string(t.grid_cell_vertices) + ", grid_cell_samples=" + std::to_string(t.grid_cell_samples) + ")";
      });

  auto order = nb::class_<g::Order>(m, "GridOrder", "A permutation of a manifold's elements into its grid's order: `order[k]` the stored element at position k, `rank` its inverse "
                                                    "(a line: the identity). Computed from the grid's tree, held while the grid is; the tree is stored once a surface when a result per grid cell needs it.")
      .def_ro("count", &g::Order::count)
      .def_prop_ro("identity", &g::Order::identity)
      .def_prop_ro("order", [](const g::Order& o) { Ints out(o.count); for (std::int64_t k = 0; k < o.count; ++k) out[k] = o.at(k); return out; })
      .def_prop_ro("rank", [](const g::Order& o) { Ints out(o.count); for (std::int64_t v = 0; v < o.count; ++v) out[v] = o.rankOf(v); return out; })
      .def("operator_to_grid", [](const g::Order& o, const Eigen::SparseMatrix<double>& A) { return g::toGrid(o, A).values; }, "operator"_a, "P A P^T ([n x n]), A P^T or P A (one side on the elements)")
      .def("operator_to_stored", [](const g::Order& o, const Eigen::SparseMatrix<double>& A) { return g::toStored(o, g::InGridOrder<Eigen::SparseMatrix<double>>{A}); }, "operator"_a)
      .def("indices_to_grid", [](const g::Order& o, const std::vector<std::int64_t>& x, bool sorted) { return ints(g::toGrid(o, x, sorted).values); }, "elements"_a, "sorted"_a)
      .def("indices_to_stored", [](const g::Order& o, const std::vector<std::int64_t>& x, bool sorted) { return ints(g::toStored(o, g::InGridOrder<std::vector<std::int64_t>>{x}, sorted)); },
           "positions"_a, "sorted"_a);
  bind_rows<double>(order);
  bind_rows<float>(order);
  bind_rows<std::complex<double>>(order);
  bind_rows<std::complex<float>>(order);

  using Mode = const g::GridMode&;
  nb::class_<g::FactorGrid>(m, "FactorGrid", "One factor's grid: every level of its tree (each nxr-neuro's `Level`), its order, cells and navigation; a mode picks the levels.")
      .def_prop_ro("kind", [](const g::FactorGrid& f) { return kind_name(f.kind()); })
      .def_prop_ro("name", &g::FactorGrid::name)
      .def_prop_ro("levels", [](const g::FactorGrid& f) { return f.levels(); }, "every level of the tree (the dyadic mode, ratio 2)")
      .def("levels_in", &g::FactorGrid::levels, "mode"_a, "the levels of a mode")
      .def("has", &g::FactorGrid::has, "k"_a, "mode"_a = g::GridMode{})
      .def_prop_ro("elements", &g::FactorGrid::elements)
      .def("level", &g::FactorGrid::level, "k"_a, nb::rv_policy::reference_internal)
      .def("cells", &g::FactorGrid::cells, "k"_a, "the level's codes (a surface level counts its empty slots too)")
      .def("cell_of", &cell_of, "k"_a, "element"_a = nb::none(), "one STORED element's cell at level k, or (no element) every element's")
      .def("coarser", &g::FactorGrid::coarser, "k"_a, "mode"_a = g::GridMode{})
      .def("finer", &g::FactorGrid::finer, "k"_a, "mode"_a = g::GridMode{})
      .def_prop_ro("order", &g::FactorGrid::order, nb::rv_policy::reference_internal, "the elements' grid order (GridOrder)")
      .def("grid_cell_at", &g::FactorGrid::gridCellAt, "k"_a, "position"_a, "the grid cell at level k of the element at a POSITION of the grid's order")
      .def("range", &g::FactorGrid::range, "k"_a, "cell"_a, "a grid cell's positions [begin, end): one contiguous range")
      .def("parent", &g::FactorGrid::parent, "k"_a, "cell"_a, "mode"_a = g::GridMode{}, "(level, grid cell) holding it at the mode's next coarser level, or None")
      .def("children", [](const g::FactorGrid& f, int k, std::int64_t c, Mode mode) {
             const auto ch = f.children(k, c, mode);
             return nb::make_tuple(ch.level, ints(ch.codes));
           }, "k"_a, "cell"_a, "mode"_a = g::GridMode{}, "(level, grid cells) it holds at the mode's next finer level (empty ones left out)")
      .def("neighbours", [](const g::FactorGrid& f, int k, std::int64_t c) { return ints(f.neighbours(k, c)); }, "k"_a, "cell"_a)
      .def("measure", &g::FactorGrid::measure, "k"_a, "grid_cell"_a, "the sum of star0 over its vertices (area, duration; a point: 1)")
      .def("inside_edges", [](const g::FactorGrid& f, int k, std::int64_t c) { return ints(f.insideEdges(k, c)); }, "k"_a, "grid_cell"_a, "edges with both ends in the grid cell")
      .def("crossing_edges", [](const g::FactorGrid& f, int k, std::int64_t c) { return ints(f.crossingEdges(k, c)); }, "k"_a, "grid_cell"_a,
           "edges with one end in the grid cell: their dual edges are its boundary, the flow across it their edge field through star1")
      .def("inside_faces", [](const g::FactorGrid& f, int k, std::int64_t c) { return ints(f.insideFaces(k, c)); }, "k"_a, "grid_cell"_a)
      .def("crossing_faces", [](const g::FactorGrid& f, int k, std::int64_t c) { return ints(f.crossingFaces(k, c)); }, "k"_a, "grid_cell"_a)
      .def("junction_faces", [](const g::FactorGrid& f, int k, std::int64_t c) { return ints(f.junctionFaces(k, c)); }, "k"_a, "grid_cell"_a, "faces with corners in three grid cells")
      .def("edge_order", &g::FactorGrid::edgeOrder, "k"_a, "the edges in the level's grid order (GridOrder): inside runs, crossing edges grouped by their pair")
      .def("scale", &g::FactorGrid::scale, "k"_a, "the scale level k stands for: a frequency (Hz), or the top eigenvalue of its band")
      .def("level_for", &g::FactorGrid::levelFor, "scale"_a, "mode"_a = g::GridMode{}, "the mode's level whose scale is nearest (log axis)");

  nb::class_<g::LineGrid, g::FactorGrid>(m, "LineGrid", "A line's grid: level k holds cells of 2^k samples; level 0 the samples, the coarsest one cell.")
      .def(nb::init<std::int64_t, double, double, std::string, std::string>(), "count"_a, "spacing"_a, "origin"_a = 0.0, "unit"_a = "s", "name"_a = "time")
      .def_prop_ro("count", &g::LineGrid::count)
      .def_prop_ro("spacing", &g::LineGrid::spacing)
      .def_prop_ro("origin", &g::LineGrid::origin)
      .def_prop_ro("unit", &g::LineGrid::unit)
      .def_prop_ro("rate", &g::LineGrid::rate)
      .def_prop_ro("duration", &g::LineGrid::duration)
      .def_prop_ro("nyquist", &g::LineGrid::nyquist)
      .def_prop_ro("lambda_max", &g::LineGrid::lambdaMax)
      .def("frequency", &g::LineGrid::frequency, "k"_a)
      .def("band", &g::LineGrid::band, "k"_a, "mode"_a = g::GridMode{})
      .def("span", &g::LineGrid::span, "k"_a, "cell"_a)
      .def("seconds", &g::LineGrid::seconds, "k"_a, "cell"_a)
      .def("chunk_level", &g::LineGrid::chunkLevel, "samples"_a, "mode"_a = g::GridMode{});

  nb::class_<g::TreeGrid, g::FactorGrid>(m, "TreeGrid", "A grid read from a tree over the vertices (a surface's, a graph manifold's): the tree's levels, then the vertex level; "
                                                       "the order the tree's walk gives; bands by Weyl over each level's occupied grid cells.")
      .def_prop_ro("count", &g::TreeGrid::elements)
      .def_prop_ro("total_measure", &g::TreeGrid::totalMeasure, "the total measure: the sum of star0")
      .def_prop_ro("lambda_max", &g::TreeGrid::lambdaMax)
      .def_prop_ro("depth", &g::TreeGrid::depth)
      .def_prop_ro("vertex_level", &g::TreeGrid::vertexLevel)
      .def_prop_ro("star0", [](const g::TreeGrid& s) { return Eigen::VectorXd(s.star0()); })
      .def_prop_ro("positions", [](const g::TreeGrid& s) {
        return Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>(Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>(s.positions().data(), s.elements(), 3));
      })
      .def_prop_ro("timings", &g::TreeGrid::timings)
      .def("diameter", &g::TreeGrid::diameter, "j"_a)
      .def("occupied", &g::TreeGrid::occupied, "j"_a, "the grid cells holding a vertex")
      .def("band", &g::TreeGrid::band, "j"_a, "mode"_a = g::GridMode{})
      .def("members", [](const g::TreeGrid& s, int j, std::int64_t c) { return ints(s.members(j, c)); }, "j"_a, "grid_cell"_a)
      .def("centre", &g::TreeGrid::centre, "j"_a, "grid_cell"_a);

  nb::class_<g::SurfaceGrid, g::TreeGrid>(m, "SurfaceGrid", "A surface's grid: lambda_max Weyl's 4 pi N / A (the power iteration's kept apart).")
      .def("__init__", [](g::SurfaceGrid* s, const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& positions, const Eigen::Matrix<std::int32_t, Eigen::Dynamic, 3, Eigen::RowMajor>& faces,
                          const std::string& name) {
             new (s) g::SurfaceGrid(std::vector<double>(positions.data(), positions.data() + positions.size()), std::vector<std::int32_t>(faces.data(), faces.data() + faces.size()), name);
           }, "positions"_a, "faces"_a, "name"_a = "surface")
      .def_prop_ro("area", &g::SurfaceGrid::area)
      .def_prop_ro("spacing", &g::SurfaceGrid::spacing)
      .def_prop_ro("lambda_max_power_iteration", &g::SurfaceGrid::lambdaMaxPowerIteration)
      .def_prop_ro("weyl_levels", &g::SurfaceGrid::weylLevels)
      .def("tree", [](const g::SurfaceGrid& s) {
             const auto t = s.tree();
             nb::dict record;
             record["method"] = g::kTreeMethod; record["version"] = g::kTreeVersion; record["depth"] = t.depth; record["slots"] = t.slots;
             nb::dict out;
             out["codes"] = Eigen::Matrix<std::int32_t, Eigen::Dynamic, 1>(Eigen::Map<const Eigen::Matrix<std::int32_t, Eigen::Dynamic, 1>>(t.codes.data(), static_cast<Eigen::Index>(t.codes.size())));
             out["record"] = record;
             return out;
           }, "the surface's tree as Manifold.surface(tree=) takes it: {codes [n] int32, record {method, version, depth, slots}}");

  nb::class_<g::GraphGrid, g::TreeGrid>(m, "GraphGrid", "A graph manifold's grid: a tree by recursive bisection on connectivity; star0 half each edge's length; lambda_max Gershgorin's bound.")
      .def("__init__", [](g::GraphGrid* s, const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& positions, const Eigen::Matrix<std::int32_t, Eigen::Dynamic, 2, Eigen::RowMajor>& edges,
                          const std::string& name) {
             new (s) g::GraphGrid(std::vector<double>(positions.data(), positions.data() + positions.size()), std::vector<std::int32_t>(edges.data(), edges.data() + edges.size()), name);
           }, "positions"_a, "edges"_a, "name"_a = "graph")
      .def_prop_ro("length", &g::GraphGrid::length);

  nb::class_<g::LatticeGrid, g::FactorGrid>(m, "LatticeGrid", "A regular lattice's grid (an image, a volume): blocks of 2^(top - j) samples along every axis, row-major; "
                                                             "the array's own order (no permutation).")
      .def(nb::init<std::vector<std::int64_t>, std::vector<double>, std::vector<double>, std::string>(), "counts"_a, "spacings"_a, "origins"_a = std::vector<double>{},
           "name"_a = "lattice")
      .def_prop_ro("counts", &g::LatticeGrid::counts)
      .def_prop_ro("spacings", &g::LatticeGrid::spacings)
      .def_prop_ro("origins", &g::LatticeGrid::origins)
      .def_prop_ro("top", &g::LatticeGrid::top)
      .def_prop_ro("lambda_max", &g::LatticeGrid::lambdaMax)
      .def("blocks", &g::LatticeGrid::blocks, "j"_a, "the blocks along each axis at level j")
      .def("block", &g::LatticeGrid::block, "j"_a, "grid_cell"_a, "a grid cell's [start, stop) along each axis");

  nb::class_<g::ChannelGrid, g::FactorGrid>(m, "ChannelGrid", "Points gridded through a surface: a channel's cell is its surface vertex's.")
      .def_prop_ro("surface", [](const g::ChannelGrid& c) { return mut(c.surfacePtr()); })
      .def_prop_ro("channels", &g::ChannelGrid::channels)
      .def_prop_ro("vertex_channel", [](const g::ChannelGrid& c) { return ints(c.vertexChannel()); })
      .def_prop_ro("channel_order", &g::ChannelGrid::channelOrder, nb::rv_policy::reference_internal, "the channels' grid order, through their surface")
      .def("channels_of", [](const g::ChannelGrid& c, int j, std::int64_t cell) { return ints(c.channelsOf(j, cell)); }, "j"_a, "cell"_a);

  nb::class_<g::PointGrid, g::FactorGrid>(m, "PointGrid", "One point: one level, one cell.").def(nb::init<std::string>(), "name"_a = "point");

  nb::class_<g::JointCell>(m, "JointCell", "A joint cell: (space level, tile; time level, cell).")
      .def(nb::init<int, std::int64_t, int, std::int64_t>(), "space_level"_a, "space_cell"_a, "time_level"_a, "time_cell"_a)
      .def_rw("space_level", &g::JointCell::space_level)
      .def_rw("space_cell", &g::JointCell::space_cell)
      .def_rw("time_level", &g::JointCell::time_level)
      .def_rw("time_cell", &g::JointCell::time_cell)
      .def("__eq__", [](const g::JointCell& a, const g::JointCell& b) { return a == b; })
      .def("__iter__", [](const g::JointCell& c) { return nb::iter(nb::make_tuple(c.space_level, c.space_cell, c.time_level, c.time_cell)); })
      .def("__repr__", [](const g::JointCell& c) {
        return "JointCell(space_level=" + std::to_string(c.space_level) + ", space_cell=" + std::to_string(c.space_cell) + ", time_level=" + std::to_string(c.time_level) +
               ", time_cell=" + std::to_string(c.time_cell) + ")";
      });

  nb::class_<g::ProductGrid>(m, "ProductGrid", "A product's grid: the product of its factors' (space first).")
      .def("__init__", [](g::ProductGrid* p, nb::handle space, nb::handle time, const std::string& name) {
             new (p) g::ProductGrid(nb::cast<std::shared_ptr<g::FactorGrid>>(space), nb::cast<std::shared_ptr<g::FactorGrid>>(time), name);
           }, "space"_a, "time"_a, "name"_a = "product")
      .def_prop_ro("space", [](const g::ProductGrid& p) { return factor_out(p.spacePtr()); })
      .def_prop_ro("time", [](const g::ProductGrid& p) { return factor_out(p.timePtr()); })
      .def_prop_ro("name", &g::ProductGrid::name)
      .def("cells", &g::ProductGrid::cells, "space_level"_a, "time_level"_a)
      .def("code", &g::ProductGrid::code, "cell"_a)
      .def("neighbours", &g::ProductGrid::neighbours, "cell"_a);

  m.def("arrays_opened", &nxr::io::arrays_opened, "how many arrays this process has opened for reading (a check that reads metadata only counts them)");
  nb::type<cl::Manifold>().attr("grid_structure") = nb::cpp_function(
      [](std::shared_ptr<cl::Manifold> self, std::optional<g::GridMode> mode) {
        return nxr::session::structure_of(self, mode.value_or(g::GridMode{})).dump();   // `self` is the instance's own owner (enable_shared_from_this)
      },
      nb::is_method(), "mode"_a = nb::none(),
      "The grid's structure from the rows alone, as JSON text (levels with their grid cells, sizes and scales; the measure; lambda_max; where each came from).");

  // Manifold.filterbank(): the existing banks (graph, time, joint) on the manifold's own domain, their edges from its grid's structure (nxr/session/grid_of.h)
  namespace mf = nxr::spectral::domainfilterbank;   // compute's filterbank on stated domains; the manifold's own is nxr::session::filterbank_of
  nb::class_<mf::Filterbank>(m, "Filterbank",
                             "A manifold's filterbank: one filter per grid level of a mode on each factor's domain (the graph or time filterbank's Meyer frame); a "
                             "product's, the joint filterbank of its factors' (an atom a filter of each factor).")
      .def_prop_ro("size", &mf::Filterbank::size)
      .def_prop_ro("factors", [](const mf::Filterbank& b) {
        nb::list out;
        for (std::size_t i = 0; i < b.domains.size(); ++i) {
          const mf::FilterDomain& f = b.domains[i];
          nb::dict d, dom;
          dom["kind"] = f.kind; dom["coordinate"] = f.coordinate; dom["top"] = f.top; dom["count"] = f.count; dom["mode"] = f.mode;
          dom["levels"] = f.levels; dom["scales"] = f.scales; dom["source"] = f.source;
          d["domain"] = dom;
          nb::list filters;
          auto add = [&](int level, double lo, double hi) { nb::dict x; x["level"] = level; x["lo"] = lo; x["hi"] = hi; filters.append(x); };
          if (static_cast<int>(i) == b.graphFactor) {
            d["bank"] = "graph"; d["edges"] = b.graph->edges; d["half_widths"] = b.graph->halfWidths;
            for (std::size_t k = 0; k < b.graph->members.size(); ++k) add(b.levels[i][k], b.graph->members[k].lo, b.graph->members[k].hi);
          } else {
            d["bank"] = "time";
            for (std::size_t k = 0; k < b.time->members.size(); ++k) add(b.levels[i][k], b.time->members[k].lo, b.time->members[k].hi);
          }
          d["filters"] = filters;
          out.append(d);
        }
        return out;
      }, "Each factor: its domain (coordinate, [0, top], the mode's levels and their scales, where they came from), its bank (graph or time) and filters.")
      .def("gains", [](const mf::Filterbank& b, const std::vector<Eigen::VectorXd>& coordinates, nb::handle members) {
             std::optional<std::vector<std::int64_t>> chosen;
             if (!members.is_none()) {   // the filters wanted: their indices, or a Selection (value) of the bank's members, its indices
               nb::object list = nb::hasattr(members, "indices") ? nb::object(members.attr("indices")) : nb::borrow(members);
               chosen.emplace();
               for (nb::handle x : nb::iter(list)) chosen->push_back(nb::cast<std::int64_t>(nb::int_(x)));
             }
             return mf::filterbank_gains(b, coordinates, chosen);
           }, "coordinates"_a, "members"_a = nb::none(),
           "The gains of the filters wanted (`members`: their indices, or a Selection of the bank's members; default every filter) on the product of the factors' "
           "points: [points x members], the first factor fastest on the points. Only those filters are evaluated.")
      .def("analysis", [](const mf::Filterbank& b, const std::vector<Eigen::VectorXd>& coordinates, const Eigen::MatrixXcd& coefficients, nb::handle members) {
             std::optional<std::vector<std::int64_t>> chosen;
             if (!members.is_none()) {
               nb::object list = nb::hasattr(members, "indices") ? nb::object(members.attr("indices")) : nb::borrow(members);
               chosen.emplace();
               for (nb::handle x : nb::iter(list)) chosen->push_back(nb::cast<std::int64_t>(nb::int_(x)));
             }
             return mf::filterbank_analysis(b, coordinates, coefficients, chosen);
           }, "coordinates"_a, "coefficients"_a, "members"_a = nb::none(),
           "THE ANALYSIS in the spectral form: a field's coefficients on the factors' spectral points (stored modes, stored FFT bins; [points x columns]) times each "
           "filter's gains, one block a filter wanted (one filter: the FILTER).")
      .def("synthesis", &mf::filterbank_synthesis, "coordinates"_a, "blocks"_a,
           "THE SYNTHESIS in the spectral form: the sum over every filter of its block times its canonical dual g / sum g^2 (0 where no filter covers the point); "
           "the inverse of the analysis where the bank covers.")
      .def("coverage", [](const mf::Filterbank& b, double solved_top) {
             if (!b.graph) throw std::invalid_argument("coverage is of an eigenvalue factor's filters");
             return nxr::spectral::graphfilterbank::coverage(*b.graph, b.domains[static_cast<std::size_t>(b.graphFactor)].top, solved_top);
           }, "solved_top"_a,
           "Each eigenvalue filter's fraction of its gain energy on [0, top] within [0, solved_top] (the largest solved eigenvalue).")
      .def("filters_of", &mf::Filterbank::filtersOf, "atom"_a)
      .def("levels_of", &mf::Filterbank::levelsOf, "atom"_a)
      .def("atom_of", &mf::Filterbank::atomOf, "filters"_a)
      .def("atoms_at", &mf::Filterbank::atomsAt, "levels"_a);
  nb::type<cl::Manifold>().attr("filterbank") = nb::cpp_function(
      [](std::shared_ptr<cl::Manifold> self, std::optional<g::GridMode> mode, std::optional<double> half_width) {
        return nxr::session::filterbank_of(self, mode.value_or(g::GridMode{}), half_width);
      },
      nb::is_method(), "mode"_a = nb::none(), "half_width"_a = nb::none(),
      "The manifold's filterbank on its own domain, made or stored, from its properties (no array read when they hold the measure and the stored tree; a made "
      "surface's tree from its mesh): one filter per grid level (one grid level: a one-member bank, the all-pass filter) "
      "of the mode, the graph or time filterbank's Meyer frame (tight); a product's, the joint filterbank of its factors'.");

  // Manifold.grid(): the grid of a stored manifold (cached while the instance is held)
  nb::type<cl::Manifold>().attr("grid") = nb::cpp_function(
      [](std::shared_ptr<cl::Manifold> self, std::optional<std::pair<std::shared_ptr<cl::Manifold>, std::vector<std::int64_t>>> through) {
        // `self` is the instance's own owner (enable_shared_from_this), made or stored: the one the cache follows
        std::optional<nxr::session::Through> t;
        if (through) t = nxr::session::Through{through->first, through->second};
        return grid_out(nxr::session::grid_of(self, t));
      },
      nb::is_method(), "through"_a = nb::none(),
      "The manifold's grid, computed from its count and spacing (cached while the instance is held; a surface's stored tree read and checked when there is one), every mode's levels and its order: a "
      "LineGrid, SurfaceGrid, PointGrid, a ChannelGrid for points gridded `through=(surface, vertex_channel)`, or the ProductGrid of a product's factors.");
}

}  // namespace nxrpy
