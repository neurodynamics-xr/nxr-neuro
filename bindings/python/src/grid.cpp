// nxr_neuro._core, THE GRID OF A MANIFOLD (session/include/nxr/grid/grid.h, nxr/session/grid_of.h): the grid type, each factor's grid, the product's, and
// `Manifold.grid()`. A face: arguments and results converted, the library called, no maths.
#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <optional>

#include "nxr/grid/grid.h"
#include "nxr/session/grid_of.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace nxrpy {

namespace {

namespace g = nxr::grid;
namespace cl = nxr::io::classes;
using Ints = Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1>;

template <class T> std::shared_ptr<T> mut(const std::shared_ptr<const T>& p) { return std::const_pointer_cast<T>(p); }
Ints ints(const std::vector<std::int64_t>& v) { return Eigen::Map<const Ints>(v.data(), static_cast<Eigen::Index>(v.size())); }
const char* kind_name(g::FactorGrid::Kind k) { return k == g::FactorGrid::Kind::time ? "time" : k == g::FactorGrid::Kind::space ? "space" : "point"; }

// a factor's grid as its own Python class (LineGrid, SurfaceGrid, ChannelGrid, PointGrid)
nb::object factor_out(const std::shared_ptr<const g::FactorGrid>& f) {
  if (!f) return nb::none();
  if (auto p = std::dynamic_pointer_cast<const g::LineGrid>(f)) return nb::cast(mut(p));
  if (auto p = std::dynamic_pointer_cast<const g::SurfaceGrid>(f)) return nb::cast(mut(p));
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
  nb::class_<g::GridType>(m, "GridType", "The grid type, a global option: the integer ratio between levels and what it is measured on (space: lambda or sqrt_lambda; time: frequency).")
      .def(nb::init<>())
      .def("__init__", [](g::GridType* t, int space_ratio, const std::string& space_on, int time_ratio, const std::string& time_on) {
             new (t) g::GridType{space_ratio, space_on, time_ratio, time_on};
             g::check(*t);
           }, "space_ratio"_a = 2, "space_on"_a = "lambda", "time_ratio"_a = 2, "time_on"_a = "frequency")
      .def_ro("space_ratio", &g::GridType::space_ratio)
      .def_ro("space_on", &g::GridType::space_on)
      .def_ro("time_ratio", &g::GridType::time_ratio)
      .def_ro("time_on", &g::GridType::time_on)
      .def("__eq__", [](const g::GridType& a, const g::GridType& b) { return a == b; })
      .def("__repr__", [](const g::GridType& t) {
        return "GridType(space_ratio=" + std::to_string(t.space_ratio) + ", space_on='" + t.space_on + "', time_ratio=" + std::to_string(t.time_ratio) + ", time_on='" + t.time_on + "')";
      });

  nb::class_<g::FactorGrid>(m, "FactorGrid", "One factor's grid: its levels (each nxr-neuro's `Level`), cells and navigation.")
      .def_prop_ro("kind", [](const g::FactorGrid& f) { return kind_name(f.kind()); })
      .def_prop_ro("name", &g::FactorGrid::name)
      .def_prop_ro("levels", &g::FactorGrid::levels)
      .def_prop_ro("elements", &g::FactorGrid::elements)
      .def("level", &g::FactorGrid::level, "k"_a, nb::rv_policy::reference_internal)
      .def("cells", &g::FactorGrid::cells, "k"_a, "the level's codes (a surface level counts its empty slots too)")
      .def("cell_of", &cell_of, "k"_a, "element"_a = nb::none(), "one element's cell at level k, or (no element) every element's")
      .def("coarser", &g::FactorGrid::coarser, "k"_a)
      .def("finer", &g::FactorGrid::finer, "k"_a);

  nb::class_<g::LineGrid, g::FactorGrid>(m, "LineGrid", "A line's grid: level k holds cells of 2^k samples; level 0 the samples, the coarsest one cell.")
      .def(nb::init<std::int64_t, double, double, std::string, std::string, const g::GridType&>(), "count"_a, "spacing"_a, "origin"_a = 0.0, "unit"_a = "s", "name"_a = "time",
           "grid_type"_a = g::GridType{})
      .def_prop_ro("count", &g::LineGrid::count)
      .def_prop_ro("spacing", &g::LineGrid::spacing)
      .def_prop_ro("origin", &g::LineGrid::origin)
      .def_prop_ro("unit", &g::LineGrid::unit)
      .def_prop_ro("rate", &g::LineGrid::rate)
      .def_prop_ro("duration", &g::LineGrid::duration)
      .def_prop_ro("nyquist", &g::LineGrid::nyquist)
      .def_prop_ro("lambda_max", &g::LineGrid::lambdaMax)
      .def("frequency", &g::LineGrid::frequency, "k"_a)
      .def("band", &g::LineGrid::band, "k"_a)
      .def("span", &g::LineGrid::span, "k"_a, "cell"_a)
      .def("seconds", &g::LineGrid::seconds, "k"_a, "cell"_a)
      .def("chunk_level", &g::LineGrid::chunkLevel, "samples"_a);

  nb::class_<g::SurfaceGrid, g::FactorGrid>(m, "SurfaceGrid", "A surface's grid: the ladder's tiles, lambda_max by power iteration beside Weyl's 4 pi N / A, bands by Weyl over the occupied tiles.")
      .def("__init__", [](g::SurfaceGrid* s, const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& positions, const Eigen::Matrix<std::int32_t, Eigen::Dynamic, 3, Eigen::RowMajor>& faces,
                          const std::string& name, const g::GridType& type) {
             new (s) g::SurfaceGrid(std::vector<double>(positions.data(), positions.data() + positions.size()), std::vector<std::int32_t>(faces.data(), faces.data() + faces.size()), name, type);
           }, "positions"_a, "faces"_a, "name"_a = "surface", "grid_type"_a = g::GridType{})
      .def_prop_ro("count", &g::SurfaceGrid::elements)
      .def_prop_ro("area", &g::SurfaceGrid::area)
      .def_prop_ro("spacing", &g::SurfaceGrid::spacing)
      .def_prop_ro("lambda_max", &g::SurfaceGrid::lambdaMax)
      .def_prop_ro("lambda_max_weyl", &g::SurfaceGrid::lambdaMaxWeyl)
      .def_prop_ro("weyl_levels", &g::SurfaceGrid::weylLevels)
      .def_prop_ro("depth", &g::SurfaceGrid::depth)
      .def_prop_ro("star0", [](const g::SurfaceGrid& s) { return Eigen::VectorXd(s.star0()); })
      .def_prop_ro("positions", [](const g::SurfaceGrid& s) {
        return Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>(Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>(s.positions().data(), s.elements(), 3));
      })
      .def_prop_ro("timings", &g::SurfaceGrid::timings)
      .def("diameter", &g::SurfaceGrid::diameter, "j"_a)
      .def("occupied", &g::SurfaceGrid::occupied, "j"_a, "the tiles holding a vertex")
      .def("band", &g::SurfaceGrid::band, "j"_a)
      .def("members", [](const g::SurfaceGrid& s, int j, std::int64_t c) { return ints(s.members(j, c)); }, "j"_a, "cell"_a)
      .def("centre", &g::SurfaceGrid::centre, "j"_a, "cell"_a);

  nb::class_<g::ChannelGrid, g::FactorGrid>(m, "ChannelGrid", "Points gridded through a surface: a channel's cell is its surface vertex's.")
      .def_prop_ro("surface", [](const g::ChannelGrid& c) { return mut(c.surfacePtr()); })
      .def_prop_ro("channels", &g::ChannelGrid::channels)
      .def_prop_ro("vertex_channel", [](const g::ChannelGrid& c) { return ints(c.vertexChannel()); })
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

  // Manifold.grid(): the grid of a stored manifold (cached while the instance is held)
  nb::type<cl::Manifold>().attr("grid") = nb::cpp_function(
      [](std::shared_ptr<cl::Manifold> self, std::optional<std::pair<std::shared_ptr<cl::Manifold>, std::vector<std::int64_t>>> through, std::optional<g::GridType> type) {
        // the instance as its subject holds it (a shared pointer made from a Python object is a new owner that ends with the call; the subject's is the one the cache follows)
        auto held = [](const std::shared_ptr<cl::Manifold>& m) { return m->holder()->manifold(m->id()); };
        std::optional<nxr::session::Through> t;
        if (through) t = nxr::session::Through{held(through->first), through->second};
        return grid_out(nxr::session::grid_of(held(self), type.value_or(g::GridType{}), t));
      },
      nb::is_method(), "through"_a = nb::none(), "grid_type"_a = nb::none(),
      "The manifold's grid, computed from its count and spacing (never stored; cached while the instance is held): a LineGrid, SurfaceGrid, PointGrid, "
      "a ChannelGrid for points gridded `through=(surface, vertex_channel)`, or the ProductGrid of a product's factors.");
}

}  // namespace nxrpy
