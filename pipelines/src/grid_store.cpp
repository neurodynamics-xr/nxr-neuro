// THE STORED GRID of a surface or a graph manifold (face.h, stored_grid) and the grid maker the writers store it with: apart from the face, so a program that stores
// grids (the session) does not link the face's commands and the runner.
#include "nxr/pipelines/face.h"

#include "nxr/grids/grid.h"
#include "nxr/io/writer.h"

namespace nxr::pipelines::face {
using nxr::io::Json;

nxr::io::ManifoldGrid stored_grid(const nxr::grid::TreeGrid& g) {
  const auto t = g.tree();
  Json pieces = Json::array();
  for (const auto& [a, n] : g.pieces()) pieces.push_back(Json::array({a, n}));
  Json occupied = Json::array();   // each tree level's grid cells holding a vertex: the structure is read from these rows, with no array
  for (int j = 0; j <= t.depth; ++j) occupied.push_back(g.occupied(j));
  const bool graph = dynamic_cast<const nxr::grid::GraphGrid*>(&g) != nullptr;
  nxr::io::ManifoldGrid out;
  out.record = Json{{"method", graph ? nxr::grid::kGraphTreeMethod : nxr::grid::kTreeMethod}, {"version", nxr::grid::kTreeVersion}, {"depth", t.depth}, {"slots", t.slots},
                    {"pieces", pieces}, {"occupied", occupied}, {"measure", g.totalMeasure()}};
  if (graph) out.record["lambda_max"] = g.lambdaMax();   // Gershgorin's bound needs the edges: kept with the tree, so the structure is read from the rows
  out.codes.assign(t.codes.begin(), t.codes.end());
  out.order.resize(static_cast<std::size_t>(g.order().count));
  for (std::int64_t k = 0; k < g.order().count; ++k) out.order[static_cast<std::size_t>(k)] = static_cast<std::int32_t>(g.order().at(k));
  return out;
}

bool install_grid_maker() {
  // io computes nothing: this library, where compute and io meet, installs the maker every writer of a surface or a graph manifold stores its grid with
  static const bool installed = [] {
  nxr::io::set_grid_maker([](const std::string& kind, const std::vector<double>& positions, const std::vector<std::int32_t>& cells, const std::string& name) {
    if (kind == "graph") return stored_grid(nxr::grid::GraphGrid(positions, cells, name));
    if (kind == "surface") return stored_grid(nxr::grid::SurfaceGrid(positions, cells, name));
    throw std::invalid_argument("'" + name + "' (" + kind + "): a grid is stored for a surface or a graph manifold only");
  });
  return true;
  }();
  return installed;
}

namespace {
const bool grid_maker_installed = install_grid_maker();   // installed in every program that links stored_grid
}  // namespace

}  // namespace nxr::pipelines::face
