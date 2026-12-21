// nxr::session — the grid of a stored manifold (nxr/session/grid_of.h)
#include "nxr/session/grid_of.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "nxr/io/task/commands.h"
#include "nxr/pipelines/face.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
using nxr::io::Json;

namespace {

struct Cached {
  std::weak_ptr<cl::Manifold> of;
  grid::Grid grid;
};
std::mutex cache_mutex;
std::map<std::string, Cached>& cache() {
  static std::map<std::string, Cached> c;
  return c;
}

template <class T>
std::vector<T> values_of(const io::task::CommandArray& a, const char* what) {
  std::vector<T> out(a.bytes.size() / sizeof(T));
  if (a.dtype == "float64" && std::is_same_v<T, double>) std::memcpy(out.data(), a.bytes.data(), a.bytes.size());
  else if (a.dtype == "int32" && std::is_same_v<T, std::int32_t>) std::memcpy(out.data(), a.bytes.data(), a.bytes.size());
  else if (a.dtype == "float32" && std::is_same_v<T, double>) {
    out.resize(a.bytes.size() / 4);
    for (std::size_t i = 0; i < out.size(); ++i) { float f; std::memcpy(&f, a.bytes.data() + 4 * i, 4); out[i] = f; }
  } else if (a.dtype == "int64" && std::is_same_v<T, std::int32_t>) {
    out.resize(a.bytes.size() / 8);
    for (std::size_t i = 0; i < out.size(); ++i) { std::int64_t v; std::memcpy(&v, a.bytes.data() + 8 * i, 8); out[i] = static_cast<std::int32_t>(v); }
  } else {
    throw std::invalid_argument(std::string("the surface's ") + what + " are " + a.dtype);
  }
  return out;
}

std::vector<std::int64_t> as_int64(const io::task::CommandArray& a) {
  std::vector<std::int64_t> out;
  if (a.dtype == "int64") { out.resize(a.bytes.size() / 8); std::memcpy(out.data(), a.bytes.data(), a.bytes.size()); }
  else if (a.dtype == "int32") { std::vector<std::int32_t> v(a.bytes.size() / 4); std::memcpy(v.data(), a.bytes.data(), a.bytes.size()); out.assign(v.begin(), v.end()); }
  else throw std::invalid_argument("an index array is " + a.dtype);
  return out;
}

struct Found { std::string id; Json record; std::vector<std::int32_t> codes; };
// THE GRID STORED ON THE MANIFOLD (nxr/io/manifold_grid.h): its record from the manifold's row, its codes (ONE small integer array) from its node; nothing of the geometry
std::optional<Found> find_tree(const cl::Manifold& m) {
  const Json record = m.property("grid_record");
  if (!record.is_object()) return std::nullopt;   // a manifold stored before grids were stored with it
  const auto codes = m.array("grid_codes");
  io::task::CommandArray a;
  a.name = "codes"; a.dtype = codes->dtype(); a.shape = codes->shape(); a.bytes = codes->read();
  Found f;
  f.id = m.id();
  f.record = record;
  for (const auto c : as_int64(a)) f.codes.push_back(static_cast<std::int32_t>(c));
  return f;
}

// a surface's (or a graph manifold's) positions and faces (edges), read through the object's array sources (a made surface's memory, a stored one's store)
std::pair<std::vector<double>, std::vector<std::int32_t>> geometry_of(const cl::Manifold& m, bool graph) {
  const auto arrays = m.array_names();
  const std::string cells_name = graph ? "edges" : "faces";
  const bool has_cells = std::find(arrays.begin(), arrays.end(), cells_name) != arrays.end();
  if (std::find(arrays.begin(), arrays.end(), "positions") == arrays.end() || (!has_cells && !graph))
    throw std::invalid_argument("'" + m.name() + "' has no positions and " + cells_name + " to grid");
  auto as_command = [&](const std::string& name) {
    const auto src = m.array(name);
    io::task::CommandArray a;
    a.name = name;
    a.dtype = src->dtype();
    a.shape = src->shape();
    a.bytes = src->read();
    return a;
  };
  return {values_of<double>(as_command("positions"), "positions"),
          has_cells ? values_of<std::int32_t>(as_command(cells_name), cells_name.c_str()) : std::vector<std::int32_t>{}};
}

// a surface's (or graph manifold's) grid: a STORED tree is read (its codes only; the geometry read when a step first needs it, through the object);
// with none stored (or a made surface), the tree is made from the geometry. That a recomputed tree equals the stored one is a test's check, not every open's.
// a made surface's GIVEN tree (Manifold::surface's grid_tree): read as a stored one, refused when another method or version made it
std::optional<Found> given_tree(const cl::Manifold& m) {
  const auto src = m.made_grid_tree();
  if (!src) return std::nullopt;
  const Json& r = m.made_grid_tree_record();
  if (r.value("method", std::string()) != grid::kTreeMethod || r.value("version", -1) != grid::kTreeVersion)
    throw std::invalid_argument("'" + m.name() + "': its given grid tree was made by another method or version (" + r.value("method", std::string("?")) + ", version " +
                                std::to_string(r.value("version", -1)) + "), not this library's (version " + std::to_string(grid::kTreeVersion) + ")");
  Found f;
  f.record = r;
  io::task::CommandArray a;
  a.name = "codes"; a.dtype = src->dtype(); a.shape = src->shape(); a.bytes = src->read();
  for (const auto c : as_int64(a)) f.codes.push_back(static_cast<std::int32_t>(c));
  return f;
}

std::shared_ptr<const grid::TreeGrid> tree_grid(const std::shared_ptr<cl::Manifold>& m, bool graph) {
  const auto found = m->stored() ? find_tree(*m) : graph ? std::nullopt : given_tree(*m);   // a made surface: its given tree, if any
  if (!found) {
    const auto [P, C] = geometry_of(*m, graph);
    if (graph) return std::make_shared<const grid::GraphGrid>(P, C, m->name());
    return std::make_shared<const grid::SurfaceGrid>(P, C, m->name());
  }
  const grid::Tree tree{found->codes, found->record.value("depth", 0), found->record.value("slots", std::int64_t(2))};
  std::weak_ptr<cl::Manifold> weak = m;   // the grid is cached by the manifold: it must not keep it alive
  auto read = [weak, holder = m->holder(), id = m->id(), graph, name = m->name()] {
    auto held = weak.lock();
    if (!held && holder) held = holder->manifold(id);   // let go of by its user (a session holds its grid, not the instance): opened again by its subject
    if (!held) throw std::invalid_argument("'" + name + "' was let go of before its grid read its geometry");
    return geometry_of(*held, graph);
  };
  Json measure = m->property("measure");
  std::shared_ptr<const grid::TreeGrid> g;
  if (graph) {
    if (!measure.is_number() || !found->record.contains("lambda_max")) {   // an older record: what the rows lack comes from the geometry
      const auto [P, C] = geometry_of(*m, graph);
      g = std::make_shared<const grid::GraphGrid>(P, C, m->name(), tree);
    } else {
      g = std::make_shared<const grid::GraphGrid>(tree, measure.get<double>(), found->record["lambda_max"].get<double>(), read, m->name());
    }
  } else if (!measure.is_number()) {
    const auto [P, C] = geometry_of(*m, graph);
    g = std::make_shared<const grid::SurfaceGrid>(P, C, m->name(), tree);
  } else {
    g = std::make_shared<const grid::SurfaceGrid>(tree, measure.get<double>(), read, m->name());
  }
  if (!found->id.empty()) g->noteStoredTree(found->id);
  return g;
}

grid::Grid make(const std::shared_ptr<cl::Manifold>& m, const std::optional<Through>& through) {
  if (const auto made = m->made_by(); made && made->operation == "product") {
    if (made->of.size() != 2) throw std::invalid_argument("'" + m->name() + "' is a product of " + std::to_string(made->of.size()) + " factors: a grid is space x time");
    auto a = grid_of(made->of[0], through).factor, b = grid_of(made->of[1], through).factor;
    if (!a || !b) throw std::invalid_argument("'" + m->name() + "': a factor is itself a product");
    if (a->kind() == grid::FactorGrid::Kind::time && b->kind() != grid::FactorGrid::Kind::time) std::swap(a, b);   // space first
    if (a->kind() == grid::FactorGrid::Kind::time || b->kind() == grid::FactorGrid::Kind::space)
      throw std::invalid_argument("'" + m->name() + "' is not one spatial factor and one time factor");
    return grid::Grid{nullptr, std::make_shared<const grid::ProductGrid>(a, b, m->name())};
  }
  const std::string kind = m->kind().value_or("");
  const Json n = m->property("n_vertices");
  if (kind == "line") {
    const Json spacing = m->property("spacing");
    if (!spacing.is_number() || !n.is_number_integer()) throw std::invalid_argument("'" + m->name() + "' is not an evenly spaced line: no grid by count and spacing");
    const Json origin = m->property("origin"), unit = m->property("unit");
    return grid::Grid{std::make_shared<const grid::LineGrid>(n.get<std::int64_t>(), spacing.get<double>(), origin.is_number() ? origin.get<double>() : 0.0,
                                                             unit.is_string() ? unit.get<std::string>() : std::string(), m->name()),
                      nullptr};
  }
  if (kind == "surface" || kind == "graph") return grid::Grid{tree_grid(m, kind == "graph"), nullptr};
  if (kind == "image" || (kind == "volume" && cl::is_lattice_volume(*m))) {   // a regular lattice: the product of its lines, read from its rows
    const Json dims = m->property("dimensions");
    if (!dims.is_array() || dims.empty()) throw std::invalid_argument("'" + m->name() + "' (" + kind + ") is not a closed-form lattice: no grid by counts and spacings");
    std::vector<std::int64_t> counts;
    std::vector<double> spacings, origins;
    for (const auto& d : dims) { counts.push_back(d["n"].get<std::int64_t>()); spacings.push_back(d["spacing"].get<double>()); origins.push_back(d["origin"].get<double>()); }
    return grid::Grid{std::make_shared<const grid::LatticeGrid>(counts, spacings, origins, m->name()), nullptr};
  }
  if (kind == "points") {
    if (n.is_number_integer() && n.get<std::int64_t>() == 1) return grid::Grid{std::make_shared<const grid::PointGrid>(m->name()), nullptr};
    if (!through || !through->surface)
      throw std::invalid_argument("'" + m->name() + "' (points): points are gridded through a surface (through) unless they are one point");
    const auto s = std::dynamic_pointer_cast<const grid::SurfaceGrid>(grid_of(through->surface).factor);
    if (!s) throw std::invalid_argument("'" + through->surface->name() + "' is not a surface to grid '" + m->name() + "' through");
    return grid::Grid{std::make_shared<const grid::ChannelGrid>(s, through->vertex_channel, n.get<std::int64_t>(), m->name()), nullptr};
  }
  throw std::invalid_argument("'" + m->name() + "' (" + (kind.empty() ? std::string("no kind") : kind) + "): no grid for this kind yet (a line, a surface, points, their products)");
}

}  // namespace

std::string store_tree(const std::shared_ptr<cl::Manifold>& m) {
  if (m && !m->stored()) throw std::invalid_argument("'" + m->name() + "' is a made manifold: its grid is stored with it when it is stored");
  const auto g = std::dynamic_pointer_cast<const grid::TreeGrid>(grid_of(m).factor);
  if (!g) throw std::invalid_argument("'" + (m ? m->name() : std::string()) + "' has no tree: only a surface's or a graph manifold's grid is stored (a line's is its rows)");
  if (const auto id = g->storedTree(); !id.empty()) return id;
  io::task::AddGridRequest rq;
  rq.dataset = m->holder()->dataset_instance()->folder().string();
  rq.subject = m->holder()->name();
  rq.manifold = m->id();
  rq.grid = pipelines::face::stored_grid(*g);
  rq.created_by = "nxr-neuro grid";
  io::task::add_grid(rq);
  g->noteStoredTree(m->id());
  return m->id();
}

namespace {
Json level_json(int level, std::int64_t grid_cells, double size, double scale) { return Json{{"level", level}, {"grid_cells", grid_cells}, {"size", size}, {"scale", scale}}; }
// the levels a mode keeps of a tree's 0 .. depth and the vertex level (as FactorGrid::levels), given each level's mean grid cell size
std::vector<int> mode_levels(int depth, const std::vector<double>& sizes, const grid::GridMode& mode) {
  grid::check(mode);
  if (mode.kind == "uniform") {
    if (mode.grid_cell_vertices < 1) throw std::invalid_argument("the uniform mode needs a grid cell size in vertices (grid_cell_vertices)");
    std::size_t best = 0;
    for (std::size_t i = 1; i < sizes.size(); ++i)
      if (std::abs(std::log(sizes[i] / mode.grid_cell_vertices)) < std::abs(std::log(sizes[best] / mode.grid_cell_vertices))) best = i;
    return {static_cast<int>(best)};
  }
  std::vector<int> out;
  for (int j = depth; j >= 0; j -= grid::dyadicStep(mode)) out.insert(out.begin(), j);
  out.push_back(depth + 1);
  return out;
}
}  // namespace

Json structure_of(const std::shared_ptr<cl::Manifold>& m, const grid::GridMode& mode) {
  if (!m) throw std::invalid_argument("structure_of: no manifold");
  if (const auto made = m->made_by(); made && made->operation == "product") {
    Json factors = Json::array();
    for (const auto& f : made->of) factors.push_back(structure_of(f, mode));
    return Json{{"kind", "product"}, {"factors", factors}};
  }
  const std::string kind = m->kind().value_or("");
  if (kind == "line") {   // closed form: grid_of reads no array for a line
    const auto line = std::dynamic_pointer_cast<const grid::LineGrid>(grid_of(m).factor);
    Json levels = Json::array();
    for (const int k : line->levels(mode)) levels.push_back(level_json(k, line->cells(k), std::ldexp(1.0, k), line->frequency(k)));
    return Json{{"kind", kind}, {"levels", levels}, {"measure", line->duration()}, {"lambda_max", line->lambdaMax()}, {"source", "rows"}};
  }
  if (kind != "surface" && kind != "graph") throw std::invalid_argument("'" + m->name() + "' (" + kind + "): a structure from the rows for a line, a surface, a graph manifold or their products");
  const bool graph = kind == "graph";
  const double n = static_cast<double>(m->property("n_vertices").get<std::int64_t>());
  Json measure = m->property("measure"), record = m->property("grid_record");   // the grid's record from the manifold's row (any copy: a follower's from its description)
  std::vector<std::string> computed;
  std::shared_ptr<const grid::TreeGrid> g;   // only when the rows lack something: the arrays are read then, and `source` says so
  auto full = [&] { if (!g) g = std::dynamic_pointer_cast<const grid::TreeGrid>(grid_of(m).factor); return g; };
  if (!measure.is_number()) { measure = full()->totalMeasure(); computed.push_back("the measure from the positions (the row has no extent)"); }
  std::vector<std::int64_t> occupied;
  int depth = 0;
  if (record.is_object() && record.contains("occupied")) {
    depth = record.value("depth", 0);
    for (const auto& o : record["occupied"]) occupied.push_back(o.get<std::int64_t>());
  } else {
    depth = full()->depth();
    for (int j = 0; j <= depth; ++j) occupied.push_back(full()->occupied(j));
    computed.push_back("the tree from the geometry (no grid stored on the manifold)");
  }
  occupied.push_back(static_cast<std::int64_t>(n));   // the vertex level
  const double A = measure.get<double>();
  auto weyl = [&](double count) { return graph ? std::pow(M_PI * count / A, 2) : 4 * M_PI * count / A; };   // one dimension, or two
  double top = weyl(n);
  if (graph) {   // Gershgorin's bound, kept with the stored tree (it needs the edges)
    if (record.is_object() && record.contains("lambda_max")) top = record["lambda_max"].get<double>();
    else { top = full()->lambdaMax(); computed.push_back("lambda_max from the edges (Gershgorin; no grid stored on the manifold)"); }
  }
  std::vector<double> sizes;
  for (const auto o : occupied) sizes.push_back(n / static_cast<double>(o));
  Json levels = Json::array();
  for (const int j : mode_levels(depth, sizes, mode))
    levels.push_back(level_json(j, occupied[static_cast<std::size_t>(j)], sizes[static_cast<std::size_t>(j)], std::min(weyl(static_cast<double>(occupied[static_cast<std::size_t>(j)])), top)));
  std::string source = "rows";
  if (!computed.empty()) { source = "computed: "; for (std::size_t i = 0; i < computed.size(); ++i) source += (i ? "; " : "") + computed[i]; }
  return Json{{"kind", kind}, {"levels", levels}, {"measure", A}, {"lambda_max", top}, {"source", source}};
}

grid::Grid grid_of(const std::shared_ptr<cl::Manifold>& m, const std::optional<Through>& through) {
  if (!m) throw std::invalid_argument("grid_of: no manifold");
  const std::string key = m->id();
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    for (auto it = cache().begin(); it != cache().end();) it = it->second.of.expired() ? cache().erase(it) : std::next(it);   // the grids of instances let go of
    if (const auto it = cache().find(key); it != cache().end() && it->second.of.lock() == m) return it->second.grid;
  }
  grid::Grid g = make(m, through);   // outside the lock: a surface's pass takes time, and a product asks for its factors
  std::lock_guard<std::mutex> lock(cache_mutex);
  cache()[key] = Cached{m, g};
  return g;
}

// A manifold's filterbank: compute's filterbank_on (nxr/signal/domain_filterbank.h) on the domains its grid's structure states; nothing is designed here.
namespace {
spectral::domainfilterbank::FilterDomain domain_of(const Json& st, const grid::GridMode& mode) {
  spectral::domainfilterbank::FilterDomain d;
  d.kind = st.at("kind").get<std::string>();
  d.mode = mode.kind;
  d.source = st.value("source", std::string("rows"));
  std::vector<std::pair<double, int>> levels;   // (scale, level), ascending by scale
  double nyquist = 0;
  for (const auto& l : st.at("levels")) {
    levels.emplace_back(l.at("scale").get<double>(), l.at("level").get<int>());
    nyquist = l.at("scale").get<double>() * l.at("size").get<double>();   // a line's level k: 1 / (2 2^k dt), 2^k samples a grid cell
  }
  std::sort(levels.begin(), levels.end());
  for (const auto& [scale, level] : levels) { d.scales.push_back(scale); d.levels.push_back(level); }
  if (d.kind == "line") { d.coordinate = "frequency"; d.top = nyquist; d.count = std::llround(st.at("measure").get<double>() * 2 * nyquist); }
  else { d.coordinate = "eigenvalue"; d.top = st.at("lambda_max").get<double>(); }
  return d;
}
}  // namespace

spectral::domainfilterbank::Filterbank filterbank_of(const std::shared_ptr<io::classes::Manifold>& m, const grid::GridMode& mode, std::optional<double> halfWidth) {
  const Json st = structure_of(m, mode);
  std::vector<spectral::domainfilterbank::FilterDomain> domains;
  if (st.at("kind") == "product") for (const auto& f : st.at("factors")) domains.push_back(domain_of(f, mode));
  else domains.push_back(domain_of(st, mode));
  return spectral::domainfilterbank::filterbank_on(domains, halfWidth);
}

}  // namespace nxr::session
