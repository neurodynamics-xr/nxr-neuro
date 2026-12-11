// nxr::session — the grid of a stored manifold (nxr/session/grid_of.h)
#include "nxr/session/grid_of.h"

#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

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
std::string key_of(const cl::Manifold& m, const grid::GridType& t) {
  return m.id() + "|" + std::to_string(t.space_ratio) + t.space_on + "|" + std::to_string(t.time_ratio) + t.time_on;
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

// a surface's positions and faces, read through the pipelines' face (`read manifold`)
std::shared_ptr<const grid::SurfaceGrid> surface_grid(const cl::Manifold& m, const grid::GridType& t) {
  nxr::pipelines::face::ReadNodeRequest rq;
  rq.dataset = m.holder()->dataset_instance()->folder().string();
  rq.subject = m.holder()->name();
  rq.name = m.name();
  const auto r = nxr::pipelines::face::read_manifold(rq);
  const io::task::CommandArray *pos = nullptr, *faces = nullptr;
  for (const auto& a : r.arrays) {
    if (a.name == "positions") pos = &a;
    if (a.name == "cells_2") faces = &a;
  }
  if (!pos || !faces) throw std::invalid_argument("'" + m.name() + "' has no positions and faces to grid");
  return std::make_shared<const grid::SurfaceGrid>(values_of<double>(*pos, "positions"), values_of<std::int32_t>(*faces, "faces"), m.name(), t);
}

grid::Grid make(const std::shared_ptr<cl::Manifold>& m, const grid::GridType& t, const std::optional<Through>& through) {
  if (const auto made = m->made_by(); made && made->operation == "product") {
    if (made->of.size() != 2) throw std::invalid_argument("'" + m->name() + "' is a product of " + std::to_string(made->of.size()) + " factors: a grid is space x time");
    auto a = grid_of(made->of[0], t, through).factor, b = grid_of(made->of[1], t, through).factor;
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
                                                             unit.is_string() ? unit.get<std::string>() : std::string(), m->name(), t),
                      nullptr};
  }
  if (kind == "surface") return grid::Grid{surface_grid(*m, t), nullptr};
  if (kind == "points") {
    if (n.is_number_integer() && n.get<std::int64_t>() == 1) return grid::Grid{std::make_shared<const grid::PointGrid>(m->name()), nullptr};
    if (!through || !through->surface)
      throw std::invalid_argument("'" + m->name() + "' (points): points are gridded through a surface (through) unless they are one point");
    const auto s = std::dynamic_pointer_cast<const grid::SurfaceGrid>(grid_of(through->surface, t).factor);
    if (!s) throw std::invalid_argument("'" + through->surface->name() + "' is not a surface to grid '" + m->name() + "' through");
    return grid::Grid{std::make_shared<const grid::ChannelGrid>(s, through->vertex_channel, n.get<std::int64_t>(), m->name()), nullptr};
  }
  throw std::invalid_argument("'" + m->name() + "' (" + (kind.empty() ? std::string("no kind") : kind) + "): no grid for this kind yet (a line, a surface, points, their products)");
}

}  // namespace

grid::Grid grid_of(const std::shared_ptr<cl::Manifold>& m, const grid::GridType& t, const std::optional<Through>& through) {
  if (!m) throw std::invalid_argument("grid_of: no manifold");
  grid::check(t);
  const std::string key = key_of(*m, t);
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    for (auto it = cache().begin(); it != cache().end();) it = it->second.of.expired() ? cache().erase(it) : std::next(it);   // the grids of instances let go of
    if (const auto it = cache().find(key); it != cache().end() && it->second.of.lock() == m) return it->second.grid;
  }
  grid::Grid g = make(m, t, through);   // outside the lock: a surface's pass takes time, and a product asks for its factors
  std::lock_guard<std::mutex> lock(cache_mutex);
  cache()[key] = Cached{m, g};
  return g;
}

}  // namespace nxr::session
