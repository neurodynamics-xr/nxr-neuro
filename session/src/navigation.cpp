// nxr::session — navigation on a manifold (nxr/session/navigation.h)
#include "nxr/session/navigation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/geometry/transport.h"

namespace nxr::session {

namespace {
constexpr double kPi = 3.14159265358979323846;
}

const char* name_of(Preset p) {
  switch (p) {
    case Preset::screen: return "screen";
    case Preset::anatomical: return "anatomical";
    case Preset::geodesic: return "geodesic";
    case Preset::field: return "field";
  }
  return "screen";
}
Preset preset_named(const std::string& name) {
  for (const Preset p : {Preset::screen, Preset::anatomical, Preset::geodesic, Preset::field})
    if (name == name_of(p)) return p;
  throw std::invalid_argument("a navigation preset is screen, anatomical, geodesic or field, not '" + name + "'");
}

double wrapped(double a) {
  a = std::fmod(a + kPi, 2 * kPi);
  if (a <= 0) a += 2 * kPi;
  return a - kPi;
}

double next_direction(const std::vector<double>& angles, double heading, int sense) {
  double best = std::numeric_limits<double>::infinity(), to = heading;
  for (const double a : angles) {
    double d = std::fmod((sense > 0 ? a - heading : heading - a) + 4 * kPi, 2 * kPi);
    if (d < 1e-9) d += 2 * kPi;   // the direction the heading is on already: the next one is a full turn away
    if (d < best) { best = d; to = a; }
  }
  return wrapped(to);
}

SurfaceNavigation::SurfaceNavigation(const std::vector<double>& positions, const std::vector<std::int32_t>& faces) : positions_(positions), faces_(faces) {
  const int nV = static_cast<int>(positions.size() / 3), nF = static_cast<int>(faces.size() / 3);
  if (nV == 0 || positions.size() % 3 || nF == 0 || faces.size() % 3) throw std::invalid_argument("a surface's navigation needs positions [V x 3] and faces [F x 3]");
  const geometry::SurfaceArrays arrays = geometry::surfaceArrays(positions.data(), nV, faces.data(), nF, geometry::intrinsicOptions(false));
  {
    geometry::IntrinsicSurface surface(arrays);
    const geometry::TangentBasis b = surface.tangentBasis();
    e1_ = b.e1;
    e2_ = b.e2;
    n_ = b.n;
  }
  const geometry::MeshTopology t = geometry::meshTopology(arrays);
  auto interior = [&](long h) { return h >= 0 && t.heIsInterior[static_cast<std::size_t>(h)] != 0; };
  auto head = [&](long h) { return static_cast<std::int64_t>(t.heVertex[static_cast<std::size_t>(t.heTwin[static_cast<std::size_t>(h)])]); };
  auto next = [&](long h) { return t.heNext[static_cast<std::size_t>(h)]; };
  auto twin = [&](long h) { return t.heTwin[static_cast<std::size_t>(h)]; };
  ring_.assign(static_cast<std::size_t>(nV), {});
  boundary_.assign(static_cast<std::size_t>(nV), 0);
  for (int v = 0; v < nV; ++v) {
    long h = t.vertexHalfedge[static_cast<std::size_t>(v)];
    if (h < 0) continue;                       // a vertex in no face
    if (!interior(h)) h = next(twin(h));       // an outgoing half-edge in a face
    // clockwise to the first outgoing half-edge (a boundary vertex: the one after the boundary; a closed ring: any)
    const long start = h;
    bool closed = false;
    for (;;) {
      const long in = twin(h);
      if (!interior(in)) break;
      const long previous = next(in);
      if (previous == start) { closed = true; break; }
      h = previous;
    }
    // counter-clockwise: twin(next(next(h))) is the next outgoing half-edge in a triangle
    const long first = h;
    auto& r = ring_[static_cast<std::size_t>(v)];
    for (;;) {
      r.push_back(head(h));
      const long out = twin(next(next(h)));
      if (!interior(out)) { r.push_back(head(out)); break; }
      if (out == first) break;
      h = out;
    }
    boundary_[static_cast<std::size_t>(v)] = closed ? 0 : 1;
  }
}

const std::vector<std::int64_t>& SurfaceNavigation::ring(std::int64_t v) const { return ring_.at(static_cast<std::size_t>(v)); }
Eigen::Vector3d SurfaceNavigation::position(std::int64_t v) const { return Eigen::Vector3d(positions_[3 * v], positions_[3 * v + 1], positions_[3 * v + 2]); }
Eigen::Vector3d SurfaceNavigation::normal(std::int64_t v) const { return Eigen::Vector3d(n_[3 * v], n_[3 * v + 1], n_[3 * v + 2]); }
Eigen::Vector3d SurfaceNavigation::e1(std::int64_t v) const { return Eigen::Vector3d(e1_[3 * v], e1_[3 * v + 1], e1_[3 * v + 2]); }
Eigen::Vector3d SurfaceNavigation::e2(std::int64_t v) const { return Eigen::Vector3d(e2_[3 * v], e2_[3 * v + 1], e2_[3 * v + 2]); }

double SurfaceNavigation::angle(std::int64_t v, const Eigen::Vector3d& d) const {
  const double x = d.dot(e1(v)), y = d.dot(e2(v));
  if (!(std::hypot(x, y) > 1e-12 * d.norm())) return std::numeric_limits<double>::quiet_NaN();
  return std::atan2(y, x);
}
Eigen::Vector3d SurfaceNavigation::direction(std::int64_t v, double a) const { return std::cos(a) * e1(v) + std::sin(a) * e2(v); }

std::vector<double> SurfaceNavigation::ring_angles(std::int64_t v) const {
  std::vector<double> out;
  for (const auto w : ring(v)) out.push_back(angle(v, position(w) - position(v)));
  return out;
}

std::int64_t SurfaceNavigation::along(std::int64_t v, double heading) const {
  const auto& r = ring(v);
  const auto angles = ring_angles(v);
  std::int64_t best = -1;
  double off = kAhead - 1e-9;   // a neighbour square to the heading is not ahead
  for (std::size_t k = 0; k < r.size(); ++k) {
    const double d = std::abs(wrapped(angles[k] - heading));
    if (d < off) { off = d; best = r[k]; }
  }
  return best;
}

double SurfaceNavigation::carried(std::int64_t from, std::int64_t to, double heading) const {
  if (from == to) return heading;
  Eigen::MatrixXd normals(2, 3);
  normals.row(0) = normal(to).transpose();
  normals.row(1) = normal(from).transpose();
  geometry::Edges edge(1, 2);
  edge << 0, 1;   // R_01 takes n_1 (from) to n_0 (to)
  const Eigen::Matrix3d R = geometry::leviCivita(normals, edge)[0];
  return angle(to, R * direction(from, heading));
}

const geometry::Anatomical& SurfaceNavigation::anatomical() const {
  if (!anatomical_) {
    const int nV = static_cast<int>(vertices()), nF = static_cast<int>(faces_.size() / 3);
    geometry::Mat3 N(nV, 3);
    for (int v = 0; v < nV; ++v) N.row(v) = normal(v).transpose();
    geometry::AnatomicalOptions o;
    // the second axis needs a side; with one piece there is none to compare, and only the anterior axis is read here
    const std::vector<int> piece = geometry::pieces(faces_.data(), nF, nV);
    o.side = !piece.empty() && *std::max_element(piece.begin(), piece.end()) > 0 ? geometry::Side::Auto : geometry::Side::Left;
    anatomical_ = std::make_shared<geometry::Anatomical>(geometry::anatomicalProjection(positions_.data(), nV, faces_.data(), nF, N, o));
  }
  return *anatomical_;
}

Forward screen_forward(const SurfaceNavigation& nav, const ScreenDirections& screen, double threshold) {
  const Eigen::Vector3d up = screen.up.normalized();
  return [&nav, up, threshold](std::int64_t v) -> std::optional<Eigen::Vector3d> {
    const Eigen::Vector3d n = nav.normal(v), t = up - up.dot(n) * n;
    if (!(t.norm() >= threshold)) return std::nullopt;
    return t;
  };
}
Forward anatomical_forward(const SurfaceNavigation& nav) {
  return [&nav](std::int64_t v) -> std::optional<Eigen::Vector3d> {
    const auto& a = nav.anatomical();
    if (!a.reliable[static_cast<std::size_t>(v)]) return std::nullopt;
    return Eigen::Vector3d(a.anterior.row(v).transpose());
  };
}
Forward field_forward(const SurfaceNavigation& nav, std::shared_ptr<const std::vector<double>> field, double threshold) {
  return [&nav, field, threshold](std::int64_t v) -> std::optional<Eigen::Vector3d> {
    const Eigen::Vector3d f((*field)[3 * v], (*field)[3 * v + 1], (*field)[3 * v + 2]), n = nav.normal(v), t = f - f.dot(n) * n;
    if (!(t.norm() >= threshold) || !t.allFinite()) return std::nullopt;
    return t;
  };
}

Carried carry(const SurfaceNavigation& nav, std::int64_t from, std::int64_t to, double heading, const Forward& forward, const std::string& preset) {
  if (!forward) return Carried{nav.carried(from, to, heading), ""};
  const auto a = forward(from), b = forward(to);
  if (a && b) {
    const double relative = heading - nav.angle(from, *a);   // the heading's angle to the preset's direction, kept
    return Carried{wrapped(nav.angle(to, *b) + relative), ""};
  }
  const std::int64_t where = a ? to : from;
  return Carried{nav.carried(from, to, heading), "the " + preset + " preset is undefined at vertex " + std::to_string(where) + ": the heading was carried by the geodesic rule"};
}

Carried heading_at(const SurfaceNavigation& nav, std::int64_t v, const Forward& forward, const std::string& preset, double fallback) {
  if (!forward) return Carried{fallback, ""};
  if (const auto f = forward(v)) return Carried{nav.angle(v, *f), ""};
  return Carried{fallback, "the " + preset + " preset is undefined at vertex " + std::to_string(v) + ": the heading was kept"};
}

std::vector<double> neighbour_angles(const SurfaceNavigation& nav, const grid::TreeGrid& grid, int level, std::int64_t cell, std::int64_t anchor) {
  std::vector<double> out;
  for (const auto nb : grid.neighbours(level, cell)) {
    const auto c = grid.centre(level, nb);
    if (c < 0 || c == anchor) continue;
    const double a = nav.angle(anchor, nav.position(c) - nav.position(anchor));
    if (std::isfinite(a)) out.push_back(a);
  }
  return out;
}

std::optional<GridStep> step_at_level(const SurfaceNavigation& nav, const grid::TreeGrid& grid, int level, std::int64_t cell, std::int64_t anchor, double heading,
                                      int sense, const Forward& forward, const std::string& preset) {
  const std::int64_t centre = grid.centre(level, cell);
  Carried at{heading, ""};
  if (centre != anchor) at = carry(nav, anchor, centre, heading, forward, preset);
  const double want = at.heading + (sense < 0 ? kPi : 0.0);
  GridStep best;
  double off = kAhead - 1e-9;   // a neighbour square to the heading is not ahead
  for (const auto nb : grid.neighbours(level, cell)) {
    const auto c = grid.centre(level, nb);
    if (c < 0 || c == centre) continue;
    const double d = std::abs(wrapped(nav.angle(centre, nav.position(c) - nav.position(centre)) - want));
    if (d < off) { off = d; best.cell = nb; best.vertex = c; }
  }
  if (best.cell < 0) return std::nullopt;
  const Carried there = carry(nav, centre, best.vertex, at.heading, forward, preset);
  best.heading = there.heading;
  best.note = !there.note.empty() ? there.note : at.note;
  return best;
}

FieldTrace follow_field(const SurfaceNavigation& nav, std::int64_t v, const std::vector<double>& field, double threshold, int steps, int sense) {
  FieldTrace out;
  std::vector<char> seen(static_cast<std::size_t>(nav.vertices()), 0);
  out.vertices.push_back(v);
  seen[static_cast<std::size_t>(v)] = 1;
  for (int k = 0; k < steps; ++k) {
    const Eigen::Vector3d f(field[3 * v], field[3 * v + 1], field[3 * v + 2]), n = nav.normal(v), t = f - f.dot(n) * n;
    if (!(t.norm() >= threshold) || !t.allFinite()) { out.stopped = "the field vanishes at vertex " + std::to_string(v); return out; }
    const std::int64_t w = nav.along(v, nav.angle(v, t) + (sense < 0 ? kPi : 0.0));
    if (w < 0) { out.stopped = "no neighbour ahead at vertex " + std::to_string(v) + " (a boundary)"; return out; }
    out.vertices.push_back(w);
    if (seen[static_cast<std::size_t>(w)]) { out.stopped = "returned to vertex " + std::to_string(w) + " (a closed curve)"; return out; }
    seen[static_cast<std::size_t>(w)] = 1;
    v = w;
  }
  out.stopped = "after " + std::to_string(steps) + " steps";
  return out;
}

GraphNavigation::GraphNavigation(const grid::GraphGrid& graph) : positions_(graph.positions()) {
  const auto& e = graph.edges();
  const std::size_t nV = positions_.size() / 3;
  neighbours_.assign(nV, {});
  lengths_.assign(nV, {});
  for (std::size_t k = 0; k + 1 < e.size(); k += 2) {
    const auto a = e[k], b = e[k + 1];
    neighbours_[static_cast<std::size_t>(a)].push_back(b);
    neighbours_[static_cast<std::size_t>(b)].push_back(a);
  }
  for (std::size_t v = 0; v < nV; ++v) {
    auto& nb = neighbours_[v];
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    for (const auto w : nb) {
      double l2 = 0;
      for (int c = 0; c < 3; ++c) l2 += std::pow(positions_[3 * w + c] - positions_[3 * v + c], 2);
      lengths_[v].push_back(std::sqrt(l2));
    }
  }
}

const std::vector<std::int64_t>& GraphNavigation::neighbours(std::int64_t v) const { return neighbours_.at(static_cast<std::size_t>(v)); }

std::int64_t GraphNavigation::steepest(std::int64_t v, const std::vector<double>& field, int sense) const {
  const auto& nb = neighbours(v);
  std::int64_t best = -1;
  double rise = 0;
  for (std::size_t k = 0; k < nb.size(); ++k) {
    const double r = sense * (field[static_cast<std::size_t>(nb[k])] - field[static_cast<std::size_t>(v)]) / lengths_[static_cast<std::size_t>(v)][k];
    if (r > rise) { rise = r; best = nb[k]; }
  }
  return best;
}

std::vector<std::int64_t> GraphNavigation::shortest_path(std::int64_t a, std::int64_t b) const {
  // searched before writing: nxr-neuro's Dijkstra sweeps (the grid's graph tree, select's tile ladder) are private to their files
  const std::size_t nV = neighbours_.size();
  std::vector<double> dist(nV, std::numeric_limits<double>::infinity());
  std::vector<std::int64_t> from(nV, -1);
  using Item = std::pair<double, std::int64_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<>> queue;
  dist[static_cast<std::size_t>(a)] = 0;
  queue.push({0, a});
  while (!queue.empty()) {
    const auto [d, v] = queue.top();
    queue.pop();
    if (d > dist[static_cast<std::size_t>(v)]) continue;
    if (v == b) break;
    const auto& nb = neighbours_[static_cast<std::size_t>(v)];
    for (std::size_t k = 0; k < nb.size(); ++k) {
      const double nd = d + lengths_[static_cast<std::size_t>(v)][k];
      if (nd < dist[static_cast<std::size_t>(nb[k])]) { dist[static_cast<std::size_t>(nb[k])] = nd; from[static_cast<std::size_t>(nb[k])] = v; queue.push({nd, nb[k]}); }
    }
  }
  if (!std::isfinite(dist[static_cast<std::size_t>(b)])) return {};
  std::vector<std::int64_t> path;
  for (std::int64_t v = b; v >= 0; v = from[static_cast<std::size_t>(v)]) path.push_back(v);
  std::reverse(path.begin(), path.end());
  return path;
}

}  // namespace nxr::session
