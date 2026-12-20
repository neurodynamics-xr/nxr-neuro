// nxr::geometry::volume_field_lines: the lines of a vector field on a tetrahedral volume (volume_field_lines.h).
#include "nxr/exterior_calculus/volume_field_lines.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "nxr/core/parallel.h"

namespace nxr::geometry::volume_field_lines {

namespace {
constexpr double kPi = 3.14159265358979323846;
double norm3(const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
}  // namespace

Interpolation interpolationOf(const std::string& name) {
  if (name == "cell") return Interpolation::cell;
  if (name == "vertex") return Interpolation::vertex;
  throw std::invalid_argument("interpolation is cell or vertex, not " + name);
}
const char* interpolationName(Interpolation interpolation) { return interpolation == Interpolation::cell ? "cell" : "vertex"; }

CellVectorField::CellVectorField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, std::vector<double> vectors, Interpolation interpolation)
    : tetrahedra_(tetrahedra), interpolation_(interpolation), cell_(std::move(vectors)), locator_(positions, tetrahedra) {
  const std::size_t M = tetrahedra.size() / 4;
  if (cell_.size() != 3 * M) throw std::invalid_argument("CellVectorField: a vector [m x 3], one a tetrahedron");
  if (interpolation == Interpolation::vertex) {   // the volume-weighted mean of the vectors of the tetrahedra around a vertex (those with a vector only)
    const std::size_t n = positions.size() / 3;
    vertex_.assign(3 * n, 0.0);
    std::vector<double> volume(n, 0.0);
    for (std::size_t t = 0; t < M; ++t) {
      if (cell_[3 * t] == 0 && cell_[3 * t + 1] == 0 && cell_[3 * t + 2] == 0) continue;
      const double* x[4];
      for (int r = 0; r < 4; ++r) x[r] = &positions[3 * static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)])];
      double e[3][3];
      for (int c = 0; c < 3; ++c)
        for (int a = 0; a < 3; ++a) e[c][a] = x[c + 1][a] - x[0][a];
      const double det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
      const double v = std::abs(det) / 6;
      for (int r = 0; r < 4; ++r) {
        const auto vertex = static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)]);
        volume[vertex] += v;
        for (int a = 0; a < 3; ++a) vertex_[3 * vertex + static_cast<std::size_t>(a)] += v * cell_[3 * t + static_cast<std::size_t>(a)];
      }
    }
    for (std::size_t v = 0; v < n; ++v)
      if (volume[v] > 0)
        for (int a = 0; a < 3; ++a) vertex_[3 * v + static_cast<std::size_t>(a)] /= volume[v];
  }
}

void CellVectorField::read(const std::vector<double>& points, std::vector<double>& vectors, std::vector<std::uint8_t>& defined) const {
  const std::size_t P = points.size() / 3;
  vectors.assign(3 * P, 0.0);
  defined.assign(P, 0);
  core::forRanges(static_cast<std::int64_t>(P), core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t q = begin; q < end; ++q) {
      const auto k = static_cast<std::size_t>(q);
      const volume_conduction::Locator::Found f = locator_.locate({points[3 * k], points[3 * k + 1], points[3 * k + 2]});
      if (f.tetrahedron < 0 || f.distance > 1e-9) continue;
      const auto t = static_cast<std::size_t>(f.tetrahedron);
      double v[3];
      for (int a = 0; a < 3; ++a) {
        if (interpolation_ == Interpolation::cell) {
          v[a] = cell_[3 * t + static_cast<std::size_t>(a)];
        } else {
          v[a] = 0;
          for (int r = 0; r < 4; ++r) v[a] += f.barycentric[static_cast<std::size_t>(r)] * vertex_[3 * static_cast<std::size_t>(tetrahedra_[4 * t + static_cast<std::size_t>(r)]) + static_cast<std::size_t>(a)];
        }
      }
      if (!(norm3(v) > 0)) continue;
      for (int a = 0; a < 3; ++a) vectors[3 * k + static_cast<std::size_t>(a)] = v[a];
      defined[k] = 1;
    }
  });
}

namespace {
// one way from each seed of `which`: the points after the seed, their magnitudes, whether the way closed, and the seed's own magnitude
struct Way {
  std::vector<double> points, magnitude;
  bool closed = false;
};

void walk(const Reader& field, const std::vector<double>& seeds, const std::vector<std::int64_t>& which, double sign, const TraceOptions& o, std::vector<Way>& ways,
          std::vector<double>& seedMagnitude) {
  const std::size_t W = which.size();
  ways.assign(W, Way{});
  std::vector<double> at(3 * W), arc(W, 0.0);
  for (std::size_t w = 0; w < W; ++w)
    for (int a = 0; a < 3; ++a) at[3 * w + static_cast<std::size_t>(a)] = seeds[3 * static_cast<std::size_t>(which[w]) + static_cast<std::size_t>(a)];
  std::vector<std::size_t> active(W);
  for (std::size_t w = 0; w < W; ++w) active[w] = w;
  const auto steps = static_cast<std::int64_t>(std::ceil(o.maxLength / o.step));
  const double h = o.step;
  std::vector<double> points, vectors, k1, k2, k3, k4, tangent;
  std::vector<std::uint8_t> defined;
  // the unit tangent (times `sign`) at `points`; where the field is undefined the tangent is `fallback` (empty: the point is marked, tangent 0)
  auto tangents = [&](const std::vector<double>& where, std::vector<double>& out, std::vector<double>* magnitude, std::vector<std::uint8_t>& ok, const std::vector<double>* fallback) {
    field(where, vectors, defined);
    const std::size_t n = where.size() / 3;
    if (vectors.size() != 3 * n || defined.size() != n) throw std::invalid_argument("trace: the field's reader returned arrays of the wrong sizes");
    out.assign(3 * n, 0.0);
    ok.assign(n, 0);
    if (magnitude) magnitude->assign(n, 0.0);
    for (std::size_t q = 0; q < n; ++q) {
      const double m = norm3(&vectors[3 * q]);
      if (defined[q] && m > 0 && std::isfinite(m)) {
        ok[q] = 1;
        for (int a = 0; a < 3; ++a) out[3 * q + static_cast<std::size_t>(a)] = sign * vectors[3 * q + static_cast<std::size_t>(a)] / m;
        if (magnitude) (*magnitude)[q] = m;
      } else if (fallback) {
        for (int a = 0; a < 3; ++a) out[3 * q + static_cast<std::size_t>(a)] = (*fallback)[3 * q + static_cast<std::size_t>(a)];
      }
    }
  };
  std::vector<std::uint8_t> ok;
  std::vector<double> magnitude;
  for (std::int64_t it = 0; it <= steps && !active.empty(); ++it) {
    const std::size_t n = active.size();
    points.resize(3 * n);
    for (std::size_t i = 0; i < n; ++i)
      for (int a = 0; a < 3; ++a) points[3 * i + static_cast<std::size_t>(a)] = at[3 * active[i] + static_cast<std::size_t>(a)];
    tangents(points, k1, &magnitude, ok, nullptr);   // stage 1, also the magnitude of the point the way has reached
    std::vector<std::size_t> running;
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t w = active[i];
      if (!ok[i]) {   // the field is undefined or 0 here: the way ended; the point it was just given (outside) is dropped
        if (it > 0) { ways[w].points.resize(ways[w].points.size() - 3); ways[w].magnitude.pop_back(); }
        continue;
      }
      if (it == 0) seedMagnitude[w] = magnitude[i];
      else ways[w].magnitude.back() = magnitude[i];
      if (it < steps) running.push_back(i);   // at the last round only the magnitudes are read
    }
    if (it == steps) break;
    const std::size_t r = running.size();
    std::vector<double> p1(3 * r), g1(3 * r), g2, g3, g4, shifted(3 * r);
    for (std::size_t j = 0; j < r; ++j)
      for (int a = 0; a < 3; ++a) { p1[3 * j + static_cast<std::size_t>(a)] = points[3 * running[j] + static_cast<std::size_t>(a)]; g1[3 * j + static_cast<std::size_t>(a)] = k1[3 * running[j] + static_cast<std::size_t>(a)]; }
    for (std::size_t q = 0; q < 3 * r; ++q) shifted[q] = p1[q] + 0.5 * h * g1[q];
    tangents(shifted, g2, nullptr, ok, &g1);
    for (std::size_t q = 0; q < 3 * r; ++q) shifted[q] = p1[q] + 0.5 * h * g2[q];
    tangents(shifted, g3, nullptr, ok, &g1);
    for (std::size_t q = 0; q < 3 * r; ++q) shifted[q] = p1[q] + h * g3[q];
    tangents(shifted, g4, nullptr, ok, &g1);
    std::vector<std::size_t> next;
    for (std::size_t j = 0; j < r; ++j) {
      const std::size_t w = active[running[j]];
      double x[3];
      for (int a = 0; a < 3; ++a) {
        const auto s = 3 * j + static_cast<std::size_t>(a);
        x[a] = p1[s] + h / 6 * (g1[s] + 2 * g2[s] + 2 * g3[s] + g4[s]);
      }
      arc[w] += h;
      const double* seed = &seeds[3 * static_cast<std::size_t>(which[w])];
      const double back[3] = {x[0] - seed[0], x[1] - seed[1], x[2] - seed[2]};
      if (o.closing && sign > 0 && arc[w] >= 3 * h && norm3(back) < h) {   // back at the seed: the loop is closed on it
        ways[w].points.insert(ways[w].points.end(), seed, seed + 3);
        ways[w].magnitude.push_back(seedMagnitude[w]);
        ways[w].closed = true;
        continue;
      }
      ways[w].points.insert(ways[w].points.end(), x, x + 3);
      ways[w].magnitude.push_back(0.0);   // read at the next round
      for (int a = 0; a < 3; ++a) at[3 * w + static_cast<std::size_t>(a)] = x[a];
      next.push_back(w);
    }
    active = std::move(next);
  }
}
}  // namespace

Lines trace(const Reader& field, const std::vector<double>& seeds, const TraceOptions& o) {
  if (!(o.step > 0) || !(o.maxLength > 0)) throw std::invalid_argument("trace: the step and the length are above 0");
  if (seeds.size() % 3 != 0) throw std::invalid_argument("trace: the seeds are [S x 3]");
  const std::size_t S = seeds.size() / 3;
  std::vector<std::int64_t> every(S);
  for (std::size_t s = 0; s < S; ++s) every[s] = static_cast<std::int64_t>(s);
  std::vector<Way> forward, backward;
  std::vector<double> seedMagnitude(S, 0.0);
  walk(field, seeds, every, 1.0, o, forward, seedMagnitude);
  std::vector<std::int64_t> open;   // the seeds whose forward way did not close: the backward way is traced from them
  for (std::size_t s = 0; s < S; ++s)
    if (!forward[s].closed) open.push_back(static_cast<std::int64_t>(s));
  std::vector<Way> back;
  {
    std::vector<double> magnitudes(open.size(), 0.0);
    TraceOptions o2 = o;
    o2.closing = false;
    walk(field, seeds, open, -1.0, o2, back, magnitudes);
  }
  backward.assign(S, Way{});
  for (std::size_t j = 0; j < open.size(); ++j) backward[static_cast<std::size_t>(open[j])] = std::move(back[j]);
  Lines out;
  out.length.assign(S, 0.0);
  out.closed.assign(S, 0);
  for (std::size_t s = 0; s < S; ++s) {
    const std::size_t nb = backward[s].points.size() / 3, nf = forward[s].points.size() / 3;
    const std::size_t first = out.positions.size() / 3;
    for (std::size_t k = nb; k-- > 0;) {   // the backward way's farthest point first
      out.positions.insert(out.positions.end(), backward[s].points.begin() + static_cast<std::ptrdiff_t>(3 * k), backward[s].points.begin() + static_cast<std::ptrdiff_t>(3 * k + 3));
      out.magnitude.push_back(backward[s].magnitude[k]);
    }
    out.positions.insert(out.positions.end(), seeds.begin() + static_cast<std::ptrdiff_t>(3 * s), seeds.begin() + static_cast<std::ptrdiff_t>(3 * s + 3));
    out.magnitude.push_back(seedMagnitude[s]);
    out.positions.insert(out.positions.end(), forward[s].points.begin(), forward[s].points.end());
    out.magnitude.insert(out.magnitude.end(), forward[s].magnitude.begin(), forward[s].magnitude.end());
    const std::size_t count = nb + 1 + nf;
    out.line.insert(out.line.end(), count, static_cast<std::int32_t>(s));
    out.closed[s] = forward[s].closed ? 1 : 0;
    for (std::size_t k = 1; k < count; ++k) {
      const double* a = &out.positions[3 * (first + k - 1)];
      const double* b = &out.positions[3 * (first + k)];
      const double d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
      out.length[s] += norm3(d);
    }
  }
  return out;
}

Seeds sphereSeeds(const Reader& field, const std::array<double, 3>& centre, double radius, std::int64_t count, std::int64_t candidates) {
  if (!(radius > 0) || count < 1 || candidates < count) throw std::invalid_argument("sphereSeeds: a radius above 0, a count of at least 1, and at least as many candidates");
  const auto N = static_cast<std::size_t>(candidates);
  std::vector<double> points(3 * N), normals(3 * N);
  for (std::size_t i = 0; i < N; ++i) {   // the Fibonacci spiral: equal areas
    const double z = 1 - 2 * (static_cast<double>(i) + 0.5) / static_cast<double>(N), r = std::sqrt(1 - z * z), phi = static_cast<double>(i) * kPi * (3 - std::sqrt(5.0));
    const double n[3] = {r * std::cos(phi), r * std::sin(phi), z};
    for (int a = 0; a < 3; ++a) { normals[3 * i + static_cast<std::size_t>(a)] = n[a]; points[3 * i + static_cast<std::size_t>(a)] = centre[static_cast<std::size_t>(a)] + radius * n[a]; }
  }
  std::vector<double> vectors;
  std::vector<std::uint8_t> defined;
  field(points, vectors, defined);
  if (vectors.size() != 3 * N || defined.size() != N) throw std::invalid_argument("sphereSeeds: the field's reader returned arrays of the wrong sizes");
  std::vector<double> weight(N, 0.0), cumulative(N, 0.0);
  double total = 0;
  for (std::size_t i = 0; i < N; ++i) {
    if (defined[i]) weight[i] = std::max(0.0, vectors[3 * i] * normals[3 * i] + vectors[3 * i + 1] * normals[3 * i + 1] + vectors[3 * i + 2] * normals[3 * i + 2]);
    total += weight[i];
    cumulative[i] = total;
  }
  if (!(total > 0)) throw std::invalid_argument("sphereSeeds: the field does not leave the sphere (it lies outside the field, or the field is 0 on it)");
  Seeds out;
  std::int64_t previous = -1;
  for (std::int64_t j = 0; j < count; ++j) {
    const double target = (static_cast<double>(j) + 0.5) / static_cast<double>(count) * total;
    const auto i = static_cast<std::int64_t>(std::lower_bound(cumulative.begin(), cumulative.end(), target) - cumulative.begin());
    if (i >= static_cast<std::int64_t>(N) || i == previous) continue;
    previous = i;
    out.positions.insert(out.positions.end(), points.begin() + 3 * i, points.begin() + 3 * i + 3);
    out.weight.push_back(weight[static_cast<std::size_t>(i)]);
  }
  return out;
}

Seeds circleSeeds(const std::array<double, 3>& centre, const std::array<double, 3>& axis, const std::vector<double>& radii, const std::vector<double>& heights, std::int64_t around) {
  const double length = norm3(axis.data());
  if (!(length > 0) || radii.empty() || heights.empty() || around < 1) throw std::invalid_argument("circleSeeds: an axis of length above 0, radii, heights, and at least one point round");
  double u[3] = {axis[0] / length, axis[1] / length, axis[2] / length};
  std::size_t least = 0;   // the unit vector of the axis's least component, crossed with the axis: the first direction of the circle
  for (std::size_t a = 1; a < 3; ++a) if (std::abs(u[a]) < std::abs(u[least])) least = a;
  double unit[3] = {0, 0, 0};
  unit[least] = 1;
  double e1[3] = {u[1] * unit[2] - u[2] * unit[1], u[2] * unit[0] - u[0] * unit[2], u[0] * unit[1] - u[1] * unit[0]};
  const double l1 = norm3(e1);
  for (double& x : e1) x /= l1;
  const double e2[3] = {u[1] * e1[2] - u[2] * e1[1], u[2] * e1[0] - u[0] * e1[2], u[0] * e1[1] - u[1] * e1[0]};
  Seeds out;
  for (const double height : heights)
    for (const double radius : radii)
      for (std::int64_t k = 0; k < around; ++k) {
        const double phi = 2 * kPi * static_cast<double>(k) / static_cast<double>(around);
        for (int a = 0; a < 3; ++a)
          out.positions.push_back(centre[static_cast<std::size_t>(a)] + height * u[a] + radius * (std::cos(phi) * e1[a] + std::sin(phi) * e2[a]));
        out.weight.push_back(0.0);
      }
  return out;
}

}  // namespace nxr::geometry::volume_field_lines
