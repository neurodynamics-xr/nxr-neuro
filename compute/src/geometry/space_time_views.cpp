// The space-time views as array functions (nxr/geometry/space_time_views.h).
#include "nxr/geometry/space_time_views.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <Eigen/Dense>

#include "nxr/geometry/charts.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/surface_arrays.h"

namespace nxr::geometry {

namespace {
using cd = std::complex<double>;
double wrapped(double d) { return d - 2 * M_PI * std::round(d / (2 * M_PI)); }
}  // namespace

PathRestriction restrictToGeodesicPath(const double* positions, int n, const std::int32_t* faces, int faceCount, std::int64_t from, std::int64_t to, double spacing,
                                       const cd* values, bool complexValues, std::int64_t count, double timeSpacing, const std::string& part) {
  const std::string op = "restrict_to_path: ";
  if (from < 0 || from >= n || to < 0 || to >= n) throw std::invalid_argument(op + "`from` and `to` are vertices (0 to " + std::to_string(n - 1) + ")");
  if (from == to) throw std::invalid_argument(op + "`from` and `to` are the same vertex: a path has two ends");
  if (complexValues && part != "real" && part != "imag" && part != "abs" && part != "phase") throw std::invalid_argument(op + "`part` of a complex field is real, imag, abs or phase (it has no default)");
  if (!complexValues && part != "values") throw std::invalid_argument(op + "`part` is for a complex field; a real field is read as it is");
  if (!(spacing > 0)) throw std::invalid_argument(op + "`spacing` is above 0 (the positions' unit)");
  IntrinsicOptions options;
  options.intrinsic = false;
  const SurfaceArrays arrays = surfaceArrays(positions, n, faces, faceCount, options);
  const query::GeodesicPath path = query::tracePathSurface(arrays, static_cast<int>(from), static_cast<int>(to));
  const std::int64_t M = path.positions.rows();
  if (M < 2) throw std::invalid_argument(op + "the path has fewer than two points");
  std::vector<double> along_path(static_cast<std::size_t>(M), 0.0);
  for (std::int64_t i = 1; i < M; ++i) along_path[static_cast<std::size_t>(i)] = along_path[static_cast<std::size_t>(i - 1)] + (path.positions.row(i) - path.positions.row(i - 1)).norm();
  const std::int64_t N = static_cast<std::int64_t>(std::floor(along_path.back() / spacing + 1e-9)) + 1;
  if (N < 2) throw std::invalid_argument(op + "the path is shorter than `spacing`");
  PathRestriction out;
  out.arclength.resize(static_cast<std::size_t>(N));
  out.positions.resize(static_cast<std::size_t>(3 * N));
  std::vector<std::int64_t> segment(static_cast<std::size_t>(N));
  std::vector<double> fraction(static_cast<std::size_t>(N));
  for (std::int64_t k = 0, m = 0; k < N; ++k) {   // consecutive points of the path lie in one face, so the value between two of them is the linear read of both
    const double s = std::min(k * spacing, along_path.back());
    while (m + 2 < M && along_path[static_cast<std::size_t>(m + 1)] < s) ++m;
    const double length = along_path[static_cast<std::size_t>(m + 1)] - along_path[static_cast<std::size_t>(m)];
    const double u = length > 0 ? std::clamp((s - along_path[static_cast<std::size_t>(m)]) / length, 0.0, 1.0) : 0.0;
    segment[static_cast<std::size_t>(k)] = m;
    fraction[static_cast<std::size_t>(k)] = u;
    out.arclength[static_cast<std::size_t>(k)] = s;
    for (int c = 0; c < 3; ++c) out.positions[static_cast<std::size_t>(3 * k + c)] = (1 - u) * path.positions(m, c) + u * path.positions(m + 1, c);
  }
  std::vector<cd> read(static_cast<std::size_t>(N * count));
  std::vector<cd> at_path(static_cast<std::size_t>(M));
  for (std::int64_t t = 0; t < count; ++t) {   // a time column at a time: only the surface's n values are read at once
    const cd* slab = values + n * t;
    for (std::int64_t i = 0; i < M; ++i) {
      cd v = 0;
      for (int c = 0; c < 3; ++c) v += path.weights(i, c) * slab[static_cast<std::size_t>(path.vertices(i, c))];
      at_path[static_cast<std::size_t>(i)] = v;
    }
    for (std::int64_t k = 0; k < N; ++k) {
      const auto m = static_cast<std::size_t>(segment[static_cast<std::size_t>(k)]);
      read[static_cast<std::size_t>(k + N * t)] = (1 - fraction[static_cast<std::size_t>(k)]) * at_path[m] + fraction[static_cast<std::size_t>(k)] * at_path[m + 1];
    }
  }
  out.shown.resize(read.size());
  std::vector<double> weight(read.size(), 1.0);
  for (std::size_t k = 0; k < read.size(); ++k) {
    if (!complexValues || part == "real") out.shown[k] = read[k].real();
    else if (part == "imag") out.shown[k] = read[k].imag();
    else if (part == "abs") out.shown[k] = std::abs(read[k]);
    else { out.shown[k] = std::arg(read[k]); weight[k] = std::norm(read[k]); }
  }
  const bool phase = complexValues && part == "phase";
  double st = 0, ss = 0;
  for (std::int64_t t = 0; t + 1 < count; ++t)
    for (std::int64_t i = 0; i + 1 < N; ++i) {
      const double ds = out.arclength[static_cast<std::size_t>(i + 1)] - out.arclength[static_cast<std::size_t>(i)];
      if (!(ds > 0)) continue;
      const auto at = [&](std::int64_t p, std::int64_t q) { return out.shown[static_cast<std::size_t>(p + N * q)]; };
      const auto diff = [&](double hi, double lo) { return phase ? wrapped(hi - lo) : hi - lo; };
      const double fs = 0.5 * (diff(at(i + 1, t), at(i, t)) + diff(at(i + 1, t + 1), at(i, t + 1))) / ds;
      const double ft = 0.5 * (diff(at(i, t + 1), at(i, t)) + diff(at(i + 1, t + 1), at(i + 1, t))) / timeSpacing;
      const double w = 0.25 * (weight[static_cast<std::size_t>(i + N * t)] + weight[static_cast<std::size_t>(i + 1 + N * t)] + weight[static_cast<std::size_t>(i + N * (t + 1))] +
                               weight[static_cast<std::size_t>(i + 1 + N * (t + 1))]);
      st += w * ft * fs;
      ss += w * fs * fs;
    }
  if (!(ss > 0)) throw std::invalid_argument(op + "the field does not vary along the path: it has no speed");
  out.speed = -st / ss;
  return out;
}

std::vector<double> logMapChart(const double* P, int n, const std::int32_t* faces, int faceCount, std::int64_t centre, bool intrinsic) {
  if (centre < 0 || centre >= n) throw std::invalid_argument("log_map: `centre` is a vertex (0 to " + std::to_string(n - 1) + ")");
  IntrinsicOptions options;
  options.intrinsic = intrinsic;
  const ChartKit kit(P, n, faces, faceCount, options);
  const LogMap polar = logMap(kit, static_cast<int>(centre));
  std::vector<double> out(static_cast<std::size_t>(2 * n));
  for (int v = 0; v < n; ++v) {
    out[static_cast<std::size_t>(2 * v)] = polar.r[v] * std::cos(polar.theta[v]);
    out[static_cast<std::size_t>(2 * v + 1)] = polar.r[v] * std::sin(polar.theta[v]);
  }
  return out;
}

}  // namespace nxr::geometry
