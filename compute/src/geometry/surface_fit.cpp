#include "nxr/geometry/surface_fit.h"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

#include "nxr/core/parallel.h"
#include "nxr/geometry/frames.h"
#include "nxr/geometry/lattice_fill.h"
#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/geometry/nonuniform_fourier.h"

namespace nxr::geometry::surface_fit {

namespace ls = nxr::geometry::lattice_spectrum;
namespace nu = nxr::geometry::nonuniform_fourier;
using cd = std::complex<double>;

namespace {
constexpr double kPi = 3.14159265358979323846;

[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument("surface fit: " + why); }

// the lattice's frame: unit axes e_a, spacings h_a, translation t; a position p has frame coordinates y_a = e_a . (p - t), the lattice's point j at y = j h
struct Frame {
  std::array<std::array<double, 3>, 3> axis{};
  std::array<double, 3> spacing{}, translation{};
  double orientation = 1;   // the sign of the axes' determinant: faces seen in the frame turn inside out when it is -1
};
Frame frame_of(const std::array<double, 16>& m) {
  Frame f;
  for (int a = 0; a < 3; ++a) {
    const double c[3] = {m[static_cast<std::size_t>(a)], m[static_cast<std::size_t>(4 + a)], m[static_cast<std::size_t>(8 + a)]};
    const double h = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    if (!(h > 0)) refuse("the volume's voxel-to-length transform has an axis of length 0");
    f.spacing[static_cast<std::size_t>(a)] = h;
    for (int r = 0; r < 3; ++r) f.axis[static_cast<std::size_t>(a)][static_cast<std::size_t>(r)] = c[r] / h;
  }
  for (int a = 0; a < 3; ++a)
    for (int b = a + 1; b < 3; ++b) {
      double d = 0;
      for (int r = 0; r < 3; ++r) d += f.axis[static_cast<std::size_t>(a)][static_cast<std::size_t>(r)] * f.axis[static_cast<std::size_t>(b)][static_cast<std::size_t>(r)];
      if (std::abs(d) > 1e-6) refuse("the volume's voxel-to-length transform is not a rotation times spacings (its axes are not orthogonal)");
    }
  const auto& e = f.axis;
  const double det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
  f.orientation = det < 0 ? -1 : 1;
  f.translation = {m[3], m[7], m[11]};
  return f;
}
std::vector<double> to_frame(const Frame& f, const std::vector<double>& p) {
  std::vector<double> y(p.size());
  for (std::size_t v = 0; v < p.size() / 3; ++v)
    for (std::size_t a = 0; a < 3; ++a) {
      double s = 0;
      for (std::size_t r = 0; r < 3; ++r) s += f.axis[a][r] * (p[3 * v + r] - f.translation[r]);
      y[3 * v + a] = s;
    }
  return y;
}
std::vector<double> from_frame(const Frame& f, const std::vector<double>& y) {
  std::vector<double> p(y.size());
  for (std::size_t v = 0; v < y.size() / 3; ++v)
    for (std::size_t r = 0; r < 3; ++r) {
      double s = f.translation[r];
      for (std::size_t a = 0; a < 3; ++a) s += f.axis[a][r] * y[3 * v + a];
      p[3 * v + r] = s;
    }
  return p;
}

// area vectors a face (half the cross product), times the orientation
inline void area_vector(const double* V, const std::int32_t* f, double orientation, double out[3]) {
  const double* a = V + 3 * f[0];
  const double* b = V + 3 * f[1];
  const double* c = V + 3 * f[2];
  const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
  out[0] = 0.5 * orientation * (u[1] * w[2] - u[2] * w[1]);
  out[1] = 0.5 * orientation * (u[2] * w[0] - u[0] * w[2]);
  out[2] = 0.5 * orientation * (u[0] * w[1] - u[1] * w[0]);
}

// the area-weighted unit vertex normals and lumped vertex areas: the shared function (frames.h), the normals turned by the orientation
void normals_areas(const std::vector<double>& V, const std::vector<std::int32_t>& F, double orientation, std::vector<double>& n, std::vector<double>& area) {
  const std::size_t nv = V.size() / 3;
  const Mat3 normals = vertexNormals(V.data(), static_cast<int>(nv), F.data(), static_cast<int>(F.size() / 3), VertexNormalWeight::area, &area);
  n.resize(3 * nv);
  for (std::size_t v = 0; v < nv; ++v)
    for (std::size_t x = 0; x < 3; ++x) n[3 * v + x] = orientation * normals(static_cast<Eigen::Index>(v), static_cast<Eigen::Index>(x));
}

double enclosed_volume(const std::vector<double>& V, const std::vector<std::int32_t>& F, double orientation) {
  double s = 0;
  for (std::size_t f = 0; f < F.size() / 3; ++f) {
    const double* a = &V[3 * static_cast<std::size_t>(F[3 * f])];
    const double* b = &V[3 * static_cast<std::size_t>(F[3 * f + 1])];
    const double* c = &V[3 * static_cast<std::size_t>(F[3 * f + 2])];
    s += a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
  }
  return orientation * s / 6.0;
}

// the surface measure n dA of several surfaces at the triangle rule's points, appended
void append_measure(const std::vector<double>& V, const std::vector<std::int32_t>& F, double orientation, int quadrature, std::vector<double>& points, std::vector<double>& weights) {
  static const double q3[3][3] = {{2. / 3, 1. / 6, 1. / 6}, {1. / 6, 2. / 3, 1. / 6}, {1. / 6, 1. / 6, 2. / 3}};
  static const double q1[1][3] = {{1. / 3, 1. / 3, 1. / 3}};
  const int R = quadrature;
  for (int r = 0; r < R; ++r) {
    const double* bary = R == 3 ? q3[r] : q1[r];
    for (std::size_t f = 0; f < F.size() / 3; ++f) {
      const double* a = &V[3 * static_cast<std::size_t>(F[3 * f])];
      const double* b = &V[3 * static_cast<std::size_t>(F[3 * f + 1])];
      const double* c = &V[3 * static_cast<std::size_t>(F[3 * f + 2])];
      double an[3];
      area_vector(V.data(), F.data() + 3 * f, orientation, an);
      for (int x = 0; x < 3; ++x) {
        points.push_back(bary[0] * a[x] + bary[1] * b[x] + bary[2] * c[x]);
      }
      for (int x = 0; x < 3; ++x) weights.push_back(an[x] / R);
    }
  }
}

// the edges of a surface (each face's three, both ways) and the vertex opposite each
struct Edges {
  std::vector<std::int32_t> I, J, opposite;   // I, J: 6F (the face edges, then reversed); opposite: 3F
  std::size_t vertices = 0;
};
Edges edges_of(const std::vector<std::int32_t>& F, std::size_t nv) {
  Edges e;
  e.vertices = nv;
  const std::size_t nf = F.size() / 3;
  std::vector<std::int32_t> e0(3 * nf), e1(3 * nf);
  e.opposite.resize(3 * nf);
  for (std::size_t f = 0; f < nf; ++f) {
    const std::int32_t a = F[3 * f], b = F[3 * f + 1], c = F[3 * f + 2];
    e0[f] = a; e1[f] = b; e.opposite[f] = c;
    e0[nf + f] = b; e1[nf + f] = c; e.opposite[nf + f] = a;
    e0[2 * nf + f] = c; e1[2 * nf + f] = a; e.opposite[2 * nf + f] = b;
  }
  e.I = e0; e.I.insert(e.I.end(), e1.begin(), e1.end());
  e.J = e1; e.J.insert(e.J.end(), e0.begin(), e0.end());
  return e;
}
// each corner's cot / 2 clamped to [0, cap], for both directions of its edge
std::vector<double> cot_weights(const Edges& e, const std::vector<double>& V, double cap) {
  const std::size_t m = e.opposite.size();
  std::vector<double> w(2 * m);
  for (std::size_t k = 0; k < m; ++k) {
    const double* p = &V[3 * static_cast<std::size_t>(e.opposite[k])];
    const double* x0 = &V[3 * static_cast<std::size_t>(e.I[k])];
    const double* x1 = &V[3 * static_cast<std::size_t>(e.J[k])];
    const double u[3] = {x0[0] - p[0], x0[1] - p[1], x0[2] - p[2]}, v[3] = {x1[0] - p[0], x1[1] - p[1], x1[2] - p[2]};
    const double dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const double cx = u[1] * v[2] - u[2] * v[1], cy = u[2] * v[0] - u[0] * v[2], cz = u[0] * v[1] - u[1] * v[0];
    const double c = dot / std::max(1e-10, std::sqrt(cx * cx + cy * cy + cz * cz));
    w[k] = w[m + k] = std::clamp(0.5 * c, 0.0, cap);
  }
  return w;
}
void laplacian(const Edges& e, const std::vector<double>& w, const std::vector<double>& x, std::vector<double>& y) {
  y.assign(x.size(), 0);
  for (std::size_t k = 0; k < e.I.size(); ++k) {
    const auto i = static_cast<std::size_t>(e.I[k]), j = static_cast<std::size_t>(e.J[k]);
    y[i] += w[k] * (x[i] - x[j]);
  }
}
// (M + tau L) u = M b by conjugate gradients from u = b
std::vector<double> smooth(const Edges& e, const std::vector<double>& w, const std::vector<double>& mass, const std::vector<double>& b, double tau, int iterations) {
  const std::size_t n = b.size();
  std::vector<double> u = b, Lx, r(n), p(n), Ap(n);
  auto apply = [&](const std::vector<double>& x, std::vector<double>& out) {
    laplacian(e, w, x, Lx);
    for (std::size_t i = 0; i < n; ++i) out[i] = mass[i] * x[i] + tau * Lx[i];
  };
  apply(u, Ap);
  double rs = 0;
  for (std::size_t i = 0; i < n; ++i) {
    r[i] = mass[i] * b[i] - Ap[i];
    p[i] = r[i];
    rs += r[i] * r[i];
  }
  for (int it = 0; it < iterations; ++it) {
    apply(p, Ap);
    double pAp = 0;
    for (std::size_t i = 0; i < n; ++i) pAp += p[i] * Ap[i];
    const double alpha = rs / std::max(pAp, 1e-30);
    double rn = 0;
    for (std::size_t i = 0; i < n; ++i) {
      u[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
      rn += r[i] * r[i];
    }
    const double beta = rn / std::max(rs, 1e-30);
    for (std::size_t i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
    rs = rn;
  }
  return u;
}

double legendre(double u, int d) {
  switch (d) {
    case 0: return 1;
    case 1: return u;
    case 2: return 1.5 * u * u - 0.5;
    default: return 2.5 * u * u * u - 1.5 * u;
  }
}

// sums over the voxels in fixed parts (the same order for any thread count)
template <class Body>
std::vector<double> part_sums(std::int64_t n, int size, int threads, Body body) {
  constexpr std::int64_t kPart = 32768;   // voxels a part
  const std::int64_t parts = (n + kPart - 1) / kPart;
  std::vector<double> partial(static_cast<std::size_t>(parts * size), 0.0);
  core::forRanges(parts, threads, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t c = begin; c < end; ++c) body(c * kPart, std::min(n, (c + 1) * kPart), partial.data() + c * size);
  });
  std::vector<double> out(static_cast<std::size_t>(size), 0.0);
  for (std::int64_t c = 0; c < parts; ++c)
    for (int s = 0; s < size; ++s) out[static_cast<std::size_t>(s)] += partial[static_cast<std::size_t>(c * size + s)];
  return out;
}

std::vector<double> solve_ridge(const std::vector<double>& gram_and_rhs, int n, double ridge) {
  Eigen::MatrixXd G(n, n);
  Eigen::VectorXd h(n);
  int at = 0;
  for (int a = 0; a < n; ++a)
    for (int b = a; b < n; ++b) G(a, b) = G(b, a) = gram_and_rhs[static_cast<std::size_t>(at++)];
  for (int a = 0; a < n; ++a) h(a) = gram_and_rhs[static_cast<std::size_t>(at++)];
  G += ridge * Eigen::MatrixXd::Identity(n, n);
  const Eigen::VectorXd x = G.ldlt().solve(h);
  return std::vector<double>(x.data(), x.data() + n);
}

struct Surface {
  std::vector<double> V;       // frame positions
  std::size_t pair = 0;
  bool pial = false;
  bool fitted = true;
};
}  // namespace

void normalsAndAreas(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::vector<double>& normals, std::vector<double>& areas) {
  normals_areas(positions, faces, 1.0, normals, areas);
}

std::vector<double> offsetAlongNormals(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, double offset) {
  std::vector<double> n, area;
  normals_areas(positions, faces, 1.0, n, area);
  std::vector<double> out(positions);
  for (std::size_t k = 0; k < out.size(); ++k) out[k] += offset * n[k];
  return out;
}

namespace {
// the squared distance (length unit squared) from every voxel to the nearest voxel of `on`, over a grid of counts N with spacings h: Felzenszwalb's lower envelope of
// parabolas, one axis at a time (exact for the Euclidean distance; the axes are orthogonal in the lattice's frame)
void squared_distance(std::vector<double>& d, const ls::Counts& N, const std::array<double, 3>& h) {
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::int64_t n = N[axis];
    std::int64_t stride = 1;
    for (std::size_t a = axis + 1; a < 3; ++a) stride *= N[a];
    const std::int64_t outer = N[0] * N[1] * N[2] / n;
    const double step2 = h[axis] * h[axis];
    std::vector<double> f(static_cast<std::size_t>(n)), z(static_cast<std::size_t>(n) + 1);
    std::vector<std::int64_t> v(static_cast<std::size_t>(n));
    for (std::int64_t line = 0; line < outer; ++line) {
      const std::int64_t base = (line / stride) * stride * n + line % stride;
      for (std::int64_t q = 0; q < n; ++q) f[static_cast<std::size_t>(q)] = d[static_cast<std::size_t>(base + q * stride)];
      // the parabolas' lower envelope: v the indices of its pieces, z the pieces' left ends
      std::int64_t k = 0;
      v[0] = 0;
      z[0] = -1e300;
      z[1] = 1e300;
      for (std::int64_t q = 1; q < n; ++q) {
        double crossing;
        for (;;) {
          const std::int64_t p = v[static_cast<std::size_t>(k)];
          crossing = ((f[static_cast<std::size_t>(q)] + step2 * static_cast<double>(q * q)) - (f[static_cast<std::size_t>(p)] + step2 * static_cast<double>(p * p))) /
                     (2 * step2 * static_cast<double>(q - p));
          if (crossing <= z[static_cast<std::size_t>(k)] && k > 0) { --k; continue; }
          break;
        }
        if (crossing <= z[static_cast<std::size_t>(k)]) {   // k == 0 and the new parabola is below the first everywhere: it replaces it
          v[0] = q;
          z[0] = -1e300;
          z[1] = 1e300;
          continue;
        }
        ++k;
        v[static_cast<std::size_t>(k)] = q;
        z[static_cast<std::size_t>(k)] = crossing;
        z[static_cast<std::size_t>(k) + 1] = 1e300;
      }
      k = 0;
      for (std::int64_t q = 0; q < n; ++q) {
        while (z[static_cast<std::size_t>(k) + 1] < static_cast<double>(q)) ++k;
        const std::int64_t p = v[static_cast<std::size_t>(k)];
        d[static_cast<std::size_t>(base + q * stride)] = f[static_cast<std::size_t>(p)] + step2 * static_cast<double>((q - p) * (q - p));
      }
    }
  }
}

// the voxels of `on` grown by `margin` (length unit): every voxel within it of one
std::vector<std::uint8_t> grown(const std::vector<std::uint8_t>& on, const ls::Counts& N, const std::array<double, 3>& h, double margin) {
  if (!(margin > 0)) return on;
  std::vector<double> d(on.size());
  for (std::size_t i = 0; i < on.size(); ++i) d[i] = on[i] ? 0.0 : 1e18;
  squared_distance(d, N, h);
  std::vector<std::uint8_t> out(on.size());
  for (std::size_t i = 0; i < on.size(); ++i) out[i] = d[i] <= margin * margin * (1 + 1e-9) ? 1 : 0;
  return out;
}
}  // namespace

Result fit(const Volume& volume, const std::vector<Pair>& pairs, const std::vector<double>& given_weights, const Options& o) {
  const auto t_start = std::chrono::steady_clock::now();
  const auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };
  for (int a = 0; a < 3; ++a)
    if (volume.counts[static_cast<std::size_t>(a)] < 1) refuse("the volume has no points along axis " + std::to_string(a));
  const std::int64_t volume_voxels = volume.counts[0] * volume.counts[1] * volume.counts[2];
  if (static_cast<std::int64_t>(volume.values.size()) != volume_voxels) refuse("the volume has " + std::to_string(volume.values.size()) + " values for " + std::to_string(volume_voxels) + " points");
  if (!given_weights.empty() && static_cast<std::int64_t>(given_weights.size()) != volume_voxels) refuse("the weights are one a voxel of the volume");
  if (pairs.empty()) refuse("no surfaces to fit");
  if (o.quadrature != 1 && o.quadrature != 3) refuse("the quadrature is 1 (the centroid) or 3 (degree 2) points a face");
  if (o.smoothing_times.empty()) refuse("the smoothing times are a schedule of at least one");
  if (o.bias_degree < 0 || o.bias_degree > 3) refuse("the bias' degree is 0 to 3");
  if (o.iterations < 0) refuse("the iterations are at least 0");
  if (!(o.weights_margin >= 0) || !std::isfinite(o.weights_margin)) refuse("the weights' margin is 0 or more");
  if (!(o.pial_mask_margin >= 0) || !std::isfinite(o.pial_mask_margin)) refuse("the pial mask's margin is 0 or more");
  if (!(o.energy_tolerance >= 0) || !std::isfinite(o.energy_tolerance)) refuse("the energy tolerance is 0 (off) or more");
  for (const auto& p : pairs) {
    if (p.white.size() != p.pial.size() || p.white.size() % 3 != 0) refuse("a pair's white and pial have one vertex each, [n x 3]");
    if (p.faces.size() % 3 != 0) refuse("faces are [f x 3]");
    for (const auto f : p.faces)
      if (f < 0 || static_cast<std::size_t>(f) >= p.white.size() / 3) refuse("a face names a vertex the surface does not have");
  }
  const int threads = o.threads > 0 ? core::resolveThreads(o.threads) : core::processThreads();
  const Frame frame = frame_of(volume.voxel_to_length);
  const double s = frame.orientation;
  const auto& h = frame.spacing;
  const double cell = h[0] * h[1] * h[2];

  // the surfaces in the frame: white then pial of each pair
  std::vector<Surface> surfaces;
  std::vector<Edges> edges;
  for (std::size_t p = 0; p < pairs.size(); ++p) {
    surfaces.push_back({to_frame(frame, pairs[p].white), p, false, o.fit_white});
    surfaces.push_back({to_frame(frame, pairs[p].pial), p, true, o.fit_pial});
    edges.push_back(edges_of(pairs[p].faces, pairs[p].white.size() / 3));
  }

  // the crop
  Result result;
  std::array<double, 3> lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
  for (const auto& S : surfaces)
    for (std::size_t v = 0; v < S.V.size() / 3; ++v)
      for (std::size_t a = 0; a < 3; ++a) {
        lo[a] = std::min(lo[a], S.V[3 * v + a]);
        hi[a] = std::max(hi[a], S.V[3 * v + a]);
      }
  ls::Counts N{};
  std::array<std::int64_t, 3> start{};
  for (std::size_t a = 0; a < 3; ++a) {
    const auto first = static_cast<std::int64_t>(std::floor((lo[a] - o.crop_margin) / h[a]));
    const auto last = static_cast<std::int64_t>(std::ceil((hi[a] + o.crop_margin) / h[a]));
    const std::int64_t m = std::max(1, o.crop_multiple);
    N[a] = m * ((last - first + 1 + m - 1) / m);
    start[a] = first;
  }
  result.crop_counts = N;
  result.crop_start = start;
  const std::int64_t nvox = N[0] * N[1] * N[2];
  std::vector<double> Y(static_cast<std::size_t>(nvox), 0.0), W(static_cast<std::size_t>(nvox), 0.0);
  std::vector<std::uint8_t> inside_volume(static_cast<std::size_t>(nvox), 0);
  for (std::int64_t i = 0; i < N[0]; ++i)
    for (std::int64_t j = 0; j < N[1]; ++j)
      for (std::int64_t k = 0; k < N[2]; ++k) {
        const std::int64_t x = start[0] + i, y = start[1] + j, z = start[2] + k;
        if (x < 0 || y < 0 || z < 0 || x >= volume.counts[0] || y >= volume.counts[1] || z >= volume.counts[2]) continue;
        const auto src = static_cast<std::size_t>((x * volume.counts[1] + y) * volume.counts[2] + z);
        const auto dst = static_cast<std::size_t>((i * N[1] + j) * N[2] + k);
        Y[dst] = volume.values[src];
        W[dst] = given_weights.empty() || o.mask_from_pial ? 1.0 : given_weights[src];
        inside_volume[dst] = 1;
      }
  if (o.mask_from_pial) {
    // the interior of the start pials: voxel (i, j, k) is the cube about its centre, between lattice points at half steps (cubes = counts)
    std::vector<std::uint8_t> on(static_cast<std::size_t>(nvox), 0);
    const ls::Counts points{N[0] + 1, N[1] + 1, N[2] + 1};
    const lattice_fill::Triple origin{(static_cast<double>(start[0]) - 0.5) * h[0], (static_cast<double>(start[1]) - 0.5) * h[1], (static_cast<double>(start[2]) - 0.5) * h[2]};
    for (std::size_t p = 0; p < pairs.size(); ++p) {
      const std::vector<std::int64_t> faces(pairs[p].faces.begin(), pairs[p].faces.end());
      const auto fraction = lattice_fill::insideFractions(points, origin, {h[0], h[1], h[2]}, surfaces[2 * p + 1].V, faces, 2);
      for (std::int64_t i = 0; i < N[0]; ++i)
        for (std::int64_t j = 0; j < N[1]; ++j)
          for (std::int64_t k = 0; k < N[2]; ++k)
            if (fraction[static_cast<std::size_t>((i * (N[1] + 0) + j) * (N[2] + 0) + k)] >= 0.5) on[static_cast<std::size_t>((i * N[1] + j) * N[2] + k)] = 1;
    }
    const auto mask = grown(on, N, {h[0], h[1], h[2]}, o.pial_mask_margin);
    for (std::size_t j = 0; j < W.size(); ++j) W[j] = mask[j] && inside_volume[j] ? 1.0 : 0.0;
  } else if (o.weights_margin > 0 && !given_weights.empty()) {
    std::vector<std::uint8_t> on(static_cast<std::size_t>(nvox), 0);
    for (std::size_t j = 0; j < W.size(); ++j) on[j] = W[j] > 0 ? 1 : 0;
    const auto mask = grown(on, N, {h[0], h[1], h[2]}, o.weights_margin);
    for (std::size_t j = 0; j < W.size(); ++j)
      if (mask[j] && inside_volume[j] && !(W[j] > 0)) W[j] = 1.0;
  }
  {
    std::vector<double> positive;
    for (std::size_t j = 0; j < Y.size(); ++j)
      if (Y[j] > 0 && (!o.statistics_in_weights || W[j] > 0)) positive.push_back(Y[j]);
    if (positive.empty()) refuse("the volume has no positive value inside the crop");
    const auto at = static_cast<std::size_t>(std::clamp(o.intensity_quantile, 0.0, 1.0) * static_cast<double>(positive.size() - 1));
    std::nth_element(positive.begin(), positive.begin() + static_cast<std::ptrdiff_t>(at), positive.end());
    result.normalisation = positive[at];
    for (double& y : Y) y /= result.normalisation;
  }

  nu::Plan plan;
  plan.counts = N;
  plan.spacing = {h[0], h[1], h[2]};
  plan.origin = {static_cast<double>(start[0]) * h[0], static_cast<double>(start[1]) * h[1], static_cast<double>(start[2]) * h[2]};
  plan.oversampling = o.oversampling;
  plan.width = o.width;
  plan.support = o.support;
  plan.threads = threads;
  const ls::Spacing spacing{h[0], h[1], h[2]};
  const std::int64_t nbins = ls::bins(N);

  // the gains, composed once: K (the acquisition), and C_a = K riesz_a |k|^-1 / (2 pi) (the indicator's divergence form, then the acquisition)
  std::vector<ls::GainFactor> acquisition;
  if (o.point_spread > 0) {
    ls::GainFactor heat;
    heat.kind = "shape";
    heat.member.shape = "heat";
    heat.member.parameters = {{"t", o.point_spread * o.point_spread / 2}};
    acquisition.push_back(heat);
  }
  if (o.voxel_box) {
    ls::GainFactor box;
    box.kind = "box";
    box.width = spacing;
    acquisition.push_back(box);
  }
  const std::vector<cd> ones(static_cast<std::size_t>(nbins), cd(1, 0));
  const std::vector<cd> K = acquisition.empty() ? ones : ls::applyGain(ones, N, spacing, acquisition);
  const auto divergence_gains = [&](const std::vector<ls::GainFactor>& after) {
    std::array<std::vector<cd>, 3> C;
    for (int a = 0; a < 3; ++a) {
      ls::GainFactor riesz;
      riesz.kind = "riesz";
      riesz.axis = a;
      ls::GainFactor power;
      power.kind = "power";
      power.exponent = -1;
      std::vector<ls::GainFactor> f{riesz, power};
      f.insert(f.end(), after.begin(), after.end());
      C[static_cast<std::size_t>(a)] = ls::applyGain(ones, N, spacing, f);
      for (auto& c : C[static_cast<std::size_t>(a)]) c /= 2 * kPi;
    }
    return C;
  };
  const auto C = divergence_gains(acquisition);
  {
    double k2 = 0;
    const std::int64_t stride = N[1] * (N[2] / 2 + 1);
    for (std::int64_t i = 0; i < N[0]; ++i) k2 += std::norm(K[static_cast<std::size_t>(i * stride)]);
    result.kappa = k2 / (static_cast<double>(N[0]) * h[0] * cell);
  }
  const double kappa = result.kappa;

  // the image of the interiors of the surfaces chosen (every pial, or every white), through the gains C (DC: the volume times the gain at 0)
  const auto image_of = [&](bool pial, const std::array<std::vector<cd>, 3>& gains, double dc_gain) {
    std::vector<double> points, weights;
    double vol = 0;
    for (const auto& S : surfaces)
      if (S.pial == pial) {
        append_measure(S.V, pairs[S.pair].faces, s, o.quadrature, points, weights);
        vol += enclosed_volume(S.V, pairs[S.pair].faces, s);
      }
    const auto J = nu::spectrum(plan, points, weights, 3);
    std::vector<cd> chi(static_cast<std::size_t>(nbins));
    for (std::size_t b = 0; b < chi.size(); ++b) chi[b] = gains[0][b] * J[0][b] + gains[1][b] * J[1][b] + gains[2][b] * J[2][b];
    chi[0] = vol * dc_gain;
    auto X = ls::inverse(chi, N);
    for (double& x : X) x /= cell;
    return X;
  };

  // the band mask around the start surfaces, away from the medial wall
  if (o.band_mask) {
    ls::GainFactor blur;
    blur.kind = "shape";
    blur.member.shape = "heat";
    blur.member.parameters = {{"t", o.band_blur * o.band_blur / 2}};
    const auto Cb = divergence_gains({blur});
    const auto bP = image_of(true, Cb, 1.0), bW = image_of(false, Cb, 1.0);
    std::vector<double> points, weights;
    for (std::size_t p = 0; p < pairs.size(); ++p) {
      const auto& Wv = surfaces[2 * p].V;
      const auto& Pv = surfaces[2 * p + 1].V;
      for (std::size_t v = 0; v < Wv.size() / 3; ++v) {
        const double d0 = Pv[3 * v] - Wv[3 * v], d1 = Pv[3 * v + 1] - Wv[3 * v + 1], d2 = Pv[3 * v + 2] - Wv[3 * v + 2];
        if (d0 * d0 + d1 * d1 + d2 * d2 < o.medial_thickness * o.medial_thickness) {
          points.insert(points.end(), {Wv[3 * v], Wv[3 * v + 1], Wv[3 * v + 2]});
          weights.push_back(1.0);
        }
      }
    }
    std::vector<double> medial(static_cast<std::size_t>(nvox), 0.0);
    if (!weights.empty()) {
      ls::GainFactor medial_blur;
      medial_blur.kind = "shape";
      medial_blur.member.shape = "heat";
      medial_blur.member.parameters = {{"t", o.medial_blur * o.medial_blur / 2}};
      medial = ls::inverse(ls::applyGain(nu::spectrum(plan, points, weights, 1)[0], N, spacing, {medial_blur}), N);
    }
    const double peak = medial.empty() ? 0 : *std::max_element(medial.begin(), medial.end());
    for (std::size_t j = 0; j < static_cast<std::size_t>(nvox); ++j) {
      const bool band = (bP[j] > o.band_low && bP[j] < o.band_high) || (bW[j] > o.band_low && bW[j] < o.band_high);
      const bool wall = peak > 0 && medial[j] >= o.medial_level * peak;
      if (!band || wall) W[j] = 0;
    }
  }
  result.weighted_voxels = std::count_if(W.begin(), W.end(), [](double w) { return w > 0; });
  if (result.weighted_voxels == 0) refuse("no voxel of the crop has a weight above 0");

  // the bias basis on the crop: P[a][d][i]
  std::vector<std::array<int, 3>> terms;
  for (int i = 0; i <= o.bias_degree; ++i)
    for (int j = 0; j <= o.bias_degree - i; ++j)
      for (int k = 0; k <= o.bias_degree - i - j; ++k) terms.push_back({i, j, k});
  const int T = static_cast<int>(terms.size());
  std::array<std::vector<std::vector<double>>, 3> P;
  for (std::size_t a = 0; a < 3; ++a) {
    P[a].assign(static_cast<std::size_t>(o.bias_degree + 1), std::vector<double>(static_cast<std::size_t>(N[a])));
    for (int d = 0; d <= o.bias_degree; ++d)
      for (std::int64_t i = 0; i < N[a]; ++i) P[a][static_cast<std::size_t>(d)][static_cast<std::size_t>(i)] = legendre(N[a] > 1 ? -1 + 2.0 * static_cast<double>(i) / static_cast<double>(N[a] - 1) : 0.0, d);
  }
  const auto index3 = [&](std::int64_t j, std::int64_t& x, std::int64_t& y, std::int64_t& z) {
    z = j % N[2];
    y = (j / N[2]) % N[1];
    x = j / (N[1] * N[2]);
  };
  const auto basis_at = [&](std::int64_t x, std::int64_t y, std::int64_t z, double* out) {
    for (int t = 0; t < T; ++t) {
      const auto& d = terms[static_cast<std::size_t>(t)];
      out[t] = P[0][static_cast<std::size_t>(d[0])][static_cast<std::size_t>(x)] * P[1][static_cast<std::size_t>(d[1])][static_cast<std::size_t>(y)] * P[2][static_cast<std::size_t>(d[2])][static_cast<std::size_t>(z)];
    }
  };
  std::vector<double> coef(static_cast<std::size_t>(T), 0.0);
  coef[0] = 1;
  std::vector<double> B(static_cast<std::size_t>(nvox));
  const auto bias_eval = [&] {
    core::forRanges(nvox, threads, [&](std::int64_t begin, std::int64_t end) {
      double basis[32];
      for (std::int64_t j = begin; j < end; ++j) {
        std::int64_t x, y, z;
        index3(j, x, y, z);
        basis_at(x, y, z, basis);
        double b = 0;
        for (int t = 0; t < T; ++t) b += coef[static_cast<std::size_t>(t)] * basis[t];
        B[static_cast<std::size_t>(j)] = b;
      }
    });
  };
  const auto bias_at = [&](const double* y) {
    double u[3];
    for (std::size_t a = 0; a < 3; ++a) u[a] = N[a] > 1 ? (y[a] / h[a] - static_cast<double>(start[a])) / static_cast<double>(N[a] - 1) * 2 - 1 : 0.0;
    double b = 0;
    for (int t = 0; t < T; ++t) {
      const auto& d = terms[static_cast<std::size_t>(t)];
      b += coef[static_cast<std::size_t>(t)] * legendre(u[0], d[0]) * legendre(u[1], d[1]) * legendre(u[2], d[2]);
    }
    return b;
  };

  std::array<double, 3> levels{0, 0, 0};
  double damping = o.damping, previous = -1;
  std::vector<std::vector<double>> backup;
  std::vector<double> XP, XW, Rres(static_cast<std::size_t>(nvox));
  const auto fit_levels = [&] {
    const auto g = part_sums(nvox, 9, threads, [&](std::int64_t b, std::int64_t e, double* acc) {
      for (std::int64_t j = b; j < e; ++j) {
        const auto i = static_cast<std::size_t>(j);
        const double w = W[i];
        if (w == 0) continue;
        const double c[3] = {B[i], B[i] * XP[i], B[i] * XW[i]};
        int at = 0;
        for (int a = 0; a < 3; ++a)
          for (int bb = a; bb < 3; ++bb) acc[at++] += w * c[a] * c[bb];
        for (int a = 0; a < 3; ++a) acc[at++] += w * c[a] * Y[i];
      }
    });
    const auto x = solve_ridge(g, 3, o.ridge);
    levels = {x[0], x[1], x[2]};
  };
  const auto fit_bias = [&] {
    const int size = T * (T + 1) / 2 + T;
    const auto g = part_sums(nvox, size, threads, [&](std::int64_t b, std::int64_t e, double* acc) {
      double basis[32];
      for (std::int64_t j = b; j < e; ++j) {
        const auto i = static_cast<std::size_t>(j);
        const double w = W[i];
        if (w == 0) continue;
        std::int64_t x, y, z;
        index3(j, x, y, z);
        basis_at(x, y, z, basis);
        const double tissue = levels[0] + levels[1] * XP[i] + levels[2] * XW[i];
        for (int t = 0; t < T; ++t) basis[t] *= tissue;
        int at = 0;
        for (int a = 0; a < T; ++a)
          for (int bb = a; bb < T; ++bb) acc[at++] += w * basis[a] * basis[bb];
        for (int a = 0; a < T; ++a) acc[at++] += w * basis[a] * Y[i];
      }
    });
    const auto x = solve_ridge(g, T, o.ridge);
    if (!(std::abs(x[0]) > 0)) refuse("the bias' constant coefficient came out 0");
    for (int t = 0; t < T; ++t) coef[static_cast<std::size_t>(t)] = x[static_cast<std::size_t>(t)] / x[0];
  };

  for (int it = 0; it < o.iterations; ++it) {
    const std::size_t nt = o.smoothing_times.size();
    const double tau = o.smoothing_times[std::min(static_cast<std::size_t>(it) * nt / static_cast<std::size_t>(o.iterations), nt - 1)];
    XP = image_of(true, C, K[0].real());
    XW = image_of(false, C, K[0].real());
    bias_eval();
    for (int a = 0; a < o.alternations; ++a) {
      fit_levels();
      fit_bias();
      bias_eval();
      fit_levels();
    }
    // the residual, Huber's weights, the energy; R = B w r
    const auto e_sum = part_sums(nvox, 1, threads, [&](std::int64_t b, std::int64_t e, double* acc) {
      for (std::int64_t j = b; j < e; ++j) {
        const auto i = static_cast<std::size_t>(j);
        const double res = B[i] * (levels[0] + levels[1] * XP[i] + levels[2] * XW[i]) - Y[i];
        double w = W[i];
        if (o.huber > 0 && w > 0) w *= std::min(1.0, o.huber / std::max(std::abs(res), 1e-6));
        acc[0] += 0.5 * w * res * res;
        Rres[i] = B[i] * w * res;
      }
    });
    const double E = e_sum[0];
    Iteration rec;
    rec.index = it;
    rec.energy = E;
    rec.smoothing_time = tau;
    rec.levels = levels;
    if (previous >= 0 && E > previous * o.rejection && !backup.empty()) {
      for (std::size_t k = 0; k < surfaces.size(); ++k) surfaces[k].V = backup[k];
      damping *= 0.5;
      previous = -1;
      rec.rejected = true;
      rec.damping = damping;
      rec.seconds = seconds();
      result.log.push_back(rec);
      continue;
    }
    if (o.energy_tolerance > 0 && previous >= 0 && std::abs(E - previous) <= o.energy_tolerance * previous) {
      // this stage has settled: record it, then the next stage starts at its first iteration (the last stage ends the fit)
      rec.seconds = seconds();
      rec.damping = damping;
      result.log.push_back(rec);
      const std::size_t stage = static_cast<std::size_t>(it) * nt / static_cast<std::size_t>(o.iterations);
      if (stage + 1 >= nt) { result.converged = true; break; }
      it = static_cast<int>(((stage + 1) * static_cast<std::size_t>(o.iterations) + nt - 1) / nt) - 1;
      previous = -1;
      continue;
    }
    previous = E;
    backup.clear();
    for (const auto& S : surfaces) backup.push_back(S.V);

    // one read of A^T R at every vertex fitted
    std::vector<double> at_points;
    for (const auto& S : surfaces)
      if (S.fitted) at_points.insert(at_points.end(), S.V.begin(), S.V.end());
    std::vector<double> read;
    if (!at_points.empty()) {
      auto spectrum = ls::forward(Rres, N);
      for (std::size_t b = 0; b < spectrum.size(); ++b) spectrum[b] *= K[b];
      read = nu::read(plan, spectrum, at_points);
    }
    std::size_t offset = 0;
    double step_sum[2] = {0, 0};
    std::size_t step_count[2] = {0, 0};
    for (auto& S : surfaces) {
      if (!S.fitted) continue;
      const auto& F = pairs[S.pair].faces;
      const Edges& E_ = edges[S.pair];
      const std::size_t nv = S.V.size() / 3;
      std::vector<double> n, area;
      normals_areas(S.V, F, s, n, area);
      const double step = S.pial ? levels[1] : levels[2];
      std::vector<double> delta(nv);
      for (std::size_t v = 0; v < nv; ++v) {
        const double b = bias_at(&S.V[3 * v]);
        const double contrast = std::max(step * b, o.contrast_floor), bias = std::max(b, o.contrast_floor);
        delta[v] = std::clamp(-read[offset + v] / (contrast * bias * kappa), -2 * o.step_cap, 2 * o.step_cap);
      }
      offset += nv;
      const auto w = cot_weights(E_, S.V, o.cotangent_cap);
      auto ds = smooth(E_, w, area, delta, tau, o.smoothing_iterations);
      for (std::size_t v = 0; v < nv; ++v) {
        ds[v] = damping * std::clamp(ds[v], -o.step_cap, o.step_cap);
        for (int x = 0; x < 3; ++x) S.V[3 * v + static_cast<std::size_t>(x)] += ds[v] * n[3 * v + static_cast<std::size_t>(x)];
        step_sum[S.pial ? 1 : 0] += std::abs(ds[v]);
      }
      step_count[S.pial ? 1 : 0] += nv;
      if (o.tangential > 0 || o.bend > 0) {
        std::vector<double> mean(3 * nv, 0.0), count(nv, 0.0);
        for (std::size_t k = 0; k < E_.I.size(); ++k) {
          const auto i = static_cast<std::size_t>(E_.I[k]), j = static_cast<std::size_t>(E_.J[k]);
          for (int x = 0; x < 3; ++x) mean[3 * i + static_cast<std::size_t>(x)] += S.V[3 * j + static_cast<std::size_t>(x)];
          count[i] += 1;
        }
        for (std::size_t v = 0; v < nv; ++v) {
          if (count[v] == 0) continue;
          double u[3], un = 0;
          for (int x = 0; x < 3; ++x) {
            u[x] = mean[3 * v + static_cast<std::size_t>(x)] / count[v] - S.V[3 * v + static_cast<std::size_t>(x)];
            un += u[x] * n[3 * v + static_cast<std::size_t>(x)];
          }
          for (int x = 0; x < 3; ++x) {
            const double nx = n[3 * v + static_cast<std::size_t>(x)];
            S.V[3 * v + static_cast<std::size_t>(x)] += o.tangential * (u[x] - un * nx) + o.bend * un * nx;
          }
        }
      }
    }
    if (o.white_inside_pial)
      for (std::size_t p = 0; p < pairs.size(); ++p) {
        auto& Wv = surfaces[2 * p].V;
        auto& Pv = surfaces[2 * p + 1].V;
        std::vector<double> n, area;
        normals_areas(Wv, pairs[p].faces, s, n, area);
        for (std::size_t v = 0; v < Wv.size() / 3; ++v) {
          double t = 0;
          for (std::size_t x = 0; x < 3; ++x) t += (Pv[3 * v + x] - Wv[3 * v + x]) * n[3 * v + x];
          if (t >= o.minimum_thickness) continue;
          const double half = 0.5 * (o.minimum_thickness - t);
          for (std::size_t x = 0; x < 3; ++x) {
            if (o.fit_pial) Pv[3 * v + x] += half * n[3 * v + x];
            if (o.fit_white) Wv[3 * v + x] -= half * n[3 * v + x];
          }
        }
      }
    rec.damping = damping;
    rec.mean_step_white = step_count[0] ? step_sum[0] / static_cast<double>(step_count[0]) : 0;
    rec.mean_step_pial = step_count[1] ? step_sum[1] / static_cast<double>(step_count[1]) : 0;
    rec.seconds = seconds();
    result.log.push_back(rec);
  }
  result.levels = levels;
  result.bias = coef;
  for (std::size_t p = 0; p < pairs.size(); ++p) {
    Pair out;
    out.white = from_frame(frame, surfaces[2 * p].V);
    out.pial = from_frame(frame, surfaces[2 * p + 1].V);
    out.faces = pairs[p].faces;
    result.pairs.push_back(std::move(out));
  }
  return result;
}

}  // namespace nxr::geometry::surface_fit
