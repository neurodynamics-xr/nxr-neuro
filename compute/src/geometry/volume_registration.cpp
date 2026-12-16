// nxr::geometry::registerAffine — see nxr/geometry/volume_registration.h.
#include "nxr/geometry/volume_registration.h"

#include "nxr/geometry/lattice.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace nxr::geometry {

namespace {

constexpr double kTranslationUnit = 10.0;   // mm a unit of the translation parameters: every parameter moves at a similar rate under Adam
using Params = std::array<double, 12>;
using M3 = Eigen::Matrix3d;

Eigen::Matrix4d matrix4(const std::array<double, 16>& a) {
  Eigen::Matrix4d m;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) m(i, j) = a[static_cast<std::size_t>(i * 4 + j)];
  return m;
}

// block means of `f`^3 voxels (over the voxels inside the lattice) and the pooled lattice's voxel -> mm
Volume pooled(const Volume& v, int f) {
  if (f <= 1) return v;
  Volume out;
  for (int a = 0; a < 3; ++a) out.counts[a] = (v.counts[a] + f - 1) / f;
  out.values.assign(static_cast<std::size_t>(out.counts[0] * out.counts[1] * out.counts[2]), 0.0);
  std::vector<double> n(out.values.size(), 0.0);
  for (std::int64_t i = 0; i < v.counts[0]; ++i)
    for (std::int64_t j = 0; j < v.counts[1]; ++j)
      for (std::int64_t k = 0; k < v.counts[2]; ++k) {
        const auto at = static_cast<std::size_t>(((i / f) * out.counts[1] + j / f) * out.counts[2] + k / f);
        out.values[at] += v.values[static_cast<std::size_t>((i * v.counts[1] + j) * v.counts[2] + k)];
        n[at] += 1;
      }
  for (std::size_t a = 0; a < n.size(); ++a) out.values[a] /= n[a];
  out.voxel_to_mm = v.voxel_to_mm;
  for (int r = 0; r < 3; ++r) {
    double shift = 0;
    for (int c = 0; c < 3; ++c) shift += v.voxel_to_mm[r * 4 + c] * (f - 1) / 2.0;
    out.voxel_to_mm[r * 4 + 3] += shift;
    for (int c = 0; c < 3; ++c) out.voxel_to_mm[r * 4 + c] *= f;
  }
  return out;
}

Eigen::Vector3d centroid(const Volume& v) {
  Eigen::Vector3d s = Eigen::Vector3d::Zero();
  double w = 0;
  for (std::int64_t i = 0; i < v.counts[0]; ++i)
    for (std::int64_t j = 0; j < v.counts[1]; ++j)
      for (std::int64_t k = 0; k < v.counts[2]; ++k) {
        const double x = v.values[static_cast<std::size_t>((i * v.counts[1] + j) * v.counts[2] + k)];
        s += x * Eigen::Vector3d(double(i), double(j), double(k));
        w += x;
      }
  if (!(w > 0)) throw std::invalid_argument("registerAffine: a volume with no positive value");
  const Eigen::Matrix4d A = matrix4(v.voxel_to_mm);
  return A.topLeftCorner<3, 3>() * (s / w) + A.topRightCorner<3, 1>();
}

// L = Rx Ry Rz Shear diag(exp s) and its derivatives by the 9 parameters after the translation
struct Linear {
  M3 L;
  std::array<M3, 9> dL;
};

Linear linear(const Params& p) {
  auto rx = [](double t) { M3 m; m << 1, 0, 0, 0, std::cos(t), -std::sin(t), 0, std::sin(t), std::cos(t); return m; };
  auto ry = [](double t) { M3 m; m << std::cos(t), 0, std::sin(t), 0, 1, 0, -std::sin(t), 0, std::cos(t); return m; };
  auto rz = [](double t) { M3 m; m << std::cos(t), -std::sin(t), 0, std::sin(t), std::cos(t), 0, 0, 0, 1; return m; };
  auto drx = [](double t) { M3 m; m << 0, 0, 0, 0, -std::sin(t), -std::cos(t), 0, std::cos(t), -std::sin(t); return m; };
  auto dry = [](double t) { M3 m; m << -std::sin(t), 0, std::cos(t), 0, 0, 0, -std::cos(t), 0, -std::sin(t); return m; };
  auto drz = [](double t) { M3 m; m << -std::sin(t), -std::cos(t), 0, std::cos(t), -std::sin(t), 0, 0, 0, 0; return m; };
  const M3 Rx = rx(p[3]), Ry = ry(p[4]), Rz = rz(p[5]);
  M3 Sh;
  Sh << 1, p[9], p[10], 0, 1, p[11], 0, 0, 1;
  const M3 D = Eigen::Vector3d(std::exp(p[6]), std::exp(p[7]), std::exp(p[8])).asDiagonal();
  Linear out;
  out.L = Rx * Ry * Rz * Sh * D;
  out.dL[0] = drx(p[3]) * Ry * Rz * Sh * D;
  out.dL[1] = Rx * dry(p[4]) * Rz * Sh * D;
  out.dL[2] = Rx * Ry * drz(p[5]) * Sh * D;
  for (int k = 0; k < 3; ++k) {
    M3 dD = M3::Zero();
    dD(k, k) = std::exp(p[6 + k]);
    out.dL[3 + k] = Rx * Ry * Rz * Sh * dD;
  }
  const int rows[3] = {0, 0, 1}, cols[3] = {1, 2, 2};
  for (int k = 0; k < 3; ++k) {
    M3 dS = M3::Zero();
    dS(rows[k], cols[k]) = 1;
    out.dL[6 + k] = Rx * Ry * Rz * dS * D;
  }
  return out;
}

// one level's fixed part: the template's foreground points (mm) and their normalised values; the moving volume pooled, and its mm -> voxel
struct Level {
  std::vector<Eigen::Vector3d> points;
  std::vector<double> template_values;
  Volume moving;
  Eigen::Matrix3d to_voxel;
  Eigen::Vector3d to_voxel_offset;
};

Level level(const Volume& moving, const Volume& templ, int f, double foreground) {
  Level lv;
  const Volume t = pooled(templ, f);
  lv.moving = pooled(moving, f);
  const double top = *std::max_element(t.values.begin(), t.values.end());
  const Eigen::Matrix4d At = matrix4(t.voxel_to_mm);
  for (std::int64_t i = 0; i < t.counts[0]; ++i)
    for (std::int64_t j = 0; j < t.counts[1]; ++j)
      for (std::int64_t k = 0; k < t.counts[2]; ++k) {
        const double x = t.values[static_cast<std::size_t>((i * t.counts[1] + j) * t.counts[2] + k)];
        if (x > foreground * top) {
          lv.points.push_back(At.topLeftCorner<3, 3>() * Eigen::Vector3d(double(i), double(j), double(k)) + At.topRightCorner<3, 1>());
          lv.template_values.push_back(x);
        }
      }
  const double n = static_cast<double>(lv.template_values.size());
  if (n < 2) throw std::invalid_argument("registerAffine: the template has fewer than two foreground points");
  double mean = 0, var = 0;
  for (double x : lv.template_values) mean += x;
  mean /= n;
  for (double x : lv.template_values) var += (x - mean) * (x - mean);
  const double sd = std::sqrt(var / (n - 1));
  for (double& x : lv.template_values) x = (x - mean) / sd;
  const Eigen::Matrix4d inv = matrix4(lv.moving.voxel_to_mm).inverse();
  lv.to_voxel = inv.topLeftCorner<3, 3>();
  lv.to_voxel_offset = inv.topRightCorner<3, 1>();
  return lv;
}

// trilinear read at a voxel point, the border outside, and its gradient by the voxel coordinates (zero along an axis clamped to the border)
double read(const Volume& v, const Eigen::Vector3d& x, Eigen::Vector3d& gradient) {
  double c[3];
  std::int64_t lo[3], hi[3];
  double t[3];
  bool clamped[3];
  for (int a = 0; a < 3; ++a) {
    const double top = static_cast<double>(v.counts[a] - 1);
    clamped[a] = !(x[a] >= 0 && x[a] <= top);
    c[a] = std::isnan(x[a]) ? 0 : std::clamp(x[a], 0.0, top);
    lo[a] = v.counts[a] == 1 ? 0 : std::min<std::int64_t>(static_cast<std::int64_t>(std::floor(c[a])), v.counts[a] - 2);
    hi[a] = std::min(lo[a] + 1, v.counts[a] - 1);
    t[a] = v.counts[a] == 1 ? 0 : c[a] - static_cast<double>(lo[a]);
  }
  auto at = [&](std::int64_t i, std::int64_t j, std::int64_t k) { return v.values[static_cast<std::size_t>((i * v.counts[1] + j) * v.counts[2] + k)]; };
  const double v000 = at(lo[0], lo[1], lo[2]), v001 = at(lo[0], lo[1], hi[2]), v010 = at(lo[0], hi[1], lo[2]), v011 = at(lo[0], hi[1], hi[2]);
  const double v100 = at(hi[0], lo[1], lo[2]), v101 = at(hi[0], lo[1], hi[2]), v110 = at(hi[0], hi[1], lo[2]), v111 = at(hi[0], hi[1], hi[2]);
  const double c00 = v000 * (1 - t[2]) + v001 * t[2], c01 = v010 * (1 - t[2]) + v011 * t[2];
  const double c10 = v100 * (1 - t[2]) + v101 * t[2], c11 = v110 * (1 - t[2]) + v111 * t[2];
  const double c0 = c00 * (1 - t[1]) + c01 * t[1], c1 = c10 * (1 - t[1]) + c11 * t[1];
  gradient[0] = clamped[0] || v.counts[0] == 1 ? 0 : c1 - c0;
  gradient[1] = clamped[1] || v.counts[1] == 1 ? 0 : (c01 - c00) * (1 - t[0]) + (c11 - c10) * t[0];
  const double d00 = v001 - v000, d01 = v011 - v010, d10 = v101 - v100, d11 = v111 - v110;
  gradient[2] = clamped[2] || v.counts[2] == 1 ? 0 : (d00 * (1 - t[1]) + d01 * t[1]) * (1 - t[0]) + (d10 * (1 - t[1]) + d11 * t[1]) * t[0];
  return c0 * (1 - t[0]) + c1 * t[0];
}

// 1 - NCC and its gradient at one start
LossGradient lossGradient(const Level& lv, const Eigen::Vector3d& centre, const Params& p) {
  const Linear lin = linear(p);
  const Eigen::Vector3d shift = centre + kTranslationUnit * Eigen::Vector3d(p[0], p[1], p[2]);
  const std::size_t n = lv.points.size();
  std::vector<double> m(n);
  std::vector<Eigen::Vector3d> dm(n);   // d m / d q (mm)
  const M3 MT = lv.to_voxel.transpose();
  for (std::size_t j = 0; j < n; ++j) {
    const Eigen::Vector3d q = lin.L * (lv.points[j] - centre) + shift;
    Eigen::Vector3d gv;
    m[j] = read(lv.moving, lv.to_voxel * q + lv.to_voxel_offset, gv);
    dm[j] = MT * gv;
  }
  const double N = static_cast<double>(n);
  double mean = 0;
  for (double x : m) mean += x;
  mean /= N;
  double ss = 0, S = 0;
  for (std::size_t j = 0; j < n; ++j) {
    const double c = m[j] - mean;
    ss += c * c;
    S += lv.template_values[j] * c;
  }
  const double sd = std::sqrt(ss / (N - 1)), den = sd + 1e-8;
  LossGradient out;
  out.loss = 1 - S / (N * den);
  // d loss / d m_j = -(1/N) [ t_j / den - S c_j / (den^2 (N - 1) sd) ]; the template's values have zero mean, so the mean's derivative drops out
  const double second = sd > 0 ? S / (den * den * (N - 1) * sd) : 0;
  M3 G = M3::Zero();
  Eigen::Vector3d gs = Eigen::Vector3d::Zero();
  for (std::size_t j = 0; j < n; ++j) {
    const double dl = -(lv.template_values[j] / den - second * (m[j] - mean)) / N;
    const Eigen::Vector3d g = dl * dm[j];
    gs += g;
    G += g * (lv.points[j] - centre).transpose();
  }
  for (int k = 0; k < 3; ++k) out.gradient[static_cast<std::size_t>(k)] = kTranslationUnit * gs[k];
  for (int k = 0; k < 9; ++k) out.gradient[static_cast<std::size_t>(3 + k)] = (G.array() * lin.dL[static_cast<std::size_t>(k)].array()).sum();
  return out;
}

void adam(std::vector<Params>& starts, const Level& lv, const Eigen::Vector3d& centre, int steps, double lr) {
  constexpr double b1 = 0.9, b2 = 0.999, eps = 1e-8;
  for (Params& p : starts) {
    Params m{}, v{};
    for (int s = 1; s <= steps; ++s) {
      const LossGradient lg = lossGradient(lv, centre, p);
      const double c1 = 1 - std::pow(b1, s), c2 = 1 - std::pow(b2, s);
      for (std::size_t k = 0; k < 12; ++k) {
        m[k] = b1 * m[k] + (1 - b1) * lg.gradient[k];
        v[k] = b2 * v[k] + (1 - b2) * lg.gradient[k] * lg.gradient[k];
        p[k] -= lr * (m[k] / c1) / (std::sqrt(v[k] / c2) + eps);
      }
    }
  }
}

std::array<double, 16> affine(const Params& p, const Eigen::Vector3d& centre) {
  const M3 L = linear(p).L;
  const Eigen::Vector3d offset = centre + kTranslationUnit * Eigen::Vector3d(p[0], p[1], p[2]) - L * centre;
  std::array<double, 16> a{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) a[static_cast<std::size_t>(r * 4 + c)] = L(r, c);
    a[static_cast<std::size_t>(r * 4 + 3)] = offset[r];
  }
  a[15] = 1;
  return a;
}

void check(const Volume& v, const char* what) {
  if (static_cast<std::int64_t>(v.values.size()) != v.counts[0] * v.counts[1] * v.counts[2] || v.values.empty())
    throw std::invalid_argument(std::string("registerAffine: the ") + what + " volume's values are not its counts");
}

void checkOptions(const AffineOptions& o) {
  if (o.levels.empty() || o.levels.size() != o.iterations.size()) throw std::invalid_argument("registerAffine: one iteration count a level");
  if (o.start_pitches.empty() || o.start_rises.empty()) throw std::invalid_argument("registerAffine: at least one start pitch and one start rise");
}

}  // namespace

LossGradient affineLossGradient(const Volume& moving, const Volume& templ, const Params& parameters, int f, const AffineOptions& options) {
  check(moving, "moving");
  check(templ, "template");
  checkOptions(options);
  const Eigen::Vector3d centre = centroid(pooled(templ, options.levels.front()));
  return lossGradient(level(moving, templ, f, options.foreground), centre, parameters);
}

AffineResult registerAffine(const Volume& moving, const Volume& templ, const std::vector<bool>& template_brain, const AffineOptions& o) {
  check(moving, "moving");
  check(templ, "template");
  checkOptions(o);
  if (template_brain.size() != templ.values.size()) throw std::invalid_argument("registerAffine: the template's brain is not on its lattice");
  const Eigen::Vector3d centre_t = centroid(pooled(templ, o.levels.front()));
  const Eigen::Vector3d centre_m = centroid(pooled(moving, o.levels.front()));
  std::vector<Params> starts;
  std::vector<std::pair<double, double>> labels;
  for (double pitch : o.start_pitches)
    for (double rise : o.start_rises) {
      Params p{};
      for (int a = 0; a < 3; ++a) p[static_cast<std::size_t>(a)] = (centre_m[a] - centre_t[a]) / kTranslationUnit;
      p[2] += rise / kTranslationUnit;
      p[3] = pitch * M_PI / 180;
      starts.push_back(p);
      labels.emplace_back(pitch, rise);
    }
  AffineResult out;
  for (std::size_t l = 0; l < o.levels.size(); ++l) {
    const Level lv = level(moving, templ, o.levels[l], o.foreground);
    adam(starts, lv, centre_t, o.iterations[l], o.learning_rate);
    if (l == 0) {   // keep the best start
      std::size_t best = 0;
      double lowest = std::numeric_limits<double>::infinity();
      for (std::size_t s = 0; s < starts.size(); ++s) {
        const double loss = lossGradient(lv, centre_t, starts[s]).loss;
        if (loss < lowest) { lowest = loss; best = s; }
      }
      starts = {starts[best]};
      out.start_pitch = labels[best].first;
      out.start_rise = labels[best].second;
    }
    if (l + 1 == o.levels.size()) out.loss = lossGradient(lv, centre_t, starts[0]).loss;
  }
  out.template_to_moving = affine(starts[0], centre_t);

  // the cut share: the template's brain voxels read on the moving volume's head (0 outside the moving volume)
  const std::vector<bool> head = lattice::head(moving.values, moving.counts, o.head_level);
  std::vector<double> mask(head.size());
  for (std::size_t a = 0; a < head.size(); ++a) mask[a] = head[a] ? 1.0 : 0.0;
  const Eigen::Matrix4d M = matrix4(moving.voxel_to_mm).inverse() * matrix4(out.template_to_moving) * matrix4(templ.voxel_to_mm);
  std::vector<double> points;
  for (std::int64_t i = 0; i < templ.counts[0]; ++i)
    for (std::int64_t j = 0; j < templ.counts[1]; ++j)
      for (std::int64_t k = 0; k < templ.counts[2]; ++k)
        if (template_brain[static_cast<std::size_t>((i * templ.counts[1] + j) * templ.counts[2] + k)]) {
          const Eigen::Vector4d q = M * Eigen::Vector4d(double(i), double(j), double(k), 1);
          points.insert(points.end(), {q[0], q[1], q[2]});
        }
  if (points.empty()) throw std::invalid_argument("registerAffine: the template's brain is empty");
  const auto covered = lattice::sample(mask, moving.counts, points, lattice::Interpolation::trilinear, lattice::Outside::fill, 0.0);
  double inside = 0;
  for (double c : covered) inside += c > 0.5 ? 1 : 0;
  out.cut_fraction = 1 - inside / static_cast<double>(covered.size());
  if (out.cut_fraction > o.max_cut) {
    std::ostringstream s;
    s << "registerAffine: cut_fraction " << out.cut_fraction << ": that much of the template's brain falls outside the moving volume's head (at most "
      << o.max_cut << "); the registration failed or the volume does not hold the whole head";
    throw std::invalid_argument(s.str());
  }
  return out;
}

}  // namespace nxr::geometry
