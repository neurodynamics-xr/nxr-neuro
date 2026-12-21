// nxr::geometry::lattice_conduction (lattice_conduction.h): the volume conductor on a lattice's cell complex.
#include "nxr/exterior_calculus/lattice_conduction.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>

#include "nxr/core/parallel.h"
#include "nxr/linear_algebra/pcg.h"
#include "nxr/geometry/lattice_spectrum.h"

namespace nxr::geometry::lattice_conduction {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kMetre = 1e-3;                    // one mm in m
constexpr double kCubeMeanInverseDistance = 2.3800773;   // the mean of 1 / |r| over a cube of side 1 about its centre, times the side
// the free-space Green's kernel 1 / (4 pi d) of a point source at distance d (metres); at d = 0 its mean over a cell of side `cell`
double pointSourceKernel(double d, double cell) { return d > 0 ? 1 / (4 * kPi * d) : kCubeMeanInverseDistance / (4 * kPi * cell); }

void check(const Lattice& g, const char* who) {
  for (int a = 0; a < 3; ++a) {
    if (g.counts[a] < 2) throw std::invalid_argument(std::string(who) + ": a lattice of at least two points along each axis");
    if (!(g.spacing[a] > 0)) throw std::invalid_argument(std::string(who) + ": the spacing is above 0 along each axis");
  }
}
void checkSize(std::size_t got, std::int64_t want, const char* who, const char* what) {
  if (static_cast<std::int64_t>(got) != want)
    throw std::invalid_argument(std::string(who) + ": " + std::to_string(got) + " " + what + " values, the lattice has " + std::to_string(want));
}

// the counts of a block of cells, and where the block starts in its rank's array
struct Block {
  Counts dims{};
  std::int64_t offset = 0;
  std::int64_t size() const { return dims[0] * dims[1] * dims[2]; }
  std::int64_t at(std::int64_t i, std::int64_t j, std::int64_t k) const { return offset + (i * dims[1] + j) * dims[2] + k; }
};
// the edges along axis a
Block edgeBlock(const Lattice& g, int a) {
  Block b;
  std::int64_t offset = 0;
  for (int x = 0; x <= a; ++x) {
    Counts d = g.counts;
    d[x] -= 1;
    if (x == a) {
      b.dims = d;
      b.offset = offset;
    }
    offset += d[0] * d[1] * d[2];
  }
  return b;
}
// the faces normal to axis c (blocks in the order normal 2, normal 1, normal 0), and the two axes spanning them, right-handed
Block faceBlock(const Lattice& g, int c) {
  Block b;
  std::int64_t offset = 0;
  for (int x = 2; x >= c; --x) {
    Counts d = g.counts;
    for (int y = 0; y < 3; ++y)
      if (y != x) d[y] -= 1;
    if (x == c) {
      b.dims = d;
      b.offset = offset;
    }
    offset += d[0] * d[1] * d[2];
  }
  return b;
}
std::array<int, 2> spanning(int c) { return c == 2 ? std::array<int, 2>{0, 1} : c == 1 ? std::array<int, 2>{2, 0} : std::array<int, 2>{1, 2}; }

std::int64_t pointAt(const Lattice& g, std::int64_t i, std::int64_t j, std::int64_t k) { return (i * g.counts[1] + j) * g.counts[2] + k; }

// a value trilinear on a block whose cell (0, 0, 0) sits at origin + shift (mm); borders clamped
double trilinear(const Lattice& g, const std::vector<double>& values, const Block& b, const Triple& shift, const double* x) {
  std::int64_t base[3];
  double t[3];
  for (int a = 0; a < 3; ++a) {
    const double f = (x[a] - g.origin[a] - shift[a]) / g.spacing[a];
    const std::int64_t last = b.dims[a] - 1;
    if (last == 0) { base[a] = 0; t[a] = 0; continue; }
    double c = std::clamp(f, 0.0, static_cast<double>(last));
    base[a] = std::min<std::int64_t>(static_cast<std::int64_t>(std::floor(c)), last - 1);
    t[a] = c - static_cast<double>(base[a]);
  }
  double v = 0;
  for (int corner = 0; corner < 8; ++corner) {
    double w = 1;
    std::int64_t idx[3];
    for (int a = 0; a < 3; ++a) {
      const int up = (corner >> a) & 1;
      idx[a] = base[a] + (b.dims[a] > 1 ? up : 0);
      w *= up ? t[a] : 1 - t[a];
    }
    if (w != 0) v += w * values[static_cast<std::size_t>(b.at(idx[0], idx[1], idx[2]))];
  }
  return v;
}

// a form's density at one point (Point: one value; the others three)
void densityAt(const Lattice& g, const std::vector<double>& values, Measure m, const double* x, double* out) {
  const Triple h{g.spacing[0] * kMetre, g.spacing[1] * kMetre, g.spacing[2] * kMetre};
  if (m == Measure::Point) {
    Block b;
    b.dims = g.counts;
    *out = trilinear(g, values, b, {0, 0, 0}, x);
    return;
  }
  for (int a = 0; a < 3; ++a) {
    if (m == Measure::Face) {
      const Block b = faceBlock(g, a);
      const auto s = spanning(a);
      Triple shift{0, 0, 0};
      shift[s[0]] = g.spacing[s[0]] / 2;
      shift[s[1]] = g.spacing[s[1]] / 2;
      out[a] = trilinear(g, values, b, shift, x) / (h[s[0]] * h[s[1]]);
    } else {
      const Block b = edgeBlock(g, a);
      Triple shift{0, 0, 0};
      shift[a] = g.spacing[a] / 2;
      const double measure = m == Measure::Edge ? h[a] : h[(a + 1) % 3] * h[(a + 2) % 3];
      out[a] = trilinear(g, values, b, shift, x) / measure;
    }
  }
}

}  // namespace

std::int64_t points(const Lattice& g) { return g.counts[0] * g.counts[1] * g.counts[2]; }
std::int64_t edges(const Lattice& g) { const Block b = edgeBlock(g, 2); return b.offset + b.size(); }
std::int64_t faces(const Lattice& g) { const Block b = faceBlock(g, 0); return b.offset + b.size(); }
std::int64_t cubes(const Lattice& g) { return (g.counts[0] - 1) * (g.counts[1] - 1) * (g.counts[2] - 1); }

std::vector<double> insideToConductivity(const std::vector<double>& inside, std::int64_t surfaces, const std::vector<double>& conductivity, Mixing mixing) {
  if (surfaces < 1 || inside.size() % static_cast<std::size_t>(surfaces) != 0)
    throw std::invalid_argument("insideToConductivity: the inside fractions are [cubes x surfaces], at least one surface");
  if (static_cast<std::int64_t>(conductivity.size()) != surfaces + 1)
    throw std::invalid_argument("insideToConductivity: one conductivity a region, " + std::to_string(surfaces + 1) + " for " + std::to_string(surfaces) + " surfaces");
  for (const double s : conductivity)
    if (!(s >= 0)) throw std::invalid_argument("insideToConductivity: the conductivities are at least 0");
  const std::size_t n = inside.size() / static_cast<std::size_t>(surfaces);
  std::vector<double> out(n);
  for (std::size_t c = 0; c < n; ++c) {
    double previous = 0, sum = 0, resistance = 0;
    bool blocked = false;
    const auto add = [&](double fraction, double sigma) {
      if (!(fraction > 0)) return;
      sum += fraction * sigma;
      if (sigma == 0) blocked = true;
      else resistance += fraction / sigma;
    };
    for (std::int64_t s = 0; s < surfaces; ++s) {
      const double now = std::min(1.0, std::max(previous, inside[c * static_cast<std::size_t>(surfaces) + static_cast<std::size_t>(s)]));
      add(now - previous, conductivity[static_cast<std::size_t>(s)]);
      previous = now;
    }
    add(1 - previous, conductivity.back());
    out[c] = mixing == Mixing::Arithmetic ? sum : (blocked || resistance == 0 ? 0.0 : 1 / resistance);
  }
  return out;
}

std::vector<double> edgeStar(const Lattice& g, const std::vector<double>& sigma) {
  check(g, "edgeStar");
  checkSize(sigma.size(), cubes(g), "edgeStar", "cube");
  std::vector<double> out(static_cast<std::size_t>(edges(g)), 0.0);
  const Counts c{g.counts[0] - 1, g.counts[1] - 1, g.counts[2] - 1};
  for (int a = 0; a < 3; ++a) {
    const Block b = edgeBlock(g, a);
    const int u = (a + 1) % 3, v = (a + 2) % 3;
    const double factor = g.spacing[u] * g.spacing[v] / 4 / g.spacing[a] * kMetre;   // a quarter of the dual face's area over the edge's length, m
    for (std::int64_t i = 0; i < b.dims[0]; ++i)
      for (std::int64_t j = 0; j < b.dims[1]; ++j)
        for (std::int64_t k = 0; k < b.dims[2]; ++k) {
          const std::int64_t p[3] = {i, j, k};
          double sum = 0;
          for (int du = -1; du <= 0; ++du)
            for (int dv = -1; dv <= 0; ++dv) {
              std::int64_t q[3] = {p[0], p[1], p[2]};
              q[u] += du;
              q[v] += dv;
              if (q[u] < 0 || q[v] < 0 || q[u] >= c[u] || q[v] >= c[v]) continue;
              sum += sigma[static_cast<std::size_t>((q[0] * c[1] + q[1]) * c[2] + q[2])];
            }
          out[static_cast<std::size_t>(b.at(i, j, k))] = sum * factor;
        }
  }
  return out;
}

std::vector<double> d0(const Lattice& g, const std::vector<double>& x) {
  check(g, "d0");
  checkSize(x.size(), points(g), "d0", "point");
  std::vector<double> out(static_cast<std::size_t>(edges(g)));
  for (int a = 0; a < 3; ++a) {
    const Block b = edgeBlock(g, a);
    for (std::int64_t i = 0; i < b.dims[0]; ++i)
      for (std::int64_t j = 0; j < b.dims[1]; ++j)
        for (std::int64_t k = 0; k < b.dims[2]; ++k) {
          const std::int64_t t = pointAt(g, i, j, k), h = pointAt(g, i + (a == 0), j + (a == 1), k + (a == 2));
          out[static_cast<std::size_t>(b.at(i, j, k))] = x[static_cast<std::size_t>(h)] - x[static_cast<std::size_t>(t)];
        }
  }
  return out;
}

std::vector<double> coboundary0(const Lattice& g, const std::vector<double>& e) {
  check(g, "coboundary0");
  checkSize(e.size(), edges(g), "coboundary0", "edge");
  std::vector<double> out(static_cast<std::size_t>(points(g)), 0.0);
  for (int a = 0; a < 3; ++a) {
    const Block b = edgeBlock(g, a);
    for (std::int64_t i = 0; i < b.dims[0]; ++i)
      for (std::int64_t j = 0; j < b.dims[1]; ++j)
        for (std::int64_t k = 0; k < b.dims[2]; ++k) {
          const double v = e[static_cast<std::size_t>(b.at(i, j, k))];
          out[static_cast<std::size_t>(pointAt(g, i + (a == 0), j + (a == 1), k + (a == 2)))] += v;
          out[static_cast<std::size_t>(pointAt(g, i, j, k))] -= v;
        }
  }
  return out;
}

std::vector<double> d1(const Lattice& g, const std::vector<double>& e) {
  check(g, "d1");
  checkSize(e.size(), edges(g), "d1", "edge");
  std::vector<double> out(static_cast<std::size_t>(faces(g)));
  for (int c = 0; c < 3; ++c) {
    const Block f = faceBlock(g, c);
    const auto s = spanning(c);
    const Block ea = edgeBlock(g, s[0]), eb = edgeBlock(g, s[1]);
    for (std::int64_t i = 0; i < f.dims[0]; ++i)
      for (std::int64_t j = 0; j < f.dims[1]; ++j)
        for (std::int64_t k = 0; k < f.dims[2]; ++k) {
          const std::int64_t p[3] = {i, j, k};
          std::int64_t pa[3] = {i, j, k}, pb[3] = {i, j, k};
          pa[s[0]] += 1;   // p + e_a
          pb[s[1]] += 1;   // p + e_b
          // A_a(p) + A_b(p + e_a) - A_a(p + e_b) - A_b(p)
          out[static_cast<std::size_t>(f.at(i, j, k))] = e[static_cast<std::size_t>(ea.at(p[0], p[1], p[2]))] + e[static_cast<std::size_t>(eb.at(pa[0], pa[1], pa[2]))] -
                                                         e[static_cast<std::size_t>(ea.at(pb[0], pb[1], pb[2]))] - e[static_cast<std::size_t>(eb.at(p[0], p[1], p[2]))];
        }
  }
  return out;
}

namespace {
// one current element (moment A.m at `position` mm) added to the edges: each component over the edges of its axis by the trilinear weights of the point among their
// midpoints, as the flux moment / h_a; false when the point is outside the lattice's edges of some axis
bool depositOne(const Lattice& g, std::vector<double>& out, const double* position, const double* moment) {
  for (int a = 0; a < 3; ++a) {
    const Block b = edgeBlock(g, a);
    std::int64_t base[3];
    double t[3];
    for (int x = 0; x < 3; ++x) {
      const double f = (position[x] - g.origin[x] - (x == a ? g.spacing[a] / 2 : 0)) / g.spacing[x];
      base[x] = static_cast<std::int64_t>(std::floor(f));
      t[x] = f - static_cast<double>(base[x]);
      if (base[x] < 0 || base[x] + 1 >= b.dims[x]) return false;
    }
    if (moment[a] == 0) continue;
    const double flux = moment[a] / (g.spacing[a] * kMetre);
    for (int corner = 0; corner < 8; ++corner) {
      double w = 1;
      std::int64_t idx[3];
      for (int x = 0; x < 3; ++x) {
        const int up = (corner >> x) & 1;
        idx[x] = base[x] + up;
        w *= up ? t[x] : 1 - t[x];
      }
      out[static_cast<std::size_t>(b.at(idx[0], idx[1], idx[2]))] += flux * w;
    }
  }
  return true;
}
}  // namespace

std::vector<double> dipoleCurrent(const Lattice& g, const Triple& position, const Triple& moment) {
  check(g, "dipoleCurrent");
  std::vector<double> out(static_cast<std::size_t>(edges(g)), 0.0);
  if (!depositOne(g, out, position.data(), moment.data())) throw std::invalid_argument("dipoleCurrent: the dipole is not inside the lattice");
  return out;
}

std::vector<double> depositElements(const Lattice& g, const std::vector<double>& moments, const std::vector<double>& centres) {
  check(g, "depositElements");
  if (moments.size() != centres.size() || moments.size() % 3 != 0) throw std::invalid_argument("depositElements: moments and centres, [E x 3] each");
  std::vector<double> out(static_cast<std::size_t>(edges(g)), 0.0);
  for (std::size_t e = 0; e < moments.size() / 3; ++e) {
    const double at[3] = {centres[3 * e] / kMetre, centres[3 * e + 1] / kMetre, centres[3 * e + 2] / kMetre};
    if (!depositOne(g, out, at, &moments[3 * e]))
      throw std::invalid_argument("depositElements: element " + std::to_string(e) + " lies outside the lattice (at least one cell from its border)");
  }
  return out;
}

Lattice latticeAround(const Triple& low, const Triple& high, double spacing, double padding) {
  if (!(spacing > 0) || !(padding >= 0)) throw std::invalid_argument("latticeAround: a spacing above 0 and a padding at least 0");
  Lattice g;
  for (int a = 0; a < 3; ++a) {
    if (!(high[a] >= low[a])) throw std::invalid_argument("latticeAround: a box whose high corner is not below its low one");
    const double extent = high[a] - low[a] + 2 * padding;
    std::int64_t count = std::max<std::int64_t>(2, static_cast<std::int64_t>(std::ceil(extent / spacing)) + 1);
    const auto smooth = [](std::int64_t n) { for (const std::int64_t f : {2, 3, 5}) while (n % f == 0) n /= f; return n == 1; };
    while (!smooth(count)) ++count;   // a count of factors 2, 3 and 5 only: the FFT on twice the lattice stays fast (a large prime factor made it ten times slower)
    g.counts[a] = count;
    g.spacing[a] = spacing;
    g.origin[a] = 0.5 * (low[a] + high[a]) - 0.5 * static_cast<double>(g.counts[a] - 1) * spacing;   // centred on the box
  }
  return g;
}

Conduction conduct(const Lattice& g, const std::vector<double>& star, const Triple& position, const Triple& moment, double tolerance, int maxIterations) {
  Conduction out;
  out.primary = dipoleCurrent(g, position, moment);
  out.sourceDensity = coboundary0(g, out.primary);
  ConductionSolution solved = solveConduction(g, star, out.sourceDensity, tolerance, maxIterations);
  out.electric = d0(g, solved.potential);
  for (auto& v : out.electric) v = -v;
  out.volumeCurrent.resize(out.electric.size());
  out.current.resize(out.electric.size());
  for (std::size_t e = 0; e < out.electric.size(); ++e) {
    out.volumeCurrent[e] = star[e] * out.electric[e];
    out.current[e] = out.primary[e] + out.volumeCurrent[e];
  }
  out.potential = std::move(solved.potential);
  out.iterations = solved.iterations;
  out.relativeResidual = solved.relativeResidual;
  out.conductorPoints = solved.conductorPoints;
  return out;
}

ConductionSolution solveConduction(const Lattice& g, const std::vector<double>& star, const std::vector<double>& rhs, double tolerance, int maxIterations) {
  check(g, "solveConduction");
  checkSize(star.size(), edges(g), "solveConduction", "star");
  checkSize(rhs.size(), points(g), "solveConduction", "right-hand side");
  if (!(tolerance > 0) || maxIterations < 1) throw std::invalid_argument("solveConduction: a tolerance above 0 and at least one iteration");
  const std::int64_t n = points(g), n0 = g.counts[0], n1 = g.counts[1], n2 = g.counts[2];
  const Block e0 = edgeBlock(g, 0), e1 = edgeBlock(g, 1), e2 = edgeBlock(g, 2);
  // each point's six edge stars (0 where there is no edge): -x, +x, -y, +y, -z, +z, and its neighbour offsets
  const std::int64_t offset[6] = {-n1 * n2, n1 * n2, -n2, n2, -1, 1};
  const auto stars = [&](std::int64_t i, std::int64_t j, std::int64_t k, double* w) {
    w[0] = i > 0 ? star[static_cast<std::size_t>(e0.at(i - 1, j, k))] : 0;
    w[1] = i < n0 - 1 ? star[static_cast<std::size_t>(e0.at(i, j, k))] : 0;
    w[2] = j > 0 ? star[static_cast<std::size_t>(e1.at(i, j - 1, k))] : 0;
    w[3] = j < n1 - 1 ? star[static_cast<std::size_t>(e1.at(i, j, k))] : 0;
    w[4] = k > 0 ? star[static_cast<std::size_t>(e2.at(i, j, k - 1))] : 0;
    w[5] = k < n2 - 1 ? star[static_cast<std::size_t>(e2.at(i, j, k))] : 0;
  };
  std::vector<double> diag(static_cast<std::size_t>(n), 0.0);
  std::int64_t active = 0;
  for (std::int64_t i = 0; i < n0; ++i)
    for (std::int64_t j = 0; j < n1; ++j)
      for (std::int64_t k = 0; k < n2; ++k) {
        double w[6];
        stars(i, j, k, w);
        double d = 0;
        for (const double x : w) d += x;
        diag[static_cast<std::size_t>(pointAt(g, i, j, k))] = d;
        active += d > 0;
      }
  for (std::int64_t p = 0; p < n; ++p)
    if (diag[static_cast<std::size_t>(p)] == 0 && rhs[static_cast<std::size_t>(p)] != 0)
      throw std::invalid_argument("solveConduction: a source outside the conductor (a point with no conducting edge has a right-hand side)");
  const int threads = core::processThreads();
  // y = L x on the conductor, by slabs of axis 0 (each point writes its own value)
  const auto apply = [&](const std::vector<double>& x, std::vector<double>& y) {
    core::forRanges(n0, threads, [&](std::int64_t begin, std::int64_t end) {
      double w[6];
      for (std::int64_t i = begin; i < end; ++i)
        for (std::int64_t j = 0; j < n1; ++j)
          for (std::int64_t k = 0; k < n2; ++k) {
            const std::int64_t p = pointAt(g, i, j, k);
            if (diag[static_cast<std::size_t>(p)] == 0) { y[static_cast<std::size_t>(p)] = 0; continue; }
            stars(i, j, k, w);
            double s = 0;
            for (int q = 0; q < 6; ++q)
              if (w[q] != 0) s += w[q] * (x[static_cast<std::size_t>(p)] - x[static_cast<std::size_t>(p + offset[q])]);
            y[static_cast<std::size_t>(p)] = s;
          }
    });
  };
  // dot products summed by slab of axis 0, the slabs added in order: the same sum whatever the threads
  std::vector<double> partial(static_cast<std::size_t>(n0));
  const auto dot = [&](const std::vector<double>& a, const std::vector<double>& b) {
    core::forRanges(n0, threads, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t i = begin; i < end; ++i) {
        double s = 0;
        const std::int64_t from = i * n1 * n2, to = from + n1 * n2;
        for (std::int64_t p = from; p < to; ++p) s += a[static_cast<std::size_t>(p)] * b[static_cast<std::size_t>(p)];
        partial[static_cast<std::size_t>(i)] = s;
      }
    });
    double s = 0;
    for (const double x : partial) s += x;
    return s;
  };
  // the right-hand side made consistent (zero sum on the conductor: the constant is the operator's null space)
  std::vector<double> b(rhs);
  double mean = 0;
  for (std::int64_t p = 0; p < n; ++p) mean += diag[static_cast<std::size_t>(p)] > 0 ? b[static_cast<std::size_t>(p)] : 0;
  mean /= std::max<std::int64_t>(active, 1);
  for (std::int64_t p = 0; p < n; ++p)
    if (diag[static_cast<std::size_t>(p)] > 0) b[static_cast<std::size_t>(p)] -= mean;

  ConductionSolution out;
  out.conductorPoints = active;
  // the conjugate gradients, Jacobi-preconditioned: optimisation::pcgMatrixFree, the one implementation (this file gives the stencil, the diagonal and the slab-ordered dot)
  const auto precondition = [&](const std::vector<double>& from, std::vector<double>& to) {
    core::forRanges(n, threads, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t p = begin; p < end; ++p) to[static_cast<std::size_t>(p)] = diag[static_cast<std::size_t>(p)] > 0 ? from[static_cast<std::size_t>(p)] / diag[static_cast<std::size_t>(p)] : 0;
    });
  };
  optimisation::PcgOptions options;
  options.tolerance = tolerance;
  options.maxIterations = maxIterations;
  optimisation::PcgInfo info;
  std::vector<double> x = optimisation::pcgMatrixFree({apply, precondition, dot}, b, options, &info);
  out.iterations = info.iterations;
  out.relativeResidual = info.residual;
  // the mean over the conductor 0; the points outside it that border it take their conducting neighbours' mean (a read at the boundary is the conductor's)
  double m = 0;
  for (std::int64_t p = 0; p < n; ++p) m += diag[static_cast<std::size_t>(p)] > 0 ? x[static_cast<std::size_t>(p)] : 0;
  m /= std::max<std::int64_t>(active, 1);
  for (std::int64_t p = 0; p < n; ++p) x[static_cast<std::size_t>(p)] = diag[static_cast<std::size_t>(p)] > 0 ? x[static_cast<std::size_t>(p)] - m : 0;
  std::vector<double> ring(x);
  for (std::int64_t i = 0; i < n0; ++i)
    for (std::int64_t j = 0; j < n1; ++j)
      for (std::int64_t k = 0; k < n2; ++k) {
        const std::int64_t p = pointAt(g, i, j, k);
        if (diag[static_cast<std::size_t>(p)] > 0) continue;
        const bool inside[6] = {i > 0, i < n0 - 1, j > 0, j < n1 - 1, k > 0, k < n2 - 1};
        double s = 0;
        int c = 0;
        for (int o = 0; o < 6; ++o)
          if (inside[o] && diag[static_cast<std::size_t>(p + offset[o])] > 0) { s += x[static_cast<std::size_t>(p + offset[o])]; ++c; }
        if (c > 0) ring[static_cast<std::size_t>(p)] = s / c;
      }
  out.potential = std::move(ring);
  return out;
}

std::vector<double> freeSpacePotential(const Lattice& g, const std::vector<double>& e, double scale) {
  check(g, "freeSpacePotential");
  checkSize(e.size(), edges(g), "freeSpacePotential", "edge");
  namespace ls = geometry::lattice_spectrum;
  const ls::Counts padded{2 * g.counts[0], 2 * g.counts[1], 2 * g.counts[2]};
  const std::int64_t np = padded[0] * padded[1] * padded[2];
  const double hm[3] = {g.spacing[0] * kMetre, g.spacing[1] * kMetre, g.spacing[2] * kMetre};
  const double cell = std::cbrt(hm[0] * hm[1] * hm[2]);
  // the kernel 1 / (4 pi |d|) at every offset of the padded lattice (wrapped), its mean over a cell at 0; transformed once
  std::vector<std::complex<double>> kernel;
  {
    std::vector<double> k(static_cast<std::size_t>(np));
    for (std::int64_t i = 0; i < padded[0]; ++i) {
      const double di = static_cast<double>(i < g.counts[0] ? i : i - padded[0]) * hm[0];
      for (std::int64_t j = 0; j < padded[1]; ++j) {
        const double dj = static_cast<double>(j < g.counts[1] ? j : j - padded[1]) * hm[1];
        for (std::int64_t l = 0; l < padded[2]; ++l) {
          const double dl = static_cast<double>(l < g.counts[2] ? l : l - padded[2]) * hm[2];
          const double d = std::sqrt(di * di + dj * dj + dl * dl);
          k[static_cast<std::size_t>((i * padded[1] + j) * padded[2] + l)] = pointSourceKernel(d, cell);
        }
      }
    }
    kernel = ls::forward(k, padded);
  }
  std::vector<double> out(e.size());
  for (int a = 0; a < 3; ++a) {
    const Block b = edgeBlock(g, a);
    std::vector<double> x(static_cast<std::size_t>(np), 0.0);
    for (std::int64_t i = 0; i < b.dims[0]; ++i)
      for (std::int64_t j = 0; j < b.dims[1]; ++j)
        for (std::int64_t k = 0; k < b.dims[2]; ++k) x[static_cast<std::size_t>((i * padded[1] + j) * padded[2] + k)] = e[static_cast<std::size_t>(b.at(i, j, k))];
    std::vector<std::complex<double>> spectrum = ls::forward(x, padded);
    x.clear();
    x.shrink_to_fit();
    for (std::size_t q = 0; q < spectrum.size(); ++q) spectrum[q] *= kernel[q];
    const std::vector<double> y = ls::inverse(spectrum, padded);
    const double factor = scale * hm[a] * hm[a];
    for (std::int64_t i = 0; i < b.dims[0]; ++i)
      for (std::int64_t j = 0; j < b.dims[1]; ++j)
        for (std::int64_t k = 0; k < b.dims[2]; ++k)
          out[static_cast<std::size_t>(b.at(i, j, k))] = factor * y[static_cast<std::size_t>((i * padded[1] + j) * padded[2] + k)];
  }
  return out;
}

std::vector<double> readAtPoints(const Lattice& g, const std::vector<double>& values, Measure m, const std::vector<double>& at) {
  check(g, "readAtPoints");
  checkSize(values.size(), m == Measure::Point ? points(g) : m == Measure::Face ? faces(g) : edges(g), "readAtPoints", "form");
  if (at.size() % 3 != 0) throw std::invalid_argument("readAtPoints: the points are [P x 3]");
  const std::size_t p = at.size() / 3, width = m == Measure::Point ? 1 : 3;
  std::vector<double> out(p * width);
  core::forRanges(static_cast<std::int64_t>(p), core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t q = begin; q < end; ++q) densityAt(g, values, m, &at[3 * static_cast<std::size_t>(q)], &out[width * static_cast<std::size_t>(q)]);
  });
  return out;
}

std::vector<double> latticeShareOfElements(const Lattice& g, const std::vector<double>& moments, const std::vector<double>& centres, const std::vector<double>& at,
                                           const std::vector<std::int64_t>& start, const std::vector<std::int32_t>& items, double scale) {
  check(g, "latticeShareOfElements");
  if (moments.size() != centres.size() || moments.size() % 3 != 0) throw std::invalid_argument("latticeShareOfElements: moments and centres, [E x 3] each");
  if (at.size() % 3 != 0 || start.size() != at.size() / 3 + 1 || start.front() != 0 || start.back() != static_cast<std::int64_t>(items.size()))
    throw std::invalid_argument("latticeShareOfElements: points [P x 3] and their lists (start [P + 1], items)");
  const std::size_t P = at.size() / 3, E = moments.size() / 3;
  for (const std::int32_t e : items)
    if (e < 0 || static_cast<std::size_t>(e) >= E) throw std::invalid_argument("latticeShareOfElements: a listed element out of range");
  const double hm[3] = {g.spacing[0] * kMetre, g.spacing[1] * kMetre, g.spacing[2] * kMetre};
  const double cell = std::cbrt(hm[0] * hm[1] * hm[2]);
  // the kernel of freeSpacePotential at the integer offsets the lists reach (the read's and the deposit's stencils add at most 2 cells, the face's far edge 1)
  std::int64_t reach = 0;
  for (std::size_t q = 0; q < P; ++q)
    for (std::int64_t k = start[q]; k < start[q + 1]; ++k)
      for (int x = 0; x < 3; ++x)
        reach = std::max<std::int64_t>(reach, static_cast<std::int64_t>(std::ceil(std::abs(at[3 * q + x] - centres[3 * static_cast<std::size_t>(items[static_cast<std::size_t>(k)]) + x] / kMetre) / g.spacing[x])));
  const std::int64_t L = reach + 4, side = 2 * L + 1;
  std::vector<double> kernel(static_cast<std::size_t>(side * side * side));
  for (std::int64_t i = -L; i <= L; ++i)
    for (std::int64_t j = -L; j <= L; ++j)
      for (std::int64_t l = -L; l <= L; ++l) {
        const double d = std::sqrt(std::pow(i * hm[0], 2) + std::pow(j * hm[1], 2) + std::pow(l * hm[2], 2));
        kernel[static_cast<std::size_t>(((i + L) * side + (j + L)) * side + (l + L))] = pointSourceKernel(d, cell);
      }
  const auto K = [&](std::int64_t i, std::int64_t j, std::int64_t l) { return kernel[static_cast<std::size_t>(((i + L) * side + (j + L)) * side + (l + L))]; };
  // composed first: per point, the read stencil of component c and the curl's difference along the third axis are applied to the kernel ONCE over the box of
  // deposit nodes its elements reach (table G_{c,a}(n), the field at the point of a unit potential on edge n of axis a); an element then costs its deposit's
  // eight nodes for each of the six (c, a) pairs: 48 table reads, against 768 kernel reads stencil by stencil. The read stencil is a product of one-axis
  // weights, so its table is three passes of two taps over the kernel box.
  std::vector<double> out(3 * P, 0.0);
  core::forRanges(static_cast<std::int64_t>(P), core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    std::vector<double> box, pass, smoothed, table[3][3];
    // the deposit of element e along axis a: its lower node and the fractions (depositOne's trilinear stencil among the edge midpoints of axis a)
    const auto deposit = [&](std::size_t e, int a, std::int64_t base[3], double t[3]) {
      for (int y = 0; y < 3; ++y) {
        const double f = (centres[3 * e + static_cast<std::size_t>(y)] / kMetre - g.origin[y] - (y == a ? g.spacing[a] / 2 : 0)) / g.spacing[y];
        base[y] = static_cast<std::int64_t>(std::floor(f));
        t[y] = f - static_cast<double>(base[y]);
      }
    };
    for (std::int64_t q = begin; q < end; ++q) {
      const std::int64_t first = start[static_cast<std::size_t>(q)], last = start[static_cast<std::size_t>(q) + 1];
      if (first == last) continue;
      const double* x = &at[3 * static_cast<std::size_t>(q)];
      // the box of deposit nodes the listed elements reach (every axis' deposit, both nodes of each stencil)
      constexpr std::int64_t kNone = std::numeric_limits<std::int64_t>::max();
      std::int64_t lo[3] = {kNone, kNone, kNone}, hi[3] = {-kNone, -kNone, -kNone};
      for (std::int64_t k = first; k < last; ++k) {
        const std::size_t e = static_cast<std::size_t>(items[static_cast<std::size_t>(k)]);
        for (int a = 0; a < 3; ++a) {
          if (moments[3 * e + static_cast<std::size_t>(a)] == 0) continue;
          std::int64_t base[3];
          double t[3];
          deposit(e, a, base, t);
          for (int y = 0; y < 3; ++y) { lo[y] = std::min(lo[y], base[y]); hi[y] = std::max(hi[y], base[y] + 1); }
        }
      }
      if (lo[0] > hi[0]) continue;
      const std::int64_t nb[3] = {hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1};
      const std::size_t boxSize = static_cast<std::size_t>(nb[0] * nb[1] * nb[2]);
      for (int c = 0; c < 3; ++c) {
        // the read of component c: its lower face and one-axis weights (trilinear on its staggered sub-lattice, clamped as readAtPoints does)
        const Block b = faceBlock(g, c);
        const auto s = spanning(c);
        std::int64_t faceBase[3];
        double w[3][2];
        for (int y = 0; y < 3; ++y) {
          const double shift = (y == s[0] || y == s[1]) ? g.spacing[y] / 2 : 0;
          const double f = (x[y] - g.origin[y] - shift) / g.spacing[y];
          const std::int64_t lastFace = b.dims[y] - 1;
          double t = 0;
          faceBase[y] = 0;
          if (lastFace > 0) {
            const double clamped = std::clamp(f, 0.0, static_cast<double>(lastFace));
            faceBase[y] = std::min<std::int64_t>(static_cast<std::int64_t>(std::floor(clamped)), lastFace - 1);
            t = clamped - static_cast<double>(faceBase[y]);
          }
          w[y][0] = 1 - t;
          w[y][1] = t;   // 0 on an axis of one face: its upper tap adds nothing
        }
        // smoothed(m) = sum_u w(u) K(m + u) for offsets m = faceBase - n, n in the box; one more along each axis for the curl's far edge
        const std::int64_t ns[3] = {nb[0] + 1, nb[1] + 1, nb[2] + 1}, nk[3] = {nb[0] + 2, nb[1] + 2, nb[2] + 2};
        const std::int64_t mlo[3] = {faceBase[0] - hi[0], faceBase[1] - hi[1], faceBase[2] - hi[2]};
        box.resize(static_cast<std::size_t>(nk[0] * nk[1] * nk[2]));
        for (std::int64_t i = 0; i < nk[0]; ++i)
          for (std::int64_t j = 0; j < nk[1]; ++j)
            for (std::int64_t l = 0; l < nk[2]; ++l) box[static_cast<std::size_t>((i * nk[1] + j) * nk[2] + l)] = K(mlo[0] + i, mlo[1] + j, mlo[2] + l);
        pass.resize(static_cast<std::size_t>(ns[0] * nk[1] * nk[2]));
        for (std::int64_t i = 0; i < ns[0]; ++i)
          for (std::int64_t r = 0; r < nk[1] * nk[2]; ++r)
            pass[static_cast<std::size_t>(i * nk[1] * nk[2] + r)] = w[0][0] * box[static_cast<std::size_t>(i * nk[1] * nk[2] + r)] + w[0][1] * box[static_cast<std::size_t>((i + 1) * nk[1] * nk[2] + r)];
        box.resize(static_cast<std::size_t>(ns[0] * ns[1] * nk[2]));
        for (std::int64_t i = 0; i < ns[0]; ++i)
          for (std::int64_t j = 0; j < ns[1]; ++j)
            for (std::int64_t l = 0; l < nk[2]; ++l)
              box[static_cast<std::size_t>((i * ns[1] + j) * nk[2] + l)] = w[1][0] * pass[static_cast<std::size_t>((i * nk[1] + j) * nk[2] + l)] + w[1][1] * pass[static_cast<std::size_t>((i * nk[1] + j + 1) * nk[2] + l)];
        smoothed.resize(static_cast<std::size_t>(ns[0] * ns[1] * ns[2]));
        for (std::int64_t i = 0; i < ns[0]; ++i)
          for (std::int64_t j = 0; j < ns[1]; ++j)
            for (std::int64_t l = 0; l < ns[2]; ++l)
              smoothed[static_cast<std::size_t>((i * ns[1] + j) * ns[2] + l)] = w[2][0] * box[static_cast<std::size_t>((i * ns[1] + j) * nk[2] + l)] + w[2][1] * box[static_cast<std::size_t>((i * ns[1] + j) * nk[2] + l + 1)];
        // G_{c,a}(n) = sign (smoothed(faceBase - n) - smoothed(faceBase - n + e_other)) h_a / (h_s0 h_s1): d1's circulation of the face normal to c
        for (const int a : {s[0], s[1]}) {
          const int other = s[0] == a ? s[1] : s[0];
          const double coefficient = (s[0] == a ? 1.0 : -1.0) * hm[a] / (hm[s[0]] * hm[s[1]]);
          const std::int64_t step = other == 0 ? ns[1] * ns[2] : other == 1 ? ns[2] : 1;
          std::vector<double>& G = table[c][a];
          G.resize(boxSize);
          for (std::int64_t i = 0; i < nb[0]; ++i)
            for (std::int64_t j = 0; j < nb[1]; ++j)
              for (std::int64_t l = 0; l < nb[2]; ++l) {
                // offset index of m = faceBase - n is hi - n
                const std::int64_t near = ((nb[0] - 1 - i) * ns[1] + (nb[1] - 1 - j)) * ns[2] + (nb[2] - 1 - l);
                G[static_cast<std::size_t>((i * nb[1] + j) * nb[2] + l)] = coefficient * (smoothed[static_cast<std::size_t>(near)] - smoothed[static_cast<std::size_t>(near + step)]);
              }
        }
      }
      // each element: its deposit's eight nodes of each axis read from the two tables of that axis
      double B[3] = {0, 0, 0};
      for (std::int64_t k = first; k < last; ++k) {
        const std::size_t e = static_cast<std::size_t>(items[static_cast<std::size_t>(k)]);
        for (int a = 0; a < 3; ++a) {
          const double m = moments[3 * e + static_cast<std::size_t>(a)];
          if (m == 0) continue;
          std::int64_t base[3];
          double t[3];
          deposit(e, a, base, t);
          const std::int64_t origin = ((base[0] - lo[0]) * nb[1] + (base[1] - lo[1])) * nb[2] + (base[2] - lo[2]);
          const int c0 = (a + 1) % 3, c1 = (a + 2) % 3;
          const double* G0 = table[c0][a].data() + origin;
          const double* G1 = table[c1][a].data() + origin;
          double sum0 = 0, sum1 = 0;
          for (int corner = 0; corner < 8; ++corner) {
            const int up0 = corner & 1, up1 = (corner >> 1) & 1, up2 = (corner >> 2) & 1;
            const double u = (up0 ? t[0] : 1 - t[0]) * (up1 ? t[1] : 1 - t[1]) * (up2 ? t[2] : 1 - t[2]);
            const std::int64_t o = (up0 * nb[1] + up1) * nb[2] + up2;
            sum0 += u * G0[o];
            sum1 += u * G1[o];
          }
          B[c0] += scale * m * sum0;
          B[c1] += scale * m * sum1;
        }
      }
      for (int c = 0; c < 3; ++c) out[3 * static_cast<std::size_t>(q) + static_cast<std::size_t>(c)] = B[c];
    }
  });
  return out;
}

Streamlines streamlines(const Lattice& g, const std::vector<double>& values, Measure m, const std::vector<double>& seeds, double step, int maxSteps,
                        double stopFraction) {
  check(g, "streamlines");
  if (m == Measure::Point) throw std::invalid_argument("streamlines: a form of degree 1 or 2 (a vector at a point)");
  checkSize(values.size(), m == Measure::Face ? faces(g) : edges(g), "streamlines", "form");
  if (seeds.size() % 3 != 0 || !(step > 0) || maxSteps < 1 || !(stopFraction >= 0))
    throw std::invalid_argument("streamlines: seeds [S x 3], a step above 0, at least one step, a stop fraction at least 0");
  const double lo[3] = {g.origin[0], g.origin[1], g.origin[2]};
  const double hi[3] = {g.origin[0] + (g.counts[0] - 1) * g.spacing[0], g.origin[1] + (g.counts[1] - 1) * g.spacing[1], g.origin[2] + (g.counts[2] - 1) * g.spacing[2]};
  const auto inside = [&](const double* x) { return x[0] >= lo[0] && x[0] <= hi[0] && x[1] >= lo[1] && x[1] <= hi[1] && x[2] >= lo[2] && x[2] <= hi[2]; };
  const auto field = [&](const double* x, double* v) { densityAt(g, values, m, x, v); return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
  Streamlines out;
  const std::size_t ns = seeds.size() / 3;
  for (std::size_t s = 0; s < ns; ++s) {
    const double* seed = &seeds[3 * s];
    double v[3];
    const double start = field(seed, v);
    if (!(start > 0) || !inside(seed)) continue;
    std::vector<double> half[2];
    std::vector<double> mags[2];
    bool closed = false;
    for (int way = 0; way < 2 && !closed; ++way) {
      const double sense = way == 0 ? 1 : -1;
      double x[3] = {seed[0], seed[1], seed[2]};
      for (int n = 0; n < maxSteps; ++n) {
        double a[3];
        const double ma = field(x, a);
        if (!(ma > stopFraction * start) || ma == 0) break;
        double mid[3];
        for (int c = 0; c < 3; ++c) mid[c] = x[c] + sense * 0.5 * step * a[c] / ma;
        double bvec[3];
        const double mb = field(mid, bvec);
        if (mb == 0) break;
        for (int c = 0; c < 3; ++c) x[c] += sense * step * bvec[c] / mb;
        if (!inside(x)) break;
        double here[3];
        const double mh = field(x, here);
        half[way].insert(half[way].end(), {x[0], x[1], x[2]});
        mags[way].push_back(mh);
        const double back = std::sqrt((x[0] - seed[0]) * (x[0] - seed[0]) + (x[1] - seed[1]) * (x[1] - seed[1]) + (x[2] - seed[2]) * (x[2] - seed[2]));
        if (n > 8 && back < step) { closed = true; break; }
      }
    }
    // the backward half reversed, the seed, the forward half: one line
    const std::int32_t id = static_cast<std::int32_t>(s);
    for (std::size_t k = mags[1].size(); k-- > 0;) {
      out.positions.insert(out.positions.end(), {half[1][3 * k], half[1][3 * k + 1], half[1][3 * k + 2]});
      out.magnitude.push_back(mags[1][k]);
      out.line.push_back(id);
    }
    out.positions.insert(out.positions.end(), {seed[0], seed[1], seed[2]});
    out.magnitude.push_back(start);
    out.line.push_back(id);
    for (std::size_t k = 0; k < mags[0].size(); ++k) {
      out.positions.insert(out.positions.end(), {half[0][3 * k], half[0][3 * k + 1], half[0][3 * k + 2]});
      out.magnitude.push_back(mags[0][k]);
      out.line.push_back(id);
    }
    if (closed) {   // the loop closed on itself: end at the seed
      out.positions.insert(out.positions.end(), {seed[0], seed[1], seed[2]});
      out.magnitude.push_back(start);
      out.line.push_back(id);
    }
  }
  return out;
}

}  // namespace nxr::geometry::lattice_conduction
