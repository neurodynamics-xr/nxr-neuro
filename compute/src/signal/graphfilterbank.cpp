// nxr::spectral::graphfilterbank — see include/nxr/filterbank.h and docs/specs/2026-11-10-filterbanks.md.
// Ported line for line from Rheome (@graphfilterbank/private/designbank.m, +graphtransform/{eigen,chebyshev}.m,
// +filters/frame_{gains,bounds,analysis,synthesis}.m) and checked against nxr's filters.frames and the Studio's dyadicFrame.ts.
#include "nxr/signal/graphfilterbank.h"
#include "nxr/signal/shapes.h"
#include "nxr/signal/timefilterbank.h"

#include <Eigen/Cholesky>
#include <Spectra/MatOp/SparseCholesky.h>
#include <Spectra/MatOp/SparseSymMatProd.h>
#include <Spectra/SymGEigsSolver.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace nxr::spectral::graphfilterbank {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kUsable = 4.744;   // (1 + u)e^(−u) = 0.05: a member's mass beyond λmax under 5 %

// MATLAB's logspace(log10(a), log10(b), n): 10.^linspace — the last point exactly b.
std::vector<double> logspace(double a, double b, int n) {
    std::vector<double> v(static_cast<std::size_t>(n));
    const double la = std::log10(a), lb = std::log10(b);
    for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = std::pow(10.0, i == n - 1 ? lb : la + i * (lb - la) / (n - 1));
    return v;
}

Member plain(Role role, double t, graphtransforms::Gain g) { Member m; m.role = role; m.scale = t; m.gain = std::move(g); return m; }
// a member that IS a library shape at its parameters: its gain evaluates the shape, and the member names it
Member named(Role role, double t, const std::string& shape, const shapes::Parameters& parameters) {
    Member m = plain(role, t, shapes::gainOf(shape, parameters)); m.shape = shape; m.parameters = parameters; return m;
}

}  // namespace

// ── Range ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

Range Range::fromLmax(double lmax) { Range r; r.lmax = lmax; return r; }
Range Range::fromLimits(double lmin, double lmax) { Range r; r.lmin = lmin; r.lmax = lmax; return r; }
Range Range::fromSpectrum(const Eigen::VectorXd& lambda) {
    Range r;
    r.lambda = lambda;
    std::sort(r.lambda.data(), r.lambda.data() + r.lambda.size());
    if (r.lambda.size() == 0) throw std::invalid_argument("filterbank: empty spectrum");
    r.lmax = r.lambda(r.lambda.size() - 1);
    for (Eigen::Index i = 0; i < r.lambda.size(); ++i)
        if (r.lambda(i) > r.lmax * 1e-12) { r.lmin = r.lambda(i); break; }
    return r;
}

// ── design (Rheome designbank) ───────────────────────────────────────────────────────────────────────────────────────────

GraphFilterbank design(Family family, const Range& range, const DesignOptions& o) {
    const double lmax = range.lmax, lmin = range.lmin;
    if (!std::isnan(lmin) && lmin < 0)
        throw std::invalid_argument("filterbank::design: the spectral range is SIGNED; mexhat and heat diverge for lambda < 0 — square the operator (D^2 is PSD)");
    if (!std::isfinite(lmax) || lmax <= 0) throw std::invalid_argument("filterbank::design: lmax must be finite and positive");
    if (!std::isnan(lmin) && lmax <= lmin) throw std::invalid_argument("filterbank::design: invalid range");
    if (o.numFilters != 0 && o.numFilters < 2) throw std::invalid_argument("filterbank::design: numFilters must be 0 or >= 2");
    if (o.voices < 1 || o.voices > 48) throw std::invalid_argument("filterbank::design: voices must be in [1, 48]");

    double tmin, tmax;
    if (o.scaleLimits) {
        tmin = o.scaleLimits->first; tmax = o.scaleLimits->second;
        if (!(tmin > 0 && tmax > tmin)) throw std::invalid_argument("filterbank::design: scaleLimits must be [lo hi], positive and increasing");
    } else {
        // λmin of 0 carries no scale (the DC mode): fall back to the lpFactor rule rather than t_max = Inf.
        const double lminEff0 = (std::isnan(lmin) || lmin <= 0) ? lmax / o.lpFactor : lmin;
        tmin = o.fineLimit == FineLimit::Basis ? 1.0 / lmax : kUsable / lmax;
        tmax = 2.0 / lminEff0;
    }
    const double lminEff = 2.0 / tmax;
    const int V = o.voices;

    GraphFilterbank b;
    b.lmax = lmax; b.lmin = lmin; b.lpFactor = o.lpFactor; b.lambda = range.lambda;

    switch (family) {
    case Family::Itersine: {
        b.kind = "itersine";
        const int Nf = o.numFilters ? o.numFilters : 8;
        const double overlap = 2, scale = lmax / (Nf - overlap + 1) * overlap;
        auto kf = [](double x) { return shapes::itersine(2 * x); };   // the itersine window on |x| ≤ 1/2
        for (int ii = 1; ii <= Nf; ++ii)
            b.members.push_back(plain(Role::Member, kNaN, [=](double l) { return kf(l / scale - (ii - overlap / 2) / overlap) / std::sqrt(overlap) * std::sqrt(2.0); }));
        b.total = 1.0;   // exact on [0, λmax]: neighbours half a window apart, sin² + cos² = 1
        break;
    }
    case Family::LogItersine: {
        b.kind = "logitersine";
        const double kTop = std::sqrt(lmax), kMin = std::sqrt(std::max(lminEff, kEps));
        const int J = std::max(1, static_cast<int>(std::floor(V * std::log2(kTop / kMin))));
        auto xi = [=](double l) { return V * std::log2(std::max(std::sqrt(l), std::numeric_limits<double>::min()) / kTop); };
        auto w = [](double u) { return shapes::itersine(u); };
        b.members.resize(static_cast<std::size_t>(J) + 2);
        b.members[0] = plain(Role::Scaling, kNaN, [=](double l) { const double x = xi(l); const double ww = w(x + J);
            return x < -J ? std::sqrt(std::max(1 - ww * ww, 0.0)) : 0.0; });   // 1 at λ = 0 (ξ → −∞)
        for (int jj = 1; jj <= J; ++jj)   // ascending in k: coarse first
            b.members[static_cast<std::size_t>(J + 1 - jj)] = plain(Role::Member, kNaN, [=](double l) { return w(xi(l) + jj); });
        b.members.back() = plain(Role::Top, kNaN, [=](double l) { const double x = xi(l); const double ww = w(x + 1);
            return x > -1 ? std::sqrt(std::max(1 - ww * ww, 0.0)) : 0.0; });
        b.total = 1.0;
        break;
    }
    case Family::MexHat: {
        b.kind = "mexhat";
        if (tmax <= tmin) throw std::invalid_argument("filterbank::design: t_min exceeds t_max (the coarse end is finer than the fine end)");
        const int Nf = o.numFilters ? o.numFilters : std::max(2, static_cast<int>(std::round(V * std::log2(std::sqrt(tmax / tmin)))) + 1);
        const auto tw = logspace(tmin, tmax, Nf);
        // GSPBox's scaling function: quartic roll-off at 1.2x the wavelet peak
        b.members.push_back(named(Role::Scaling, kNaN, "gsp_scaling", {{"lmin", lminEff}}));
        for (double t : tw) b.members.push_back(named(Role::Wavelet, t, "mexhat_scale", {{"t", t}}));
        break;
    }
    case Family::Heat: {
        b.kind = "heat";
        // the fine end pinned at 1/λmax regardless of the policy, one octave coarser at the top
        const double tTop = 2 * tmax;
        const int n = o.numFilters ? o.numFilters : std::max(2, static_cast<int>(std::round(V * std::log2(std::sqrt(tTop / tmin)))) + 1);
        const auto tw = logspace(tTop, tmin, n);
        for (double t : tw) b.members.push_back(named(Role::Member, t, "heat", {{"t", t}}));
        break;
    }
    }
    return b;
}

// ── Meyer's dyadic frame (the Studio, nxr) ───────────────────────────────────────────────────────────────────────────────

GraphFilterbank dyadic(const std::vector<double>& edges, double h) {
    if (!(h > 0)) throw std::invalid_argument("filterbank::dyadic: halfWidth must be positive");
    GraphFilterbank b = dyadic(edges, std::vector<double>(edges.size(), h));
    b.halfWidth = h;
    return b;
}

GraphFilterbank dyadic(const std::vector<double>& edges, const std::vector<double>& halfWidths) {
    if (halfWidths.size() != edges.size()) throw std::invalid_argument("filterbank::dyadic: one half-width an edge");
    for (const double w : halfWidths)
        if (!(w > 0)) throw std::invalid_argument("filterbank::dyadic: halfWidth must be positive");
    for (std::size_t k = 1; k < edges.size(); ++k) {
        if (!(edges[k] > edges[k - 1])) throw std::invalid_argument("filterbank::dyadic: edges must ascend");
        if (std::log2(edges[k] / edges[k - 1]) < halfWidths[k - 1] + halfWidths[k] - 1e-9)
            throw std::invalid_argument("filterbank::dyadic: edges closer than their two half-widths — the transitions would overlap");
    }
    GraphFilterbank b; b.kind = "meyer"; b.total = 1.0; b.edges = edges; b.halfWidths = halfWidths;
    const double inf = std::numeric_limits<double>::infinity();
    auto add = [&](Role r, double lo, double hi, double rise, double fall, double level) {
        Member m; m.role = r; m.lo = lo; m.hi = hi; m.level = level;
        // a rise at lo and a fall at hi, each with its own edge's half-width (equal half-widths: meyerBand(x, lo, hi, h))
        m.gain = [=](double x) { return shapes::meyerBand(x, lo, inf, rise) * shapes::meyerBand(x, 0.0, hi, fall); };
        if (rise == fall || lo <= 0 || !std::isfinite(hi)) {   // one half-width where both edges are: the library's meyer_band
            m.shape = "meyer_band"; m.parameters = {{"lo", lo}, {"hi", hi}, {"half_width", lo <= 0 ? fall : rise}};
        }
        b.members.push_back(std::move(m));
    };
    if (edges.empty()) {   // no edge: a one-member bank, the all-pass filter [0, inf) (a filterbank with one member is a filter)
        add(Role::Top, 0.0, inf, 1.0, 1.0, 0);
        return b;
    }
    add(Role::Scaling, 0.0, edges[0], 1.0, halfWidths[0], 0);
    for (std::size_t k = 1; k < edges.size(); ++k) add(Role::Wavelet, edges[k - 1], edges[k], halfWidths[k - 1], halfWidths[k], static_cast<double>(k));
    add(Role::Top, edges.back(), inf, halfWidths.back(), 1.0, static_cast<double>(edges.size()));
    return b;
}

GraphFilterbank shapeBank(const std::string& shape, const std::vector<shapes::Parameters>& members) {
    if (members.empty()) throw std::invalid_argument("filterbank::shapeBank: at least one member (one member: a filter)");
    GraphFilterbank b; b.kind = shape;
    for (const auto& p : members) {
        const auto t = p.find("t");
        b.members.push_back(named(Role::Member, t == p.end() ? kNaN : t->second, shape, p));
    }
    return b;
}

GraphFilterbank weyl(double area, int levels, double h) {
    if (!(area > 0) || levels < 1) throw std::invalid_argument("filterbank::weyl: an area and at least one level");
    std::vector<double> e;
    for (int j = 0; j < levels; ++j) e.push_back(4 * kPi * std::pow(2.0, j) / area);
    return dyadic(e, h);
}

GraphFilterbank rank(int levels, double h) {
    if (levels < 1) throw std::invalid_argument("filterbank::rank: at least one level");
    std::vector<double> e;
    for (int j = 0; j < levels; ++j) e.push_back(std::pow(2.0, j) + 0.5);
    return dyadic(e, h);
}

Eigen::VectorXd rankCoordinates(const Eigen::VectorXd& lam, int mult) {
    std::vector<Eigen::Index> order(static_cast<std::size_t>(lam.size()));
    for (Eigen::Index i = 0; i < lam.size(); ++i) order[static_cast<std::size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](Eigen::Index a, Eigen::Index b) { return std::abs(lam(a)) < std::abs(lam(b)); });
    Eigen::VectorXd out(lam.size());
    for (std::size_t r = 0; r < order.size(); ++r) out(order[r]) = static_cast<double>(r / static_cast<std::size_t>(mult) + 1);
    return out;
}

namespace {
// the integral of g² over [a, b] by Simpson's rule
double gainEnergy(const graphtransforms::Gain& g, double a, double b) {
    if (!(b > a)) return 0.0;
    constexpr int n = 4096;
    const double h = (b - a) / n;
    double s = 0;
    for (int i = 0; i <= n; ++i) {
        const double v = g(a + i * h);
        s += (i == 0 || i == n ? 1.0 : (i % 2 ? 4.0 : 2.0)) * v * v;
    }
    return s * h / 3;
}
}  // namespace

std::vector<double> coverage(const GraphFilterbank& bank, double top, double solvedTop) {
    if (!(top > 0)) throw std::invalid_argument("filterbank::coverage: the domain's top must be positive");
    const bool meyer = bank.kind == "meyer" && bank.halfWidths.size() == bank.edges.size();
    const std::size_t edges = bank.edges.size();
    std::vector<double> out;
    for (std::size_t k = 0; k < bank.members.size(); ++k) {
        const Member& m = bank.members[k];
        const double lo = meyer && k ? m.lo * std::exp2(-bank.halfWidths[k - 1]) : 0.0;
        const double end = meyer && k < edges ? std::min(m.hi * std::exp2(bank.halfWidths[k]), top) : top;
        const double total = gainEnergy(m.gain, lo, end);
        out.push_back(total > 0 ? gainEnergy(m.gain, lo, std::min(end, solvedTop)) / total : (lo <= solvedTop ? 1.0 : 0.0));
    }
    return out;
}

// ── the frame ────────────────────────────────────────────────────────────────────────────────────────────────────────────

Eigen::MatrixXd gains(const GraphFilterbank& bank, const Eigen::VectorXd& lambda) {
    Eigen::MatrixXd H(lambda.size(), bank.size());
    for (int m = 0; m < bank.size(); ++m)
        for (Eigen::Index i = 0; i < lambda.size(); ++i) H(i, m) = bank.members[static_cast<std::size_t>(m)].gain(lambda(i));
    return H;
}

double dualFloor(const Eigen::MatrixXd& S) { return 1e-12 * (S.size() ? S.maxCoeff() : 0.0); }

Eigen::MatrixXd dualOfGains(const Eigen::MatrixXd& G) {
    const Eigen::VectorXd S = G.array().square().rowwise().sum();
    const double floor = dualFloor(S);
    Eigen::MatrixXd D = G;
    for (Eigen::Index i = 0; i < S.size(); ++i) {
        if (S(i) <= floor) D.row(i).setZero(); else D.row(i) /= S(i);
    }
    return D;
}

Eigen::MatrixXd dualGains(const GraphFilterbank& bank, const Eigen::VectorXd& lambda) { return dualOfGains(gains(bank, lambda)); }

Bounds boundsOfFrameOperator(const Eigen::MatrixXd& S, const Eigen::Array<bool, Eigen::Dynamic, Eigen::Dynamic>& counted, double uncoveredAbsolute, double uncoveredRelative) {
    if (counted.size() != 0 && (counted.rows() != S.rows() || counted.cols() != S.cols())) throw std::invalid_argument("boundsOfFrameOperator: `counted` has the shape of the frame operator, or is empty");
    double A = std::numeric_limits<double>::infinity(), B = 0;
    Eigen::Index count = 0;
    for (Eigen::Index j = 0; j < S.cols(); ++j)
        for (Eigen::Index i = 0; i < S.rows(); ++i) {
            if (counted.size() != 0 && !counted(i, j)) continue;
            A = std::min(A, S(i, j)); B = std::max(B, S(i, j)); ++count;
        }
    const double threshold = uncoveredAbsolute + uncoveredRelative * std::max(B, std::numeric_limits<double>::min());
    Eigen::Index uncovered = 0;
    for (Eigen::Index j = 0; j < S.cols(); ++j)
        for (Eigen::Index i = 0; i < S.rows(); ++i) {
            if (counted.size() != 0 && !counted(i, j)) continue;
            if (S(i, j) <= threshold) ++uncovered;
        }
    Bounds b;
    b.A = A; b.B = B; b.tightness = B / std::max(A, kEps);
    b.uncovered = count > 0 ? static_cast<double>(uncovered) / static_cast<double>(count) : 0.0;
    return b;
}

bool isTight(const Bounds& bounds, double tolerance) { return std::abs(bounds.B / std::max(bounds.A, kEps) - 1) <= tolerance; }

Bounds framebounds(const GraphFilterbank& bank, const Eigen::VectorXd& lambda) {
    const Eigen::MatrixXd S = gains(bank, lambda).array().square().rowwise().sum().matrix();
    return boundsOfFrameOperator(S, {}, 0.0, kEps);
}

Bounds framebounds(const GraphFilterbank& bank) {
    if (bank.lambda.size()) return framebounds(bank, bank.lambda);
    if (!(bank.lmax > 0)) throw std::invalid_argument("filterbank::bounds: the bank has no spectral range; pass the spectrum");
    return framebounds(bank, Eigen::VectorXd::LinSpaced(512, 0.0, bank.lmax));
}

bool isframetight(const GraphFilterbank& bank, double tol) { return isTight(framebounds(bank), tol); }

Eigen::VectorXd scales(const GraphFilterbank& bank) {
    Eigen::VectorXd t(bank.size());
    for (int m = 0; m < bank.size(); ++m) t(m) = bank.members[static_cast<std::size_t>(m)].scale;
    return t;
}
Eigen::VectorXd widths(const GraphFilterbank& bank) { return (2 * scales(bank).array()).sqrt(); }

Eigen::VectorXd centerWavenumbers(const GraphFilterbank& bank) {
    if (!(bank.lmax > 0)) throw std::invalid_argument("filterbank::centerWavenumbers: the bank has no spectral range");
    const double lo = std::max(std::isnan(bank.lmin) ? bank.lmax / bank.lpFactor : bank.lmin, kEps);
    const Eigen::VectorXd lg = Eigen::VectorXd::LinSpaced(512, lo, bank.lmax);
    const Eigen::MatrixXd H = gains(bank, lg).cwiseAbs();
    Eigen::VectorXd k = Eigen::VectorXd::Zero(bank.size());
    for (int m = 0; m < bank.size(); ++m) {
        const double s = H.col(m).sum();
        if (s > 0) k(m) = std::sqrt(lg.cwiseProduct(H.col(m)).sum() / s);
    }
    return k;
}

Eigen::VectorXd massLost(const GraphFilterbank& bank) {
    Eigen::VectorXd v = Eigen::VectorXd::Zero(bank.size());
    if (bank.kind == "mexhat") {
        for (int m = 1; m < bank.size(); ++m) { const double u = bank.members[static_cast<std::size_t>(m)].scale * bank.lmax; v(m) = (1 + u) * std::exp(-u); }
        // the scaling function is a quartic roll-off, not an exponential: integrate it (trapezoid on 4096 points of [0, 6 λmax])
        const int N = 4096; double beyond = 0, all = 0;
        for (int i = 0; i + 1 < N; ++i) {
            const double l0 = 6 * bank.lmax * i / (N - 1), l1 = 6 * bank.lmax * (i + 1) / (N - 1);
            const double g0 = std::abs(bank.members[0].gain(l0)), g1 = std::abs(bank.members[0].gain(l1));
            all += 0.5 * (g0 + g1) * (l1 - l0);
            if (l0 > bank.lmax && l1 > bank.lmax) beyond += 0.5 * (g0 + g1) * (l1 - l0);   // Rheome: trapz over the samples with λ > λmax
        }
        v(0) = beyond / std::max(all, kEps);
    } else if (bank.kind == "heat") {
        for (int m = 0; m < bank.size(); ++m) v(m) = std::exp(-bank.members[static_cast<std::size_t>(m)].scale * bank.lmax);
    } else if (bank.kind == "meyer") {
        v.setConstant(kNaN);
    }
    return v;
}

Family familyOf(const std::string& name) {
    if (name == "mexhat") return Family::MexHat;
    if (name == "heat") return Family::Heat;
    if (name == "itersine") return Family::Itersine;
    if (name == "logitersine") return Family::LogItersine;
    throw std::invalid_argument("graph bank family '" + name + "' is not one of mexhat, heat, itersine, logitersine, meyer, weyl, rank");
}

GraphFilterbank graphBank(const NamedBank& b) {
    if ((b.family == "meyer" || b.family == "weyl" || b.family == "rank") && !b.halfWidth)
        throw std::invalid_argument("graph bank " + b.family + ": the transition half-width (octaves) is stated; it has no default");
    if (b.family == "meyer") return dyadic(b.edges, *b.halfWidth);
    if (b.family == "weyl") return weyl(b.area, b.levels, *b.halfWidth);
    if (b.family == "rank") return rank(b.levels, *b.halfWidth);
    return design(familyOf(b.family), b.range, b.options);
}

}  // namespace nxr::spectral::graphfilterbank
