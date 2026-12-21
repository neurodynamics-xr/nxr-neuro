#include "nxr/signal/wavelet.h"
#include "nxr/signal/fourier.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace nxr::spectral::timefilterbank {
using Eigen::MatrixXcd; using Eigen::MatrixXd; using Eigen::VectorXd;

// ── the Fourier primitives of a bank's grid (declared in wavelet.h) ────────────────────────────────────────────────────────────────────────────────────────────────────────

static void requireBankSides(const TimeFilterbank& b, Sides s, const char* what) {
    if (b.sides != s) throw std::invalid_argument(std::string("timebank::") + what + (s == Sides::Analytic ? ": needs an analytic bank" : ": needs a two-sided bank"));
}

MatrixXcd spectrum(const TimeFilterbank& b, const MatrixXd& x) {
    if (static_cast<std::size_t>(x.rows()) > b.nfft) throw std::invalid_argument("timebank: the record is longer than the bank's grid");
    MatrixXd xp = MatrixXd::Zero(static_cast<Eigen::Index>(b.nfft), x.cols());
    xp.topRows(x.rows()) = x;
    if (b.sides == Sides::Analytic) return rfft(xp);
    return fft(xp.cast<cd>());
}

MatrixXcd spectrum(const TimeFilterbank& b, const MatrixXcd& x) {
    if (b.sides == Sides::Analytic)
        throw std::invalid_argument("timebank: an ANALYTIC bank is one-sided and cannot take a complex signal (it would drop its negative frequencies silently); "
                                    "use a two-sided bank, or pass the real signal");
    if (static_cast<std::size_t>(x.rows()) > b.nfft) throw std::invalid_argument("timebank: the record is longer than the bank's grid");
    MatrixXcd xp = MatrixXcd::Zero(static_cast<Eigen::Index>(b.nfft), x.cols());
    xp.topRows(x.rows()) = x;
    return fft(xp);
}

MatrixXcd filterSpectrum(const TimeFilterbank& b, const VectorXd& g, const MatrixXcd& X) {
    if (g.size() != X.rows()) throw std::invalid_argument("timebank::filterSpectrum: one gain per bin");
    MatrixXcd Y = MatrixXcd::Zero(static_cast<Eigen::Index>(b.nfft), X.cols());
    for (Eigen::Index j = 0; j < X.cols(); ++j)
        for (Eigen::Index k = 0; k < X.rows(); ++k) Y(k, j) = X(k, j) * g(k);
    return ifft(Y);
}

MatrixXcd coefficientSpectrum(const TimeFilterbank& b, const MatrixXcd& W) {
    MatrixXcd S = fft(W);
    return b.sides == Sides::Analytic ? MatrixXcd(S.topRows(static_cast<Eigen::Index>(rfftBins(b.nfft)))) : S;
}

MatrixXd inverseReal(const TimeFilterbank& b, const MatrixXcd& S, std::size_t n) {
    requireBankSides(b, Sides::Analytic, "inverseReal");
    return irfft(S, b.nfft).topRows(static_cast<Eigen::Index>(n));
}

MatrixXcd inverseComplex(const TimeFilterbank& b, const MatrixXcd& S, std::size_t n) {
    requireBankSides(b, Sides::TwoSided, "inverseComplex");
    return ifft(S).topRows(static_cast<Eigen::Index>(n));
}

}  // namespace nxr::spectral::timefilterbank

namespace nxr::spectral {
using Eigen::MatrixXcd; using Eigen::MatrixXd; using Eigen::VectorXcd; using Eigen::VectorXd;
using cd = std::complex<double>;
using i64 = std::int64_t;
static constexpr double kPi = 3.14159265358979323846;

// ── full rate (the bodies of timefilterbank::analysis, synthesis, ...: moved, not edited) ───────────────────────────────

namespace tb = spectral::timefilterbank;

static void requireSides(const tb::TimeFilterbank& b, tb::Sides s, const char* what) {
    if (b.sides != s) throw std::invalid_argument(std::string("wt: ") + what + (s == tb::Sides::Analytic ? ": needs an analytic bank" : ": needs a two-sided bank"));
}
// the bins of an analytic grid that are real and unmirrored: DC, and Nyquist for an even length
static bool isEdgeBin(const tb::TimeFilterbank& b, Eigen::Index k) {
    return b.sides == tb::Sides::Analytic && (k == 0 || (b.nfft % 2 == 0 && static_cast<std::size_t>(k) == b.nfft / 2));
}

// ONE member's gains on the bins of a `transform`-sample grid at the bank's rate: the continuous design masked to the member's support (its interval in Hz on the bank's grid),
// trimmed to the bins where the gain is above 1e-16 of its peak (a Meyer band's nominal support runs to Nyquist). lo > hi: the member has no bin there.
struct MemberGain { i64 lo = 0, hi = -1; VectorXd g; };
static MemberGain memberGain(const tb::TimeFilterbank& b, int member, i64 transform, const char* who) {
    requireSides(b, tb::Sides::Analytic, who);
    if (member < 0 || member >= b.size()) throw std::invalid_argument(std::string(who) + ": no member " + std::to_string(member));
    if (transform < 2) throw std::invalid_argument(std::string(who) + ": the transform has " + std::to_string(transform) + " samples");
    const i64 N = transform;
    const double df = b.fs / static_cast<double>(N), nf = static_cast<double>(N) / static_cast<double>(b.nfft);
    i64 lo = static_cast<i64>(std::ceil(static_cast<double>(b.support[static_cast<std::size_t>(member)].first) * nf - 1e-9));
    i64 hi = static_cast<i64>(std::floor(static_cast<double>(b.support[static_cast<std::size_t>(member)].second) * nf + 1e-9));
    hi = std::min<i64>(hi, N / 2); if (hi < lo) lo = hi = std::min<i64>(lo, N / 2);
    const tb::Gain1& gain = b.members[static_cast<std::size_t>(member)].gain;      // this member's gain alone, on its support's bins (the bank's other members are not evaluated)
    VectorXd g(hi - lo + 1);
    for (i64 k = lo; k <= hi; ++k) g(k - lo) = gain(static_cast<double>(k) * df);
    const double gcut = 1e-16 * g.cwiseAbs().maxCoeff();
    i64 k0 = 0, k1 = hi - lo; while (k0 <= k1 && std::abs(g(k0)) <= gcut) ++k0; while (k1 >= k0 && std::abs(g(k1)) <= gcut) --k1;
    MemberGain m;
    if (k1 < k0) return m;
    m.lo = lo + k0; m.hi = lo + k1; m.g = g.segment(k0, k1 - k0 + 1);
    return m;
}

// every member's coefficients at full rate: an analytic bank multiplies only each member's support (its gains evaluated there alone; DC and Nyquist as tb::gains
// weighs them) and runs one inverse transform per member over every channel at once; a two-sided bank weighs every bin. Memory: the members' [nfft x C] blocks, the output
static tb::Coefficients analyse(const tb::TimeFilterbank& b, const MatrixXcd& X) {
    tb::Coefficients W;
    W.reserve(static_cast<std::size_t>(b.size()));
    if (b.sides != tb::Sides::Analytic) {
        const MatrixXd G = tb::gains(b);
        for (int m = 0; m < b.size(); ++m) W.push_back(tb::filterSpectrum(b, G.col(m), X));
        return W;
    }
    const double edge = b.edgeBins == tb::EdgeBins::Drop ? 0.0 : 1.0 / std::sqrt(2.0);
    for (int m = 0; m < b.size(); ++m) {
        MemberGain g = memberGain(b, m, static_cast<i64>(b.nfft), "wt");
        MatrixXcd Y = MatrixXcd::Zero(static_cast<Eigen::Index>(b.nfft), X.cols());
        if (g.hi >= g.lo) {
            if (isEdgeBin(b, g.lo)) g.g(0) *= edge;
            if (g.hi > g.lo && isEdgeBin(b, g.hi)) g.g(g.g.size() - 1) *= edge;
            Y.middleRows(g.lo, g.g.size()) = g.g.asDiagonal() * X.middleRows(g.lo, g.g.size());
        }
        W.push_back(ifft(Y));
    }
    return W;
}

tb::Coefficients wt(const tb::TimeFilterbank& b, const MatrixXd& x) { return analyse(b, tb::spectrum(b, x)); }

tb::Design bandAnalyticDesign(const std::vector<std::pair<double, double>>& bands, tb::Family shape, std::optional<double> halfWidth) {
    if (bands.empty()) throw std::invalid_argument("bandAnalytic: at least one band");
    tb::Design design(shape, 2.0, tb::Sides::Analytic);
    design.bands = bands;
    design.halfWidth = halfWidth;
    design.edgeBins = tb::EdgeBins::Drop;
    return design;
}

tb::Coefficients bandAnalytic(const MatrixXd& x, double fs, const std::vector<std::pair<double, double>>& bands, tb::Family shape, std::optional<double> halfWidth) {
    if (x.rows() < 2) throw std::invalid_argument("bandAnalytic: x holds at least 2 samples");
    return wt(tb::timeBank(bandAnalyticDesign(bands, shape, halfWidth), static_cast<std::size_t>(x.rows()), fs), x);
}

std::vector<MatrixXd> bandEnvelope(const MatrixXd& x, double fs, const std::vector<std::pair<double, double>>& bands, tb::Family shape, std::optional<double> halfWidth) {
    const tb::Coefficients z = bandAnalytic(x, fs, bands, shape, halfWidth);
    std::vector<MatrixXd> out;
    out.reserve(z.size());
    for (const auto& m : z) out.push_back(m.cwiseAbs());
    return out;
}
tb::Coefficients wt(const tb::TimeFilterbank& b, const MatrixXcd& x) { return analyse(b, tb::spectrum(b, x)); }

// sum_m w_m * spec(W_m); w = the dual g/S, or g / S_nominal (G^2, and G^2/2 at an analytic DC / Nyquist under Single) for the tight synthesis
static MatrixXcd combine(const tb::TimeFilterbank& b, const tb::Coefficients& W, spectral::graphfilterbank::Synthesis mode) {
    if (static_cast<int>(W.size()) != b.size()) throw std::invalid_argument("iwt: one coefficient block per member");
    MatrixXd w;
    if (mode == spectral::graphfilterbank::Synthesis::Dual) w = tb::dualGains(b);
    else {
        w = tb::gains(b);
        const double S0 = b.gain * b.gain;
        for (Eigen::Index k = 0; k < w.rows(); ++k) w.row(k) /= (isEdgeBin(b, k) && b.edgeBins == tb::EdgeBins::Single) ? S0 / 2 : S0;
    }
    MatrixXcd Z;
    for (int m = 0; m < b.size(); ++m) {
        const MatrixXcd Sm = tb::coefficientSpectrum(b, W[static_cast<std::size_t>(m)]);
        if (m == 0) Z = MatrixXcd::Zero(Sm.rows(), Sm.cols());
        for (Eigen::Index j = 0; j < Sm.cols(); ++j)
            for (Eigen::Index k = 0; k < Sm.rows(); ++k) Z(k, j) += w(k, m) * Sm(k, j);
    }
    return Z;
}

MatrixXd iwt(const tb::TimeFilterbank& b, const tb::Coefficients& W, std::size_t n, spectral::graphfilterbank::Synthesis mode) {
    requireSides(b, tb::Sides::Analytic, "iwt");
    return tb::inverseReal(b, combine(b, W, mode), n);
}

MatrixXcd iwtComplex(const tb::TimeFilterbank& b, const tb::Coefficients& W, std::size_t n, spectral::graphfilterbank::Synthesis mode) {
    requireSides(b, tb::Sides::TwoSided, "iwtComplex");
    return tb::inverseComplex(b, combine(b, W, mode), n);
}

// a(t_j) = (1/N) sum_b X_b g_b e^{2 pi i b t_j / N} over the member's bins; X [bins x C] holds bin `firstBin` first and every bin of the member
static MatrixXcd evaluateMember(const MemberGain& m, const MatrixXcd& X, i64 firstBin, i64 N, const VectorXd& at) {
    const i64 C = X.cols();
    if (m.hi < m.lo) return MatrixXcd::Zero(C, at.size());
    const i64 lo = m.lo, nb = m.hi - m.lo + 1;
    MatrixXcd out(C, at.size());
    std::vector<cd> gp(static_cast<std::size_t>(nb));                                  // g_b e^{2 pi i b t / N} for the member's bins, per instant
    for (Eigen::Index j = 0; j < at.size(); ++j) {
        const double w = 2 * kPi * at(j) / static_cast<double>(N);
        cd ph = std::polar(1.0, w * static_cast<double>(lo)); const cd step = std::polar(1.0, w);
        for (i64 k = 0; k < nb; ++k) {
            if (k % 64 == 0) ph = std::polar(1.0, w * static_cast<double>(lo + k));        // re-seeded: the recurrence's error stays at rounding
            gp[static_cast<std::size_t>(k)] = m.g(k) * ph;
            ph *= step;
        }
        for (i64 c = 0; c < C; ++c) {
            const cd* col = X.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(X.rows()) + static_cast<std::size_t>(lo - firstBin);
            double re = 0, im = 0;
            for (i64 k = 0; k < nb; ++k) { const double a = col[k].real(), b2 = col[k].imag(), pr = gp[static_cast<std::size_t>(k)].real(), pi = gp[static_cast<std::size_t>(k)].imag(); re += a * pr - b2 * pi; im += a * pi + b2 * pr; }
            out(c, j) = cd(re, im) / static_cast<double>(N);
        }
    }
    return out;
}

MatrixXcd wt(const tb::TimeFilterbank& b, int member, const MatrixXd& x, const VectorXd& at) {
    const i64 C = x.rows(), width = x.cols();
    const std::size_t N = next_fast_len(static_cast<std::size_t>(width), true);
    const MemberGain m = memberGain(b, member, static_cast<i64>(N), "wt");
    MatrixXd xp = MatrixXd::Zero(static_cast<Eigen::Index>(N), C);
    xp.topRows(width) = x.transpose();
    return evaluateMember(m, rfft(xp), 0, static_cast<i64>(N), at);                  // the window's whole one-sided spectrum [N/2 + 1 x C]
}

std::pair<std::int64_t, std::int64_t> memberBins(const tb::TimeFilterbank& b, int member, std::int64_t transform) {
    const MemberGain m = memberGain(b, member, transform, "memberBins");
    return {m.lo, m.hi};
}

MatrixXcd wtFromBins(const tb::TimeFilterbank& b, int member, const MatrixXcd& X, std::int64_t firstBin, std::int64_t transform, const VectorXd& at) {
    const MemberGain m = memberGain(b, member, transform, "wtFromBins");
    if (firstBin < 0 || firstBin + X.rows() - 1 > transform / 2) throw std::invalid_argument("wtFromBins: the bins [" + std::to_string(firstBin) + ", " + std::to_string(firstBin + X.rows()) + ") are not bins of a one-sided transform of " + std::to_string(transform) + " samples");
    if (m.hi >= m.lo && (m.lo < firstBin || m.hi >= firstBin + X.rows()))
        throw std::invalid_argument("wtFromBins: the member's gain reaches the bins [" + std::to_string(m.lo) + ", " + std::to_string(m.hi + 1) + ") of the " + std::to_string(transform) + "-sample transform, the bins given are [" +
                                    std::to_string(firstBin) + ", " + std::to_string(firstBin + X.rows()) + ")");
    return evaluateMember(m, X, firstBin, transform, at);
}

BlockTransform wtBlock(const tb::TimeFilterbank& bank, const Eigen::MatrixXd& block, std::size_t left, std::size_t own) {
  const std::size_t width = static_cast<std::size_t>(block.cols());
  if (left + own > width) throw std::invalid_argument("wtBlock: the own columns [left, left + own) are not inside the block");
  const std::size_t grid = tb::gridLength(width, tb::Padding::FastLen);
  if (bank.nfft != grid)
    throw std::invalid_argument("wtBlock: the bank is designed on a grid of " + std::to_string(bank.nfft) + " samples; a block of " + std::to_string(width) +
                                " samples needs one of " + std::to_string(grid) + " (timeBank(design, gridLength(width, FastLen), fs))");
  BlockTransform r;
  const tb::Coefficients all = wt(bank, Eigen::MatrixXd(block.transpose()));   // wt takes [samples x signals]
  r.own.reserve(all.size());
  for (const auto& w : all) r.own.push_back(w.middleRows(static_cast<Eigen::Index>(left), static_cast<Eigen::Index>(own)).transpose());
  return r;
}

MemberBins memberBins(const tb::TimeFilterbank& b, int member) {
    MemberGain m = memberGain(b, member, static_cast<i64>(b.nfft), "wtDecimated");
    const i64 top = static_cast<i64>(b.nfft % 2 == 0 ? b.nfft / 2 - 1 : b.nfft / 2);   // DC and Nyquist dropped (the analytic member's real, unmirrored bins)
    const i64 k0 = std::max<i64>(m.lo, 1), k1 = std::min<i64>(m.hi, top);
    MemberBins out;
    out.nfft = b.nfft;
    out.first = k0;
    if (k1 >= k0) out.gains = m.g.segment(k0 - m.lo, k1 - k0 + 1);
    return out;
}

MatrixXcd wtDecimated(const tb::TimeFilterbank& b, int member, const MatrixXcd& X, int D) { return wtDecimated(memberBins(b, member), X, D); }

MatrixXcd wtDecimated(const MemberBins& bins, const MatrixXcd& X, int D) {
    if (D < 1 || bins.nfft % static_cast<std::size_t>(D) != 0) throw std::invalid_argument("wtDecimated: the decimation " + std::to_string(D) + " does not divide the bank's grid (" + std::to_string(bins.nfft) + ")");
    const i64 nb = static_cast<i64>(bins.nfft / 2 + 1);
    if (X.rows() != nb) throw std::invalid_argument("wtDecimated: the spectrum has " + std::to_string(X.rows()) + " bins, the bank's grid " + std::to_string(nb));
    const i64 M = static_cast<i64>(bins.nfft) / D, C = X.cols(), J = bins.bins(), k0 = bins.first;
    if (J == 0) return MatrixXcd::Zero(C, M);
    if (J > M) throw std::invalid_argument("wtDecimated: the member spans " + std::to_string(J) + " bins, more than the " + std::to_string(M) + " of the decimated grid (decimate less)");
    MatrixXcd Y = MatrixXcd::Zero(M, C);
    Y.topRows(J) = bins.gains.asDiagonal() * X.middleRows(k0, J);
    const MatrixXcd y = ifft(Y);                                                   // (1/M) Σ_j Y_j e^{2πi j m / M}
    MatrixXcd out(C, M);
    const double scale = static_cast<double>(M) / static_cast<double>(bins.nfft);
    for (i64 m = 0; m < M; ++m) {
        const cd ph = std::polar(scale, 2 * kPi * static_cast<double>((k0 * m) % M) / static_cast<double>(M));
        for (i64 c = 0; c < C; ++c) out(c, m) = ph * y(m, c);
    }
    return out;
}

}  // namespace nxr::spectral
