// nxr::signal wt(bank, member, window, instants): the member's analytic signal read at given instants (a frame Selection's, not whole samples), exactly. Synthetic data only.
//   a tone on a bin of the window's grid: |a(t)| = (G/2) A and the phase 2 pi f t + phi at fractional t, to rounding;
//   whole-sample instants equal the full-rate wt of the same window (the bank designed on the window's grid);
//   wtFromBins on a stored chunk's bins (a chunk with an overlap of the member's reach on each side, only the bins around the member kept) equals wt on the whole record at the chunk's instants;
//   wtFromBins refuses bins that cut the member's gain.
#include "nxr/signal/wavelet.h"
#include "nxr/signal/fourier.h"
#include <algorithm>
#include <cmath>
#include "mesh_helpers.h"
#include <random>
using namespace nxr::spectral; namespace tb = nxr::spectral::timefilterbank;
using Eigen::MatrixXd; using Eigen::VectorXd; using Eigen::MatrixXcd;
static constexpr double kPi = 3.14159265358979323846;

int main() {
    const double fs = 1000; const int n = 4096;
    tb::Design d(tb::Family::Meyer, 2.0, tb::Sides::Analytic); d.bands = {{4, 30}}; d.halfWidth = 1.0 / 3.0; d.edgeBins = tb::EdgeBins::Drop;      // a wide band: its plateau holds the tone at its full gain
    const tb::TimeFilterbank bank = tb::timeBank(d, n, fs);
    const double f0 = 10 * 1.0, binf = std::round(f0 * n / fs) * fs / n, A = 1.3, phi = 0.4;   // a frequency on a bin of the grid
    MatrixXd x(2, n); for (int i = 0; i < n; ++i) { x(0, i) = A * std::cos(2 * kPi * binf * i / fs + phi); x(1, i) = 2 * A * std::sin(2 * kPi * binf * i / fs); }
    VectorXd at(5); at << 100.25, 777.5, 1500.125, 2222.9, 3001.333;
    const MatrixXcd a = wt(bank, 0, x, at);
    double eAmp = 0, ePh = 0;
    for (int j = 0; j < at.size(); ++j) {
        eAmp = std::max({eAmp, std::abs(std::abs(a(0, j)) - A), std::abs(std::abs(a(1, j)) - 2.0 * A)});
        ePh = std::max(ePh, std::abs(std::remainder(std::arg(a(0, j)) - (2 * kPi * binf * at(j) / fs + phi), 2 * kPi)));
    }
    EXPECT(eAmp < 1e-9 * A && ePh < 1e-9, "a tone on a bin: |a| = (G/2) A with G = 2 and the phase of the tone at fractional instants, " + std::to_string(eAmp) + " / " + std::to_string(ePh));
    // whole samples: the full-rate wt of the window
    {
        std::mt19937 g(5); std::normal_distribution<double> N; MatrixXd z(1, n); for (int i = 0; i < n; ++i) z(0, i) = N(g);
        const auto W = wt(bank, MatrixXd(z.transpose()));
        VectorXd ints(4); ints << 10, 500, 2047, 4000;
        const MatrixXcd b = wt(bank, 0, z, ints);
        double e = 0; for (int j = 0; j < ints.size(); ++j) e = std::max(e, std::abs(b(0, j) - W[0]((int)ints(j), 0)));
        EXPECT(e < 1e-11, "whole-sample instants equal the full-rate wt of the window " + std::to_string(e));
    }
    // a STORED CHUNK's bins: the chunk [s, s + own) with an overlap of the member's reach on each side, transformed once (one-sided, unscaled), only the member's bins kept
    {
        tb::Design dm(tb::Family::Morlet, 2.0, tb::Sides::Analytic); dm.centres = {10.0}; dm.cycles = 6.0;
        const tb::TimeFilterbank morlet = tb::timeBank(dm, next_fast_len(static_cast<std::size_t>(std::ceil(fs / 0.5)), true), fs);
        const std::int64_t reach = static_cast<std::int64_t>(tb::overlapOf(morlet, 0, 1e-6)), own = 1024, s = 4096, overlap = reach + 8, T = own + 2 * overlap, L = 8192;
        std::mt19937 g(11); std::normal_distribution<double> N;
        MatrixXd rec(2, L); for (int c = 0; c < 2; ++c) for (int i = 0; i < L; ++i) rec(c, i) = N(g) + std::cos(2 * kPi * (9.7 + c) * i / fs);
        const MatrixXcd spectrum = nxr::spectral::rfft(MatrixXd(rec.middleCols(s - overlap, T).transpose()));     // [T/2 + 1 x 2]
        const std::pair<std::int64_t, std::int64_t> bins = memberBins(morlet, 0, T);
        const std::int64_t lo = bins.first, hi = bins.second;
        EXPECT(lo > 0 && hi > lo && hi < T / 2, "the member's bins lie inside the transform's line");
        const std::int64_t first = std::max<std::int64_t>(0, lo - 3), count = std::min<std::int64_t>(T / 2 + 1, hi + 4) - first;
        const MatrixXcd stored = spectrum.middleRows(first, count);
        VectorXd within(6), whole(6);
        within << 0.0, 0.25, 300.5, 511.125, 900.75, 1023.9;
        for (int j = 0; j < 6; ++j) { whole(j) = static_cast<double>(s) + within(j); within(j) += static_cast<double>(overlap); }
        const MatrixXcd a = wtFromBins(morlet, 0, stored, first, T, within), ref = wt(morlet, 0, rec, whole);
        const double peak = ref.cwiseAbs().maxCoeff(), e = (a - ref).cwiseAbs().maxCoeff();
        std::cout << "  stored chunk (overlap " << overlap << ", transform " << T << ", " << count << " bins) vs wt on the whole record: " << e << " (peak " << peak << ")\n";
        EXPECT(e < 1e-5 * peak, "a stored chunk's bins give the whole record's member at the chunk's instants " + std::to_string(e / peak));
        EXPECT([&] { try { wtFromBins(morlet, 0, MatrixXcd(spectrum.middleRows(lo + 1, hi - lo + 3)), lo + 1, T, within); } catch (const std::invalid_argument&) { return true; } return false; }(),
               "bins that cut the member's gain are refused");
    }
    EXPECT([&] { try { wt(bank, 7, x, at); } catch (const std::invalid_argument&) { return true; } return false; }(), "a member outside the bank is refused");
    std::cout << (g_failures ? "FAILED" : "all passed") << " (" << g_failures << " failures)\n";
    return g_failures ? 1 : 0;
}
