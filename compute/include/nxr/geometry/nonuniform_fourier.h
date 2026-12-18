#pragma once
// nxr::geometry::nonuniform_fourier: THE FOURIER TRANSFORM OF A MEASURE AT SCATTERED POINTS on a lattice's frequencies, and its adjoint, the band-limited read at
// scattered points (L-B10: the nonuniform transforms of types 1 and 2; L-B01 on a lattice where the points are not the lattice's own).
//
// THE LATTICE: `counts` points along three axes, `spacing` (length unit) a step, `origin` the position of point (0, 0, 0); axis-aligned. Its box has sides
// L_a = counts_a spacing_a and its frequencies are those of its half spectrum (nxr::geometry::lattice_spectrum: axes 0 and 1 signed in FFT order, axis 2
// non-negative), k_a = m_a / L_a cycles per length unit.
//
//   spectrum (type 1)   F(k) = sum_p q_p exp(-2 pi i k.(x_p - origin)), for weights q_p of `components` components at points x_p: one half spectrum a component
//   read (type 2)       f(y) = (1 / prod_a L_a) sum_k F(k) exp(2 pi i k.(y - origin)), F a half spectrum of the lattice (the band-limited function whose values at
//                       the lattice's points are lattice_spectrum::inverse(F) / prod_a spacing_a), at points y
//
// HOW (Gaussian gridding, Dutt and Rokhlin 1993; Greengard and Lee 2004): the measure is spread with the Gaussian g(x) = prod_a exp(-x_a^2 / (2 s_a^2)) onto a finer
// lattice of the same box (M_a points, the smallest count >= oversampling N_a whose prime factors are 2, 3 and 5; step f_a = L_a / M_a; s_a = width f_a; `support`
// points a side), transformed by one FFT, divided by the Gaussian's transform g^(k) = prod_a sqrt(2 pi) s_a exp(-2 pi^2 s_a^2 k_a^2), and the lattice's own bins
// kept (the Nyquist bin of an even axis is the finer lattice's bin of the same signed frequency: -N/2 on axes 0 and 1, +N/2 on axis 2). The read divides by g^,
// places the bins on the finer lattice, inverts once, and sums the Gaussian's support around each point. Both are periodic in the box: points are taken modulo L.
// Accuracy (stated, tested): at oversampling 1.5, width 0.7 and support 7 the spectrum of a closed surface's measure matches its closed form to about 1e-5 of
// its peak (median over the band); at 2, 0.8, 7 to a few 1e-6.
//
// COST AND MEMORY: spreading is points x support^3 multiply-adds, threaded over slabs of the finer lattice's first axis (each slab's sums in the points' order:
// bit-identical for any thread count); one real FFT of the finer lattice a component. The working arrays are `components` finer real lattices and one finer half
// spectrum (workingBytes). The read: one inverse FFT of the finer lattice, then points x support^3, threaded over points.
#include <array>
#include <complex>
#include <cstdint>
#include <vector>

namespace nxr::geometry::nonuniform_fourier {

using Counts = std::array<std::int64_t, 3>;
using Triple = std::array<double, 3>;
using cd = std::complex<double>;

struct Plan {
  Counts counts{};
  Triple spacing{};
  Triple origin{};
  double oversampling = 1.5;   // the finer lattice's points a side over the lattice's, at least 1
  double width = 0.7;          // the Gaussian's width in steps of the finer lattice
  int support = 7;             // the Gaussian's points a side (odd)
  int threads = 0;             // 0: the process's threads (nxr::core::processThreads)
};

/** the smallest integer >= n whose prime factors are 2, 3 and 5 */
std::int64_t smoothCount(double n);
/** the finer lattice's counts */
Counts fineCounts(const Plan& plan);
/** the bytes the working arrays take at once: `components` finer real lattices and one finer half spectrum (8 and 16 bytes a value) */
std::int64_t workingBytes(const Plan& plan, int components);

/** type 1: `points` [P x 3], `weights` [P x components] row-major -> `components` half spectra of the lattice (lattice_spectrum's layout). std::invalid_argument for a
 *  lattice or plan that does not fit (a count below 1, a spacing not above 0, an oversampling below 1, a width not above 0, an even or non-positive support) or sizes that disagree */
std::vector<std::vector<cd>> spectrum(const Plan& plan, const std::vector<double>& points, const std::vector<double>& weights, int components);

/** type 2: the band-limited function of the half spectrum `spectrum` read at `points` [P x 3] */
std::vector<double> read(const Plan& plan, const std::vector<cd>& spectrum, const std::vector<double>& points);

}  // namespace nxr::geometry::nonuniform_fourier
