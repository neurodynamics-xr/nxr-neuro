#pragma once
// nxr::geometry::lattice_spectrum: the Fourier transform of a field on a regular lattice (an image, a volume): L-B01 (the recording's spectrum) on a lattice's three axes.
//
// A lattice's values are row-major, the last axis fastest (as nxr::geometry::lattice). The spectrum of a real field is its HALF spectrum (numpy rfftn): [n0, n1, n2/2 + 1]
// complex bins, the last axis fastest; axes 0 and 1 hold their signed frequencies in FFT order (0, 1, ..., -2, -1), axis 2 its non-negative ones. A bin's frequency along an
// axis is its index (signed) over the axis' count times its spacing, in cycles per length unit. The FREQUENCY RADIUS |k| of a bin is the coordinate every gain on a lattice
// is a function of (a bank's shape, the Riesz gain i k_a / |k|).
//
//   forward(values, counts)                 values [n0 n1 n2] real -> the half spectrum, unscaled (numpy rfftn)
//   embed(spectrum, counts, read)           the half spectrum placed in that of a FINER lattice of `read` points (each axis at least its count) by zero padding, scaled so a read
//                                           of it by `inverse` has the field's own amplitudes: a read of the same field at the finer lattice's points (band-limited
//                                           interpolation). A source axis' Nyquist bin is shared between the two frequencies it stands for.
//   inverse(spectrum, counts)               the half spectrum of a lattice of `counts` -> real values (numpy irfftn)
//   frequencyRadius(counts, spacing)        |k| of every bin of the half spectrum, cycles per length unit
//   frequencyAxes(counts, spacing, axis)    the signed frequency of each index along one axis
//
// A BANK ON A LATTICE (L-F01 / L-M13 shapes of the shared gain library, read as L-F02 on the lattice's frequency radius; never a filter of its own): each member is a shape of
// nxr/signal/shapes.h with its parameters stated, times a stated `multiplier`, evaluated at the frequency radius: at the wavenumber |k| (cycles per length) for a shape whose
// coordinate is a wavenumber or any (log_gabor, gaussian, box, meyer_band, ...), at the Laplacian's eigenvalue lambda = (2 pi |k|)^2 for a shape whose coordinate is lambda
// (heat, mexhat_scale, mexican_hat, ...). A member is read with `riesz_order` 0 (the band alone), 1 (the band, then the three Riesz components i k_a / |k| times it, the
// monogenic signal's even and odd parts) or 2 (the Riesz transform twice times the band: -k_a k_b / |k|^2 times it, the six components of a Hessian when the band is
// lambda e^(-lambda s^2 / 2), the second derivatives of the Gaussian of width s). The Riesz gain is 0 at |k| = 0.
//
//   readBank(spectrum, counts, spacing, read, members, order)    every member's components read at a lattice of `read` points (the spectrum embedded first when finer)
//   bandGain(member, counts, spacing)                              sqrt(mean over the source lattice's frequencies of the member's gain squared): the factor white noise of unit variance is scaled by
//
// A GAIN ON THE SPECTRUM (L-F02 on a lattice: one member applied, a spectrum to a spectrum on the same bins): the product of named FACTORS, each a function of the bin's
// frequency vector k (cycles per length), or a STORED gain (one value a bin):
//   shape {member}           a shape of the gain library at |k| or at lambda = (2 pi |k|)^2, as a bank's member (a point spread: gaussian; a band)
//   riesz {axis}             i k_a / |k|, 0 at k = 0
//   derivative {axis}        2 pi i k_a: the derivative along the axis
//   inverse_laplacian        1 / (2 pi |k|)^2, 0 at k = 0 (the mean removed): G * of the periodic lattice, -Laplacian^-1 (Poisson, the periodic Biot-Savart's 1 / |k|^2)
//   box {width}              prod_a sinc(k_a w_a) = sin(pi k_a w_a) / (pi k_a w_a): the mean over a box of widths w (a voxel: w = the spacing)
//   power {exponent}         |k|^exponent, 0 at k = 0 when the exponent is negative
//   stored {gain}            a value a bin, complex
//   applyGain(spectrum, counts, spacing, factors)    the spectrum times the factors' product

#include <array>
#include <complex>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace nxr::geometry::lattice_spectrum {

using Counts = std::array<std::int64_t, 3>;
using Spacing = std::array<double, 3>;
using cd = std::complex<double>;

/** the bins of the half spectrum of a lattice of `counts`: n0 n1 (n2 / 2 + 1) */
std::int64_t bins(const Counts& counts);
/** the voxels of a lattice of `counts` */
std::int64_t voxels(const Counts& counts);

std::vector<cd> forward(const std::vector<double>& values, const Counts& counts);
std::vector<double> inverse(const std::vector<cd>& spectrum, const Counts& counts);
std::vector<cd> embed(const std::vector<cd>& spectrum, const Counts& counts, const Counts& read);

std::vector<double> frequencyAxes(const Counts& counts, const Spacing& spacing, int axis);
std::vector<double> frequencyRadius(const Counts& counts, const Spacing& spacing);
/** the signed frequency of each bin of the half spectrum along the three axes (cycles per length), [bins x 3] row-major in the bins' order (axis 0 slowest) */
std::vector<double> frequencyPositions(const Counts& counts, const Spacing& spacing);

struct BankMember {
  std::string shape;                       // a shape of the gain library, real, one coordinate
  std::map<std::string, double> parameters;
  double multiplier = 1.0;
};
struct BankReading {
  Counts read{};
  int levels = 0, components = 0;
  std::vector<std::vector<double>> values;   // a component each, [voxels x levels] row-major (the level fastest); order 1: even, odd along axis 0, 1, 2; order 2: xx, yy, zz, xy, xz, yz
  std::vector<double> band_gain;             // a level each: bandGain of the member
};
BankReading readBank(const std::vector<cd>& spectrum, const Counts& counts, const Spacing& spacing, const Counts& read, const std::vector<BankMember>& members, int riesz_order);
double bandGain(const BankMember& member, const Counts& counts, const Spacing& spacing);

struct GainFactor {
  std::string kind;                         // shape, riesz, derivative, inverse_laplacian, box, power, stored
  BankMember member;                        // shape
  int axis = 0;                             // riesz, derivative
  Spacing width{};                          // box
  double exponent = 0;                      // power
  std::vector<cd> gain;                     // stored: one a bin of the half spectrum
};
std::vector<cd> applyGain(const std::vector<cd>& spectrum, const Counts& counts, const Spacing& spacing, const std::vector<GainFactor>& factors);

}  // namespace nxr::geometry::lattice_spectrum
