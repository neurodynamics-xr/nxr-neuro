#pragma once
// nxr::spectral — THE ROW OF A CROSS-SPECTRUM AT ONE SEED (L-P04): C(x, y) = E[u(x) conj u(y)] at y = seed, read at frequency f. PURE MATHS on arrays.
//   coherence  |C(x, s)| / sqrt(C(x, x) C(s, s)), in [0, 1]
//   lag        arg C(x, s) / (2 pi f), seconds: the phase of x relative to the seed, in time (positive: x's phase ahead of the seed's), wrapped to (-1/(2f), 1/(2f)]; NOT
//              unwrapped (a lag map exists only where the phase-difference form is exact)
//   power      C(x, x), real
#include <complex>
#include <cstdint>
#include <vector>

namespace nxr::spectral {

struct SeedRow {
  std::vector<double> coherence, lag, power;
};
/** from the row C(x, seed) [n] and the diagonal C(x, x) [n] (complex; only real parts of the diagonal are read), at `frequency` (Hz, above 0) and the seed's index */
SeedRow seedRowOf(const std::vector<std::complex<double>>& row, const std::vector<std::complex<double>>& diagonal, std::int64_t seed, double frequency);
/** the row and diagonal of a cross-spectrum given as DRAWS z [n x D] (C(x, y) = sum_d z_d(x) conj z_d(y)), the draws of one vertex a row (the vertex fastest across rows) */
void rowFromDraws(const std::vector<std::complex<double>>& draws, std::int64_t n, std::int64_t drawCount, std::int64_t seed, std::vector<std::complex<double>>& row,
                  std::vector<std::complex<double>>& diagonal);

}  // namespace nxr::spectral
