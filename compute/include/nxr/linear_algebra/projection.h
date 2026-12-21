#pragma once
// nxr::core — PROJECTIONS of channels (library L-E11): the projector onto the orthogonal complement of a set of vectors (an SSP projector), and a projector applied
// to the rows of a block of samples at the rank it removes. Pure functions of arrays; the caller hands the samples (a reader of rows), nothing is read here.
//
//   complement_projector(vectors)      I - U U^T, U an orthonormal basis of the span of the vectors (V [n x k] their columns, each first rescaled to unit norm when
//                                      asked), from the eigen-decomposition of V^T V (its eigenvalues are V's squared singular values, its eigenvectors V's right
//                                      singular vectors: U[:, j] = V e_j / s_j); the directions whose singular value is below `relative_floor` of the largest are
//                                      dropped (linearly dependent vectors); entries of U whose magnitude is below `zero_below` are set to 0 (0 keeps them)
//   composed_projectors(P1, P2, ...)   the projectors applied in order, the first first: the product ... P2 P1
//   low_rank_complement(P)             D = I - P [C x C] factored once as Q R (Q [C x r] orthonormal, R = Q^T D [r x C]) by Gram-Schmidt over D's columns with a
//                                      second pass; a column whose remainder is below 1e-10 of the largest column adds nothing; the columns D touches and the rows
//                                      it leaves alone are kept
//   apply_low_rank_projection(...)     P x = x - Q (R x) for the asked rows of a block of `samples` samples: the touched channels are read once into R x
//                                      [r x samples], each asked row is its samples less its row of Q times them; a row P leaves alone is only read
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace nxr::core {

/** `vectors` k vectors of n values; the result [n x n] row-major, EMPTY when there is no vector or every value is 0 (no projection). std::invalid_argument for a vector
 *  that is not of n values. */
std::vector<double> complement_projector(const std::vector<std::vector<double>>& vectors, std::size_t n, bool unit_norm, double relative_floor = 0.01, double zero_below = 0.0);
/** `projectors` each [n x n] row-major; empty for none. std::invalid_argument for one that is not n x n. */
std::vector<double> composed_projectors(const std::vector<std::vector<double>>& projectors, std::size_t n);

struct LowRankComplement {
  std::int64_t channels = 0, rank = 0;
  std::vector<double> basis;                 // Q [channels x rank], row-major
  std::vector<double> coefficients;          // R = Q^T D [rank x channels], row-major (zero in the columns D does not touch)
  std::vector<std::int32_t> touched;         // the channels (columns of D) that are not zero
  std::vector<std::uint8_t> kept;            // [channels] 1: a row of P that is the identity's (P leaves the channel alone)
};
/** `projector` [channels x channels] row-major. std::invalid_argument when it is not channels x channels. */
LowRankComplement low_rank_complement(const std::vector<double>& projector, std::int64_t channels);
/** `read_row(channel, destination)` writes that channel's `samples` samples; `out` [rows.size() x samples] receives P x for each channel of `rows` in order. */
void apply_low_rank_projection(const LowRankComplement& factor, const std::function<void(std::int64_t, double*)>& read_row, const std::vector<std::int64_t>& rows,
                               std::int64_t samples, double* out);

}  // namespace nxr::core
