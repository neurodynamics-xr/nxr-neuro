// nxr::select (compute) — THE INDEPENDENCE LEVEL OF AN ATOM: how many independent values an atom's gains give, and the finest level of a grid at which a value
// of the atom is still independent of its neighbours'.
//
// An atom weights a spectrum by gains g (frequency bins, Hodge–Dirac modes, or both). Normalised to a peak of 1, a gain is a soft box: each entry counts for g^2
// of one independent value (a box of n entries of gain 1 holds n independent values; a taper holds fewer than its entry count).
//   independent count   N = sum over the entries of (g / max|g|)^2         over frequency bins, over modes, or over (mode, bin) jointly (all entries of the joint table)
//   independence level  k = clip(round(log2 N), 0, depth)                  the finest level of a dyadic grid of `depth` levels whose cells (2^k of them) are still independent
// The level is a dyadic level in the sense of the levels of one manifold (docs/vocabulary.md): level k has 2^k cells of the coarsest cell's piece, so the N independent
// values fill 2^k cells. Statistics (tests, nulls, counts) run over independent cells; display and navigation may go finer.
//
// RELATION TO WHAT EXISTS. `time_level_of_band` (grid.h) is the level whose tile holds `cycles` cycles of a band's centre (the Studio's `fitLevelOf`): a rule of
// a band's centre and width, not of the gains' shape, and `timefilterbank::independentEstimates` is B T with B = (integral g^2)^2 / integral g^4 over a
// frequency grid and a record's length: a statistic of lags, in Hz and seconds. This count is the shape-only sum of squared gains, over any axis, the rule the
// design states for an atom; for a box of gain 1 all three agree on the count.
// Pure functions of their arguments; std::invalid_argument for no gains, a non-finite gain, an all-zero gain, or a negative depth.
#pragma once
#include <Eigen/Dense>

namespace nxr::select {

/** the independent count N = sum (g / max|g|)^2 of the gains (a joint table of (mode, bin): pass all its entries, e.g. `.reshaped()`) */
double independent_count(const Eigen::Ref<const Eigen::VectorXd>& gains);
/** the independence level round(log2 N) of the gains, clipped to [0, depth] */
int independent_level(const Eigen::Ref<const Eigen::VectorXd>& gains, int depth);

}  // namespace nxr::select
