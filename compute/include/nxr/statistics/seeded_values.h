#pragma once
// nxr::statistics — VALUES FROM A STATED SEED, the same in every build and every copy: the generator is mt19937_64 (its output is fixed by the standard)
// seeded with `seed`; a uniform number is its top 53 bits over 2^53, a normal one is Box-Muller from two uniforms (1 - u in (0, 1], so the logarithm is
// finite). One value a draw, in order. PURE MATHS: a count and stated numbers in, values out.
//   seededNormal    `count` values mean + standardDeviation * z, z a standard normal draw
//   seededUniform   `count` values in [low, high)
//   delta           `count` values, `amplitude` at `index` and 0 elsewhere
// std::invalid_argument with the reason for a negative count, a standard deviation below 0, `low` not below `high`, or an index outside [0, count).
#include <cstdint>
#include <vector>

namespace nxr::statistics {

std::vector<double> seededNormal(std::int64_t count, std::uint64_t seed, double mean, double standardDeviation);
std::vector<double> seededUniform(std::int64_t count, std::uint64_t seed, double low, double high);
std::vector<double> delta(std::int64_t count, std::int64_t index, double amplitude);

}  // namespace nxr::statistics
