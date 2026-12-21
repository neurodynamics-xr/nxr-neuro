#pragma once
// nxr::core::kunneth — THE KUNNETH PRODUCT OF BETTI POLYNOMIALS, written once (L-ME19, L-M40). The Betti numbers of a product of complexes are, over a field,
// the product of the factors' Betti polynomials: b_r = sum over p + q = r of b_p(first) b_q(second), a number a rank from 0 to the sum of the factors' ranks (a volume x a
// line: five). A factor with no number (an empty list: a factor with no cell) gives the empty product, (0). Pure integer arithmetic with no dependency, so
// that both io (a product's attributes, from its factors' rows) and compute (homology) include this one header (ARCHITECTURE.md, the dependency table).
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nxr::core {

inline std::vector<std::int64_t> kunneth(const std::vector<std::vector<std::int64_t>>& factors) {
  std::vector<std::int64_t> out{1};
  for (const auto& f : factors) {
    if (f.empty()) return {0};
    std::vector<std::int64_t> next(out.size() + f.size() - 1, 0);
    for (std::size_t a = 0; a < out.size(); ++a)
      for (std::size_t b = 0; b < f.size(); ++b) next[a + b] += out[a] * f[b];
    out.swap(next);
  }
  return out;
}

}  // namespace nxr::core
