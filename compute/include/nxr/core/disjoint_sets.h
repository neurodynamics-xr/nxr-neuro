#pragma once
// nxr::core::DisjointSets — THE UNION-FIND, written once. Disjoint sets over the numbers 0 … n−1 with path halving; the connected components of a graph, of a
// mesh's vertices through its faces, of a pattern of non-zeros, of overlapping events. The LOWEST element of a set is its root, so a set is named by its lowest
// member and every run gives the same names. An internal helper of the maths (not an operation of the library): a component labelling is an operation of a
// manifold, and each of those is declared on its own row; none keeps a union-find of its own. Header only, no dependency.
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace nxr::core {

class DisjointSets {
 public:
  explicit DisjointSets(std::int64_t n) : parent_(static_cast<std::size_t>(n)) { std::iota(parent_.begin(), parent_.end(), std::int64_t(0)); }

  std::int64_t size() const { return static_cast<std::int64_t>(parent_.size()); }

  /** the root of `a`'s set: its lowest member */
  std::int64_t find(std::int64_t a) {
    while (parent_[static_cast<std::size_t>(a)] != a) {
      parent_[static_cast<std::size_t>(a)] = parent_[static_cast<std::size_t>(parent_[static_cast<std::size_t>(a)])];
      a = parent_[static_cast<std::size_t>(a)];
    }
    return a;
  }

  /** joins the sets of `a` and `b` (the lower root becomes the root of both); true when they were two sets */
  bool join(std::int64_t a, std::int64_t b) {
    a = find(a);
    b = find(b);
    if (a == b) return false;
    if (a < b) parent_[static_cast<std::size_t>(b)] = a;
    else parent_[static_cast<std::size_t>(a)] = b;
    return true;
  }

  /** a number per element: its set's ordinal, the sets numbered 0, 1, … in the order of their lowest member (the order each is first met) */
  template <class Index = std::int64_t>
  std::vector<Index> ordinals() {
    std::vector<Index> of_root(parent_.size(), Index(-1)), out(parent_.size());
    Index next = 0;
    for (std::size_t i = 0; i < parent_.size(); ++i) {
      const auto r = static_cast<std::size_t>(find(static_cast<std::int64_t>(i)));
      if (of_root[r] < 0) of_root[r] = next++;
      out[i] = of_root[r];
    }
    return out;
  }

 private:
  std::vector<std::int64_t> parent_;
};

}  // namespace nxr::core
