// nxr::core::DisjointSets: the one union-find. Exact answers on a small graph with three components and an isolated node. Synthetic only.
#include <iostream>

#include "nxr/core/disjoint_sets.h"

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::cerr << "FAIL line " << __LINE__ << ": " #x "\n"; ++failures; } } while (0)

int main() {
  nxr::core::DisjointSets sets(7);   // {0, 3, 5}, {1, 4}, {2}, {6}
  CHECK(sets.size() == 7);
  CHECK(sets.join(5, 3) && sets.join(3, 0) && sets.join(4, 1));
  CHECK(!sets.join(0, 5));                               // already one set
  CHECK(sets.find(5) == 0 && sets.find(3) == 0 && sets.find(4) == 1 && sets.find(2) == 2);   // the lowest member is the root
  const auto ordinal = sets.ordinals<std::int32_t>();    // numbered in the order of the lowest member
  CHECK((ordinal == std::vector<std::int32_t>{0, 1, 2, 0, 1, 0, 3}));
  if (failures) return 1;
  std::cout << "disjoint sets: ok\n";
  return 0;
}
