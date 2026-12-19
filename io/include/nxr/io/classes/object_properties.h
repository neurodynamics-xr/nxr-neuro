#pragma once
// AN OBJECT'S ATTRIBUTES, read through the store's ORM (nxr/io/store/orm.h): stored attributes are its tables' columns, derived ones (a
// manifold's `kind`, a field's `domain`, `n_factors`, `degree`, `rate`, an operator's `layer`) are computed here, once, from its rows and the
// operations library. Reads rows by key or index only; no array is opened.
#include <cstdint>
#include <string>
#include <vector>

#include "nxr/io/database.h"
#include "nxr/io/json_text.h"

namespace nxr::io::classes {

// the attributes of a kept object (manifold, field), under the names the classes, bindings and charts use
Json properties_of(const Database& store, const std::string& object_id);

// the Betti numbers of a product from its factors' (Kunneth: the Betti polynomial of the product is the product of the factors'): a number a rank, 0 .. the sum of the
// factors' ranks (a volume x a line: five). A factor with no number gives (0). No array, no row: arithmetic on the attributes. (compute's `bettiOfProduct` is the same
// arithmetic; io does not depend on compute.)
std::vector<std::int64_t> product_betti(const std::vector<std::vector<std::int64_t>>& factors);

}  // namespace nxr::io::classes
