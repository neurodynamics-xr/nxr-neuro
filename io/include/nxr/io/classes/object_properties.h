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

}  // namespace nxr::io::classes
