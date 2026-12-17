#pragma once
// AN OBJECT'S ATTRIBUTES, read through the store's ORM (nxr/io/store/orm.h): stored attributes from its type rows, derived ones (a manifold's
// `kind`, a field's `domain`, `rank`, `n_factors`, `degree`) from the schema's views. No rule is written here: a derived attribute is a view
// column in store.sql. Reads rows only; no array is opened.
#include <string>

#include "nxr/io/database.h"
#include "nxr/io/json_text.h"

namespace nxr::io::classes {

// the attributes of a kept object (manifold, field), under the names the classes, bindings and charts use
Json properties_of(const Database& store, const std::string& object_id);

}  // namespace nxr::io::classes
