#pragma once
// AN OBJECT'S ATTRIBUTES FROM ITS TYPE ROWS: what a kept object is, under the names the classes, bindings and charts use (a manifold's `kind`,
// `n_vertices` … `n_volumes`; a field's `value_type`, `n_components`, `unit`, `data_type`, `layout`, `nnz`, `cell`, its `factors`). Read from rows
// only: no array is opened. `lookup` gives another kept object (a field's factors) and may return nothing for one of another package.
#include <functional>
#include <optional>
#include <string>

#include "nxr/io/object_store.h"

namespace nxr::io::classes {

using Lookup = std::function<std::optional<KeptObject>(const std::string& id)>;

// a manifold's kind, from its cell counts and cell arrays: points (rank 0) · line (rank 1, consecutive: a path or a cycle) · graph (rank 1 with its
// edges stored) · surface (rank 2) · tetrahedral (rank 3)
std::string manifold_kind(const KeptObject& manifold);

// the attributes of a kept object (manifold, field), under the class layer's names
Json properties_of(const KeptObject& object, const Lookup& lookup);

}  // namespace nxr::io::classes
