#pragma once
// MADE OBJECTS ARE ROWS TOO (design §8c, one layer): an object made in memory (a line, a surface, points, a volume, a product, a field from values, a
// selection, an operator) is kept as its rows in the process's MEMORY STORE (ObjectStore::memory), so it answers its attributes through the same rows
// and the same function as a stored one (properties_of). Its id is the one it was made with (a UUIDv7 unless given); what it is made of in another
// store (a stored manifold a made field lies on) is copied in as that object's rows, its home named, so every reference is a row of the same store.
// Its arrays stay where they are (memory sources); the rows describe them (part, dtype, shape, a path "memory:<id>/<part>").
#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "nxr/io/json_text.h"
#include "nxr/io/object_store.h"

namespace nxr::io::classes {

// the memory store, and the lock every reader and writer of it holds
ObjectStore& memory_store();
std::mutex& memory_lock();

// an array a made object holds, as its rows describe it
struct MadeArray {
  std::string part, dtype;
  std::vector<std::int64_t> shape;
  std::string layout = "dense";   // a sparse matrix's parts: "csr" or "csc", with its count of entries
  std::int64_t nnz = -1;
};

// A frame given by name (a coordinate system {name, unit, ...}): the frame object of that name in the memory store (one a name); null: none
std::optional<std::string> keep_frame(const Json& coordinate_system);

// THE MAKERS (a count or a degree of -1: not known, kept as none): each keeps the object's rows (and its positions field, for a manifold with positions) and returns nothing; the object's id is `id`
void keep_line(const std::string& id, std::int64_t count, double spacing, const std::string& unit, double origin, const std::string& dimension);
void keep_surface(const std::string& id, std::int64_t n_vertices, std::int64_t n_edges, std::int64_t n_faces, const MadeArray& positions, const MadeArray& faces,
                  const std::optional<MadeArray>& edges, const Json& coordinate_system, const Json& extent, const std::optional<MadeArray>& grid_codes,
                  const Json& grid_record);
void keep_points(const std::string& id, const MadeArray& positions, const Json& coordinate_system);
// a graph: its vertices' positions and its edges (`cells_1`, [m x 2]); its Betti numbers not known here (its maker keeps them)
void keep_graph(const std::string& id, std::int64_t n_vertices, const MadeArray& positions, const MadeArray& edges, const Json& coordinate_system);
// a tetrahedral mesh: its counts by rank (n_0 .. n_3), its positions and its tetrahedra (`cells_3`)
void keep_tetrahedral(const std::string& id, const std::array<std::int64_t, 4>& counts, const MadeArray& positions, const MadeArray& tetrahedra, const Json& coordinate_system);
void keep_volume(const std::string& id, const std::vector<std::int64_t>& shape, const std::vector<double>& voxel_to_mm, const std::vector<std::string>& axes,
                 const Json& coordinate_system);
// a manifold's Betti numbers by rank (0 .. its rank), found by the maker from the boundary maps it holds (compute's homology); rows in the memory store.
// A line, points and a volume are kept with theirs (a path, isolated points, a lattice of paths: nothing to compute); a surface's are found by its maker
// (io never links compute) and kept here. Idempotent; numbers that differ from those kept are an error.
void keep_homology(const std::string& manifold_id, const std::vector<std::int64_t>& betti);
// a product of manifolds (L-S04): its id is the derivation's, so the same factors give the same product; returns it
std::string keep_product(const std::vector<std::string>& factor_ids);
// the id keep_product gives the product of these factors (the same derivation), with nothing kept: what a plan names a product of factors not made yet
std::string product_id(const std::vector<std::string>& factor_ids);
// a slice of a volume (a product of two of its factor lines, fastest first, at one index of the third): its id is the derivation's (L-S04 over the lines,
// with the volume, the axis and the index as its parameters), so the same slice has the same id; `count` its points; returns it
std::string keep_slice(const std::vector<std::string>& line_ids, const std::string& volume_id, const std::string& axis, std::int64_t index, std::int64_t count);
// a field from values on a manifold's cells: `factors` [{manifold_id, degree, dual}] (a product's factors, in order)
void keep_field(const std::string& id, const std::vector<Json>& factors, const std::string& value_type, const std::string& unit, const MadeArray& values,
                const std::vector<MadeArray>& parts = {});
// `parts` (a factored layout: a cross-spectrum's draws, right draws, weights): kept in place of `values`, each its own array row of layout `factored`;
// `values` still gives the field's type (its number type and components)
// A LOOKUP TABLE: a points manifold whose point k is code k, named `names[k]` (its point labels); shared by content (the same names, the same table,
// the converter's identity too). Returns its id.
std::string keep_lookup(const std::vector<std::string>& names);
// A LABELLING: an integer field on a manifold's cells whose values are codes into a lookup table (`values_in`), no value structure of its own
void keep_labelling(const std::string& id, const std::vector<Json>& factors, const std::string& lookup_id, const MadeArray& codes);
// a selection: `kind` cells (a pick of `cells` on its manifold), spans (on a line); its array's description
void keep_selection(const std::string& id, const std::string& kind, const std::string& manifold_id, std::int64_t degree, const MadeArray& array);
// a selection of a product's cells of a bidegree: one factor row a factor of the product (`manifold_id`, `degree`), as a field's
void keep_selection(const std::string& id, const std::string& kind, const std::vector<Json>& factors, const MadeArray& array);
// an operator between two manifolds: `form` (dense, sparse, or a declared form), linearity and library id from its declaration (empty: none);
// its ends' cells (degree, dual) and value structures; its arrays
void keep_operator(const std::string& id, const std::string& form, const std::string& library_id, const std::string& linearity, const std::string& in_manifold,
                   std::int64_t in_degree, bool in_dual, const std::string& in_value_structure, const std::string& out_manifold, std::int64_t out_degree,
                   bool out_dual, const std::string& out_value_structure, const std::vector<MadeArray>& arrays, const Json& parameters);

// AN OBJECT'S RECORD read back from a store, as it was kept (its source or its derivation, so it keeps its id in another store; its type, factors,
// arrays, labels, grid); and the objects it names (its factors' manifolds, a labelling's lookup table, an operator's ends, a frame, a derivation's
// inputs), whose rows another store needs first
ObjectRecord record_in(const ObjectStore& from, const std::string& id);
std::vector<std::string> named_by(const ObjectRecord& record);

// A LOOKUP TABLE'S SOURCE: by its content alone (its labels), so the same codes and names are one table wherever it is made (converted or made in
// memory) and its id agrees in every store
ImportSource lookup_source(const std::vector<Json>& labels);
// THE RECORDS a store needs to keep a made object: the records of what it names, from the memory store, those first, its own last
std::vector<ObjectRecord> records_for(const std::string& id);
// A MADE MANIFOLD'S PLACEMENT: the torsor field of its positions (a volume's: the axes and the voxel-to-mm transform) as the records to keep it with (what it names first, its own
// last), and its id; nothing when the manifold has none in the memory store
std::vector<ObjectRecord> placement_records(const std::string& manifold_id);
// whether a manifold of the memory store is a lookup table (named points, no positions): what schema 56 has no table for
bool is_lookup(const std::string& manifold_id);

// AN OBJECT OF ANOTHER STORE named by a made one (a stored manifold a made field lies on): its object, type and cells rows copied in, its home `home`
// (the package that holds its arrays), so the memory store's references resolve. Nothing when it is there already.
void copy_in(const ObjectStore& from, const std::string& id, const std::string& home);

// a value type's coefficients as the store keeps them, into `type`: value_structure, number_system, n_components (at least the value type's; complex
// values make the number system complex). Refused: a value type the store has no place for.
void coefficients_into(Json& type, const std::string& value_type, std::int64_t n_components, const std::string& dtype = "");

}  // namespace nxr::io::classes
