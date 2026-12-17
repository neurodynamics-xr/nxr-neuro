#pragma once
// A SCHEMA-56 PACKAGE'S OBJECTS AS THE OBJECT STORE'S RECORDS (the design's §8a): the one mapping from the old tables to the store's types, used to read
// an old package during the switch and by the converter. Reads rows only (and an array's zarr.json for its dtype where no row states it); no array
// value is read. Every object of this first mapping is an import (its source the row's node); derivations are rebuilt where provenance is complete.
#include <filesystem>
#include <functional>
#include <optional>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "nxr/io/database.h"
#include "nxr/io/object_store.h"

namespace nxr::io {

struct Mapped56 {
  std::vector<ObjectRecord> records;                          // in an order the store accepts (what a record names comes before it)
  std::vector<std::tuple<RefScope, std::string, std::string>> refs;   // scope, name, object id
  std::vector<std::string> ref_rows;                          // the schema-56 row each name came from (refs[i]'s; a measurement's is its selection's)
  std::map<std::string, std::string> ids;                     // a schema-56 row id -> its object id
  std::map<std::string, std::vector<std::string>> factors;    // a schema-56 product or volume manifold -> its factors' object ids
  std::vector<std::string> notes;                             // what was dropped or left open, one line each
  std::string subject_id;                                     // the package's subject
  std::map<std::string, Json> grids;                          // a ladder's grid laid on a manifold kept earlier: its object id -> kind, depth, parameters
};

// the package at `folder` (its subject.sqlite opened by the caller as `db`); an import's id is its node's path and the time its row was written
Mapped56 map_package_56(const Database& db, const std::filesystem::path& folder);
// AN INCREMENTAL MAPPING (a writer's transaction): only the schema-56 rows `rows` (nodes and coordinate systems it wrote, and each selection whose
// measurements it wrote), a selection with its family (the set at its root and every member below it); every other row they name is resolved through
// `kept`, the package's store (its from_56). Mapping a row again gives the same objects, so naming more rows than were written costs time only.
Mapped56 map_rows_56(const Database& db, const std::filesystem::path& folder, const std::set<std::string>& rows, const ObjectStore& kept);
// KEEP what was mapped, in one transaction: the subject and its acquisitions (when new), every record (an object already kept is left as it is), the
// names (a name moves to its new object), the grids laid on kept manifolds and the rows the objects came from; checked (every object is read back and
// every name resolves to it). Returns the objects' ids.
std::set<std::string> keep_mapped(ObjectStore& store, const Mapped56& m, const Database& db);
// FORGET deleted schema-56 rows: the names they gave and the record of the objects they were (the objects stay: the store is immutable)
void forget_rows_56(ObjectStore& store, const std::set<std::string>& rows);

// THE CONVERSION (`migrate store`): each package's objects written to its own store, `<package>/store.sqlite`, from its schema-56 rows (read only, never
// changed). Written as `store.sqlite.building`, checked (every mapped object kept, every name resolves to its object), then renamed. A package whose store
// exists is left as it is unless `replace`.
struct StoreMigration {
  bool dry_run = false;    // map and report; write nothing
  bool replace = false;    // write a package's store again when it has one (the old one renamed store.sqlite.replaced)
};
Json migrate_store_at(const std::optional<std::string>& package, const std::optional<std::string>& dataset, const std::optional<std::string>& subject,
                      const StoreMigration& options, const std::function<void(const Json&)>& say);

}  // namespace nxr::io
